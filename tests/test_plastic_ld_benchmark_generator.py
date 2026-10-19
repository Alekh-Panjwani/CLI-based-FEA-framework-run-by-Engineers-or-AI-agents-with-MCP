"""
Tests of the benchmark generator tools/make_plastic_ld_benchmark.py (the project the Tester solves for
the case "cantilever_plastic_large_deflection"). Everything is built in a temporary folder; the real
projects/ folder is never touched and nothing is meshed or solved here.

Run with:
    python -m unittest tests.test_plastic_ld_benchmark_generator -v
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core import run_layout
from core.config_loader import load_config_module
from postprocessing import plastic_ld_validation as pv
from solving.analysis_options import parse_analysis
from tagging import config_patch, setup_config
from tools import make_plastic_ld_benchmark as gen

REPO = Path(__file__).resolve().parent.parent


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.project = Path(cls.tmp.name) / "plastic_cantilever_ld"
        cls.written = gen.build_project(cls.project, echo=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, run):
        return load_config_module(run_layout.config_file(run_layout.run_root(self.project, run)), "cfg_" + run)

    def test_the_cell_list_is_the_pre_registered_one(self):
        names = [c["run"] for c in gen.cells()]
        self.assertEqual(len(names), len(set(names)))
        controls = [c for c in gen.cells() if c["kind"] == "control"]
        self.assertEqual({c["mesh"] for c in controls}, {"4p0", "3p5", "2p5", "3p0"})
        nl = {(c["mesh"], c["force"]) for c in gen.cells() if c["kind"] == "nl"}
        # PREREG 3.3: 350 N on 4.0, 3.5, 2.5 (and the 3.0 fallback); 400 N on 3.5; 250 N on 4.0
        self.assertEqual(nl, {("4p0", 350.0), ("3p5", 350.0), ("2p5", 350.0), ("3p0", 350.0),
                              ("3p5", 400.0), ("4p0", 250.0)})
        self.assertEqual([c["run"] for c in gen.cells() if c["kind"] == "halving"], ["nl_3p5_350_h40"])
        self.assertEqual(sorted(self.written), sorted(names))

    def test_the_geometry_and_tags_are_the_ones_of_the_deleted_benchmark(self):
        step = self.project / "geometry" / gen.STEP_NAME
        self.assertEqual(hashlib.sha256(step.read_bytes()).hexdigest(), gen.STEP_SHA256)
        self.assertEqual(hashlib.sha256(gen.TAG_FIXTURE.read_bytes()).hexdigest(), gen.TAG_FIXTURE_SHA256)
        for run in self.written:
            manifest = run_layout.manifest_file(run_layout.run_root(self.project, run))
            self.assertEqual(manifest.read_bytes(), gen.TAG_FIXTURE.read_bytes(), msg=run)

    def test_every_run_loads_and_every_validation_block_is_consistent(self):
        for cell in gen.cells():
            run = cell["run"]
            module = self.config(run)
            loads = list(module.LOADS)
            options = parse_analysis(module.ANALYSIS)
            self.assertTrue(options.plasticity, msg=run)
            self.assertEqual(options.nlgeom, cell["kind"] in ("nl", "halving"), msg=run)
            self.assertEqual(module.MATERIAL, gen.MATERIAL)
            self.assertAlmostEqual(-loads[0]["vector"][1], cell["force"])
            validation = getattr(module, "VALIDATION", None)
            if cell["kind"] == "twin":
                self.assertIsNone(validation, msg=run)
                continue
            self.assertEqual(validation["case"], gen.CASE)
            self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation), msg=run)
            self.assertAlmostEqual(validation["slab_half_width"], cell["size"])
            pv.refuse_bad_configuration(validation, list(module.CONSTRAINTS), loads, options.nlgeom,
                                        options.plasticity)
            if cell["kind"] != "control":
                self.assertEqual(validation["role"], "plastic_nlgeom")
                ctl, twin = validation["control_run"], validation["twin_run"]
                self.assertEqual(self.config(ctl).VALIDATION["role"], "control")
                self.assertEqual(self.config(ctl).VALIDATION["slab_half_width"], cell["size"])
                self.assertAlmostEqual(-list(self.config(twin).LOADS)[0]["vector"][1], cell["force"])
                self.assertFalse(parse_analysis(self.config(twin).ANALYSIS).nlgeom)
                spec = pv.complete_spec(validation, list(module.CONSTRAINTS), loads, options.nlgeom,
                                        options.plasticity, self.project)
                self.assertEqual(spec["twin_config"]["force_n"], -cell["force"])
                self.assertEqual(spec["control_config"]["force_n"], -gen.CONTROL_FORCE)
                self.assertEqual(spec["control_config"]["material"], gen.MATERIAL)

    def test_a_second_build_writes_nothing_and_deletes_nothing(self):
        before = sorted(p.name for p in run_layout.runs_dir(self.project).iterdir())
        again = gen.build_project(self.project, echo=lambda *_: None)
        self.assertEqual(again, [])
        self.assertEqual(sorted(p.name for p in run_layout.runs_dir(self.project).iterdir()), before)

    def test_the_new_case_is_accepted_by_the_setup_registry(self):
        self.assertIn(gen.CASE, setup_config.VALIDATION_CASES)

    def test_a_run_naming_a_role_the_case_refuses_stops_before_any_solve(self):
        """run.py exits 1 with the refusal and spends no time meshing or solving (the pre-solve guard)."""
        run = "nl_4p0_350"
        path = run_layout.config_file(run_layout.run_root(self.project, run))
        original = path.read_text(encoding="utf-8")
        try:
            path.write_text(original.replace("'role': 'plastic_nlgeom'", "'role': 'plastic_lin'"), encoding="utf-8")
            done = subprocess.run([sys.executable, "run.py", str(self.project), run], cwd=REPO,
                                  capture_output=True, text=True, timeout=120)
        finally:
            path.write_text(original, encoding="utf-8")
        self.assertEqual(done.returncode, 1, msg=done.stdout + done.stderr)
        self.assertIn("role", done.stderr)
        self.assertNotIn("Solving stage", done.stdout + done.stderr)


class RoundTwoGeneratorTests(unittest.TestCase):
    """PREREG_2 section 3.2 cells (--cells r2): r2_ prefix, 3.0 mm at the finest, siblings by r2_ name."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.project = Path(cls.tmp.name) / "plastic_cantilever_ld_r2"
        cls.written = gen.build_project(cls.project, echo=lambda *_: None, cell_set="r2")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, run):
        return load_config_module(run_layout.config_file(run_layout.run_root(self.project, run)), "cfg_" + run)

    def test_the_cell_list_is_the_prereg_2_one(self):
        cells = gen.cells("r2")
        self.assertEqual(sorted(c["run"] for c in cells), sorted([
            "r2_ctl_3p0", "r2_ctl_3p5", "r2_lin_3p0_350", "r2_nl_3p0_350", "r2_lin_3p5_400", "r2_nl_3p5_400",
            "r2_lin_3p0_400", "r2_nl_3p0_400", "r2_lin_3p5_250", "r2_nl_3p5_250"]))
        self.assertEqual(sorted(self.written), sorted(c["run"] for c in cells))
        self.assertEqual({(c["cell"], c["mesh"], c["force"]) for c in cells if c["kind"] == "nl"},
                         {("V1", "3p0", 350.0), ("V2", "3p5", 400.0), ("V3", "3p0", 400.0), ("I", "3p5", 250.0)})
        self.assertTrue(all(c["run"].startswith("r2_") for c in cells))
        self.assertFalse(any(c["kind"] == "halving" for c in cells))          # the Tester makes H in a scratch copy
        # the round-1 list is unchanged and is not mixed in
        self.assertFalse({c["run"] for c in gen.cells()} & {c["run"] for c in cells})

    def test_no_cell_is_finer_than_the_node_ceiling_allows(self):
        for c in gen.cells("r2"):
            self.assertGreaterEqual(c["size"], 3.0, msg=c["run"])
            self.assertNotIn("2p5", c["run"])
            self.assertNotEqual(c["mesh"], "2p5")
        self.assertFalse(any(("2p5" in p.name) for p in run_layout.runs_dir(self.project).iterdir()))

    def test_every_run_loads_and_the_siblings_are_the_r2_runs(self):
        for cell in gen.cells("r2"):
            module = self.config(cell["run"])
            loads = list(module.LOADS)
            options = parse_analysis(module.ANALYSIS)
            self.assertTrue(options.plasticity, msg=cell["run"])
            self.assertEqual(options.nlgeom, cell["kind"] == "nl", msg=cell["run"])
            self.assertAlmostEqual(-loads[0]["vector"][1], cell["force"])
            validation = getattr(module, "VALIDATION", None)
            if cell["kind"] == "twin":
                self.assertIsNone(validation)
                continue
            self.assertEqual(validation["case"], gen.CASE)
            self.assertAlmostEqual(validation["slab_half_width"], cell["size"])
            pv.refuse_bad_configuration(validation, list(module.CONSTRAINTS), loads, options.nlgeom, options.plasticity)
            if cell["kind"] == "nl":
                self.assertTrue(validation["control_run"].startswith("r2_ctl_"))
                self.assertTrue(validation["twin_run"].startswith("r2_lin_"))
                spec = pv.complete_spec(validation, list(module.CONSTRAINTS), loads, options.nlgeom,
                                        options.plasticity, self.project)
                self.assertEqual(spec["twin_config"]["force_n"], -cell["force"])
                self.assertEqual(spec["control_config"]["force_n"], -gen.CONTROL_FORCE)
                self.assertEqual(self.config(validation["control_run"]).VALIDATION["slab_half_width"], cell["size"])

    def test_tags_and_geometry_are_the_deleted_benchmark_ones_and_nothing_is_overwritten(self):
        for run in self.written:
            self.assertEqual(run_layout.manifest_file(run_layout.run_root(self.project, run)).read_bytes(),
                             gen.TAG_FIXTURE.read_bytes(), msg=run)
        self.assertEqual(gen.build_project(self.project, echo=lambda *_: None, cell_set="r2"), [])

    def test_the_command_line_default_project_and_unknown_set(self):
        with self.assertRaises(ValueError):
            gen.cells("r3")
        done = subprocess.run([sys.executable, "-m", "tools.make_plastic_ld_benchmark", "--cells", "r2", "--list"],
                              cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, msg=done.stderr)
        self.assertEqual(len(done.stdout.strip().splitlines()), 10)

    def test_meshing_r2_never_requests_a_size_below_3_mm(self):
        from unittest import mock
        sizes = []

        def fake_run(cmd, **kwargs):
            sizes.append(float(cmd[-1]))
            return subprocess.CompletedProcess(cmd, 0, stdout="Mesh: element size x, 1 nodes, 1 iteration(s).\n", stderr="")

        with mock.patch.object(subprocess, "run", fake_run):
            stopped = gen.mesh_runs(self.project, echo=lambda *_: None, cell_set="r2")
        self.assertEqual(stopped, {})
        self.assertEqual(len(sizes), 10)
        self.assertGreaterEqual(min(sizes), 3.0)


class MeshStopTests(unittest.TestCase):
    def test_a_resource_stop_is_recorded_and_the_other_meshes_go_on(self):
        from unittest import mock

        calls = []

        def fake_run(cmd, **kwargs):
            run, size = cmd[4], cmd[-1]
            calls.append(run)
            if size == "2.5":
                return subprocess.CompletedProcess(cmd, 3, stdout="NODE CEILING EXCEEDED (predicted).\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="Mesh: element size x, 1 nodes, 1 iteration(s).\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            gen.build_project(project, echo=lambda *_: None)
            with mock.patch.object(subprocess, "run", fake_run):
                stopped = gen.mesh_runs(project, echo=lambda *_: None)
        self.assertEqual(sorted(stopped), ["ctl_2p5", "lin_2p5_350", "nl_2p5_350"])
        self.assertEqual(len(calls), len(gen.cells()))                  # nothing after a stop was skipped
        self.assertTrue(all(code == 3 for code in stopped.values()))


if __name__ == "__main__":
    unittest.main()
