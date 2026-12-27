"""
Tests for the headless wrappers: `fea setup <project> <run> --config FILE.json`
(tagging/setup_config.py), `fea mesh` (tools/mesh_cli.py) and the early
SYMMETRY_PLANE validation in run.py.

No prompt and no window is involved anywhere here.

Run with:
    python -m unittest tests.test_headless_wrappers -v
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from tagging import setup_config
from tagging.setup_run import render_config
from tools import mesh_cli

from tests import _project_builder as beam

REPO = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3

GOOD = {
    "material": "ss304",
    "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
    "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}],
}


def _write_json(folder: Path, data, name="cfg.json") -> Path:
    path = folder / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _problems(project, config, run="r1"):
    return setup_config.validate_config(project, run, config)


class SetupConfigWritesTests(unittest.TestCase):
    def test_a_valid_file_writes_the_same_text_the_guided_setup_would(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            path = setup_config.write_run_from_config(project, "r1", GOOD)
            expected = render_config(
                material="ss304", constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]}],
                loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}],
                project=project.name, run_name="r1")
            self.assertEqual(path.read_text(encoding="utf-8"), expected)

    def test_numbers_survive_exactly_and_names_are_upper_cased(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            config = dict(GOOD, loads=[{"target": "load_face", "type": "force",
                                        "vector": [0, -153770.266, 0]}],
                          constraints=[{"target": "fixed_end", "dof": [1, 2, 3]}])
            path = setup_config.write_run_from_config(project, "r1", config)
            text = path.read_text(encoding="utf-8")
            self.assertIn("153770.266", text)
            self.assertIn('"LOAD_FACE"', text)
            self.assertIn('"FIXED_END"', text)

    def test_optional_blocks_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            config = dict(GOOD, material="benchmark_soft", analysis={"nlgeom": True, "max_increments": 50},
                          loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0, -80, 0]}],
                          validation={"case": "cantilever_large_deflection", "target": "LOAD_FACE",
                                      "direction": 1, "force": -80.0, "length": 400.0,
                                      "width": 20.0, "height": 20.0})
            text = setup_config.write_run_from_config(project, "r1", config).read_text(encoding="utf-8")
            self.assertIn('ANALYSIS = {"nlgeom": True', text)
            self.assertIn("VALIDATION = {'case': 'cantilever_large_deflection'", text)
            # and the file really is Python the pipeline reads
            import ast
            ast.parse(text)

    def test_symmetry_plane_is_normalised_to_upper_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            text = setup_config.write_run_from_config(
                project, "r1", dict(GOOD, symmetry_plane="xy")).read_text(encoding="utf-8")
            self.assertIn('SYMMETRY_PLANE = "XY"', text)


class SetupConfigRefusesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def tearDown(self):
        self._tmp.cleanup()

    def _refused(self, config, run="r1"):
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            setup_config.write_run_from_config(self.project, run, config)
        self.assertFalse(run_layout.run_root(self.project, run).exists(), "a refusal must write nothing")
        return ctx.exception

    def test_all_missing_fields_are_listed_at_once(self):
        error = self._refused({})
        text = str(error)
        self.assertIn("material, constraints, loads", text)
        self.assertEqual(len(error.problems), 1)

    def test_missing_material_alone(self):
        error = self._refused({k: v for k, v in GOOD.items() if k != "material"})
        self.assertIn("Missing required field(s): material.", str(error))

    def test_missing_loads_alone(self):
        error = self._refused({k: v for k, v in GOOD.items() if k != "loads"})
        self.assertIn("loads", str(error))

    def test_every_nested_gap_is_listed_together(self):
        config = {"material": "ss304",
                  "constraints": [{"target": "FIXED_END"}],                   # no dof
                  "loads": [{"target": "LOAD_FACE"}, {"type": "force"}]}      # no type/vector; no target/vector
        error = self._refused(config)
        text = str(error)
        self.assertIn("constraints[0]: missing 'dof'", text)
        self.assertIn("loads[0]: missing 'type'", text)
        self.assertIn("loads[1]: missing 'target'", text)
        self.assertIn("loads[1]: missing 'vector'", text)
        self.assertGreaterEqual(len(error.problems), 4)

    def test_the_load_type_is_never_defaulted(self):
        config = dict(GOOD, loads=[{"target": "LOAD_FACE", "vector": [0, -500, 0]}])
        self.assertIn("missing 'type'", str(self._refused(config)))

    def test_empty_constraints_and_loads_are_refused(self):
        text = str(self._refused(dict(GOOD, constraints=[], loads=[])))
        self.assertIn("constraints is empty", text)
        self.assertIn("loads is empty", text)
        self.assertIn("defines no loads and no prescribed displacement", text)

    def test_unknown_material_tag_edge_and_dof_problems(self):
        config = {"material": "unobtainium",
                  "constraints": [{"target": "NOPE", "dof": [1, 3]}],
                  "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, 0, 0]}]}
        text = str(self._refused(config))
        self.assertIn("unobtainium", text)
        self.assertIn("'NOPE' is not in the tag manifest", text)
        self.assertIn("not contiguous", text)
        self.assertIn("zero vector", text)

    def test_unknown_keys_are_refused_not_ignored(self):
        text = str(self._refused(dict(GOOD, colour="red")))
        self.assertIn("Unknown top-level key(s): colour", text)
        config = dict(GOOD, loads=[{"target": "LOAD_FACE", "type": "force",
                                    "vector": [0, -1, 0], "direction": 1}])
        self.assertIn("unknown key(s) 'direction'", str(self._refused(config)))

    def test_symmetry_plane_misspellings_are_refused(self):
        for bad in ("XYZ", "xzz", "plane", "", 3):
            error = self._refused(dict(GOOD, symmetry_plane=bad))
            self.assertIn("symmetry_plane", str(error), bad)

    def test_unsupported_combinations_use_the_pipelines_own_refusals(self):
        config = dict(GOOD, material="benchmark_soft", analysis={"nlgeom": True},
                      loads=[{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}])
        self.assertIn("Large-deflection analysis does not yet support", str(self._refused(config)))

    def test_plastic_material_needs_the_plasticity_flag(self):
        config = dict(GOOD, material="benchmark_plastic")
        self.assertIn("plasticity", str(self._refused(config)))
        config = dict(GOOD, analysis={"plasticity": True})                      # ss304 has no curve
        self.assertIn("no plasticity curve", str(self._refused(config)))

    def test_validation_must_match_the_load(self):
        config = dict(GOOD, validation={"case": "cantilever_end_load", "target": "LOAD_FACE",
                                        "direction": 1, "force": -100.0, "length": 400.0,
                                        "width": 20.0, "height": 20.0})
        self.assertIn("disagrees with the load actually applied", str(self._refused(config)))
        self.assertIn("not implemented", str(self._refused(dict(GOOD, validation={"case": "magic"}))))

    def test_the_available_cases_message_says_where_the_tolerances_stand(self):
        """The plastic large-deflection case has a menu path (G2.8.3.a), so no PENDING / menu-path claim is made;
        the mark says 'PROVISIONAL' with all four constants set (as shipped, PREREG_2 section 4) and
        'unset' while any is None (amendment A10.2)."""
        from core import pipeline_config as cfg
        names_ = setup_config.PLASTIC_LD_TOLERANCE_CONSTANTS
        self.assertTrue(all(getattr(cfg, n) is not None for n in names_))   # as shipped: set, PROVISIONAL
        text = str(self._refused(dict(GOOD, validation={"case": "magic"})))
        self.assertIn("cantilever_plastic_large_deflection (tolerances PROVISIONAL)", text)
        self.assertNotIn("PENDING", text)                                   # refusal message: no stale claim
        self.assertNotIn("menu path", text)
        with mock.patch.multiple(cfg, **{n: None for n in names_}):
            self.assertIn("cantilever_plastic_large_deflection (tolerances unset)",
                          setup_config.available_cases_text())
            self.assertNotIn("PENDING", setup_config.available_cases_text())
            self.assertNotIn("menu path", setup_config.available_cases_text())
        with mock.patch.multiple(cfg, **{n: 0.01 for n in names_[:3]}, **{names_[3]: None}):     # one still unset
            self.assertIn("tolerances unset)", setup_config.available_cases_text())
        with mock.patch.multiple(cfg, **{n: 0.01 for n in names_}):
            self.assertIn("(tolerances PROVISIONAL)", setup_config.available_cases_text())

    def test_an_existing_run_is_never_overwritten(self):
        setup_config.write_run_from_config(self.project, "r1", GOOD)
        before = run_layout.config_file(run_layout.run_root(self.project, "r1")).read_text(encoding="utf-8")
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            setup_config.write_run_from_config(self.project, "r1", GOOD)
        self.assertIn("already exists", str(ctx.exception))
        self.assertEqual(run_layout.config_file(run_layout.run_root(self.project, "r1")).read_text(encoding="utf-8"), before)

    def test_an_invalid_run_name_is_refused(self):
        self.assertIn("Invalid run name", str(self._refused(GOOD, run="bad name")))

    def test_a_missing_or_broken_file_is_refused(self):
        with self.assertRaises(setup_config.ConfigRefused):
            setup_config.write_run_from_config_file(self.project, "r1", Path(self._tmp.name) / "none.json")
        broken = Path(self._tmp.name) / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            setup_config.write_run_from_config_file(self.project, "r1", broken)
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_the_validation_cases_match_run_py(self):
        source = (REPO / "run.py").read_text(encoding="utf-8")
        for case in setup_config.VALIDATION_CASES:
            self.assertIn(f'"{case}"', source)

    def test_every_validator_in_run_py_is_in_the_validation_cases(self):
        """The other direction: a case run.py can validate that setup_config would REFUSE is a case
        nobody can configure (found while adding cantilever_plastic_large_deflection). G5.1.2.g
        (CRITIC_PLAN C-1): run.py holds two tables, the static `validators` and MODAL_VALIDATORS (the
        cases of a modal run); VALIDATION_CASES is their union. G5.2.2.j: a third table,
        BUCKLING_VALIDATORS (the cases of a buckling run); VALIDATION_CASES is the union of the three."""
        import re
        source = (REPO / "run.py").read_text(encoding="utf-8")
        block = source.split("validators = {", 1)[1].split("\n        }", 1)[0]
        modal_block = source.split("MODAL_VALIDATORS = {", 1)[1].split("\n}", 1)[0]
        buckling_block = source.split("BUCKLING_VALIDATORS = {", 1)[1].split("\n}", 1)[0]
        in_run_py = set(re.findall(r'"([a-z0-9_]+)":', block))
        in_modal = set(re.findall(r'"([a-z0-9_]+)":', modal_block))
        in_buckling = set(re.findall(r'"([a-z0-9_]+)":', buckling_block))
        self.assertTrue(in_run_py)
        self.assertEqual(in_modal, {"modal_cantilever"})
        self.assertEqual(in_buckling, {"buckling_euler_column"})
        self.assertEqual(in_run_py | in_modal | in_buckling, set(setup_config.VALIDATION_CASES))


class SetupCommandLineTests(unittest.TestCase):
    """The real command: no prompt, a non-zero exit and ONE message listing everything."""

    def _run(self, project, run, config_path):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(
            [sys.executable, "-m", "tagging.setup_run", str(project), run, "--config", str(config_path)],
            capture_output=True, text=True, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, timeout=120)

    def test_all_fields_missing_exits_nonzero_and_lists_all_of_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            done = self._run(project, "r1", _write_json(Path(tmp), {}))
            self.assertEqual(done.returncode, 1)
            self.assertIn("material, constraints, loads", done.stdout + done.stderr)
            self.assertIn("nothing was written", done.stdout + done.stderr)
            self.assertFalse(run_layout.run_root(project, "r1").exists())

    def test_a_valid_file_exits_zero_and_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            done = self._run(project, "r1", _write_json(Path(tmp), GOOD))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertTrue(run_layout.config_file(run_layout.run_root(project, "r1")).is_file())
            self.assertIn("Written:", done.stdout)

    def test_config_without_a_run_name_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run([sys.executable, "-m", "tagging.setup_run", str(project),
                                   "--config", str(_write_json(Path(tmp), GOOD))],
                                  capture_output=True, text=True, cwd=str(REPO), env=env, timeout=120)
            self.assertEqual(done.returncode, 1)
            self.assertIn("needs the run name", done.stdout + done.stderr)


class RunRejectsBadSymmetryPlaneTests(unittest.TestCase):
    def test_a_misspelled_plane_is_refused_before_anything_runs(self):
        import run as run_module
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            run_dir = beam.write_run(project, "r1", symmetry_plane="XY")
            config = run_layout.config_file(run_dir)                           # hand-edit to a lower-case plane:
            config.write_text(config.read_text(encoding="utf-8").replace('"XY"', '"xy"'),   # it used to
                              encoding="utf-8")                          # KeyError only after the solve
            with self.assertRaises(PipelineError) as ctx:
                run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertIn("SYMMETRY_PLANE 'xy'", str(ctx.exception))
            self.assertIn("Nothing was meshed or solved", str(ctx.exception))
            # G-H.14.2.b1: a start refused before the solve now LEAVES the marker of a run not completed
            marker = run_layout.solve_failed_file(run_layout.results_dir(run_layout.run_root(project, "r1")))
            self.assertTrue(marker.read_text(encoding="utf-8").startswith("RUN NOT COMPLETED: this run was started at "))


class MeshCommandTests(unittest.TestCase):
    def _main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB):
            code = mesh_cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_default_build_prints_the_one_line_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1"])
            self.assertEqual(code, 0, err)
            self.assertRegex(out.splitlines()[0], r"^Mesh: element size [\d.]+ mm, [\d,]+ nodes, \d iteration\(s\)\.$")
            self.assertTrue(run_layout.mesh_file(run_layout.run_root(project, "r1")).is_file())
            self.assertIn("tet mesh for a linear run", out)

    def test_size_option_bypasses_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1", "--size", "8"])
            self.assertEqual(code, 0, err)
            self.assertIn("element size 8 mm", out)
            self.assertIn("1 iteration(s)", out)

    def test_size_still_passes_the_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1", "--size", "0.5"])
            self.assertEqual(code, 3)
            self.assertIn("RESOURCE STOP", err)
            self.assertFalse(run_layout.mesh_file(run_layout.run_root(project, "r1")).exists())
            code, out, err = self._main([str(project), "r1", "--size", "15"])
            self.assertEqual(code, 3)
            self.assertIn("THICKNESS CHECK", err)

    def test_target_nodes_steers_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1", "--target-nodes", "6000"])
            self.assertEqual(code, 0, err)
            nodes = int(out.split("size")[1].split("mm,")[1].split("nodes")[0].replace(",", ""))
            self.assertTrue(4200 <= nodes <= 7800, nodes)

    def test_hex_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1", "--hex", "--target-nodes", "7000"])
            self.assertEqual(code, 0, err)
            self.assertIn("Mesh (hex):", out)
            self.assertIn("divisions", out)

    def test_nonlinear_run_is_sized_for_the_nonlinear_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "nl", material="benchmark_soft", analysis={"nlgeom": True})
            code, out, err = self._main([str(project), "nl"])
            self.assertEqual(code, 0, err)
            self.assertIn("for a nonlinear run", out)

    def test_no_run_configuration_is_a_refusal_not_an_invention(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            code, out, err = self._main([str(project), "ghost"])
            self.assertEqual(code, 1)
            self.assertIn("PIPELINE ERROR", err)
            self.assertIn("never invents physical inputs", err)

    def test_size_and_target_together_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            code, out, err = self._main([str(project), "r1", "--size", "5", "--target-nodes", "9000"])
            self.assertEqual(code, 1)
            self.assertIn("not both", err)

    def test_a_missing_project_and_bad_numbers_are_refused(self):
        code, out, err = self._main(["/nonexistent/project", "r1"])
        self.assertEqual(code, 1)
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            self.assertEqual(self._main([str(project), "r1", "--size", "-2"])[0], 1)
            self.assertEqual(self._main([str(project), "r1", "--target-nodes", "0"])[0], 1)

    def test_the_command_is_reachable_through_fea(self):
        import cli
        with mock.patch.object(cli, "resolve_project", return_value="beamcopy"), \
             mock.patch.object(cli, "execute_module", return_value=0) as execute:
            code = cli.main(["mesh", "beam", "run_01", "--target-nodes", "9000"])
        self.assertEqual(code, 0)
        execute.assert_called_once_with(
            "tools.mesh_cli", [cli.project_path("beamcopy"), "run_01", "--target-nodes", "9000"])

    def test_the_real_command_runs_without_a_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run([sys.executable, "-m", "tools.mesh_cli", str(project), "r1", "--size", "8"],
                                  capture_output=True, text=True, cwd=str(REPO), env=env,
                                  stdin=subprocess.DEVNULL, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("Mesh: element size 8 mm", done.stdout)


if __name__ == "__main__":
    unittest.main()
