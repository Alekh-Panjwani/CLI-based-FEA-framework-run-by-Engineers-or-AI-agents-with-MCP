"""results/raw/: solver files, logs and machine state go there; results/ keeps what a person reads.

Covers: the real solve (solver runs in results/raw/, the .vtu/.pvd end up in results/), the move after
ccx2paraview, and the "has results" / edit-block / leftover-folder rules at the new layout.

Run with:
    python -m unittest tests.test_results_raw -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from tagging import run_record
from tools import mesh_cli
from viewing import vtu_export

from tests import _project_builder as beam

# what a person reads or uses stays directly in results/
READABLE = {"summary.txt", "equilibrium.txt", "solve_report.json", "parsed_results.npz", "validation.txt",
            "validation_report.json", "plasticity_report.json", "symmetry.txt", "SOLVE_FAILED.txt"}


def _results_with(tmp: str, *names: str, in_raw: bool = True) -> Path:
    run_dir = run_layout.run_root(beam.make_project(Path(tmp), "proj"), "r1")
    folder = run_layout.raw_dir(run_dir) if in_raw else run_layout.results_dir(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("x")
    return run_dir


class RealSolveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        project = beam.make_project(Path(cls._tmp.name), "proj", previous_run="t0")
        with redirect_stdout(io.StringIO()):
            mesh_cli.run([str(project), "t0", "--size", "10"])
            cls.code = run_module.run(project, "t0", export_vtu=True, quiet=True, report=False)
        cls.run_dir = run_layout.run_root(project, "t0")
        cls.results = run_layout.results_dir(cls.run_dir)
        cls.raw = run_layout.raw_dir(cls.run_dir)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def names(self, folder):
        return sorted(p.name for p in folder.iterdir() if p.is_file())

    def test_the_solve_succeeded(self):
        self.assertEqual(self.code, 0)

    def test_solver_files_are_in_raw(self):
        raw = self.names(self.raw)
        for suffix in (".inp", ".frd", ".dat", ".sta"):
            self.assertTrue(any(n.endswith(suffix) for n in raw), (suffix, raw))
        self.assertTrue(any(n.endswith("_solver.log") for n in raw), raw)
        self.assertTrue(any(n.startswith("pipeline_") and n.endswith(".log") for n in raw), raw)

    def test_results_keeps_only_readable_files_and_vtu(self):
        for name in self.names(self.results):
            self.assertTrue(name in READABLE or name.endswith((".vtu", ".pvd")), name)
        self.assertTrue(any(n.endswith(".vtu") for n in self.names(self.results)))
        for suffix in (".inp", ".frd", ".dat", ".sta", ".cvg", ".12d", ".log", "spooles.out"):
            self.assertFalse([n for n in self.names(self.results) if n.endswith(suffix)], suffix)

    def test_no_vtu_or_pvd_is_left_in_raw(self):
        self.assertEqual([n for n in self.names(self.raw) if n.endswith((".vtu", ".pvd"))], [])

    def test_the_run_root_holds_only_the_config_the_summary_and_folders(self):
        names = sorted(p.name for p in self.run_dir.iterdir())
        self.assertEqual(names, ["mesh", "results", "run_config.py", "run_summary.txt", "setup"])

    def test_no_bytecode_folder_in_the_run(self):
        self.assertEqual(list(self.run_dir.rglob("__pycache__")), [])


class ConversionMovesOutputsTests(unittest.TestCase):
    def test_vtu_and_pvd_are_moved_from_raw_to_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _results_with(tmp, "proj_r1.frd")
            frd = run_layout.frd_file(run_layout.results_dir(run_dir), "proj_r1")

            class FakeConverter:
                def __init__(self, frd_name, formats):
                    self.name = Path(frd_name)

                def run(self):
                    for suffix in (".1.vtu", ".2.vtu", ".pvd"):
                        self.name.with_suffix(suffix).write_text("x")

            with mock.patch("ccx2paraview.Converter", FakeConverter), \
                 mock.patch.object(vtu_export, "_patch_ccx2paraview_principal_stress"):
                vtu = vtu_export.frd_to_vtu(frd)
            results = run_layout.results_dir(run_dir)
            self.assertEqual(vtu, results / "proj_r1.2.vtu")
            self.assertEqual(sorted(p.name for p in results.iterdir() if p.is_file()),
                             ["proj_r1.1.vtu", "proj_r1.2.vtu", "proj_r1.pvd"])
            self.assertEqual(sorted(p.name for p in run_layout.raw_dir(run_dir).iterdir()), ["proj_r1.frd"])


class DepthDependentCodeTests(unittest.TestCase):
    def test_the_solve_time_estimate_finds_a_solved_neighbour_through_raw(self):
        from solving import solve_runner
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.bare_project(Path(tmp), "proj")
            neighbour = run_layout.run_root(project, "solved")
            this = run_layout.run_root(project, "new")
            for folder in (neighbour, this):
                run_layout.ensure_parent(run_layout.mesh_file(folder)).write_bytes(b"x" * 1000)
            log = run_layout.ensure_parent(
                run_layout.solver_log_file(run_layout.results_dir(neighbour), "proj_solved"))
            log.write_text("elapsed seconds: 2.0\n")
            estimate = solve_runner._estimate_from_other_runs(
                run_layout.results_dir(this), run_layout.mesh_file(this))
            self.assertEqual(estimate, (2.0, "proj/runs/solved"))

    def test_the_run_of_a_raw_folder(self):
        self.assertEqual(run_layout.run_of_raw(Path("/w/projects/p/runs/r/results/raw")), Path("/w/projects/p/runs/r"))


class HasResultsRuleTests(unittest.TestCase):
    def test_a_partial_frd_with_a_sta_counts_as_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _results_with(tmp, "proj_r1.frd", "proj_r1.sta")
            self.assertTrue(run_record.run_has_results(run_dir))
            with self.assertRaises(PipelineError) as ctx:
                run_record.refuse_tag_edit_if_results(run_dir)
            self.assertIn("This run has results", str(ctx.exception))

    def test_a_failed_run_with_only_inp_and_dat_has_no_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _results_with(tmp, "proj_r1.inp", "proj_r1.dat")
            self.assertFalse(run_record.run_has_results(run_dir))
            run_record.refuse_tag_edit_if_results(run_dir)      # editable: no error

    def test_an_frd_at_the_old_place_is_not_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _results_with(tmp, "proj_r1.frd", in_raw=False)
            self.assertFalse(run_record.run_has_results(run_dir))

    def test_the_leftover_rule_treats_a_raw_folder_as_a_real_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.bare_project(Path(tmp), "proj")
            leftover = run_layout.run_root(project, "left")
            run_layout.setup_dir(leftover).mkdir(parents=True)
            self.assertTrue(run_record.is_leftover_run_folder(leftover))
            run_layout.raw_dir(leftover).mkdir(parents=True)
            self.assertFalse(run_record.is_leftover_run_folder(leftover))


if __name__ == "__main__":
    unittest.main()
