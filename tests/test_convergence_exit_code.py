"""
Unit tests for tools/convergence.py's handling of each solve's exit code
(roadmap item 29). run.run(), the mesh build and the base run's mesh state are
replaced by stand-ins, so no Gmsh or CalculiX is involved: each stand-in solve
writes a minimal parsed_results.npz and returns the exit code the test chooses.

Run with:
    python -m unittest tests.test_convergence_exit_code -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from tests import _project_builder as builder
from tools import convergence

BASE_RUN = "base"


def _make_project(root: Path) -> Path:
    project = root / "proj"
    run_dir = run_layout.run_root(project, BASE_RUN)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text('MATERIAL = "ss304"\n', encoding="utf-8")
    builder.install_tags(run_dir)
    return project


def _fake_run(exit_codes: dict[float, int]):
    """A stand-in for run.run(): writes results for the persisted run and
    returns the exit code chosen for its element size."""
    def fake(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        size = run_layout.child_size(run_name)
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        run_layout.raw_of_results(results).mkdir(parents=True, exist_ok=True)
        nodes = int(1000 / size)
        np.savez(run_layout.parsed_results_file(results),
                 node_ids=np.arange(nodes), disp_magnitude=np.full(nodes, 10.0 + 1.0 / size))
        return exit_codes.get(size, 0)
    return fake


def _study(project: Path, sizes: list[float], exit_codes: dict[float, int]):
    with mock.patch("run.run", side_effect=_fake_run(exit_codes)), \
         mock.patch("tools.mesh_menu.build_run_mesh"), \
         mock.patch("meshing.mesh_run_state.load_state", return_value={"element_size": 3.5, "mesher_type": "tet"}):
        return convergence.run_convergence_study(project, BASE_RUN, sizes)


def _manifest(project: Path) -> dict:
    return json.loads(run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN)).read_text())


class ConvergenceExitCodeTests(unittest.TestCase):

    def test_exit_code_two_is_not_recorded_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], {4.0: 2})
            manifest = _manifest(project)
            self.assertEqual([r["element_size"] for r in manifest["records"]], [5.0, 3.0])
            self.assertEqual([s["size"] for s in manifest["sizes"]], [5.0, 3.0])
            self.assertEqual([r["element_size"] for r in outcome["records"]], [5.0, 3.0])
            self.assertEqual(outcome["failed"], [
                {"element_size": 4.0, "run_name": run_layout.child_ref(BASE_RUN, 4), "exit_code": 2}])
            # The failed run folder is kept for inspection.
            self.assertTrue(run_layout.run_root(project, run_layout.child_ref(BASE_RUN, 4)).is_dir())
            text = convergence.failure_summary(outcome["failed"])
            self.assertIn("4 mm  exit code 2", text)

    def test_command_line_returns_failure_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            with mock.patch("run.run", side_effect=_fake_run({3.0: 2})), \
                 mock.patch("tools.mesh_menu.build_run_mesh"), \
                 mock.patch("meshing.mesh_run_state.load_state",
                            return_value={"element_size": 3.5, "mesher_type": "tet"}), \
                 mock.patch("core.logging_setup.setup_logging"):
                code = convergence.main([str(project), BASE_RUN, "--sizes", "5,4,3"])
            self.assertEqual(code, 2)

    def test_failed_resolve_drops_the_old_entry_for_that_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            _study(project, [5.0, 4.0, 3.0], {})
            outcome = _study(project, [4.0], {4.0: 2})
            sizes = [r["element_size"] for r in _manifest(project)["records"]]
            self.assertEqual(sizes, [5.0, 3.0])
            self.assertEqual(len(outcome["failed"]), 1)

    def test_all_failed_with_no_record_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0], {5.0: 2, 4.0: 2})
            self.assertFalse(run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN)).exists())
            self.assertEqual(outcome["records"], [])
            self.assertEqual(len(outcome["failed"]), 2)

    def test_exit_code_zero_records_every_size(self):
        # Written so that it also passes against the code before item 29
        # (outcome.get), proving zero-exit behaviour is unchanged.
        with tempfile.TemporaryDirectory() as tmp:
            project = _make_project(Path(tmp))
            outcome = _study(project, [5.0, 4.0, 3.0], {})
            manifest = _manifest(project)
            self.assertEqual(outcome.get("failed", []), [])
            self.assertEqual(sorted(manifest), ["base_element_size", "created_at",
                                                "displacement_extrapolation",
                                                "displacement_extrapolation_reason", "plots",
                                                "records", "run_name", "sizes",
                                                "stress_extrapolation",
                                                "stress_extrapolation_reason", "updated_at"])
            self.assertEqual(manifest["records"], [
                {"element_size": s, "run_name": run_layout.child_ref(BASE_RUN, s),
                 "nodes": int(1000 / s), "max_displacement": 10.0 + 1.0 / s,
                 "peak_mises": None, "peak_node": None, "peak_on_boundaries": None}
                for s in (5.0, 4.0, 3.0)])
            self.assertEqual(manifest["sizes"], [
                {"size": s, "run_name": run_layout.child_ref(BASE_RUN, s)} for s in (5.0, 4.0, 3.0)])
            self.assertEqual(manifest["displacement_extrapolation"],
                             convergence.richardson_extrapolate(
                                 [5.0, 4.0, 3.0], [10.0 + 1.0 / s for s in (5.0, 4.0, 3.0)]))
            self.assertEqual(outcome["report"], convergence.build_report(manifest["records"]))


if __name__ == "__main__":
    unittest.main()
