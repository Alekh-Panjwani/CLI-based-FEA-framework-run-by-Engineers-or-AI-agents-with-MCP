"""
run_summary.txt: written at the end of every run, whatever the outcome, and
even when a later step (VTU export, report generation) fails.

Run with:
    python -m unittest tests.test_run_summary -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from tools import mesh_menu

from tests import _project_builder as beam

GENTLE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]
OVERLOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5000.0, 0.0]}]


class RunSummaryTests(unittest.TestCase):
    def _prepared(self, tmp, loads):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1", loads=loads)
        mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
        return project, run_layout.summary_file(run_layout.run_root(project, "r1"))

    def _run(self, project, **kwargs):
        with mock.patch("sys.stdout"):
            return run_module.run(project, "r1", export_vtu=False, quiet=True, **kwargs)

    def test_summary_after_a_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, GENTLE)
            self.assertEqual(self._run(project), 0)
            text = path.read_text(encoding="utf-8")
            for needed in ("RUN SUMMARY", "Exit code   : 0", "COMPLETED - result trusted",
                           "Resource check", "linear static", "ss304", "LOAD_FACE",
                           "FIXED_END", "Mesh type     : tet", "Element size  : 10",
                           "Node count", "Solver time", "Peak memory",
                           "Peak displacement", "Peak von Mises", "Peak away from constraints",
                           "Yield ratio", "BALANCED", "not requested", "WARNINGS"):
                self.assertIn(needed, text)

    def test_summary_after_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, OVERLOAD)
            self.assertEqual(self._run(project), 2)
            text = path.read_text(encoding="utf-8")
            self.assertIn("Exit code   : 2", text)
            self.assertIn("RESULT NOT TRUSTED", text)
            self.assertIn("Not trusted : the peak stress exceeds the yield", text)
            self.assertIn("EXCEEDS YIELD", text)            # the banner is recorded

    def test_summary_after_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, GENTLE)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000):
                with self.assertRaises(policy.ResourceStop):
                    self._run(project)
            text = path.read_text(encoding="utf-8")
            self.assertIn("Exit code   : 3", text)
            self.assertIn("RESOURCE STOP", text)
            self.assertIn("NODE CEILING EXCEEDED", text)
            self.assertIn("no result was produced", text)

    def test_summary_after_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, GENTLE)
            run_layout.mesh_file(run_layout.run_root(project, "r1")).unlink()
            with self.assertRaises(PipelineError):
                self._run(project)
            text = path.read_text(encoding="utf-8")
            self.assertIn("Exit code   : 1", text)
            self.assertIn("ERROR", text)

    def test_summary_written_when_the_vtu_export_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, GENTLE)
            with mock.patch("viewing.vtu_export.frd_to_vtu", side_effect=PipelineError("vtu broke")), \
                 mock.patch("sys.stdout"):
                with self.assertRaises(PipelineError):
                    run_module.run(project, "r1", export_vtu=True, quiet=True)
            self.assertIn("vtu broke", path.read_text(encoding="utf-8"))

    def test_a_failing_report_changes_neither_the_exit_code_nor_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, path = self._prepared(tmp, GENTLE)
            with mock.patch("viewing.vtu_export.frd_to_vtu"), \
                 mock.patch.object(run_module, "_write_report", side_effect=RuntimeError("no gl")), \
                 mock.patch("sys.stdout"):
                code = run_module.run(project, "r1", export_vtu=True, quiet=True, report=True)
            self.assertEqual(code, 0)
            text = path.read_text(encoding="utf-8")
            self.assertIn("HTML report NOT written: no gl", text)
            self.assertIn("COMPLETED - result trusted", text)
            self.assertIn("WARNING: HTML report not written: no gl", text)


if __name__ == "__main__":
    unittest.main()
