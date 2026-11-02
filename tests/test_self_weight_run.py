"""
Real solves through run.py for the two self-weight validators (L1.2 Session B, B1): the
data path from GRAVITY in run_config.py to the validator and validation_report.json.
These are Smoke-size solves on a coarse mesh and say nothing about convergence: a PASS
here is DIRECTION ONLY, and the validators' tolerances are PROVISIONAL.

Run with:
    python -m unittest tests.test_self_weight_run -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from tagging.setup_run import render_config
from tests import _project_builder as beam


class SelfWeightRunTests(unittest.TestCase):
    def _solve(self, gravity_source, validation_source, loads=(), size=8.0):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(
                material="ss304", constraints=beam.FIXED, loads=list(loads), project="beamcopy",
                run_name="r1", validation_source=validation_source) + gravity_source
            beam.write_run_text(project, "r1", text)
            from tools import mesh_menu
            mesh_menu.build_run_mesh(project, "r1", "tet", size)
            error = None
            code = None
            with mock.patch("sys.stdout"):
                try:
                    code = run_module.run(project, "r1", export_vtu=False, quiet=True)
                except PipelineError as exc:
                    error = str(exc)
            results = run_layout.results_dir(run_layout.run_root(project, "r1"))
            data = text_out = None
            validation_file = run_layout.validation_report_file(results)
            if validation_file.is_file():
                data = json.loads(validation_file.read_text(encoding="utf-8"))
            vtxt = run_layout.validation_file(results)
            if vtxt.is_file():
                text_out = vtxt.read_text(encoding="utf-8")
            return code, error, data, text_out

    def test_cantilever_self_weight_runs_end_to_end(self):
        code, error, data, text = self._solve(
            'GRAVITY = {"direction": [0, -1, 0]}\n',
            'VALIDATION = {"case": "cantilever_self_weight", "target": "LOAD_FACE"}\n')
        self.assertIsNone(error)
        self.assertIsNotNone(data, "validation_report.json was not written")
        self.assertEqual(data["case"], "cantilever_self_weight")
        self.assertIn(data["status"], ("PASS", "FAIL"))
        self.assertGreater(data["checks"][0]["simulated"], 0.0)          # deflects along gravity
        self.assertEqual(code == 0, data["status"] == "PASS" and "DOES NOT BALANCE" not in text)
        self.assertIn("ANALYTICAL VALIDATION (self-weight)", text)

    def test_hanging_bar_runs_end_to_end(self):
        code, error, data, text = self._solve(
            'GRAVITY = {"direction": [1, 0, 0]}\n',
            'VALIDATION = {"case": "hanging_bar_self_weight"}\n')
        self.assertIsNone(error)
        self.assertEqual(data["case"], "hanging_bar_self_weight")
        reaction = data["checks"][0]
        self.assertLess(reaction["simulated"], 0.0)                      # reaction opposes gravity
        self.assertLess(reaction["relative_error"], 1e-3)                # corrected reaction == -W
        self.assertEqual(len(data["stress_slabs"]), 17)

    def test_hanging_bar_with_transverse_gravity_is_refused_after_the_solve(self):
        code, error, data, text = self._solve(
            'GRAVITY = {"direction": [0, -1, 0]}\n',
            'VALIDATION = {"case": "hanging_bar_self_weight"}\n')
        self.assertIn("refused after the solve", error)
        self.assertIn("long axis", error)


if __name__ == "__main__":
    unittest.main()
