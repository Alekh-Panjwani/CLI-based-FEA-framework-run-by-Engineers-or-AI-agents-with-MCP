"""
Unit tests for cli._ensure_vtu() / cli._vtu_field_choices(): the results
menus create a missing .vtu from the .frd instead of crashing.

Run with:
    python -m unittest tests.test_vtu_recovery -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from core.logging_setup import PipelineError

JOB = "proj_r1"


class VtuRecoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.results = run_layout.results_dir(run_layout.run_root(self.root / "proj", "r1"))
        self.results.mkdir(parents=True)
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _call(self, fn=None):
        out = io.StringIO()
        with redirect_stdout(out):
            result = (fn or cli._ensure_vtu)("proj", "r1")
        return result, out.getvalue()

    def _fake_convert(self, frd_path):
        # like the real converter: written next to the .frd, in results/raw
        vtu = Path(frd_path).with_suffix(".6.vtu")
        vtu.write_text("x")
        return vtu

    def test_missing_vtu_is_created_and_field_choices_returned(self):
        run_layout.ensure_parent(run_layout.frd_file(self.results, JOB)).write_text("frd")
        spec = mock.Mock(key="PEEQ", label="Plastic strain")
        mesh = mock.Mock()
        mesh.point_data.keys.return_value = ["PEEQ"]
        with mock.patch("viewing.vtu_export.frd_to_vtu", side_effect=self._fake_convert) as conv, \
             mock.patch("pyvista.read", return_value=mesh), \
             mock.patch("viewing.fields.available_fields", return_value=[spec]):
            choices, text = self._call(cli._vtu_field_choices)
        conv.assert_called_once()
        self.assertTrue((run_layout.raw_of_results(self.results) / f"{JOB}.6.vtu").is_file())
        self.assertEqual([k for k, _ in choices], ["PEEQ"])
        self.assertEqual(text.count("view file for this run is missing"), 1)
        self.assertNotIn("Traceback", text)

    def test_existing_vtu_does_not_convert(self):
        existing = run_layout.ensure_parent(run_layout.raw_of_results(self.results) / f"{JOB}.6.vtu")
        existing.write_text("x")
        with mock.patch("viewing.vtu_export.frd_to_vtu") as conv:
            path, text = self._call()
        conv.assert_not_called()
        self.assertEqual(path, existing)
        self.assertEqual(text, "")

    def test_no_frd_gives_manual_command_without_traceback(self):
        with mock.patch("viewing.vtu_export.frd_to_vtu") as conv:
            path, text = self._call(cli._vtu_field_choices)
        conv.assert_not_called()
        self.assertEqual(path, [])
        self.assertIn(f"python view.py {cli._shown(cli.project_path('proj'))} r1 --export-vtu", text)
        self.assertNotIn("Traceback", text)

    def test_solve_failed_marker_blocks_conversion(self):
        run_layout.ensure_parent(run_layout.frd_file(self.results, JOB)).write_text("frd")
        run_layout.ensure_parent(run_layout.solve_failed_file(self.results)).write_text("boom")
        with mock.patch("viewing.vtu_export.frd_to_vtu") as conv:
            path, text = self._call()
        conv.assert_not_called()
        self.assertIsNone(path)
        # G-H.14.2.b1: the menu prints the marker's OWN text, then the one fixed line
        self.assertIn("boom\n  Nothing of this run is shown or converted until a solve completes.", text)
        self.assertEqual(list(run_layout.raw_of_results(self.results).glob("*.vtu")), [])

    def test_conversion_error_is_plain_message(self):
        run_layout.ensure_parent(run_layout.frd_file(self.results, JOB)).write_text("frd")
        with mock.patch("viewing.vtu_export.frd_to_vtu", side_effect=PipelineError("no converter")):
            path, text = self._call(cli._vtu_field_choices)
        self.assertEqual(path, [])
        self.assertIn("no converter", text)
        self.assertIn(f"python view.py {cli._shown(cli.project_path('proj'))} r1 --export-vtu", text)
        self.assertNotIn("Traceback", text)


if __name__ == "__main__":
    unittest.main()
