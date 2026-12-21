"""
Menu parity of the headless route: a project the agent works in is listed by
./fea list, its runs appear in the menu's run listing with their summary and
report marks, run_summary.txt and the saved report can be shown or opened through
the menu's own functions, and a headless report never launches a browser.

Run with:
    python -m unittest tests.test_menu_parity -v
"""

import io
import re
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import project_files, run_layout
from tagging import setup_config
from tools import mesh_cli

from tests import _project_builder as beam

CONFIG = {"material": "ss304",
          "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
          "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}]}


def bare_project(root: Path) -> Path:
    """A project as an agent might find it: geometry and one tagged run, but no
    project_config.py (a part whose project configuration was never created)."""
    return beam.geometry_only(root, "bare", previous_run="t0")


class ProjectListingTests(unittest.TestCase):
    def test_setup_config_makes_a_bare_project_listable(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = bare_project(Path(tmp))
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
                self.assertNotIn("bare", cli.list_projects())
                with redirect_stdout(io.StringIO()):
                    setup_config.write_run_from_config(project, "t1", CONFIG)
                self.assertIn("bare", cli.list_projects())
                self.assertEqual(cli.list_runs("bare"), ["t0", "t1"])
            text = (project / "project_config.py").read_text(encoding="utf-8")
            # the same text the menu's new-project step writes
            self.assertEqual(text, project_files.project_config_text("bare"))

    def test_a_refused_config_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = bare_project(Path(tmp))
            with self.assertRaises(setup_config.ConfigRefused):
                setup_config.write_run_from_config(project, "t1", {})
            self.assertFalse((project / "project_config.py").exists())
            self.assertEqual(sorted(p.name for p in run_layout.runs_dir(project).iterdir()), ["t0"])

    def test_fea_mesh_also_creates_what_the_menu_needs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = bare_project(Path(tmp))
            with redirect_stdout(io.StringIO()):
                setup_config.write_run_from_config(project, "t1", CONFIG)
            (project / "project_config.py").unlink()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(mesh_cli.run([str(project), "t1", "--size", "10"]), 0)
            self.assertTrue((project / "project_config.py").is_file())

    def test_existing_project_config_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = bare_project(Path(tmp))
            (project / "project_config.py").write_text("PROJECT_NAME = 'mine'\n", encoding="utf-8")
            self.assertEqual(project_files.ensure_project_files(project), [])
            self.assertIn("mine", (project / "project_config.py").read_text(encoding="utf-8"))


class MenuFunctionTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises an opener path
        # (opener mocked), which FEA_NO_GUI now refuses (G2.38.2.a).
        import os
        _patch = mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def _solved(self, tmp, report=False):
        project = beam.make_project(Path(tmp), previous_run="t0")
        setup_config.write_run_from_config(project, "t1", CONFIG)
        with redirect_stdout(io.StringIO()):
            mesh_cli.run([str(project), "t1", "--size", "10"])
            code = run_module.run(project, "t1", export_vtu=report, quiet=True, report=report)
        self.assertEqual(code, 0)
        return project

    def test_run_listing_marks_summary_and_the_summary_can_be_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._solved(tmp)
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
                marks = cli.run_marks("beamcopy", "t1")
                self.assertEqual(marks, ["meshed", "solved", "summary"])
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertTrue(cli.show_run_summary("beamcopy", "t1"))
                self.assertIn("RUN SUMMARY", out.getvalue())
                self.assertIn("COMPLETED - result trusted", out.getvalue())
                self.assertFalse(cli.open_saved_report("beamcopy", "t1", opener=lambda u: None))

    def test_show_summary_of_a_run_without_one_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "old")
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertFalse(cli.show_run_summary("beamcopy", "old"))
                self.assertIn("no run_summary.txt", out.getvalue())

    def test_menu_offers_summary_and_saved_report_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._solved(tmp)
            run_layout.ensure_parent(run_layout.report_file(run_layout.run_root(project, "t1"), "t1")).write_text("<html></html>", encoding="utf-8")
            seen = {}

            def fake_choose(prompt, options, **kwargs):
                seen["keys"] = [k for k, _ in options]
                return None            # leave the menu at once

            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                 mock.patch.object(cli, "choose", side_effect=fake_choose):
                cli.run_menu("beamcopy", "t1")      # the entries moved onto the run screen
            self.assertIn("summary", seen["keys"])
            self.assertIn("open_report", seen["keys"])
            self.assertIn("report", seen["keys"])

    def test_saved_report_opens_through_the_menu_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._solved(tmp)
            path = run_layout.ensure_parent(run_layout.report_file(run_layout.run_root(project, "t1"), "t1"))
            path.write_text("<html></html>", encoding="utf-8")
            opened = []
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.open_saved_report("beamcopy", "t1", opener=opened.append), path)
                self.assertIn("report", cli.run_marks("beamcopy", "t1"))
            self.assertEqual(len(opened), 1)
            self.assertTrue(opened[0].startswith("file://"))


class NoBrowserTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises an opener path
        # (opener mocked), which FEA_NO_GUI now refuses (G2.38.2.a).
        import os
        _patch = mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def test_headless_report_writes_the_file_and_launches_no_browser(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("viewing.report_writer.webbrowser.open") as opener:
                project = beam.make_project(Path(tmp), previous_run="t0")
                setup_config.write_run_from_config(project, "t1", CONFIG)
                with redirect_stdout(io.StringIO()):
                    mesh_cli.run([str(project), "t1", "--size", "10"])
                    code = run_module.run(project, "t1", export_vtu=True, quiet=True, report=True)
            self.assertEqual(code, 0)
            run_dir = run_layout.run_root(project, "t1")
            self.assertTrue(run_layout.report_file(run_dir, "t1").is_file())
            self.assertTrue(run_layout.report_data_file(run_dir, "t1").is_file())
            report_folder = run_dir / "report"
            self.assertEqual(run_layout.report_file(run_dir, "t1").parent, report_folder)
            self.assertEqual(run_layout.report_data_file(run_dir, "t1").parent, report_folder)
            self.assertEqual(sorted(p.name for p in run_dir.glob("report_*")), [])
            self.assertEqual(sorted(p.name for p in run_layout.results_dir(run_dir).glob("report_*")), [])
            html_text = run_layout.report_file(run_dir, "t1").read_text(encoding="utf-8")
            for source in re.findall(r'src="([^"]+)"', html_text):
                if "://" not in source and not source.startswith("data:"):
                    self.assertTrue((report_folder / source).is_file(), source)
            opener.assert_not_called()
            self.assertIn("written without opening a browser",
                          run_layout.summary_file(run_dir).read_text(encoding="utf-8"))

    def test_the_menu_report_path_still_opens_the_browser(self):
        # view.py without --no-open is what the menu's "Generate report" runs
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="t0")
            setup_config.write_run_from_config(project, "t1", CONFIG)
            with redirect_stdout(io.StringIO()):
                mesh_cli.run([str(project), "t1", "--size", "10"])
                run_module.run(project, "t1", export_vtu=True, quiet=True, report=False)
            import view
            with mock.patch("viewing.report_writer.webbrowser.open") as opener, \
                 redirect_stdout(io.StringIO()):
                view.main([str(project), "t1", "--report", "--fields", "S_Mises,U"])
            opener.assert_called_once()
            with mock.patch("viewing.report_writer.webbrowser.open") as opener, \
                 redirect_stdout(io.StringIO()):
                view.main([str(project), "t1", "--report", "--fields", "S_Mises,U", "--no-open"])
            opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
