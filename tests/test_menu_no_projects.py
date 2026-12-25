"""The main menu with no projects: it still opens, offers "Create a new project", and
creates the folder on demand. The headless commands keep their messages and exit codes.
The STEP file picker (a native dialog) is replaced by a stub; nothing else is.

Run with:
    python -m unittest tests.test_menu_no_projects -v
"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
import cli
from tests._scripted import typed


class NoProjectsMenuTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        # The menu's create step is guarded like `fea new` (chunk 7a). These tests exercise the creation
        # path as a human at a terminal would see it, so the guard is mocked to "a terminal, no flag";
        # the refusal itself is tested in tests/test_menu_entry_notes.py.
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "step_picker_refusal", lambda: None),
                        mock.patch.object(cli, "_ask_for_step_file", lambda: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def check_menu_opens(self):
        with typed("/q") as (_, out), self.assertRaises(SystemExit) as caught:
            cli.interactive()
        self.assertEqual(caught.exception.code, 0)
        text = out.getvalue()
        self.assertNotIn("No projects found", text)
        self.assertIn("1. Create a new project", text)
        self.assertIn("  OTHERS\n   2. Connect an AI program (MCP)\n", text)
        self.assertNotIn("3.", text)
        self.assertIn("/q quit", text)
        self.assertNotIn("/b back", text)

    def test_the_menu_opens_with_an_empty_projects_folder(self):
        self.projects.mkdir()
        self.check_menu_opens()

    def test_the_menu_opens_with_a_missing_projects_folder(self):
        self.check_menu_opens()
        self.assertFalse(self.projects.exists())     # opening the menu creates nothing

    def test_end_of_input_quits_cleanly(self):
        with typed() as (_, out), self.assertRaises(SystemExit) as caught:
            cli.interactive()
        self.assertEqual(caught.exception.code, 0)

    def test_create_makes_the_project_and_the_missing_folder(self):
        # Create, the name, then /q at the next main-menu screen.
        with typed("1", "first", "/q") as (_, out), self.assertRaises(SystemExit):
            cli.interactive()
        project = self.projects / "first"
        self.assertTrue((project / "project_config.py").is_file())
        self.assertTrue((project / "geometry").is_dir())
        self.assertTrue(run_layout.runs_dir(project).is_dir())
        text = out.getvalue()
        self.assertIn(f"Created {cli.PROJECTS_DIR / 'first'}", text)
        self.assertIn("first", text.split(f"Created {cli.PROJECTS_DIR / 'first'}")[1])  # listed afterwards

    def test_both_menu_states_call_the_same_create_function(self):
        calls = []
        with mock.patch.object(cli, "new_project", lambda name: calls.append(name) or 0):
            with typed("1", "a", "/q"), self.assertRaises(SystemExit):
                cli.interactive()                       # no projects
            (self.projects / "p" / "geometry").mkdir(parents=True)
            (self.projects / "p" / "project_config.py").write_text("PROJECT_NAME='p'\n")
            with typed("2", "b", "/q"), self.assertRaises(SystemExit):
                cli.interactive()                       # one project
        self.assertEqual(calls, ["a", "b"])


class HeadlessUnchangedTests(unittest.TestCase):
    def test_list_with_no_projects_keeps_its_message_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            for make in (False, True):
                projects = Path(tmp) / ("e" if make else "m")
                if make:
                    projects.mkdir()
                out = io.StringIO()
                with mock.patch.object(cli, "PROJECTS_DIR", projects), \
                        contextlib.redirect_stdout(out):
                    code = cli.main(["list"])
                self.assertEqual(code, 1)
                self.assertEqual(out.getvalue(), f"\nNo projects in {projects}\n\n")


if __name__ == "__main__":
    unittest.main()
