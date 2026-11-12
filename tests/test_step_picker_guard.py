"""The native STEP-file picker opens only when a human is at a terminal.

Refused when FEA_NO_GUI is set (any non-empty value) or when stdin is not a terminal; for a
(mocked) terminal with FEA_NO_GUI unset the platform picker is called unchanged. The real
picker is never run: subprocess.run and the platform functions are mocked.

Run with:
    python -m unittest tests.test_step_picker_guard -v
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core.logging_setup import PipelineError


class _Stdin:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


def _env_without_flag():
    env = dict(os.environ)
    env.pop("FEA_NO_GUI", None)
    return mock.patch.dict(os.environ, env, clear=True)


class SuiteEnvTests(unittest.TestCase):
    def test_the_suite_runs_with_fea_no_gui_set(self):
        self.assertTrue(os.environ.get("FEA_NO_GUI"))

    def test_an_unmocked_picker_fails_loudly_and_launches_nothing(self):
        with mock.patch("subprocess.run") as run, \
                mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            with self.assertRaises(PipelineError):
                cli._ask_for_step_file()
        run.assert_not_called()


class GuardTests(unittest.TestCase):
    def check_blocked(self, expect_reason):
        with mock.patch("subprocess.run") as run, \
                mock.patch.object(cli, "_ask_for_step_file_macos") as mac, \
                mock.patch.object(cli, "_ask_for_step_file_windows") as win:
            with self.assertRaises(PipelineError) as caught:
                cli._ask_for_step_file()
        run.assert_not_called()
        mac.assert_not_called()
        win.assert_not_called()
        text = str(caught.exception)
        self.assertIn("A file picker is needed to choose the STEP file", text)
        self.assertIn("Run it from a terminal", text)
        self.assertIn("geometry", text)
        self.assertIn(expect_reason, text)

    def test_blocked_when_fea_no_gui_is_set_even_on_a_terminal(self):
        with _env_without_flag(), mock.patch.dict(os.environ, {"FEA_NO_GUI": "1"}), \
                mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            self.check_blocked("FEA_NO_GUI is set")

    def test_any_non_empty_value_blocks(self):
        for value in ("1", "0", "yes", "x"):
            with _env_without_flag(), mock.patch.dict(os.environ, {"FEA_NO_GUI": value}), \
                    mock.patch.object(cli.sys, "stdin", _Stdin(True)):
                self.assertIsNotNone(cli.step_picker_refusal(), value)

    def test_an_empty_value_does_not_block_on_a_terminal(self):
        with _env_without_flag(), mock.patch.dict(os.environ, {"FEA_NO_GUI": ""}), \
                mock.patch.object(cli.sys, "stdin", _Stdin(True)):
            self.assertIsNone(cli.step_picker_refusal())

    def test_blocked_when_stdin_is_not_a_terminal(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(False)):
            self.check_blocked("standard input is not a terminal")

    def test_blocked_when_stdin_has_no_isatty(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", object()):
            self.assertIn("not a terminal", cli.step_picker_refusal())

    def test_a_terminal_with_the_flag_unset_calls_the_picker_unchanged(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(True)), \
                mock.patch.object(cli.sys, "platform", "darwin"), \
                mock.patch.object(cli, "_ask_for_step_file_macos",
                                  return_value="/x/a.step") as mac:
            self.assertEqual(cli._ask_for_step_file(), "/x/a.step")
        mac.assert_called_once_with()

    def test_the_macos_osascript_call_is_byte_identical(self):
        fake = mock.Mock(returncode=0, stdout="/x/a.step\n")
        with mock.patch("subprocess.run", return_value=fake) as run:
            self.assertEqual(cli._ask_for_step_file_macos(), "/x/a.step")
        run.assert_called_once_with(
            ["osascript", "-e",
             'POSIX path of (choose file with prompt "Choose a STEP file for this project" '
             'of type {"public.data"})'],
            capture_output=True, text=True, check=False)

    def test_windows_branch_is_also_behind_the_guard(self):
        with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(True)), \
                mock.patch.object(cli.sys, "platform", "win32"), \
                mock.patch.object(cli, "_ask_for_step_file_windows",
                                  return_value=None) as win:
            self.assertIsNone(cli._ask_for_step_file())
        win.assert_called_once_with()
        with mock.patch.object(cli.sys, "platform", "win32"), \
                mock.patch.object(cli, "_ask_for_step_file_windows") as win:
            with self.assertRaises(PipelineError):
                cli._ask_for_step_file()
        win.assert_not_called()


class FeaNewTests(unittest.TestCase):
    def test_fea_new_is_refused_before_any_project_is_made(self):
        with tempfile.TemporaryDirectory() as tmp:
            projects = Path(tmp) / "projects"
            out = io.StringIO()
            with mock.patch.object(cli, "PROJECTS_DIR", projects), \
                    mock.patch("subprocess.run") as run, redirect_stdout(out):
                code = cli.main(["new", "pj"])
            run.assert_not_called()
            self.assertEqual(code, 2)
            self.assertFalse(projects.exists())
            self.assertIn("A file picker is needed to choose the STEP file", out.getvalue())

    def test_fea_new_on_a_terminal_still_creates_and_asks(self):
        with tempfile.TemporaryDirectory() as tmp:
            projects = Path(tmp) / "projects"
            projects.mkdir()
            with _env_without_flag(), mock.patch.object(cli.sys, "stdin", _Stdin(True)), \
                    mock.patch.object(cli, "PROJECTS_DIR", projects), \
                    mock.patch.object(cli, "pick_and_copy_step_file") as pick, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["new", "pj"]), 0)
            pick.assert_called_once_with(projects / "pj" / "geometry")


if __name__ == "__main__":
    unittest.main()
