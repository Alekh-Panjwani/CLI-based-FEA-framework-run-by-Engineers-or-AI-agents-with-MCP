"""
`fea summary <project> [run]` and `fea open-report <project> [run]`: the terminal
routes to the menu's "Run Summary" and "Open a saved report". They call the same
functions, take the run from the project when it has exactly one, refuse an unknown
run or extra arguments loudly, and never claim "Opened" when the opener failed.
No browser is launched (webbrowser.open is mocked) and no solve is run.

Run with:
    python -m unittest tests.test_terminal_read_only -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout

from tests import _project_builder as beam

SUMMARY = "RUN SUMMARY\nCOMPLETED - result trusted\n"


def make(tmp, runs=("t0",), summary=(), report=()):
    project = beam.make_project(Path(tmp), previous_run=runs[0])
    for extra in runs[1:]:
        beam.write_run(project, extra)
    for name in summary:
        run_layout.ensure_parent(run_layout.summary_file(run_layout.run_root(project, name))) \
            .write_text(SUMMARY, encoding="utf-8")
    for name in report:
        run_layout.ensure_parent(run_layout.report_file(run_layout.run_root(project, name), name)) \
            .write_text("<html></html>", encoding="utf-8")
    return project


def call(tmp, argv):
    out = io.StringIO()
    with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), redirect_stdout(out):
        code = cli.main(argv)
    return code, out.getvalue()


class SummaryCommandTests(unittest.TestCase):
    def test_prints_the_file_text_and_exits_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            code, out = call(tmp, ["summary", "beamcopy", "t0"])
            self.assertEqual(code, 0)
            self.assertIn(SUMMARY.rstrip(), out)

    def test_run_omitted_with_one_run_uses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            code, out = call(tmp, ["summary", "beamcopy"])
            self.assertEqual(code, 0)
            self.assertIn("COMPLETED - result trusted", out)

    def test_run_omitted_with_two_runs_lists_them_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, runs=("t0", "t1"), summary=["t0"])
            code, out = call(tmp, ["summary", "beamcopy"])
            self.assertEqual(code, 1)
            self.assertIn("Which run?", out)
            self.assertIn("t0, t1", out)

    def test_run_without_a_summary_says_so_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp)
            code, out = call(tmp, ["summary", "beamcopy", "t0"])
            self.assertEqual(code, 1)
            self.assertIn("no run_summary.txt", out)

    def test_unknown_run_is_a_clean_message_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            code, out = call(tmp, ["summary", "beamcopy", "nosuch"])
            self.assertEqual(code, 1)
            self.assertIn("does not exist", out)
            self.assertNotIn("no run_summary.txt", out)

    def test_child_reference_goes_through_the_same_run_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            code, out = call(tmp, ["summary", "beamcopy", "t0/3mm"])
            self.assertEqual(code, 1)
            self.assertNotIn("Traceback", out)

    def test_extra_arguments_are_refused_with_usage_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            # GM.1.2.a CHANGED THIS ON PURPOSE: `summary ... --json` used to be pinned here as a
            # usage error (exit 2); it is now the JSON form (tests/test_json_surface_gm12a.py).
            # Extra arguments other than --json are still refused with usage exit 2.
            for argv in (["summary", "beamcopy", "t0", "extra"],
                         ["summary", "beamcopy", "t0", "--other"],
                         ["summary", "beamcopy", "--other"]):
                code, out = call(tmp, argv)
                self.assertEqual(code, 2, argv)
                self.assertIn("Usage:  fea summary <project> [run]", out)
                self.assertNotIn("RUN SUMMARY", out)

    def test_same_output_as_the_menu_function(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, summary=["t0"])
            expected = io.StringIO()
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), redirect_stdout(expected):
                cli.show_run_summary("beamcopy", "t0")
            code, out = call(tmp, ["summary", "beamcopy", "t0"])
            self.assertEqual(out, expected.getvalue())


class OpenReportCommandTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises an opener path
        # (opener mocked), which FEA_NO_GUI now refuses (G2.38.2.a).
        import os
        _patch = mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def test_opens_through_the_opener_and_exits_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, report=["t0"])
            with mock.patch("webbrowser.open", return_value=True) as opener:
                code, out = call(tmp, ["open-report", "beamcopy", "t0"])
            self.assertEqual(code, 0)
            opener.assert_called_once()
            self.assertTrue(opener.call_args[0][0].startswith("file://"))
            self.assertIn("Opened", out)

    def test_run_omitted_with_one_run_uses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, report=["t0"])
            with mock.patch("webbrowser.open", return_value=True) as opener:
                code, _ = call(tmp, ["open-report", "beamcopy"])
            self.assertEqual(code, 0)
            opener.assert_called_once()

    def test_opener_returning_false_is_not_reported_as_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make(tmp, report=["t0"])
            with mock.patch("webbrowser.open", return_value=False):
                code, out = call(tmp, ["open-report", "beamcopy", "t0"])
            self.assertEqual(code, 1)
            self.assertNotIn("Opened", out)
            self.assertIn(str(run_layout.report_file(run_layout.run_root(project, "t0"), "t0")), out)

    def test_no_saved_report_exits_1_and_launches_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp)
            with mock.patch("webbrowser.open") as opener:
                code, out = call(tmp, ["open-report", "beamcopy", "t0"])
            self.assertEqual(code, 1)
            self.assertIn("has no saved report", out)
            opener.assert_not_called()

    def test_unknown_run_and_extra_arguments_launch_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, report=["t0"])
            with mock.patch("webbrowser.open") as opener:
                code, out = call(tmp, ["open-report", "beamcopy", "nosuch"])
                self.assertEqual(code, 1)
                self.assertIn("does not exist", out)
                code, out = call(tmp, ["open-report", "beamcopy", "t0", "--json"])
                self.assertEqual(code, 2)
                self.assertIn("Usage:  fea open-report <project> [run]", out)
            opener.assert_not_called()

    def test_two_runs_without_a_name_lists_them_and_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            make(tmp, runs=("t0", "t1"), report=["t0"])
            with mock.patch("webbrowser.open") as opener:
                code, out = call(tmp, ["open-report", "beamcopy"])
            self.assertEqual(code, 1)
            self.assertIn("Which run?", out)
            opener.assert_not_called()


class UsageTests(unittest.TestCase):
    def test_usage_and_docstring_list_both_commands(self):
        for text in (cli.USAGE, cli.__doc__):
            self.assertIn("fea summary <project> [run]", text)
            self.assertIn("fea open-report <project> [run]", text)

    def test_the_new_names_are_known_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = call(tmp, ["summary"])
            self.assertEqual(code, 1)
            self.assertIn("Which project?", out)
            self.assertNotIn("Unknown command", out)


if __name__ == "__main__":
    unittest.main()
