"""
G-H.14.2.a: a run that is started again does not show the earlier run's summary.

run_summary.txt is written at the END of a run. run.run removes the earlier file when it starts a
run (before the stop record is removed), so a run that is killed, or whose summary write fails,
leaves no earlier "COMPLETED - result trusted" on disk. Cases R1 to R6 of the leaf's plan; the run
folders are hand-made, the earlier summary is hand-written, and NO solver and NO mesher is started
(the core of the run is replaced, or the run ends by itself before any mesh is looked for).

Run with:
    python -m unittest tests.test_summary_cleared_gh142a -v
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import run_summary

from tests import _project_builder as beam

PIPELINE = Path(__file__).resolve().parents[1]
EARLIER = "RUN SUMMARY\nStatus      : COMPLETED - result trusted\nExit code   : 0\n"
TRUSTED = "COMPLETED - result trusted"
# A configuration the pre-solve checks refuse (a symmetry plane that is none): the run ends by
# itself, after the start point and before any mesh is looked for.
PRESOLVE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                 'LOADS = []\nSYMMETRY_PLANE = "ab"\n')

# The child of R2: run.run with the core of the run replaced by one that says "started" and sleeps.
CHILD = """
import sys, time
from pathlib import Path
import run

def core(*args, **kwargs):
    print("started", flush=True)
    time.sleep(600)

run._run_core = core
run.run(Path(sys.argv[1]), sys.argv[2], export_vtu=False, quiet=True)
"""


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.projects = Path(self._tmp.name).resolve()
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run_text(self.project, "r1", PRESOLVE_TEXT)
        self.summary = run_layout.summary_file(self.run_dir)
        run_layout.ensure_parent(self.summary).write_text(EARLIER, encoding="utf-8")

    def run_quiet(self, record=None, run="r1"):
        """run.run with its human text caught. Returns (the exception or None, stderr text)."""
        err = io.StringIO()
        caught = None
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                run_module.run(self.project, run, export_vtu=False, quiet=True, record=record)
            except Exception as exc:  # noqa: BLE001 - the test looks at it
                caught = exc
        return caught, err.getvalue()

    def fea(self, argv):
        """cli.main(argv) in process on the temporary workspace. Returns (code, stdout text)."""
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="utf-8")
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), contextlib.redirect_stdout(out):
            code = cli.main(argv)
            out.flush()
        return code, raw.getvalue().decode("utf-8")

    def marks(self):
        code, out = self.fea(["list", "--json"])
        self.assertEqual(code, 0, out)
        found = []

        def walk(node):
            if isinstance(node, dict):
                if node.get("name") == "r1" and "marks" in node:
                    found.append(node["marks"])
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)

        walk(json.loads(out))
        self.assertEqual(len(found), 1, out)
        return found[0]

    def assert_no_summary_everywhere(self):
        self.assertFalse(self.summary.exists())
        code, out = self.fea(["summary", "beamcopy", "r1"])
        self.assertEqual(code, 1)
        self.assertIn("beamcopy/r1 has no run_summary.txt", out)
        self.assertNotIn(TRUSTED, out)
        code, out = self.fea(["summary", "beamcopy", "r1", "--json"])
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "no_summary", 1))
        self.assertIsNone(body["summary_text"])
        self.assertIn("has no run_summary.txt", body["message"])
        self.assertNotIn("summary", self.marks())


class StartClearsTheEarlierSummaryTests(_Base):
    def test_fixture_the_earlier_summary_is_shown_before_any_restart(self):
        code, out = self.fea(["summary", "beamcopy", "r1"])
        self.assertEqual(code, 0)
        self.assertIn(TRUSTED, out)
        self.assertIn("summary", self.marks())

    def test_r1_the_earlier_summary_is_gone_when_the_core_of_the_run_begins(self):
        seen = []

        def core(*args, **kwargs):
            seen.append(self.summary.exists())
            raise PipelineError("stand-in core: stopped on purpose")

        with mock.patch.object(run_module, "_run_core", side_effect=core):
            caught, _ = self.run_quiet()
        self.assertIsInstance(caught, PipelineError)
        self.assertEqual(seen, [False])

    def test_r2_a_killed_restart_leaves_no_summary_for_any_reader(self):
        child = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(self.project), "r1"], cwd=str(PIPELINE),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "FEA_NO_GUI": "1"})
        guard = threading.Timer(120, child.kill)         # never a child left behind
        guard.start()
        try:
            line = child.stdout.readline()
            if line.strip() != "started":
                child.kill()
                self.fail(f"the child never reached the core of the run: {line!r}\n{child.stderr.read()}")
            child.kill()                                 # SIGKILL on POSIX: no finally runs
            child.wait(timeout=30)
        finally:
            guard.cancel()
            if child.poll() is None:
                child.kill()
                child.wait(timeout=30)
            child.stdout.close()
            child.stderr.close()
        self.assertNotEqual(child.returncode, 0)
        self.assert_no_summary_everywhere()

    def test_r3_a_summary_text_that_cannot_be_built_leaves_no_earlier_text(self):
        with mock.patch.object(run_summary, "build_text", side_effect=RuntimeError("no text")):
            caught, err = self.run_quiet(record := {})
        self.assertIsInstance(caught, PipelineError)     # the run's own error, not the write's
        self.assertIn("run_summary.txt could not be written: no text", err)
        self.assertNotIn("_summary_path", record)
        self.assert_no_summary_everywhere()

    def test_r3_a_summary_file_that_cannot_be_opened_leaves_no_earlier_text(self):
        real = Path.write_text

        def write_text(path, *args, **kwargs):
            if path == self.summary:
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, "write_text", autospec=True, side_effect=write_text):
            caught, err = self.run_quiet(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertIn("run_summary.txt could not be written:", err)
        self.assertNotIn("_summary_path", record)
        self.assert_no_summary_everywhere()

    def test_r4_a_run_that_ends_by_itself_writes_its_own_summary(self):
        caught, _ = self.run_quiet(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertEqual(record["_summary_path"], str(self.summary))
        text = self.summary.read_text(encoding="utf-8")
        self.assertIn(run_summary.STATUS_ERROR, text)    # "ERROR - run NOT completed"
        self.assertNotIn(TRUSTED, text)
        self.assertNotEqual(text, EARLIER)
        # its own text: what the summary builder gives for the record of THIS call (the line that
        # holds the time of writing apart); no line of it is held by literal here (A2: the SOLVER
        # lines are not this leaf's)
        self.assertEqual(_but_written(text), _but_written(run_summary.build_text(record, self.run_dir)))
        self.assertIn("summary", self.marks())


def _but_written(text: str) -> list:
    """The lines of a summary but the one that holds the time it was written."""
    return [line for line in text.splitlines() if not line.startswith("Written")]


class RemovalRefusedTests(_Base):
    def test_r5_a_removal_that_fails_stops_the_start_and_changes_nothing(self):
        stop = run_layout.resource_stop_file(self.run_dir)
        run_layout.ensure_parent(stop).write_text('{"reason": "earlier"}\n', encoding="utf-8")
        real = Path.unlink

        def unlink(path, *args, **kwargs):
            if path == self.summary:
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(run_module, "_run_core") as core, \
                mock.patch.object(Path, "unlink", autospec=True, side_effect=unlink):
            caught, err = self.run_quiet(record := {})
        self.assertIsInstance(caught, PipelineError)
        self.assertIn(str(self.summary), str(caught))            # the file is named
        self.assertIn("could not be removed", str(caught))
        core.assert_not_called()                                 # the run never went on
        self.assertEqual(self.summary.read_text(encoding="utf-8"), EARLIER)
        self.assertEqual(stop.read_text(encoding="utf-8"), '{"reason": "earlier"}\n')   # A1: the order
        self.assertNotIn("_summary_path", record)
        self.assertEqual(record["_run_folder"], str(self.run_dir))
        self.assertNotIn("could not be written", err)            # no summary write was tried

    def test_r5_the_json_body_of_a_refused_start_reports_no_summary_path(self):
        real = Path.unlink

        def unlink(path, *args, **kwargs):
            if path == self.summary:
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", autospec=True, side_effect=unlink), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            body = run_module.json_body([str(self.project), "r1", "--json", "--no-vtu"])
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIsNone(body["summary_path"])
        self.assertEqual(body["run_folder"], str(self.run_dir))
        self.assertIn(str(self.summary), body["message"])
        self.assertEqual(self.summary.read_text(encoding="utf-8"), EARLIER)


class BeforeTheStartPointTests(_Base):
    def test_r6_an_unknown_run_leaves_the_earlier_summary_untouched(self):
        caught, _ = self.run_quiet(run="nosuch")
        self.assertIsInstance(caught, PipelineError)
        self.assertEqual(self.summary.read_text(encoding="utf-8"), EARLIER)
        self.assertFalse(run_layout.run_root(self.project, "nosuch").exists())

    def test_r6_a_usage_error_leaves_the_earlier_summary_untouched(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as ctx:
            run_module.main([str(self.project), "r1", "--no-such-option"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertEqual(self.summary.read_text(encoding="utf-8"), EARLIER)


class TextTests(unittest.TestCase):
    def test_the_no_summary_sentence_states_the_rule_and_keeps_its_first_words(self):
        self.assertTrue(cli.NO_SUMMARY_TEXT.startswith("has no run_summary.txt ("))
        self.assertIn("removed when a run is started", cli.NO_SUMMARY_TEXT)
        self.assertIn("written when that run ends", cli.NO_SUMMARY_TEXT)
        self.assertNotIn("killed", cli.NO_SUMMARY_TEXT)  # the code cannot see why the file is absent


if __name__ == "__main__":
    unittest.main()
