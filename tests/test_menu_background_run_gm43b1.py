"""
GM.4.3.b1: the menu's door to a run in the background. On the run screen of a meshed run "Run in
the background" stands straight after "Run an analysis"; while the job is alive "Follow the
background run" and "Stop the background run" stand in the place of those two entries; after the
job has ended the run screen says how it ended for as long as the job's record stands, and the
project screen's run line shows a run that works, was stopped, failed or did not finish.

The menu is driven with SCRIPTED TYPING (tests/_scripted.typed) on a hand-made project with two
meshed runs. NO solver and NO mesher is started: the job's "run" is the STAND-IN of
tests/test_run_job_gm42b.py (a sleeper, or a "run" that ends with a body of a given status), put
in the place of core.run_job.job_command. Every stand-in a test starts is ended by the test.
What no test here reaches: a real `fea run --json` as the job (the plan's row Q5).

Run with:
    python -m unittest tests.test_menu_background_run_gm43b1 -v
"""

import contextlib
import io
import json
import os
import re
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import job_json, prompts, run_job, run_layout
from tests import test_run_job_gm42b as job
from tests._scripted import typed
from tests.test_menu_unreadable_config import _two_run_project

LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails
JOB_ID = r"job-\d{8}-\d{6}-[0-9a-f]{6}"
RUN_LINE = "Run an analysis"
BACK_LINE = "Run in the background"
FOLLOW = "Follow the background run"
STOP = "Stop the background run"
STARTED_LINE = ("\n  Started in the background. It keeps running when the menu is closed. To see how "
                "far it is: \"Follow the background run\".\n")
QUESTION = ("  Stop the background run of run1? It cannot be resumed: the run will have no usable "
            "results until it is solved again. [y/N] > ")


def entries(text: str) -> dict:
    """{title: number} of the LAST numbered screen in a captured text."""
    last = text.rsplit("What would you like to do?", 1)[-1]
    return {m.group(2): int(m.group(1)) for line in last.splitlines()
            if (m := re.match(r"\s+(\d+)\. (.*)$", line))}


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Menu(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.proj = _two_run_project(Path(self._tmp.name).resolve())      # "proj": run1, run2, meshed
        self.projects = self.proj.root
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.groups = []
        self.addCleanup(self.end_all)

    def run_dir(self, run="run1") -> Path:
        return run_layout.run_root(self.proj.project_dir, run)

    def end_all(self):
        """No stand-in is left running: every group a test started is ended and reaped."""
        self.note_groups()
        for group in self.groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)
        deadline = time.monotonic() + 30
        for group in self.groups:
            while job.group_of(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(job.group_of(group), [], "a stand-in process was left running")

    def note_groups(self):
        for run in ("run1", "run2"):
            record = run_job.read_record(self.run_dir(run))
            if record is not None and record["phase"] == run_job.PHASE_STARTED \
                    and record["pid"] not in self.groups:
                self.groups.append(record["pid"])

    def standin(self, status="sleep"):
        return mock.patch.object(run_job, "job_command", job.standin_command(status, self.projects))

    def run_screen(self, *answers, run="run1", standin="sleep"):
        """Open the run screen, type the answers, then go back. (text, the prompts asked)."""
        try:
            with self.standin(standin), typed(*answers, "/b", "/b") as (scripted, out):
                cli.run_menu("proj", run)
        finally:
            self.note_groups()
        return out.getvalue(), scripted.prompts

    def project_lines(self) -> dict:
        with typed("/b") as (_, out):
            cli.project_menu("proj")
        return {line.split()[1]: line.split(". ", 1)[1] for line in out.getvalue().splitlines()
                if re.match(r"\s+\d+\. run\d ", line)}

    def terminal(self, *argv) -> dict:
        """The answer of the terminal command, `fea <argv> --json`."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main([*argv, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual(body["exit_code"], code)
        return body

    def adopted(self, run="run1"):
        """Wait until the stand-in run has adopted the lock (it is then the job's holder)."""
        marks = self.run_dir(run) / "standin.json"
        deadline = time.monotonic() + LIMIT
        while not marks.is_file():
            self.assertLess(time.monotonic(), deadline, "the stand-in run did not start")
            time.sleep(0.05)

    def ended(self, run="run1") -> dict:
        deadline = time.monotonic() + LIMIT
        while True:
            body = cli.job_body("run-status", "proj", run)
            if body["status"] != "running" or time.monotonic() > deadline:
                return body
            time.sleep(0.1)

    def start(self, run="run1", standin="sleep") -> str:
        """Start from the menu; the job id of the start line."""
        number = entries(self.run_screen(run=run)[0])[BACK_LINE]
        text, _ = self.run_screen(str(number), run=run, standin=standin)
        self.assertIn(STARTED_LINE, text)
        return self.terminal("run-status", "proj", run)["job"]       # the line holds no job id


class StartFollowStopTests(_Menu):
    def test_q1_start_follow_and_stop_from_the_run_screen(self):
        before = entries(self.run_screen()[0])
        self.assertEqual(before[BACK_LINE], before[RUN_LINE] + 1)        # straight after, under SOLVE
        self.assertNotIn(FOLLOW, before)
        self.assertNotIn(STOP, before)

        began = time.monotonic()
        text, asked = self.run_screen(str(before[BACK_LINE]))
        self.assertLess(time.monotonic() - began, 5.0)
        self.assertEqual([p for p in asked if "[y/N]" in p], [])          # no question is asked
        self.assertIn(STARTED_LINE, text)
        self.assertIsNone(re.search(JOB_ID, text.split("Started in the background", 1)[1].split("\n", 1)[0]))
        job_id = self.terminal("run-status", "proj", "run1")["job"]
        self.adopted()

        status = self.terminal("run-status", "proj", "run1")
        self.assertEqual((status["status"], status["job"]), ("running", job_id))
        since = status["started_at"][11:16]

        # The run screen while the job is alive: the two entries stand IN THE PLACE of the two run
        # entries (no number moved), the head line carries the running state.
        text, _ = self.run_screen()
        alive = entries(text)
        self.assertEqual({title: n for title, n in alive.items() if title not in (FOLLOW, STOP)},
                         {title: n for title, n in before.items() if title not in (RUN_LINE, BACK_LINE)})
        self.assertEqual((alive[FOLLOW], alive[STOP]), (before[RUN_LINE], before[BACK_LINE]))
        self.assertIn(f"\n  proj / run1  -  mesh state: BUILT (tet, 5 mm)  -  running in the "
                      f"background since {since}\n", text)

        # The project screen: the running state in the place of the marks; the other run as before.
        lines = self.project_lines()
        self.assertEqual(lines["run1"], f"{'run1':<24} BUILT (tet, 5 mm)   (running in the "
                                        f"background since {since})")
        self.assertEqual(lines["run2"], f"{'run2':<24} BUILT (tet, 5 mm)")

        # Follow: what `fea run-status` gives, with the log's path; "Read again" is entry 1.
        text, _ = self.run_screen(str(alive[FOLLOW]), "/b")
        log = run_layout.pipeline_log_file(self.run_dir(), "run1")
        self.assertIn(f"\n  proj / run1  -  background run (job {job_id})\n", text)
        self.assertRegex(text, rf"\n  Running since {since} \(\d+ s\)\. It keeps running when the menu "
                               rf"is closed\.\n  Log: {re.escape(str(log))}\n  The log has no lines yet\.\n")
        shown = text.split("background run (job", 1)[1].split("mesh state:", 1)[0]
        self.assertEqual(entries(shown), {"Read again": 1, STOP: 2})
        run_layout.ensure_parent(log).write_text("first line\nlast line\n", encoding="utf-8")
        text, _ = self.run_screen(str(alive[FOLLOW]), "1", "/b")
        self.assertEqual(text.count(f"background run (job {job_id})"), 2)
        self.assertIn("  Last lines of the log:\n      first line\n      last line\n", text)

        # Stop, answered n and with Enter: nothing is stopped.
        for answer in ("n", ""):
            text, asked = self.run_screen(str(alive[STOP]), answer)
            self.assertIn(QUESTION, asked)
            self.assertIn("  Not stopped.\n", text)
            self.assertNotEqual(job.group_of(self.groups[0]), [])
            self.assertEqual(self.terminal("run-status", "proj", "run1")["status"], "running")

        # Stop, answered y: no process of the job is left; the run screen says it was stopped.
        text, asked = self.run_screen(str(alive[STOP]), "y")
        self.assertIn(QUESTION, asked)
        self.assertIn("  Stopping (up to 20 s) ...\n  Stopped. run1 has no usable results; solve it again "
                      "when needed.\n", text)
        self.assertEqual(job.group_of(self.groups[0]), [])
        self.assertEqual(self.terminal("run-status", "proj", "run1")["status"], "stopped")
        after = text.rsplit("mesh state:", 1)[1]
        self.assertNotIn("running in the background", after)
        self.assertIn("\n  Background run was stopped. The run has no usable results (the files on "
                      "disk are incomplete or of an earlier solve); solve it again when needed.\n", after)
        self.assertEqual(entries(text), before)
        self.assertEqual(self.project_lines()["run1"],
                         f"{'run1':<24} BUILT (tet, 5 mm)   (background run stopped)")

    def test_stop_from_the_follow_screen_lands_on_the_run_screen(self):
        self.start()
        self.adopted()
        number = entries(self.run_screen()[0])[FOLLOW]
        text, asked = self.run_screen(str(number), "2", "y")
        self.assertIn(QUESTION, asked)
        self.assertIn("  Stopped. run1 has no usable results; solve it again when needed.\n", text)
        self.assertEqual(job.group_of(self.groups[0]), [])
        self.assertIn("Background run was stopped.", text.rsplit("mesh state:", 1)[1])
        self.assertIn(RUN_LINE, entries(text))

    def test_the_stop_reads_the_job_again_after_the_answer(self):
        """Another job on the run by the time of the answer (C-24): nothing is stopped."""
        job_id = self.start()
        self.adopted()
        other = "job-20200101-000000-abcdef"
        number = entries(self.run_screen()[0])[STOP]
        real = cli.job_state
        readings = []

        def state(project, run):
            body = real(project, run)
            readings.append(body["job"])
            # run screen, stop entry (before the question), then the reading after the answer
            return {**body, "job": other} if len(readings) == 3 else body

        with mock.patch.object(cli, "job_state", side_effect=state):
            text, asked = self.run_screen(str(number), "y")
        self.assertIn(QUESTION, asked)
        self.assertIsNotNone(job_id)
        self.assertIn("  Not stopped: the background run had already ended.\n", text)
        self.assertNotIn("Stopping", text)
        self.assertNotEqual(job.group_of(self.groups[0]), [])


class EndedTests(_Menu):
    def ended_screen(self, word: str):
        self.start(standin=word)
        self.assertEqual(self.ended()["status"], word)
        return self.run_screen()[0]

    def test_q2_a_run_that_ended_with_error_shows_its_verdict_while_the_record_stands(self):
        text = self.ended_screen("error")
        head = "\n  proj / run1  -  mesh state: BUILT (tet, 5 mm)\n  Background run failed: stand-in error\n"
        self.assertIn(head, text)
        self.assertIn(head, self.run_screen()[0])                  # not only the first time
        self.assertIn(RUN_LINE, entries(text))
        self.assertEqual(self.project_lines()["run1"],
                         f"{'run1':<24} BUILT (tet, 5 mm)   (background run failed)")
        answer = self.terminal("run-status", "proj", "run1")
        self.assertEqual(answer["result"]["message"], "stand-in error")
        self.assertEqual(cli.job_body("run-status", "proj", "run1"), answer)   # the menu's body = the command's

    def test_a_good_end_shows_one_line_and_the_ordinary_marks(self):
        text = self.ended_screen("ok")
        self.assertIn("\n  Background run finished: every check passed.\n", text)
        self.assertEqual(self.project_lines()["run1"], f"{'run1':<24} BUILT (tet, 5 mm)")

    def test_a_resource_stop_points_to_run_an_analysis(self):
        text = self.ended_screen("resource_stop")
        self.assertIn("\n  Background run stopped at a resource limit: stand-in resource_stop\n"
                      "  To answer the question of this stop, use \"Run an analysis\".\n", text)
        self.assertEqual(self.project_lines()["run1"], f"{'run1':<24} BUILT (tet, 5 mm)   "
                         f"(background run stopped at a resource limit: open the run)")

    def test_the_marks_and_lines_per_verdict(self):
        """Round 2 (VISUAL V-2, V-3), at the two functions: "failed" stands for error ONLY."""
        def job_of(word, message="m"):
            return {"status": word, "result": {"status": word, "message": message}, "message": ""}
        self.assertEqual(cli.job_project_mark(job_of("error")), "background run failed")
        self.assertEqual(cli.job_project_mark(job_of("untrusted")),
                         "background run ended: results not trusted")
        self.assertEqual(cli.job_project_mark(job_of("resource_stop")),
                         "background run stopped at a resource limit: open the run")
        self.assertIsNone(cli.job_project_mark(job_of("ok")))
        self.assertEqual(cli.job_ended_lines(job_of("untrusted")),
                         ["Background run finished, but its results are not trusted: m"])
        self.assertEqual(cli.job_ended_lines(job_of("error")), ["Background run failed: m"])
        self.assertEqual(cli.job_ended_lines(job_of("ok", "")),
                         ["Background run finished: every check passed."])

    def test_a_lost_run_is_shown_on_both_screens(self):
        self.start()
        self.adopted()
        os.killpg(self.groups[0], signal.SIGKILL)
        self.assertEqual(self.ended()["status"], "lost")
        self.assertIn("\n  Background run did not finish: its process ended without a result "
                      "(killed, or the machine was restarted). Solve the run again.\n",
                      self.run_screen()[0])
        self.assertEqual(self.project_lines()["run1"],
                         f"{'run1':<24} BUILT (tet, 5 mm)   (background run did not finish)")

    def test_follow_on_an_ended_job_shows_no_screen_and_asks_nothing(self):
        self.ended_screen("error")
        with typed() as (scripted, out):
            cli.follow_background_run("proj", "run1")
            self.assertFalse(cli.stop_background_run("proj", "run1"))
        self.assertEqual((scripted.prompts, out.getvalue()), ([], ""))


class BusyTests(_Menu):
    def test_q3_a_second_start_on_another_run_is_refused_and_names_the_first(self):
        self.start()
        self.adopted()
        since = self.terminal("run-status", "proj", "run1")["started_at"][11:16]
        number = entries(self.run_screen(run="run2")[0])[BACK_LINE]
        text, _ = self.run_screen(str(number), run="run2")
        self.assertIn(f"\n  Not started: proj / run1 is running in the background since {since}. One "
                      f"background run or study at a time: wait for it, or stop it on its run screen.\n", text)
        self.assertNotIn("Started in the background", text)
        self.assertFalse(os.path.lexists(run_layout.job_record_file(self.run_dir("run2"))))
        self.assertEqual(self.terminal("run-status", "proj", "run2")["status"], "no_job")
        self.assertEqual(self.terminal("start-run", "proj", "run2")["status"], "busy")   # as the command
        self.assertIn(BACK_LINE, entries(text))


class SameCodeTests(_Menu):
    def test_the_entries_call_the_command_a_person_would_type(self):
        canned = job_json.build_body(job_json.START, job_json.STARTED, "m", project="proj", run="run1",
                                     job="job-20200101-000000-abcdef", started_at="2020-01-01 00:00:00")
        with mock.patch.object(cli, "job_command", return_value=canned) as command:
            with typed() as (_, out):
                cli.start_background_run("proj", "run1")
                cli.job_body("run-status", "proj", "run1")
                cli.job_body("stop-run", "proj", "run1")
        self.assertEqual(command.call_args_list,
                         [mock.call("start-run", ["proj", "run1"], give_body=True),
                          mock.call("run-status", ["proj", "run1"], give_body=True),
                          mock.call("stop-run", ["proj", "run1"], give_body=True)])
        self.assertIn(STARTED_LINE, out.getvalue())
        # give_body prints nothing and returns the body the terminal form prints as JSON
        with typed() as (_, out):
            body = cli.job_command("run-status", ["proj", "run1"], give_body=True)
        self.assertEqual((out.getvalue(), body), ("", self.terminal("run-status", "proj", "run1")))
        self.assertEqual(body["status"], "no_job")

    def test_not_shown_where_there_is_no_background_job(self):
        with mock.patch.object(cli.sys, "platform", "win32"):
            self.assertFalse(cli.background_run_offered())
        self.assertTrue(cli.background_run_offered())
        with mock.patch.object(cli, "background_run_offered", return_value=False):
            shown = entries(self.run_screen()[0])
        self.assertIn(RUN_LINE, shown)
        self.assertNotIn(BACK_LINE, shown)

    def test_the_times_of_a_screen_line(self):
        import datetime
        today = datetime.datetime.now().replace(hour=19, minute=21, second=5)
        self.assertEqual(cli.job_since(today.strftime("%Y-%m-%d %H:%M:%S")), "19:21")
        self.assertEqual(cli.job_since("2020-12-24 22:10:00"), "24 Dec 22:10")
        self.assertEqual(cli.job_since(None), "None")
        self.assertEqual([cli.job_elapsed(s) for s in (0, 45, 60, 725, 3600, 7500)],
                         ["0 s", "45 s", "1 min", "12 min", "1 h 00 min", "2 h 05 min"])
        self.assertEqual(cli.job_elapsed(None), "time not known")


class CheckedAgainBeforeTheActTests(_Menu):
    """Work review C-24: a job started while a delete question stands open is not deleted under."""

    def start_while_asked(self, answer):
        def asked(*args, **kwargs):
            with self.standin("sleep"):
                self.assertEqual(cli.job_body("start-run", "proj", "run1")["status"], "started")
            self.note_groups()
            self.adopted()
            return answer
        return asked

    def test_delete_run_checks_the_lock_again_after_its_question(self):
        with mock.patch.object(prompts, "ask_yes_no", side_effect=self.start_while_asked(True)), \
                typed("1") as (_, out):
            cli.delete_run_menu("proj")
        self.assertIn("is in use", out.getvalue())
        self.assertIn("\n  Not deleted.\n", out.getvalue())
        self.assertNotIn("Deleted proj", out.getvalue())
        self.assertTrue(run_layout.config_file(self.run_dir()).is_file())
        self.assertEqual(self.terminal("run-status", "proj", "run1")["status"], "running")

    def test_delete_project_checks_the_locks_again_after_its_question(self):
        with mock.patch.object(prompts, "ask_text", side_effect=self.start_while_asked("proj")), \
                typed() as (_, out):
            self.assertFalse(cli.delete_project_menu("proj"))
        self.assertIn("\n  Not deleted.\n", out.getvalue())
        self.assertTrue(run_layout.config_file(self.run_dir()).is_file())
        self.assertEqual(self.terminal("run-status", "proj", "run1")["status"], "running")


if __name__ == "__main__":
    unittest.main()
