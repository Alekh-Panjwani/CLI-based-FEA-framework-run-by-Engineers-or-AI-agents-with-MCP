"""
GM.20.3.b1: the menu's door to `fea start-study`. In the submenu "Mesh Convergence" the entry "Add
mesh sizes in the background" stands straight after "Add mesh sizes to study"; it asks the same
sizes questions and starts `fea start-study <project> <run> --sizes=<text>`.

The menu is driven with SCRIPTED TYPING (tests/_scripted.typed) on a hand-made solved run. NO mesher
and NO solver is started: the job is the STAND-IN study of tests/test_study_job_gm202b2.py (its
first solve waits for a file that is never written). ONE class (RefusalTests) starts the REAL job,
with sizes that are not finite only, which the study refuses before anything is read or built
(FEA_WORKSPACE names the temporary folder, so the child sees the temporary project). Every job a
test starts is ended by the test.

Run with:
    python -m unittest tests.test_menu_background_study_gm203b1 -v
"""

import contextlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_job, run_layout
from tests._scripted import typed
from tests.test_menu_workflow import full_project
from tests.test_study_job_gm202b2 import ME, PIPELINE, standin_command
from tools import convergence

LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails
FIRST = "Add mesh sizes to study"
ENTRY = "Add mesh sizes in the background"
FOLLOW = "Follow the background study"
STOP = "Stop the background study"
SIZES_HEAD = "Enter mesh sizes to test"
STARTING = "\n  Starting the background study ...\n"
STARTED = ('\n  Started in the background: convergence study, sizes 5,4. It keeps running when the '
           'menu is closed. To see how far it is: "Follow the background study".\n')
REFUSED = ("Background study (sizes nan,4) was refused, nothing was built: No size run was built: "
           "an element size must be a finite positive number, got nan mm.")
ONE_AT_A_TIME = ("One background run or study at a time: wait for it, or stop it on its run "
                 "screen.\n")


def entries(text: str, head: str = "What would you like to do?") -> dict:
    """{title: number} of the LAST numbered screen under `head` in a captured text."""
    found = {}
    for line in text.rsplit(head, 1)[-1].splitlines():
        if match := re.match(r"\s+(\d+)\. (.*)$", line):
            found.setdefault(match.group(2), int(match.group(1)))
    return found


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Menu(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name).resolve()
        (self.workspace / "projects").mkdir()
        self.proj = full_project(self.workspace / "projects")   # run1 solved, run2 meshed
        self.projects = self.proj.root
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.groups, self.others = [], []
        self.addCleanup(self.end_all)

    def run_dir(self, run="run1") -> Path:
        return run_layout.run_root(self.proj.project_dir, run)

    def note_groups(self):
        for run in ("run1", "run2"):
            record = run_job.read_record(self.run_dir(run))
            if record is not None and record["phase"] == run_job.PHASE_STARTED \
                    and record["pid"] not in self.groups:
                self.groups.append(record["pid"])

    def end_all(self):
        """No process a test started is left running."""
        self.note_groups()
        for process in self.others:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=30)
        for group in self.groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)
        deadline = time.monotonic() + 30
        for group in self.groups:
            while run_job.group_members(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(run_job.group_members(group), [], "a stand-in process was left running")

    def standin(self):
        return mock.patch.object(run_job, "job_command", standin_command("hold", self.projects))

    def run_screen(self, *answers, run="run1"):
        """Open the run screen, type the answers, then go back. (text, the prompts asked)."""
        try:
            with self.standin(), typed(*answers, "/b") as (scripted, out):
                cli.run_menu("proj", run)
        finally:
            self.note_groups()
        self.assertEqual(scripted.remaining, [], out.getvalue())
        return out.getvalue(), scripted.prompts

    def submenu(self, *answers, run="run1"):
        """From the run screen into "Mesh Convergence", type the answers, then go back to the run
        screen and leave it."""
        number = entries(self.run_screen(run=run)[0])["Check mesh convergence"]
        return self.run_screen(str(number), *answers, run=run)

    def start(self, sizes="5,4", run="run1"):
        # G6.5.3.c: Enter at the limits question and at the watch question after the sizes
        return self.submenu("2", sizes, "", "", run=run)

    def status(self, run="run1") -> dict:
        return cli.job_body("run-status", "proj", run)


class PlaceTests(_Menu):
    def test_t1_the_second_entry_of_the_convergence_submenu(self):
        text, _ = self.submenu("/b")
        shown = entries(text.split("Mesh Convergence  -  proj / run1", 1)[1].split("mesh state:")[0],
                        "----\n")
        self.assertEqual(shown, {FIRST: 1, ENTRY: 2, "Refine until settled": 3,
                                 "Refine until settled in the background": 4})     # G6.5.3.b: 3, 4
        run_entries = entries(self.run_screen()[0])
        self.assertNotIn(ENTRY, run_entries)                        # the run screen is unchanged
        self.assertNotIn("Check mesh convergence", entries(self.run_screen(run="run2")[0]))

    def test_t1_absent_where_there_is_no_background_job(self):
        with mock.patch.object(cli, "background_run_offered", return_value=False):
            text, _ = self.submenu("/b")
        self.assertIn(f"1. {FIRST}\n", text)
        self.assertNotIn(ENTRY, text)


class StartFollowStopTests(_Menu):
    def test_t2_start_calls_the_command_and_lands_on_the_run_screen(self):
        with mock.patch.object(cli, "job_command", wraps=cli.job_command) as command:
            text, asked = self.start()
        starts = [call for call in command.call_args_list if call.args[0] == "start-study"]
        self.assertEqual(starts, [mock.call("start-study", ["proj", "run1", "--sizes=5,4"],
                                            give_body=True)])
        self.assertEqual([p for p in asked if "[y/N]" in p], [])
        self.assertLess(text.index(STARTING), text.index(STARTED))
        self.assertEqual(text.count("Started in the background"), 1)
        self.assertNotIn("was refused", text)
        record = run_job.read_record(self.run_dir())
        self.assertEqual((record["kind"], record["sizes"]), ("study", "5,4"))
        after = text.split(STARTED, 1)[1]
        self.assertNotIn("Mesh Convergence  -", after)              # the run screen follows
        self.assertIn(FOLLOW, entries(after))
        self.assertIn(STOP, entries(after))

    def test_t3_follow_then_stop(self):
        self.start()
        group = run_job.read_record(self.run_dir())["pid"]
        alive = entries(self.run_screen()[0])
        text, _ = self.run_screen(str(alive[FOLLOW]), "/b")
        self.assertIn("\n  proj / run1  -  background convergence study, sizes 5,4 (job ", text)
        text, _ = self.run_screen(str(alive[STOP]), "y")
        self.assertIn("  Stopped. The convergence study of run1 (sizes 5,4) was not completed", text)
        self.assertEqual(self.status()["status"], "stopped")
        self.assertEqual(run_job.group_members(group), [])


class BusyTests(_Menu):
    def since(self, run="run1") -> str:
        return self.status(run)["started_at"][11:16]

    def assert_busy(self, text, doing):
        self.assertIn(f"\n  Not started: proj / run1 {doing} since {self.since()}. {ONE_AT_A_TIME}", text)
        self.assertEqual(text.count("Not started"), 1)
        self.assertNotIn(SIZES_HEAD, text)                          # said before any question

    def test_t5_a_live_study_of_this_run(self):
        self.start()
        number = entries(self.run_screen()[0])["Check mesh convergence"]
        text, _ = self.run_screen(str(number), "2", "/b")
        self.assert_busy(text, "has a convergence study running in the background")
        self.assertIn(f"2. {ENTRY}", text)                          # no number moves

    def test_t5_a_live_study_of_another_run(self):
        self.start()
        results = run_layout.results_dir(self.run_dir("run2"))           # run2 gets results too
        results.mkdir(exist_ok=True)
        run_layout.ensure_parent(run_layout.frd_file(results, "proj_run2")).write_text("frd")
        text, _ = self.submenu("2", "/b", run="run2")
        self.assert_busy(text, "has a convergence study running in the background")
        self.assertFalse(os.path.lexists(run_layout.job_record_file(self.run_dir("run2"))))
        # "Run in the background" says the same line, from the same helper
        with typed() as (_, out):
            cli.start_background_run("proj", "run2")
        self.assertIn(f"\n  Not started: proj / run1 has a convergence study running in the "
                      f"background since {self.since()}. {ONE_AT_A_TIME}", out.getvalue())

    def test_t5_a_live_plain_run(self):
        with mock.patch.object(run_job, "job_command",
                               lambda words: [sys.executable, "-c", "import time; time.sleep(600)"]):
            self.assertEqual(cli.job_body("start-run", "proj", "run2")["status"], "started")
        self.note_groups()
        since = self.since("run2")
        text, _ = self.submenu("2", "/b")
        self.assertIn(f"\n  Not started: proj / run2 is running in the background since {since}. "
                      f"{ONE_AT_A_TIME}", text)
        self.assertNotIn(SIZES_HEAD, text)

    def test_t5_the_busy_answer_of_the_start_itself_prints_the_same_line(self):
        self.start()
        results = run_layout.results_dir(self.run_dir("run2"))
        results.mkdir(exist_ok=True)
        run_layout.ensure_parent(run_layout.frd_file(results, "proj_run2")).write_text("frd")
        number = entries(self.run_screen(run="run2")[0])["Check mesh convergence"]
        real = cli.print_busy_line
        # the look before the questions finds nothing: the command's own `busy` is the guard
        answers = iter([lambda *a: False, real])
        with mock.patch.object(cli, "print_busy_line", side_effect=lambda *a: next(answers)(*a)):
            text, _ = self.run_screen(str(number), "2", "5,4", "", "", "/b", run="run2")
        self.assertIn(STARTING, text)
        self.assertIn(f"\n  Not started: proj / run1 has a convergence study running in the "
                      f"background since {self.since()}. {ONE_AT_A_TIME}", text)
        self.assertNotIn("Started in the background", text)
        self.assertFalse(os.path.lexists(run_layout.job_record_file(self.run_dir("run2"))))

    def test_t5_a_base_run_held_by_another_process(self):
        ready = self.workspace / "ready"
        self.others.append(subprocess.Popen(
            [sys.executable, "-c", ME + "t.lock_sleeper(*sys.argv[1:])", str(self.run_dir()),
             str(ready)], cwd=PIPELINE, start_new_session=True))
        deadline = time.monotonic() + LIMIT
        while not ready.is_file():
            self.assertLess(time.monotonic(), deadline, "the lock holder did not start")
            time.sleep(0.05)
        out = io.StringIO()
        with self.standin(), contextlib.redirect_stdout(out):
            cli.main(["start-study", "proj", "run1", "--sizes", "5,4", "--json"])
        command = json.loads(out.getvalue())
        self.assertEqual(command["status"], "locked")
        text, _ = self.submenu("2", "5,4", "", "", "/b")
        self.assertIn(f"\n  {command['message']}\n", text)
        self.assertNotIn("Started in the background", text)
        self.assertFalse(os.path.lexists(run_layout.job_record_file(self.run_dir())))
        self.assertIn(f"2. {ENTRY}", text.split(command["message"], 1)[1])   # back in the submenu


class RefusalTests(_Menu):
    def test_t4_a_refused_study_shows_its_one_line(self):
        # The REAL job: not finite sizes only, so that nothing can reach a mesher.
        number = entries(self.run_screen()[0])["Check mesh convergence"]
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}), \
                mock.patch.object(cli, "STUDY_START_WAIT_S", float(LIMIT), create=True), \
                typed(str(number), "2", "nan,4", "", "", "/b") as (_, out):
            try:
                cli.run_menu("proj", "run1")
            finally:
                self.note_groups()
        text = out.getvalue()
        self.assertEqual(text.count(REFUSED), 1, text)
        self.assertIn(STARTING, text)
        self.assertNotIn("Started in the background", text)
        self.assertLess(text.index(STARTING), text.index(REFUSED))
        self.assertFalse(run_layout.studies_dir(self.run_dir()).exists())
        self.assertFalse(os.path.lexists(run_layout.lock_file(self.run_dir())))
        self.assertEqual(self.status()["status"], "refused")


class SizesQuestionTests(_Menu):
    def drive(self, *answers, recorded=(), manifest=None):
        """The submenu with a canned start answer: (text, the sizes words handed to the command)."""
        from core import job_json
        canned = job_json.build_body(job_json.START_STUDY, job_json.LOCKED, "canned", project="proj",
                                     run="run1")
        sent = []

        def command(door, words, give_body=False):
            sent.append((door, words))
            return canned

        with mock.patch.object(cli, "job_command", command), \
                mock.patch.object(cli, "_convergence_manifest", lambda p, r: manifest), \
                mock.patch.object(convergence, "existing_study_sizes", lambda *a: set(recorded)), \
                typed(*answers, "/b") as (scripted, out):
            cli.convergence_menu("proj", "run1")
        self.assertEqual(scripted.remaining, [], out.getvalue())
        return out.getvalue(), [words[2] for door, words in sent if door == "start-study"]

    def test_t6_a_recorded_size(self):
        study = {"sizes": [{"run_name": "run1/5", "size": 5}]}
        text, sent = self.drive("2", "5,4", "n", "", "", recorded=[5.0], manifest=study)
        self.assertEqual(sent, ["--sizes=4"])
        self.assertIn("Skipping 5mm - existing result unchanged.", text)
        _, sent = self.drive("2", "5,4", "y", "", "", recorded=[5.0], manifest=study)
        self.assertEqual(sent, ["--sizes=5,4"])
        text, sent = self.drive("2", "5,4", "n", "n", recorded=[5.0, 4.0], manifest=study)
        self.assertEqual(sent, [])
        self.assertIn("Nothing to solve.", text)

    def test_t6_one_size_the_first_time_starts_nothing(self):
        text, sent = self.drive("2", "5")
        self.assertEqual(sent, [])
        self.assertIn("needs at least two mesh sizes", text)

    def test_t7_back_and_quit_start_nothing(self):
        study = {"sizes": [{"run_name": "run1/5", "size": 5}]}
        # G6.5.3.c (06 D36): /b at the re-solve question steps back to the sizes question; a
        # second /b there cancels
        for answers in (("2", "/b"), ("2", "5,4", "/b", "/b"), ("2", "/q")):
            with self.subTest(answers=answers):
                text, sent = self.drive(*answers, recorded=[5.0], manifest=study)
                self.assertEqual(sent, [])
                self.assertIn("Cancelled - nothing was changed.", text)

    def test_t8_the_foreground_entry_asks_the_same_and_passes_floats(self):
        study = {"sizes": [{"run_name": "run1/5", "size": 5}]}
        got = []
        with mock.patch.object(convergence, "run_convergence_study",
                               lambda **kw: got.append(kw["sizes"]) or {"failed": []}):
            text, _ = self.drive("1", "5, 4", "y", "", "", recorded=[5.0], manifest=study)
            _, sent = self.drive("2", "5, 4", "y", "", "", recorded=[5.0], manifest=study)
        self.assertEqual(got, [[5.0, 4.0]])
        self.assertIn("Enter mesh sizes to test, comma-separated (your current run uses 5mm) - 4 is "
                      "a typical choice:", text)
        self.assertEqual(sent, ["--sizes=5,4"])


if __name__ == "__main__":
    unittest.main()
