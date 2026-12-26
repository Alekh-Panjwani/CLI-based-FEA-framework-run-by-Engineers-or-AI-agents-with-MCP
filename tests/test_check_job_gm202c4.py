"""
GM.20.2.c4: the solver determinism check as a background job. `fea start-check` starts it
(cli.job_command, core/run_job.py kind "check"), `fea run-status` reads it, `fea stop-run` ends it;
the menu names the check.

NOTHING IS SOLVED: the job's command is replaced by a stand-in leading process whose child adopts
the job's lock as the check does and then sleeps (with two trial folders beside the solver input)
or ends with a body built by core/check_json.py. The one case on an ending before the lock is
adopted starts the real cli.py and replaces only the check process it starts.
What no test here reaches: the real tool and the real solver inside a job.

Run with:
    python -m unittest tests.test_check_job_gm202c4 -v
"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import check_json, job_json, pipeline_config, prompts, run_job, run_layout, run_lock
from tests import test_menu_background_run_gm43b1 as menu
from tests import test_run_job_gm42b as job
from tests._scripted import typed

ME = "import sys; from tests import test_check_job_gm202c4 as t; "
TRIALS = ("_determinism_trial_0", "_determinism_trial_1")


def standin_body(status: str) -> dict:
    result = {"threads": 1, "trials": 6, "deterministic": status != "non_deterministic"}
    failed = status in ("error", "locked")
    return check_json.build_body(
        status, check_json.STATUS_CODES[status], f"stand-in {status}" if failed else "",
        project="beamcopy", run="r1", input_name="job.inp", solver="ccx", trials=6, pinned=True,
        sweep=False, results=[] if failed else [result], solves_run=6, trial_folders_left=[])


def standin_leader(run_dir: str, mode: str) -> None:
    done = subprocess.run([sys.executable, "-c", ME + "t.standin_check(*sys.argv[1:])", run_dir, mode],
                          stdout=subprocess.PIPE)
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.exit(done.returncode)


def standin_check(run_dir: str, mode: str) -> None:
    hold = run_lock.adopt_job(run_dir)
    if mode == "sleep":
        for name in TRIALS:
            folder = run_layout.raw_dir(run_dir) / name
            folder.mkdir(exist_ok=True)
            (folder / "job.inp").write_text("trial\n", encoding="utf-8")
    (Path(run_dir) / "standin.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    if mode == "sleep":
        time.sleep(600)
    if hold is not None:
        run_lock.release(hold)
    if mode == "garbage":
        sys.stdout.write("no body\n")
        sys.exit(1)
    body = standin_body(mode)
    sys.stdout.write(check_json.dumps(body))
    sys.stdout.flush()
    sys.exit(body["exit_code"])


def standin_command(mode: str, projects, seen: list | None = None):
    def command(words):
        assert words[0] == "check" and words[-1] == "--json", words
        if seen is not None:
            seen.append(list(words))
        run_dir = run_layout.run_root(Path(projects) / words[1], words[2])
        return [sys.executable, "-c", ME + "t.standin_leader(*sys.argv[1:])", str(run_dir), mode]
    return command


def failing_leader(*words: str) -> None:
    """The REAL cli.py as the job's leading process; the check process it starts is replaced by
    one that fails at once, before it adopts the lock."""
    import runpy
    real = subprocess.run

    def run(command, *args, **kwargs):
        if "tools.check_solver_determinism" in command:
            command = [sys.executable, "-c", "raise ImportError('stand-in')"]
        return real(command, *args, **kwargs)

    subprocess.run = run
    sys.argv = [str(job.PIPELINE / "cli.py"), *words]
    runpy.run_path(sys.argv[0], run_name="__main__")


def solver_input(run_dir: Path) -> None:
    path = run_layout.raw_dir(run_dir) / "job.inp"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("*HEADING\n", encoding="utf-8")


def files_of(folder: Path) -> dict:
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and ".job" not in p.parts and p.name != "standin.json"
            and not any(part.startswith("_determinism") for part in p.parts)}


class Door(job._Base):
    def setUp(self):
        super().setUp()
        solver_input(self.run_dir)

    def cmd(self, argv, mode="sleep", seen=None):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", standin_command(mode, self.projects, seen)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main([*argv, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual(tuple(body), job_json.KEYS)
        self.assertEqual((body["command"], body["exit_code"]), (argv[0], code))
        return body

    def start_check(self, *extra, mode="sleep", seen=None):
        body = self.cmd(["start-check", "beamcopy", "r1", *extra], mode, seen)
        if body["status"] == "started":
            self.groups.append(run_job.read_record(self.run_dir)["pid"])
        return body

    def status(self):
        return self.cmd(["run-status", "beamcopy", "r1"])

    def test_t1_start(self):
        seen = []
        body = self.start_check("--threads", "1", "--trials=60", seen=seen)
        self.assertEqual(body["status"], "started", body)
        self.assertEqual(seen, [["check", "beamcopy", "r1", "--threads", "1", "--trials", "60", "--json"]])
        self.assertEqual(run_job.read_record(self.run_dir)["kind"], "check")
        for words in ("determinism check", "NO resource check", "earlier job"):
            self.assertIn(words, body["message"])
        self.standin()

    def test_t2_usage_errors_start_nothing(self):
        above = str(pipeline_config.CCX_NUM_THREADS + 1)
        rows = [["--threads", "0"], ["--threads", "x"], ["--threads", above], ["--threads"],
                ["--trials", "0"], ["--trials=x"], ["--trials", "-1"], ["--sweep"], ["--unpinned"],
                ["--job", "job-20260101-000000-abcdef"]]
        for extra in rows:
            body = self.start_check(*extra)
            self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2), extra)
        self.assertFalse(run_layout.job_dir(self.run_dir).exists())
        self.assertIn("CCX_NUM_THREADS", self.start_check("--threads", above)["message"])
        self.assertIn("`fea check`", self.start_check("--sweep")["message"])

    def test_t3_no_solver_input(self):
        (run_layout.raw_dir(self.run_dir) / "job.inp").unlink()
        before = sorted(str(p) for p in self.run_dir.rglob("*"))
        body = self.start_check()
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("solved first", body["message"])
        self.assertEqual(sorted(str(p) for p in self.run_dir.rglob("*")), before)

    def test_t4_status_of_every_ending(self):
        rows = {"deterministic": ("deterministic", 0), "not_compared": ("not_compared", 0),
                "non_deterministic": ("non_deterministic", 2), "error": ("error", 1),
                "locked": ("error", 1), "garbage": ("lost", 1)}
        for mode, want in rows.items():
            self.assertEqual(self.start_check(mode=mode)["status"], "started", mode)
            body = self.ended_check()
            self.assertEqual((body["status"], body["exit_code"]), want, mode)
            if mode != "garbage":
                self.assertEqual(body["result"], standin_body(mode), mode)
            else:
                self.assertIn("results were not touched", body["message"])
            self.assertFalse(self.lock.exists(), mode)

    def ended_check(self):
        deadline = time.monotonic() + job.LIMIT
        while True:
            body = self.status()
            if body["status"] != "running" or time.monotonic() > deadline:
                return body
            time.sleep(0.1)

    def no_verdict(self, body):
        self.assertIsNone(body["result"])
        self.assertIsNone(re.search(r"deterministic|reproduc|not_compared", body["message"]))

    def test_t5_t6_running_second_start_and_stop(self):
        run_layout.ensure_parent(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)))
        self.assertEqual(self.start_check()["status"], "started")
        self.standin()
        running = self.status()
        self.assertEqual((running["status"], running["exit_code"]), ("running", 4))
        self.no_verdict(running)
        job_id = running["job"]
        for door in ("start-check", "start-run"):
            out = self.cmd([door, "beamcopy", "r1"])
            self.assertIn(out["status"], ("busy", "locked"), door)
            self.assertIn(job_id, out["message"])
        before = files_of(self.run_dir)
        for name in ("lock.json",):
            before = {k: v for k, v in before.items() if not k.endswith(name)}
        stopped = self.cmd(["stop-run", "beamcopy", "r1"])
        self.assertEqual(stopped["status"], "stopped", stopped)
        self.assertIn("trial folder(s) were removed", stopped["message"])
        for name in TRIALS:
            self.assertFalse((run_layout.raw_dir(self.run_dir) / name).exists())
        self.assertFalse(self.lock.exists())
        self.assertFalse(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)).exists())
        self.assertEqual({k: v for k, v in files_of(self.run_dir).items() if not k.endswith("lock.json")},
                         before)
        after = self.status()
        self.assertEqual(after["status"], "stopped")
        self.no_verdict(after)

    def test_t5_folder_that_cannot_be_removed_is_named(self):
        self.start_check()
        self.standin()
        with mock.patch.object(run_job, "remove_tree", side_effect=OSError("stand-in")):
            stopped = self.cmd(["stop-run", "beamcopy", "r1"])
        self.assertEqual(stopped["status"], "stopped")
        self.assertIn(run_job.TRIALS_LEFT, stopped["message"])
        self.assertIn(TRIALS[1], stopped["message"])

    def test_t5_foreign_lock_and_symlink_are_left(self):
        raw = run_layout.raw_dir(self.run_dir)
        for name in TRIALS:
            (raw / name).mkdir()
        record = {"token": "mine"}
        self.lock.parent.mkdir(exist_ok=True)
        with run_lock.held(self.run_dir, run_lock.WHAT_CHECK):
            said = run_job._remove_trial_folders(record, self.run_dir)
        self.assertIn(run_job.TRIALS_LEFT, said)
        self.assertTrue((raw / TRIALS[0]).is_dir())
        other = raw / "_determinism_trial_7"
        other.symlink_to(self.run_dir, target_is_directory=True)
        run_job._remove_trial_folders(record, self.run_dir)
        self.assertTrue(other.is_symlink())
        self.assertFalse((raw / TRIALS[0]).exists())

    def test_t9_job_ends_before_the_lock_is_adopted(self):
        def command(words):
            return [sys.executable, "-c", ME + "t.failing_leader(*sys.argv[1:])", *words]
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace)}), \
                mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", command), contextlib.redirect_stdout(out):
            cli.main(["start-check", "beamcopy", "r1", "--json"])
        self.assertEqual(json.loads(out.getvalue())["status"], "started")
        self.groups.append(run_job.read_record(self.run_dir)["pid"])
        body = self.ended_check()
        self.assertEqual(body["status"], "error", body)
        deadline = time.monotonic() + 30
        while self.lock.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.lock.exists())


def ended_job(status: str) -> dict:
    result = None if status in ("stopped", "lost") else standin_body(status)
    return {"status": status, "result": result, "message": "m", "started_at": "2026-12-26 10:00:00"}


class MenuTexts(unittest.TestCase):
    def test_t8_each_ended_word(self):
        want = {"deterministic": "reproducible at 1 thread (6 solves",
                "non_deterministic": "NOT reproducible", "not_compared": "nothing compared",
                "error": "failed: stand-in error", "stopped": "stopped", "lost": "did not finish"}
        for word, text in want.items():
            lines = cli.job_ended_lines(ended_job(word), None, True)
            self.assertIn(text, lines[0], word)
            self.assertIn("determinism check", lines[0])
            self.assertNotIn("no usable results", lines[0])
            mark = cli.job_project_mark(ended_job(word), None, True)
            if word == "deterministic":
                self.assertIsNone(mark)
            else:
                self.assertIn("determinism check", mark)


class MenuScreens(menu._Menu):
    def test_t8_live_check_job_on_the_screens(self):
        solver_input(self.run_dir())
        with mock.patch.object(run_job, "job_command", standin_command("sleep", self.projects)):
            self.assertEqual(cli.job_body("start-check", "proj", "run1")["status"], "started")
        self.note_groups()
        self.adopted()
        self.assertIn("determinism check running in the background since", self.project_lines()["run1"])
        with typed() as (_, out):
            self.assertTrue(cli.print_busy_line("proj", "run1", cli.job_body("run-status", "proj", "run1")))
            self.assertTrue(cli.print_busy_line("proj", "run2", None))
        self.assertEqual(out.getvalue().count("has a determinism check running"), 2)
        text, _ = self.run_screen()
        self.assertIn("Follow the background check", text)
        self.assertIn("Stop the background check", text)
        with mock.patch.object(cli, "choose", return_value=None), typed() as (_, out):
            cli.follow_background_run("proj", "run1")
        self.assertIn("background determinism check (job", out.getvalue())
        with mock.patch.object(prompts, "ask_yes_no", return_value=True) as asked, typed() as (_, out):
            self.assertTrue(cli.stop_background_run("proj", "run1"))
        self.assertIn("determinism check", asked.call_args.args[0])
        self.assertNotIn("no usable results", asked.call_args.args[0] + out.getvalue())
        self.assertIn("determinism check of run1 was not completed", out.getvalue())
        text, _ = self.run_screen()
        self.assertIn("Background determinism check was stopped", text)


if __name__ == "__main__":
    unittest.main()
