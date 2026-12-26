"""
GM.4.2.b: a run as a background job. `fea start-run`, `fea run-status`, `fea stop-run`
(cli.job_command, core/run_job.py, core/job_json.py) and the lock that passes to the job
(core/run_lock.py: hand_over, adopt_job).

Cases B1 to B6 and B8 to B10 of the leaf's plan (PLAN.md with Amendment A); B7 (the MCP door) is
tests/test_mcp_job_tools_gm42b.py. NO solver and NO mesher is started: the job's "run" is a
STAND-IN. The job command is replaced by a small leader process (it relays its child's output as
cli.py's `fea run --json` relay does) whose child is the stand-in run: it adopts the run's lock
as run.py does (run_lock.adopt_job), then sleeps, or ends with a body of a given status.
What no test here reaches: a real `fea run --json` as the job (the solver; run.py's own adoption
of the lock inside run()), which the Tester's P3 holds when a solver may start.

Run with:
    python -m unittest tests.test_run_job_gm42b -v
"""

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
import view
from core import job_json, run_job, run_json, run_layout, run_lock
from core.logging_setup import PipelineError
from tools import mesh_menu

from tests import _project_builder as beam

PIPELINE = Path(__file__).resolve().parents[1]
LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails


def standin_leader(run_dir: str, status: str) -> None:
    """The job's leading process: starts the stand-in run in its own group, relays its stdout."""
    code = "import sys; from tests import test_run_job_gm42b as t; t.standin_run(*sys.argv[1:])"
    done = subprocess.run([sys.executable, "-c", code, run_dir, status], stdout=subprocess.PIPE)
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.exit(done.returncode)


def standin_run(run_dir: str, status: str) -> None:
    """The stand-in of run.py inside the job: the lock is adopted as run.run does; then it sleeps
    ("sleep"), or ends with ONE body of that status as `fea run --json` writes it."""
    token_in_env = run_lock.TOKEN_ENV in os.environ
    if status == "stubborn":                     # a run that does not end at SIGTERM
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    hold = run_lock.adopt_job(run_dir)
    marks = Path(run_dir) / "standin.json"
    marks.write_text(json.dumps({"pid": os.getpid(), "adopted": hold is not None,
                                 "token_in_env_before": token_in_env,
                                 "token_in_env_after": run_lock.TOKEN_ENV in os.environ}),
                     encoding="utf-8")
    if status in ("sleep", "stubborn"):
        time.sleep(600)
        return
    body = standin_body(status, Path(run_dir).name)
    if hold is not None:
        run_lock.release(hold)
    sys.stdout.write(run_json.dumps(body))
    sys.stdout.flush()
    sys.exit(body["exit_code"])


def standin_body(status: str, run: str) -> dict:
    """A body of `fea run --json` of that status, as the schema of core/run_json.py wants it."""
    more = {"untrusted": {"untrusted_reasons": ["stand-in reason"]},
            "resource_stop": {"stop_reason": "memory_budget"}}.get(status, {})
    return run_json.build_body(status, run_json.EXIT_CODES[status],
                               "" if status == "ok" else f"stand-in {status}",
                               project="beamcopy", run=run, **more)


def standin_command(status: str, projects):
    """In the place of run_job.job_command: the words of the run give the stand-in its run folder."""
    def command(run_words):
        assert run_words[0] == "run" and run_words[-1] == "--json", run_words
        run_dir = run_layout.run_root(Path(projects) / run_words[1], run_words[2])
        code = "import sys; from tests import test_run_job_gm42b as t; t.standin_leader(*sys.argv[1:])"
        return [sys.executable, "-c", code, str(run_dir), status]
    return command


def starter_main(projects: str, run: str, status: str) -> None:
    """A process that calls `fea start-run` with the stand-in job, prints the body and then
    stays (the test ends it with SIGKILL)."""
    with mock.patch.object(cli, "PROJECTS_DIR", Path(projects)), \
            mock.patch.object(run_job, "job_command", standin_command(status, projects)):
        cli.main(["start-run", "beamcopy", run, "--json"])
    sys.stdout.flush()
    time.sleep(600)


def group_of(pid: int) -> list:
    return run_job.group_members(pid)


@unittest.skipIf(sys.platform == "win32", "a background job needs a POSIX process group")
class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name).resolve() / "ws"
        self.projects = self.workspace / "projects"
        self.projects.mkdir(parents=True)
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run(self.project, "r1")
        self.lock = run_layout.lock_file(self.run_dir)
        self.groups = []
        self.addCleanup(self.end_all)

    def end_all(self):
        """No stand-in is left running: every group a test started is ended and reaped."""
        for group in self.groups:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        for process in list(run_job._STARTED):
            with contextlib.suppress(Exception):
                process.wait(timeout=30)
            run_job._STARTED.remove(process)
        deadline = time.monotonic() + 30
        for group in self.groups:
            while group_of(group) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(group_of(group), [], "a stand-in process was left running")

    def fea(self, argv, standin="sleep"):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", standin_command(standin, self.projects)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(argv)
        return code, out.getvalue()

    def body(self, argv, standin="sleep"):
        code, text = self.fea([*argv, "--json"], standin)
        body = json.loads(text)                                  # ONE JSON object, nothing else
        self.assertEqual(tuple(body), job_json.KEYS)
        self.assertEqual(body["exit_code"], code)
        self.assertEqual(body["command"], argv[0])
        return body

    def start(self, run="r1", standin="sleep"):
        body = self.body(["start-run", "beamcopy", run], standin)
        if body["status"] == "started":
            record = run_job.read_record(run_layout.run_root(self.project, run))
            self.groups.append(record["pid"])
        return body

    def standin(self, run_dir=None) -> dict:
        """What the stand-in run wrote about itself (waits until it has adopted the lock)."""
        marks = Path(run_dir or self.run_dir) / "standin.json"
        deadline = time.monotonic() + LIMIT
        while time.monotonic() < deadline:
            with contextlib.suppress(OSError, ValueError):
                return json.loads(marks.read_text(encoding="utf-8"))
            time.sleep(0.05)
        self.fail("the stand-in run did not start")

    def ended(self, argv=("run-status", "beamcopy", "r1")) -> dict:
        deadline = time.monotonic() + LIMIT
        while True:
            body = self.body(list(argv))
            if body["status"] != "running" or time.monotonic() > deadline:
                return body
            time.sleep(0.1)


class StartStatusStopTests(_Base):
    def test_b1_start_returns_at_once_and_status_says_running_with_exit_code_4(self):
        began = time.monotonic()
        body = self.start()
        self.assertLess(time.monotonic() - began, 5.0)
        self.assertEqual((body["status"], body["exit_code"]), ("started", 0))
        self.assertRegex(body["job"], run_job.JOB_ID)
        self.assertEqual((body["project"], body["run"]), ("beamcopy", "r1"))
        marks = self.standin()
        self.assertEqual((marks["adopted"], marks["token_in_env_before"], marks["token_in_env_after"]),
                         (True, True, False))                     # no child of the run gets the token
        status = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual((status["status"], status["exit_code"]), ("running", 4))
        self.assertEqual(status["job"], body["job"])
        self.assertIsInstance(status["seconds"], int)
        self.assertEqual(status["log_tail"], [])                  # the stand-in writes no pipeline log
        self.assertIsNone(status["result"])
        self.assertIn("NOT finished", status["message"])
        self.assertIn("read no result of this run meanwhile", status["message"])
        self.assertEqual(job_json.STATUS_EXIT_CODES["running"], 4)
        self.assertEqual([word for word, code in job_json.STATUS_EXIT_CODES.items() if code == 4],
                         ["running"])                             # no other status has the code
        self.assertEqual([word for word, code in job_json.STATUS_EXIT_CODES.items() if code == 0], ["ok", "deterministic", "not_compared"])
        # The lock passed to the job: its holder is the stand-in run itself, what = job.
        record = json.loads(self.lock.read_text(encoding="utf-8"))
        self.assertEqual((record["what"], record["pid"]), ("job", marks["pid"]))
        job = run_job.read_record(self.run_dir)
        self.assertEqual(record["token"], job["token"])
        self.assertNotIn(str(self.project), json.dumps(job))      # no path, no name in the record
        self.assertEqual(sorted(p.name for p in run_layout.job_dir(self.run_dir).iterdir()),
                         ["job.json", "job.log", "lock.json", "result.json"])

    def test_b1_a_running_answer_carries_the_last_lines_of_the_pipeline_log(self):
        self.start()
        self.standin()
        log = run_layout.ensure_parent(run_layout.pipeline_log_file(self.run_dir, "r1"))
        log.write_text("".join(f"line {n}\n" for n in range(25)), encoding="utf-8")
        status = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual(status["log_tail"], [f"line {n}" for n in range(15, 25)])
        code, text = self.fea(["run-status", "beamcopy", "r1"])   # the text form, the same facts
        self.assertEqual(code, 4)
        self.assertIn("run-status: running", text)
        self.assertIn("      line 24", text)

    def test_b2_an_ended_job_gives_the_word_the_code_and_the_body_of_its_run(self):
        for word, code in (("ok", 0), ("untrusted", 2), ("resource_stop", 3), ("error", 1)):
            with self.subTest(status=word):
                run = f"b2_{word}"
                beam.write_run(self.project, run)
                started = self.start(run, standin=word)
                self.assertEqual(started["status"], "started")
                body = self.ended(("run-status", "beamcopy", run))
                self.assertEqual((body["status"], body["exit_code"]), (word, code))
                self.assertEqual(body["result"], standin_body(word, run))
                self.assertEqual(body["job"], started["job"])
                self.assertIsNone(body["seconds"])
                # the job's run removed its lock; record, result and log outlive the job
                run_dir = run_layout.run_root(self.project, run)
                self.assertEqual(sorted(p.name for p in run_layout.job_dir(run_dir).iterdir()),
                                 ["job.json", "job.log", "result.json"])

    def test_b2_another_word_of_the_run_is_error_with_the_answer_whole(self):
        self.start(standin="unknown_run")
        body = self.ended()
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertEqual(body["result"]["status"], "unknown_run")
        self.assertIn("'unknown_run'", body["message"])

    def test_b3_a_job_ended_by_sigkill_is_lost(self):
        started = self.start()
        self.standin()
        os.killpg(self.groups[0], signal.SIGKILL)
        body = self.ended()
        self.assertEqual((body["status"], body["exit_code"]), ("lost", 1))
        self.assertEqual(body["job"], started["job"])
        self.assertIsNone(body["result"])
        self.assertIn("left no answer", body["message"])

    def test_b4_stop_ends_every_process_removes_the_lock_and_writes_the_marker(self):
        started = self.start()
        marks = self.standin()
        group = self.groups[0]
        self.assertIn(marks["pid"], group_of(group))
        began = time.monotonic()
        body = self.body(["stop-run", "beamcopy", "r1"])
        self.assertEqual((body["status"], body["exit_code"], body["job"]), ("stopped", 0, started["job"]))
        self.assertLess(time.monotonic() - began, 15.0)
        self.assertEqual(group_of(group), [])                     # no process of the job's group is left
        self.assertFalse(self.lock.exists())                      # the lock is gone
        status = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual((status["status"], status["exit_code"]), ("stopped", 1))
        marker = run_layout.solve_failed_file(run_layout.results_dir(self.run_dir))
        text = marker.read_text(encoding="utf-8")
        self.assertIn("Stopped by `fea stop-run` at ", text)
        self.assertIn("incomplete or of an earlier solve", text)
        self.assertEqual(text.count("\n"), 1)                     # one line
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            report = view.json_body([str(self.project), "r1", "--report", "--no-open"])
        self.assertEqual((report["status"], report["exit_code"]), ("solve_failed", 1))
        # ruling (b): a REFUSED report removed nothing of the ended job
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "stopped")
        again = self.body(["stop-run", "beamcopy", "r1"])
        self.assertEqual((again["status"], again["exit_code"]), ("not_running", 1))

    def test_b4_stop_on_a_job_that_ended_already_changes_nothing(self):
        self.start(standin="ok")
        self.assertEqual(self.ended()["status"], "ok")
        before = {p.name: p.read_bytes() for p in run_layout.job_dir(self.run_dir).iterdir()}
        body = self.body(["stop-run", "beamcopy", "r1"])
        self.assertEqual((body["status"], body["exit_code"]), ("not_running", 1))
        self.assertEqual({p.name: p.read_bytes() for p in run_layout.job_dir(self.run_dir).iterdir()}, before)
        self.assertFalse(run_layout.solve_failed_file(run_layout.results_dir(self.run_dir)).exists())
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "ok")

    def test_b5_a_second_start_is_locked_on_the_run_and_busy_on_another_run(self):
        started = self.start()
        self.standin()
        again = self.body(["start-run", "beamcopy", "r1"])
        self.assertEqual((again["status"], again["exit_code"]), ("locked", 1))
        self.assertIn("is in use: job (process ", again["message"])
        other_dir = beam.write_run(self.project, "r2")
        busy = self.body(["start-run", "beamcopy", "r2"])
        self.assertEqual((busy["status"], busy["exit_code"]), ("busy", 1))
        self.assertIn(started["job"], busy["message"])
        self.assertIn("run 'r1' of project 'beamcopy'", busy["message"])
        self.assertFalse(os.path.lexists(run_layout.job_dir(other_dir)))   # nothing left on the other run
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "running")
        # when the job has ended, another run can be started
        self.assertEqual(self.body(["stop-run", "beamcopy", "r1"])["status"], "stopped")
        self.assertEqual(self.start("r2", standin="ok")["status"], "started")
        self.assertEqual(self.ended(("run-status", "beamcopy", "r2"))["status"], "ok")

    def test_b6_another_job_id_is_other_job_and_changes_nothing(self):
        started = self.start()
        self.standin()
        other = "job-20200101-000000-abcdef"
        for command in ("run-status", "stop-run"):
            with self.subTest(command=command):
                body = self.body([command, "beamcopy", "r1", "--job", other])
                self.assertEqual((body["status"], body["exit_code"], body["job"]),
                                 ("other_job", 1, started["job"]))
        self.assertEqual(self.body(["run-status", "beamcopy", "r1", f"--job={started['job']}"])["status"],
                         "running")                               # the job was not ended by the refused stop

    def test_b10_a_foreground_door_removes_the_record_of_an_ended_job(self):
        self.start(standin="ok")
        self.assertEqual(self.ended()["status"], "ok")
        with mock.patch.object(mesh_menu, "_build_run_mesh", return_value={"standin": True}) as build:
            mesh_menu.build_run_mesh(self.project, "r1", "tet", 5.0)   # the mesh door, its build a stand-in
        build.assert_called_once()
        body = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual((body["status"], body["exit_code"], body["job"]), ("no_job", 1, None))
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))
        self.assertEqual(self.body(["stop-run", "beamcopy", "r1"])["status"], "no_job")

    def test_b10_a_door_never_removes_the_record_of_a_live_job(self):
        self.start()
        self.standin()
        self.assertFalse(run_job.clear_ended(self.run_dir))
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "running")

    def test_the_refusals_before_any_job(self):
        rows = ((["run-status", "beamcopy", "r1"], "no_job", 1),
                (["stop-run", "beamcopy", "r1"], "no_job", 1),
                (["start-run", "nosuchproject", "r1"], "unknown_project", 1),
                (["run-status", "beamcopy", "nosuchrun"], "unknown_run", 1),
                (["stop-run", "beamcopy"], "usage_error", 2),
                (["start-run", "beamcopy", "r1", "--job", "job-20200101-000000-abcdef"], "usage_error", 2),
                (["run-status", "beamcopy", "r1", "--job", "../x"], "usage_error", 2),
                (["run-status", "beamcopy", "r1", "--accept-resource-risk", "memory_budget"], "usage_error", 2),
                (["stop-run", "beamcopy", "r1", "--yes"], "usage_error", 2))
        for argv, word, code in rows:
            with self.subTest(argv=argv):
                body = self.body(argv)
                self.assertEqual((body["status"], body["exit_code"]), (word, code))
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))

    def test_the_job_command_is_fea_run_json_with_the_override_words_handed_on(self):
        seen = []

        def spy(run_words):
            seen.append(list(run_words))
            return standin_command("ok", self.projects)(run_words)
        for extra in ([], ["--accept-resource-risk", "memory_budget"],
                      ["--accept-resource-risk=node_ceiling", "--accept-resource-risk", "memory_budget"]):
            with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                    mock.patch.object(run_job, "job_command", spy), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["start-run", "beamcopy", "r1", *extra, "--json"]), 0)
            self.groups.append(run_job.read_record(self.run_dir)["pid"])
            self.assertEqual(self.ended()["status"], "ok")
        self.assertEqual(seen, [
            ["run", "beamcopy", "r1", "--json"],
            ["run", "beamcopy", "r1", "--accept-resource-risk", "memory_budget", "--json"],
            ["run", "beamcopy", "r1", "--accept-resource-risk", "node_ceiling",
             "--accept-resource-risk", "memory_budget", "--json"]])
        self.assertEqual(run_job.job_command(["run", "p", "r", "--json"]),
                         [sys.executable, str(PIPELINE / "cli.py"), "run", "p", "r", "--json"])

    def test_a_job_that_cannot_be_started_leaves_nothing(self):
        def broken(run_words):
            return [str(self.projects / "no_such_program")]
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", broken), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = cli.main(["start-run", "beamcopy", "r1", "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual((body["status"], code), ("error", 1))
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))


def tree(folder) -> dict:
    """Every name under a folder with the bytes of its files (the stand-in's own note left out)."""
    return {str(path.relative_to(folder)): (path.read_bytes() if path.is_file() else None)
            for path in sorted(Path(folder).rglob("*")) if path.name != "standin.json"}


class RoundTwoTests(_Base):
    """Round 2: row J3 of the Tester, C-31 and C-32 of the work review."""

    def ended_ok_job(self):
        self.assertEqual(self.start(standin="ok")["status"], "started")
        ended = self.ended()
        self.assertEqual(ended["status"], "ok")
        return ended

    def test_j3_a_refused_start_changes_nothing_of_the_run_and_its_ended_job_still_answers(self):
        ended = self.ended_ok_job()
        before = tree(self.run_dir)
        self.assertIn(".job/result.json", before)
        beam.write_run(self.project, "r2")
        self.assertEqual(self.start("r2")["status"], "started")            # a live job of ANOTHER run
        self.standin(run_layout.run_root(self.project, "r2"))
        busy = self.body(["start-run", "beamcopy", "r1"])
        self.assertEqual((busy["status"], busy["exit_code"]), ("busy", 1))
        self.assertEqual(tree(self.run_dir), before)                        # record, result, log: byte for byte
        again = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual((again["status"], again["job"], again["result"]),
                         ("ok", ended["job"], ended["result"]))
        self.assertIn("nothing of run 'r1' was changed", busy["message"])
        self.assertIn("you did not start", busy["message"])
        # busy at the SECOND look (two starts in one instant): the record is put back as it was
        live = ("beamcopy", "r2", run_job.read_record(run_layout.run_root(self.project, "r2")))
        with mock.patch.object(run_job, "_other_live_job", side_effect=[None, live]):
            busy = self.body(["start-run", "beamcopy", "r1"])
        self.assertEqual(busy["status"], "busy")
        self.assertEqual(tree(self.run_dir), before)
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "ok")
        self.assertEqual(self.body(["stop-run", "beamcopy", "r2"])["status"], "stopped")
        # any other refusal: a writer of this process holds the run, and a study child
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        try:
            refused = self.body(["start-run", "beamcopy", "r1"])
            self.assertEqual((refused["status"], refused["exit_code"]), ("error", 1))
            self.assertEqual({k: v for k, v in tree(self.run_dir).items() if k != ".job/lock.json"}, before)
        finally:
            run_lock.release(hold)
        self.assertEqual(tree(self.run_dir), before)
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "ok")
        # a start that goes on replaces them
        self.assertEqual(self.start(standin="error")["status"], "started")
        self.assertEqual(self.ended()["status"], "error")

    def foreign_group(self) -> int:
        """A process group of live stand-ins whose first process has exited: nothing of a job."""
        shell = subprocess.Popen(["sh", "-c", "sleep 600 &"], start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        self.groups.append(shell.pid)
        shell.wait(timeout=30)
        deadline = time.monotonic() + LIMIT
        while len(group_of(shell.pid)) != 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(group_of(shell.pid)), 1)
        self.assertNotIn(shell.pid, group_of(shell.pid))
        return shell.pid

    def test_c31_a_foreign_group_is_never_signalled_and_is_not_running_or_busy(self):
        group = self.foreign_group()
        sleeper = group_of(group)
        other_dir = beam.write_run(self.project, "r2")
        for identity in ("Thu Jan  1 00:00:00 2026", None):
            with self.subTest(identity=identity):
                record = {"job": "job-20260101-000000-abcdef", "phase": "started", "pid": group,
                          "identity": identity, "host": "h", "token": "a" * 32,
                          "started_at": "2026-01-01 00:00:00", "started_epoch": 0.0, "stopped_at": None}
                run_layout.ensure_parent(run_layout.job_record_file(self.run_dir)).write_text(
                    json.dumps(record), encoding="utf-8")
                self.assertEqual(run_job.group_proof(record, self.run_dir), ("unproven", sleeper))
                self.assertEqual(run_job.job_alive(record, self.run_dir), "gone")
                status = self.body(["run-status", "beamcopy", "r1"])
                self.assertEqual((status["status"], status["exit_code"]), ("lost", 1))   # never `running`
                self.assertIsNone(run_job._other_live_job(self.projects, other_dir))      # not `busy`
                with mock.patch.object(run_job, "_signal_group") as signalled:
                    stop = self.body(["stop-run", "beamcopy", "r1"])
                signalled.assert_not_called()
                self.assertEqual((stop["status"], stop["exit_code"]), ("error", 1))
                stop = self.body(["stop-run", "beamcopy", "r1"])                           # for real
                self.assertEqual((stop["status"], stop["exit_code"]), ("error", 1))
                self.assertIn(f"group {group} cannot be shown to be those of the job", stop["message"])
                self.assertIn("Nothing was signalled", stop["message"])
                self.assertEqual(group_of(group), sleeper)                                 # the stand-in lives
                self.assertIsNone(run_job.read_record(self.run_dir)["stopped_at"])
        # a lock with the record's token whose holder is NO member of the group proves nothing
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        try:
            record["token"] = hold.token
            self.assertEqual(run_job.group_proof(record, self.run_dir)[0], "unproven")
        finally:
            run_lock.release(hold)

    def test_c31_a_run_that_ignores_sigterm_is_proven_again_and_ended_by_sigkill(self):
        self.start(standin="stubborn")
        marks = self.standin()
        group = self.groups[0]
        with mock.patch.object(run_job, "TERM_WAIT_S", 1.0):
            stop = self.body(["stop-run", "beamcopy", "r1"])
        self.assertEqual((stop["status"], stop["exit_code"]), ("stopped", 0))
        self.assertEqual(group_of(group), [])
        self.assertNotIn(marks["pid"], group_of(group))
        self.assertEqual(self.body(["run-status", "beamcopy", "r1"])["status"], "stopped")

    def test_c31_what_is_left_after_sigterm_and_is_not_proven_gets_no_sigkill(self):
        self.start(standin="stubborn")
        self.standin()
        group = self.groups[0]
        proofs = [("proven", []), ("unproven", [])]           # no member was seen at the first proof
        with mock.patch.object(run_job, "TERM_WAIT_S", 1.0), \
                mock.patch.object(run_job, "group_proof", side_effect=proofs), \
                mock.patch.object(run_job, "_signal_group", wraps=run_job._signal_group) as signalled:
            stop = self.body(["stop-run", "beamcopy", "r1"])
        self.assertEqual((stop["status"], stop["exit_code"]), ("error", 1))
        self.assertIn("NO forced end was sent", stop["message"])
        self.assertEqual([call.args[1] for call in signalled.call_args_list], [signal.SIGTERM])
        self.assertEqual(len(group_of(group)), 1)             # the run that ignored SIGTERM lives

    def test_c31_a_start_whose_own_identity_cannot_be_read_starts_nothing(self):
        with mock.patch.object(run_lock, "own_identity", return_value=None):
            body = self.body(["start-run", "beamcopy", "r1"])
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))

    def test_c32_a_study_child_is_refused_before_anything_is_created(self):
        child = run_layout.run_root(self.project, "r1/5mm")
        child.mkdir(parents=True)
        run_layout.config_file(child).write_bytes(run_layout.config_file(self.run_dir).read_bytes())
        before = tree(self.project)
        body = self.body(["start-run", "beamcopy", "r1/5mm"])
        self.assertEqual((body["status"], body["exit_code"], body["job"]), ("study_child", 1, None))
        self.assertEqual((body["project"], body["run"]), ("beamcopy", "r1/5mm"))
        self.assertIn("A background job is started for a run only", body["message"])
        self.assertEqual(tree(self.project), before)          # no lock, no record, no job folder
        self.assertEqual(job_json.START_EXIT_CODES["study_child"], 1)
        self.assertNotIn("study_child", job_json.STATUS_EXIT_CODES)
        self.assertNotIn("study_child", job_json.STOP_EXIT_CODES)
        self.assertEqual(self.body(["start-run", "beamcopy", "r1/7mm"])["status"], "unknown_run")


class DetachedTests(_Base):
    def terminal(self, *words):
        """A NEW process: the real `python cli.py <words>` on this test's workspace."""
        done = subprocess.run([sys.executable, str(PIPELINE / "cli.py"), *words, "--json"],
                              cwd=str(PIPELINE), capture_output=True, text=True, timeout=LIMIT,
                              env={**os.environ, "FEA_WORKSPACE": str(self.workspace), "FEA_NO_GUI": "1"})
        body = json.loads(done.stdout)
        self.assertEqual(body["exit_code"], done.returncode, done.stderr)
        return body

    def test_b8_the_job_goes_on_when_its_starter_is_killed_and_a_new_process_reads_it(self):
        code = "import sys; from tests import test_run_job_gm42b as t; t.starter_main(*sys.argv[1:])"
        starter = subprocess.Popen([sys.executable, "-c", code, str(self.projects), "r1", "sleep"],
                                   cwd=str(PIPELINE), stdout=subprocess.PIPE, text=True,
                                   env={**os.environ, "FEA_NO_GUI": "1"})
        try:
            started = json.loads(starter.stdout.readline())
            self.assertEqual(started["status"], "started")
            self.groups.append(run_job.read_record(self.run_dir)["pid"])
            marks = self.standin()
        finally:
            starter.kill()                                        # SIGKILL: the starter is gone
            starter.wait(timeout=30)
            starter.stdout.close()
        self.assertIn(marks["pid"], group_of(self.groups[0]))     # the job goes on
        status = self.terminal("run-status", "beamcopy", "r1")
        self.assertEqual((status["status"], status["exit_code"], status["job"]),
                         ("running", 4, started["job"]))
        stopped = self.terminal("stop-run", "beamcopy", "r1", "--job", started["job"])
        self.assertEqual((stopped["status"], stopped["exit_code"]), ("stopped", 0))
        self.assertEqual(group_of(self.groups[0]), [])
        self.assertEqual(self.terminal("run-status", "beamcopy", "r1")["status"], "stopped")

    def test_b9_running_while_any_process_of_the_group_lives_then_lost_and_the_lock_stale(self):
        self.start()
        marks = self.standin()
        leader = self.groups[0]
        self.assertNotEqual(leader, marks["pid"])
        os.kill(leader, signal.SIGKILL)                           # the leader alone; its run lives on
        for process in run_job._STARTED:
            process.wait(timeout=30)
        self.assertEqual(group_of(leader), [marks["pid"]])
        status = self.body(["run-status", "beamcopy", "r1"])
        self.assertEqual((status["status"], status["exit_code"]), ("running", 4))
        with self.assertRaises(run_lock.RunLocked) as refused:    # a second writer
            run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        self.assertIn(f"job (process {marks['pid']} on ", str(refused.exception))
        os.kill(marks["pid"], signal.SIGKILL)
        body = self.ended()
        self.assertEqual((body["status"], body["exit_code"]), ("lost", 1))
        err = io.StringIO()
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=err)   # the lock is stale: replaced
        self.assertTrue(hold.created)
        self.assertIn(f"job, process {marks['pid']}); it was replaced.", err.getvalue())
        run_lock.release(hold)


class LockSeamTests(_Base):
    def test_no_lock_file_while_the_token_is_in_the_environment_is_a_fault(self):
        with mock.patch.dict(os.environ, {run_lock.TOKEN_ENV: "a" * 32}), \
                mock.patch.object(run_lock, "_JOB_TOKEN", []):
            with self.assertRaises(PipelineError) as fault:
                run_lock.adopt_job(self.run_dir)
            self.assertNotIn(run_lock.TOKEN_ENV, os.environ)      # taken out at the first reading
        self.assertIn("is not there", str(fault.exception))
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))

    def test_without_its_token_in_the_lock_the_job_is_a_writer_like_any_other(self):
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH)    # a lock with another token
        before = self.lock.read_bytes()
        with mock.patch.dict(os.environ, {run_lock.TOKEN_ENV: "a" * 32}), \
                mock.patch.object(run_lock, "_JOB_TOKEN", []):
            self.assertIsNone(run_lock.adopt_job(self.run_dir))
        self.assertEqual(self.lock.read_bytes(), before)
        run_lock.release(hold)

    def test_a_process_without_the_token_adopts_nothing(self):
        with mock.patch.object(run_lock, "_JOB_TOKEN", []):
            self.assertIsNone(run_lock.adopt_job(self.run_dir))
            self.assertFalse(run_lock.is_job_process())
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)))


if __name__ == "__main__":
    unittest.main()
