"""
GM.4.2.a: one writer per run. The lock of a run (core/run_lock.py) and the doors that take it or
are refused by it.

Cases A1 to A9 of the leaf's plan (PLAN.md with Amendment A). NO solver and NO mesher is started:
the holder of a lock is a small child process that takes the lock and sleeps (holder_main), the
two processes that arrive together are small children too (contender_main), a dead holder is a
hand-written record, and where a door would mesh or solve, the part after the lock is replaced.
What no test here reaches: a real `fea mesh` and a real `fea run` with its report in one process
on a real mesh (tests/test_menu_parity.py and tests/test_results_raw.py hold that when a solver
may start).

Run with:
    python -m unittest tests.test_run_lock_gm42a -v
"""

import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
import view
from core import mesh_json, run_json, run_layout, run_lock, run_rename, view_json
from core.logging_setup import PipelineError
from solving import lifeline
from tools import mesh_cli, mesh_menu

from tests import _project_builder as beam

PIPELINE = Path(__file__).resolve().parents[1]
ROUNDS = 20
OTHER_IDENTITY = "Mon Jan 1 00:00:00 2001"


def holder_main(run_dir: str, what: str) -> None:
    """A child that takes the lock of a run like a door and then sleeps (a live writer)."""
    run_lock.take(run_dir, what)
    print("HELD", flush=True)
    time.sleep(600)


def contender_main(run_dir: str, go: str, done: str) -> None:
    """A child that takes the lock at the instant the file `go` appears; it says who won."""
    run_lock.own_identity()                      # read before the race, as a door's process has it
    print("READY", flush=True)
    limit = time.monotonic() + 60                # never a child left behind
    while not os.path.exists(go):
        if time.monotonic() > limit:
            return
        time.sleep(0.0005)
    try:
        hold = run_lock.take(run_dir, run_lock.WHAT_RUN)
    except run_lock.RunLocked as refused:
        print("REFUSED " + " ".join(str(refused).split()), flush=True)
        return
    print(f"WON {os.getpid()}", flush=True)
    while not os.path.exists(done) and time.monotonic() < limit:
        time.sleep(0.005)
    run_lock.release(hold)


def child(function: str, *words: str) -> subprocess.Popen:
    return child_env({}, function, *words)


def newcomer_main(run_dir: str) -> None:
    """A child that arrives at a run like a second writer and says what happened to it."""
    try:
        run_lock.take(run_dir, run_lock.WHAT_MESH)
    except run_lock.RunLocked as refused:
        print("REFUSED " + " ".join(str(refused).split()), flush=True)
        return
    print(f"WON {os.getpid()}", flush=True)


def child_env(extra: dict, function: str, *words: str) -> subprocess.Popen:
    code = f"import sys; from tests import test_run_lock_gm42a as t; t.{function}(*sys.argv[1:])"
    return subprocess.Popen([sys.executable, "-c", code, *words], cwd=str(PIPELINE), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**os.environ, "FEA_NO_GUI": "1", **extra})


def end(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=30)
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def dead_pid() -> int:
    """The pid of a process that has ended and was reaped."""
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait(timeout=30)
    return done.pid


def record_text(pid: int, identity, host=None, what="run", token="t" * 32) -> bytes:
    return (json.dumps({"what": what, "pid": pid, "identity": identity,
                        "host": socket.gethostname() if host is None else host,
                        "token": token, "at": "2026-12-25 10:00:00"}, sort_keys=True) + "\n").encode()


def tree(folder: Path) -> dict:
    """Every entry under a folder: files with their bytes, folders and links by kind."""
    seen = {}
    for path in sorted(folder.rglob("*")):
        key = str(path.relative_to(folder))
        if path.is_symlink():
            seen[key] = "link"
        elif path.is_dir():
            seen[key] = "dir"
        else:
            seen[key] = path.read_bytes()
    return seen


@unittest.skipIf(sys.platform == "win32", "the identity of a process is read with ps")
class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.projects = Path(self._tmp.name).resolve()
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run(self.project, "r1")
        self.lock = run_layout.lock_file(self.run_dir)
        self.job_dir = run_layout.job_dir(self.run_dir)

    def write_lock(self, data: bytes) -> None:
        self.job_dir.mkdir(exist_ok=True)
        self.lock.write_bytes(data)

    def live_holder(self, what="run", run_dir=None) -> subprocess.Popen:
        holder = child("holder_main", str(run_dir or self.run_dir), what)
        self.addCleanup(end, holder)
        line = holder.stdout.readline()
        if line.strip() != "HELD":
            self.fail(f"the stand-in holder did not take the lock: {line!r} {holder.stderr.read()}")
        return holder

    def results(self) -> None:
        """Hand-made result files, so that the report door reaches its lock."""
        res = run_layout.results_dir(self.run_dir)
        frd = run_layout.frd_file(res, run_layout.jobname(self.project, "r1"))
        run_layout.ensure_parent(frd).write_text("hand-made frd\n", encoding="utf-8")
        run_layout.vtu_for_frd(frd).write_text("<VTKFile/>\n", encoding="utf-8")

    def fea(self, argv, typed=()):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch("builtins.input", side_effect=list(typed)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(argv)
        return code, out.getvalue()

    def assert_no_lock(self):
        self.assertFalse(os.path.lexists(self.job_dir), "the lock's folder is left")


class RaceTests(_Base):
    def race(self, stale: bytes | None):
        go, done = self.projects / "go", self.projects / "done"
        for mark in (go, done):
            mark.unlink(missing_ok=True)
        if stale is not None:
            self.write_lock(stale)
        pair = [child("contender_main", str(self.run_dir), str(go), str(done)) for _ in range(2)]
        try:
            for process in pair:
                self.assertEqual(process.stdout.readline().strip(), "READY")
            go.write_text("go", encoding="utf-8")
            said = [process.stdout.readline().strip() for process in pair]
            winners = [line for line in said if line.startswith("WON ")]
            refused = [line for line in said if line.startswith("REFUSED ")]
            self.assertEqual((len(winners), len(refused)), (1, 1), said)
            winner = int(winners[0].split()[1])
            self.assertIn(winner, [process.pid for process in pair])
            self.assertIn(f"(process {winner} on ", refused[0])        # the line names the winner
            self.assertIn("Nothing was changed.", refused[0])
            record = json.loads(self.lock.read_text(encoding="utf-8"))
            self.assertEqual(record["pid"], winner)
            done.write_text("done", encoding="utf-8")
            errors = [process.communicate(timeout=30)[1] for process in pair]
            self.assertEqual([process.returncode for process in pair], [0, 0], errors)
            return winner, [process.pid for process in pair], errors
        finally:
            for process in pair:
                end(process)

    def test_a1_two_processes_at_the_same_instant_exactly_one_wins(self):
        for round_ in range(ROUNDS):
            with self.subTest(round=round_):
                self.race(None)
                self.assert_no_lock()

    def test_a9_a_stale_lock_and_two_processes_exactly_one_wins(self):
        gone = dead_pid()
        for round_ in range(ROUNDS):
            with self.subTest(round=round_):
                winner, pids, errors = self.race(record_text(gone, OTHER_IDENTITY))
                said = [f"process {gone}); it was replaced." in text for text in errors]
                self.assertEqual(said, [pid == winner for pid in pids], errors)   # the holder says it, only it
                self.assert_no_lock()


class StaleAndLiveTests(_Base):
    def take(self):
        err = io.StringIO()
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=err)
        return hold, err.getvalue()

    def assert_replaced(self, stale_pid: int):
        hold, said = self.take()
        self.assertTrue(hold.created)
        self.assertEqual(said, run_lock.REPLACED_LINE.format(run="r1", what="run", pid=stale_pid) + "\n")
        record = json.loads(self.lock.read_text(encoding="utf-8"))
        self.assertEqual((record["pid"], record["what"], record["token"], record["host"]),
                         (os.getpid(), "mesh", hold.token, socket.gethostname()))
        self.assertEqual(record["identity"], lifeline.read_identity(os.getpid())[1])
        self.assertEqual(sorted(record), sorted(run_lock.RECORD_KEYS))
        self.assertEqual([p.name for p in self.job_dir.iterdir()], [self.lock.name])   # no moved file left
        run_lock.release(hold)
        self.assert_no_lock()

    def assert_refused(self, checked: bool, names: str):
        before = tree(self.run_dir)
        with self.assertRaises(run_lock.RunLocked) as caught:
            run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        self.assertEqual(caught.exception.checked, checked)
        self.assertIn(names, str(caught.exception))
        self.assertIn("Nothing was changed.", str(caught.exception))
        self.assertEqual(tree(self.run_dir), before)                # never replaced, never removed
        return str(caught.exception)

    def test_a2_a_holder_pid_that_does_not_exist_is_replaced(self):
        gone = dead_pid()
        self.write_lock(record_text(gone, OTHER_IDENTITY))
        self.assert_replaced(gone)

    def test_a2_a_holder_pid_with_another_identity_is_replaced(self):
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        self.addCleanup(end, sleeper)
        self.write_lock(record_text(sleeper.pid, OTHER_IDENTITY))    # that pid now is another process
        self.assert_replaced(sleeper.pid)

    def test_a2_a_lock_of_a_live_other_process_is_never_replaced(self):
        holder = self.live_holder(what="run")
        text = self.assert_refused(True, f"(process {holder.pid} on {socket.gethostname()}, since ")
        self.assertIn(str(self.lock), text)
        self.assertIn("Run 'r1' is in use: run ", text)

    def test_a2_a_live_holder_and_a_newcomer_under_another_tz_refused_never_replaced(self):
        # Work review C-21: the identity is a start time as TEXT, printed as local time. A holder
        # and a newcomer whose TZ differ must still read ONE text for the live holder.
        holder = child_env({"TZ": "Asia/Kolkata"}, "holder_main", str(self.run_dir), "run")
        self.addCleanup(end, holder)
        self.assertEqual(holder.stdout.readline().strip(), "HELD", "the stand-in holder took no lock")
        before = self.lock.read_bytes()
        for zone in ("UTC", "America/New_York", "Pacific/Auckland"):
            with self.subTest(newcomer_tz=zone):
                newcomer = child_env({"TZ": zone}, "newcomer_main", str(self.run_dir))
                try:
                    said, errors = newcomer.communicate(timeout=60)
                finally:
                    end(newcomer)
                self.assertTrue(said.startswith("REFUSED "), (said, errors))
                self.assertIn(f"(process {holder.pid} on {socket.gethostname()}, since ", said)
                self.assertNotIn("it was replaced", errors)
                self.assertEqual(self.lock.read_bytes(), before)     # never replaced
        self.assertIsNone(holder.poll())

    def test_ps_is_started_with_tz_utc_beside_lc_all_c_for_every_identity_reading(self):
        with mock.patch.dict(os.environ, {"TZ": "America/New_York", "LC_ALL": "de_DE.UTF-8"}), \
                mock.patch.object(lifeline.subprocess, "run", wraps=lifeline.subprocess.run) as ps:
            state, text = lifeline.read_identity(os.getpid())
        self.assertEqual(state, "alive")
        env = ps.call_args.kwargs["env"]
        self.assertEqual((env["TZ"], env["LC_ALL"]), ("UTC", "C"))
        self.assertEqual(text, lifeline.read_identity(os.getpid())[1])   # one text under any TZ

    def test_a_lock_whose_record_could_not_be_written_is_removed_before_the_refusal(self):
        # Work review C-23 (i): no empty lock file is left to refuse every later door.
        for fault in (OSError(28, "No space left on device"), 0):
            with self.subTest(fault=fault):
                effect = {"side_effect": fault} if isinstance(fault, OSError) else {"return_value": 0}
                with mock.patch.object(run_lock.os, "write", **effect), \
                        self.assertRaises(PipelineError) as caught:
                    run_lock.take(self.run_dir, run_lock.WHAT_MESH)
                self.assertNotIsInstance(caught.exception, run_lock.RunLocked)
                self.assertIn(str(self.lock), str(caught.exception))
                self.assertIn("could not be written", str(caught.exception))
                self.assert_no_lock()
                self.assertEqual(run_lock._HELD.get(str(self.lock)), None)
                run_lock.release(run_lock.take(self.run_dir, run_lock.WHAT_MESH))   # the next door goes on
                self.assert_no_lock()

    def test_a2_an_identity_that_cannot_be_read_is_live(self):
        gone = dead_pid()
        self.write_lock(record_text(gone, OTHER_IDENTITY))
        with mock.patch.object(lifeline, "read_identity", return_value=("unreadable", None)):
            text = self.assert_refused(False, f"the identity of process {gone} could not be read")
        self.assertIn(f"its lock file {self.lock} could not be checked", text)
        self.assertIn("Remove that file by hand only when no pipeline process works on this run.", text)

    def test_a2_a_record_of_another_host_is_live(self):
        self.write_lock(record_text(dead_pid(), OTHER_IDENTITY, host="another-machine"))
        with mock.patch.object(lifeline, "read_identity") as read:
            self.assert_refused(False, "it was written on another machine ('another-machine')")
        read.assert_not_called()                                    # the local ps says nothing of that pid

    def test_a2_a_record_without_identity_and_one_that_does_not_parse_are_live(self):
        for data, why in ((record_text(dead_pid(), None), "its record holds no identity"),
                          (b"{ not a record", "its record cannot be read as a lock record"),
                          (b"", "its record cannot be read as a lock record")):
            with self.subTest(why=why, data=data):
                self.write_lock(data)
                with mock.patch.object(run_lock, "READ_WAIT_S", 0.05):
                    self.assert_refused(False, why)

    def test_a7_a_door_ended_by_sigkill_leaves_a_lock_the_next_door_replaces(self):
        holder = self.live_holder(what="run")
        os.kill(holder.pid, signal.SIGKILL)                          # no finally runs: the lock stays
        holder.wait(timeout=30)
        self.assertTrue(self.lock.is_file())
        self.assertEqual(json.loads(self.lock.read_text(encoding="utf-8"))["pid"], holder.pid)
        self.assert_replaced(holder.pid)

    def test_the_own_identity_is_read_once_per_process(self):
        with mock.patch.object(run_lock, "_OWN_IDENTITY", []), \
                mock.patch.object(lifeline, "read_identity", wraps=lifeline.read_identity) as read:
            for _ in range(3):
                run_lock.release(run_lock.take(self.run_dir, run_lock.WHAT_RUN))
        self.assertEqual(read.call_count, 1)
        self.assert_no_lock()

    def test_a_door_removes_only_a_lock_that_still_holds_its_token(self):
        hold = run_lock.take(self.run_dir, run_lock.WHAT_RUN)
        other = record_text(os.getpid(), lifeline.read_identity(os.getpid())[1], token="x" * 32)
        self.lock.write_bytes(other)                                 # the seam of leaf b: another token
        run_lock.release(hold)
        self.assertEqual(self.lock.read_bytes(), other)


class LockedDoorTests(_Base):
    """A3 and A4: the doors on a run whose lock a LIVE stand-in holds."""

    def setUp(self):
        super().setUp()
        self.results()
        self.holder = self.live_holder(what="run")
        self.named = f"(process {self.holder.pid} on "
        self.before = tree(self.projects)

    def assert_unchanged(self):
        self.assertEqual(tree(self.projects), self.before)

    def assert_locked(self, body, table, **facts):
        self.assertEqual((body["status"], body["exit_code"]), ("locked", 1), body)
        self.assertEqual(table["locked"], 1)
        self.assertIn(self.named, body["message"])
        for key, value in facts.items():
            self.assertEqual(body[key], value, key)
        self.assert_unchanged()

    def quiet(self, call):
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return call(), sink.getvalue()

    def test_a3_fea_run_json_is_refused_before_any_file_changes(self):
        with mock.patch.object(run_module, "_run_core") as core:
            body, said = self.quiet(lambda: run_module.json_body([str(self.project), "r1"]))
        core.assert_not_called()
        self.assert_locked(body, run_json.EXIT_CODES, project="beamcopy", run="r1",
                           run_folder=None, summary_path=None, error=body["message"])
        self.assertIn("PIPELINE ERROR", said)
        self.assertFalse(run_layout.summary_file(self.run_dir).exists())    # the refused call wrote none

    def test_a3_fea_mesh_json_is_refused_before_any_file_changes(self):
        from meshing import mesh_sizing
        with mock.patch.object(mesh_sizing, "size_tet_mesh") as tet, \
                mock.patch.object(mesh_sizing, "size_hex_mesh") as hexa:
            for words in ([], ["--hex"]):
                body, _ = self.quiet(lambda: mesh_cli.json_body([str(self.project), "r1", *words]))
                self.assert_locked(body, mesh_json.EXIT_CODES, project="beamcopy", run="r1",
                                   run_folder=str(self.run_dir), mesh_path=None)
        tet.assert_not_called()
        hexa.assert_not_called()

    def test_a3_fea_view_report_json_is_refused_before_any_file_changes(self):
        body, _ = self.quiet(lambda: view.json_body([str(self.project), "r1", "--report", "--no-open"]))
        self.assert_locked(body, view_json.EXIT_CODES, project="beamcopy", run="r1", report_path=None)

    def test_a3_the_three_doors_as_processes_give_one_body_and_exit_code_1(self):
        for words in (["run.py", str(self.project), "r1", "--json"],
                      ["-m", "tools.mesh_cli", str(self.project), "r1", "--json"],
                      ["view.py", str(self.project), "r1", "--report", "--no-open", "--json"]):
            with self.subTest(door=words[0:2]):
                done = subprocess.run([sys.executable, *words], cwd=str(PIPELINE), capture_output=True,
                                      text=True, timeout=300, env={**os.environ, "FEA_NO_GUI": "1"})
                body = json.loads(done.stdout)
                self.assertEqual((done.returncode, body["status"], body["exit_code"]), (1, "locked", 1),
                                 done.stderr)
                self.assertIn(self.named, body["message"])
                self.assert_unchanged()

    def test_a3_the_mesh_build_functions_refuse_and_start_no_mesher(self):
        with mock.patch.object(mesh_menu, "_build_run_mesh") as tet, \
                mock.patch.object(mesh_menu, "_build_run_hex_mesh") as hexa:
            with self.assertRaises(run_lock.RunLocked):
                mesh_menu.build_run_mesh(self.project, "r1", "tet", 5.0)
            with self.assertRaises(run_lock.RunLocked):
                mesh_menu.build_run_hex_mesh(self.project, "r1", 4, 4, 4, 1, 2)
        tet.assert_not_called()
        hexa.assert_not_called()
        self.assert_unchanged()

    def test_a4_delete_run_rename_run_and_edit_run_are_refused(self):
        for argv in (["delete-run", "beamcopy", "r1", "--yes"], ["delete-run", "beamcopy", "r1"],
                     ["rename-run", "beamcopy", "r1", "r9"],
                     ["edit-run", "beamcopy", "r1", "--material", "al6061", "--allow-stale-results"]):
            with self.subTest(argv=argv):
                code, out = self.fea(argv)
                self.assertEqual(code, 1, out)
                self.assertIn(self.named, out)
                self.assert_unchanged()

    def test_a4_delete_project_and_rename_project_are_refused(self):
        for argv in (["delete-project", "beamcopy", "--yes", "--confirm-name", "beamcopy"],
                     ["rename-project", "beamcopy", "other"]):
            with self.subTest(argv=argv):
                code, out = self.fea(argv)
                self.assertEqual(code, 1, out)
                self.assertIn(self.named, out)
                self.assert_unchanged()

    def test_a4_the_rename_functions_refuse(self):
        with self.assertRaises(run_rename.RenameRefused) as caught:
            run_rename.rename_run(self.project, "r1", "r9")
        self.assertIn(self.named, str(caught.exception))
        with self.assertRaises(run_rename.RenameRefused) as caught:
            run_rename.rename_project(self.projects, "beamcopy", "other")
        self.assertIn(self.named, str(caught.exception))
        self.assert_unchanged()

    def test_a4_the_menus_delete_a_run_is_refused_before_its_question(self):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch("builtins.input", side_effect=["1"]) as typed, contextlib.redirect_stdout(out):
            cli.delete_run_menu("beamcopy")                  # "1" picks r1; "y" is never asked for
        self.assertEqual(typed.call_count, 1, out.getvalue())
        self.assertIn(self.named, out.getvalue())
        self.assertIn("Not deleted.", out.getvalue())
        self.assert_unchanged()

    def test_a4_the_menus_delete_this_project_is_refused_before_its_question(self):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch("builtins.input", side_effect=AssertionError("asked")), \
                contextlib.redirect_stdout(out):
            self.assertFalse(cli.delete_project_menu("beamcopy"))
        self.assertIn(self.named, out.getvalue())
        self.assert_unchanged()

    def test_a4_the_menus_tet_mesh_build_is_refused(self):
        from meshing import mesher
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch("builtins.input", side_effect=["5"]), \
                mock.patch.object(mesher, "build_mesh") as build, contextlib.redirect_stdout(out):
            self.assertFalse(cli._mesh_menu_build_tet("beamcopy", "r1", None))
        build.assert_not_called()
        self.assertIn(self.named, out.getvalue())
        self.assert_unchanged()

    def test_a4_the_guided_edit_is_refused_before_its_first_question(self):
        from tagging import setup_run
        sink = io.StringIO()
        with mock.patch("builtins.input", side_effect=AssertionError("a question was asked")), \
                contextlib.redirect_stdout(sink), self.assertRaises(run_lock.RunLocked) as caught:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn(self.named, str(caught.exception))
        self.assert_unchanged()

    def test_a_stale_lock_refuses_no_deleting_door_and_is_not_touched(self):
        os.kill(self.holder.pid, signal.SIGKILL)
        self.holder.wait(timeout=30)
        before = self.lock.read_bytes()
        run_lock.refuse_if_locked(self.run_dir)                      # read only: no raise
        run_lock.refuse_if_project_locked(self.project)
        self.assertEqual(self.lock.read_bytes(), before)
        code, out = self.fea(["rename-run", "beamcopy", "r1", "r9"])
        self.assertEqual(code, 0, out)
        self.assertEqual(run_layout.lock_file(run_layout.run_root(self.project, "r9")).read_bytes(), before)


class OneProcessTests(_Base):
    def start(self, core):
        sink = io.StringIO()
        with mock.patch.object(run_module, "_run_core", side_effect=core), \
                contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            try:
                return run_module.run(self.project, "r1", export_vtu=False, quiet=True), sink.getvalue()
            except Exception as fault:  # noqa: BLE001 - the test looks at it
                return fault, sink.getvalue()

    def test_a5_fea_run_holds_the_lock_while_it_works_and_leaves_none(self):
        seen = {}

        def core(*args, **kwargs):
            seen["record"] = json.loads(self.lock.read_text(encoding="utf-8"))
            return 0

        code, _ = self.start(core)
        self.assertEqual(code, 0)
        self.assertEqual((seen["record"]["what"], seen["record"]["pid"]), ("run", os.getpid()))
        self.assert_no_lock()
        self.assertTrue(run_layout.summary_file(self.run_dir).is_file())    # written under the lock
        self.assertNotIn(self.job_dir.name, [p.name for p in self.run_dir.iterdir()])

    def test_a5_a_run_that_fails_or_is_refused_at_step_0_leaves_no_lock(self):
        fault, _ = self.start(PipelineError("stand-in: the core fails"))
        self.assertEqual(str(fault), "stand-in: the core fails")
        self.assert_no_lock()
        run_layout.manifest_file(self.run_dir).unlink()
        before = tree(self.run_dir)
        fault, _ = self.start(PipelineError("never reached"))
        self.assertIn("no tag manifest", str(fault))
        self.assertEqual(tree(self.run_dir), before)                 # step (0): not even a lock was made

    def test_a8_the_report_door_and_the_mesh_door_inside_fea_run_are_not_refused(self):
        self.results()
        seen = {}

        def core(*args, **kwargs):
            outer = self.lock.read_bytes()
            # the report door: it passes its lock and stops at the marker of a run not completed
            try:
                view.main([str(self.project), "r1", "--report", "--no-open"])
            except view.SolveFailed:
                seen["report"] = "passed the lock"
            seen["after_report"] = self.lock.read_bytes() == outer
            # the mesh doors: the build under the lock is a stand-in
            with mock.patch.object(mesh_menu, "_build_run_mesh", return_value={"nodes": 1}) as tet, \
                    mock.patch.object(mesh_menu, "_build_run_hex_mesh", return_value={"nodes": 2}) as hexa:
                seen["tet"] = mesh_menu.build_run_mesh(self.project, "r1", "tet", 5.0)
                seen["hex"] = mesh_menu.build_run_hex_mesh(self.project, "r1", 4, 4, 4, 1, 2)
                seen["calls"] = (tet.call_count, hexa.call_count)
            seen["after_mesh"] = self.lock.read_bytes() == outer
            return 0

        code, said = self.start(core)
        self.assertEqual(code, 0, said)
        self.assertEqual(seen, {"report": "passed the lock", "after_report": True, "tet": {"nodes": 1},
                                "hex": {"nodes": 2}, "calls": (1, 1), "after_mesh": True})
        self.assert_no_lock()                                        # gone after the OUTER door

    def test_a8_one_fea_mesh_is_one_hold(self):
        from meshing import mesh_sizing
        seen = []

        def sizing(project_dir, run_name, **kwargs):
            outer = self.lock.read_bytes()
            with mock.patch.object(mesh_menu, "_build_run_mesh", return_value={}):
                mesh_menu.build_run_mesh(self.project, "r1", "tet", 5.0)
            seen.append((json.loads(outer)["what"], self.lock.read_bytes() == outer))
            raise PipelineError("stand-in: the sizing ends here")

        sink = io.StringIO()
        with mock.patch.object(mesh_sizing, "size_tet_mesh", side_effect=sizing), \
                contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            code = mesh_cli.main([str(self.project), "r1"])
        self.assertEqual((code, seen), (1, [("mesh", True)]), sink.getvalue())
        self.assert_no_lock()

    def test_a8_the_report_door_alone_takes_and_leaves_the_lock(self):
        self.results()
        marker = run_layout.solve_failed_file(run_layout.results_dir(self.run_dir))
        marker.write_text("RUN NOT COMPLETED: hand-made\n", encoding="utf-8")
        seen = {}
        from tagging import run_record

        def text(results_dir):
            seen["record"] = json.loads(self.lock.read_text(encoding="utf-8"))
            return "RUN NOT COMPLETED: hand-made"

        with mock.patch.object(run_record, "not_completed_text", side_effect=text), \
                self.assertRaises(view.SolveFailed):
            view.main([str(self.project), "r1", "--report", "--no-open"])
        self.assertEqual((seen["record"]["what"], seen["record"]["pid"]), ("report", os.getpid()))
        self.assert_no_lock()


class ReaderTests(_Base):
    def test_a6_list_status_and_copy_run_do_not_see_the_lock(self):
        def answers():
            return [self.fea(["list", "--json"]), self.fea(["status", "beamcopy", "--json"]),
                    self.fea(["list"])]

        before = answers()
        self.assertEqual([code for code, _ in before], [0, 0, 0], before)
        self.live_holder(what="run")
        self.assertTrue(self.lock.is_file())
        self.assertEqual(answers(), before)
        code, out = self.fea(["copy-run", "beamcopy", "r1", "r2"])
        self.assertEqual(code, 0, out)
        copy = run_layout.run_root(self.project, "r2")
        self.assertTrue(run_layout.config_file(copy).is_file())
        self.assertFalse(os.path.lexists(run_layout.job_dir(copy)))
        self.assertTrue(self.lock.is_file())                         # the source's lock was not touched


class LayoutTests(unittest.TestCase):
    def test_the_names_come_from_the_layout(self):
        run_dir = Path("/p/runs/r1")
        self.assertEqual(run_layout.job_dir(run_dir), run_dir / ".job")
        self.assertEqual(run_layout.lock_file(run_dir).parent, run_layout.job_dir(run_dir))
        self.assertEqual(run_layout.lock_moved_file(run_dir, "7.abc").parent, run_layout.job_dir(run_dir))
        self.assertNotEqual(run_layout.lock_moved_file(run_dir, "7.abc"), run_layout.lock_file(run_dir))

    def test_the_status_word_locked_has_exit_code_1_in_the_three_bodies(self):
        self.assertEqual((run_json.EXIT_CODES["locked"], mesh_json.EXIT_CODES["locked"],
                          view_json.EXIT_CODES["locked"]), (1, 1, 1))
        body = run_json.build_body("locked", 1, "held", project="p", run="r")
        self.assertEqual((body["run_folder"], body["summary_path"], body["error"]), (None, None, "held"))
        body = mesh_json.build_body("locked", 1, "held", project="p", run="r", run_folder="/p/runs/r")
        self.assertEqual((body["mesh_path"], body["stop"]), (None, None))
        self.assertEqual(view_json.build_body("locked", "held", project="p", run="r")["exit_code"], 1)


if __name__ == "__main__":
    unittest.main()
