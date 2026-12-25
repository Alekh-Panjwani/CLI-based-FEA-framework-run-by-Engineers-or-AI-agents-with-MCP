"""
GM.4.2.b1: replacing a stale lock of a run is exclusive (core/run_lock.py, the GUARD `_guard`).

Cases T1, T2, T3, T6 and T7 of the leaf's plan with Amendment A (T4 fell away; T5 = the cases A1
to A9 of tests/test_run_lock_gm42a.py, unchanged), and the refusal of a volume that gives no
file lock. NO solver and NO mesher is started: every door is a small child process that calls
run_lock.take (or adopt_job) on a bare run folder at the instant a file appears; a stale lock is
a hand-written record of a process that has ended; a guard left behind is the guard file of a
child that was ended by SIGKILL while it held the guard.

Run with:
    python -m unittest tests.test_run_lock_gm42b1 -v
"""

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

from core import run_layout, run_lock
from core.logging_setup import PipelineError

PIPELINE = Path(__file__).resolve().parents[1]
OTHER_IDENTITY = "Mon Jan 1 00:00:00 2001"
LIMIT = 60          # PROVISIONAL: seconds a child waits before it gives up (never a child left)


def _wait_for(mark: str, limit: float) -> bool:
    while not os.path.exists(mark):
        if time.monotonic() > limit:
            return False
        time.sleep(0.0005)
    return True


def _pid_in_lock(run_dir: str):
    try:
        return json.loads(run_layout.lock_file(run_dir).read_text(encoding="utf-8"))["pid"]
    except (OSError, ValueError, KeyError):
        return None


def _hold_to_the_end(run_dir: str, hold, done: str, limit: float) -> None:
    """What a winner says: its pid, the pid in the lock file right after the win and at the end
    of its hold; then it releases the lock as a door does."""
    print(f"WON {os.getpid()} {_pid_in_lock(run_dir)}", flush=True)
    while not os.path.exists(done) and time.monotonic() < limit:
        time.sleep(0.005)
    print(f"END {_pid_in_lock(run_dir)}", flush=True)
    run_lock.release(hold)


def door_main(run_dir: str, go: str, done: str) -> None:
    """A door: it takes the lock at the instant the file `go` appears and says who won."""
    run_lock.own_identity()                      # read before the race, as a door's process has it
    print("READY", flush=True)
    limit = time.monotonic() + LIMIT
    if not _wait_for(go, limit):
        return
    try:
        hold = run_lock.take(run_dir, run_lock.WHAT_RUN)
    except PipelineError as refused:
        print("REFUSED " + " ".join(str(refused).split()), flush=True)
        return
    _hold_to_the_end(run_dir, hold, done, limit)


def job_main(run_dir: str, go: str, done: str) -> None:
    """The stand-in of a job's run.py: the token stands in its environment; at `go` it adopts the
    lock as run.run does, and without its token in the lock it is a writer like any other."""
    run_lock.own_identity()
    print("READY", flush=True)
    limit = time.monotonic() + LIMIT
    if not _wait_for(go, limit):
        return
    try:
        hold = run_lock.adopt_job(run_dir)
        if hold is None:
            hold = run_lock.take(run_dir, run_lock.WHAT_RUN)
    except PipelineError as refused:
        print("REFUSED " + " ".join(str(refused).split()), flush=True)
        return
    _hold_to_the_end(run_dir, hold, done, limit)


def guard_main(run_dir: str, free: str) -> None:
    """A process that holds the GUARD of a run until the file `free` appears, then leaves it."""
    with run_lock._guard(run_dir):
        print("GUARD", flush=True)
        _wait_for(free, time.monotonic() + LIMIT)


def child(function: str, *words: str, env=None) -> subprocess.Popen:
    code = f"import sys; from tests import test_run_lock_gm42b1 as t; t.{function}(*sys.argv[1:])"
    return subprocess.Popen([sys.executable, "-c", code, *words], cwd=str(PIPELINE), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**os.environ, "FEA_NO_GUI": "1", **(env or {})})


def end(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    process.wait(timeout=30)
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def dead_pid() -> int:
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait(timeout=30)
    return done.pid


def record_text(pid: int, identity, what="run", token="t" * 32) -> bytes:
    return (json.dumps({"what": what, "pid": pid, "identity": identity, "host": socket.gethostname(),
                        "token": token, "at": "2026-12-25 10:00:00"}, sort_keys=True) + "\n").encode()


@unittest.skipIf(sys.platform == "win32", "the identity of a process is read with ps; no flock")
class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.run_dir = self.root / "beam" / run_layout.RUNS_FOLDER / "r1"
        self.run_dir.mkdir(parents=True)
        self.lock = run_layout.lock_file(self.run_dir)
        self.guard = run_layout.lock_guard_file(self.run_dir)
        self.job_dir = run_layout.job_dir(self.run_dir)
        self.gone = dead_pid()
        self.stale = record_text(self.gone, OTHER_IDENTITY)

    def write_lock(self, data: bytes) -> None:
        self.job_dir.mkdir(exist_ok=True)
        self.lock.write_bytes(data)

    def names(self) -> list:
        return sorted(p.name for p in self.job_dir.iterdir())

    def guard_holder(self):
        """A live child that holds the guard; returns (process, the file that frees it)."""
        free = self.root / f"free.{time.monotonic_ns()}"
        holder = child("guard_main", str(self.run_dir), str(free))
        self.addCleanup(end, holder)
        line = holder.stdout.readline()
        if line.strip() != "GUARD":
            self.fail(f"the stand-in did not take the guard: {line!r} {holder.stderr.read()}")
        return holder, free

    def guard_left_by_a_killed_door(self) -> None:
        holder, _ = self.guard_holder()
        os.kill(holder.pid, signal.SIGKILL)       # no finally runs: the guard file stays
        holder.wait(timeout=30)
        self.assertTrue(self.guard.is_file(), "the killed door left no guard file")

    def race(self, doors: list, stale_pid: int):
        """Release the doors (Popen, each has said READY) together onto the lock. Returns how many
        said WON. Asserts: exactly one holder, its own pid in the lock file right after its win
        and at the end of its hold, every other refused with the holder named, and after the
        holder's normal end neither lock, guard file nor folder."""
        go, done = self.root / "go", self.root / "done"
        for mark in (go, done):
            mark.unlink(missing_ok=True)
        try:
            for process in doors:
                self.assertEqual(process.stdout.readline().strip(), "READY", process.args)
            go.write_text("go", encoding="utf-8")
            said = [process.stdout.readline().strip() for process in doors]
            winners = [line.split() for line in said if line.startswith("WON ")]
            refused = [line for line in said if line.startswith("REFUSED ")]
            self.assertEqual(len(winners) + len(refused), len(doors), said)
            held_now = self.lock.read_bytes() if winners else None
            done.write_text("done", encoding="utf-8")
            ends = [process.communicate(timeout=60) for process in doors]
            self.assertEqual([process.returncode for process in doors], [0] * len(doors), ends)
            self.assertEqual(len(winners), 1, f"holders: {len(winners)} of {len(doors)} doors: {said}")
            winner = int(winners[0][1])
            self.assertEqual(winners[0][2], str(winner), "the holder did not find its pid in the lock")
            self.assertEqual(json.loads(held_now)["pid"], winner)
            for line in refused:
                self.assertIn(f"(process {winner} on ", line)         # the line names the holder
                self.assertIn("Nothing was changed.", line)
            for process, (out, err) in zip(doors, ends):
                if process.pid == winner:
                    self.assertEqual(out.strip(), f"END {winner}", "the holder's lock changed under it")
                    self.assertIn(f"process {stale_pid}); it was replaced.", err)
                else:
                    self.assertNotIn("it was replaced", err)          # said by the holder only
            self.assertFalse(os.path.lexists(self.job_dir), "lock, guard file or folder is left")
            return len(winners)
        finally:
            for process in doors:
                end(process)


class ManyDoorsTests(_Base):
    """T1: a stale lock and N doors that arrive together: exactly one holder after each round."""

    def rounds(self, doors: int, rounds: int):
        not_one_holder = 0
        for round_ in range(rounds):
            self.write_lock(self.stale)
            group = [child("door_main", str(self.run_dir), str(self.root / "go"), str(self.root / "done"))
                     for _ in range(doors)]
            try:
                self.race(group, self.gone)
            except AssertionError as fault:
                if "holders: " not in str(fault):
                    raise AssertionError(f"round {round_}: {fault}") from fault
                not_one_holder += 1                                    # counted; the rounds go on
                for path in (self.lock, self.guard):
                    path.unlink(missing_ok=True)
        self.assertEqual(not_one_holder, 0, f"{not_one_holder} of {rounds} rounds with {doors} doors "
                                            f"did not end with exactly one holder")
        print(f"T1: {doors} doors, {rounds} rounds, rounds without exactly one holder: "
              f"{not_one_holder}", file=sys.stderr)

    def test_t1_three_doors_at_one_stale_lock_50_rounds_one_holder_each(self):
        self.rounds(3, 50)

    def test_t1_eight_doors_at_one_stale_lock_20_rounds_one_holder_each(self):
        self.rounds(8, 20)


class GuardLeftBehindTests(_Base):
    """T2: the guard file of a door that was killed beside a stale lock blocks nobody."""

    def test_t2_one_door_replaces_the_lock_and_removes_the_guard_file(self):
        self.write_lock(self.stale)
        self.guard_left_by_a_killed_door()
        err = io.StringIO()
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=err)
        self.assertTrue(hold.created)
        self.assertEqual(err.getvalue(), run_lock.REPLACED_LINE.format(run="r1", what="run", pid=self.gone) + "\n")
        self.assertEqual(json.loads(self.lock.read_text(encoding="utf-8"))["pid"], os.getpid())
        self.assertEqual(self.names(), [self.lock.name])            # nothing removed by hand
        run_lock.release(hold)
        self.assertFalse(os.path.lexists(self.job_dir))

    def test_t2_three_doors_at_once_20_rounds_one_holder_each(self):
        for round_ in range(20):
            with self.subTest(round=round_):
                self.write_lock(self.stale)
                self.guard_left_by_a_killed_door()
                group = [child("door_main", str(self.run_dir), str(self.root / "go"), str(self.root / "done"))
                         for _ in range(3)]
                self.race(group, self.gone)


class GuardHeldTests(_Base):
    """T3 and T6: while a LIVE process holds the guard nothing of the lock file is changed."""

    def test_t3_a_guard_held_longer_than_the_wait_refuses_and_the_stale_lock_stands(self):
        self.write_lock(self.stale)
        _, free = self.guard_holder()
        before = self.names()
        with mock.patch.object(run_lock, "GUARD_WAIT_S", 0.3), \
                self.assertRaises(run_lock.RunLocked) as caught:
            run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        text = str(caught.exception)
        self.assertFalse(caught.exception.checked)
        self.assertIn("could not be checked", text)
        self.assertIn(str(self.guard), text)                         # the line names the guard file
        self.assertIn("Nothing was changed.", text)
        self.assertEqual(text, run_lock.GUARD_BUSY_LINE.format(run="r1", path=self.guard, wait=0.3))
        self.assertEqual(self.lock.read_bytes(), self.stale)         # byte for byte
        self.assertEqual(self.names(), before)
        self.assertNotIn(str(self.lock), run_lock._HELD)
        free.write_text("free", encoding="utf-8")                    # the guard's holder leaves it
        err = io.StringIO()
        deadline = time.monotonic() + LIMIT
        while self.guard.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=err)
        self.assertIn(f"process {self.gone}); it was replaced.", err.getvalue())
        self.assertEqual(self.names(), [self.lock.name])
        run_lock.release(hold)
        self.assertFalse(os.path.lexists(self.job_dir))

    def test_t3_a_door_waits_for_a_guard_that_is_freed_within_the_wait(self):
        import threading
        self.write_lock(self.stale)
        _, free = self.guard_holder()
        timer = threading.Timer(0.3, lambda: free.write_text("free", encoding="utf-8"))
        timer.start()
        self.addCleanup(timer.join)
        started = time.monotonic()
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=io.StringIO())   # waits, then replaces
        self.assertGreaterEqual(time.monotonic() - started, 0.25)
        self.assertEqual(json.loads(self.lock.read_text(encoding="utf-8"))["pid"], os.getpid())
        self.assertEqual(self.names(), [self.lock.name])
        run_lock.release(hold)

    def test_t3_the_guard_of_a_process_that_was_killed_is_dropped_by_the_system(self):
        self.write_lock(self.stale)
        holder, free = self.guard_holder()
        os.kill(holder.pid, signal.SIGKILL)       # the system drops the kernel lock with the process
        holder.wait(timeout=30)
        hold = run_lock.take(self.run_dir, run_lock.WHAT_MESH, err=io.StringIO())
        self.assertEqual(self.names(), [self.lock.name])
        run_lock.release(hold)

    def test_a_volume_that_gives_no_file_lock_refuses_the_door_with_its_own_line(self):
        import fcntl
        self.write_lock(self.stale)
        with mock.patch.object(fcntl, "flock", side_effect=OSError(45, "Operation not supported")), \
                self.assertRaises(run_lock.RunLocked) as caught:
            run_lock.take(self.run_dir, run_lock.WHAT_MESH)
        text = str(caught.exception)
        self.assertEqual(text, run_lock.GUARD_REFUSED_LINE.format(
            run="r1", path=self.guard, why="[Errno 45] Operation not supported"))
        self.assertIn("cannot be guarded", text)
        self.assertNotIn("could not be checked", text)               # a line of its own
        self.assertEqual(self.lock.read_bytes(), self.stale)         # never replaced without the guard
        self.assertEqual(self.names(), sorted([self.lock.name, self.guard.name]))
        self.assertNotIn(str(self.lock), run_lock._HELD)

    def job_lock(self, token: str) -> bytes:
        data = record_text(os.getpid(), run_lock.own_identity(), what=run_lock.WHAT_JOB_START, token=token)
        self.write_lock(data)
        return data

    def test_t6_rewrite_and_remove_by_token_change_nothing_while_the_guard_is_held(self):
        token = "a" * 32
        data = self.job_lock(token)
        _, free = self.guard_holder()
        before = self.names()
        with mock.patch.object(run_lock, "GUARD_WAIT_S", 0.3):
            with self.assertRaises(run_lock.RunLocked) as caught:
                run_lock._rewrite(self.run_dir, self.lock, run_lock.WHAT_JOB, 4242, "an identity", token)
            self.assertIn(str(self.guard), str(caught.exception))
            self.assertFalse(run_lock.remove_by_token(self.run_dir, token))
        self.assertEqual(self.lock.read_bytes(), data)
        self.assertEqual(self.names(), before)                       # no temp file left either
        free.write_text("free", encoding="utf-8")
        deadline = time.monotonic() + LIMIT
        while self.guard.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        run_lock._rewrite(self.run_dir, self.lock, run_lock.WHAT_JOB, 4242, "an identity", token)
        record = json.loads(self.lock.read_text(encoding="utf-8"))
        self.assertEqual((record["what"], record["pid"], record["identity"], record["token"]),
                         ("job", 4242, "an identity", token))
        self.assertEqual(self.names(), [self.lock.name])
        self.assertTrue(run_lock.remove_by_token(self.run_dir, token))
        self.assertFalse(os.path.lexists(self.lock))

    def test_t6_inside_the_guard_the_token_is_read_again_another_token_changes_nothing(self):
        data = self.job_lock("b" * 32)
        with self.assertRaises(PipelineError) as caught:
            run_lock._rewrite(self.run_dir, self.lock, run_lock.WHAT_JOB, 4242, "an identity", "a" * 32)
        self.assertNotIsInstance(caught.exception, run_lock.RunLocked)
        self.assertIn("another process changed it", str(caught.exception))
        self.assertFalse(run_lock.remove_by_token(self.run_dir, "a" * 32))
        self.assertEqual(self.lock.read_bytes(), data)
        self.assertEqual(self.names(), [self.lock.name])

    def test_t6_remove_by_token_without_a_job_folder_creates_nothing(self):
        self.assertFalse(run_lock.remove_by_token(self.run_dir, "a" * 32))
        self.assertFalse(os.path.lexists(self.job_dir))


class JobAndDoorTests(_Base):
    """T7: a stale record with what = job whose token a live stand-in holds, and one door."""

    def test_t7_a_door_and_the_jobs_adoption_together_20_rounds_never_two_holders(self):
        token = "c" * 32
        won_by = {"door": 0, "job": 0}
        for round_ in range(20):
            with self.subTest(round=round_):
                self.write_lock(record_text(self.gone, OTHER_IDENTITY, what=run_lock.WHAT_JOB, token=token))
                marks = (str(self.run_dir), str(self.root / "go"), str(self.root / "done"))
                door = child("door_main", *marks)
                job = child("job_main", *marks, env={run_lock.TOKEN_ENV: token})
                go, done = self.root / "go", self.root / "done"
                for mark in (go, done):
                    mark.unlink(missing_ok=True)
                try:
                    for process in (door, job):
                        self.assertEqual(process.stdout.readline().strip(), "READY")
                    go.write_text("go", encoding="utf-8")
                    said = {name: process.stdout.readline().strip()
                            for name, process in (("door", door), ("job", job))}
                    winners = [name for name, line in said.items() if line.startswith("WON ")]
                    refused = [name for name, line in said.items() if line.startswith("REFUSED ")]
                    held_now = self.lock.read_bytes() if winners else b"{}"
                    done.write_text("done", encoding="utf-8")
                    ends = {name: process.communicate(timeout=60)
                            for name, process in (("door", door), ("job", job))}
                    self.assertEqual((len(winners), len(refused)), (1, 1), (said, ends))   # never two
                    holder = door if winners == ["door"] else job
                    self.assertEqual(said[winners[0]], f"WON {holder.pid} {holder.pid}")   # its own pid
                    self.assertEqual(json.loads(held_now)["pid"], holder.pid)
                    self.assertEqual(ends[winners[0]][0].strip(), f"END {holder.pid}")
                    self.assertEqual((door.returncode, job.returncode), (0, 0), ends)
                    self.assertFalse(os.path.lexists(self.job_dir))
                    won_by[winners[0]] += 1
                finally:
                    end(door)
                    end(job)
        self.assertEqual(sum(won_by.values()), 20, won_by)


class LayoutTests(unittest.TestCase):
    def test_the_guard_file_stands_beside_the_lock_under_its_own_name(self):
        run_dir = Path("/p/runs/r1")
        self.assertEqual(run_layout.lock_guard_file(run_dir).parent, run_layout.job_dir(run_dir))
        self.assertNotEqual(run_layout.lock_guard_file(run_dir), run_layout.lock_file(run_dir))


if __name__ == "__main__":
    unittest.main()
