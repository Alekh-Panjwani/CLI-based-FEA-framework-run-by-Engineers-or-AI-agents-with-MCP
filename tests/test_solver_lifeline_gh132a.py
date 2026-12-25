"""
G-H.13.2.a: a solver must not outlive the process that started it.

Beside every solver start of solving/solve_runner.py runs one lifeline watcher
(solving/lifeline.py). These tests start NO solver and NO mesher: the stand-in
is `python -c <code>`, ONE process that writes its own pid to a file and sleeps.
Cases L1, L1b, L2, L3, L4, L5, L6, L6b, L7, L8 of the leaf's plan. POSIX only.

Run with:
    python -m unittest tests.test_solver_lifeline_gh132a -v
"""

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from core.logging_setup import PipelineError
from solving import lifeline, solve_runner

PIPELINE = Path(__file__).resolve().parents[1]
GONE_WITHIN_S = 10.0  # the plan's figure for "gone"
# WINDOWS-UNTESTED [W-078]: every class of this file is skipped on win32: the helpers read the process table with `ps` and `pgrep` and send SIGKILL, SIGTERM and SIGINT with os.kill, and the lifeline itself is not started there (W-077) | RISK: LOW | VERIFY: on a real Windows machine this file reports its tests as skipped, with no error at import
POSIX_ONLY = unittest.skipIf(sys.platform == "win32", "the lifeline is POSIX only (W-077)")

SLEEPER = (
    "import os, sys, time\n"
    "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "time.sleep(120)\n"
)
DEAF_SLEEPER = (
    "import os, signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
    "time.sleep(120)\n"
)
DRIVER = (
    "import os, signal, sys\n"
    "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from solving import solve_runner\n"
    "solve_runner._run_with_elapsed_indicator(\n"
    "    [sys.executable, '-c', sys.argv[2], sys.argv[3]], cwd='.',\n"
    "    env=dict(os.environ), quiet=True)\n"
)


def stat_of(pid: int) -> str:
    """The `ps` state of a pid; '' when no such process exists."""
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                          capture_output=True, text=True).stdout.strip()


def is_gone(pid: int) -> bool:
    """No row, or a zombie row (a zombie counts as gone)."""
    stat = stat_of(pid)
    return stat == "" or stat.startswith("Z")


def wait_gone(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if is_gone(pid):
            return True
        time.sleep(0.1)
    return is_gone(pid)


def pgrep_children(pid: int) -> set[int]:
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    return {int(word) for word in out.split()}


def lasting_children(pid: int) -> set[int]:
    """Children seen in two readings 0.3 s apart (the memory sampler's `ps` comes and goes)."""
    first = pgrep_children(pid)
    time.sleep(0.3)
    return first & pgrep_children(pid)


def own_children() -> set[int]:
    """Every child of THIS process in the process table, zombies included."""
    ps = subprocess.Popen(["ps", "-A", "-o", "pid=,ppid="], stdout=subprocess.PIPE, text=True)
    out, _ = ps.communicate()
    me = os.getpid()
    found = set()
    for row in out.splitlines():
        words = row.split()
        if len(words) == 2 and int(words[1]) == me and int(words[0]) != ps.pid:
            found.add(int(words[0]))
    return found


def wait_for_pid_file(path: Path, seconds: float = 30.0) -> int:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists():
            text = path.read_text().strip()
            if text:
                return int(text)
        time.sleep(0.05)
    raise AssertionError(f"the stand-in wrote no pid file within {seconds} s: {path}")


@POSIX_ONLY
class StartingProcessEndedTests(unittest.TestCase):
    """L1, L1b, L2, L7: the starting process alone is ended; stand-in and watcher go."""

    def _case(self, signum: int, stand_in_code: str = SLEEPER) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pid_file = Path(tmp.name) / "stand_in.pid"
        errors = open(Path(tmp.name) / "driver_stderr.txt", "w")
        self.addCleanup(errors.close)
        driver = subprocess.Popen(
            [sys.executable, "-c", DRIVER, str(PIPELINE), stand_in_code, str(pid_file)],
            cwd=str(PIPELINE), stdout=subprocess.DEVNULL, stderr=errors)
        self.addCleanup(self._end, driver)
        stand_in = wait_for_pid_file(pid_file)
        self.addCleanup(self._kill_pid, stand_in)
        children = lasting_children(driver.pid)
        for child in children:
            self.addCleanup(self._kill_pid, child)

        os.kill(driver.pid, signum)  # the starting process ONLY
        driver.wait(timeout=30)

        self.assertTrue(
            wait_gone(stand_in, GONE_WITHIN_S),
            f"stand-in pid {stand_in} is alive {GONE_WITHIN_S:g} s after signal {signum} "
            f"to its starting process alone (ps stat: {stat_of(stand_in)!r})")
        self.assertIn(stand_in, children)
        self.assertEqual(
            len(children), 2,
            f"children of the starting process before the signal: {sorted(children)}; "
            "expected exactly the stand-in and the watcher")
        (watcher,) = children - {stand_in}
        self.assertTrue(wait_gone(watcher, GONE_WITHIN_S),
                        f"watcher pid {watcher} is alive after the stand-in went")

    @staticmethod
    def _kill_pid(pid: int) -> None:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    @staticmethod
    def _end(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.kill()
        process.wait()

    def test_l1_sigkill_of_the_starting_process_ends_stand_in_and_watcher(self):
        self._case(signal.SIGKILL)

    def test_l1b_a_stand_in_that_ignores_sigterm_is_gone_too(self):
        self._case(signal.SIGKILL, DEAF_SLEEPER)

    def test_l2_sigterm_of_the_starting_process_ends_stand_in_and_watcher(self):
        self._case(signal.SIGTERM)

    def test_l7_sigint_of_the_starting_process_ends_stand_in_and_watcher(self):
        self._case(signal.SIGINT)


@POSIX_ONLY
class NormalSolveUnchangedTests(unittest.TestCase):
    """L3, L4, L8: what a solve returns is what it returned before; no child is left."""

    def _run(self, code, **limits):
        return solve_runner._run_with_elapsed_indicator(
            [sys.executable, "-c", code], cwd=".", env=dict(os.environ), quiet=True, **limits)

    def _run_with_stderr_kept(self, code, **limits):
        """Run with descriptor 2 of THIS process pointed at a file; return (result, text)."""
        with tempfile.TemporaryFile() as kept:
            sys.stderr.flush()
            saved = os.dup(2)
            os.dup2(kept.fileno(), 2)
            try:
                result = self._run(code, **limits)
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
                os.close(saved)
            kept.seek(0)
            return result, kept.read().decode("utf-8", "replace")

    def test_l3_a_stand_in_that_ends_at_once(self):
        before = own_children()
        result, own_stderr = self._run_with_stderr_kept(
            "import sys; print('ok'); sys.stderr.write('warn\\n'); sys.exit(4)")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (4, "ok\n", "warn\n"))
        self.assertIsNone(result.stopped_reason)
        self.assertEqual(own_stderr, "")
        self.assertEqual(own_children() - before, set())

    def test_l3_a_healthy_stand_in_of_two_seconds_is_not_ended(self):
        before = own_children()
        result, own_stderr = self._run_with_stderr_kept(
            "import time; time.sleep(2.2); print('finished')")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "finished\n", ""))
        self.assertIsNone(result.stopped_reason)
        self.assertGreaterEqual(result.total_elapsed, 2.0)
        self.assertEqual(own_stderr, "")
        self.assertEqual(own_children() - before, set())

    def test_l4_a_time_limit_stop_is_as_before_and_leaves_no_child(self):
        before = own_children()
        started = time.monotonic()
        result = self._run("import time; time.sleep(60)", time_limit_s=1)
        self.assertEqual(result.stopped_reason, "time_limit")
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(time.monotonic() - started, 15)
        self.assertEqual(own_children() - before, set())

    def test_l8_a_watcher_killed_during_the_solve_changes_nothing(self):
        before = own_children()
        real_start = solve_runner._lifeline_start
        seen = {}

        def start_and_kill_later():
            watcher = real_start()
            seen["watcher"] = watcher
            threading.Timer(0.7, lambda: os.kill(watcher.pid, signal.SIGKILL)).start()
            return watcher

        with mock.patch.object(solve_runner, "_lifeline_start", start_and_kill_later):
            with self.assertLogs(solve_runner.log, level="WARNING") as logs:
                result = self._run("import time; time.sleep(2.5); print('finished')")
        self.assertEqual((result.returncode, result.stdout), (0, "finished\n"))
        self.assertEqual(seen["watcher"].returncode, -signal.SIGKILL)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("found dead", logs.output[0])
        self.assertEqual(own_children() - before, set())


@POSIX_ONLY
class WatcherDecisionTests(unittest.TestCase):
    """L5: the watcher's decision before SIGTERM and before SIGKILL."""

    def test_decide(self):
        self.assertEqual(lifeline.decide("T1", "alive", "T1"), "signal")
        self.assertEqual(lifeline.decide("T1", "alive", "T2"), "differs")
        self.assertEqual(lifeline.decide("T1", "gone", None), "gone")
        self.assertEqual(lifeline.decide("T1", "unreadable", None), "unreadable")
        self.assertEqual(lifeline.decide(None, "alive", "T1"), "unreadable")
        self.assertEqual(lifeline.decide("", "alive", "T1"), "unreadable")

    def _end(self, readings, exists=True):
        sent, said = [], []
        readings = list(readings)

        class Err:
            def write(self, text):
                said.append(text)

            def flush(self):
                pass

        code = lifeline.end_process(
            4242, "T1", read=lambda pid: readings.pop(0),
            send=lambda pid, signum: sent.append((pid, signum)),
            exists=lambda pid: exists, sleep=lambda s: None, term_wait_s=0.01, err=Err())
        return code, sent, "".join(said)

    def test_the_same_identity_gets_sigterm_then_sigkill(self):
        code, sent, said = self._end([("alive", "T1"), ("alive", "T1")])
        self.assertEqual(sent, [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])
        self.assertEqual((code, said), (0, ""))

    def test_a_changed_identity_before_sigterm_gets_no_signal(self):
        code, sent, said = self._end([("alive", "T2")])
        self.assertEqual(sent, [])
        self.assertEqual(code, lifeline.EXIT_NOT_SIGNALLED)
        self.assertIn("NOT sent SIGTERM", said)

    def test_a_changed_identity_before_sigkill_gets_no_sigkill(self):
        code, sent, said = self._end([("alive", "T1"), ("alive", "T2")])
        self.assertEqual(sent, [(4242, signal.SIGTERM)])
        self.assertEqual(code, lifeline.EXIT_NOT_SIGNALLED)
        self.assertIn("NOT sent SIGKILL", said)

    def test_a_pid_that_is_gone_gets_no_signal_and_no_message(self):
        code, sent, said = self._end([("gone", None)])
        self.assertEqual((code, sent, said), (0, [], ""))
        code, sent, said = self._end([("alive", "T1"), ("gone", None)])
        self.assertEqual((code, sent, said), (0, [(4242, signal.SIGTERM)], ""))

    def test_an_identity_that_cannot_be_read_gets_no_signal(self):
        code, sent, said = self._end([("unreadable", None)])
        self.assertEqual(sent, [])
        self.assertIn("could not be read", said)

    def test_a_process_that_went_after_sigterm_gets_no_sigkill(self):
        code, sent, _ = self._end([("alive", "T1")], exists=False)
        self.assertEqual((code, sent), (0, [(4242, signal.SIGTERM)]))

    def test_read_identity_of_a_live_and_of_a_reaped_process(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            state, first = lifeline.read_identity(child.pid)
            self.assertEqual(state, "alive")
            self.assertEqual(lifeline.read_identity(child.pid), ("alive", first))
        finally:
            child.kill()
            child.wait()
        self.assertEqual(lifeline.read_identity(child.pid), ("gone", None))

    def test_parse_watch(self):
        self.assertEqual(lifeline.parse_watch("WATCH 77 Fri Dec 25 12:00:00 2026"),
                         (77, "Fri Dec 25 12:00:00 2026"))
        self.assertEqual(lifeline.parse_watch("WATCH 77"), (77, None))
        self.assertIsNone(lifeline.parse_watch("WATCH 1 x"))
        self.assertIsNone(lifeline.parse_watch("DONE"))


@POSIX_ONLY
class WatcherCannotStartTests(unittest.TestCase):
    """L6, L6b: no watcher, no solve; the stand-in is never started."""

    def _refused(self, command, wording, ready_timeout_s=None):
        if ready_timeout_s is None:
            ready_timeout_s = solve_runner.LIFELINE_READY_TIMEOUT_S
        before = own_children()
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "stand_in.pid"
            with mock.patch.object(solve_runner, "_lifeline_command", command):
                with mock.patch.object(solve_runner, "LIFELINE_READY_TIMEOUT_S", ready_timeout_s):
                    with self.assertRaises(PipelineError) as caught:
                        solve_runner._run_with_elapsed_indicator(
                            [sys.executable, "-c", SLEEPER, str(pid_file)],
                            cwd=".", env=dict(os.environ), quiet=True)
            time.sleep(0.5)
            self.assertFalse(pid_file.exists(), "the stand-in was started")
        self.assertIn(wording, str(caught.exception))
        self.assertIn("The solver was NOT started", str(caught.exception))
        self.assertEqual(own_children() - before, set())

    def test_l6_a_watcher_that_cannot_be_started(self):
        self._refused(lambda fd: ["/nonexistent/gh132a/python", str(fd)], "could not be started")

    def test_l6b_a_watcher_that_exits_before_its_ready_sign(self):
        self._refused(lambda fd: [sys.executable, "-c", "raise SystemExit(7)", str(fd)],
                      "started and ended before its ready sign (exit code 7)")

    def test_l6b_a_watcher_that_gives_no_ready_sign_in_time(self):
        self._refused(lambda fd: [sys.executable, "-c", "import time; time.sleep(30)", str(fd)],
                      "gave no ready sign within 0.5 s", ready_timeout_s=0.5)


if __name__ == "__main__":
    unittest.main()
