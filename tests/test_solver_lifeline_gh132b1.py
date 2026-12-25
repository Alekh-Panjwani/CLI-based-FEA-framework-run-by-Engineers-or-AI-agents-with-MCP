"""
G-H.13.2.b1: the starting process tells the watcher the solver's pid FIRST.

Cases T1, T2, T3, T5, T6 of the leaf's plan and its Amendment A (T4 is the
file tests/test_solver_lifeline_gh132a.py, unchanged). These tests start NO
solver and NO mesher: the stand-in is `python -c <code>`. POSIX only.

What these tests do NOT hold: the instants from the solver's fork to the write
of the pid line stay unwatched (solving/solve_runner.py, the LIFELINE comment).

Run with:
    python -m unittest tests.test_solver_lifeline_gh132b1 -v
"""

import os
import select
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

from solving import lifeline, solve_runner

# WINDOWS-UNTESTED [W-080]: every class of this file is skipped on win32: the lifeline is not started there (W-077) and the tests send and expect POSIX signals | RISK: LOW | VERIFY: on a real Windows machine this file reports its tests as skipped, with no error at import
POSIX_ONLY = unittest.skipIf(sys.platform == "win32", "the lifeline is POSIX only (W-077)")
SLEEPER = "import time; time.sleep(120)"


class RecordingPipe:
    """Stands where the watcher's stdin stands: records every write, then passes it on."""

    def __init__(self, real, events):
        self._real, self._events = real, events

    def write(self, data):
        self._events.append(("write", bytes(data)))
        return self._real.write(data)

    def close(self):
        self._real.close()

    @property
    def closed(self):
        return self._real.closed


@POSIX_ONLY
class PidLineFirstTests(unittest.TestCase):
    """T1: by behaviour, the line with the pid is written before any `ps` call is made."""

    def test_t1_the_pid_line_follows_the_solver_start_with_no_process_started_between(self):
        events = []
        real_popen = subprocess.Popen
        real_start = solve_runner._lifeline_start

        def popen_spy(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            argv = list(args[0] if args else kwargs["args"])
            events.append(("start", argv, process.pid))
            return process

        def start_and_record():
            watcher = real_start()
            watcher.stdin = RecordingPipe(watcher.stdin, events)
            return watcher

        solver_argv = [sys.executable, "-c", "print('ok')"]
        with mock.patch.object(subprocess, "Popen", popen_spy):
            with mock.patch.object(solve_runner, "_lifeline_start", start_and_record):
                result = solve_runner._run_with_elapsed_indicator(
                    solver_argv, cwd=".", env=dict(os.environ), quiet=True)
        self.assertEqual((result.returncode, result.stdout), (0, "ok\n"))

        starts = [i for i, e in enumerate(events) if e[0] == "start" and e[1] == solver_argv]
        self.assertEqual(len(starts), 1, events)
        at = starts[0]
        solver_pid = events[at][2]
        # Straight after the solver's start: the pid line, exactly, and nothing between.
        self.assertEqual(events[at + 1], ("write", f"WATCH {solver_pid}\n".encode()), events)
        # No `ps` (no process at all) was started between the two.
        ps_starts = [i for i, e in enumerate(events) if e[0] == "start" and e[1][:1] == ["ps"]]
        self.assertTrue(ps_starts, "the starting process made no identity reading")
        self.assertGreater(min(ps_starts), at + 1, events)
        # Then the identity reading of the starting process, then the second line.
        self.assertEqual(events[at + 2][0], "start", events)
        self.assertEqual(events[at + 2][1], ["ps", "-o", "lstart=", "-p", str(solver_pid)])
        kind, second = events[at + 3]
        self.assertEqual(kind, "write")
        self.assertTrue(second.startswith(f"WATCH {solver_pid} ".encode()), second)
        self.assertGreater(len(second.split(None, 2)), 2, "the second line carries no identity")
        # The word that stands the watcher down is still the last write.
        writes = [e[1] for e in events if e[0] == "write"]
        self.assertEqual(writes[-1], b"DONE\n")
        self.assertEqual(len(writes), 3, writes)

    def test_t1_recorded_calls_an_unreadable_identity_gives_an_empty_second_line(self):
        events = []

        class Pipe:
            def write(self, data):
                events.append(("write", bytes(data)))

        class Watcher:
            stdin = Pipe()

        class Solver:
            pid = 4242

            def poll(self):
                events.append(("poll",))
                return None

        def read(pid):
            events.append(("read", pid))
            return "unreadable", None

        with mock.patch.object(solve_runner._lifeline, "read_identity", read):
            with self.assertLogs(solve_runner.log, level="WARNING") as logs:
                solve_runner._lifeline_watch(Watcher(), Solver())
        self.assertEqual(events, [("write", b"WATCH 4242\n"), ("read", 4242), ("poll",),
                                  ("write", b"WATCH 4242 \n")])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("will send it no signal", logs.output[0])
        self.assertEqual(lifeline.parse_watch("WATCH 4242 "), (4242, None))


class Injected:
    """Readings, chunks and signals handed to lifeline.watch; every step is recorded in order."""

    def __init__(self, chunks, readings):
        self.chunks, self.readings = list(chunks), list(readings)
        self.events, self.sent, self.said = [], [], []

    def next_chunk(self):
        chunk = self.chunks.pop(0) if self.chunks else b""
        self.events.append("chunk" if chunk else "eof")
        return chunk

    def read(self, pid):
        self.events.append("read")
        return self.readings.pop(0)

    def write(self, text):
        self.said.append(text)

    def flush(self):
        pass

    def run(self):
        code = lifeline.watch(
            self.next_chunk, read=self.read,
            send=lambda pid, signum: self.sent.append((pid, signum)),
            exists=lambda pid: True, sleep=lambda s: None, term_wait_s=0.01, err=self)
        return code, self.sent, "".join(self.said)


@POSIX_ONLY
class WatcherOwnReadingTests(unittest.TestCase):
    """T3, T5, T6 and the rules of A-2, with injected readings and no process."""

    def test_own_reading_then_the_same_identity_before_each_signal(self):
        case = Injected([b"WATCH 4242\n"], [("alive", "X"), ("alive", "X"), ("alive", "X")])
        code, sent, said = case.run()
        self.assertEqual(sent, [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])
        self.assertEqual((code, said), (0, ""))
        self.assertEqual(case.events[:3], ["chunk", "read", "eof"])

    def test_t3_a_pid_whose_identity_cannot_be_read_gets_no_signal(self):
        for first in (("unreadable", None), ("gone", None), ("alive", "")):
            with self.subTest(first=first):
                case = Injected([b"WATCH 4242\n"], [first, ("alive", "X")])
                code, sent, said = case.run()
                self.assertEqual(sent, [])
                self.assertEqual(code, lifeline.EXIT_NOT_SIGNALLED)
                self.assertIn("NOT sent SIGTERM", said)
                self.assertIn("could not be read", said)

    def test_t5_own_reading_x_and_reading_y_before_sigterm_gets_no_signal(self):
        case = Injected([b"WATCH 4242\n"], [("alive", "X"), ("alive", "Y")])
        code, sent, said = case.run()
        self.assertEqual(sent, [])
        self.assertEqual(code, lifeline.EXIT_NOT_SIGNALLED)
        self.assertIn("NOT sent SIGTERM", said)
        self.assertIn("now belongs to another process", said)
        self.assertEqual(case.readings, [])

    def test_t6_a_later_line_with_no_identity_drops_the_own_reading(self):
        case = Injected([b"WATCH 4242\n", b"WATCH 4242 \n"], [("alive", "X"), ("alive", "X")])
        code, sent, said = case.run()
        self.assertEqual(sent, [])
        self.assertEqual(code, lifeline.EXIT_NOT_SIGNALLED)
        self.assertIn("could not be read", said)
        before_eof = case.events[:case.events.index("eof")]
        self.assertEqual(before_eof.count("read"), 1, case.events)
        self.assertEqual(case.events, ["chunk", "read", "chunk", "eof", "read"])

    def test_the_own_reading_is_made_before_the_pipe_is_read_again(self):
        case = Injected([b"WATCH 4242\n", b"WATCH 4242 T1\n"],
                        [("alive", "X"), ("alive", "T1"), ("alive", "T1")])
        code, sent, _ = case.run()
        self.assertEqual(case.events[:4], ["chunk", "read", "chunk", "eof"])
        # The identity of the starting process replaced the own reading X.
        self.assertEqual(sent, [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])
        self.assertEqual(code, 0)

    def test_a_line_from_the_starting_process_replaces_the_own_reading(self):
        case = Injected([b"WATCH 4242\nWATCH 4242 T1\n"], [("alive", "X"), ("alive", "X")])
        code, sent, said = case.run()
        self.assertEqual(sent, [])
        self.assertIn("now belongs to another process", said)

    def test_a_first_line_with_an_identity_needs_no_own_reading(self):
        self.assertEqual(lifeline.take_line(None, (77, "T1"), read=self.fail), (77, "T1"))

    def test_a_later_line_with_another_pid_is_ignored(self):
        self.assertEqual(lifeline.take_line((77, "T1"), (78, "T2"), read=self.fail), (77, "T1"))
        self.assertEqual(lifeline.take_line((77, "T1"), (78, None), read=self.fail), (77, "T1"))

    def test_done_stands_the_watcher_down_and_no_line_means_nothing_to_do(self):
        case = Injected([b"WATCH 4242\n", b"DONE\n"], [("alive", "X")])
        self.assertEqual(case.run(), (0, [], ""))
        self.assertEqual(case.events, ["chunk", "read", "chunk"])
        case = Injected([], [])
        self.assertEqual(case.run(), (0, [], ""))


@POSIX_ONLY
class RealWatcherTests(unittest.TestCase):
    """T2 and T3 with the real watcher process and a sleeping stand-in."""

    def _watcher(self, env=None):
        ready_r, ready_w = os.pipe()
        try:
            watcher = subprocess.Popen(
                solve_runner._lifeline_command(ready_w), stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0,
                pass_fds=(ready_w,), env=env)
        finally:
            os.close(ready_w)
        self.addCleanup(self._end, watcher)
        try:
            readable, _, _ = select.select([ready_r], [], [], 30)
            self.assertTrue(readable, "the watcher gave no ready sign")
            self.assertEqual(os.read(ready_r, 64), lifeline.READY)
        finally:
            os.close(ready_r)
        return watcher

    def _stand_in(self):
        stand_in = subprocess.Popen([sys.executable, "-c", SLEEPER])
        self.addCleanup(self._end, stand_in)
        return stand_in

    @staticmethod
    def _end(process):
        if process.poll() is None:
            process.kill()
        process.wait()
        for stream in (process.stdin, process.stderr):
            if stream is not None and not stream.closed:
                stream.close()

    def test_t2_a_pid_and_no_identity_line_then_end_of_file_ends_the_stand_in(self):
        watcher, stand_in = self._watcher(), self._stand_in()
        watcher.stdin.write(f"WATCH {stand_in.pid}\n".encode())
        time.sleep(1.0)  # the watcher's own reading is made now, not at end of file
        watcher.stdin.close()  # no identity line, no DONE: the starting process is gone
        self.assertEqual(stand_in.wait(timeout=10), -signal.SIGTERM)
        self.assertEqual(watcher.wait(timeout=10), lifeline.EXIT_NOTHING_TO_DO)
        self.assertEqual(watcher.stderr.read(), b"")

    def test_t3_a_watcher_that_cannot_run_ps_sends_nothing_and_says_so(self):
        env = dict(os.environ)
        env["PATH"] = "/nonexistent/gh132b1"
        watcher, stand_in = self._watcher(env), self._stand_in()
        watcher.stdin.write(f"WATCH {stand_in.pid}\n".encode())
        watcher.stdin.close()
        self.assertEqual(watcher.wait(timeout=20), lifeline.EXIT_NOT_SIGNALLED)
        said = watcher.stderr.read().decode()
        self.assertIn(f"lifeline: process {stand_in.pid} was NOT sent SIGTERM", said)
        self.assertIn("could not be read", said)
        time.sleep(0.5)
        self.assertIsNone(stand_in.poll(), "the stand-in was signalled")


if __name__ == "__main__":
    unittest.main()
