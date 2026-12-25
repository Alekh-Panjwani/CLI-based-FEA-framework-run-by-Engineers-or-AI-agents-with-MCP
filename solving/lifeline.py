"""
Lifeline watcher of one solver process (G-H.13.2.a).

The process that starts the solver (solving/solve_runner.py) also starts this
file as a small process of its own, standard library only. The watcher's
standard input is a pipe whose other end only the starting process holds.

Protocol (the starting process writes, the watcher reads):
  1. the watcher writes b"READY\\n" on the descriptor named in argv[1];
  2. straight after the solver's start, before the starting process reads
     anything: "WATCH <pid>\\n" (G-H.13.2.b1). At this FIRST line that names
     the pid the watcher reads the identity itself, ONCE, before it reads its
     pipe again; never at a later line, never at end of file;
  3. when the starting process has read the identity: "WATCH <pid> <identity>\\n"
     (an empty identity when it read none). A later line for the same pid
     replaces what the watcher holds: with an identity, that one is held; with
     none, the watcher holds NO identity (its own reading is dropped) and will
     signal nothing. A later line with another pid is ignored;
  4. once the starting process has SEEN the solver ended: "DONE\\n", then it
     closes the pipe.
End of file WITHOUT "DONE" means the starting process is gone (or left the
solve by an exception): the watcher then ends the ONE process it was given,
SIGTERM, a wait of TERM_WAIT_S, then SIGKILL, and before EACH signal it holds
the process's identity against the one it holds (handed over, or its own
reading of step 2 when the starting process was ended before step 3). With no
identity held it signals nothing and says so.

Not covered, named in solve_runner.py at the start site: a starting process
that is stopped and not dead, children of the solver, a later fork without
exec in the starting process, and the instants from the solver's fork to the
write of the pid line of step 2 (the starting process cannot write earlier,
because subprocess.Popen returns only when the child has become the solver;
MEASURED with a stand-in at e43fadd: 0.94 to 2.17 ms, median 1.09, by the
Tester of run designer-20261225-1515, G-H.13.2.b1 PRE_MEASURE.md:44; not
measured: a real solver, memory pressure level 4). An interrupt that arrives
inside that call is in the same case.
"""

import os
import signal
import subprocess
import sys
import time

READY = b"READY\n"
DONE = "DONE"
WATCH = "WATCH"

TERM_WAIT_S = 3.0
"""PROVISIONAL: the wait between SIGTERM and SIGKILL. No measured basis; at most
5 s by the plan, so that a solver that ignores SIGTERM is gone inside 10 s."""

PS_TIMEOUT_S = 5.0
"""PROVISIONAL: time limit of one `ps` reading (the figure the memory sampler of
solve_runner.py already uses for its own `ps` call)."""

POLL_S = 0.1
"""PROVISIONAL: how often the watcher looks whether the pid still exists while
it waits between SIGTERM and SIGKILL."""

EXIT_NOTHING_TO_DO = 0
EXIT_NOT_SIGNALLED = 3


def read_identity(pid: int) -> tuple[str, str | None]:
    """
    The identity of a process: its start time as `ps -o lstart=` prints it under
    LC_ALL=C and TZ=UTC. Returns ("alive", text), ("gone", None) when no such process
    exists, or ("unreadable", None) when `ps` could not be run or said nothing
    usable. The starting process and the watcher both call THIS function, so the
    two readings are made the same way. Every reading is made in ONE fixed
    environment (LC_ALL=C, TZ=UTC), for the own identity and for another
    process's alike: `ps` prints the start time as LOCAL time, so two readers
    whose TZ differ would otherwise read two texts for one live process, and
    the lock of a run (core/run_lock.py) would take a live holder for a dead
    one (GM.4.2.a, work review C-21).
    LINUX-UNTESTED: procps derives the start time from the boot time, so a step
    of the system clock can move the text of a live process there; not tested.
    """
    # WINDOWS-UNTESTED [W-075]: the identity of the solver is read with `ps -o lstart= -p <pid>`, which exists on macOS and Linux only; on win32 this function is never called because the lifeline is not started there (solve_runner._lifeline_start) | RISK: LOW | VERIFY: a Windows build of the lifeline would read the creation time of the process (GetProcessTimes) instead and show that a reused pid is told apart
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["TZ"] = "UTC"
    try:
        done = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(int(pid))],
            capture_output=True, text=True, timeout=PS_TIMEOUT_S, env=env,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unreadable", None
    text = " ".join(done.stdout.split())
    if text:
        return "alive", text
    if done.returncode == 1:
        return "gone", None
    return "unreadable", None


def decide(identity_at_start: str | None, state: str, identity_now: str | None) -> str:
    """
    What the watcher does with the pid before a signal:
      "gone"       the pid no longer exists: no signal, no message;
      "unreadable" no identity was handed over, or it cannot be read now: no signal;
      "differs"    the pid now belongs to another process: no signal;
      "signal"     the same process as at the solver's start.
    """
    if state == "gone":
        return "gone"
    if not identity_at_start or state != "alive" or not identity_now:
        return "unreadable"
    if identity_now != identity_at_start:
        return "differs"
    return "signal"


def _exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def end_process(pid: int, identity_at_start: str | None, *,
                read=read_identity, send=os.kill, exists=_exists,
                sleep=time.sleep, clock=time.monotonic,
                term_wait_s: float | None = None, err=None) -> int:
    """
    End the ONE process `pid`: SIGTERM, a wait, then SIGKILL. The identity is
    checked before EACH of the two signals. Returns the watcher's exit code.
    """
    # WINDOWS-UNTESTED [W-076]: SIGTERM, SIGKILL and os.kill(pid, 0) are POSIX; on win32 the lifeline is not started (solve_runner._lifeline_start), so this is never reached there | RISK: LOW | VERIFY: a Windows build would end the solver with TerminateProcess on a handle opened at its start (or a job object with kill-on-close) and show that no solver is left in Task Manager after its starting process was ended
    err = sys.stderr if err is None else err
    term_wait_s = TERM_WAIT_S if term_wait_s is None else term_wait_s
    for signum, name in ((signal.SIGTERM, "SIGTERM"), (signal.SIGKILL, "SIGKILL")):
        state, identity_now = read(pid)
        decision = decide(identity_at_start, state, identity_now)
        if decision == "gone":
            return EXIT_NOTHING_TO_DO
        if decision != "signal":
            reason = ("its identity could not be read" if decision == "unreadable"
                      else "that pid now belongs to another process")
            print(f"lifeline: process {pid} was NOT sent {name}: {reason}.",
                  file=err, flush=True)
            return EXIT_NOT_SIGNALLED
        try:
            send(pid, signum)
        except ProcessLookupError:
            return EXIT_NOTHING_TO_DO
        except OSError as exc:
            print(f"lifeline: {name} could not be sent to process {pid}: {exc}.",
                  file=err, flush=True)
            return EXIT_NOT_SIGNALLED
        if signum == signal.SIGKILL:
            break
        deadline = clock() + term_wait_s
        while clock() < deadline:
            if not exists(pid):
                return EXIT_NOTHING_TO_DO
            sleep(POLL_S)
    return EXIT_NOTHING_TO_DO


def parse_watch(line: str) -> tuple[int, str | None] | None:
    """"WATCH <pid> <identity>" -> (pid, identity or None); None for any other line."""
    parts = line.split(None, 2)
    if len(parts) < 2 or parts[0] != WATCH:
        return None
    try:
        pid = int(parts[1])
    except ValueError:
        return None
    if pid <= 1:
        return None
    return pid, (parts[2].strip() or None) if len(parts) == 3 else None


def take_line(held: tuple[int, str | None] | None, parsed: tuple[int, str | None],
              read=read_identity) -> tuple[int, str | None]:
    """
    What the watcher holds after one "WATCH" line: (pid, identity or None).

    The FIRST line that names a pid: when it carries no identity the watcher
    reads the identity itself, here and only here (one reading per watcher;
    it prints nothing). A later line for the SAME pid replaces what is held,
    also by "no identity": the starting process then said it read none, and
    the watcher's own reading is dropped (an unverified pid is never
    signalled). A later line with ANOTHER pid is ignored.
    """
    pid, identity = parsed
    if held is None:
        if identity is None:
            state, own = read(pid)
            identity = own if state == "alive" and own else None
        return pid, identity
    if pid != held[0]:
        return held
    return pid, identity


def follow_pipe(next_chunk, read=read_identity) -> tuple[bool, tuple[int, str | None] | None]:
    """
    Read the watcher's pipe to "DONE" or to end of file. `next_chunk()` gives
    the next bytes, b"" at end of file. Returns (done, held): done is True when
    the word "DONE" came; held is what take_line left, None when no line named
    a pid.
    """
    held: tuple[int, str | None] | None = None
    buffer = b""
    while True:
        chunk = next_chunk()
        if not chunk:
            return False, held
        buffer += chunk
        while b"\n" in buffer:
            raw, buffer = buffer.split(b"\n", 1)
            line = raw.decode("utf-8", "replace").strip()
            if line == DONE:
                return True, held
            parsed = parse_watch(line)
            if parsed is not None:
                held = take_line(held, parsed, read)


def watch(next_chunk, *, read=read_identity, **end_kwargs) -> int:
    """The watcher's work after its ready sign: follow the pipe, then end the process or stand down."""
    done, held = follow_pipe(next_chunk, read)
    if done or held is None:
        return EXIT_NOTHING_TO_DO
    return end_process(held[0], held[1], read=read, **end_kwargs)


def main(argv: list[str]) -> int:
    # Ctrl-C in a terminal reaches the whole foreground group: the watcher must
    # not die of it (nor print a traceback); the death of the starting process
    # still reaches it as end of file on its standard input.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ready_fd = int(argv[1])
    os.write(ready_fd, READY)
    os.close(ready_fd)
    return watch(lambda: os.read(0, 4096))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
