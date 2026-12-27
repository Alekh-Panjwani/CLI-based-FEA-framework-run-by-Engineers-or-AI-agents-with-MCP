"""
CalculiX invocation.

pygccx provides a `Model.solve()` convenience method, but it neither captures
the solver's output nor inspects its exit status. CalculiX writes diagnostics to
standard output and, in several failure modes, exits with status zero anyway -
so a run can appear to succeed while having produced nothing usable, or having
produced results from a model the solver quietly modified.

This module therefore writes the input file with pygccx and then invokes the
solver itself, so that the full solver log is captured to disk and every known
failure signature is checked before any result is read.
"""

import ctypes
import ctypes.util
import os
import re
import select
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError, get_logger
from solving import lifeline as _lifeline

log = get_logger(__name__)

_ERROR_MARKERS = ("*ERROR", "job finished with errors")
_WARNING_MARKERS = ("*WARNING",)

_BENIGN_WARNINGS = (
    "the minimum increment",
)
"""Warnings CalculiX emits on every well-formed linear-static run.

The minimum-increment message appears because pygccx writes the *STATIC time
increment line without an explicit minimum, so the solver substitutes its own.
It has no effect on a linear solve.

This list exists so that genuine warnings are not buried in noise the operator
learns to scroll past. Add to it only after confirming from the CalculiX
documentation that a message is genuinely inconsequential - every entry here is
a warning nobody will read again.
"""


# The default executable name. A caller or CCX_PATH value equal to this name
# does NOT count as an explicit choice unless CCX_PATH is set in the environment.
_CCX_DEFAULT_NAME = "ccx"
# Names tried, in this order, only when no explicit path was given.
_CCX_CANDIDATE_NAMES = ("ccx", "ccx_static", "ccx_2.23")


# THE MEMORY GUARD OF THE SOLVE (G-H.34.2.a). Every pass of the guard thread in
# _follow_solver reads two figures for the solver's pid and compares the LARGER
# with the limit: the physical footprint (macOS only; it counts pages that were
# compressed or swapped out, which `ps` does not show) and the RSS of `ps`.
FIGURE_FOOTPRINT_AND_PS = "footprint_and_ps"
FIGURE_PS = "ps"
FIGURE_NONE = "none"
MEMORY_FIGURE_TEXT = {
    FIGURE_FOOTPRINT_AND_PS: "the larger of physical footprint and ps RSS (macOS)",
    FIGURE_PS: "ps RSS alone (no footprint reading on this system)",
    FIGURE_NONE: "none (memory is not sampled on this system)",
}
"""result.memory_figure -> the words of the solver log line `memory figure:`, of the
run summary and of the memory stop text. One table, so the three cannot part."""

RUSAGE_INFO_V4 = 4
"""The flavor handed to libproc's proc_pid_rusage (macOS <sys/resource.h>)."""
RUSAGE_INFO_V4_BYTES = 296
"""sizeof(struct rusage_info_v4): the call writes this many bytes into the buffer."""
PHYS_FOOTPRINT_OFFSET = 72
"""Byte offset of the 8-byte field ri_phys_footprint in that record (after ri_uuid[16]
and seven 8-byte fields; ri_resident_size is the field before it, at 64)."""
PS_TIMEOUT_S = 5
"""Seconds one `ps` call of the guard may take (unchanged figure)."""

_LIBPROC: list = []


def memory_figure_of(platform: str) -> str:
    """Which figure the guard compares on a platform (a key of MEMORY_FIGURE_TEXT)."""
    if platform == "win32":
        return FIGURE_NONE
    return FIGURE_FOOTPRINT_AND_PS if platform == "darwin" else FIGURE_PS


def _guard_platform() -> str:
    return sys.platform


def _proc_pid_rusage():
    """libproc's proc_pid_rusage, loaded at first use and kept; None where it cannot be had."""
    if not _LIBPROC:
        function = None
        # WINDOWS-UNTESTED [W-079]: libproc and its call proc_pid_rusage exist on macOS only; this branch is run on darwin alone, Linux and win32 do NOT run it (the guard never asks for the footprint there: Linux compares `ps` alone, win32 samples nothing), and what `ps` leaves out under swap on Linux is not measured | RISK: LOW | VERIFY: on a real Windows machine and on Linux, importing solving.solve_runner and solving a run loads no libproc and raises nothing; the solver log line `memory figure:` names the figure of that system
        if sys.platform == "darwin":
            try:
                library = ctypes.CDLL(ctypes.util.find_library("proc") or "libproc.dylib",
                                      use_errno=True)
                function = library.proc_pid_rusage
                function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                function.restype = ctypes.c_int
            except (OSError, AttributeError):
                function = None
        _LIBPROC.append(function)
    return _LIBPROC[0]


def physical_footprint_bytes(pid: int) -> int | None:
    """The physical footprint of a process in bytes (macOS: ri_phys_footprint of
    proc_pid_rusage, flavor RUSAGE_INFO_V4), or None when it cannot be read (no
    libproc, no such pid, no permission). Never raises. Unlike the RSS of `ps` it
    counts the pages of the process that the system compressed or swapped out."""
    function = _proc_pid_rusage()
    if function is None:
        return None
    try:
        record = (ctypes.c_ubyte * RUSAGE_INFO_V4_BYTES)()
        if function(int(pid), RUSAGE_INFO_V4, record) != 0:
            return None
        return int(struct.unpack_from("=Q", record, PHYS_FOOTPRINT_OFFSET)[0])
    except (OSError, ValueError, TypeError, OverflowError, ctypes.ArgumentError, struct.error):
        return None


def ps_rss_bytes(pid: int) -> int | None:
    """The resident set size of a process in bytes as `ps -o rss= -p <pid>` prints it
    (KiB x 1024), or None when `ps` gives no figure (the process has ended, `ps`
    failed or ran into PS_TIMEOUT_S). Never raises."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))], capture_output=True,
                             text=True, timeout=PS_TIMEOUT_S).stdout.strip()
        return int(out) * 1024 if out else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


# WINDOWS-UNTESTED [W-010]: a CCX_PATH set with the commands shown in the Windows not-found message reaches the solver discovery when fea is started through fea.bat; the commands set the variable as typed, and check_solver_available finds the executable from that same shell, in real cmd.exe and PowerShell on Windows Server 2025 and Windows Server 2022 | RISK: LOW | VERIFY: on a real Windows machine set CCX_PATH with the shown command, start fea.bat from the same window, and confirm a run finds the solver
def _ccx_install_hint(platform: str) -> str:
    names = ", ".join(_CCX_CANDIDATE_NAMES)
    if platform == "darwin":
        return (
            "Install it with:\n"
            "    brew install costerwi/calculix/calculix-ccx\n"
            "or set the CCX_PATH environment variable to its full path."
        )
    if platform == "win32":
        return (
            "CalculiX has no official Windows installer, so a third-party "
            "Windows build is needed.\n"
            f"Put its executable on PATH under one of these names ({names}), "
            "or set CCX_PATH to its full path:\n"
            "    cmd.exe:     set CCX_PATH=C:\\path\\to\\ccx.exe\n"
            "    PowerShell:  $env:CCX_PATH = 'C:\\path\\to\\ccx.exe'"
        )
    return (
        f"Install CalculiX so that one of these names ({names}) is on PATH, "
        "or set the CCX_PATH environment variable to its full path."
    )


def _resolve_ccx_explicit(value: str):
    found = shutil.which(value)
    if found is None and Path(value).is_file():
        found = str(Path(value).resolve())
    return found


def _discover_ccx_candidates() -> list:
    distinct = {}
    for name in _CCX_CANDIDATE_NAMES:
        found = shutil.which(name)
        if found is None:
            continue
        # WINDOWS-UNTESTED [W-026]: two candidate names that are hard links to one file count as two different executables on Windows because realpath does not resolve hard links, so discovery would refuse; symbolic-link aliases are unified | RISK: LOW | VERIFY: on Windows create a hard link to a CalculiX build under a second candidate name and confirm discovery accepts it, or switch the comparison to os.path.samefile and repeat
        key = os.path.normcase(os.path.realpath(found))
        distinct.setdefault(key, found)
    return list(distinct.values())


# WINDOWS-UNTESTED [W-008]: a real third-party Windows CalculiX build is found by the names ccx, ccx_static or ccx_2.23, can be started from the path found and needs no extra runtime libraries beside it; the file-name handling (bare names through PATHEXT, refusal of two different builds, an explicit CCX_PATH winning) was verified on Windows with fake executables | RISK: HIGH | VERIFY: install a real Windows CalculiX build (for example the ccx_static.exe shipped with PrePoMax), put it on PATH or set CCX_PATH, confirm check_solver_available finds it from a folder whose path contains a space and that ccx -v runs, and record its file name and any DLLs it needs
def check_solver_available(ccx_path: str = cfg.CCX_PATH) -> str:
    """Return the full path of the CalculiX executable, or raise PipelineError.

    An explicit choice always wins and is never second-guessed: a non-default
    ccx_path argument, or else a non-blank CCX_PATH environment variable. If it
    does not resolve, this raises; it does NOT fall back to searching PATH.

    With no explicit choice, the names in _CCX_CANDIDATE_NAMES are looked up on
    PATH. Several names that resolve to the SAME file (for example a symlink)
    count as one. Exactly one distinct executable is accepted. None, or more
    than one different executable, raises PipelineError: different CalculiX
    builds can give different results, so the pipeline refuses to guess.
    """
    env_override = os.environ.get("CCX_PATH", "").strip()
    if ccx_path != _CCX_DEFAULT_NAME:
        explicit = ccx_path
    elif env_override:
        explicit = env_override
    else:
        explicit = None

    if explicit is not None:
        resolved = _resolve_ccx_explicit(explicit)
        if resolved is None:
            raise PipelineError(
                f"CalculiX executable '{explicit}' was not found.\n"
                "This path was given explicitly (CCX_PATH or the caller), so "
                "no other CalculiX executable was tried.\n"
                + _ccx_install_hint(sys.platform)
            )
    else:
        candidates = _discover_ccx_candidates()
        if not candidates:
            raise PipelineError(
                "No CalculiX executable was found on PATH (names tried: "
                + ", ".join(_CCX_CANDIDATE_NAMES)
                + ").\n"
                + _ccx_install_hint(sys.platform)
            )
        if len(candidates) > 1:
            listing = "\n".join(f"    {c}" for c in candidates)
            raise PipelineError(
                "More than one different CalculiX executable was found on PATH:\n"
                f"{listing}\n"
                "Refusing to guess which one to use, because different builds "
                "can give different results.\n"
                "Set the CCX_PATH environment variable to the full path of the "
                "one you intend to use."
            )
        resolved = candidates[0]
    log.info("CalculiX executable: %s", resolved)
    return resolved


_ELAPSED_LOG_PATTERN = re.compile(r"^elapsed seconds:\s*([\d.]+)\s*$", re.MULTILINE)


def _read_previous_elapsed(solver_log_path: Path) -> float | None:
    """
    Read this same run's own previous solve time from its existing solver
    log, if one exists and has it recorded.

    Returns None - meaning "no reference available, fall back to plain
    elapsed-time display" - for every case that is not a clean, positive,
    parseable value: no log file yet (first-ever solve of this run), a log
    written before this feature existed (no matching line), or a corrupted
    or non-positive value. This is a display enhancement layered on a
    successful pipeline; nothing about parsing a cosmetic log line should
    ever be able to raise or affect whether a solve can proceed.
    """
    if not solver_log_path.is_file():
        return None
    text = solver_log_path.read_text(encoding="utf-8")
    match = _ELAPSED_LOG_PATTERN.search(text)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    return value if value > 0 else None


def _estimate_from_other_runs(working_dir: Path, mesh_path: Path) -> tuple[float, str] | None:
    """
    Rough fallback for a run's first-ever solve: estimate solve time from
    another already-solved run that has both a recorded elapsed time and
    its mesh.msh still on disk.

    Uses mesh.msh's file size as a proxy for problem size - known before the
    solve starts, unlike node/element counts, which only appear inside
    CalculiX's own stdout partway through a solve already in progress.
    Combines every usable (elapsed_seconds / mesh_bytes) rate via the
    MEDIAN, not the first found and not a mean, so one atypical reference
    cannot dominate the estimate.

    Another run of the SAME project is preferred over any other project in
    the tree, and used exclusively when at least one exists: two runs of the
    same part share mesh density character and boundary-condition style far
    more than an arbitrary other project does. Confirmed as a real problem,
    not a hypothetical one - torsion_test's first solve initially borrowed
    beam_cantilever's rate as its only available reference and the estimate
    was badly wrong (stuck at the 99% cap for roughly ten seconds while
    still genuinely solving), because the two parts' relationship between
    mesh size and solve time differs substantially (different boundary
    condition style: edge-targeted versus face-targeted). Only when the same
    project has no other usable run at all does the search widen to any
    project in the tree, which remains a materially weaker basis for a
    number than a same-project comparison and is still labelled identically
    ("rough est.") either way, since both are cross-run rather than same-run
    comparisons.

    Returns (estimated_seconds, "project/runs/run" description) for the
    reference run whose rate was used, or None if no usable reference
    exists anywhere (including: this mesh is missing or empty, or nothing
    in the tree has both a recorded elapsed time and a surviving mesh.msh).
    """
    if not mesh_path.is_file():
        return None
    this_size = mesh_path.stat().st_size
    if this_size <= 0:
        return None

    # working_dir is the results folder of a run; core.run_layout knows where the run folder,
    # the project and the shared projects/ folder lie above it (a wrong level there would make
    # every cross-project search silently find nothing, forever, with no error - G7 of the layout
    # step shows real estimates).
    this_run_dir = run_layout.run_of_results(working_dir)
    projects_root = run_layout.projects_root_of(this_run_dir)
    this_project_dir = run_layout.project_dir_of(this_run_dir)

    same_project_rates: list[tuple[float, Path]] = []
    any_project_rates: list[tuple[float, Path]] = []
    for log_path in run_layout.all_solver_logs(projects_root):
        run_dir = run_layout.run_of_raw(log_path.parent)
        if run_dir == this_run_dir:
            continue
        elapsed = _read_previous_elapsed(log_path)
        if elapsed is None:
            continue
        other_mesh = run_layout.mesh_file(run_dir)
        if not other_mesh.is_file():
            continue
        other_size = other_mesh.stat().st_size
        if other_size <= 0:
            continue
        entry = (elapsed / other_size, run_dir)
        any_project_rates.append(entry)
        if run_layout.project_dir_of(run_dir) == this_project_dir:
            same_project_rates.append(entry)

    rates = same_project_rates if same_project_rates else any_project_rates
    if not rates:
        return None

    rates.sort(key=lambda pair: pair[0])
    rate, source_dir = rates[len(rates) // 2]
    try:
        description = str(source_dir.relative_to(projects_root))
    except ValueError:
        description = str(source_dir)
    return this_size * rate, description


def _stdout_is_console() -> bool:
    """True if standard output is an interactive console (not a pipe or a file)."""
    try:
        return bool(sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def _external_stop_message(returncode: int, platform: str, solver_log) -> str | None:
    """
    The message for a solver that was ended from OUTSIDE on Windows, or None.

    Measured on Windows (CI runs 5 to 10): CalculiX reports its own failures
    (a broken input, a missing input file) with status 201, while a process
    ended from outside (taskkill /F, the call Task Manager's End task makes)
    returns status 1. On other systems a signal shows as a negative status,
    handled separately in solve().
    """
    if platform == "win32" and returncode == 1:
        return (
            "CalculiX was stopped before it finished (exit status 1).\n"
            "On Windows that is the status of a program that was ended from outside - for "
            "example in Task Manager, by antivirus software, or because the machine ran out "
            "of memory. CalculiX reports its own errors with status 201.\n"
            "Nothing was solved and no results are shown. Run again; if it keeps happening, "
            "use a larger element size in the run configuration or check the antivirus "
            f"settings. The full solver output is in {solver_log}."
        )
    return None


LIFELINE_READY_TIMEOUT_S = 10.0
"""PROVISIONAL: how long the starting process waits for the watcher's ready sign
before it refuses to start the solver. No measured basis."""

LIFELINE_REAP_WAIT_S = 5.0
"""PROVISIONAL: how long the starting process waits for the watcher (and, after an
exception, for the solver) to end before it kills it. No measured basis."""


def _lifeline_command(ready_fd: int) -> list[str]:
    """The command of the watcher: this interpreter, isolated, on solving/lifeline.py."""
    return [sys.executable, "-I", str(Path(_lifeline.__file__).resolve()), str(ready_fd)]


def _lifeline_start() -> subprocess.Popen | None:
    """
    Start the lifeline watcher and wait for its ready sign. Called BEFORE the
    solver starts: a watcher that cannot be started, that starts and exits, or
    that gives no sign in time is a PipelineError, and the solve does not run
    unwatched. Returns None on win32 (no lifeline there).
    """
    if sys.platform == "win32":
        # WINDOWS-UNTESTED [W-077]: on win32 the lifeline watcher is NOT started and the solve runs as it did before G-H.13.2.a (never a refusal): a solver whose starting process is ended from outside runs on there | RISK: MEDIUM | VERIFY: a Windows build needs its own means (a job object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE held by the starting process, or a watcher that waits on a handle of the starting process) and must show in Task Manager that no ccx is left after run.py was ended with taskkill /F
        return None
    ready_r, ready_w = os.pipe()
    watcher = None
    try:
        try:
            watcher = subprocess.Popen(
                _lifeline_command(ready_w), stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, bufsize=0, pass_fds=(ready_w,),
            )
        except (OSError, ValueError) as exc:
            raise PipelineError(
                "The lifeline watcher of the solver could not be started "
                f"({type(exc).__name__}: {exc}). The solver was NOT started: a solve "
                "does not run without the watcher that ends it when its starting "
                "process is ended."
            ) from exc
        finally:
            os.close(ready_w)
        seen = b""
        deadline = time.monotonic() + LIFELINE_READY_TIMEOUT_S
        problem = None
        while _lifeline.READY not in seen:
            left = deadline - time.monotonic()
            if left <= 0:
                problem = f"gave no ready sign within {LIFELINE_READY_TIMEOUT_S:g} s"
                break
            readable, _, _ = select.select([ready_r], [], [], left)
            if not readable:
                continue
            chunk = os.read(ready_r, 64)
            if not chunk:
                problem = "started and ended before its ready sign"
                break
            seen += chunk
        if problem is not None:
            _lifeline_reap(watcher, kill_first=True)
            code = watcher.returncode
            watcher = None
            raise PipelineError(
                f"The lifeline watcher of the solver {problem} (exit code {code}). "
                "The solver was NOT started: a solve does not run without the watcher "
                "that ends it when its starting process is ended."
            )
        started, watcher = watcher, None
        return started
    finally:
        os.close(ready_r)
        if watcher is not None:
            # Any other way out (an interrupt while waiting): leave no watcher.
            _lifeline_reap(watcher, kill_first=True)


def _lifeline_reap(watcher: subprocess.Popen, kill_first: bool = False,
                   wait_s: float | None = None) -> None:
    """Close the watcher's pipe and reap it with a time limit: wait, kill, wait."""
    try:
        if watcher.stdin is not None and not watcher.stdin.closed:
            watcher.stdin.close()
    except OSError:
        pass
    if kill_first and watcher.poll() is None:
        watcher.kill()
    try:
        watcher.wait(timeout=LIFELINE_REAP_WAIT_S if wait_s is None else wait_s)
    except subprocess.TimeoutExpired:
        watcher.kill()
        try:
            watcher.wait(timeout=LIFELINE_REAP_WAIT_S)
        except subprocess.TimeoutExpired:
            log.warning("The lifeline watcher (pid %s) did not end after SIGKILL.", watcher.pid)


def _lifeline_watch(watcher: subprocess.Popen | None, process: subprocess.Popen) -> None:
    """
    Hand the solver's pid, then its identity, to the watcher (G-H.13.2.b1).

    The FIRST line is exactly "WATCH <pid>", written before any statement that
    reads a process table or can reap the solver (no poll, wait or communicate
    before it): the watcher reads the identity itself at that line, so a
    starting process that is ended while its own reading below still runs (up
    to lifeline.PS_TIMEOUT_S under load) leaves a solver the watcher can end.
    The second line carries the identity read here (while the solver is our
    own, unreaped child), empty when none was read: the watcher then holds no
    identity and the warning below stays true.
    """
    if watcher is None:
        return
    try:
        watcher.stdin.write(f"{_lifeline.WATCH} {process.pid}\n".encode("utf-8"))
    except OSError:
        pass  # a dead watcher: _lifeline_close says so, once
    state, identity = _lifeline.read_identity(process.pid)
    if state != "alive" or not identity:
        identity = ""
        if process.poll() is None:
            log.warning(
                "The identity of the solver process (pid %s) could not be read: its "
                "lifeline watcher will send it no signal if this process is ended.",
                process.pid)
    try:
        watcher.stdin.write(f"{_lifeline.WATCH} {process.pid} {identity}\n".encode("utf-8"))
    except OSError:
        pass  # a dead watcher: _lifeline_close says so, once


def _lifeline_close(watcher: subprocess.Popen | None, process: subprocess.Popen | None) -> None:
    """
    The one way out of a solve for its watcher. The word that tells the watcher
    to stand down is written ONLY when this process has SEEN the solver ended
    (process.poll() is not None). Otherwise the pipe is closed WITHOUT the word,
    the watcher ends the solver, and both are reaped. Never raises after a good
    solve: a watcher found dead is ONE warning line.
    """
    if watcher is None:
        return
    if process is None:
        _lifeline_reap(watcher)  # no solver was started: nothing to watch
        return
    if process.poll() is not None:
        if watcher.poll() is not None:
            log.warning(
                "The lifeline watcher of this solve was found dead (exit code %s) "
                "before the solver ended: the solve ran without its lifeline for "
                "some time. The result of the solve is not affected.",
                watcher.returncode)
        else:
            try:
                watcher.stdin.write(f"{_lifeline.DONE}\n".encode("utf-8"))
            except OSError:
                pass
        _lifeline_reap(watcher)
        return
    # The solver was not seen ended: no word. The watcher ends it.
    _lifeline_reap(watcher, wait_s=_lifeline.TERM_WAIT_S + 2 * _lifeline.PS_TIMEOUT_S)
    try:
        process.wait(timeout=LIFELINE_REAP_WAIT_S)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _end_solver_after_exception(process: subprocess.Popen) -> None:
    """The steps of the limit stop, for a solve left by an exception: terminate, wait, kill."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_with_elapsed_indicator(
    command: list[str], cwd: str, env: dict,
    reference_seconds: float | None = None,
    working_dir: Path | None = None,
    mesh_path: Path | None = None,
    quiet: bool = False,
    time_limit_s: float | None = None,
    memory_limit_bytes: int | None = None,
) -> subprocess.CompletedProcess:
    """
    Run a subprocess, printing a live progress line while it runs.

    Three display states, tried in this order (unless `quiet` - see below):
      1. reference_seconds given (this same run's own previous solve time):
         a percentage labelled "(est., based on Ns last time)" - the
         tightest possible comparison, same mesh and same boundary
         conditions solved before.
      2. No same-run reference, but working_dir and mesh_path are given and
         another run anywhere in the tree has usable data: a percentage
         labelled "(rough est., based on <project>/<run>)" - a genuinely
         different part's solve behaviour, scaled by mesh.msh size. Weaker
         evidence than case 1, and labelled differently for that reason.
      3. Neither is available: the plain elapsed-time-only display,
         unchanged from before either estimate feature existed.

    In every case, CalculiX's own real per-increment progress output was
    checked directly (not assumed) and confirmed to give no usable signal
    for this pipeline's current linear static, single-increment analyses -
    see the accompanying prompt for what was actually found in a real
    solver log and .sta file.

    A percentage in cases 1 and 2 is capped at 99% while the process is
    still running, regardless of how far elapsed time exceeds the
    reference - a solve legitimately taking longer than expected must never
    visually claim 100% before it has actually finished.

    Args:
        quiet: When True, replaces the percentage/elapsed-time ticker with a
            plain, unchanging "Solving..." line with a simple animated dot
            trail - no percentage, no elapsed time, no per-tick overwrite
            noise. Confirmed with Alekh: this is specifically for a
            convergence study's own repeated solves, where several runs'
            worth of ticker noise in a row was unwanted; an ordinary,
            single `fea run` solve is unaffected and keeps the percentage
            display exactly as before, since callers pass quiet=False by
            default.

    time_limit_s / memory_limit_bytes: the resource policy's limits
    (core/resource_policy.py). When the elapsed time exceeds the first, or the
    solver's memory exceeds the second, the solver process is terminated and the
    result carries .stopped_reason ("time_limit" or "memory_exceeded"); solve()
    turns that into a clean ResourceStop. None means no limit. The memory figure
    of a pass is the LARGER of physical_footprint_bytes (macOS only) and
    ps_rss_bytes (macOS and Linux); win32 samples nothing. The result also carries
    .peak_memory_bytes (the peak of the compared figure; None when no pass had a
    figure), .memory_figure (a key of MEMORY_FIGURE_TEXT), .ps_only_passes (macOS:
    passes that compared `ps` alone because the footprint could not be read) and
    .no_figure_passes (passes in which no figure could be read while the solver
    was alive: nothing was compared in them).

    Returns an object exposing the same .returncode, .stdout and .stderr
    attributes subprocess.run(capture_output=True) would have returned, plus
    a .total_elapsed float (seconds) so the caller can record it for next
    time's reference. Every existing check downstream of this call still
    reads only .returncode/.stdout/.stderr and needs no changes.
    """
    pipe_kwargs: dict = {}
    if sys.platform == "win32":
        # WINDOWS-UNTESTED [W-048]: on Windows text=True decodes the ccx pipes with the locale code page (cp1252 on an English machine), and CalculiX echoes file and folder names, so a byte that code page cannot decode (0x81, 0x8D, 0x8F, 0x90, 0x9D) would raise UnicodeDecodeError in the reader; errors="replace" (win32 only) turns it into U+FFFD, which cannot hide or fake an ASCII gate keyword in the text that the solver log (below) and the gate scan (combined stdout and stderr) read; on every other platform the Popen call is unchanged and an undecodable byte still raises loudly | RISK: LOW | VERIFY: on a real Windows machine solve a run in a project folder with a non-ASCII letter in its name and confirm the solve completes, the solver log is written and the gate result is the same as for an ASCII folder name
        pipe_kwargs["errors"] = "replace"
    # LIFELINE (G-H.13.2.a): beside every solver start runs one watcher process
    # (solving/lifeline.py) that ends the solver when THIS process is ended from
    # outside (SIGKILL included) or leaves the solve by an exception. The solver's
    # own Popen, its pid, its limits, its return code and its texts are unchanged;
    # it gets no session and no group of its own. NOT covered: (1) a starting
    # process that is STOPPED and not dead keeps the pipe open, and no limit runs
    # while that lasts; (2) children of the solver are not ended (only the given
    # pid is signalled, as in the limit stop); (3) the instants from the solver's
    # fork to the write of the pid line (the first statement of _lifeline_watch).
    # This process cannot write earlier, because subprocess.Popen returns only
    # when the child has become the solver. MEASURED with a stand-in at e43fadd:
    # 0.94 to 2.17 ms, median 1.09 (Tester, run designer-20261225-1515, leaf
    # G-H.13.2.b1, PRE_MEASURE.md:44); all 10 kills of its series A fell in these
    # instants (PRE_MEASURE.md:33) and G-H.13.2.b1 does not change them: it took
    # the identity reading (`ps`, up to 5 s under load) out of the unwatched
    # time, no more. An interrupt that arrives inside the Popen call is in the
    # same case (`process` is still None: nobody ends the child). Not measured:
    # a real solver, memory pressure level 4; (4) a later fork WITHOUT
    # exec in this process (a process pool) would hold the pipe open and switch
    # the lifeline off with no sign; (5) on win32 there is no lifeline.
    watcher_process = _lifeline_start()
    process = None
    try:
        process = subprocess.Popen(
            command, cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            **pipe_kwargs,
        )
        _lifeline_watch(watcher_process, process)
        return _follow_solver(
            process, command, reference_seconds, working_dir, mesh_path, quiet,
            time_limit_s, memory_limit_bytes)
    except BaseException:
        # Any way out that is not a return (KeyboardInterrupt included): end the
        # solver first, then the exception goes on as it was.
        if process is not None:
            _end_solver_after_exception(process)
        raise
    finally:
        _lifeline_close(watcher_process, process)


def _follow_solver(
    process: subprocess.Popen, command: list[str],
    reference_seconds: float | None, working_dir: Path | None,
    mesh_path: Path | None, quiet: bool,
    time_limit_s: float | None, memory_limit_bytes: int | None,
) -> subprocess.CompletedProcess:
    """The body of _run_with_elapsed_indicator after the solver's start (its docstring holds)."""

    stop_ticking = threading.Event()
    start_time = time.monotonic()
    figure_kind = memory_figure_of(_guard_platform())
    watch = {"stopped_reason": None, "peak": None, "ps_only": 0, "no_figure": 0}

    def watch_limits() -> None:
        # WINDOWS-UNTESTED [W-037]: the memory of the solver is sampled with the physical footprint (macOS only, W-079) and with `ps -o rss= -p <pid>`, which exists on macOS and Linux only; on win32 no sampling is done (peak memory is reported as unavailable, the solver log says `memory figure: none`, and only the time limit is enforced), and the time-limit stop uses Popen.terminate() then kill(), which on Windows call TerminateProcess: neither is exercised on Windows | RISK: MEDIUM | VERIFY: on a real Windows machine solve a run with core.resource_policy.TIME_LIMIT_LINEAR_S temporarily set to 1 second in a scratch copy and confirm the run stops with the TIME LIMIT message and no CalculiX process is left in Task Manager
        sample = figure_kind != FIGURE_NONE
        with_footprint = figure_kind == FIGURE_FOOTPRINT_AND_PS
        while not stop_ticking.is_set() and process.poll() is None:
            elapsed = time.monotonic() - start_time
            if sample:
                # The footprint is read first (no new process). When it alone is above
                # the limit the solver is ended without waiting for `ps`, which may take
                # up to PS_TIMEOUT_S under the very pressure the guard is for. Both
                # readings are looked up by their module name at every pass.
                footprint = physical_footprint_bytes(process.pid) if with_footprint else None
                over = (memory_limit_bytes is not None and footprint is not None
                        and footprint > memory_limit_bytes)
                rss = None if over else ps_rss_bytes(process.pid)
                figures = [value for value in (footprint, rss) if value is not None]
                if figures:
                    figure = max(figures)
                    watch["peak"] = max(watch["peak"] or 0, figure)
                    if with_footprint and footprint is None:
                        # The weaker figure (the one every solve had before the
                        # footprint) is compared, and the run says so: counted, the
                        # count goes to the solver log and the summary, ONE warning.
                        watch["ps_only"] += 1
                        if watch["ps_only"] == 1:
                            log.warning(
                                "Memory guard: the physical footprint of the solver could not "
                                "be read; such a pass compares the ps figure alone, which does "
                                "not show compressed or swapped memory. The solver log counts "
                                "these passes.")
                    if memory_limit_bytes is not None and figure > memory_limit_bytes:
                        watch["stopped_reason"] = "memory_exceeded"
                elif process.poll() is None:
                    # No figure at all while the solver is alive: nothing is compared
                    # in this pass, and that is counted and said, never silent.
                    watch["no_figure"] += 1
                    if watch["no_figure"] == 1:
                        log.warning(
                            "Memory guard: no memory figure of the solver could be read while "
                            "it was running; such a pass compares nothing. The solver log "
                            "counts these passes.")
            if watch["stopped_reason"] is None and time_limit_s is not None and elapsed > time_limit_s:
                watch["stopped_reason"] = "time_limit"
            if watch["stopped_reason"] is not None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                return
            stop_ticking.wait(0.5)

    watcher = threading.Thread(target=watch_limits, daemon=True)
    watcher.start()

    rough_reference_seconds: float | None = None
    rough_source: str | None = None
    if not quiet and reference_seconds is None and working_dir is not None and mesh_path is not None:
        rough = _estimate_from_other_runs(working_dir, mesh_path)
        if rough is not None:
            rough_reference_seconds, rough_source = rough

    def progress_line(elapsed: float) -> str:
        if quiet:
            # Plain, non-noisy indicator: a fixed message with a short dot
            # trail that grows and wraps, no percentage or elapsed time -
            # deliberately NOT reusing the normal ticker's estimate logic,
            # which this mode exists specifically to avoid. Padded to the
            # longest form ("Solving...") so a shrinking dot count does not
            # leave a stray tail behind when overwritten in place.
            dots = "." * (1 + int(elapsed) % 3)
            return f"  Solving{dots}".ljust(len("  Solving..."))
        if reference_seconds is not None:
            pct = min(99, int((elapsed / reference_seconds) * 100))
            return (
                f"  Solving...  {pct:2d}% (est., based on {reference_seconds:.1f}s "
                f"last time) - {elapsed:.0f}s elapsed"
            )
        if rough_reference_seconds is not None:
            pct = min(99, int((elapsed / rough_reference_seconds) * 100))
            return (
                f"  Solving...  {pct:2d}% (rough est., based on {rough_source}) "
                f"- {elapsed:.0f}s elapsed"
            )
        return f"  Solving... {elapsed:5.0f}s elapsed"

    def tick() -> None:
        while not stop_ticking.is_set():
            elapsed = time.monotonic() - start_time
            # WINDOWS-UNTESTED [W-015]: the live progress line overwrites one console line with carriage returns, and nothing else is printed in a pipe or a file: _stdout_is_console() decides, so a redirected run (run 10 counted 61 carriage returns in 3.8 s of piped output) prints one 'Solving...' line and one 'Solved in' line: verified headless on Windows Server 2025 and 2022 (T19, run 11: with output piped the bytes were exactly '  Solving...' and '  Solved in 2.6s', no carriage return; with the console switch forced on the ticker's carriage returns did appear); the overwriting itself on a real Windows console is unchanged and unverified | RISK: LOW | VERIFY: run a solve in cmd.exe and in Windows Terminal; the ticker overwrites a single line and the final line clears it (checklist item D8)
            print(f"\r{progress_line(elapsed)}", end="", flush=True)
            stop_ticking.wait(1.0)

    console = _stdout_is_console()
    ticker = threading.Thread(target=tick, daemon=True)
    if console:
        ticker.start()
    else:
        # Output is a pipe or a file: a carriage-return ticker would only fill
        # the log with overwritten lines, so print one plain line instead.
        print("  Solving...", flush=True)

    try:
        stdout, stderr = process.communicate()
    finally:
        stop_ticking.set()

    stop_ticking.set()
    watcher.join(timeout=15.0)
    if console:
        ticker.join(timeout=2.0)
    total = time.monotonic() - start_time
    # Trailing spaces overwrite the last ticked line completely, since it
    # may be longer than either estimate form. 80 columns comfortably
    # covers every ticker line this module ever prints (the longest is the
    # rough-estimate form, itself under 80 chars including a long project/
    # run description) - 40 was not always enough, leaving a stray tail
    # (e.g. "lapsed") visible after the overwrite on some solves.
    # WINDOWS-UNTESTED [W-015]: the live progress line overwrites one console line with carriage returns, and nothing else is printed in a pipe or a file: _stdout_is_console() decides, so a redirected run (run 10 counted 61 carriage returns in 3.8 s of piped output) prints one 'Solving...' line and one 'Solved in' line: verified headless on Windows Server 2025 and 2022 (T19, run 11: with output piped the bytes were exactly '  Solving...' and '  Solved in 2.6s', no carriage return; with the console switch forced on the ticker's carriage returns did appear); the overwriting itself on a real Windows console is unchanged and unverified | RISK: LOW | VERIFY: run a solve in cmd.exe and in Windows Terminal; the ticker overwrites a single line and the final line clears it (checklist item D8)
    if console:
        print(f"\r  Solved in {total:.1f}s" + " " * 80)
    else:
        print(f"  Solved in {total:.1f}s")

    result = subprocess.CompletedProcess(
        args=command, returncode=process.returncode, stdout=stdout, stderr=stderr
    )
    result.total_elapsed = total
    result.stopped_reason = watch["stopped_reason"]
    result.peak_memory_bytes = watch["peak"]
    result.memory_figure = figure_kind
    result.ps_only_passes = watch["ps_only"]
    result.no_figure_passes = watch["no_figure"]
    return result


def solve(model, working_dir: Path, jobname: str, num_threads: int = cfg.CCX_NUM_THREADS,
         verbose: bool = False, quiet: bool = False,
         time_limit_s: float | None = None, memory_limit_bytes: int | None = None,
         previous_elapsed_s: float | None = None, frequency_step: bool = False,
         buckle_step: bool = False) -> Path:
    """
    Write the CalculiX input file and run the solver.

    Args:
        model: A fully assembled pygccx model.
        working_dir: The run's results folder. The solver runs in its raw/ subfolder (core.run_layout.raw_dir)
            and every solver file lands there.
        jobname: Base filename for the job.
        num_threads: Value for OMP_NUM_THREADS.
        verbose: Unused directly here - the raw solver output is always
            routed through log.info(), which the caller's logging setup
            already shows on the console only when verbose. Kept as a
            parameter for symmetry with the rest of the pipeline's
            verbosity plumbing and in case a future change needs it here
            directly.
        time_limit_s, memory_limit_bytes: the resource policy's per-solve limits
            (core/resource_policy.py); None for no limit. A solve that exceeds
            one is terminated and raises ResourceStop - a clean stop, not a crash.
            The memory compared is the figure the solver log names in its line
            `memory figure:` (see _run_with_elapsed_indicator).
        quiet: Replaces the percentage/elapsed-time progress ticker with a
            plain "Solving..." indicator - see
            _run_with_elapsed_indicator()'s own docstring. Does not affect
            logging verbosity (that is `verbose`, above) - this only
            changes the live progress line's own display.
        previous_elapsed_s: this run's own earlier solve time in seconds, handed in by run.py,
            which reads it from the earlier solver log BEFORE a run start removes that log
            (G-H.14.2.b1). A positive value is used as the reference of the progress line in
            place of the read of the solver log here; None (the default) reads the log as before.
        frequency_step: True for a modal run (one *FREQUENCY step, G5.1.2.e). It skips ONLY the
            .sta completion gate at the end (whether CalculiX writes a usable .sta for a frequency
            step is not established: leaf G5.1.2.h measures it); the exit-status, error-marker and
            empty-.frd checks stay. The caller (run.py) then applies the completion rule of a
            frequency step on the .dat and .frd files. False (the default): every check, as before.
        buckle_step: True for a buckling run (one *BUCKLE step, G5.2.2.f), a keyword of its own
            beside frequency_step. It skips ONLY the .sta completion gate at the end (the caller,
            run.py, applies the completion rule of a buckling step on the .dat and .frd files),
            and it solves with ONE equation-solver thread (CCX_NPROC_EQUATION_SOLVER=1) whatever
            CCX_EQUATION_SOLVER_THREADS says: a threaded equation solver can give wrong buckling
            factors with exit status 0 (plan G5.2.2.f D5). An ignored override is one warning in
            the pipeline log; the solver log names the value passed. False (the default): as before.

    Returns:
        Path to the produced .frd result file.

    Raises:
        PipelineError: If the solver could not be run, exited non-zero, reported
            an error, or produced no result file.
    """
    working_dir = Path(working_dir)
    solver_dir = run_layout.raw_dir(run_layout.run_of_results(working_dir))
    solver_dir.mkdir(parents=True, exist_ok=True)

    ccx = check_solver_available(model.ccx_path)

    # WINDOWS-UNTESTED [W-029]: pygccx (third-party) writes the .inp with open(filename, 'w') and reads the .frd with open(filename), both without encoding=, so on Windows they use the platform default text encoding and text-mode newline translation: verified headless on Windows Server 2025 and 2022 (T10, run 6): every line of the .inp is written CRLF and the content is ASCII, the Windows CalculiX build solves it, this pipeline parses the .frd, the .inp of the Mac's mesh has exactly the Mac's size (985327 bytes) after CRLF is converted to LF, and the results equal the Mac's; a non-ASCII folder name worked too (T13, run 8); non-ASCII text inside a material display name is untested (project and run names are limited to ASCII by the name rules) | RISK: MEDIUM | VERIFY: put a non-ASCII character in a material display name (core/materials/library) and see whether the run still finishes
    model.write_ccx_input_file()
    inp_path = run_layout.inp_file(working_dir, jobname)
    if not inp_path.is_file():
        raise PipelineError(f"pygccx did not produce an input file at {inp_path}")
    log.info("CalculiX input written: %s (%d lines)",
             inp_path, len(inp_path.read_text(encoding="utf-8").splitlines()))

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(num_threads)

    # Set explicitly rather than inherited. The equation solver is the layer
    # with the known race, so the pipeline controls it on every solve instead
    # of trusting that the right value happens to be exported in this shell.
    # WINDOWS-UNTESTED [W-019]: the threaded equation-solver race (wrong answer, exit 0, no warning) is avoided by CCX_NPROC_EQUATION_SOLVER=1: measured on macOS arm64 (Homebrew CalculiX 2.23, SPOOLES solver) and on Windows with Guido Dhondt's CalculiX 2.23 build, which solves with PaStiX (T11, run 6, both Windows versions): with the pin the sweep at 1, 2, 4 and 8 threads reproduced exactly (6 trials each) and with the pin removed the same model at 4 threads was NON-DETERMINISTIC (recorded, not asserted); the pipeline pins the variable on every solve; other Windows builds and other or larger models are untested | RISK: HIGH | VERIFY: on any other Windows CalculiX build, or for a larger model, run python -m tools.check_solver_determinism <project_dir> <run_name> --sweep; results must reproduce exactly (tolerance 1e-12) at every thread count the pipeline uses
    # G5.2.2.f (plan D5): a buckling solve is pinned to ONE equation-solver thread whatever
    # CCX_EQUATION_SOLVER_THREADS says; an ignored override is said once in the pipeline log (a
    # warning, so it reaches the WARNINGS of run_summary.txt). Static and modal solves unchanged.
    equation_threads = 1 if buckle_step else cfg.CCX_EQUATION_SOLVER_THREADS
    if buckle_step and cfg.CCX_EQUATION_SOLVER_THREADS != 1:
        log.warning(
            "CCX_EQUATION_SOLVER_THREADS=%s is ignored for this buckling solve: a *BUCKLE step is "
            "solved with 1 equation-solver thread (CCX_NPROC_EQUATION_SOLVER=1), since a threaded "
            "equation solver can give wrong buckling factors with exit status 0.",
            cfg.CCX_EQUATION_SOLVER_THREADS)
    env["CCX_NPROC_EQUATION_SOLVER"] = str(equation_threads)

    solver_log = run_layout.solver_log_file(working_dir, jobname)
    # Read this same run's own previous solve time BEFORE the write below
    # overwrites the same log path - reading after would read back the
    # current solve's own not-yet-known duration instead of the previous one.
    # A time handed in by the caller wins: run.py removes the earlier log at the run start.
    if previous_elapsed_s is not None and previous_elapsed_s > 0:
        reference_seconds = float(previous_elapsed_s)
    else:
        reference_seconds = _read_previous_elapsed(solver_log)

    log.info(
        "Running CalculiX: %d assembly thread(s), %d equation-solver thread(s)",
        num_threads, equation_threads,
    )
    completed = _run_with_elapsed_indicator(
        [ccx, "-i", jobname],
        cwd=str(solver_dir),
        env=env,
        reference_seconds=reference_seconds,
        working_dir=working_dir,
        mesh_path=run_layout.mesh_file(run_layout.run_of_results(working_dir)),
        quiet=quiet,
        time_limit_s=time_limit_s,
        memory_limit_bytes=memory_limit_bytes,
    )

    figure_text = MEMORY_FIGURE_TEXT[completed.memory_figure]
    solver_log.write_text(
        f"command: {ccx} -i {jobname}\n"
        f"cwd: {solver_dir}\n"
        f"exit status: {completed.returncode}\n"
        f"elapsed seconds: {completed.total_elapsed:.3f}\n"
        f"peak memory MB: {'unavailable' if completed.peak_memory_bytes is None else format(completed.peak_memory_bytes / 1024 ** 2, '.0f')}\n"
        f"memory figure: {figure_text}\n"
        f"memory passes: {completed.ps_only_passes} compared ps alone (footprint unreadable), "
        f"{completed.no_figure_passes} with no figure\n"
        f"OMP_NUM_THREADS: {num_threads}\n"
        f"CCX_NPROC_EQUATION_SOLVER: {equation_threads}\n"
        f"{'=' * 70}\nSTDOUT\n{'=' * 70}\n{completed.stdout}\n"
        f"{'=' * 70}\nSTDERR\n{'=' * 70}\n{completed.stderr}\n",
        encoding="utf-8",
    )
    log.info("Solver log written: %s", solver_log)

    # The raw solver output is always captured above in its own dedicated
    # *_solver.log file. It is ALSO routed through the pipeline's own
    # per-run log here (at INFO, so it lands in the log file always, and on
    # the console only in verbose mode) so a single log file - the one
    # run.py opens for this run - carries the complete picture without
    # requiring someone to go find the separate solver log too.
    log.info("CalculiX raw output:\n%s\nSTDOUT:\n%s\nSTDERR:\n%s",
             "=" * 70, completed.stdout, completed.stderr)

    if completed.stopped_reason is not None:
        from core.resource_policy import ResourceStop, stop_message
        if completed.stopped_reason == "time_limit":
            raise ResourceStop(
                stop_message(
                    f"TIME LIMIT EXCEEDED: the solver was stopped. The run is INCOMPLETE "
                    f"and its results must not be used. See {solver_log}.",
                    f"{completed.total_elapsed:.0f} s elapsed",
                    f"{time_limit_s:.0f} s time limit (provisional)",
                    ["the time limit is fixed in the pipeline (provisional); no setting or "
                     "flag of `fea run` raises it",
                     "mesh coarser (`fea mesh --size <larger>`) or solve a smaller model, "
                     "then run again"]),
                reason="time_limit",
            )
        raise ResourceStop(
            stop_message(
                f"MEMORY BUDGET EXCEEDED: the solver was stopped. The run is INCOMPLETE. "
                f"See {solver_log}.",
                f"{(completed.peak_memory_bytes or 0) / 1024 ** 3:.2f} GiB, {figure_text}",
                f"{(memory_limit_bytes or 0) / 1024 ** 3:.2f} GiB solver budget",
                ["use a machine with more RAM (the budget fraction is fixed in the pipeline; "
                 "no setting or flag of `fea run` changes it)",
                 "mesh coarser (`fea mesh --size <larger>`), then run again"]),
            reason="memory_exceeded",
        )

    combined = f"{completed.stdout}\n{completed.stderr}"

    # WINDOWS-UNTESTED [W-009]: a negative return code means a POSIX signal (out-of-memory heuristic); on Windows that branch can never run, and the status of a solver ended from outside is 1: verified headless on Windows Server 2025 and 2022 with the real CalculiX 2.23 (T17, runs 10 and 11): taskkill /F in the middle of a solve gave exit status 1, the pipeline stopped with exit 1, showed no results, and since Prompt 21 says in words that the solver 'was stopped before it finished (exit status 1)' with the likely causes and the status 201 that CalculiX's own errors return (T09); the message function is also checked for every platform (T19); which status a solver that runs out of memory on Windows returns is not known | RISK: MEDIUM | VERIFY: end ccx_static.exe in Task Manager during a long solve on a real machine and read the message (checklist item D13); find out which status an out-of-memory solver returns on Windows
    if completed.returncode < 0:
        # A negative status means the operating system killed the process. On a
        # large model that is almost always memory exhaustion, and reporting it
        # as a solver error sends people looking in the wrong place.
        raise PipelineError(
            f"CalculiX was killed by the operating system (signal "
            f"{-completed.returncode}), rather than failing on its own.\n"
            f"On a large model this is almost always running out of memory.\n"
            f"\n"
            f"Reduce the mesh density - a larger element size in the run "
            f"configuration - or solve on a machine with more memory. The model "
            f"that was attempted is described at the top of {solver_log}."
        )

    stopped = _external_stop_message(completed.returncode, sys.platform, solver_log)
    if stopped is not None:
        raise PipelineError(stopped)

    if completed.returncode != 0:
        raise PipelineError(
            f"CalculiX exited with status {completed.returncode}. "
            f"See {solver_log} for the full output.\n"
            f"Last lines:\n" + "\n".join(combined.strip().splitlines()[-15:])
        )

    for marker in _ERROR_MARKERS:
        if marker.lower() in combined.lower():
            raise PipelineError(
                f"CalculiX reported '{marker}' despite exiting cleanly. This is a "
                f"failed solve, not a warning. See {solver_log}.\n"
                f"Relevant lines:\n"
                + "\n".join(
                    line for line in combined.splitlines() if marker.lower() in line.lower()
                )[:2000]
            )

    lines = combined.splitlines()
    warnings = []
    for index, line in enumerate(lines):
        if not any(m.lower() in line.lower() for m in _WARNING_MARKERS):
            continue
        # A CalculiX warning header is followed by its explanatory lines, so
        # check the block rather than the header alone.
        block = " ".join(lines[index:index + 6]).lower()
        if any(benign.lower() in block for benign in _BENIGN_WARNINGS):
            log.debug("Suppressed known-benign solver warning: %s", line.strip())
            continue
        warnings.append(line)

    if warnings:
        # A short notice always reaches the console via plain print(), not
        # through logging - console output is kept to just the progress
        # ticker and final banners/summary by default, but a genuine
        # solver warning is worth a one-line heads-up even so. The full
        # warning text is always written to the log file, and reaches the
        # console too only in verbose mode.
        print(
            f"  NOTE: CalculiX emitted {len(warnings)} warning(s) not on the "
            f"known-benign list - see the run's log file for details."
        )
        log.info(
            "CalculiX emitted %d warning(s) that are not on the known-benign list. "
            "Read them before trusting this result:", len(warnings),
        )
        for line in warnings[:20]:
            log.info("  %s", line.strip())

    frd_path = run_layout.frd_file(working_dir, jobname)
    if not frd_path.is_file() or frd_path.stat().st_size == 0:
        raise PipelineError(
            f"CalculiX exited cleanly but produced no usable result file at {frd_path}. "
            f"See {solver_log}."
        )

    if frequency_step:
        # A modal run (G5.1.2.e): the .sta gate below reads increment rows up to the step time of a
        # static step, which a frequency step does not have. Its completion rule (the .dat holds no
        # *ERROR line and postprocessing.modal_results.read_modal_result reads the .dat and the .frd
        # without error) is applied by run.py right after this returns; this module imports nothing
        # of postprocessing.
        log.info("Solve ended (frequency step). Results: %s (%.1f kB); the completion check of a "
                 "frequency step follows", frd_path, frd_path.stat().st_size / 1024)
        return frd_path

    if buckle_step:
        # A buckling run (G5.2.2.f): as for a frequency step, the .sta gate below (increment rows up
        # to the step time of a static step) is not applied. The completion rule of a buckling step
        # (the .dat holds no *ERROR line; postprocessing.modal_results.read_buckling_result reads the
        # .dat and the .frd without error; the stored files read back equal) is applied by run.py
        # right after this returns.
        log.info("Solve ended (buckling step). Results: %s (%.1f kB); the completion check of a "
                 "buckling step follows", frd_path, frd_path.stat().st_size / 1024)
        return frd_path

    # Completion gate, applied to EVERY static run, linear included. CalculiX can
    # exit status 0 with no *ERROR text and still have written an .frd whose
    # step never reached its full time period (e.g. it kept subdividing
    # increments, ran into its increment budget, and gave up without a
    # fatal error). Nothing above this point would have caught that - a
    # clean exit code and a non-empty .frd are necessary, not sufficient.
    # WINDOWS-UNTESTED [W-030]: .sta/.cvg column layout and ccx2paraview file naming
    # assumed identical on the Windows CalculiX build | RISK: LOW | VERIFY: run the
    # large-deflection benchmark on Windows and compare .sta rows and vtu names
    from solving.solve_status import parse_sta

    sta_path = run_layout.sta_file(working_dir, jobname)
    sta_rows = parse_sta(sta_path) if sta_path.is_file() else []
    if not sta_rows:
        raise PipelineError(
            f"CalculiX exited cleanly and wrote a result file, but its .sta file "
            f"({sta_path}) is missing or has no completed increments. 0% of the "
            f"load was applied. The results are partial and must not be used. "
            f"See {solver_log}."
        )
    final_fraction = sta_rows[-1]["tot_time"] / cfg.STEP_TIME_PERIOD
    if sta_rows[-1]["tot_time"] < cfg.STEP_TIME_PERIOD - 1e-6:
        raise PipelineError(
            f"CalculiX exited cleanly, but the step only reached "
            f"{final_fraction:.1%} of its full time period ({sta_path}). "
            f"The results are partial and must not be used. See {solver_log}."
        )

    log.info("Solve complete. Results: %s (%.1f kB)", frd_path, frd_path.stat().st_size / 1024)
    return frd_path
