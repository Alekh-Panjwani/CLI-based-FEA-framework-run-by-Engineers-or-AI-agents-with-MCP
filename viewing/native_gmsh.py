"""
Native Gmsh application discovery.

WHY THIS EXISTS
---------------
The `gmsh` Python package does not ship a native application. On macOS the
`gmsh` entry that appears on PATH inside a virtual environment is a Python
shim - a short script that calls `gmsh.initialize(sys.argv, run=True)` - so it
runs as a Python process, not as a macOS application bundle. A process without
a bundle gets no Dock entry, is not raised to the front, and on some systems
never presents a window at all.

The remedy is the official Gmsh application from gmsh.info, which is a proper
signed bundle that macOS treats as a real application. This module finds it if
present and falls back cleanly to the in-process GUI if not, so nothing breaks
on machines where the in-process path works.

DETECTING THE SHIM
------------------
`shutil.which("gmsh")` cannot be trusted on its own, because it will happily
return the Python shim. A native executable begins with a binary magic number;
a shim is text starting with `#!`. Reading the first two bytes tells them
apart reliably and costs nothing.

CONFIRMED ROOT CAUSE (investigation pass, dual-support arc item 3/4): the
shim is not an impostor or an unrelated tool - it is a literal file the
`gmsh` PyPI package itself bundles (confirmed via the wheel's own RECORD;
its entry_points list is empty, so this is not setuptools console_scripts
machinery). pip drops this same file into `<venv>/bin/gmsh` on macOS and
`<venv>\\Scripts\\gmsh` on Windows for every installation, on every OS -
the collision risk itself is not platform-specific. What IS platform-
specific is only the detection mechanism below: macOS can check for a
`.app` bundle at a small number of conventional locations, because macOS
app installation itself is conventional (drag into /Applications). Windows
Gmsh has no equivalent convention - the official distribution is a
standalone .zip a user extracts wherever they choose, not an installer -
so WINDOWS_APP_PATHS below is a best-effort list of common locations, not
a reliable enumeration the way MACOS_APP_PATHS is.

WINDOWS DUAL-SUPPORT WORK - the Windows branch below (WINDOWS_APP_PATHS,
_is_native_windows_executable, and find_native_gmsh's win32 branch) is
WRITTEN TO SPEC, NOT TESTED - no Windows machine has been available to
verify it. See 05_ENVIRONMENT_AND_QUIRKS.txt.
"""

import contextlib
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MACOS_APP_PATHS = [
    "/Applications/Gmsh.app/Contents/MacOS/gmsh",
    str(Path.home() / "Applications/Gmsh.app/Contents/MacOS/gmsh"),
]

# Best-effort common locations only - unlike MACOS_APP_PATHS, this is NOT a
# reliable enumeration. Gmsh's official Windows distribution is a standalone
# .zip (gmsh-<version>-Windows64.zip from gmsh.info) that a user extracts
# wherever they choose; there is no installer and no single conventional
# install location the way macOS has /Applications. These are plausible
# guesses at common choices, not a confirmed convention - the GMSH_APP
# override is the more reliable path on Windows specifically, precisely
# because this list cannot be trusted the way its macOS counterpart can.
# WINDOWS-UNTESTED [W-003]: the three guessed folders (C:\Program Files\gmsh\gmsh.exe, C:\Program Files\gmsh\bin\gmsh.exe and C:\gmsh\gmsh.exe) are places where the official Gmsh Windows download ends up; a real Windows run showed it does not: the official zip has no install location, it unpacks to a folder named gmsh-<version>-Windows64 holding gmsh.exe, and none of the three guesses matched, so before Prompt 17 only the GMSH_APP override found it; find_native_gmsh now also searches every folder on PATH for a gmsh.exe that passes the native check (it used shutil.which, which stops at the first match for the bare name gmsh, possibly the pip launcher): verified headless on Windows Server 2025 and 2022 (T14, run 7): with GMSH_APP unset the official gmsh.exe 4.15.2 was found from its own folder on PATH behind a folder holding pip-style launcher files, and so was a fake gmsh.exe; the Gmsh window opening from that path is W-005's check | RISK: MEDIUM | VERIFY: on a real Windows desktop put the folder of the unpacked official zip on PATH (GMSH_APP unset), choose a tagging action in fea and confirm the Gmsh window opens
WINDOWS_APP_PATHS = [
    r"C:\Program Files\gmsh\gmsh.exe",
    r"C:\Program Files\gmsh\bin\gmsh.exe",
    r"C:\gmsh\gmsh.exe",
]


# The one kind of line hidden from the terminal while a Gmsh window is open: Gmsh's own graphics
# layer on macOS prints "FALLBACK (log once): Fallback to SW vertex ..." lines that mean nothing
# to the person. Exactly those lines are dropped; every other line (a real Gmsh error or
# warning) is passed through unchanged. The pattern is anchored so that no error line that
# merely mentions a fallback can match.
_GRAPHICS_NOISE = re.compile(rb"^\s*FALLBACK \(log once\): Fallback to SW")


def is_graphics_noise(line: bytes | str) -> bool:
    """Whether one output line is the graphics-layer FALLBACK noise (and nothing else)."""
    if isinstance(line, str):
        line = line.encode("utf-8", "replace")
    return _GRAPHICS_NOISE.match(line) is not None


def _pump_filtered(read_line, write) -> None:
    """Copy lines from read_line() to write(), dropping the graphics noise, until end of input."""
    while True:
        line = read_line()
        if not line:
            return
        if is_graphics_noise(line):
            log.debug("Hidden Gmsh graphics message: %s", line.strip())
            continue
        write(line)


@contextlib.contextmanager
def hide_graphics_noise():
    """
    Drop the FALLBACK lines of Gmsh's graphics layer from this process's own stdout and stderr
    while the in-process Gmsh window is open (gmsh.fltk.run()); all other output is forwarded
    to the original streams unchanged. Works on the file descriptors, because the lines are
    written by the C++ library and not through Python's sys.stdout. If the descriptors cannot be
    redirected, nothing is hidden and nothing is lost.

    WINDOWS-UNTESTED [W-041]: os.dup, os.dup2 and os.pipe on descriptors 1 and 2 are assumed to behave as on macOS, and the Windows Gmsh build may print no such lines at all | RISK: LOW | VERIFY: on Windows open the in-process viewer (no native Gmsh), confirm the window opens, ordinary output still appears and the terminal is usable afterwards
    """
    saved: list[tuple[int, int, threading.Thread]] = []
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd in (1, 2):
            keep = os.dup(fd)
            read_end, write_end = os.pipe()
            os.dup2(write_end, fd)
            os.close(write_end)
            reader = os.fdopen(read_end, "rb", buffering=0)
            thread = threading.Thread(
                target=_pump_filtered,
                args=(reader.readline, lambda line, keep=keep: os.write(keep, line)),
                daemon=True,
            )
            thread.start()
            saved.append((fd, keep, thread))
    except OSError as exc:
        log.debug("Could not redirect output to hide the graphics messages: %s", exc)
    try:
        yield
    finally:
        for fd, keep, thread in saved:
            os.dup2(keep, fd)          # closes the pipe's write end: the reader sees end of input
        for _fd, keep, thread in saved:
            thread.join(timeout=2.0)
            os.close(keep)


def _is_native_executable(path: Path) -> bool:
    """True if the file is a compiled binary rather than a script."""
    try:
        with open(path, "rb") as handle:
            magic = handle.read(2)
    except OSError:
        return False
    return magic != b"#!"


# WINDOWS-VERIFIED [W-004] 2026-09-30
def _is_native_windows_executable(path: Path) -> bool:
    """
    True if the file is a real Windows gmsh.exe rather than the pip-bundled
    launcher script.

    Belt-and-suspenders, per Alekh's own direct instruction: a candidate
    only counts as the real native executable if BOTH its filename ends in
    .exe AND its first two bytes are b"MZ" (the standard Windows PE
    executable signature). Either check alone would be weaker - a renamed
    file could pass an extension-only check, and the shim script itself has
    no reason it could not theoretically be given a .exe name by a user's
    own mistake, so the magic-bytes check stays load-bearing even when the
    extension looks right. The pip-bundled shim fails both: no .exe
    extension, and its first two bytes are b"#!", matching
    _is_native_executable's own existing macOS check exactly.
    """
    if path.suffix.lower() != ".exe":
        return False
    try:
        with open(path, "rb") as handle:
            magic = handle.read(2)
    except OSError:
        return False
    return magic == b"MZ"


def _find_windows_gmsh_on_path(path_value: str | None = None) -> Path | None:
    """
    Search EVERY folder of a PATH string for a native Windows gmsh.exe.

    shutil.which("gmsh") stops at the first match for the bare name, which
    can be the pip-installed launcher (gmsh.bat or a text script) in a
    virtual environment's Scripts folder; that match is then rejected and a
    real gmsh.exe further along PATH would never be looked at. This looks
    for the file gmsh.exe itself in each folder and applies the same
    .exe-plus-MZ check, so a launcher script can never be returned.

    Args:
        path_value: A PATH-style string; defaults to the PATH environment
            variable. Taking it as an argument lets the tests run on any OS.

    Returns:
        The first gmsh.exe that passes the native check, or None.
    """
    if path_value is None:
        path_value = os.environ.get("PATH", "")
    for folder in path_value.split(os.pathsep):
        folder = folder.strip().strip('"')
        if not folder:
            continue
        candidate = Path(folder) / "gmsh.exe"
        if candidate.is_file() and _is_native_windows_executable(candidate):
            return candidate
    return None


def find_native_gmsh() -> Path | None:
    """
    Locate a native Gmsh executable, if one is installed.

    Resolution order, per platform (sys.platform):
        macOS (darwin):
            1. The GMSH_APP environment variable, if set.
            2. The standard macOS application bundle locations.
            3. A `gmsh` on PATH, provided it is a real binary and not a shim.
        Windows (win32):
            1. The GMSH_APP environment variable, if set.
            2. WINDOWS_APP_PATHS' best-effort common locations.
            3. A `gmsh` on PATH, provided it passes the combined
               magic-bytes-and-.exe-extension check.
        Any other platform: falls through to the PATH-only check, same as
        macOS's own third tier, since there is no known bundle convention
        to check first.

    Returns:
        Path to the executable, or None if only the Python shim is available.
    """
    override = os.environ.get("GMSH_APP")
    if override:
        candidate = Path(override)
        if candidate.is_file():
            log.info("Using Gmsh from GMSH_APP: %s", candidate)
            return candidate
        raise PipelineError(
            f"GMSH_APP is set to {override}, but no file exists there."
        )

    # WINDOWS-UNTESTED [W-005]: the native Gmsh window opens on Windows for tagging and viewing when GMSH_APP points at the official gmsh.exe; find_native_gmsh returning the override (a native-looking file and the official gmsh.exe), returning None when nothing is found, and raising a clear PipelineError for a missing GMSH_APP file were all verified headless on Windows Server 2025 and Windows Server 2022 | RISK: MEDIUM | VERIFY: on a real Windows desktop set GMSH_APP to the official gmsh.exe, choose a tagging or viewing action in fea and confirm the Gmsh window opens with the part
    if sys.platform == "win32":
        for location in WINDOWS_APP_PATHS:
            candidate = Path(location)
            if candidate.is_file():
                log.info("Found native Gmsh application: %s", candidate)
                return candidate

        candidate = _find_windows_gmsh_on_path()
        if candidate is not None:
            log.info("Found native Gmsh on PATH: %s", candidate)
            return candidate

        on_path = shutil.which("gmsh")
        if on_path:
            candidate = Path(on_path)
            if _is_native_windows_executable(candidate):
                log.info("Found native Gmsh on PATH: %s", candidate)
                return candidate
            log.info(
                "The 'gmsh' on PATH (%s) is a Python shim, not a native "
                "application. Ignoring it.", candidate,
            )
        return None

    for location in MACOS_APP_PATHS:
        candidate = Path(location)
        if candidate.is_file():
            log.info("Found native Gmsh application: %s", candidate)
            return candidate

    on_path = shutil.which("gmsh")
    if on_path:
        candidate = Path(on_path)
        if _is_native_executable(candidate):
            log.info("Found native Gmsh on PATH: %s", candidate)
            return candidate
        log.info(
            "The 'gmsh' on PATH (%s) is a Python shim, not a native application. "
            "Ignoring it.", candidate,
        )

    return None


NO_GUI_ENV = "FEA_NO_GUI"

#: Value launch() returns when FEA_NO_GUI skipped the launch (no process ran). No caller reads it.
LAUNCH_SKIPPED = -1


def gui_disabled() -> bool:
    """True when FEA_NO_GUI is set and non-empty: no Gmsh window may be opened.
    Read inline from the environment (no import from cli: cycle risk)."""
    return bool(os.environ.get(NO_GUI_ENV))


def skip_message(what: str) -> str:
    """The one plain line printed when a window is skipped because of FEA_NO_GUI."""
    return (
        f"  {NO_GUI_ENV} is set, so {what} was not opened. "
        f"Unset {NO_GUI_ENV} to open Gmsh windows."
    )


def window_refusal(what: str) -> str:
    """Plain text for a window that was refused because FEA_NO_GUI is set (ParaView, PyVista,
    browser). One wording source for those sites; Gmsh keeps skip_message."""
    return f"{what} was not opened: {NO_GUI_ENV} is set."


def launch(executable: Path, geo_path: Path) -> int:
    """
    Open a .geo script in the native Gmsh application and wait for it to close.

    Args:
        executable: Path returned by `find_native_gmsh`.
        geo_path: Script to open.

    Returns:
        The application's exit status, or LAUNCH_SKIPPED when FEA_NO_GUI is
        set (nothing was started).
    """
    if gui_disabled():
        print(skip_message(f"the Gmsh window for {Path(geo_path).name}"))
        return LAUNCH_SKIPPED

    import sys
    import time

    log.info("Opening %s in %s", Path(geo_path).name, Path(executable).name)
    print("\nClose the Gmsh window to return to the terminal.\n")

    # Started via Popen rather than subprocess.run() so the application can
    # be raised to the front (below) while it is still open, rather than
    # only after it has already closed - by which point raising it would do
    # nothing. Waiting for it to finish afterwards makes this behave exactly
    # like subprocess.run() did before from the caller's point of view: this
    # function still blocks until the window is closed.
    # stdout and stderr are read through pipes so that the graphics-layer FALLBACK lines can be
    # dropped; every other line is forwarded to the terminal as it arrives (a real Gmsh error
    # is never hidden). Which of the two streams carries those lines was not reproducible on
    # the build machine, so both are filtered.
    process = subprocess.Popen(
        [str(executable), str(geo_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    forwarders = [
        threading.Thread(
            target=_pump_filtered,
            args=(lambda pipe=pipe: pipe.readline().encode("utf-8", "replace"),
                  lambda line, target=target: (target.write(line.decode("utf-8", "replace")),
                                               target.flush())),
            daemon=True,
        )
        for pipe, target in ((process.stdout, sys.stdout), (process.stderr, sys.stderr))
    ]
    for forwarder in forwarders:
        forwarder.start()

    # Give the application a moment to register as a running process before
    # asking the OS to raise it. `open -a` targets an application that is
    # already starting or running; asking before that registration has
    # happened can silently miss.
    time.sleep(0.5)

    if sys.platform == "darwin":
        # `open -a <name>` is a normal, OS-level request to bring an
        # application's own windows to the front - the same effect as
        # clicking its Dock icon. It does not send a synthetic click or
        # keystroke and does not guess at window coordinates.
        #
        # This addresses the same reported behaviour as launch_background()'s
        # equivalent step: the native Gmsh app opens correctly but stays
        # behind other windows rather than coming to the front the way the
        # PyVista results window does. Originally fixed only for the
        # non-blocking setup path; applied here too so every Gmsh view -
        # geometry, tags, mesh - comes to the front the same way.
        # WINDOWS-UNTESTED [W-021]: bringing the Gmsh window to the front uses macOS open -a; there is no Windows equivalent, so a window may open behind the terminal | RISK: LOW | VERIFY: on Windows, launch a viewer from the menu and note whether the window appears in front; add a Windows mechanism if it does not
        app_name = _macos_app_name(executable)
        if app_name:
            subprocess.run(
                ["open", "-a", app_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            log.debug(
                "Could not derive a macOS application name from %s; "
                "skipping the focus-raise step.", executable,
            )

    returncode = process.wait()
    for forwarder in forwarders:
        forwarder.join(timeout=2.0)

    if returncode != 0:
        log.warning(
            "Gmsh exited with status %d. If no window appeared, check that the "
            "application opens on its own by double-clicking it in Applications.",
            returncode,
        )
    return returncode


def launch_background(executable: Path, geo_path: Path) -> subprocess.Popen | None:
    """
    Open a .geo script in the native Gmsh application WITHOUT waiting for it
    to close, and bring it to the front.

    Unlike launch(), which blocks the calling process until the window is
    closed, this returns as soon as the application has started, so the
    caller can carry on with something else - a terminal Q&A session, for
    instance - while the viewer stays open alongside it as a passive visual
    reference.

    This function itself never terminates the process. The caller that wants
    the window closed when its own work ends (the guided run setup) keeps the
    returned handle and passes it to close_launched(); a caller that ignores
    the handle leaves closing to the person, as for the blocking viewer.

    Args:
        executable: Path returned by `find_native_gmsh`.
        geo_path: Script to open.

    Returns:
        The Popen handle for the process THIS call started (and only that
        one), for close_launched(). None when FEA_NO_GUI is set (nothing
        was started).
    """
    if gui_disabled():
        print(skip_message(f"the Gmsh window for {Path(geo_path).name}"))
        return None

    import sys
    import time

    log.info("Opening %s in %s (background)", Path(geo_path).name, Path(executable).name)

    popen_kwargs: dict = {}
    if sys.platform == "win32":
        # WINDOWS-UNTESTED [W-047]: CREATE_NEW_PROCESS_GROUP (0x200, spelled out because subprocess.CREATE_NEW_PROCESS_GROUP exists only on Windows) keeps a Ctrl+C typed in the menu console from also reaching the Gmsh window, as for ParaView (W-041); the kwarg is passed on win32 only because a nonzero creationflags raises ValueError on POSIX | RISK: LOW | VERIFY: on a real Windows machine open the Gmsh viewer from the guided run setup, press Ctrl+C in the console while it is open and confirm Gmsh stays open and the menu reacts as before
        popen_kwargs["creationflags"] = 0x00000200
    process = subprocess.Popen(
        [str(executable), str(geo_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **popen_kwargs,
    )

    # Give the application a moment to register as a running process before
    # asking the OS to raise it. `open -a` targets an application that is
    # already starting or running; asking before that registration has
    # happened can silently miss.
    time.sleep(0.5)

    if sys.platform == "darwin":
        # `open -a <name>` is a normal, OS-level request to bring an
        # application's own windows to the front - the same effect as
        # clicking its Dock icon. It does not send a synthetic click or
        # keystroke and does not guess at window coordinates, so it does
        # not fall under the standing constraint against synthetic input
        # events: it asks macOS to raise a named application, not any
        # particular window whose focus cannot be verified.
        #
        # This addresses a specific reported behaviour: the native Gmsh
        # app opens correctly but stays behind other windows rather than
        # coming to the front the way the PyVista results window does.
        # WINDOWS-UNTESTED [W-021]: bringing the Gmsh window to the front uses macOS open -a; there is no Windows equivalent, so a window may open behind the terminal | RISK: LOW | VERIFY: on Windows, launch a viewer from the menu and note whether the window appears in front; add a Windows mechanism if it does not
        app_name = _macos_app_name(executable)
        if app_name:
            subprocess.run(
                ["open", "-a", app_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            log.debug(
                "Could not derive a macOS application name from %s; "
                "skipping the focus-raise step.", executable,
            )

    return process


def close_launched(process: subprocess.Popen | None, timeout: float = 5.0) -> bool:
    """
    Close a Gmsh process that launch_background() started, and only that one.

    Uses Popen.terminate() (portable: SIGTERM on macOS and Linux,
    TerminateProcess on Windows) and, if the process has not exited after
    `timeout` seconds, Popen.kill(). A process that has already exited (the
    person closed the window first) or a missing handle is not an error.
    A Gmsh window that was open before this program started is a different
    process and is never touched, because only the handle returned by our own
    Popen is used - no process lookup by name.

    Returns:
        True if this call ended a still-running process, else False.
    """
    if process is None or process.poll() is not None:
        return False
    try:
        # WINDOWS-UNTESTED [W-047]: on Windows Popen.terminate() is TerminateProcess, a hard kill with no clean shutdown (unlike SIGTERM), so the Gmsh window is killed outright and the timeout/kill step below is never needed there; the docstring's "portable" is true of the call, not of the effect | RISK: LOW | VERIFY: on a real Windows machine finish the guided run setup with the Gmsh window open and confirm the window closes, close_launched returns True and no gmsh.exe process remains
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    except OSError as exc:  # already gone between the poll and the signal
        log.debug("Could not terminate Gmsh process %s: %s", process.pid, exc)
        return False
    log.info("Closed the Gmsh window opened for this session (pid %s)", process.pid)
    return True


def _macos_app_name(executable: Path) -> str | None:
    """
    Derive the .app bundle name from an executable path inside it.

    A native Gmsh install's executable lives at
    .../Gmsh.app/Contents/MacOS/gmsh, so walking up the path to the
    enclosing *.app directory recovers "Gmsh" - the name `open -a` needs.
    Returns None for a path that is not inside a bundle (e.g. a bare
    `gmsh` resolved from PATH rather than the standard macOS install
    locations), since `open -a` needs an application name, not an
    arbitrary binary path.
    """
    for parent in Path(executable).parents:
        if parent.suffix == ".app":
            return parent.stem
    return None


INSTALL_HINT = """
No native Gmsh application was found, so the viewer is falling back to the
in-process GUI. On macOS that runs as a Python process without an application
bundle, which may not present a window.

If no window appears, install the official Gmsh application:
    1. Open https://gmsh.info in a browser.
    2. Download the current macOS build matching your processor
       (Apple Silicon or Intel).
    3. Open the disk image and drag Gmsh.app into /Applications.
    4. Launch it once from Finder, so macOS records your approval.

The pipeline will find and use it automatically from then on. If it is
installed somewhere unusual, point at it with:
    export GMSH_APP=/path/to/Gmsh.app/Contents/MacOS/gmsh
"""
