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

import os
import shutil
import subprocess
import sys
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
# WINDOWS-UNTESTED [W-003]: the three guessed folders (C:\Program Files\gmsh\gmsh.exe, C:\Program Files\gmsh\bin\gmsh.exe and C:\gmsh\gmsh.exe) are places where the official Gmsh Windows download ends up; a real Windows run showed it does not: the official zip has no install location, it unpacks to a folder named gmsh-<version>-Windows64 holding gmsh.exe, and none of the three guesses matched, so today only the GMSH_APP override finds it | RISK: MEDIUM | VERIFY: after the search is extended to look on PATH as well (and GMSH_APP is kept), unpack the official zip, put its folder on PATH or set GMSH_APP, and confirm find_native_gmsh() finds gmsh.exe without any guessed folder
WINDOWS_APP_PATHS = [
    r"C:\Program Files\gmsh\gmsh.exe",
    r"C:\Program Files\gmsh\bin\gmsh.exe",
    r"C:\gmsh\gmsh.exe",
]


def _is_native_executable(path: Path) -> bool:
    """True if the file is a compiled binary rather than a script."""
    try:
        with open(path, "rb") as handle:
            magic = handle.read(2)
    except OSError:
        return False
    return magic != b"#!"


# WINDOWS-UNTESTED [W-004]: the .exe plus MZ header rule accepts the official gmsh.exe and rejects everything pip installs for gmsh inside a virtual environment; verified on Windows Server 2025 (the official gmsh.exe was accepted and ran headless; pip installed only a text script and a .bat, both rejected) but with the setup-python install, not a venv, and with one pip gmsh version | RISK: MEDIUM | VERIFY: repeat inside a venv created with python -m venv (the second CI run does this) and on windows-2022, and confirm the venv Scripts folder holds no file that the rule accepts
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

    # WINDOWS-UNTESTED [W-005]: find_native_gmsh on Windows returns the GMSH_APP override and the native Gmsh window then opens for tagging and viewing; only the return value was verified on Windows (a native-looking file now, and the official gmsh.exe in the second CI run), and with GMSH_APP unset it returned None without crashing | RISK: MEDIUM | VERIFY: on a real Windows desktop set GMSH_APP to the official gmsh.exe, choose a tagging or viewing action in fea and confirm the Gmsh window opens with the part, and confirm a missing or wrong GMSH_APP gives a clear PipelineError
    if sys.platform == "win32":
        for location in WINDOWS_APP_PATHS:
            candidate = Path(location)
            if candidate.is_file():
                log.info("Found native Gmsh application: %s", candidate)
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


def launch(executable: Path, geo_path: Path) -> int:
    """
    Open a .geo script in the native Gmsh application and wait for it to close.

    Args:
        executable: Path returned by `find_native_gmsh`.
        geo_path: Script to open.

    Returns:
        The application's exit status.
    """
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
    process = subprocess.Popen([str(executable), str(geo_path)])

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

    if returncode != 0:
        log.warning(
            "Gmsh exited with status %d. If no window appeared, check that the "
            "application opens on its own by double-clicking it in Applications.",
            returncode,
        )
    return returncode


def launch_background(executable: Path, geo_path: Path) -> subprocess.Popen:
    """
    Open a .geo script in the native Gmsh application WITHOUT waiting for it
    to close, and bring it to the front.

    Unlike launch(), which blocks the calling process until the window is
    closed, this returns as soon as the application has started, so the
    caller can carry on with something else - a terminal Q&A session, for
    instance - while the viewer stays open alongside it as a passive visual
    reference.

    The launched process is deliberately not tracked or terminated by this
    pipeline. Closing it is left entirely to the person, exactly as it
    already is for the blocking viewer - the only difference here is that
    nothing waits for that to happen before continuing.

    Args:
        executable: Path returned by `find_native_gmsh`.
        geo_path: Script to open.

    Returns:
        The Popen handle for the launched process. The caller is not
        expected to do anything with it.
    """
    import sys
    import time

    log.info("Opening %s in %s (background)", Path(geo_path).name, Path(executable).name)

    process = subprocess.Popen(
        [str(executable), str(geo_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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
