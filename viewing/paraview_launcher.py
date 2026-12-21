"""
Launch ParaView with a result file ("Open results in ParaView" / view.py --paraview).

FINDING PARAVIEW, in this order
    1. The environment variable FEA_PARAVIEW_PATH (an application bundle, or an executable).
    2. The "paraview" command on PATH, resolved with os.path.realpath; if the real path lies
       inside a .app bundle, that bundle is used (a normal macOS install puts a symlink on PATH
       that points into the bundle).
    3. macOS: the newest /Applications/ParaView*.app or ~/Applications/ParaView*.app.
       Windows: the newest ParaView*\\bin\\paraview.exe under C:\\Program Files, %ProgramFiles%
       and %LOCALAPPDATA%\\Programs.
       Linux: "paraview" on PATH (step 2 already covers it).

LAUNCHING
    macOS with a bundle: "open -a <bundle> <file>", run with a timeout; macOS also hands the
    file to a ParaView that is already running.
    Windows: Popen with DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, no waiting.
    Linux (and an executable that is not in a bundle on macOS): Popen with start_new_session,
    output to DEVNULL.
    For the Popen cases the code waits about a second and treats an early exit as a failure.
    Nothing here ever waits for ParaView to be closed, so the menu returns at once.

The code can see only whether the launch command reported success, never whether the window
appeared, so the success line says "Sent to ParaView", not "opened".
"""

import ntpath
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from core.logging_setup import get_logger

log = get_logger(__name__)

ENV_VARIABLE = "FEA_PARAVIEW_PATH"
OPEN_TIMEOUT_SECONDS = 20
EARLY_EXIT_WAIT_SECONDS = 1.0

# Windows creation flags (subprocess.DETACHED_PROCESS and CREATE_NEW_PROCESS_GROUP exist only on
# Windows, so the values are spelled out and the module imports everywhere).
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200


class ParaViewNotFound(Exception):
    """ParaView could not be found; the message says where was looked."""


def _version_key(path: Path) -> tuple:
    """Sort key: the numbers in the name, so ParaView-6.1.1 sorts after ParaView-5.12.0."""
    return tuple(int(n) for n in re.findall(r"\d+", path.name)) or (0,)


def _enclosing_bundle(path: Path) -> Path | None:
    for parent in [path, *path.parents]:
        if parent.suffix == ".app":
            return parent
    return None


def _newest(candidates) -> Path | None:
    found = sorted((Path(c) for c in candidates), key=_version_key)
    return found[-1] if found else None


def _windows_roots(environ) -> list[str]:
    """
    The folders searched for ParaView*\\bin\\paraview.exe on Windows, in order, no repeats:
    C:\\Program Files, %ProgramFiles%, %LOCALAPPDATA%\\Programs. A variable that is not set
    or is empty is skipped.
    """
    roots = [r"C:\Program Files"]
    program_files = environ.get("ProgramFiles")
    if program_files:
        roots.append(program_files)
    local = environ.get("LOCALAPPDATA")
    if local:
        roots.append(ntpath.join(local, "Programs"))
    seen: set[str] = set()
    unique = []
    for root in roots:
        key = ntpath.normcase(ntpath.normpath(root))
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def find_paraview(platform: str | None = None, environ=None, which=shutil.which,
                  realpath=os.path.realpath, home: Path | None = None,
                  glob_applications=None, glob_windows=None) -> tuple[Path, str]:
    """
    (path, kind): kind is "bundle" (a macOS .app) or "exe" (an executable to start directly).
    Raises ParaViewNotFound. Every outside dependency is a parameter so the order is testable
    on any machine.
    """
    platform = platform or sys.platform
    environ = os.environ if environ is None else environ
    home = Path.home() if home is None else home
    looked: list[str] = []

    # 1. environment variable
    override = environ.get(ENV_VARIABLE)
    if override:
        candidate = Path(override)
        looked.append(f"{ENV_VARIABLE}={override}")
        if candidate.exists():
            bundle = _enclosing_bundle(candidate) if platform == "darwin" else None
            return (bundle, "bundle") if bundle else (candidate, "exe")
        raise ParaViewNotFound(f"{ENV_VARIABLE} is set to {override}, but nothing exists there.")

    # 2. "paraview" on PATH, resolved to its real file
    on_path = which("paraview")
    looked.append('"paraview" on PATH')
    if on_path:
        real = Path(realpath(on_path))
        bundle = _enclosing_bundle(real) if platform == "darwin" else None
        if bundle is not None:
            return bundle, "bundle"
        return real, "exe"

    # 3. the platform's usual install places
    if platform == "darwin":
        if glob_applications is None:
            def glob_applications():
                return [*Path("/Applications").glob("ParaView*.app"),
                        *(home / "Applications").glob("ParaView*.app")]
        looked.append("/Applications/ParaView*.app and ~/Applications/ParaView*.app")
        newest = _newest(glob_applications())
        if newest is not None:
            return newest, "bundle"
    elif platform == "win32":
        # WINDOWS-UNTESTED [W-045]: ParaView is looked for under C:\Program Files, %ProgramFiles% and %LOCALAPPDATA%\Programs, read from the environment passed in; a missing variable skips that root (inferred, not run) | RISK: LOW | VERIFY: on a real Windows machine with ParaView installed for all users and again for one user only (no FEA_PARAVIEW_PATH, not on PATH), confirm "open in ParaView" finds it, and with none installed that the "Looked at" list names the folders searched
        roots = _windows_roots(environ)
        if glob_windows is None:
            def glob_windows():
                return [found for root in roots
                        for found in Path(root).glob(r"ParaView*\bin\paraview.exe")]
        looked.append("; ".join(ntpath.join(root, r"ParaView*\bin\paraview.exe") for root in roots))
        newest = _newest(glob_windows())
        if newest is not None:
            return newest, "exe"

    raise ParaViewNotFound(
        "ParaView was not found. Looked at: " + "; ".join(looked) + ". "
        f"Install ParaView, or set {ENV_VARIABLE} to the application (or its executable)."
    )


def build_command(path: Path, kind: str, vtu: Path, platform: str | None = None) -> list[str]:
    """The command line that hands `vtu` to ParaView."""
    platform = platform or sys.platform
    if platform == "darwin" and kind == "bundle":
        return ["open", "-a", str(path), str(vtu)]
    return [str(path), str(vtu)]


def launch(vtu: Path, platform: str | None = None, runner=subprocess.run,
           popen=subprocess.Popen, sleep=time.sleep, **find_kwargs) -> tuple[bool, str]:
    """
    Hand `vtu` to ParaView. Returns (ok, message): the message is the line to print. ok is True
    only when the launch command itself reported success. Never raises for a launch problem.
    """
    from viewing import native_gmsh  # the one FEA_NO_GUI predicate (G2.38.2.a)
    if native_gmsh.gui_disabled():
        return False, "  " + native_gmsh.window_refusal("ParaView")
    platform = platform or sys.platform
    vtu = Path(vtu)
    by_hand = f"Open this file in ParaView by hand:\n  {vtu}"
    try:
        path, kind = find_paraview(platform=platform, **find_kwargs)
    except ParaViewNotFound as exc:
        return False, f"  Could not launch ParaView: {exc}\n  {by_hand}"

    command = build_command(path, kind, vtu, platform)
    log.info("Launching ParaView: %s", command)

    try:
        if platform == "darwin" and kind == "bundle":
            # WINDOWS-UNTESTED [W-041]: macOS-only branch (open -a hands the file to a running or a new ParaView); never taken on Windows | RISK: LOW | VERIFY: not applicable on Windows
            done = runner(command, capture_output=True, text=True, timeout=OPEN_TIMEOUT_SECONDS)
            if done.returncode != 0:
                detail = (done.stderr or done.stdout or "").strip() or "no message"
                return False, (f"  Could not launch ParaView: '{' '.join(command)}' returned "
                               f"{done.returncode}: {detail}\n  {by_hand}")
            return True, f"  Sent to ParaView ({path.name})."

        kwargs: dict = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, close_fds=True)
        if platform == "win32":
            # WINDOWS-UNTESTED [W-041]: DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP start paraview.exe as an independent process that outlives the menu and is not tied to its console; the one-second poll treats an early exit as a failure | RISK: MEDIUM | VERIFY: on a real Windows desktop choose "Open results in ParaView", confirm the window appears, the menu returns at once and closing the terminal does not close ParaView
            kwargs["creationflags"] = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
        else:
            # WINDOWS-UNTESTED [W-041]: start_new_session (a POSIX call) is used on Linux and for a non-bundle executable on macOS only; the Windows branch above is the one Windows takes | RISK: LOW | VERIFY: not applicable on Windows
            kwargs["start_new_session"] = True
        process = popen(command, **kwargs)
        sleep(EARLY_EXIT_WAIT_SECONDS)
        code = process.poll()
        if code is not None:
            return False, (f"  Could not launch ParaView: '{' '.join(command)}' exited after "
                           f"less than {EARLY_EXIT_WAIT_SECONDS:g} second(s) with code {code}.\n  {by_hand}")
        return True, f"  Sent to ParaView ({Path(path).name})."
    except subprocess.TimeoutExpired:
        return False, (f"  Could not launch ParaView: '{' '.join(command)}' did not return "
                       f"within {OPEN_TIMEOUT_SECONDS} seconds.\n  {by_hand}")
    except OSError as exc:
        return False, f"  Could not launch ParaView: {exc}\n  {by_hand}"
