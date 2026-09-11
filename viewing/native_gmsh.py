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
"""

import os
import shutil
import subprocess
from pathlib import Path

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MACOS_APP_PATHS = [
    "/Applications/Gmsh.app/Contents/MacOS/gmsh",
    str(Path.home() / "Applications/Gmsh.app/Contents/MacOS/gmsh"),
]


def _is_native_executable(path: Path) -> bool:
    """True if the file is a compiled binary rather than a script."""
    try:
        with open(path, "rb") as handle:
            magic = handle.read(2)
    except OSError:
        return False
    return magic != b"#!"


def find_native_gmsh() -> Path | None:
    """
    Locate a native Gmsh executable, if one is installed.

    Resolution order:
        1. The GMSH_APP environment variable, if set.
        2. The standard macOS application bundle locations.
        3. A `gmsh` on PATH, provided it is a real binary and not a shim.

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
    log.info("Opening %s in %s", Path(geo_path).name, Path(executable).name)
    print("\nClose the Gmsh window to return to the terminal.\n")

    completed = subprocess.run([str(executable), str(geo_path)])

    if completed.returncode != 0:
        log.warning(
            "Gmsh exited with status %d. If no window appeared, check that the "
            "application opens on its own by double-clicking it in Applications.",
            completed.returncode,
        )
    return completed.returncode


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
