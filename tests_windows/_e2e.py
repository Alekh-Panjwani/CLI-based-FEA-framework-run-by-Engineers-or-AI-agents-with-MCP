"""Shared set-up for T10 and T11, the end-to-end tests. Not pipeline code.

make_copy() places a copy of every tracked file (plus the Mac reference fixture) in a folder whose
path contains a space, creates a real virtual environment there and lets it see the packages of
the CI virtual environment through a .pth file (so nothing is installed a second time). The
launcher of that copy (fea.bat through cmd.exe on Windows, `bash fea` elsewhere) can then run
the real pipeline exactly as a person would. Nothing in the repository itself is written to.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT  # noqa: E402

PROJECT = "beam_cantilever"
RUN = "my_first_run"
FIXTURE_DIR = ROOT / "fixtures" / "mac_reference"
_counter = [0]


def ccx_executable() -> tuple:
    """(path, source) of the CalculiX to use; path is "" when none is available."""
    exe = os.environ.get("REAL_CCX_EXE", "").strip()
    source = "REAL_CCX_EXE (workflow download)"
    if not exe and not IS_WINDOWS:
        exe = shutil.which("ccx") or ""
        source = "ccx found on PATH (validation on a non-Windows machine)"
    if exe and Path(exe).is_file():
        return exe, source
    return "", source


def _tracked_files() -> list:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.split("\0") if f]


def make_copy(base: Path) -> tuple:
    """Return (copy_dir, problems). problems is a list of strings; empty means the set-up worked."""
    problems = []
    copy = base / "Path With Space" / "fea copy"
    copy.mkdir(parents=True)
    names = set(_tracked_files())
    if FIXTURE_DIR.is_dir():
        names.update(p.relative_to(ROOT).as_posix() for p in FIXTURE_DIR.iterdir() if p.is_file())
    for rel in sorted(names):
        src = ROOT / rel
        if src.is_file():
            dst = copy / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)  # bytes preserved, so the CRLF of fea.bat is preserved
    made = subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(copy / ".venv")], capture_output=True, text=True)
    if made.returncode != 0 or not copy_python(copy).is_file():
        problems.append("venv creation failed: " + (made.stderr or made.stdout)[-300:])
        return copy, problems
    there = subprocess.run([str(copy_python(copy)), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True)
    if there.returncode != 0 or not there.stdout.strip():
        problems.append("could not ask the new venv for its site-packages: " + there.stderr[-300:])
        return copy, problems
    Path(there.stdout.strip(), "ci_parent_site.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")
    return copy, problems


def copy_python(copy: Path) -> Path:
    return copy / ".venv" / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python")


def make_env(ccx_path: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("CCX_PATH", "VIRTUAL_ENV", "PYTHONHOME")}
    if ccx_path is not None:
        env["CCX_PATH"] = ccx_path
    return env


def launch(copy: Path, args: list, env: dict, cwd: Path, timeout: int = 1200) -> tuple:
    """Start the launcher the way a person would type it. Returns (rc, stdout_bytes, stderr_bytes, seconds)."""
    started = time.monotonic()
    if IS_WINDOWS:
        _counter[0] += 1
        wrapper = cwd / ("launch_%d.bat" % _counter[0])
        wrapper.write_bytes(('@echo off\r\ncall "%s" %s\r\nexit /b %%errorlevel%%\r\n' % (copy / "fea.bat", " ".join(args))).encode("ascii"))
        command = ["cmd.exe", "/d", "/c", str(wrapper)]
    else:
        command = ["bash", str(copy / "fea"), *args]
    r = subprocess.run(command, capture_output=True, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, timeout=timeout)
    return r.returncode, r.stdout, r.stderr, time.monotonic() - started


def run_python(copy: Path, argv: list, env: dict, timeout: int = 1200) -> tuple:
    """Run the copy's own Python with argv, working directory = the copy. Returns (rc, stdout_bytes, stderr_bytes, seconds)."""
    started = time.monotonic()
    r = subprocess.run([str(copy_python(copy)), *argv], capture_output=True, cwd=str(copy), env=env, stdin=subprocess.DEVNULL, timeout=timeout)
    return r.returncode, r.stdout, r.stderr, time.monotonic() - started


def text(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")
