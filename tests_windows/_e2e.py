"""Shared set-up for T10 and T11, the end-to-end tests. Not pipeline code.

make_copy() places a copy of every tracked file (plus the Mac reference fixture) in a folder whose
path contains a space, creates a real virtual environment there and lets it see the packages of
the CI virtual environment through a .pth file (so nothing is installed a second time). The
launcher of that copy (fea.bat through cmd.exe on Windows, `bash fea` elsewhere) can then run
the real pipeline exactly as a person would. Nothing in the repository itself is written to.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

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


def make_copy(base: Path, parent_name: str = "Path With Space") -> tuple:
    """Return (copy_dir, problems). problems is a list of strings; empty means the set-up worked."""
    problems = []
    copy = base / parent_name / "fea copy"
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
    made = subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(copy / ".venv")], capture_output=True, text=True, encoding="utf-8", errors="replace", env=make_env(None, utf8=True))
    if made.returncode != 0 or not copy_python(copy).is_file():
        problems.append("venv creation failed: " + (made.stderr or made.stdout)[-300:])
        return copy, problems
    there = subprocess.run([str(copy_python(copy)), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=make_env(None, utf8=True))
    if there.returncode != 0 or not there.stdout.strip():
        problems.append("could not ask the new venv for its site-packages: " + there.stderr[-300:])
        return copy, problems
    Path(there.stdout.strip(), "ci_parent_site.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")
    return copy, problems


def copy_python(copy: Path) -> Path:
    return copy / ".venv" / ("Scripts" if IS_WINDOWS else "bin") / ("python.exe" if IS_WINDOWS else "python")


def make_env(ccx_path: str | None, utf8: bool | None = None) -> dict:
    """Environment for a child process. utf8=True runs Python children in UTF-8 mode (how a Unicode-capable console
    behaves), utf8=False removes any UTF-8 setting so a piped child uses the platform default text encoding, and
    utf8=None (the default) leaves the environment as it is."""
    env = {k: v for k, v in os.environ.items() if k not in ("CCX_PATH", "VIRTUAL_ENV", "PYTHONHOME")}
    if ccx_path is not None:
        env["CCX_PATH"] = ccx_path
    if utf8 is True:
        env["PYTHONUTF8"] = "1"
        env.pop("PYTHONIOENCODING", None)
    elif utf8 is False:
        env.pop("PYTHONUTF8", None)
        env.pop("PYTHONIOENCODING", None)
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


# ------------------------------------------------------------------ shared helpers for T12 and T13
def rel_close(value: float, reference: float, tol: float) -> bool:
    return abs(value - reference) <= tol * abs(reference)


def analytical_tip(modulus: float) -> float:
    """Euler-Bernoulli cantilever: P L^3 / (3 E I), P=500 N, L=400 mm, 20 x 20 mm section."""
    return 500.0 * 400.0 ** 3 / (3.0 * modulus * (20.0 * 20.0 ** 3 / 12.0))


def mesh_group_names(path: Path) -> set:
    """Physical group names of a Gmsh .msh file; empty when the file is unreadable or has none."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return set()
    names = set()
    if "$PhysicalNames" in lines:
        for line in lines[lines.index("$PhysicalNames") + 2:]:
            if line.startswith("$"):
                break
            m = re.match(r'\s*\d+\s+\d+\s+"([^"]+)"', line)
            if m:
                names.add(m.group(1))
    return names


def has_failure_text(text: str) -> bool:
    return any(s in text for s in ("Traceback (most recent call last)", "PIPELINE ERROR", "UNEXPECTED ERROR", "UnicodeEncodeError", "UnicodeDecodeError"))


def peak_clean_stress(summary: str):
    m = re.search(r"Peak away from constraints\s*:\s*([0-9.eE+-]+)\s*MPa", summary)
    return float(m.group(1)) if m else None


def residual_vector(equilibrium: str):
    m = re.search(r"Residual\s+\(([^)]*)\)", equilibrium)
    if not m:
        return None
    try:
        return [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return None


def load_results(run_dir: Path):
    npz = run_dir / "results" / "parsed_results.npz"
    if not npz.is_file():
        return None
    data = np.load(str(npz), allow_pickle=True)
    return {"nodes": int(data["node_ids"].shape[0]), "max_disp": float(data["disp_magnitude"].max()), "max_mises": float(data["mises"].max())}


def read_text_or_empty(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
