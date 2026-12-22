"""Shared fixture and saved HUMAN cases for leaf GM.1.2.b (--json on `fea run`).

human_cases() starts the HUMAN command (no --json) `cli.py run ...` as a REAL process, which starts
run.py as a real child, on a throw-away workspace. It returns, per case, the exit code, stdout and
stderr with the workspace's projects folder replaced by <PROJ>. tests/golden_gm12b_human.json holds
those outputs (text and sha256) as captured at commit 4a88400, BEFORE any --json code for `fea run`
existed; tests/test_json_run_gm12b.py compares against it.

The argparse texts (usage line, help, error line) depend on the Python version and on the terminal
width, so the child runs with COLUMNS=80 and the golden records the Python version it was taken with.
A temp folder whose path holds a space would put the echoed path in quotes and not match.

    python -m tests._gm12b_cases --write   rewrite the golden next to this file (only on a tree whose
                                           human output is the reference)
    python -m tests._gm12b_cases DIR       write the plain text of every case into DIR
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

from tests import _project_builder as beam

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = Path(__file__).resolve().parent / "golden_gm12b_human.json"
CAPTURED_AT = "4a88400"

# name -> the words after `fea`. Order matters only for run_no_mesh (it writes into alpha/r1), kept last.
CASES = {
    "run_unknown_project": ["run", "nosuch", "r1"],
    "run_no_project": ["run"],
    "run_ambiguous_run": ["run", "alpha"],
    "run_bad_flag_value": ["run", "alpha", "r1", "--accept-resource-risk", "bogus"],
    "run_abbreviated_flag": ["run", "alpha", "r1", "--js"],
    "run_help": ["run", "alpha", "r1", "--help"],
    "run_unknown_run": ["run", "alpha", "nosuch"],
    "run_no_mesh": ["run", "alpha", "r1"],
}


def new_workspace(tmp) -> Path:
    """A resolved workspace folder inside tmp (resolved: run.py prints resolved paths, cli.py does not)."""
    workspace = Path(tmp).resolve() / "ws"
    (workspace / "projects").mkdir(parents=True)
    return workspace


def build_fixture(workspace: Path) -> Path:
    """Project alpha with two runs and no mesh: r1 (tagged) and r2. Returns the projects folder."""
    projects = Path(workspace) / "projects"
    alpha = beam.make_project(projects, "alpha", previous_run="r1")
    beam.write_run(alpha, "r2", tags=None)
    return projects


def fea(workspace: Path, argv: list[str], timeout: float = 600, extra_env: dict | None = None):
    """`fea <argv>` as a REAL process (cli.py, which starts its own children); stdout and stderr are
    captured as BYTES on separate pipes at the descriptor."""
    env = dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(workspace), COLUMNS="80", LINES="24",
               PYTHONDONTWRITEBYTECODE="1")
    env.update(extra_env or {})
    return subprocess.run([sys.executable, str(ROOT / "cli.py"), *argv], cwd=str(ROOT), env=env,
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)


def human_cases() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = new_workspace(tmp)
        projects = build_fixture(workspace)
        result = {}
        for name, argv in CASES.items():
            done = fea(workspace, argv)
            norm = lambda data: data.decode("utf-8").replace(str(projects), "<PROJ>")
            result[name] = {"argv": argv, "code": done.returncode,
                            "stdout": norm(done.stdout), "stderr": norm(done.stderr)}
        return result


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def golden_record(cases: dict) -> dict:
    return {"captured_at_commit": CAPTURED_AT, "python": platform.python_version(), "columns": 80,
            "cases": {name: {**c, "stdout_sha256": digest(c["stdout"]), "stderr_sha256": digest(c["stderr"])}
                      for name, c in cases.items()}}


if __name__ == "__main__":
    cases = human_cases()
    if sys.argv[1:] == ["--write"]:
        GOLDEN_FILE.write_text(json.dumps(golden_record(cases), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {len(cases)} cases to {GOLDEN_FILE}")
    elif len(sys.argv) == 2:
        target = Path(sys.argv[1])
        target.mkdir(parents=True, exist_ok=True)
        for name, c in cases.items():
            (target / f"{name}.txt").write_text(
                f"fea {' '.join(c['argv'])}\nexit code: {c['code']}\n--- stdout ---\n{c['stdout']}"
                f"--- stderr ---\n{c['stderr']}", encoding="utf-8")
        print(f"wrote {len(cases)} cases to {target}")
    else:
        print(__doc__)
        sys.exit(2)
