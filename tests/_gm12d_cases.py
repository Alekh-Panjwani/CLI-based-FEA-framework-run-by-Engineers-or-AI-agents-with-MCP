"""Shared fixture and saved HUMAN cases for leaf GM.1.2.d (--json on tagging.pick and tagging.resolve).

human_cases(root) starts the HUMAN commands (no --json) of CASES as REAL processes of the code tree
at `root`, on a throw-away workspace, and returns per case the exit code, stdout and stderr with the
workspace's projects folder replaced by <PROJ>. tests/golden_gm12d_human.json holds those outputs
(text and sha256) as captured on a `git archive` copy of commit 0246a41, BEFORE any --json code for
the two tagging commands existed; tests/test_json_mesh_tag_gm12d.py compares this tree against it.

The golden is a fixed record of 0246a41. It is written only by

    python -m tests._gm12d_cases capture ROOT OUT.json COMMIT

where ROOT must be a `git archive` copy of COMMIT (a capture of any later tree would put that tree's
output under the label of the old commit). The same command on a copy of 0246a41 gives it again.

The argparse texts (usage line, help) depend on the Python version and on the terminal width, so the
child runs with COLUMNS=80 and the golden records the Python version it was taken with; the cases of
ARGPARSE_CASES are compared as text only under that version (same_python).
A temp folder whose path holds a space would put the echoed path in quotes and not match.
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
GOLDEN_FILE = Path(__file__).resolve().parent / "golden_gm12d_human.json"

P_NAME = "pbeam"     # the beam project (400 x 20 x 20 mm box) with one tagged run r1
Q_NAME = "qempty"    # a project whose geometry/ folder is empty
PICK = "tagging.pick"
RESOLVE = "tagging.resolve"
FEA = "fea"

C_R1 = '{"normal":[1,0,0],"tolerance_deg":5}'
C_R2 = '{"normal":[-1,0,0],"tolerance_deg":5}'
C_R3 = '{"size_min":7999,"size_max":8001}'
C_R4 = '{"size_min":9000}'
C_R5_ONE = '{"direction":[1,0,0],"tolerance_deg":5,"centroid_near":[200,20,20],"radius":1}'
C_R5_FOUR = '{"direction":[1,0,0],"tolerance_deg":5}'
C_OPPOSITE = '{"normal":[1,0,0],"tolerance_deg":5,"centroid_near":[0,10,10],"radius":1}'


def face(criteria: str, project: str = "<P>") -> list[str]:
    return [project, "--dim", "face", "--criteria", criteria]


def edge(criteria: str, project: str = "<P>") -> list[str]:
    return [project, "--dim", "edge", "--criteria", criteria]


# name -> (door, words). door: FEA = cli.py, else the module started with `python -m`.
# <P> and <Q> stand for the full paths of the two projects.
CASES = {
    "pick_help": (PICK, ["--help"]),
    "resolve_help": (RESOLVE, ["--help"]),
    "pick_list_both": (PICK, ["<P>", "--list", "--list-edges"]),
    "fea_tag_list": (FEA, ["tag", P_NAME, "--list"]),
    "pick_no_folder": (PICK, ["<P>/nosuch", "--list"]),
    "pick_no_step": (PICK, ["<Q>", "--list"]),
    "resolve_r1": (RESOLVE, face(C_R1)),
    "resolve_r3": (RESOLVE, face(C_R3)),
    "resolve_r4": (RESOLVE, face(C_R4)),
    "resolve_r5_one": (RESOLVE, edge(C_R5_ONE)),
    "resolve_r5_four": (RESOLVE, edge(C_R5_FOUR)),
    "resolve_r6_not_json": (RESOLVE, face("not json")),
    "resolve_opposite": (RESOLVE, face(C_OPPOSITE)),
}

# The cases whose stdout or stderr is argparse's own text (usage line, help).
ARGPARSE_CASES = ("pick_help", "resolve_help")


def same_python(golden: dict) -> bool:
    """Whether this Python is the version the golden was taken with (argparse words its texts
    differently from version to version, so those texts are compared only then)."""
    return platform.python_version() == golden["python"]


def new_workspace(tmp) -> Path:
    """A resolved workspace folder inside tmp (the tools print resolved paths)."""
    workspace = Path(tmp).resolve() / "ws"
    (workspace / "projects").mkdir(parents=True)
    return workspace


def build_fixture(workspace: Path) -> Path:
    """Project pbeam (the beam, one tagged run r1) and project qempty (no STEP file). Returns the
    projects folder."""
    projects = Path(workspace) / "projects"
    beam.make_project(projects, P_NAME, previous_run="r1")
    empty = beam.bare_project(projects, Q_NAME)
    (empty / "geometry").mkdir(exist_ok=True)
    return projects


def words_for(projects: Path, words: list[str]) -> list[str]:
    """The words of a case with <P> and <Q> replaced by the project paths."""
    return [w.replace("<P>", str(projects / P_NAME)).replace("<Q>", str(projects / Q_NAME))
            for w in words]


def start(workspace: Path, door: str, words: list[str], root: Path = ROOT, timeout: float = 600):
    """One command as a REAL process of the tree at root: `fea <words>` (cli.py, which starts its own
    child) or `python -m <door> <words>`; stdout and stderr captured as BYTES on separate pipes."""
    env = dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(workspace), COLUMNS="80", LINES="24",
               PYTHONDONTWRITEBYTECODE="1")
    head = [sys.executable, str(Path(root) / "cli.py")] if door == FEA else [sys.executable, "-m", door]
    return subprocess.run([*head, *words], cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=timeout)


def normalised(data: bytes, projects: Path) -> str:
    return data.decode("utf-8").replace(str(projects), "<PROJ>")


def human_case(workspace: Path, projects: Path, name: str, root: Path = ROOT) -> dict:
    door, words = CASES[name]
    done = start(workspace, door, words_for(projects, words), root=root)
    return {"door": door, "words": words, "code": done.returncode,
            "stdout": normalised(done.stdout, projects), "stderr": normalised(done.stderr, projects)}


def human_cases(root: Path = ROOT) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = new_workspace(tmp)
        projects = build_fixture(workspace)
        return {name: human_case(workspace, projects, name, root=root) for name in CASES}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "capture":
        tree, target, commit = Path(sys.argv[2]).resolve(), Path(sys.argv[3]), sys.argv[4]
        if (tree / ".git").exists() or not (tree / "cli.py").is_file():
            print(f"{tree} is not a `git archive` copy of a commit (cli.py missing or a .git inside).")
            sys.exit(2)
        cases = human_cases(tree)
        for case in cases.values():
            case["stdout_sha256"] = digest(case["stdout"])
            case["stderr_sha256"] = digest(case["stderr"])
        record = {"commit": commit, "python": platform.python_version(), "columns": 80,
                  "cases": cases}
        target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(cases)} cases of {commit} (Python {record['python']}) to {target}")
        for name, case in cases.items():
            print(f"  {name}: exit {case['code']}, stdout {len(case['stdout'])} chars, "
                  f"stderr {len(case['stderr'])} chars")
    else:
        print(__doc__)
        sys.exit(2)
