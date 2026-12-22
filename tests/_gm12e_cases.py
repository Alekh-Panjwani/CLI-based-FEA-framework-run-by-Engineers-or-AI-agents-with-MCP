"""Shared fixture, saved HUMAN cases and the test's own mesh-file reader for leaf GM.1.2.e
(--json on `fea mesh`).

human_cases(root) runs the HUMAN commands (no --json) of HUMAN_STEPS, IN THAT ORDER, as REAL
processes of the code tree at `root` on ONE throw-away workspace (later steps start from the state
the earlier ones left: m3 from m1's mesh, m4 from m2's, m12 from its prep build, m13 from m3's stop
record). It returns per step the exit code, stdout and stderr with the workspace's projects folder
replaced by <PROJ>. tests/golden_gm12e_human.json holds those outputs (text and sha256) as captured
on a `git archive` copy of commit 8b8050e, BEFORE any --json code for `fea mesh` existed;
tests/test_json_mesh_gm12e.py compares this tree against it.

The golden is a fixed record of 8b8050e. It is written only by

    python -m tests._gm12e_cases capture ROOT OUT.json COMMIT

where ROOT must be a `git archive` copy of COMMIT. The process helpers (start, the <PROJ>
replacement, COLUMNS=80, the Python-version rule for argparse texts) are those of the sibling
tests/_gm12d_cases.py, used here, not copied.
"""

import json
import platform
import sys
import tempfile
from pathlib import Path

from tests import _gm12d_cases as sibling
from tests import _project_builder as beam

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FILE = Path(__file__).resolve().parent / "golden_gm12e_human.json"

P_NAME = "mbeam"      # the beam project (400 x 20 x 20 mm box), runs RUNS configured and tagged alike
P0_NAME = "mbeam0"    # the same geometry and one run r1, made WITHOUT project_config.py
RUNS = ("r1", "h1", "h2", "s1", "t2")
MESH = "tools.mesh_cli"
FEA = sibling.FEA

start = sibling.start
new_workspace = sibling.new_workspace
normalised = sibling.normalised
digest = sibling.digest
same_python = sibling.same_python


def mesh(*words: str) -> list[str]:
    return ["mesh", *words]


# (name, door, words), run in this order on one fresh workspace.
HUMAN_STEPS = (
    ("no_project_word", FEA, mesh()),
    ("unknown_project", FEA, mesh("nosuch", "r1")),
    ("m8_unknown_run", FEA, mesh(P_NAME, "nope")),
    ("m9_which_run", FEA, mesh(P_NAME)),
    ("m1_tet_10", FEA, mesh(P_NAME, "r1", "--size", "10")),
    ("m3_tet_15", FEA, mesh(P_NAME, "r1", "--size", "15")),
    ("m5_size_and_target", FEA, mesh(P_NAME, "r1", "--size", "10", "--target-nodes", "9000")),
    ("m6_size_abc", FEA, mesh(P_NAME, "r1", "--size", "abc")),
    ("m13_hex_15_on_tet_stop", FEA, mesh(P_NAME, "r1", "--hex", "--size", "15")),
    ("m2_hex_10", FEA, mesh(P_NAME, "h1", "--hex", "--size", "10")),
    ("m4_hex_1", FEA, mesh(P_NAME, "h1", "--hex", "--size", "1")),
    ("m12_prep_hex_10", FEA, mesh(P_NAME, "h2", "--hex", "--size", "10")),
    ("m12_hex_15", FEA, mesh(P_NAME, "h2", "--hex", "--size", "15")),
    ("m14_tet_1", FEA, mesh(P_NAME, "t2", "--size", "1")),
    ("mesh_cli_help", MESH, ["--help"]),
)
HUMAN_NAMES = tuple(name for name, _, _ in HUMAN_STEPS)

# The steps whose stdout or stderr is argparse's own text (usage line, help).
ARGPARSE_CASES = ("m6_size_abc", "mesh_cli_help")
# The two real builds whose text holds a node count of a mesh (PLAN R4).
BUILD_CASES = ("m1_tet_10", "m2_hex_10")


def build_fixture(workspace: Path, runs=RUNS) -> Path:
    """Project mbeam with the runs configured and tagged alike, and project mbeam0 (geometry and run
    r1, no project_config.py). Returns the projects folder."""
    projects = Path(workspace) / "projects"
    project = beam.make_project(projects, P_NAME)
    for run in runs:
        beam.write_run(project, run)
    beam.geometry_only(projects, P0_NAME, previous_run="r1")
    return projects


def words_for(projects: Path, words: list[str]) -> list[str]:
    """The words of a case with <P> and <P0> replaced by the project paths."""
    return [w.replace("<P0>", str(projects / P0_NAME)).replace("<P>", str(projects / P_NAME))
            for w in words]


def human_cases(root: Path = ROOT) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = new_workspace(tmp)
        projects = build_fixture(workspace)
        found = {}
        for name, door, words in HUMAN_STEPS:
            done = start(workspace, door, words_for(projects, words), root=root)
            found[name] = {"door": door, "words": list(words), "code": done.returncode,
                           "stdout": normalised(done.stdout, projects),
                           "stderr": normalised(done.stderr, projects)}
        return found


# --------------------------------------------------------------------------- #
# The test's OWN reader of a Gmsh mesh file (MSH 4.1, text): no pipeline function is used.
# --------------------------------------------------------------------------- #

SOLID_TYPES = {4, 5, 6, 7, 11, 12, 13, 14, 17, 18, 19, 29, 30, 31, 92, 93}
"""Gmsh element type numbers of volume elements (tetrahedra, hexahedra, prisms, pyramids of every
order). 11 = 10-node tetrahedron, 17 = 20-node hexahedron."""


def read_msh(path: Path) -> dict:
    """{"nodes": the number of nodes, "coords": [(x, y, z)], "elements": {type number: count}} of a
    text MSH 4.1 file, by a plain parse of its $Nodes and $Elements sections."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    version, binary = lines[lines.index("$MeshFormat") + 1].split()[:2]
    if version != "4.1" or binary != "0":
        raise AssertionError(f"{path}: not a text MSH 4.1 file ({version} {binary})")
    at = lines.index("$Nodes") + 1
    blocks, declared = [int(v) for v in lines[at].split()[:2]]
    at += 1
    coords = []
    for _ in range(blocks):
        count = int(lines[at].split()[3])
        at += 1 + count                      # the block header and its node numbers
        for _ in range(count):
            coords.append(tuple(float(v) for v in lines[at].split()[:3]))
            at += 1
    if lines[at] != "$EndNodes" or len(coords) != declared:
        raise AssertionError(f"{path}: $Nodes holds {len(coords)} nodes, declares {declared}")
    at = lines.index("$Elements") + 1
    blocks = int(lines[at].split()[0])
    at += 1
    elements: dict[int, int] = {}
    for _ in range(blocks):
        kind, count = [int(v) for v in lines[at].split()[2:4]]
        elements[kind] = elements.get(kind, 0) + count
        at += 1 + count
    if lines[at] != "$EndElements":
        raise AssertionError(f"{path}: $Elements section not read to its end")
    return {"nodes": len(coords), "coords": coords, "elements": elements}


def solid_elements(read: dict) -> dict:
    return {kind: count for kind, count in read["elements"].items() if kind in SOLID_TYPES}


def hex20_nodes(a: int, b: int, c: int) -> int:
    """Nodes of a structured a x b x c mesh of 20-node bricks: corners and edge mid-points."""
    return 4 * a * b * c + 3 * (a * b + b * c + c * a) + 2 * (a + b + c) + 1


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
            print(f"  {name}: exit {case['code']}, stdout {len(case['stdout'])} chars "
                  f"{case['stdout_sha256'][:12]}, stderr {len(case['stderr'])} chars "
                  f"{case['stderr_sha256'][:12]}")
    else:
        print(__doc__)
        sys.exit(2)
