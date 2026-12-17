"""
Generator of the benchmark project for the validation case
"cantilever_plastic_large_deflection" (plastic-cantilever-gate-and-tolerances loop).

    .venv/bin/python -m tools.make_plastic_ld_benchmark                 # runs only, no mesh
    .venv/bin/python -m tools.make_plastic_ld_benchmark --mesh          # also build every mesh
    .venv/bin/python -m tools.make_plastic_ld_benchmark --list          # print the cells, write nothing
    .venv/bin/python -m tools.make_plastic_ld_benchmark --project NAME  # another project folder name
    .venv/bin/python -m tools.make_plastic_ld_benchmark --cells r2 [--mesh]   # round 2 (PREREG_2) cells

It writes projects/<project>/ : the 400 x 20 x 20 mm cantilever STEP (byte-identical to the one the
deleted plasticity_cantilever benchmark held, commit 84c925a^), the project_config.py, and one run
folder per CELL of the Tester's PREREG_1 (section 3.3), each written by the pipeline's own headless
setup (tagging/setup_config.write_run_from_config, the route `fea setup --config` uses): the tags
FIXED_END (face 1) and LOAD_FACE (face 2) are recorded from the STEP by the same tagging route as the
menu, the run_config.py is rendered by the same renderer, the VALIDATION block names the new case.
Meshes (optional, --mesh) are built by the headless mesh command tools.mesh_cli (`fea mesh`) at the
run's own element size. NOTHING IS SOLVED here.

DOCUMENTED DEVIATION from "agent runs go through the menu code paths": the menu's "create a project"
(cli.new_project) always opens a native STEP file dialog, which a script cannot answer, so the project
skeleton and the STEP copy are done here with core.project_files and a plain copy. Everything after
that is the pipeline's own function. projects/ is not tracked (it is in .git/info/exclude): the project
this script writes is untracked, the SCRIPT and the tag-manifest fixture
(fixtures/plastic_ld_benchmark/deleted_benchmark_tags.manifest, the tag manifest of the deleted benchmark, kept to prove
the regenerated tags are the same) are what is committed. The script never overwrites a run that
exists and deletes nothing.

CELLS (names are fixed; sizes in mm, loads in N along -y)
    controls      ctl_<mesh>                 40 N, plasticity on, nlgeom off   (role control)
    350 N         lin_<mesh>_350, nl_<mesh>_350    meshes 4p0 3p5 2p5 and 3p0 (3.0 mm is the
                                              pre-registered fallback of PREREG 3.5)
    400 N         lin_3p5_400, nl_3p5_400     (held-out load)
    250 N         lin_4p0_250, nl_4p0_250     (must be INCONCLUSIVE: window closed)
    halving       nl_3p5_350_h40              the same configuration as nl_3p5_350; the 40-increment
                                              schedule is NOT a run setting (the nlgeom + plasticity
                                              schedule is the fixed 20 increments of D12.2), so the
                                              Tester solves this run from a scratch copy of the code
                                              with NL_PLASTIC_INITIAL_INCREMENT and
                                              NL_PLASTIC_MAX_INCREMENT set to 0.025. Its validator
                                              verdict is INCONCLUSIVE by C0 (20 increments), by design.
ROUND 2 (--cells r2; PREREG_2 section 3.2; default project plastic_cantilever_ld_r2; every run folder
is prefixed r2_; the round-1 cells above are spent and stay in plastic_cantilever_ld untouched). The cells
are a different, smaller set, all under the 50,000-node nonlinear ceiling of core/resource_policy.py
(NODE_CEILING_NONLINEAR; the 2.5 mm mesh is refused by it and is NEVER generated here, a test pins that
no r2 cell is below 3.0 mm; the policy is never overridden):
    controls      r2_ctl_3p0, r2_ctl_3p5      40 N, role control (shared by the cells below)
    V1            r2_lin_3p0_350, r2_nl_3p0_350    3.0 mm, 350 N
    V2            r2_lin_3p5_400, r2_nl_3p5_400    3.5 mm, 400 N
    V3            r2_lin_3p0_400, r2_nl_3p0_400    3.0 mm, 400 N
    I             r2_lin_3p5_250, r2_nl_3p5_250    3.5 mm, 250 N (must be INCONCLUSIVE: window closed)
The halving run (cell H, 40 increments) is NOT generated: the Tester makes it in a scratch copy of the code
(its own projects/ folder, because the code differs). The twin and the control read from the r2_ siblings
by name. Nothing is solved.

The nl runs carry VALIDATION role plastic_nlgeom with control_run and twin_run; the controls carry
role control; the linear twins carry no VALIDATION block (the nlgeom run reads them).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CASE = "cantilever_plastic_large_deflection"
DEFAULT_PROJECT = "plastic_cantilever_ld"
MATERIAL = "benchmark_plastic_finite_strain"
STEP_NAME = "beam_400x20x20.step"
STEP_SOURCE = PROJECT_ROOT / "tests" / "fixtures" / "step" / STEP_NAME
STEP_SHA256 = "da3b16569f57315150f97b953cb20dc7a93b2afbc50e14c89e1e72908afbbbe8"   # git 84c925a^
TAG_FIXTURE = PROJECT_ROOT / "fixtures" / "plastic_ld_benchmark" / "deleted_benchmark_tags.manifest"
TAG_FIXTURE_SHA256 = "3fd8fcd467bc58783e5bcab235a6f78bf45adf0060752cf7f348f28e087590e2"   # git 84c925a^

LENGTH, WIDTH, HEIGHT, STATION = 400.0, 20.0, 20.0, 20.0
CONTROL_FORCE = 40.0
MESHES = {"4p0": 4.0, "3p5": 3.5, "2p5": 2.5, "3p0": 3.0}      # name -> element size, mm
DEFAULT_PROJECT_R2 = "plastic_cantilever_ld_r2"
R2_PREFIX = "r2_"
R2_MIN_SIZE = 3.0       # mm: below this the pipeline mesh exceeds NODE_CEILING_NONLINEAR (50,000 nodes)
CELL_SETS = ("r1", "r2")


def _validation(role: str, force: float, size: float, **extra) -> dict:
    block = {"case": CASE, "role": role, "target": "LOAD_FACE", "clamp_target": "FIXED_END",
             "direction": 1, "force": -float(force), "length": LENGTH, "width": WIDTH, "height": HEIGHT,
             "station": STATION, "slab_half_width": size}
    block.update(extra)
    return block


def _config(force: float, nlgeom: bool, validation: dict | None) -> dict:
    config = {
        "material": MATERIAL,
        "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
        "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -float(force), 0.0]}],
        "analysis": {"plasticity": True, "nlgeom": nlgeom},
    }
    if validation is not None:
        config["validation"] = validation
    return config


def cells_r2() -> list[dict]:
    """The PREREG_2 section 3.2 cells (V1, V2, V3, I and their two controls), run folders prefixed r2_.
    The halving run is not here (the Tester builds it in a scratch code copy)."""
    out: list[dict] = []
    for mesh in ("3p0", "3p5"):
        size = MESHES[mesh]
        run = f"{R2_PREFIX}ctl_{mesh}"
        out.append({"run": run, "mesh": mesh, "size": size, "force": CONTROL_FORCE, "kind": "control",
                    "config": _config(CONTROL_FORCE, False, _validation("control", CONTROL_FORCE, size))})
    for cell_name, mesh, force in (("V1", "3p0", 350.0), ("V2", "3p5", 400.0), ("V3", "3p0", 400.0),
                                   ("I", "3p5", 250.0)):
        size = MESHES[mesh]
        if size < R2_MIN_SIZE:
            raise ValueError(f"cell {cell_name}: {size} mm is below the {R2_MIN_SIZE} mm node-ceiling limit")
        tag = int(force)
        twin = f"{R2_PREFIX}lin_{mesh}_{tag}"
        out.append({"run": twin, "mesh": mesh, "size": size, "force": force, "kind": "twin",
                    "cell": cell_name, "config": _config(force, False, None)})
        out.append({"run": f"{R2_PREFIX}nl_{mesh}_{tag}", "mesh": mesh, "size": size, "force": force,
                    "kind": "nl", "cell": cell_name,
                    "config": _config(force, True, _validation("plastic_nlgeom", force, size,
                                                               control_run=f"{R2_PREFIX}ctl_{mesh}",
                                                               twin_run=twin))})
    return out


def cells(cell_set: str = "r1") -> list[dict]:
    """Every cell: {"run", "mesh", "size", "force", "kind", "config"}. The order is the creation order
    (the first run records the tags, the others replicate them). cell_set "r1" is the PREREG_1 list
    (default, unchanged), "r2" the PREREG_2 list."""
    if cell_set == "r2":
        return cells_r2()
    if cell_set != "r1":
        raise ValueError(f"unknown cell set {cell_set!r}; known: {', '.join(CELL_SETS)}")
    out: list[dict] = []

    def add(run, mesh, force, kind, config):
        out.append({"run": run, "mesh": mesh, "size": MESHES[mesh], "force": force, "kind": kind,
                    "config": config})

    for mesh in ("4p0", "3p5", "2p5", "3p0"):
        size = MESHES[mesh]
        add(f"ctl_{mesh}", mesh, CONTROL_FORCE, "control",
            _config(CONTROL_FORCE, False, _validation("control", CONTROL_FORCE, size)))
    for mesh, force in (("4p0", 350.0), ("3p5", 350.0), ("2p5", 350.0), ("3p0", 350.0),
                        ("3p5", 400.0), ("4p0", 250.0)):
        size = MESHES[mesh]
        tag = int(force)
        twin = f"lin_{mesh}_{tag}"
        add(twin, mesh, force, "twin", _config(force, False, None))
        add(f"nl_{mesh}_{tag}", mesh, force, "nl",
            _config(force, True, _validation("plastic_nlgeom", force, size,
                                             control_run=f"ctl_{mesh}", twin_run=twin)))
    add("nl_3p5_350_h40", "3p5", 350.0, "halving",
        _config(350.0, True, _validation("plastic_nlgeom", 350.0, MESHES["3p5"],
                                         control_run="ctl_3p5", twin_run="lin_3p5_350")))
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_project(project_dir: Path, only: list[str] | None = None, echo=print,
                  cell_set: str = "r1") -> list[str]:
    """Create the project skeleton, copy the STEP, and write every missing run. Returns the names of the
    runs written now. Existing runs are left alone (a run is never overwritten)."""
    from core import project_files
    from core.logging_setup import PipelineError
    from tagging import setup_config

    if _sha256(STEP_SOURCE) != STEP_SHA256:
        raise PipelineError(f"{STEP_SOURCE} is not the cantilever STEP of the deleted benchmark "
                            f"(expected sha256 {STEP_SHA256}); refusing to build a benchmark on another part.")
    project_dir = Path(project_dir)
    for created in project_files.ensure_project_files(project_dir):
        echo(f"  Created {created} in {project_dir.name}")
    target = project_dir / "geometry" / STEP_NAME
    if not target.exists():
        shutil.copy2(STEP_SOURCE, target)
        echo(f"  Copied {STEP_NAME} into {project_dir.name}/geometry")
    elif _sha256(target) != STEP_SHA256:
        raise PipelineError(f"{target} exists and is not the benchmark STEP; refusing to continue.")
    written: list[str] = []
    from core import run_layout

    runs_dir = run_layout.runs_dir(project_dir)
    for cell in cells(cell_set):
        run = cell["run"]
        if only and run not in only:
            continue
        if run_layout.run_root(project_dir, run).exists():
            echo(f"  Run {run} exists; left alone.")
            continue
        config = dict(cell["config"])
        if not any(p.is_dir() for p in runs_dir.iterdir()):
            # the first run of the project records the tags from the STEP, by the menu's own tagging route
            config["tags"] = {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}}
        setup_config.write_run_from_config(project_dir, run, config)
        written.append(run)
        echo(f"  Wrote run {run}  ({cell['kind']}, {cell['force']:g} N, mesh {cell['size']:g} mm)")
    return written


def mesh_runs(project_dir: Path, only: list[str] | None = None, echo=print,
              cell_set: str = "r1") -> dict[str, int]:
    """Build the mesh of every run at its own element size with the headless mesh command. A mesh the
    resource policy refuses (exit 3, a resource stop, for example the node ceiling) is recorded
    and the loop goes on; any other failure stops. Returns {run: exit code} for every run that was NOT
    meshed because of a stop."""
    from core import run_layout

    stopped: dict[str, int] = {}
    for cell in cells(cell_set):
        run = cell["run"]
        if only and run not in only:
            continue
        state_file = run_layout.mesh_state_file(run_layout.run_root(project_dir, run))
        from meshing import mesh_run_state
        if state_file.is_file() and mesh_run_state.load_built_state(
                run_layout.run_root(project_dir, run)) is not None:
            echo(f"  Mesh of {run} exists; left alone.")
            continue
        echo(f"  Meshing {run} at {cell['size']:g} mm ...")
        done = subprocess.run([sys.executable, "-m", "tools.mesh_cli", str(project_dir), run,
                               "--size", f"{cell['size']:g}"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True)
        text = done.stdout + done.stderr
        if done.returncode == 3:
            reason = next((ln.strip() for ln in text.splitlines() if "CEILING" in ln or "MEMORY" in ln.upper()), "")
            echo(f"    exit 3 (resource stop; NOT meshed): {reason}")
            stopped[run] = 3
            continue
        echo(f"    exit {done.returncode}: {(done.stdout.strip().splitlines() or [''])[0]}")
        if done.returncode != 0:
            echo(text[-800:])
            raise SystemExit(done.returncode)
    return stopped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make_plastic_ld_benchmark", description=__doc__.split("\n\n")[0])
    parser.add_argument("--cells", choices=CELL_SETS, default="r1",
                        help="r1 = PREREG_1 cells (default), r2 = PREREG_2 cells (default project "
                             f"{DEFAULT_PROJECT_R2}, runs prefixed {R2_PREFIX})")
    parser.add_argument("--project", default=None, help="project folder name in the workspace's projects folder")
    parser.add_argument("--mesh", action="store_true", help="also build every mesh (no solve)")
    parser.add_argument("--only", default="", help="comma-separated run names to write (default all)")
    parser.add_argument("--list", action="store_true", help="print the cells and write nothing")
    args = parser.parse_args(argv)
    only = [s.strip() for s in args.only.split(",") if s.strip()] or None
    if args.list:
        for cell in cells(args.cells):
            print(f"{cell['run']:<18} {cell['kind']:<8} {cell['force']:>5g} N  mesh {cell['size']:g} mm")
        return 0
    project_name = args.project or (DEFAULT_PROJECT_R2 if args.cells == "r2" else DEFAULT_PROJECT)
    from core import workspace
    project_dir = workspace.projects_dir() / project_name
    build_project(project_dir, only, cell_set=args.cells)
    stopped = mesh_runs(project_dir, only, cell_set=args.cells) if args.mesh else {}
    print()
    print("Written, nothing solved. Solve a cell with:")
    print(f"  .venv/bin/python run.py \"{project_dir}\" <run>      "
          f"(controls and twins first, then the nl run that reads them)")
    if stopped:
        print()
        print(f"NOT MESHED, stopped by the resource policy (exit 3): {', '.join(stopped)}.")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
