"""
Headless mesh command:

    fea mesh <project> <run> [--hex] [--target-nodes N] [--size S]
    python -m tools.mesh_cli projects/<project> <run> [options]

Builds the mesh of a run that already has a run_config.py, using the sizing
procedure of meshing/mesh_sizing.py (manual section 9.3): tetrahedra, order 2
(C3D10) by default; hexahedra only with --hex. It never defaults a physical
input: the run configuration (material, loads, constraints) must exist and the
tags it names must be in the tag manifest, otherwise it refuses.

  --target-nodes N   use this target node count instead of the default for the
                     run's analysis kind (20,000 linear; 10,000 nonlinear;
                     modal and buckling as linear (PROVISIONAL))
  --size S           use this element size (mm); bypasses the sizing loop but
                     still passes the guard (node ceiling, memory budget,
                     thickness check)
  --hex              hexahedral mesh (rectangular prisms only; HEX20/C3D20R)

Output: one line, "Mesh: element size <h> mm, <N> nodes, <k> iteration(s).".
Exit codes: 0 built; 1 refusal or error; 3 stopped by the resource policy
(a resource stop: too many nodes, too coarse, memory), or, with --hex and a node
target, the target decides no single mesh (none within 30 percent of it, or two
equally near): one line names the two nearest meshes and nothing is built.
No prompts and no window: usable by an agent.

With the exact word --json among the arguments (started as a process: `fea mesh ... --json` or
`python -m tools.mesh_cli ... --json`) stdout holds ONE JSON object and nothing else, and the texts
above go to stderr. The schema is the docstring of core/mesh_json.build_body. The exit codes are
the same, plus 2 for a command line that was not accepted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.logging_setup import PipelineError, setup_logging  # noqa: E402
from core.resource_policy import EXIT_CODE_RESOURCE_STOP, ResourceStop  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fea mesh", description="Build the mesh of a run with the sizing procedure.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name")
    parser.add_argument("--hex", action="store_true",
                        help="Hexahedral mesh (rectangular prisms only). Default: tetrahedra.")
    parser.add_argument("--target-nodes", type=int, default=None, metavar="N")
    parser.add_argument("--size", type=float, default=None, metavar="S",
                        help="Element size in mm (bypasses the sizing loop, not the guard).")
    return parser


def check_values(args) -> None:
    """Refuse flag values that cannot be used (PipelineError); nothing is read or written."""
    if args.size is not None and args.target_nodes is not None:
        raise PipelineError("Give either --size or --target-nodes, not both: --size fixes the element "
                            "size and bypasses the sizing loop that --target-nodes steers.")
    if args.target_nodes is not None and args.target_nodes <= 0:
        raise PipelineError(f"--target-nodes must be positive, got {args.target_nodes}.")
    if args.size is not None and args.size <= 0:
        raise PipelineError(f"--size must be positive, got {args.size}.")


def build_mesh(args, project_dir: Path):
    """Create the project files that are missing (one line each), then size and build the mesh of
    the run. Returns the SizingResult; raises ResourceStop or PipelineError.

    One writer per run (GM.4.2.a): the run's lock (core/run_lock.py) is held around the whole
    sizing call, so one `fea mesh` is ONE hold (the builds inside it find the lock their own). A
    run another process writes into is refused with RunLocked before anything is created."""
    from core import project_files, run_job, run_layout, run_lock
    from meshing import mesh_sizing
    run_dir = run_layout.run_root(Path(project_dir).resolve(), args.run_name)
    with run_lock.held(run_dir, run_lock.WHAT_MESH):
        # GM.3.2.b1: a hex node target is settled FIRST, read only, ahead of the two lines below
        # that remove and create files: a target that decides no single mesh (TargetUndecided)
        # leaves every file of the run and of the project as it was.
        plan = None
        if args.hex and args.size is None:
            plan = mesh_sizing.hex_target_plan(project_dir, args.run_name, target_nodes=args.target_nodes)
        run_job.clear_ended(run_dir)      # an ENDED background job's record goes before a write (GM.4.2.b)
        for created in project_files.ensure_project_files(project_dir):
            print(f"  Created {created} in {project_dir.name} (needed for ./fea list and the menu).")
        if args.hex:
            return mesh_sizing.size_hex_mesh(project_dir, args.run_name,
                                             target_nodes=args.target_nodes, size=args.size, plan=plan)
        return mesh_sizing.size_tet_mesh(project_dir, args.run_name,
                                         target_nodes=args.target_nodes, size=args.size)


def print_report(result) -> None:
    """The one-line report and its detail line."""
    print(result.report_line())
    print(f"  {result.mesher} mesh for a {result.kind} run; "
          f"{result.elements_across:.1f} elements across the thinnest dimension "
          f"({result.thinnest:g} mm); stopped because: {result.note}.")


def stop_block(exc) -> str:
    return f"\n{'=' * 70}\nRESOURCE STOP - the mesh was NOT accepted for solving\n{'=' * 70}\n{exc}\n"


def undecided_block(exc) -> str:
    return f"\n{'=' * 70}\nNODE TARGET UNDECIDED - no mesh was built\n{'=' * 70}\n{exc}\n"


def error_block(exc) -> str:
    return f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n"


def run(argv: list[str] | None = None) -> int:
    """Parse, build, print the one-line report; raises on refusal."""
    args = build_parser().parse_args(argv)
    check_values(args)
    project_dir = args.project_dir
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    from core import run_layout
    from meshing import mesh_sizing
    run_layout.require_existing_run(project_dir.resolve(), args.run_name, mesh_sizing.MISSING_RUN_HINT)
    print_report(build_mesh(args, project_dir))
    return 0


def main(argv: list[str] | None = None) -> int:
    from core import mesh_json
    from meshing import mesh_sizing
    setup_logging()
    try:
        return run(argv)
    except ResourceStop as exc:
        print(stop_block(exc), file=sys.stderr)
        return EXIT_CODE_RESOURCE_STOP
    except mesh_sizing.TargetUndecided as exc:      # hex node target: no single mesh; nothing built
        print(undecided_block(exc), file=sys.stderr)
        return mesh_json.EXIT_CODES[mesh_json.TARGET_UNDECIDED]
    except PipelineError as exc:
        print(error_block(exc), file=sys.stderr)
        return 1


def json_body(argv: list[str]) -> dict:
    """The body of one `--json` request (argv WITHOUT the word --json), built with
    core.mesh_json.build_body. Called only by json_process(), after stdout was moved away, so every
    print below lands on stderr.

    Every status is set from what THIS call established: the parser's answer (usage_error), the
    folder check (unknown_project), require_existing_run (unknown_run), the exception the sizing
    call raised (resource_stop, target_undecided, error) or the result it returned (ok). The stop object is a copy of
    the exception (its reason, text, detail and the attributes before_build / record_written that
    mesh_sizing sets on it); mesh_state.json is not opened, read or compared here on any path."""
    from core import json_stdout, mesh_json, run_layout, run_lock

    build = mesh_json.build_body
    setup_logging()
    args, said = json_stdout.parse(build_parser(), argv)
    if args is None:
        return build(mesh_json.USAGE_ERROR, 2, said)
    project_dir = args.project_dir
    if not project_dir.is_dir():
        fault = PipelineError(f"Project directory does not exist: {project_dir}")
        print(error_block(fault), file=sys.stderr)
        return build(mesh_json.UNKNOWN_PROJECT, 1, str(fault))
    project = project_dir.resolve().name
    from meshing import mesh_sizing
    try:
        run_dir = run_layout.require_existing_run(project_dir.resolve(), args.run_name,
                                                  mesh_sizing.MISSING_RUN_HINT)
    except PipelineError as exc:
        print(error_block(exc), file=sys.stderr)
        return build(mesh_json.UNKNOWN_RUN, 1, str(exc), project=project)
    known = {"project": project, "run": args.run_name, "run_folder": str(run_dir)}
    try:
        check_values(args)
        result = build_mesh(args, project_dir)
    except ResourceStop as exc:
        print(stop_block(exc), file=sys.stderr)
        stop = mesh_json.stop_fields(exc)
        # The path is built from the layout, and only when the exception says the record of this
        # stop was stored; the file is not looked at.
        state = str(run_layout.mesh_state_file(run_dir)) if stop["record_written"] is True else None
        return build(mesh_json.RESOURCE_STOP, EXIT_CODE_RESOURCE_STOP, stop["message"],
                     mesh_state_path=state, stop=stop, **known)
    except mesh_sizing.TargetUndecided as exc:   # hex node target: no single mesh; nothing built or written
        print(undecided_block(exc), file=sys.stderr)
        return build(mesh_json.TARGET_UNDECIDED, mesh_json.EXIT_CODES[mesh_json.TARGET_UNDECIDED],
                     str(exc), target=mesh_json.target_fields(exc), **known)
    except run_lock.RunLocked as exc:            # another process writes into the run: nothing changed
        print(error_block(exc), file=sys.stderr)
        return build(mesh_json.LOCKED, 1, str(exc), **known)
    except PipelineError as exc:
        print(error_block(exc), file=sys.stderr)
        return build(mesh_json.ERROR, 1, str(exc), **known)
    print_report(result)
    return build(mesh_json.OK, 0, "", mesh_path=str(run_layout.mesh_file(run_dir)),
                 mesh_state_path=str(run_layout.mesh_state_file(run_dir)),
                 mesh=mesh_json.mesh_fields(result), **known)


def json_process(argv: list[str]) -> int:
    """The whole `--json` process (core.json_stdout.run_process): ONE JSON object on stdout on every
    ending, everything else on stderr. Only for the process entry below: it moves descriptor 1 for
    the rest of the process, so main() and run() called in process never come here."""
    from core import json_stdout, mesh_json

    return json_stdout.run_process(
        lambda: json_body(json_stdout.without_flag(argv)),
        lambda message: mesh_json.build_body(mesh_json.ERROR, 1, message),
        mesh_json.dumps)


if __name__ == "__main__":
    from core import json_stdout as _json_stdout

    if _json_stdout.requested(sys.argv[1:]):
        sys.exit(json_process(sys.argv[1:]))
    sys.exit(main())
