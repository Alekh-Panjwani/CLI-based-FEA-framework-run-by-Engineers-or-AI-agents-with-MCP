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
                     run's analysis kind (20,000 linear; 10,000 nonlinear)
  --size S           use this element size (mm); bypasses the sizing loop but
                     still passes the guard (node ceiling, memory budget,
                     thickness check)
  --hex              hexahedral mesh (rectangular prisms only; HEX20/C3D20R)

Output: one line, "Mesh: element size <h> mm, <N> nodes, <k> iteration(s).".
Exit codes: 0 built; 1 refusal or error; 3 stopped by the resource policy
(a question for the user: too many nodes, too coarse, memory).
No prompts and no window: usable by an agent.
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


def run(argv: list[str] | None = None) -> int:
    """Parse, build, print the one-line report; raises on refusal."""
    args = build_parser().parse_args(argv)
    if args.size is not None and args.target_nodes is not None:
        raise PipelineError("Give either --size or --target-nodes, not both: --size fixes the element "
                            "size and bypasses the sizing loop that --target-nodes steers.")
    if args.target_nodes is not None and args.target_nodes <= 0:
        raise PipelineError(f"--target-nodes must be positive, got {args.target_nodes}.")
    if args.size is not None and args.size <= 0:
        raise PipelineError(f"--size must be positive, got {args.size}.")
    project_dir = args.project_dir
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    from core import project_files, run_layout
    from meshing import mesh_sizing
    run_layout.require_existing_run(project_dir.resolve(), args.run_name, mesh_sizing.MISSING_RUN_HINT)
    for created in project_files.ensure_project_files(project_dir):
        print(f"  Created {created} in {project_dir.name} (needed for ./fea list and the menu).")
    from meshing import mesh_sizing
    if args.hex:
        result = mesh_sizing.size_hex_mesh(project_dir, args.run_name,
                                           target_nodes=args.target_nodes, size=args.size)
    else:
        result = mesh_sizing.size_tet_mesh(project_dir, args.run_name,
                                           target_nodes=args.target_nodes, size=args.size)
    print(result.report_line())
    print(f"  {result.mesher} mesh for a {result.kind} run; "
          f"{result.elements_across:.1f} elements across the thinnest dimension "
          f"({result.thinnest:g} mm); stopped because: {result.note}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    try:
        return run(argv)
    except ResourceStop as exc:
        print(f"\n{'=' * 70}\nRESOURCE STOP - the mesh was NOT accepted for solving\n{'=' * 70}\n{exc}\n",
              file=sys.stderr)
        return EXIT_CODE_RESOURCE_STOP
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
