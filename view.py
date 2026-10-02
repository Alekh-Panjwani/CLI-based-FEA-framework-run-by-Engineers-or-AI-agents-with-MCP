"""
Visualisation entry point.

Everything visual is reached through this one command, so there is a single
thing to remember.

PRE-PROCESSING - Gmsh GUI, already installed with the pipeline
--------------------------------------------------------------
    python view.py projects/beam_cantilever --geometry
        The solid, with every face labelled by its topological tag. This is how
        you identify faces for tagging: rotate, read the number off the face,
        record it with tagging.pick.

    python view.py projects/beam_cantilever --tags
        The solid with the faces from the tag manifest coloured and named.
        Run this before solving to confirm the boundary conditions are going
        where you think they are.

    python view.py projects/beam_cantilever run_01 --mesh
        The generated mesh, with named physical groups toggleable in the tree.

    python view.py projects/beam_cantilever run_01 --mesh --quality
        As above, plus an element quality colour map.

POST-PROCESSING
---------------
    python view.py projects/beam_cantilever run_01 --results
        Instant interactive window: deformed shape coloured by von Mises,
        undeformed outline for reference, deformation scaled automatically.

    python view.py projects/beam_cantilever run_01 --results --field U --scale 1
        Colour by displacement magnitude, at true scale.

    python view.py projects/beam_cantilever run_01 --results --screenshot shot.png
        Render off-screen to an image instead of opening a window.

    python view.py projects/beam_cantilever run_01 --paraview
        Convert if needed and print the path to open in ParaView, for clipping,
        slicing, node probing and comparing runs.

    python view.py projects/beam_cantilever run_01 --export-vtu
        Conversion only, no viewer.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.logging_setup import PipelineError, setup_logging  # noqa: E402


def find_step_file(project_dir: Path) -> Path:
    geometry_dir = project_dir / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(
            f"No STEP file in {geometry_dir}. For the bundled example, generate it "
            f"with:  python -m fixtures.make_test_beam"
        )
    return step_files[0]


def load_run_material(run_dir: Path) -> dict | None:
    """
    Find which material a run used, so results can be checked against its yield.

    Best effort: a missing or unreadable configuration means the yield check is
    skipped, not that viewing fails. Looking at a picture should never be
    blocked by a configuration problem.
    """
    config_path = Path(run_dir) / "run_config.py"
    if not config_path.is_file():
        return None
    try:
        import importlib.util

        from core.materials import material_loader

        spec = importlib.util.spec_from_file_location("_run_config", config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return material_loader.load_material(str(module.MATERIAL))
    except Exception:  # noqa: BLE001 - never block a view over this
        return None


def load_equilibrium_report(results_dir: Path) -> str | None:
    """Read the equilibrium check saved when this run was solved."""
    path = Path(results_dir) / "equilibrium.txt"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def find_frd(results_dir: Path) -> Path:
    candidates = sorted(results_dir.glob("*.frd"))
    if not candidates:
        raise PipelineError(
            f"No .frd result file in {results_dir}. Run the analysis first."
        )
    return candidates[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visualise geometry, mesh and results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("project_dir", type=Path, help="Path to the project directory.")
    parser.add_argument("run_name", type=str, nargs="?", default=None,
                        help="Run name. Required for mesh and result views.")

    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--geometry", action="store_true",
                      help="Show the solid with face tag numbers labelled.")
    what.add_argument("--tags", action="store_true",
                      help="Show the solid with manifest faces coloured and named.")
    what.add_argument("--mesh", action="store_true", help="Show the generated mesh.")
    what.add_argument("--results", action="store_true",
                      help="Interactive deformed-shape and contour window.")
    what.add_argument("--paraview", action="store_true",
                      help="Convert if needed and report the file to open in ParaView.")
    what.add_argument("--export-vtu", action="store_true",
                      help="Convert results to VTU without opening a viewer.")

    parser.add_argument("--quality", action="store_true",
                        help="With --mesh: add an element quality colour map.")
    parser.add_argument("--field", type=str, default="S_Mises",
                        help="With --results: field to colour by. Default S_Mises. "
                             "Others: U, S_Principal, RF, ERROR.")
    parser.add_argument("--scale", type=float, default=None,
                        help="With --results: deformation scale factor. "
                             "Default auto. Use 1 for true scale.")
    parser.add_argument("--no-undeformed", action="store_true",
                        help="With --results: hide the undeformed outline.")
    parser.add_argument("--screenshot", type=Path, default=None,
                        help="With --results: render off-screen to this image.")
    parser.add_argument("--report-only", action="store_true",
                        help="With --results: write the HTML/JSON report (and "
                             "its isometric render) without opening the "
                             "interactive PyVista window. For a mesh-"
                             "convergence study's own 'View results', where "
                             "the base run's single mesh isn't the point - "
                             "the report's own convergence section covers "
                             "every tested size.")

    args = parser.parse_args(argv)
    setup_logging()

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    needs_run = args.mesh or args.results or args.paraview or args.export_vtu
    if needs_run and args.run_name is None:
        raise PipelineError(
            "A run name is required for this view, e.g.:\n"
            f"    python view.py {args.project_dir} run_01 --results"
        )

    run_dir = project_dir / "runs" / args.run_name if args.run_name else None
    results_dir = run_dir / "results" if run_dir else None

    # ------------------------------------------------------------ geometry
    if args.geometry or args.tags:
        from viewing import gmsh_viewer
        gmsh_viewer.view_geometry(
            step_path=find_step_file(project_dir),
            project_dir=project_dir,
            show_tags=args.tags,
            show_labels=not args.tags,
        )
        return 0

    # ---------------------------------------------------------------- mesh
    if args.mesh:
        from viewing import gmsh_viewer
        gmsh_viewer.view_mesh(run_dir / "mesh.msh", show_quality=args.quality)
        return 0

    # ------------------------------------------------------------- results
    from viewing import vtu_export

    if not results_dir.is_dir():
        raise PipelineError(f"No results directory at {results_dir}. Run the analysis first.")

    solve_failed_marker = results_dir / "SOLVE_FAILED.txt"
    if solve_failed_marker.is_file():
        raise PipelineError(
            f"The last solve for this run failed. The results folder holds only "
            f"partial output and nothing here is displayed or converted.\n"
            f"See {solve_failed_marker} for the error, and re-run the analysis."
        )

    try:
        vtu_path = vtu_export.find_vtu(results_dir)
    except PipelineError:
        vtu_path = vtu_export.frd_to_vtu(find_frd(results_dir))

    if args.export_vtu:
        print(f"\n{vtu_path}\n")
        return 0

    if args.paraview:
        print()
        print("Open this file in ParaView:")
        print(f"  {vtu_path}")
        print()
        print("Once open:")
        print("  - Press Apply in the Properties panel to render it.")
        print("  - Colour by S_Mises using the dropdown in the toolbar.")
        print("  - Filters > Alphabetical > Warp By Vector, set Vectors to U and")
        print("    choose a scale factor, to see the deformed shape.")
        print("  - Filters > Common > Clip to cut through the part.")
        print("  - The ERROR field shows the estimated stress discretisation error;")
        print("    high values mark regions where the mesh is too coarse to trust.")
        print()
        return 0

    run_name = args.run_name
    report_render_path = run_dir / f"render_{run_name}.png"

    # Report generation (including its own off-screen render) happens
    # BEFORE the interactive PyVista window below, which blocks until
    # closed. This way the report is already open in the browser the
    # moment the window appears, instead of only appearing after the
    # window is closed - raised directly by Alekh, who wants both visible
    # together without having to close one to see the other.
    from viewing import quick_view
    try:
        quick_view.render_isometric_png(
            vtu_path=vtu_path,
            png_path=report_render_path,
            field=args.field,
            scale=args.scale,
            show_undeformed=not args.no_undeformed,
        )
    except Exception as exc:  # noqa: BLE001 - a report render must never block the view
        from core.logging_setup import get_logger
        get_logger(__name__).info("Could not render the report's isometric PNG: %s", exc)

    from viewing import report_writer
    report_writer.write_report(
        project=project_dir.name,
        run_name=run_name,
        run_dir=run_dir,
        results_dir=results_dir,
        material=load_run_material(run_dir),
    )

    if args.report_only:
        return 0

    quick_view.quick_view(
        vtu_path=vtu_path,
        field=args.field,
        scale=args.scale,
        show_undeformed=not args.no_undeformed,
        screenshot=args.screenshot,
        material=load_run_material(run_dir),
        equilibrium_report=load_equilibrium_report(results_dir),
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
