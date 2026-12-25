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
        undeformed outline for reference, deformation scaled by the default
        rule (true scale for a large-deflection run, otherwise auto-scaled
        but never shrunk - see viewing/quick_view.py). Does NOT generate the
        HTML report.

    python view.py projects/beam_cantilever run_01 --results --field U_y --scale true
        Colour by signed Y displacement, at true scale.

    python view.py projects/beam_cantilever run_01 --results --increment 3
        View a specific increment instead of the last one.

    python view.py projects/beam_cantilever run_01 --results --screenshot shot.png
        Render off-screen to an image instead of opening a window.

    python view.py projects/beam_cantilever run_01 --report --fields S_Mises,U,U_y
        Generate the HTML report with one rendered image per field, no
        PyVista window. Field keys are from viewing/fields.py; "all" selects
        every field present in this run's result file.

    python view.py projects/beam_cantilever run_01 --paraview
        Convert if needed, hand the file to ParaView (viewing/paraview_launcher.py:
        "Sent to ParaView" when the launch command succeeded; otherwise the reason and
        the path to open by hand, exit code 1), for clipping, slicing, node probing and
        comparing runs.

    python view.py projects/beam_cantilever run_01 --export-vtu
        Conversion only, no viewer.

Field keys (viewing/fields.py): S_Mises, S_max, S_mid, S_min, S_worst, U, U_x,
U_y, U_z, RF, ERROR - only those present in a given run's result file are
offered.
Scale values: "default" (default), "true", "auto", or a positive number.

MACHINE-READABLE REPORT (GM.3.2.b)
---------------------------------
    python view.py projects/beam_cantilever run_01 --report --json [--fields F] [--increment N]
                                                   [--scale S] [--no-undeformed]
        Started as a process with the exact word --json among the arguments: stdout holds ONE
        JSON object and nothing else (schema: the docstring of core/view_json.build_body), every
        other text goes to stderr, and NO web browser is opened whatever else is set. The exit
        codes are those of the form without --json (0, 1, 2). --json stands only with --report.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import json_stdout, run_layout, run_lock, view_json  # noqa: E402
from core.logging_setup import PipelineError, setup_logging  # noqa: E402


# The faults whose PLACE in the code decides the status word of the --json body (json_body). Each is
# a PipelineError with the text it always had: without --json nothing changes for a caller.
class UnknownProject(PipelineError):
    """The project folder does not exist."""


class UnknownRun(PipelineError):
    """The project has no complete run of the name given."""


class NoResults(PipelineError):
    """The run holds no results: no results folder, or no result file at all."""


class SolveFailed(PipelineError):
    """The marker of a failed solve stands in the results folder."""


class UsageFault(Exception):
    """--json only: the command line was not accepted (the parser's own message, or --json
    without --report). Never raised without --json: the parser then ends the process itself."""


def _raise_usage_fault(message):
    raise UsageFault(str(message))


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


def show_geometry(project_dir: Path) -> None:
    """Open the part in Gmsh with its face numbers drawn and no tags, and return when the
    window is closed. The project screen's "View geometry" (view.py --geometry) and the /g
    command of the run setup chains both call exactly this."""
    from viewing import gmsh_viewer
    gmsh_viewer.view_geometry(
        step_path=find_step_file(project_dir),
        run_dir=None,
        show_tags=False,
        show_labels=True,
    )


def load_run_material(run_dir: Path) -> dict | None:
    """
    Find which material a run used, so results can be checked against its yield.

    Best effort: a missing or unreadable configuration means the yield check is
    skipped, not that viewing fails. Looking at a picture should never be
    blocked by a configuration problem.
    """
    config_path = run_layout.config_file(run_dir)
    if not config_path.is_file():
        return None
    try:
        from core.config_loader import load_config_module
        from core.materials import material_loader

        module = load_config_module(config_path, "_run_config")
        return material_loader.load_material(str(module.MATERIAL))
    except Exception:  # noqa: BLE001 - never block a view over this
        return None


def load_equilibrium_report(results_dir: Path) -> str | None:
    """Read the equilibrium check saved when this run was solved."""
    path = run_layout.equilibrium_file(results_dir)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def find_frd(results_dir: Path, jobname: str | None = None) -> Path:
    results_dir = Path(results_dir)
    if jobname is not None:
        candidate = run_layout.frd_file(results_dir, jobname)
        if candidate.is_file():
            return candidate     # the run's own file wins; other-named files (copied runs) are ignored
        others = [p.name for p in run_layout.frd_files(results_dir)]
        if others:
            # Own file missing, other-named result files present: what a rename that left a file under
            # the old run (or project) name looks like. Never pick one, never say "no results" (R13).
            raise PipelineError(
                f"STRAY RESULT FILE under another job name in {run_layout.raw_of_results(results_dir)}: "
                f"{', '.join(others)} (this run's job name is '{jobname}', expected "
                f"'{jobname}.frd'). A rename may have left it under the old name; nothing was read."
            )
        raise NoResults(
            f"No .frd file named '{jobname}.frd' in {run_layout.raw_of_results(results_dir)}. Run the "
            f"analysis first."
        )
    candidates = run_layout.frd_files(results_dir)
    if not candidates:
        raise NoResults(
            f"No .frd result file in {run_layout.raw_of_results(results_dir)}. Run the analysis first."
        )
    return candidates[-1]


def main(argv: list[str] | None = None, outcome: dict | None = None) -> int:
    """The view command (_main). With --report (or --report-only) the run's lock is held from
    before the first file is converted or written to the end of the call (core/run_lock.py,
    GM.4.2.a): a run another process writes into is refused with RunLocked, nothing changed; a
    report written inside `fea run` (the same process) finds the lock its own and goes on."""
    import contextlib

    with contextlib.ExitStack() as held:
        return _main(argv, outcome, held)


def _main(argv: list[str] | None, outcome: dict | None, held) -> int:
    """outcome: None for every caller but json_body. A dict = the --json form: the parser's fault
    is raised as UsageFault instead of ending the process, only --report is accepted, no browser
    is opened, and the dict is filled with what was established (project, run, and after the
    report was written: report_path, report_data_path, images, fields, increment)."""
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
                      help="Interactive deformed-shape and contour window for ONE "
                           "field. Does not generate the HTML report - use --report "
                           "for that.")
    what.add_argument("--report", action="store_true",
                      help="Write the HTML/JSON report, with one rendered image per "
                           "field in --fields, and no interactive window.")
    what.add_argument("--paraview", action="store_true",
                      help="Convert if needed and report the file to open in ParaView.")
    what.add_argument("--export-vtu", action="store_true",
                      help="Convert results to VTU without opening a viewer.")

    parser.add_argument("--quality", action="store_true",
                        help="With --mesh: add an element quality colour map.")
    parser.add_argument("--field", type=str, default="S_Mises",
                        help="With --results: field to colour by (viewing/fields.py "
                             "key). Default S_Mises.")
    parser.add_argument("--fields", type=str, default=None,
                        help="With --report: comma-separated field keys, or 'all'. "
                             "Default: S_Mises,U.")
    parser.add_argument("--scale", type=str, default=None,
                        help="With --results/--report: 'default' (default), 'true', "
                             "'auto', or a positive number.")
    parser.add_argument("--increment", type=str, default="last",
                        help="With --results/--report: an increment number, or "
                             "'last' (default).")
    parser.add_argument("--no-undeformed", action="store_true",
                        help="With --results/--report: hide the undeformed outline.")
    parser.add_argument("--no-open", action="store_true",
                        help="With --report: write the report but do not launch a "
                             "web browser (the menu's own 'Generate report' still "
                             "opens it).")
    parser.add_argument("--screenshot", type=Path, default=None,
                        help="With --results: render off-screen to this image.")
    parser.add_argument("--report-only", action="store_true",
                        help="With --results: write the HTML/JSON report (and "
                             "its isometric render) without opening the "
                             "interactive PyVista window. For a mesh-"
                             "convergence study's own 'View results', where "
                             "the base run's single mesh isn't the point - "
                             "the report's own convergence section covers "
                             "every tested size. Deprecated alias for --report "
                             "--fields <the --field value>, kept so the "
                             "convergence submenu's existing call keeps working "
                             "unchanged.")

    if outcome is not None:
        parser.error = _raise_usage_fault
    args = parser.parse_args(argv)
    if outcome is not None and not args.report:
        raise UsageFault("--json stands only with --report: it answers for the written report. "
                         "No window was opened and nothing was written.")
    setup_logging()

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise UnknownProject(f"Project directory does not exist: {project_dir}")
    if outcome is not None:
        outcome["project"] = project_dir.name

    needs_run = args.mesh or args.results or args.report or args.paraview or args.export_vtu
    if needs_run and args.run_name is None:
        raise PipelineError(
            "A run name is required for this view, e.g.:\n"
            f"    python view.py {args.project_dir} run_01 --results"
        )

    run_dir = run_layout.run_root(project_dir, args.run_name) if args.run_name else None
    if run_dir is not None and needs_run:
        try:
            run_layout.require_existing_run(project_dir, args.run_name)
        except PipelineError as fault:
            raise UnknownRun(str(fault)) from fault
        if outcome is not None:
            outcome["run"] = args.run_name
        run_layout.require_current_layout(run_dir)
    results_dir = run_layout.results_dir(run_dir) if run_dir else None

    # ------------------------------------------------------------ geometry
    if args.geometry:
        show_geometry(project_dir)
        return 0
    if args.tags:
        from tagging import run_record
        from viewing import gmsh_viewer
        tags_run_name = run_record.require_run_name(
            project_dir, args.run_name, "fea view <project> <run> --tags")
        gmsh_viewer.view_geometry(
            step_path=find_step_file(project_dir),
            run_dir=run_layout.run_root(project_dir, tags_run_name),
            show_tags=True,
            show_labels=False,
        )
        return 0

    # ---------------------------------------------------------------- mesh
    if args.mesh:
        from viewing import gmsh_viewer
        gmsh_viewer.view_mesh(run_layout.mesh_file(run_dir), show_quality=args.quality)
        return 0

    # ------------------------------------------------------------- results
    from viewing import vtu_export

    if not results_dir.is_dir():
        raise NoResults(f"No results directory at {results_dir}. Run the analysis first.")

    # The report door WRITES into the run (the .vtu conversion below, the pictures, the page):
    # one writer per run (GM.4.2.a). Taken before the marker is read, so a run that is solving in
    # another process answers "locked" (wait), not "solve_failed".
    if args.report or args.report_only:
        held.enter_context(run_lock.held(run_dir, run_lock.WHAT_REPORT))

    # The marker of a run not completed is read FIRST (G-H.14.2.b1): its own text, then the one
    # fixed line. Nothing is shown, converted or written while it stands.
    from tagging import run_record
    not_completed = run_record.not_completed_text(results_dir)
    if not_completed is not None:
        raise SolveFailed(not_completed)

    jobname = run_layout.jobname(project_dir, args.run_name) if args.run_name else None

    try:
        vtu_path = vtu_export.find_vtu(results_dir, jobname=jobname)
    except PipelineError:
        vtu_path = vtu_export.frd_to_vtu(find_frd(results_dir, jobname=jobname))

    if args.export_vtu:
        print(f"\n{vtu_path}\n")
        return 0

    if args.paraview:
        from viewing import native_gmsh, paraview_launcher

        if native_gmsh.gui_disabled():
            print("\n  " + native_gmsh.window_refusal("ParaView")
                  + f" Unset {native_gmsh.NO_GUI_ENV} to open it.\n")
            return 1
        print()
        print("Open this file in ParaView:")
        print(f"  {vtu_path}")
        print()
        launched, message = paraview_launcher.launch(vtu_path)
        print(message)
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
        return 0 if launched else 1

    run_name = args.run_name
    from viewing import increments, quick_view, view_settings

    nlgeom = quick_view.run_is_nlgeom(run_dir)
    increment = increments.resolve_increment(results_dir, jobname, args.increment)
    if increment != increments.resolve_increment(results_dir, jobname, "last"):
        vtu_path = vtu_export.find_vtu_for_increment(results_dir, jobname, increment)
    caption = increments.increment_caption(results_dir, jobname, increment)

    # ------------------------------------------------------- report-only (legacy alias)
    if args.report_only:
        args.report = True
        if args.fields is None:
            args.fields = args.field

    # --------------------------------------------------------------- report
    if args.report:
        from viewing import report_writer

        field_keys = _parse_field_list(args.fields or "S_Mises,U", results_dir, vtu_path)
        # From here the report door WRITES its pictures and its page. The record, result and log
        # of an ENDED background job of this run go first (GM.4.2.b, MEND C-6 (a)); a report that
        # was refused above (the marker of a run not completed, no results, an unknown field key,
        # an increment the run lacks) removed nothing of them (work review S3).
        from core import run_job
        run_job.clear_ended(run_dir)
        field_renders = []
        for key in field_keys:
            saved, was_stale = view_settings.field_settings_status(
                run_dir, _frd_for(results_dir, jobname), key
            )
            scale_arg, scale_source = _scale_for_report(args.scale, saved, was_stale)
            show_undeformed = (
                saved["show_undeformed"] if (saved and args.scale is None) else not args.no_undeformed
            )
            png_path = run_layout.ensure_parent(run_layout.render_file(run_dir, key, run_name))
            info = quick_view.render_isometric_png(
                vtu_path=vtu_path,
                png_path=png_path,
                field=key,
                scale=scale_arg,
                show_undeformed=show_undeformed,
                nlgeom=nlgeom,
                increment_caption=caption,
            )
            info["scale_source"] = scale_source
            info["increment_caption"] = caption
            info["png_name"] = run_layout.link_from_report(run_dir, png_path)
            field_renders.append(info)

        html_path, data_path = report_writer.write_report(
            project=project_dir.name,
            run_name=run_name,
            run_dir=run_dir,
            results_dir=results_dir,
            material=load_run_material(run_dir),
            field_renders=field_renders,
            auto_open=not args.no_open and outcome is None,     # --json never opens a browser
        )
        if outcome is not None:
            outcome.update(
                report_path=str(html_path), report_data_path=str(data_path),
                images=[str(run_layout.render_file(run_dir, key, run_name)) for key in field_keys],
                fields=list(field_keys), increment=int(increment))
        return 0

    # --------------------------------------------------------------- results
    used_saved_view = False
    saved = view_settings.field_settings(run_dir, _frd_for(results_dir, jobname), args.field)
    if saved is not None and args.scale is None:
        scale_arg = saved["scale"]
        show_undeformed = saved["show_undeformed"]
        used_saved_view = True
    else:
        scale_arg = args.scale if args.scale is not None else "default"
        show_undeformed = not args.no_undeformed

    from viewing import native_gmsh

    if args.screenshot is None and native_gmsh.gui_disabled():
        # before quick_view and before the "viewed" settings save below: no window, no record
        print("\n  " + native_gmsh.window_refusal("The results window")
              + f" Use --screenshot for an off-screen picture, or unset {native_gmsh.NO_GUI_ENV}.\n")
        return 1

    if used_saved_view:
        print(f"  Using the saved view for '{args.field}': scale={scale_arg!r}.")

    summary = quick_view.quick_view(
        vtu_path=vtu_path,
        field=args.field,
        scale=scale_arg,
        show_undeformed=show_undeformed,
        screenshot=args.screenshot,
        material=load_run_material(run_dir),
        equilibrium_report=load_equilibrium_report(results_dir),
        nlgeom=nlgeom,
        increment_caption=caption,
    )

    # Saved ONLY after an interactive window (no --screenshot) is opened and
    # closed normally - a headless/off-screen render is not "someone looked
    # at this and judged the view", so it must not overwrite what the last
    # real interactive choice was.
    if args.screenshot is None:
        view_settings.save_field_settings(
            run_dir, _frd_for(results_dir, jobname), args.field,
            scale=scale_arg, increment=args.increment,
            show_undeformed=show_undeformed,
        )

    return 0


def _frd_for(results_dir: Path, jobname: str | None) -> Path:
    """The .frd this run's own jobname should have, for fingerprinting -
    does not need to exist yet for the caller's purposes (view_settings
    treats a missing file as unconditionally stale)."""
    return (run_layout.frd_file(results_dir, jobname) if jobname
            else Path(results_dir) / "missing.frd")


def _parse_field_list(raw: str, results_dir: Path, vtu_path: Path) -> list[str]:
    """Comma-separated field keys, or 'all' - validated against the fields
    actually present in vtu_path. Raises PipelineError naming the problem
    for an unknown key, matching the convergence-sizes prompt's own
    reprompt-on-ValueError spirit but as a hard error for a non-interactive
    CLI argument."""
    import pyvista as pv

    from viewing import fields as field_catalogue

    mesh = pv.read(str(vtu_path))
    available = field_catalogue.available_fields(mesh.point_data.keys())
    available_keys = [spec.key for spec in available]

    if raw.strip().lower() == "all":
        return available_keys

    keys = [part.strip() for part in raw.split(",") if part.strip()]
    if not keys:
        raise PipelineError("--fields was empty.")
    unknown = [k for k in keys if k not in available_keys]
    if unknown:
        raise PipelineError(
            f"Unknown or unavailable field(s) for this result file: "
            f"{', '.join(unknown)}. Available: {', '.join(available_keys)}"
        )
    return keys


def _scale_for_report(cli_scale: str | None, saved: dict | None,
                      was_stale: bool = False) -> tuple[Any, str]:
    """
    The (scale_argument, source_label) to use for one field's report render.

    cli_scale (an explicit --scale) always wins. Otherwise a valid saved
    setting is used ("your saved view"); a saved-but-stale entry is reported
    distinctly ("saved view out of date, default used") rather than reading
    the same as "no saved view at all"; otherwise the default rule
    ("default").
    """
    if cli_scale is not None:
        return cli_scale, "default"
    if saved is not None:
        return saved["scale"], "your saved view"
    if was_stale:
        return "default", "saved view out of date, default used"
    return "default", "default"


def json_body(argv: list[str]) -> dict:
    """The body of `python view.py <project folder> <run> --report ... --json` (schema:
    core/view_json.build_body); argv = the arguments WITHOUT the word --json. main() does the
    work; the status word comes from the class of the fault, which the place that met it chose,
    never from a message text. A PipelineError of no named class is status "error". A fault that
    is no PipelineError is not caught here (the process entry answers it as "error")."""
    outcome: dict = {}
    status = view_json.OK
    try:
        main(argv, outcome=outcome)
        message = f"Report written: {outcome.get('report_path')}"
    except UsageFault as fault:
        status, message = view_json.USAGE_ERROR, str(fault)
    except SystemExit:
        status = view_json.USAGE_ERROR
        message = ("--help was given together with --json: the help text was printed on stderr "
                   "and nothing was run.")
    except UnknownProject as fault:
        status, message = view_json.UNKNOWN_PROJECT, str(fault)
    except UnknownRun as fault:
        status, message = view_json.UNKNOWN_RUN, str(fault)
    except NoResults as fault:
        status, message = view_json.NO_RESULTS, str(fault)
    except SolveFailed as fault:
        status, message = view_json.SOLVE_FAILED, str(fault)
    except run_lock.RunLocked as fault:
        status, message = view_json.LOCKED, str(fault)
    except PipelineError as fault:
        status, message = view_json.ERROR, str(fault)
    names = {"project": outcome.get("project"), "run": outcome.get("run")}
    if status != view_json.OK:
        return view_json.build_body(status, message, **names)
    return view_json.build_body(
        status, message, **names, report_path=outcome["report_path"],
        report_data_path=outcome["report_data_path"], images=outcome["images"],
        fields=outcome["fields"], increment=outcome["increment"])


if __name__ == "__main__":
    if json_stdout.requested(sys.argv[1:]):
        # ONE JSON object on stdout on every ending; descriptor 1 is moved to stderr first.
        sys.exit(json_stdout.run_process(
            lambda: json_body(json_stdout.without_flag(sys.argv[1:])),
            lambda text: view_json.build_body(view_json.ERROR, text),
            view_json.dumps))
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
