"""
Pipeline entry point.

Runs one analysis, end to end:

    STEP -> resolve tags -> mesh -> CalculiX input -> solve -> parse -> validate

Usage
-----
    python run.py projects/beam_cantilever run_01
    python run.py projects/beam_cantilever run_02 --reuse-mesh
    python run.py projects/beam_cantilever run_01 --verbose

Options
-------
--reuse-mesh
    Force reuse of the existing mesh even when it is out of date.

    This is not normally needed. A mesh is rebuilt automatically whenever the
    geometry, the tags, the element size or the curvature setting have changed,
    and skipped when they have not - so repeat runs do not re-mesh, and a
    changed configuration cannot silently solve on the old mesh.

    The flag exists for the case where you deliberately want the previous mesh
    despite a change. It warns when it is doing so.

--allow-ambiguous-tags
    Debugging escape hatch. Lets fingerprint resolution pick the closest of
    several candidate faces instead of refusing. Any result produced this way
    is untrustworthy and is labelled as such in the log.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import pipeline_config as cfg  # noqa: E402
from core.logging_setup import PipelineError, get_logger, setup_logging  # noqa: E402
from core.materials import material_loader  # noqa: E402

log = get_logger("run")


# --------------------------------------------------------------------------- #
# Configuration loading
# --------------------------------------------------------------------------- #

def load_config_module(path: Path, name: str) -> ModuleType:
    """Import a standalone .py configuration file by path."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"Configuration file not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PipelineError(f"Could not load configuration file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    if len(step_files) > 1:
        raise PipelineError(
            f"Multiple STEP files in {geometry_dir}: {[p.name for p in step_files]}. "
            f"A project holds exactly one geometry."
        )
    return step_files[0]


def log_sweep_classification(step_path: Path) -> None:
    """
    Run tools/sweep_classifier.py against the run's geometry and log the
    verdict. Purely informational groundwork for a future hex-meshing path -
    this pipeline has no hex-meshing capability today, and this call never
    changes what gets meshed or blocks the run.

    Run as a subprocess rather than imported and called in-process: the
    classifier manages its own Gmsh session (gmsh.initialize()/gmsh.finalize())
    with no awareness of meshing.gmsh_import's shared-session discipline (see
    that module's docstring - it deliberately never calls gmsh.finalize(),
    because pygccx owns the session for the rest of the run). Calling the
    classifier in-process during a run would tear down that shared session out
    from under later meshing/solving stages. A subprocess sidesteps this
    entirely, at the cost of a second Gmsh startup - acceptable for a one-off
    diagnostic check.
    """
    try:
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "tools" / "sweep_classifier.py"), str(step_path)],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            # classify_sweepability() raises PipelineError for anything
            # outside its declared scope (multi-solid geometry, a bad STEP
            # file, ...) - the last traceback line carries that message.
            cause = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown error"
            raise RuntimeError(cause)
        verdict = json.loads(result.stdout)
        status, reason = verdict["status"], verdict["reason"]
    except Exception as exc:
        # Never let a classification failure affect an otherwise-normal run.
        # This is diagnostic-only.
        log.warning("Sweep classification skipped: %s", exc)
        return

    if status == "SWEEPABLE":
        log.info("Sweep classification: SWEEPABLE - %s", reason)
    else:
        log.warning("Sweep classification: %s - %s", status, reason)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def run(
    project_dir: Path,
    run_name: str,
    reuse_mesh: bool = False,
    allow_ambiguous_tags: bool = False,
    export_vtu: bool = True,
    mesh_only: bool = False,
    verbose: bool = False,
    quiet: bool = False,
) -> int:
    project_dir = Path(project_dir).resolve()
    run_dir = project_dir / "runs" / run_name
    results_dir = run_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    import logging as _logging
    pipeline_log = run_dir / f"pipeline_{run_name}.log"
    setup_logging(pipeline_log,
                  level=_logging.ERROR if quiet else _logging.INFO,
                  verbose=verbose)

    log.stage("=" * 70)
    log.stage("FEA PIPELINE - %s / %s", project_dir.name, run_name)
    log.stage("Unit system: %s", cfg.UNIT_SYSTEM)
    log.stage("=" * 70)

    project_config = load_config_module(project_dir / "project_config.py", "project_config")
    run_config = load_config_module(run_dir / "run_config.py", "run_config")

    step_path = find_step_file(project_dir)
    log_sweep_classification(step_path)
    mesh_path = run_dir / "mesh.msh"

    constraints = list(getattr(run_config, "CONSTRAINTS", []))
    loads = list(getattr(run_config, "LOADS", []))
    required_tags = {str(e["target"]).upper() for e in constraints + loads}
    if not required_tags:
        raise PipelineError("The run configuration defines neither constraints nor loads.")

    # The validation block measures displacement over a named entity, which is
    # often not the entity carrying a load or constraint - a UDL case is loaded
    # on the upper face but measured at the free end. It still needs a physical
    # group, or there is no node set to read.
    validation_spec = getattr(run_config, "VALIDATION", None)
    if validation_spec and validation_spec.get("target"):
        required_tags.add(str(validation_spec["target"]).upper())

    element_size = float(
        getattr(run_config, "ELEMENT_SIZE", getattr(project_config, "DEFAULT_ELEMENT_SIZE"))
    )
    curvature_elements = int(getattr(project_config, "CURVATURE_ELEMENTS", 12))
    material_name = str(getattr(run_config, "MATERIAL"))

    material = material_loader.load_material(material_name)

    # ---------------------------------------------------------------- meshing
    from meshing import mesher
    from tagging import fingerprint

    manifest = fingerprint.load_manifest(project_dir / "tagging" / "tag_manifest.json")
    entity_centroids = {
        name.upper(): fingerprint.entry_centroid(entry)
        for name, entry in manifest["tags"].items()
    }

    from meshing import mesh_state

    fingerprint_now = mesh_state.compute_fingerprint(
        step_path=step_path,
        manifest_path=project_dir / "tagging" / "tag_manifest.json",
        element_size=element_size,
        curvature_elements=curvature_elements,
        required_tags=required_tags,
    )
    rebuild, reason = mesh_state.mesh_needs_rebuilding(mesh_path, fingerprint_now)

    if reuse_mesh:
        # An override for debugging, not part of normal use. Staleness is
        # detected automatically, so forcing reuse means deliberately solving
        # on a mesh that may not match the configuration - which is worth
        # saying out loud.
        if not mesh_path.is_file():
            raise PipelineError(
                f"--reuse-mesh was given but no mesh exists at {mesh_path}. "
                f"Run once without the flag first."
            )
        if rebuild:
            log.warning(
                "--reuse-mesh was given, but %s. Solving on a mesh that does NOT "
                "match this configuration. Remove the flag to rebuild it.", reason,
            )
        else:
            log.stage("Reusing the existing mesh: %s.", reason)
    elif rebuild:
        log.stage("--- Meshing stage: %s ---", reason)
        mesher.build_mesh(
            step_path=step_path,
            project_dir=project_dir,
            mesh_path=mesh_path,
            required_tags=required_tags,
            element_size=element_size,
            curvature_elements=curvature_elements,
            allow_ambiguous_tags=allow_ambiguous_tags,
            verbose=verbose,
        )
        mesh_state.save_fingerprint(mesh_path, fingerprint_now)
    else:
        log.stage("--- Meshing stage skipped: %s ---", reason)

    if mesh_only:
        log.stage("Mesh only was requested, so the solver was not run.")
        print()
        print("  Mesh built. Look at it before committing to a solve:")
        print(f"      fea view {project_dir.name} {run_name} --mesh")
        print(f"      fea view {project_dir.name} {run_name} --mesh --quality")
        print()
        print("  Then solve it with:")
        print(f"      fea run {project_dir.name} {run_name} --reuse-mesh")
        print()
        return 0

    # ---------------------------------------------------------------- solving
    from postprocessing import clean_stress, equilibrium, frd_parser, symmetry, validation
    from solving import pygccx_builder, solve_runner

    log.stage("--- Solving stage ---")
    jobname = f"{project_dir.name}_{run_name}"

    with pygccx_builder.create_model(
        ccx_path=cfg.CCX_PATH,
        cgx_path=cfg.CGX_PATH,
        jobname=jobname,
        working_dir=results_dir,
    ) as model:
        pygccx_builder.load_mesh_into_model(model, mesh_path, required_tags, verbose=verbose)
        build_metadata = pygccx_builder.build_model(
            model,
            material=material,
            constraints=constraints,
            loads=loads,
            face_centroids=entity_centroids,
            entity_dims={name.upper(): entry["dim"]
                         for name, entry in manifest["tags"].items()},
        )

        # Captured before the model context closes; needed for validation.
        node_sets = {
            name: list(model.mesh.get_node_set_by_name(name).ids)
            for name in required_tags
        }

        frd_path = solve_runner.solve(model, results_dir, jobname, verbose=verbose, quiet=quiet)

    # ---------------------------------------------------------- postprocessing
    log.stage("--- Post-processing stage ---")
    parsed = frd_parser.parse_frd(frd_path)

    clean_result = clean_stress.compute_clean_stress(
        parsed, node_sets, constraints, element_size
    )
    clean_stress_text = clean_stress.clean_stress_report(clean_result)

    frd_parser.save_results(parsed, results_dir, material=material,
                             clean_stress_text=clean_stress_text)

    if export_vtu:
        from viewing import vtu_export
        vtu_export.frd_to_vtu(frd_path)

    equilibrium_report = equilibrium.check_equilibrium(
        parsed=parsed,
        node_sets=node_sets,
        constraints=constraints,
        loads=build_metadata["loads"],
        manifest_tags={k.upper(): v for k, v in manifest["tags"].items()},
    )

    symmetry_plane = getattr(run_config, "SYMMETRY_PLANE", None)
    symmetry_report_text = ""
    if symmetry_plane:
        symmetry_result = symmetry.check_symmetry(
            parsed=parsed, symmetry_plane=symmetry_plane, element_size=element_size,
        )
        symmetry_report_text = symmetry.symmetry_report(symmetry_result)

    print()
    print(frd_parser.build_summary(parsed, material, clean_stress_text=clean_stress_text))
    if equilibrium_report:
        print(equilibrium_report)
        print()
        (results_dir / "equilibrium.txt").write_text(
            equilibrium_report.lstrip("\n") + "\n", encoding="utf-8"
        )
    if symmetry_report_text:
        print(symmetry_report_text)
        print()
        (results_dir / "symmetry.txt").write_text(
            symmetry_report_text.lstrip("\n") + "\n", encoding="utf-8"
        )

    # ------------------------------------------------------------- validation
    spec = validation_spec
    exit_code = 0
    if spec:
        log.stage("--- Validation stage ---")
        case = str(spec.get("case", "")).lower()
        validators = {
            "cantilever_end_load": validation.validate_cantilever,
            "cantilever_udl": validation.validate_cantilever_udl,
            "nafems_le10": validation.validate_nafems_le10,
        }
        if case not in validators:
            raise PipelineError(
                f"Validation case '{case}' is not implemented. Available cases: "
                f"{', '.join(sorted(validators))}."
            )
        result = validators[case](
            parsed=parsed,
            node_sets=node_sets,
            analytical_spec=spec,
            material=material,
        )
        report = result.report()
        (results_dir / "validation.txt").write_text(report, encoding="utf-8")
        print(report)
        if not result.passed:
            log.error("Validation FAILED. The pipeline ran but the result is not trusted.")
            exit_code = 2
    else:
        log.info("No VALIDATION block in the run configuration; skipping validation.")

    log.stage("Run complete. Outputs in %s", results_dir)

    print("View the results:")
    print(f"  fea view {project_dir.name} {run_name} --results     "
          f"# deformed shape and stress contours")
    print(f"  fea view {project_dir.name} {run_name} --mesh        "
          f"# the mesh, with the boundary-condition groups")
    print(f"  fea view {project_dir.name} {run_name} --paraview    "
          f"# open in ParaView for detailed interrogation")
    print()

    # Last thing on screen, deliberately. A warning several screens up is a
    # warning nobody reads.
    for banner in (equilibrium.equilibrium_banner(equilibrium_report),
                   symmetry.symmetry_banner(symmetry_report_text),
                   frd_parser.yield_banner(parsed, material)):
        if banner:
            print(banner)
            print()

    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one FEA analysis end to end.")
    parser.add_argument("project_dir", type=Path, help="Path to the project directory.")
    parser.add_argument("run_name", type=str, help="Run subdirectory name, e.g. run_01.")
    parser.add_argument("--reuse-mesh", action="store_true",
                        help="Force reuse of the existing mesh even if it is out of "
                             "date. Staleness is detected automatically, so this is "
                             "a debugging override rather than something normally "
                             "needed.")
    parser.add_argument("--allow-ambiguous-tags", action="store_true",
                        help="Debugging only. Permit ambiguous fingerprint matches.")
    parser.add_argument("--no-vtu", action="store_true",
                        help="Skip the ParaView VTU export.")
    parser.add_argument("--mesh-only", action="store_true",
                        help="Build the mesh and stop, without solving.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print full detail to the terminal (raw solver output, "
                             "Gmsh progress, full warnings and tracebacks) instead of "
                             "routing it to the run's own log file only.")
    args = parser.parse_args(argv)

    return run(
        project_dir=args.project_dir,
        run_name=args.run_name,
        reuse_mesh=args.reuse_mesh,
        allow_ambiguous_tags=args.allow_ambiguous_tags,
        export_vtu=not args.no_vtu,
        mesh_only=args.mesh_only,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
    except Exception:  # noqa: BLE001
        # The full traceback always goes to the log file (if one was opened
        # by this point); it is only ALSO printed to the terminal in verbose
        # mode - a hard failure must always be visible with at least a short
        # message, but the traceback body is exactly the kind of noisy
        # detail this project otherwise keeps off the terminal by default.
        log.info("UNEXPECTED ERROR - full traceback follows", exc_info=True)
        print(f"\n{'=' * 70}\nUNEXPECTED ERROR\n{'=' * 70}", file=sys.stderr)
        if "--verbose" in sys.argv:
            traceback.print_exc()
        else:
            print("See the run's own log file for the full traceback, or "
                  "re-run with --verbose.", file=sys.stderr)
        sys.exit(1)
