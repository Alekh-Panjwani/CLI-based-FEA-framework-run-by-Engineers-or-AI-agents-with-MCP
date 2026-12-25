"""
Standalone mesh-build entry point for the new Meshing menu.

Part 1 of the hex-meshing menu-integration restructure (see
MESHING_CONTEXT.txt, a development note kept outside this repository). This module triggers the pipeline's
EXISTING tet/Delaunay mesh-generation code (meshing/mesher.py's own
build_mesh(), which in turn calls meshing/mesh_config.py's
generate_mesh() - completely unmodified, same "ELEMENT ORDER IS NOT
NEGOTIABLE" lock as always) from a new, standalone place: a menu action
tracked explicitly via meshing/mesh_run_state.py, rather than only as a
side effect of run.py's own solve flow.

This does NOT replace or remove run.py's own meshing trigger (its
"--mesh-only" flag and its automatic rebuild-on-stale-config behaviour
via meshing/mesh_state.py are both untouched) - that removal is
explicitly Part 2's job, not this one's. Right now there are
deliberately two paths to the same build_mesh() call: the old one
(inside a run/solve) and this new one (standalone, from the Meshing
menu). Reconciling them is later work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core import run_job, run_layout, run_lock
from core.logging_setup import PipelineError, get_logger
from meshing import mesh_run_state, mesher

log = get_logger(__name__)


def _resolve_run_dir(project_dir: Path, run_name: str) -> Path:
    project_dir = Path(project_dir).resolve()
    run_dir = run_layout.require_existing_run(
        project_dir, run_name, "Create the run first via the existing 'Set up a new run' flow.")
    run_layout.require_current_layout(run_dir)
    return run_dir


def _find_step_file(project_dir: Path) -> Path:
    """Same rule as run.py's own find_step_file: exactly one STEP file
    per project, under geometry/."""
    geometry_dir = Path(project_dir) / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(f"No STEP file in {geometry_dir}.")
    if len(step_files) > 1:
        raise PipelineError(
            f"Multiple STEP files in {geometry_dir}: {[p.name for p in step_files]}. "
            f"A project holds exactly one geometry."
        )
    return step_files[0]


def _required_tags(run_config) -> set[str]:
    """Same derivation run.py's own run() uses: every tag named by this
    run's constraints, loads, or validation target."""
    constraints = list(getattr(run_config, "CONSTRAINTS", []))
    loads = list(getattr(run_config, "LOADS", []))
    required_tags = {str(e["target"]).upper() for e in constraints + loads}

    validation_spec = getattr(run_config, "VALIDATION", None)
    if validation_spec and validation_spec.get("target"):
        required_tags.add(str(validation_spec["target"]).upper())

    return required_tags


def build_run_mesh(
    project_dir: Path,
    run_name: str,
    mesher_type: str,
    element_size: float,
    verbose: bool = False,
    stop: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Build (or rebuild) a run's mesh via the new, standalone Meshing menu
    path, and persist its mesh-state record.

    Args:
        project_dir: Project root.
        run_name: The run to mesh - must already have a run_config.py
            (created via the existing tagging.setup_run flow).
        mesher_type: One of meshing.mesh_run_state.VALID_MESHER_TYPES.
            Only "tet" exists today - hex is Part 3's job.
        element_size: Target element edge length, mm. This OVERRIDES
            whatever ELEMENT_SIZE the run's own run_config.py currently
            holds, for this build only - it does not rewrite
            run_config.py. Reconciling the two (should building via this
            menu also update run_config.py's own ELEMENT_SIZE) is a Part
            2 question, not this one's.
        verbose: Whether Gmsh writes progress to the terminal.
        stop: a mesh stop record, saved in the same write as the build state
            (mesh_run_state.save_state); only the sizing loop passes one.

    Returns:
        The stats dict from meshing.mesher.build_mesh(), plus the
        mesher_type/element_size actually used.

    One writer per run (GM.4.2.a): the build holds the run's lock (core/run_lock.py); a run
    another process writes into is refused with RunLocked before anything is changed. Every
    mesh write passes here or build_run_hex_mesh (the menu, `fea mesh`, the convergence study).
    """
    run_dir = _resolve_run_dir(project_dir, run_name)             # the refusals first, read only
    with run_lock.held(run_dir, run_lock.WHAT_MESH):
        run_job.clear_ended(run_dir)      # an ENDED background job's record goes before a write (GM.4.2.b)
        return _build_run_mesh(project_dir, run_name, mesher_type, element_size, verbose, stop)


def _build_run_mesh(project_dir, run_name, mesher_type, element_size, verbose, stop) -> dict[str, Any]:
    """build_run_mesh under the run's lock."""
    from core.config_loader import load_config_module

    project_dir = Path(project_dir).resolve()
    run_dir = run_layout.require_existing_run(
        project_dir, run_name, "Create the run first via the existing 'Set up a new run' flow.")
    run_layout.require_current_layout(run_dir)
    run_config_path = run_layout.config_file(run_dir)

    if mesher_type not in mesh_run_state.VALID_MESHER_TYPES:
        raise PipelineError(
            f"'{mesher_type}' is not a valid mesher type. Valid: "
            f"{mesh_run_state.VALID_MESHER_TYPES}"
        )

    if mesher_type == mesh_run_state.MESHER_HEX:
        # Before this guard a "hex" request silently built a TET mesh and recorded
        # it as hex. The hex mesher needs its own inputs (division counts and two
        # cross-section curve tags), so it has its own entry point.
        raise PipelineError(
            "build_run_mesh builds tetrahedra only. A hex mesh needs division counts "
            "and the two cross-section curve tags: call build_run_hex_mesh() "
            "(or 'fea mesh <project> <run> --hex')."
        )

    run_config = load_config_module(run_config_path, "run_config")

    from meshing import mesh_state

    inputs = mesh_state.current_fingerprint_for_run(project_dir, run_name)
    step_path = inputs["step_path"]
    manifest_path = inputs["manifest_path"]
    required_tags = inputs["required_tags"]
    mesh_path = run_layout.mesh_file(run_dir)
    if not required_tags:
        raise PipelineError(
            f"{run_config_path} defines neither constraints nor loads - "
            f"nothing to tag/mesh against."
        )
    curvature_elements = mesh_state.live_curvature_elements(project_dir)

    log.info(
        "Building %s mesh for %s/%s: element size %g mm",
        mesher_type, project_dir.name, run_name, element_size,
    )

    stats = mesher.build_mesh(
        step_path=step_path,
        run_dir=run_dir,
        mesh_path=mesh_path,
        required_tags=required_tags,
        element_size=element_size,
        curvature_elements=curvature_elements,
        verbose=verbose,
    )

    # Keep meshing/mesh_state.py's own staleness fingerprint in sync too.
    # run.py calls meshing.mesh_state.check_mesh_current() before every
    # solve, which compares this fingerprint against the run's live
    # inputs and refuses the solve if they disagree - writing it here,
    # via the same current_fingerprint_for_run() derivation that check
    # uses, is what keeps a fresh build from being flagged stale the
    # moment it is written.
    fingerprint_now = mesh_state.compute_fingerprint(
        step_path=step_path,
        manifest_path=manifest_path,
        element_size=element_size,
        curvature_elements=curvature_elements,
        required_tags=required_tags,
    )
    mesh_state.save_fingerprint(mesh_path, fingerprint_now)

    mesh_run_state.save_state(run_dir, mesher_type, element_size, stats, stop=stop)

    return {**stats, "mesher_type": mesher_type, "element_size": element_size}


def build_run_hex_mesh(
    project_dir: Path,
    run_name: str,
    divisions_axial: int,
    divisions_cross_a: int,
    divisions_cross_b: int,
    cross_a_tag: int,
    cross_b_tag: int,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Build (or rebuild) a run's mesh using the guided hex path (Part 3a),
    and persist its mesh-state record.

    A separate function from build_run_mesh() rather than an overload of
    it: hex takes three independent division counts and two already-
    identified cross-section curve tags, not a single element_size - the
    parameter shapes are genuinely different, not a variant of the same
    call.

    Writes meshing/mesh_state.py's staleness fingerprint the same way
    build_run_mesh does above, so the stale-mesh check (run.py calls
    meshing.mesh_state.check_mesh_current() before every solve,
    regardless of mesher type) also covers hex-built meshes. Hex has no
    single element_size/curvature_elements input the way tet does, so
    the fingerprint records the representative average size (the same
    value mesh_state.json itself stores - see save_state's own
    docstring) and curvature_elements=0 as a fixed sentinel, consistent
    for every hex build.

    Args:
        project_dir: Project root.
        run_name: The run to mesh - must already have a run_config.py.
        divisions_axial/divisions_cross_a/divisions_cross_b: Element
            counts along each of the three independent directions.
        cross_a_tag/cross_b_tag: One representative curve tag for each
            cross-section direction, from
            meshing.hex_edge_tagging.tag_cross_sections.
        verbose: Whether Gmsh writes progress to the terminal.

    Returns:
        The stats dict from meshing.hex_mesher.build_hex_mesh(), plus
        mesher_type/element_size (a representative average, see
        mesh_run_state.save_state's own docstring).

    One writer per run (GM.4.2.a): as build_run_mesh, the build holds the run's lock.
    """
    run_dir = _resolve_run_dir(project_dir, run_name)             # the refusals first, read only
    with run_lock.held(run_dir, run_lock.WHAT_MESH):
        run_job.clear_ended(run_dir)      # an ENDED background job's record goes before a write (GM.4.2.b)
        return _build_run_hex_mesh(project_dir, run_name, divisions_axial, divisions_cross_a,
                                   divisions_cross_b, cross_a_tag, cross_b_tag, verbose)


def _build_run_hex_mesh(project_dir, run_name, divisions_axial, divisions_cross_a, divisions_cross_b,
                        cross_a_tag, cross_b_tag, verbose) -> dict[str, Any]:
    """build_run_hex_mesh under the run's lock."""
    from meshing import hex_mesher, mesh_state

    run_dir = _resolve_run_dir(project_dir, run_name)
    project_dir = Path(project_dir).resolve()
    mesh_path = run_layout.mesh_file(run_dir)

    inputs = mesh_state.current_fingerprint_for_run(project_dir, run_name)
    step_path = inputs["step_path"]
    manifest_path = inputs["manifest_path"]
    required_tags = inputs["required_tags"]
    if not required_tags:
        raise PipelineError(
            f"{run_layout.config_file(run_dir)} defines neither constraints nor loads - "
            f"nothing to tag/mesh against."
        )

    log.info(
        "Building hex mesh for %s/%s: axial=%d, cross_a=%d, cross_b=%d",
        project_dir.name, run_name, divisions_axial, divisions_cross_a, divisions_cross_b,
    )

    stats = hex_mesher.build_hex_mesh(
        step_path=step_path,
        mesh_path=mesh_path,
        divisions_axial=divisions_axial,
        divisions_cross_a=divisions_cross_a,
        divisions_cross_b=divisions_cross_b,
        cross_a_tag=cross_a_tag,
        cross_b_tag=cross_b_tag,
        run_dir=run_dir,
        required_tags=required_tags,
        verbose=verbose,
    )

    representative_size = (
        stats["axial_element_size"] + stats["cross_a_element_size"] + stats["cross_b_element_size"]
    ) / 3.0

    fingerprint_now = mesh_state.compute_fingerprint(
        step_path=step_path,
        manifest_path=manifest_path,
        element_size=representative_size,
        curvature_elements=0,
        required_tags=required_tags,
    )
    mesh_state.save_fingerprint(mesh_path, fingerprint_now)

    mesh_run_state.save_state(run_dir, mesh_run_state.MESHER_HEX, representative_size, stats)

    return {**stats, "mesher_type": mesh_run_state.MESHER_HEX, "element_size": representative_size}
