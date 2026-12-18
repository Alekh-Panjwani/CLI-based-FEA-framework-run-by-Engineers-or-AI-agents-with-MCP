"""
Guided hex mesh generation for rectangular sweeps.

Part 3a of the hex-meshing menu-integration restructure. Generalises
tools/hex_transfinite_proof.py's own proven mechanism (transfinite curves
+ recombine + SecondOrderIncomplete, confirmed to produce a clean all-
hex20 second-order mesh on beam_cantilever) from one hard-coded division
count to three independent, user-specified counts (axial, cross-A,
cross-B), and from a hard-coded STEP path to any project/run this menu
action is invoked on.

Does NOT wire the resulting mesh into tag_resolution.py/physical_groups.py
or the real solve flow - Part 3b's job. This module only builds the mesh
and reports element-count stats, matching Milestone 1's own verification
discipline (all-hex, hex20-only, 20 nodes/element).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from core import run_layout
from core.logging_setup import PipelineError, get_logger
from meshing import gmsh_import, rectangular_cross_section
from tools.sweep_classifier import classify_sweepability

log = get_logger(__name__)

# Same gmsh element-type constants as tools/hex_transfinite_proof.py - see
# that module's own comment: gmsh's own elementType numbering, named here
# so the verdict logic reads as intent, not magic numbers.
ELEM_TYPE_TET10 = 11
ELEM_TYPE_HEX20 = 17

# Global Gmsh options build_hex_mesh sets and restores (G6.6.2.a).
_HEX_GLOBAL_OPTIONS = ("Mesh.RecombineAll", "Mesh.ElementOrder", "Mesh.SecondOrderIncomplete")
ELEM_TYPE_HEX27 = 12
ELEM_TYPE_PRISM15 = 13
ELEM_TYPE_PRISM18 = 18
_KNOWN_SOLID_TYPES = {
    ELEM_TYPE_TET10, ELEM_TYPE_HEX20, ELEM_TYPE_HEX27,
    ELEM_TYPE_PRISM15, ELEM_TYPE_PRISM18,
}


def resolve_size_candidates(length: float, target_size: float) -> tuple[int, int]:
    """
    Given a real edge length and a target element size, return the two
    division counts that bracket the exact ratio length/target, ordered
    (closest_to_target, second_choice).

    Worked example (confirmed correct against the spec): length=20mm,
    target=3mm -> floor(20/3)=6 (20/6=3.33mm), ceil(20/3)=7 (20/7=2.857mm).
    2.857mm is closer to 3mm than 3.33mm is, so 7 is primary and 6 is the
    second choice - "closest to target value", not "N+1 from the rounded
    answer".

    Returns:
        (primary_divisions, secondary_divisions). Both are >= 1. If the
        ratio is already a whole number, both candidates are that same
        value (no genuine second choice exists).
    """
    if length <= 0:
        raise PipelineError(f"Edge length must be positive, got {length}.")
    if target_size <= 0:
        raise PipelineError(f"Target element size must be positive, got {target_size}.")

    ratio = length / target_size
    low = max(1, math.floor(ratio))
    high = max(1, math.ceil(ratio))

    if low == high:
        return low, high

    size_low = length / low
    size_high = length / high
    if abs(size_low - target_size) <= abs(size_high - target_size):
        return low, high
    return high, low


def _curve_length(tag: int) -> float:
    import gmsh
    return float(gmsh.model.occ.getMass(1, tag))


def _classify_curves_by_direction(
    cap_faces: list[int],
    side_a_tags: list[int],
    side_b_tags: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Split every boundary curve of the volume's faces into axial /
    cross-A / cross-B, using the rectangle side-tags already identified
    (side_a_tags/side_b_tags each hold BOTH parallel copies of one
    direction, from rectangular_cross_section.detect_rectangle, applied
    to both caps) plus length-based confirmation that axial curves are
    the remaining, longer set - same discipline as
    hex_transfinite_proof.py's own _classify_curves."""
    import gmsh

    surfaces = gmsh.model.getEntities(2)
    all_curves = list({
        c for dim, tag in surfaces
        for c in gmsh.model.getBoundary([(dim, tag)], oriented=False)
    })
    all_tags = [tag for _dim, tag in all_curves]

    cross_a_set = set(side_a_tags)
    cross_b_set = set(side_b_tags)
    cross_all = cross_a_set | cross_b_set

    axial_tags = [tag for tag in all_tags if tag not in cross_all]
    if not axial_tags:
        raise PipelineError(
            "Could not identify any axial curves - every boundary curve was "
            "classified as a cross-section edge."
        )

    axial_lengths = [_curve_length(t) for t in axial_tags]
    cross_lengths = [_curve_length(t) for t in cross_all]
    if min(axial_lengths) <= max(cross_lengths):
        raise PipelineError(
            f"Axial curves (min length {min(axial_lengths):.3f}) are not "
            f"unambiguously longer than cross-section curves (max length "
            f"{max(cross_lengths):.3f}) - refusing an ambiguous classification."
        )

    return axial_tags, sorted(cross_a_set), sorted(cross_b_set)


def build_hex_mesh(
    step_path: Path,
    mesh_path: Path,
    divisions_axial: int,
    divisions_cross_a: int,
    divisions_cross_b: int,
    cross_a_tag: int,
    cross_b_tag: int,
    run_dir: Path,
    required_tags: set[str],
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Generate a hex mesh with the given per-direction division counts.

    Args:
        step_path: The project's STEP geometry.
        mesh_path: Where to write the resulting .msh.
        divisions_axial/divisions_cross_a/divisions_cross_b: Element
            counts along each of the three independent directions.
        cross_a_tag/cross_b_tag: One representative curve tag for each
            cross-section direction, as identified by
            meshing.hex_edge_tagging.tag_cross_sections. Their parallel
            opposite edges are found automatically via
            rectangular_cross_section.detect_rectangle.
        run_dir: The run folder, used to locate the tag manifest -
            same role as mesher.build_mesh()'s own run_dir parameter.
        required_tags: Tag names (FIXED_END, LOAD_FACE, ...) the run
            configuration refers to - same role as mesher.build_mesh()'s
            own required_tags. Part 3a generated hex meshes with ZERO
            physical groups at all (confirmed directly: gmsh.merge()'ing
            a hex-built mesh.msh and calling getPhysicalGroups() returned
            an empty list), because this function never called
            tag_resolution.py/physical_groups.py the way mesher.py's tet
            path always has - a hex mesh could be generated and viewed,
            but never actually solved, since pygccx_builder.
            load_mesh_into_model() requires BODY/FIXED_END/LOAD_FACE
            groups to exist on the mesh it merges. Fixed here by running
            the exact same tag_resolution.resolve_project_tags() ->
            physical_groups.create_physical_groups() sequence
            mesher.build_mesh() already uses for tet, on the same
            geometry, before mesh generation - reusing those modules
            unchanged, not modifying their logic (Part 3b's own standing
            constraint).
        verbose: Whether Gmsh writes progress to the terminal.

    Returns:
        Stats dict: nodes, hex20_elements, entity counts, plus
        entity_tags (matching mesher.build_mesh()'s own stats shape, so
        anything that already reads that key - e.g. cli.py's has_mesh-
        adjacent code, if any - sees the same structure regardless of
        mesher type).

    Raises:
        PipelineError: If the classifier does not report SWEEPABLE, the
            cross-section is not a clean rectangle, the tag manifest is
            missing required tags, or the resulting mesh is not cleanly
            all-hex20.
    """
    step_path = Path(step_path)
    verdict = classify_sweepability(str(step_path))
    if verdict.status != "SWEEPABLE":
        raise PipelineError(
            f"sweep_classifier reported {verdict.status} for {step_path.name}, "
            f"not SWEEPABLE - hex meshing requires a simple prismatic sweep. "
            f"{verdict.reason}"
        )
    cap_faces = list(verdict.cap_faces)

    gmsh = gmsh_import.import_step(step_path, verbose=verbose)
    # The global options this build sets are read BEFORE the try, so the restore in
    # the finally block can never hit an unassigned name and mask the real error.
    prior_options = {name: gmsh.option.getNumber(name) for name in _HEX_GLOBAL_OPTIONS}
    build_ok = False
    try:
        volumes = gmsh.model.getEntities(3)
        if len(volumes) != 1:
            raise PipelineError(f"Expected exactly one volume, found {len(volumes)}.")
        volume_tag = volumes[0][1]

        # A tagged cross-section edge may legitimately belong to EITHER
        # cap - the click-to-tag viewer's own instructions never told the
        # user to click specifically on cap_faces[0], and there is no
        # geometric reason they should have to (both caps' rectangles
        # cover the same two directions). Checking only cap_faces[0]'s own
        # rectangle here rejected a perfectly valid edge tagged on
        # cap_faces[1] instead - confirmed directly against a real failure
        # (beam_cantilever, cap_faces=[1, 2]: cap 1's boundary is curves
        # {1,2,3,4}, cap 2's is {5,6,7,8}; tagging curve 5, on cap 2, was
        # rejected against cap 1's own edge list {1,3,4,2} even though
        # curve 5 is a genuinely valid cross-section edge). Both caps'
        # rectangles are therefore detected up front and the tagged curve
        # is matched against whichever one actually contains it.
        rect_cap0 = rectangular_cross_section.detect_rectangle(cap_faces[0])
        rect_cap1 = rectangular_cross_section.detect_rectangle(cap_faces[1])

        def _side_tags_for(tag: int, rect) -> tuple[list[int], list[int]] | None:
            if tag in rect.side_a_tags:
                return rect.side_a_tags, rect.side_b_tags
            if tag in rect.side_b_tags:
                return rect.side_b_tags, rect.side_a_tags
            return None

        matched = _side_tags_for(cross_a_tag, rect_cap0) or _side_tags_for(cross_a_tag, rect_cap1)
        if matched is None:
            raise PipelineError(
                f"Tagged cross-A curve {cross_a_tag} is not one of either cap's "
                f"rectangle edges (cap {cap_faces[0]}: "
                f"{rect_cap0.side_a_tags + rect_cap0.side_b_tags}, cap {cap_faces[1]}: "
                f"{rect_cap1.side_a_tags + rect_cap1.side_b_tags}). Re-run hex setup "
                f"for this run."
            )
        side_a_tags, side_b_tags_same_cap = matched
        # side_b_tags_same_cap is the OTHER direction on the SAME cap the
        # tagged edge was found on - cross-B must be one of those tags,
        # not merely "some edge on some cap", since a same-cap pairing is
        # what confirms it is genuinely the other, perpendicular direction
        # rather than e.g. an axial edge or the other cap's copy of side_a.
        if cross_b_tag not in side_b_tags_same_cap:
            raise PipelineError(
                f"Tagged cross-B curve {cross_b_tag} is not the OTHER rectangle "
                f"direction from cross-A on the same cap ({side_b_tags_same_cap}). "
                f"Re-run hex setup."
            )
        side_b_tags = side_b_tags_same_cap

        rect = rect_cap0 if cross_a_tag in (rect_cap0.side_a_tags + rect_cap0.side_b_tags) else rect_cap1

        # Extend the tagged cap's rectangle edges to the OTHER cap's
        # matching curves, via shared wall-face connectivity rather than
        # length matching: a length comparison cannot distinguish the two
        # directions on a square cross-section (both 20mm on
        # beam_cantilever), which silently misclassified one cap's curves
        # and produced an inconsistent transfinite volume (confirmed
        # directly: gmsh's generate(3) raised "Incompatible surface ... in
        # transfinite volume" when cross_a != cross_b divisions were used).
        # Each long wall face's own boundary connects exactly one tagged-
        # cap edge to its true opposite on the OTHER cap (plus two axial
        # edges) - that connectivity is unambiguous regardless of edge
        # length.
        other_cap_rect = rect_cap1 if rect is rect_cap0 else rect_cap0

        wall_faces = [
            face_tag for _dim, face_tag in gmsh.model.getEntities(2)
            if face_tag not in cap_faces
        ]
        face_curves = {
            face_tag: {tag for _, tag in gmsh.model.getBoundary([(2, face_tag)], oriented=False)}
            for face_tag in wall_faces
        }

        def _matching_other_cap_edge(tagged_cap_edge: int) -> int:
            for face_tag, curves in face_curves.items():
                if tagged_cap_edge not in curves:
                    continue
                on_other_cap = curves & (set(other_cap_rect.side_a_tags) | set(other_cap_rect.side_b_tags))
                if len(on_other_cap) == 1:
                    return next(iter(on_other_cap))
            raise PipelineError(
                f"Could not find the wall face connecting cap edge {tagged_cap_edge} "
                f"to its opposite on the other cap."
            )

        all_cross_a = list(side_a_tags)
        all_cross_b = list(side_b_tags)
        all_cross_a.extend(_matching_other_cap_edge(e) for e in side_a_tags)
        all_cross_b.extend(_matching_other_cap_edge(e) for e in side_b_tags)

        axial_tags, cross_a_tags, cross_b_tags = _classify_curves_by_direction(
            cap_faces, all_cross_a, all_cross_b,
        )

        for tag in axial_tags:
            gmsh.model.mesh.setTransfiniteCurve(tag, divisions_axial + 1)
        for tag in cross_a_tags:
            gmsh.model.mesh.setTransfiniteCurve(tag, divisions_cross_a + 1)
        for tag in cross_b_tags:
            gmsh.model.mesh.setTransfiniteCurve(tag, divisions_cross_b + 1)

        surfaces = gmsh.model.getEntities(2)
        for dim, tag in surfaces:
            gmsh.model.mesh.setTransfiniteSurface(tag)
            gmsh.model.mesh.setRecombine(dim, tag)

        gmsh.model.mesh.setTransfiniteVolume(volume_tag)

        # Resolve BCs/loads (FIXED_END, LOAD_FACE, ...) against this SAME
        # geometry and create their physical groups, exactly as
        # mesher.build_mesh() already does for tet - reusing
        # tag_resolution.py/physical_groups.py completely unchanged. This
        # must happen before generate(3): physical groups are assigned to
        # geometric entities (faces/edges/the volume), and a group applied
        # to geometry propagates to whichever elements/nodes end up on it
        # once the mesh exists, the same way it always has for tet. Without
        # this call, Part 3a's hex mesh files carried zero physical groups
        # at all (confirmed directly against a real hex-built mesh.msh) -
        # a mesh that could be generated and viewed, but never solved,
        # since pygccx_builder.load_mesh_into_model() requires BODY plus
        # every required tag's own group to exist on the merged mesh.
        from meshing import tag_resolution
        from meshing import physical_groups as physical_groups_module

        entity_tags = tag_resolution.resolve_project_tags(gmsh, run_dir, required_tags)
        physical_groups_module.create_physical_groups(gmsh, entity_tags)

        # Global Gmsh options: put back in the finally block below (G6.6.2.a).
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)

        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)

        Path(mesh_path).parent.mkdir(parents=True, exist_ok=True)
        # WINDOWS-UNTESTED [W-028]: Gmsh API calls that take a Windows path as a string (gmsh.model.occ.importShapes for the STEP file, gmsh.write for the mesh file) accept backslashes, folders with spaces and short 8.3 names exactly as on macOS, and the millimetre setting applied before the import holds: verified headless on Windows Server 2025 and 2022 (T08, T10 and T12, runs 5 to 7): the pipeline's own import_step gave the 20 x 20 x 400 mm bounding box, its own tet mesh writing (meshing/mesh_config.py) and its own hex mesh writing (meshing/hex_mesher.py) wrote meshes into a folder with a space, and the hex mesh equals the Mac's after CRLF is converted to LF (Gmsh writes CRLF on Windows); a project folder whose name contains accented letters and two Japanese characters also worked (T13, run 8: STEP import, tet mesh writing, the run and the results), and very long paths are untested | RISK: HIGH | VERIFY: try a path longer than 200 characters
        # The mesh is written to a temporary file next to its final place and moved
        # over mesh.msh ONLY after the all-HEX20 check below has passed, so a failed
        # build never leaves a bad mesh next to the state files of the previous one.
        building_path = run_layout.mesh_building_for_mesh(mesh_path)
        gmsh.write(str(building_path))

        elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)
        counts_by_type: dict[int, int] = {}
        for etype, tags in zip(elem_types, elem_tags):
            counts_by_type[int(etype)] = len(tags)

        hex20_count = counts_by_type.get(ELEM_TYPE_HEX20, 0)
        other_counts = {
            t: n for t, n in counts_by_type.items()
            if t != ELEM_TYPE_HEX20
        }
        unknown_count = sum(n for t, n in counts_by_type.items() if t not in _KNOWN_SOLID_TYPES)
        all_hex_only = hex20_count > 0 and not other_counts

        hex20_nodes_per_element = None
        if hex20_count:
            _, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(ELEM_TYPE_HEX20)
            hex20_nodes_per_element = num_nodes

        if not all_hex_only or hex20_nodes_per_element != 20:
            raise PipelineError(
                f"Hex mesh generation did not produce a clean all-hex20 mesh: "
                f"hex20={hex20_count}, other element type counts={other_counts}, "
                f"unknown={unknown_count}, nodes/hex={hex20_nodes_per_element}."
            )

        # The check passed: only now does the new mesh replace the old one.
        # WINDOWS-UNTESTED [W-038]: the new mesh replaces mesh.msh with os.replace(): on Windows this fails with PermissionError if another program (for example a Gmsh window showing the old mesh, or an antivirus scanner) holds mesh.msh open, whereas macOS replaces it regardless; the failure propagates as an error and the old mesh stays in place | RISK: LOW | VERIFY: on a real Windows machine open the run's mesh.msh in Gmsh, run a hex build for that run, and confirm it stops with a clear PermissionError and leaves the old mesh intact (and builds normally once the window is closed)
        os.replace(building_path, Path(mesh_path))

        node_tags, _, _ = gmsh.model.mesh.getNodes()

        axial_length = _curve_length(axial_tags[0])
        cross_a_size = rect.side_a_length / divisions_cross_a if cross_a_tag in rect.side_a_tags else rect.side_b_length / divisions_cross_a
        cross_b_size = rect.side_b_length / divisions_cross_b if cross_b_tag in rect.side_b_tags else rect.side_a_length / divisions_cross_b
        axial_size = axial_length / divisions_axial

        log.info(
            "Built hex mesh: %d nodes, %d HEX20 elements (axial=%d, cross_a=%d, "
            "cross_b=%d)",
            len(node_tags), hex20_count, divisions_axial, divisions_cross_a,
            divisions_cross_b,
        )

        build_ok = True
        return {
            "nodes": len(node_tags),
            "hex20_elements": hex20_count,
            "divisions_axial": divisions_axial,
            "divisions_cross_a": divisions_cross_a,
            "divisions_cross_b": divisions_cross_b,
            "axial_element_size": axial_size,
            "cross_a_element_size": cross_a_size,
            "cross_b_element_size": cross_b_size,
            "entity_tags": entity_tags,
        }
    finally:
        # A failed build leaves no half-written temporary mesh behind.
        try:
            run_layout.mesh_building_for_mesh(mesh_path).unlink(missing_ok=True)
        except OSError:
            pass
        # Restore the shared session's options (a later tet mesh in this process
        # must not inherit RecombineAll=1). A failed restore is loud when the build
        # itself succeeded (hard rule 13); when the build already raised, that
        # original error stays and the restore failure is only logged.
        try:
            for name, value in prior_options.items():
                gmsh.option.setNumber(name, value)
        except Exception as restore_exc:  # noqa: BLE001
            if build_ok:
                gmsh_import.finalize_gmsh()
                raise PipelineError(
                    f"The hex mesh was built, but the Gmsh options {list(prior_options)} "
                    f"could not be restored ({restore_exc}). A later mesh in this process "
                    "could inherit hex settings; the result is not trusted."
                ) from restore_exc
            log.warning("Could not restore the Gmsh options %s after a failed hex build: %s",
                        list(prior_options), restore_exc)
        gmsh_import.finalize_gmsh()
