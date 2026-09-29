"""
Rectangle detection for a sweep's cross-section.

Part 3a of the hex-meshing menu-integration restructure. Hex meshing is
scoped strictly to rectangular cross-sections for now (a circle needs an
O-grid pattern, an arbitrary shape needs full manual decomposition - both
deliberately deferred, later work). This module answers exactly one
question: given one of sweep_classifier.classify_sweepability()'s own
reported cap faces, does its boundary resolve to a clean rectangle - four
edges, two pairs of equal, parallel, perpendicular lengths?

tools/sweep_classifier.py itself does not answer this - it only proves
sweepability (two parallel planar caps, walls whose normal stays
perpendicular to the axis) and reports cap/wall FACE tags, not the cross-
section's edges or their shape. Nothing in the codebase performs this
check yet, so it is built fresh here, reusing this project's existing
conventions: gmsh.model.occ.getMass(1, tag) for an edge's length (the
same call tagging/fingerprint.py's compute_edge_fingerprint and
tools/hex_transfinite_proof.py's _curve_length both already use - there is
no separate getLength API in use anywhere in this codebase), and
gmsh.model.getDerivative for a tangent direction, matching
compute_edge_fingerprint's own approach exactly.

A closed 4-edge planar loop is a rectangle exactly when, walked in order,
each edge's length matches its opposite (not its neighbour) and each pair
of adjacent edges is perpendicular. Both checks are necessary: a rhombus
has two pairs of equal opposite lengths but is not a rectangle unless its
angles are also 90 degrees; four right angles alone permit a shape that
isn't closed correctly unless paired with the opposite-length check.
Ordering by shared vertices (rather than assuming the tag order returned
by getBoundary is already a walk) is required because OCC does not
promise boundary curves come back in perimeter order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gmsh

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

ANGLE_TOL_DEG = 2.0
LENGTH_REL_TOL = 0.02


@dataclass
class RectangleEdges:
    """The two distinct edge directions of a detected rectangular
    cross-section. Each side of the rectangle has two parallel copies
    (e.g. left/right, top/bottom); `side_a_tags`/`side_b_tags` each hold
    both members of one such pair, so a caller can present either one
    for click-tagging and still recognise its opposite automatically."""
    side_a_tags: list[int]
    side_a_length: float
    side_b_tags: list[int]
    side_b_length: float


def _edge_length(tag: int) -> float:
    return float(gmsh.model.occ.getMass(1, tag))


def _edge_endpoints(tag: int) -> tuple[int, int]:
    boundary = gmsh.model.getBoundary([(1, tag)], oriented=False, combined=False)
    points = sorted({t for _, t in boundary})
    if len(points) != 2:
        raise PipelineError(
            f"Edge {tag} has {len(points)} endpoint(s), not 2 - not a simple "
            f"straight/curved segment between two vertices."
        )
    return points[0], points[1]


def _walk_loop(edge_tags: list[int]) -> list[int]:
    """Order 4 edges into a perimeter walk by shared endpoints. Raises if
    they do not form a single closed loop (e.g. a gap, a branch, or more
    than one disconnected piece)."""
    endpoints = {tag: _edge_endpoints(tag) for tag in edge_tags}

    ordered = [edge_tags[0]]
    used = {edge_tags[0]}
    current_point = endpoints[edge_tags[0]][1]
    start_point = endpoints[edge_tags[0]][0]

    while len(ordered) < len(edge_tags):
        next_edge = None
        for tag in edge_tags:
            if tag in used:
                continue
            a, b = endpoints[tag]
            if a == current_point or b == current_point:
                next_edge = tag
                current_point = b if a == current_point else a
                break
        if next_edge is None:
            raise PipelineError(
                "Cross-section boundary curves do not form a single closed "
                "loop (a gap or branch was found) - not a clean rectangle."
            )
        ordered.append(next_edge)
        used.add(next_edge)

    if current_point != start_point:
        raise PipelineError(
            "Cross-section boundary curves do not close back to their "
            "starting point - not a clean rectangle."
        )
    return ordered


def _tangent_at_midpoint(dim: int, tag: int) -> list[float]:
    lower, upper = gmsh.model.getParametrizationBounds(dim, tag)
    u_mid = (lower[0] + upper[0]) / 2.0
    derivative = list(gmsh.model.getDerivative(dim, tag, [u_mid]))
    magnitude = math.sqrt(sum(float(d) ** 2 for d in derivative))
    if magnitude == 0.0:
        raise PipelineError(f"Edge {tag} has a degenerate (zero-magnitude) tangent.")
    return [float(d) / magnitude for d in derivative]


def _angle_deg(a: list[float], b: list[float]) -> float:
    dot = max(-1.0, min(1.0, abs(sum(x * y for x, y in zip(a, b)))))
    return math.degrees(math.acos(dot))


def detect_rectangle(cap_face_tag: int) -> RectangleEdges:
    """
    Check whether one cap face's boundary is a clean rectangle.

    Args:
        cap_face_tag: One of sweep_classifier's own reported cap_faces
            tags, for the current Gmsh session's already-imported/
            synchronised geometry.

    Returns:
        The two distinct side lengths/tags, in no particular order (A/B
        is just a label at this point - which physical rectangle side a
        caller then treats as "cross-A" vs "cross-B" is up to the
        click-tagging step, not decided here).

    Raises:
        PipelineError: If the cap's boundary is not exactly 4 straight
            edges, does not close into a single loop, its opposite sides
            are not equal length, or its adjacent sides are not
            perpendicular - naming exactly which check failed, per the
            standing "refuse cleanly, do not guess" requirement.
    """
    boundary = gmsh.model.getBoundary([(2, cap_face_tag)], oriented=False, combined=False)
    edge_tags = sorted({tag for dim, tag in boundary})

    if len(edge_tags) != 4:
        raise PipelineError(
            f"Cap face {cap_face_tag}'s cross-section has {len(edge_tags)} "
            f"boundary edge(s), not 4 - only rectangular cross-sections are "
            f"supported for guided hex setup today."
        )

    ordered = _walk_loop(edge_tags)
    lengths = [_edge_length(tag) for tag in ordered]

    # Opposite edges in the walk are indices (0, 2) and (1, 3).
    len_0, len_1, len_2, len_3 = lengths
    if abs(len_0 - len_2) / max(len_0, len_2, 1e-12) > LENGTH_REL_TOL:
        raise PipelineError(
            f"Cap face {cap_face_tag}'s cross-section is not a rectangle: "
            f"opposite edges {ordered[0]} and {ordered[2]} have lengths "
            f"{len_0:.4f} mm and {len_2:.4f} mm, which do not match."
        )
    if abs(len_1 - len_3) / max(len_1, len_3, 1e-12) > LENGTH_REL_TOL:
        raise PipelineError(
            f"Cap face {cap_face_tag}'s cross-section is not a rectangle: "
            f"opposite edges {ordered[1]} and {ordered[3]} have lengths "
            f"{len_1:.4f} mm and {len_3:.4f} mm, which do not match."
        )

    tangents = [_tangent_at_midpoint(1, tag) for tag in ordered]
    for i in range(4):
        angle = _angle_deg(tangents[i], tangents[(i + 1) % 4])
        if abs(90.0 - angle) > ANGLE_TOL_DEG:
            raise PipelineError(
                f"Cap face {cap_face_tag}'s cross-section is not a rectangle: "
                f"adjacent edges {ordered[i]} and {ordered[(i + 1) % 4]} meet "
                f"at {angle:.2f} deg, not 90 deg."
            )

    return RectangleEdges(
        side_a_tags=[ordered[0], ordered[2]],
        side_a_length=(len_0 + len_2) / 2.0,
        side_b_tags=[ordered[1], ordered[3]],
        side_b_length=(len_1 + len_3) / 2.0,
    )


def axial_length_of(cap_faces: list[int]) -> float:
    """
    Length of one representative axial edge (an edge connecting the two
    caps, lying on neither cap's own rectangle boundary).

    Args:
        cap_faces: BOTH of the sweep classifier's reported cap face tags -
            an axial edge is defined as excluding both caps' boundary
            curves, not just one; a single cap's own curves span only
            half of the excluded set (confirmed directly: on
            beam_cantilever, excluding only one 20mm cap's 4 curves left
            the other cap's 4 own 20mm curves in the candidate set
            alongside the true 400mm axial ones, until this was fixed to
            take both caps).

    Assumes the current Gmsh session already has the geometry imported/
    synchronised, same precondition as detect_rectangle.
    """
    cap_curve_tags: set[int] = set()
    for face_tag in cap_faces:
        cap_curve_tags.update(tag for _, tag in gmsh.model.getBoundary([(2, face_tag)], oriented=False))

    all_curves = {
        curve_tag for dim, face_tag in gmsh.model.getEntities(2)
        for _d, curve_tag in gmsh.model.getBoundary([(dim, face_tag)], oriented=False)
    }
    axial_candidates = sorted(all_curves - cap_curve_tags)
    if not axial_candidates:
        raise PipelineError(
            "Could not identify an axial edge - every boundary curve lies on "
            "one of the two caps' own rectangle boundaries."
        )
    return _edge_length(axial_candidates[0])
