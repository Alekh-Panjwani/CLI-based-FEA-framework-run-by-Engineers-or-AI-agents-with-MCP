"""
Peak stress away from boundary conditions.

WHY THIS EXISTS
---------------
Stress within roughly one characteristic dimension of a constrained face is a
local artefact of how the boundary condition is applied, not a physical
result - build_summary has said so in a plain-text note since v1. But the
number printed as the headline "Max von Mises" is the unfiltered peak, which
routinely sits exactly there. The pipeline was telling the reader not to trust
the number it was showing them as the main result.

This adds a second figure: peak von Mises among nodes that are NOT within a
local exclusion radius of any constrained node. That is the number actually
worth quoting when judging whether a design is close to yield away from an
idealised support.

SCOPE, DELIBERATELY
--------------------
Only CONSTRAINTS are excluded, not loaded faces. A stress concentration right
under an applied load can be a real feature of the design, not only a
modelling artefact, and folding it into the same exclusion as constraints
would risk hiding a genuine result. If a real part later shows that loaded
faces need the same treatment, that is a separate, deliberate change - not
folded in here.

CHARACTERISTIC DIMENSION - REVISION HISTORY
--------------------------------------------
v1 used ONE exclusion radius per constrained node SET: the diagonal of that
set's own bounding box. This broke on NAFEMS LE10 in real use: LE10's OUTER
and OUTER_MIDLINE constraints trace curves running most of the way around the
plate, so their bounding-box diagonal is essentially the whole model's
diagonal, and every node in the model was "within" that radius of the
constraint. The check reported nothing usable on exactly the case it most
needed to handle.

v2 (this version) gives each constrained NODE its own local radius instead of
one radius for the whole set. A node's local radius is based on how close its
nearest few neighbours WITHIN THE SAME CONSTRAINED SET are - not the set's
overall span. A ring-shaped constraint like LE10's OUTER then excludes a thin
band that follows the ring, because each point's neighbours along the ring
are close by, even though the ring as a whole reaches across the entire part.
A compact constraint (a fixed end face) behaves as before, since local
neighbour spacing there is the same order of magnitude as the old bounding-box
approach gave for a small, compact set.

The median of the few nearest neighbour distances is used, not just the
single closest, so one unusually close pair of mesh nodes (a seam, a slightly
irregular element) does not swing an entire node's exclusion radius down to
near zero.

A constrained set too small to have a meaningful local spacing (a single
node, as in a pilot node for a distributing coupling per 02_ARCHITECTURE.txt)
falls back to a floor of twice the mesh's element_size, for the same reason
as before: a fixed mm floor would either do nothing on a finer mesh or
over-exclude on a coarser one, so the floor scales with the mesh actually in
use rather than an arbitrary constant.
"""

from typing import Any

import numpy as np

from core.logging_setup import get_logger

log = get_logger(__name__)

MINIMUM_EXCLUSION_RADIUS_FACTOR = 2.0
"""Multiplier on element_size, used as the exclusion-radius floor when a
constrained node has too few neighbours within its own set to give a
meaningful local spacing (chiefly a single-node pilot point). See module
docstring for why this scales with the mesh rather than being a fixed mm
value."""

NEIGHBOURS_FOR_LOCAL_SPACING = 4
"""How many nearest same-set neighbours contribute to a node's local
spacing estimate. The MEDIAN of these distances is used, not the single
nearest, so one unusually close pair of nodes does not dominate."""


def _local_radii(coordinates: np.ndarray, rows: list[int],
                  element_size: float) -> np.ndarray:
    """
    Per-point exclusion radius for a constrained node set.

    Args:
        coordinates: (n, 3) array of ALL model node coordinates.
        rows: Row indices into `coordinates` for the members of this
            constrained set (already resolved from node id to array index).
        element_size: Used for the floor when a point has too few same-set
            neighbours to estimate local spacing from.

    Returns:
        (len(rows),) array of exclusion radii, one per member, in the same
        order as `rows`.
    """
    floor = MINIMUM_EXCLUSION_RADIUS_FACTOR * element_size

    if len(rows) < 2:
        # A single-point set has no internal spacing to measure at all.
        return np.full(len(rows), floor)

    pts = coordinates[rows]
    k = min(NEIGHBOURS_FOR_LOCAL_SPACING, len(rows) - 1)

    radii = np.empty(len(rows))
    for i in range(len(rows)):
        distances = np.linalg.norm(pts - pts[i], axis=1)
        distances[i] = np.inf  # exclude the point itself
        nearest_k = np.partition(distances, k - 1)[:k]
        radii[i] = max(float(np.median(nearest_k)), floor)

    return radii


def compute_clean_stress(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    element_size: float,
) -> dict[str, Any] | None:
    """
    Find peak von Mises stress excluding nodes near any constrained node.

    Args:
        parsed: Output of frd_parser.parse_frd. Needs "mises" and
            "coordinates" - both absent means nothing to compute.
        node_sets: Tag name (uppercase) -> list of node ids, the same mapping
            equilibrium.check_equilibrium takes.
        constraints: Constraint definitions, the same list
            equilibrium.check_equilibrium takes. Each entry's "target" names a
            key in node_sets.
        element_size: The mesh's target element size, mm, from the same run
            configuration mesh_config.configure_mesh used. Sets the exclusion
            radius floor for constrained nodes with too few same-set
            neighbours to estimate local spacing from (see module docstring).

    Returns:
        None if the inputs needed are unavailable (no stress result, no
        coordinates, or no constraints to exclude around - reported as
        nothing to say, not as an error, matching check_yield's pattern for
        missing data).

        Otherwise a dict:
            peak_clean       float, MPa. NaN if every node was excluded.
            peak_clean_node  int or None. Node id of the clean peak.
            peak_unfiltered  float, MPa. The existing whole-model peak.
            excluded_count   int. Nodes excluded as too close to a constraint.
            total_count      int. Nodes considered in total.
            all_excluded     bool. True if no node survived the exclusion -
                              the model is small enough, or the constraints
                              cover enough of it, that no "away from a BC"
                              region exists.

    Raises:
        ValueError: If element_size is not positive.
    """
    if "mises" not in parsed or "coordinates" not in parsed:
        return None
    if not constraints:
        return None
    if element_size <= 0:
        raise ValueError(f"element_size must be positive, got {element_size}")

    node_ids = parsed["node_ids"]
    coordinates = parsed["coordinates"]
    mises = parsed["mises"]
    index_of = {int(n): i for i, n in enumerate(node_ids)}

    excluded = np.zeros(len(node_ids), dtype=bool)
    any_constraint_used = False

    for entry in constraints:
        name = str(entry["target"]).upper()
        members = node_sets.get(name)
        if not members:
            continue

        rows = [index_of[int(n)] for n in members if int(n) in index_of]
        if not rows:
            continue
        any_constraint_used = True

        radii = _local_radii(coordinates, rows, element_size)

        # A node in the whole model is excluded if it lies within ITS
        # nearby constrained point's own local radius - not one shared
        # radius for the whole set.
        for row, radius in zip(rows, radii):
            distances = np.linalg.norm(coordinates - coordinates[row], axis=1)
            excluded |= distances <= radius

    if not any_constraint_used:
        # Every constraint's target was missing from node_sets, or empty.
        # Nothing to report - this is a data-availability gap, not a result.
        return None

    total_count = len(node_ids)
    excluded_count = int(excluded.sum())
    kept = ~excluded

    peak_unfiltered = float(np.max(mises))

    if not np.any(kept):
        return {
            "peak_clean": float("nan"),
            "peak_clean_node": None,
            "peak_unfiltered": peak_unfiltered,
            "excluded_count": excluded_count,
            "total_count": total_count,
            "all_excluded": True,
        }

    kept_mises = mises[kept]
    kept_node_ids = node_ids[kept]
    idx = int(np.argmax(kept_mises))

    return {
        "peak_clean": float(kept_mises[idx]),
        "peak_clean_node": int(kept_node_ids[idx]),
        "peak_unfiltered": peak_unfiltered,
        "excluded_count": excluded_count,
        "total_count": total_count,
        "all_excluded": False,
    }


def clean_stress_report(result: dict[str, Any] | None) -> str:
    """
    Text block for build_summary. Empty string if there is nothing to add.

    Placed directly after the existing "Max von Mises" line and before the
    existing mesh-dependence note, which this figure is a direct answer to.
    """
    if result is None:
        return ""

    if result["all_excluded"]:
        return (
            "\n"
            "Peak away from constraints : not available - every node fell within\n"
            "                              a local exclusion radius of a\n"
            "                              constraint. The model is too small, or\n"
            "                              too fully constrained, for a region away\n"
            "                              from a boundary condition to exist."
        )

    return (
        f"\n"
        f"Peak away from constraints : {result['peak_clean']:.6g} MPa at node "
        f"{result['peak_clean_node']}\n"
        f"                              ({result['excluded_count']} of "
        f"{result['total_count']} nodes excluded as within a local exclusion\n"
        f"                              radius of a constraint)"
    )
