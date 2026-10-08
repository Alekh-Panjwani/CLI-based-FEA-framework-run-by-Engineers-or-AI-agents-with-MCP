"""
Symmetry check: does a genuinely symmetric run actually produce a symmetric
result?

WHY THIS MATTERS
-----------------
Equilibrium, yield and clean-stress all verify internal consistency, but each
can still miss a real class of bug: a tagging error, a meshing asymmetry, or
an accidentally-offset load that happens to still balance force and moment
globally, converge cleanly, and stay under yield - while being visibly,
obviously wrong if you looked at the result next to a mirror image of itself.

This is opt-in, per run, via a declared symmetry_plane ("XY", "YZ" or "XZ" -
the coordinate plane the geometry, constraints and load are all symmetric
about). A symmetric geometry with a deliberately asymmetric load is a
legitimate, correct case, so this check only ever runs when the person doing
the run says it should apply.

TWO SEPARATE DIAGNOSTICS
--------------------------
1. Mirror-pair coverage: for every mesh node, is there an actual node close
   to its geometric mirror point? A low coverage means the mesh itself is not
   symmetric enough for the residual below to mean much - a finding about the
   MESH, not the physics.
2. Residual: for the nodes that DID pair up, how far apart are their
   (correctly mirrored) displacement and stress values? A high residual on a
   well-paired mesh means the PHYSICS looks asymmetric - a tagging error, an
   off-plane load, or similar.

WARNING ONLY
-------------
Never blocks a run or invalidates a result outright, the same posture the
offset sanity-check already takes in tagging/setup_run.py. A near-symmetric
but not perfectly modelled case is a legitimate result, only worth a second
look.

TOLERANCE - FIRST-PASS HEURISTIC
----------------------------------
No real symmetric test case existed to calibrate against when this was
written. RESIDUAL_RELATIVE_TOLERANCE reuses the same relative-tolerance-
with-floor style equilibrium.py already applies to force/moment, adapted to
displacement/stress. This requires calibration against real symmetric runs,
exactly like the offset warning's own 2x-characteristic-size threshold did
before real numbers existed to check it against (see 07_VALIDATION_STATUS.txt).
"""

from typing import Any

import numpy as np

from core.logging_setup import get_logger

log = get_logger(__name__)

PAIR_TOLERANCE_FACTOR = 0.25
"""A mesh node pairs with its mirror point only if an actual node lies
within this many element_size units of it. Loose enough to tolerate an
unstructured mesh's natural asymmetry in exactly WHERE nodes fall, tight
enough that a node from a genuinely different feature is not mistaken for
a mirror partner."""

RESIDUAL_RELATIVE_TOLERANCE = 0.05
"""A mirrored pair's difference above this fraction of the reference
magnitude (see _reference_magnitude) is reported as a WARNING. First-pass
heuristic - see module docstring."""

DISPLACEMENT_ABSOLUTE_FLOOR = 1e-4
"""Displacement residuals below this many mm are numerical noise, not
asymmetry - mirrors equilibrium.py's ABSOLUTE_FLOOR pattern."""

STRESS_ABSOLUTE_FLOOR = 1e-2
"""Von Mises residuals below this many MPa are numerical noise, not
asymmetry. Stress has its own floor since it is a different unit to
displacement, the same reasoning equilibrium.py gives for keeping a
separate MOMENT_ABSOLUTE_FLOOR alongside its force floor."""

PLANES = {
    "XY": 2,  # mirrors z -> -z
    "YZ": 0,  # mirrors x -> -x
    "XZ": 1,  # mirrors y -> -y
}
"""Maps a declared symmetry plane to the coordinate index that flips sign
across it. "XY" names the plane spanned by the x and y axes, i.e. z = 0 -
matching how the offset question's own axis choices are named."""


def _mirror_coordinates(coordinates: np.ndarray, axis: int) -> np.ndarray:
    mirrored = coordinates.copy()
    mirrored[:, axis] *= -1.0
    return mirrored


def _find_mirror_pairs(coordinates: np.ndarray, axis: int,
                       tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """
    For every node, find its nearest actual neighbour to its geometric
    mirror point, within tolerance.

    Returns:
        (rows, partner_rows) - equal-length arrays of row indices into
        `coordinates`. rows[i] pairs with partner_rows[i]. A node with no
        neighbour within tolerance is simply absent from `rows`.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(coordinates)
    mirrored = _mirror_coordinates(coordinates, axis)
    distances, partner_of = tree.query(mirrored, k=1)

    paired = distances <= tolerance
    rows = np.nonzero(paired)[0]
    partner_rows = partner_of[paired]
    return rows, partner_rows


def _reference_magnitude(values: np.ndarray, floor: float) -> float:
    """
    A sensible denominator for a relative residual: the typical (median
    absolute) magnitude of the quantity being compared, with a floor so a
    near-zero field does not produce a meaninglessly huge relative error -
    the same reasoning equilibrium.py's own RELATIVE_TOLERANCE/ABSOLUTE_FLOOR
    pair applies, adapted from "the applied load" (one number) to "a whole
    field of per-node values" (no single obvious scale), so the median
    magnitude actually present is used instead.
    """
    magnitude = float(np.median(np.abs(values))) if len(values) else 0.0
    return max(magnitude, floor)


def check_symmetry(
    parsed: dict[str, Any],
    symmetry_plane: str,
    element_size: float,
) -> dict[str, Any] | None:
    """
    Compare mirrored pairs of mesh nodes for a declared symmetry plane.

    Args:
        parsed: Output of frd_parser.parse_frd. Needs "coordinates",
            "displacement" and, optionally, "mises".
        symmetry_plane: One of "XY", "YZ", "XZ".
        element_size: The mesh's target element size, mm - sets the mirror-
            pairing search tolerance (see PAIR_TOLERANCE_FACTOR).

    Returns:
        None if node coordinates are unavailable (nothing to compute,
        matching compute_clean_stress()'s pattern for missing data).
        Otherwise a dict with the raw numbers this check produced - the
        caller (run.py) is responsible for turning it into report text,
        the same split equilibrium.check_equilibrium() and its callers use.
    """
    if "coordinates" not in parsed:
        return None

    axis = PLANES[symmetry_plane]
    coordinates = parsed["coordinates"]
    displacement = parsed["displacement"]

    tolerance = PAIR_TOLERANCE_FACTOR * element_size
    rows, partner_rows = _find_mirror_pairs(coordinates, axis, tolerance)

    total_count = len(coordinates)
    coverage_percent = 100.0 * len(rows) / total_count if total_count else 0.0

    if len(rows) == 0:
        return {
            "plane": symmetry_plane,
            "coverage_percent": coverage_percent,
            "total_count": total_count,
            "paired_count": 0,
            "displacement_residual_percent": None,
            "mises_residual_percent": None,
            "passed": None,
        }

    # Mirror the displacement vector correctly for the declared plane: the
    # component PERPENDICULAR to the plane (the same axis that flips a
    # coordinate) must be equal and OPPOSITE between a pair; the two
    # components IN the plane must be equal (same sign). Flipping the sign
    # of the perpendicular component of one side before differencing turns
    # both cases into a plain equality check.
    a = displacement[rows].copy()
    b = displacement[partner_rows].copy()
    b[:, axis] *= -1.0
    displacement_diff = np.linalg.norm(a - b, axis=1)

    displacement_reference = _reference_magnitude(
        np.linalg.norm(displacement[rows], axis=1), DISPLACEMENT_ABSOLUTE_FLOOR
    )
    displacement_residual_percent = 100.0 * float(np.median(displacement_diff)) / displacement_reference

    mises_residual_percent = None
    if "mises" in parsed:
        mises = parsed["mises"]
        mises_diff = np.abs(mises[rows] - mises[partner_rows])
        mises_reference = _reference_magnitude(mises[rows], STRESS_ABSOLUTE_FLOOR)
        mises_residual_percent = 100.0 * float(np.median(mises_diff)) / mises_reference

    residuals = [displacement_residual_percent]
    if mises_residual_percent is not None:
        residuals.append(mises_residual_percent)
    worst_residual_percent = max(residuals)

    passed = worst_residual_percent <= 100.0 * RESIDUAL_RELATIVE_TOLERANCE

    log.info(
        "Symmetry (about %s): %d/%d nodes paired (%.1f%%), displacement residual "
        "%.3f%%%s -> %s",
        symmetry_plane, len(rows), total_count, coverage_percent,
        displacement_residual_percent,
        f", mises residual {mises_residual_percent:.3f}%" if mises_residual_percent is not None else "",
        "within tolerance" if passed else "WARNING",
    )

    return {
        "plane": symmetry_plane,
        "coverage_percent": coverage_percent,
        "total_count": total_count,
        "paired_count": len(rows),
        "displacement_residual_percent": displacement_residual_percent,
        "mises_residual_percent": mises_residual_percent,
        "passed": passed,
    }


def symmetry_report(result: dict[str, Any] | None) -> str:
    """
    Text block for the terminal/summary, following the same style as
    equilibrium.py's check_equilibrium() report text.

    Returns an empty string if there is nothing to say (no result, or no
    coordinates were available to compute one).
    """
    if result is None:
        return ""

    lines = [
        "",
        "SYMMETRY",
        "-" * 60,
        f"Declared symmetric about the {result['plane']} plane. A tagging error,",
        "meshing asymmetry or off-plane load can still balance force and moment",
        "globally while being visibly asymmetric in the actual result - this",
        "check catches that failure mode, which nothing else here does.",
        "",
        f"{'Mirror-pair coverage':<26} {result['coverage_percent']:.1f}% "
        f"({result['paired_count']} of {result['total_count']} nodes)",
        "  What fraction of nodes had an actual mesh neighbour at their",
        "  geometric mirror point. Low coverage means the mesh itself is not",
        "  symmetric enough for the residual below to mean much.",
    ]

    if result["paired_count"] == 0:
        lines += [
            "",
            "  No nodes paired at all - nothing to compare. Check the mesh is",
            "  actually symmetric about the declared plane.",
        ]
        return "\n".join(lines)

    lines.append(
        f"{'Displacement residual':<26} {result['displacement_residual_percent']:.3f}%"
    )
    if result["mises_residual_percent"] is not None:
        lines.append(
            f"{'Von Mises residual':<26} {result['mises_residual_percent']:.3f}%"
        )
    lines.append(
        "  Median difference between mirrored pairs (displacement correctly"
    )
    lines.append(
        "  mirrored for this plane; stress compared directly, being a scalar),"
    )
    lines.append(
        f"  as a percentage of the typical magnitude present. Threshold "
        f"{100.0 * RESIDUAL_RELATIVE_TOLERANCE:.0f}%."
    )

    lines.append("")
    if result["passed"]:
        lines.append("  WITHIN TOLERANCE - the result looks symmetric, as declared.")
    else:
        lines.append("  *** WARNING: ASYMMETRY EXCEEDS THRESHOLD ***")
        lines.append(
            "  This is a WARNING, not a failure - the run is not blocked and the"
        )
        lines.append(
            "  result is not invalidated. But a symmetric run that does not"
        )
        lines.append(
            "  produce a symmetric result usually means a tagging error, an"
        )
        lines.append(
            "  off-plane load, or an asymmetric constraint. Worth a second look."
        )

    return "\n".join(lines)


def symmetry_failed(report: str) -> bool:
    """True when a declared symmetry plane was NOT respected by the result
    (asymmetry above the threshold). The same text test as the banner. A check
    that could pair no nodes at all gives no verdict and is not a failure."""
    return "*** WARNING: ASYMMETRY EXCEEDS THRESHOLD ***" in report


def symmetry_banner(report: str) -> str:
    """A short final banner, printed only when the symmetry check warns."""
    if "*** WARNING: ASYMMETRY EXCEEDS THRESHOLD ***" not in report:
        return ""
    rule = "=" * 70
    return (
        f"{rule}\n"
        f"  *** SYMMETRY CHECK WARNING ***\n"
        f"  A run declared symmetric did not produce a symmetric result.\n"
        f"  See the SYMMETRY section above before trusting this result.\n"
        f"{rule}"
    )
