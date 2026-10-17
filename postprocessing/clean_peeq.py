"""
Maximum equivalent plastic strain (PEEQ) away from boundary conditions.

WHY THIS EXISTS
---------------
The all-node maximum PEEQ of a plastic run is dominated by the node(s) at a
constraint (a clamp is a strain singularity in the idealised model), so it keeps
rising as the mesh is refined (07 items 18 and 19: +20 to +25 percent from 3.5 to
2.0 mm on the hardening cantilever, peak at the clamped end). This module reports
a SECOND figure, the maximum PEEQ over the nodes that are NOT within a local
exclusion radius of any constrained node: the same principle, and the same
exclusion region, as postprocessing/clean_stress.py does for von Mises.

REPORTED ALONGSIDE, NEVER INSTEAD (owner decision 2026-10-17)
--------------------------------------------------------------
plastic_status() (frd_parser.py), the "beyond_curve" flag and exit code 2 keep
using the ALL-NODE maximum, unchanged. The value computed here goes to its own
file (plasticity_boundary_report.json, written by run.py next to
plasticity_report.json, which is untouched) and is used by the convergence study.
A clamp-region strain beyond the end of the hardening curve is real in the model
(the solver holds stress constant past the end of the curve), so it must never be
hidden behind this figure.

THE RULE IS PROVISIONAL
-----------------------
PROVISIONAL: the exclusion rule is taken over unchanged from clean_stress.py (per
constrained node, radius = max(median of the 4 nearest same-set neighbour
distances, 2 x element_size); a node is excluded if it lies within <= that radius
of ANY constrained node). Whether that rule gives a CONVERGING PEEQ is validated on
ONE cantilever geometry only (the 120 x 20 x 20 mm plastic beam study of the loop
2026-10-17_plastic-aware-convergence) and was judged by the Tester, not here. The
radius shrinks with the mesh (about two elements wide), so on a singular clamp the
first kept node moves toward the singularity as the mesh is refined. Do not rely on
this figure for another constraint shape (pin holes, rings, edges) without a
benchmark of its own.

HOW IT DIFFERS FROM clean_stress (rulebook 5.1: nothing silent)
----------------------------------------------------------------
clean_stress returns None ("nothing to say") when inputs are missing and silently
skips a constraint whose node set is missing or empty. Here a plastic run NEVER
returns None and never skips: if the excluded region cannot be established
completely the status is "unavailable" with a reason, and if every node is
excluded the status is "all_excluded". Only "ok" carries a usable maximum.

compute_clean_stress is deliberately NOT modified (no refactor, so no change to
elastic behaviour); this module imports its private helper _local_radii so the
radius rule exists in one place.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

from core import run_layout
from postprocessing.clean_stress import (
    MINIMUM_EXCLUSION_RADIUS_FACTOR,
    NEIGHBOURS_FOR_LOCAL_SPACING,
    _local_radii,
)

STATUS_OK = "ok"
STATUS_ALL_EXCLUDED = "all_excluded"
STATUS_UNAVAILABLE = "unavailable"

RULE_TEXT = (
    f"clean_stress.py rule: per constrained node radius = max(median of the "
    f"{NEIGHBOURS_FOR_LOCAL_SPACING} nearest same-set neighbour distances, "
    f"{MINIMUM_EXCLUSION_RADIUS_FACTOR:g} x element_size); a node is excluded if within "
    f"<= that radius of any constrained node; constraints only, never loaded faces"
)

RULE_STATUS_TEXT = (
    "PROVISIONAL: validated on one cantilever geometry only (120 x 20 x 20 mm plastic "
    "beam, clamped end face); not validated for other constraint shapes"
)


def _unavailable(reason: str, element_size: Any, base: dict[str, Any]) -> dict[str, Any]:
    record = dict(base)
    record.update(
        boundary_excluded_status=STATUS_UNAVAILABLE,
        boundary_excluded_reason=reason,
        boundary_excluded_max_peeq=None,
        boundary_excluded_max_peeq_node=None,
        boundary_excluded_nodes_excluded=None,
    )
    return record


def compute_boundary_peeq(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    element_size: float,
) -> dict[str, Any]:
    """
    The maximum PEEQ away from constraints, as a plain JSON-ready dict. Never
    returns None and never raises for missing data: the status says what happened.

    Args:
        parsed: needs "node_ids", "coordinates" and "peeq" (frd_parser.parse_frd).
        node_sets: tag name (uppercase) -> node ids, as for compute_clean_stress.
        constraints: the run's CONSTRAINTS list ("target" names a node set).
        element_size: the mesh's element size, mm (sets the radius floor).

    Returns:
        A dict with, always: boundary_excluded_status ("ok" | "all_excluded" |
        "unavailable"), boundary_excluded_reason (None when "ok"),
        boundary_excluded_rule, boundary_excluded_rule_status, all_node_max_peeq,
        all_node_max_peeq_node, boundary_excluded_max_peeq (None unless "ok"),
        boundary_excluded_max_peeq_node, boundary_excluded_nodes_excluded,
        boundary_excluded_nodes_total, boundary_excluded_element_size_mm,
        boundary_excluded_constraints_used.
    """
    base: dict[str, Any] = {
        "boundary_excluded_status": None,
        "boundary_excluded_reason": None,
        "boundary_excluded_rule": RULE_TEXT,
        "boundary_excluded_rule_status": RULE_STATUS_TEXT,
        "all_node_max_peeq": None,
        "all_node_max_peeq_node": None,
        "boundary_excluded_max_peeq": None,
        "boundary_excluded_max_peeq_node": None,
        "boundary_excluded_nodes_excluded": None,
        "boundary_excluded_nodes_total": None,
        "boundary_excluded_element_size_mm": (
            float(element_size) if isinstance(element_size, (int, float))
            and not isinstance(element_size, bool) and np.isfinite(element_size) else None),
        "boundary_excluded_constraints_used": [],
    }

    peeq = parsed.get("peeq")
    if peeq is None or np.size(peeq) == 0:
        return _unavailable("no PEEQ array in the results", element_size, base)
    peeq = np.asarray(peeq, dtype=np.float64)
    if not np.all(np.isfinite(peeq)):
        return _unavailable("the PEEQ array contains non-finite values", element_size, base)
    if "node_ids" not in parsed or "coordinates" not in parsed:
        return _unavailable("no node coordinates in the results", element_size, base)
    node_ids = np.asarray(parsed["node_ids"])
    coordinates = np.asarray(parsed["coordinates"], dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[0] != node_ids.size or peeq.size != node_ids.size:
        return _unavailable("PEEQ, node ids and coordinates have different lengths", element_size, base)
    if not np.all(np.isfinite(coordinates)):
        return _unavailable("node coordinates contain non-finite values", element_size, base)

    all_idx = int(np.argmax(peeq))
    base["all_node_max_peeq"] = float(peeq[all_idx])
    base["all_node_max_peeq_node"] = int(node_ids[all_idx])
    base["boundary_excluded_nodes_total"] = int(node_ids.size)

    if (not isinstance(element_size, (int, float)) or isinstance(element_size, bool)
            or not np.isfinite(element_size) or element_size <= 0):
        return _unavailable(f"element_size must be a positive number, got {element_size!r}",
                            element_size, base)
    if not constraints:
        return _unavailable("the run has no constraints, so no excluded region exists",
                            element_size, base)

    index_of = {int(n): i for i, n in enumerate(node_ids)}
    excluded = np.zeros(node_ids.size, dtype=bool)
    used: list[str] = []
    for entry in constraints:
        name = str(entry["target"]).upper()
        members = node_sets.get(name)
        if not members:
            return _unavailable(
                f"the node set of constraint {name!r} is missing or empty, so the excluded "
                f"region would be incomplete", element_size, base)
        rows = [index_of[int(n)] for n in members if int(n) in index_of]
        if not rows:
            return _unavailable(
                f"no node of constraint {name!r} is present in the results, so the excluded "
                f"region would be incomplete", element_size, base)
        used.append(name)
        radii = _local_radii(coordinates, rows, float(element_size))
        for row, radius in zip(rows, radii):
            excluded |= np.linalg.norm(coordinates - coordinates[row], axis=1) <= radius
    base["boundary_excluded_constraints_used"] = used
    base["boundary_excluded_nodes_excluded"] = int(excluded.sum())

    kept = ~excluded
    if not np.any(kept):
        base.update(boundary_excluded_status=STATUS_ALL_EXCLUDED,
                    boundary_excluded_reason=(
                        "every node lies within a local exclusion radius of a constraint: the "
                        "model is too small or too fully constrained for a region away from "
                        "the boundary conditions to exist"))
        return base

    kept_peeq = peeq[kept]
    j = int(np.argmax(kept_peeq))
    base.update(
        boundary_excluded_status=STATUS_OK,
        boundary_excluded_max_peeq=float(kept_peeq[j]),
        boundary_excluded_max_peeq_node=int(node_ids[kept][j]),
    )
    return base


def write_boundary_report(record: dict[str, Any], results_dir: Path) -> Path:
    """Write results/plasticity_boundary_report.json (sorted keys, like the other
    structured reports) and return its path. The file next to it,
    plasticity_report.json, is not touched."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = run_layout.plasticity_boundary_report_file(results_dir)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def compute_and_write_boundary_peeq(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    element_size: float,
    results_dir: Path,
) -> dict[str, Any]:
    """
    What run.py calls for a plastic run: compute_boundary_peeq plus write_boundary_report,
    guarded. This second figure is REPORT-ONLY, so an unexpected exception (a malformed
    constraint entry, an unwritable file) must never end a plastic run that has
    otherwise succeeded: the exception text is recorded as status "unavailable" and the
    run goes on. The plastic state, the flag and the exit code do not depend on it.
    """
    try:
        record = compute_boundary_peeq(parsed, node_sets, constraints, element_size)
    except Exception as exc:  # noqa: BLE001 - deliberate: report-only quantity
        record = _unavailable(
            f"unexpected error while computing the boundary-excluded max PEEQ: "
            f"{type(exc).__name__}: {exc}",
            element_size,
            {"boundary_excluded_status": None, "boundary_excluded_reason": None,
             "boundary_excluded_rule": RULE_TEXT,
             "boundary_excluded_rule_status": RULE_STATUS_TEXT,
             "all_node_max_peeq": None, "all_node_max_peeq_node": None,
             "boundary_excluded_nodes_total": None,
             "boundary_excluded_element_size_mm": None,
             "boundary_excluded_constraints_used": []})
    try:
        write_boundary_report(record, results_dir)
    except Exception as exc:  # noqa: BLE001
        record = dict(record)
        record["boundary_excluded_status"] = STATUS_UNAVAILABLE
        record["boundary_excluded_reason"] = (
            f"the boundary-excluded report could not be written: {type(exc).__name__}: {exc}")
        record["boundary_excluded_max_peeq"] = None
        record["boundary_excluded_max_peeq_node"] = None
    return record
