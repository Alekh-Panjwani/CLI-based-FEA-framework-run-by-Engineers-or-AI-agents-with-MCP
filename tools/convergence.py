"""
Mesh convergence study.

THE GAP THIS FILLS
------------------
A finite element result depends on the mesh. Too coarse, and the answer is
wrong - not obviously wrong, just wrong, with no indication in the output. The
only way to know is to solve the same problem on a finer mesh and see whether
the answer moves.

Every textbook says so. Almost nobody does it, because doing it by hand means
editing a configuration, re-running, writing numbers down, and repeating. This
turns that into one command.

WHAT CONVERGES AND WHAT DOES NOT
--------------------------------
Displacement converges cleanly. It is an integral of the solution over the whole
body, so local mesh detail matters little and successive refinements close in
quickly.

Peak stress often does NOT converge, and it is important to understand that this
is not a failure of the mesh. Where a load or a constraint meets a sharp corner,
the mathematical model has a stress singularity: the true elastic stress there
is infinite. Refine the mesh and the computed peak simply climbs, indefinitely.
Chasing it is chasing a number that does not exist.

So the two are judged differently. Displacement is expected to settle and is
reported as converged or not. Stress is reported with its location, and if the
peak sits on a constrained or loaded face the report says plainly that no amount
of refinement will settle it and that the value should not be quoted.

Stress away from boundary conditions converges normally and is judged normally.

WATCHED QUANTITIES (`--watch KIND:TAG[,KIND:TAG...]`, G6.5.2.a)
-------------------------------------------------------------
Beside the two verdicts above, a study can watch chosen quantities at a tag: the largest
displacement (disp), a signed displacement component (ux, uy, uz) or the largest nodal von Mises
stress (mises) over the node set of the tag, read per size from that size run's own results and
solver input. Each gets a table and one verdict on the last two sizes, or `not_judged` with a
reason: a stress at a tag that shares a node with a guarded support or load (its value depends on
the mesh there; a clamp held by two tags on one face counts, G6.5.2.b1), a value that cannot be
read, or an old value that is zero (see watch_assessment). The kind `reaction` (G6.5.2.b) watches
the resultant reaction force of a support tag, by the arithmetic of `fea reaction`: the study calls
tools.reaction_probe.probe on each size run and records the magnitude (N) and the three components.
"""

import json
import math
import os
import re
import shutil
import textwrap
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from core import run_layout, run_lock
from core.fs_safety import remove_file, remove_tree
from core.logging_setup import PipelineError, get_logger
from core.study_json import (CONVERGED, NEAR_ZERO, NO_VALUE, NOT_ESTABLISHED, NOT_JUDGED,
                             NOT_SETTLED, TOUCHES_CONDITION, ZERO_VALUE)

log = get_logger(__name__)


class StudyRefused(PipelineError):
    """The study was refused BEFORE anything was built or written (no size run, no manifest
    change). `fea converge --json` answers it with status "refused" (core/study_json.py); the
    command without --json prints it as any PipelineError. GM.20.2.b."""


NOT_POSITIVE_SIZE = "No size run was built: an element size must be positive, got {size:g} mm."

NOT_FINITE_SIZE = ("No size run was built: an element size must be a finite positive number, "
                   "got {size:g} mm.")
"""The refusal of a size that is inf, -inf or nan (G-H.59.2.a): before anything is read, built
or written, on a tet and on a hex base alike."""

DOOR_CONVERGE = "the convergence study (Check mesh convergence, fea converge)"
"""The door's words in the one line of the guard (solving.analysis_options.refuse_unless_static):
a base run whose ANALYSIS is not static is refused as StudyRefused with that line unchanged
(G5.1.2.d1)."""


class StudyLocked(PipelineError):
    """The BASE run of the study is held by another live process (or its lock could not be
    checked): the study was refused before anything was read or written. The text is the lock's
    own line (core/run_lock.py). `fea converge --json` answers it with status "locked". GM.20.2.b2."""


DISPLACEMENT_TOLERANCE = 0.02
"""PROVISIONAL (no source found: G6.5.2.c). The default allowable change of the largest
displacement, of the watched displacement kinds and of a watched reaction: a change of at most 2%
on the last refinement counts as converged. `fea converge --allow disp=PCT` sets another value for
the study's displacement; a watched quantity takes its own as KIND:TAG@PCT."""

STRESS_TOLERANCE = 0.05
"""PROVISIONAL (no source found: G6.5.2.c). The default allowable change of the peak stress and
of a watched mises: a change of at most 5% on the last refinement counts as converged (stress
converges more slowly than displacement, so it gets more room). `fea converge --allow stress=PCT`
sets another value for the study's peak stress; a watched quantity takes its own as
KIND:TAG@PCT."""

PEEQ_TOLERANCE = 0.05
"""PROVISIONAL. Change below 5% between the last two refinements counts as settled
for the boundary-excluded maximum equivalent plastic strain (plastic studies only).
A placeholder equal to STRESS_TOLERANCE, NOT derived from data. The rule that
defines the quantity (postprocessing/clean_peeq.py) is itself PROVISIONAL and was
validated on one cantilever geometry only."""

PEEQ_PROVISIONAL_NOTE = (
    "PROVISIONAL: the 5% threshold is a placeholder, and the boundary-excluded rule is "
    "validated on one cantilever geometry only."
)

NODE_CEILING = 250_000
"""Refuse to attempt a mesh larger than this without being asked explicitly.

A convergence study is easy to start and expensive to finish. Estimating the
finest mesh before solving anything, and stopping if it looks unreasonable, is
better than discovering the problem two solves in."""

AUTO_RATIO_FLOOR = Fraction(13, 10)
"""The lowest refinement ratio `fea converge --auto --ratio R` accepts (G6.5.2.f): Celik et al.
2008 ("Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD
Applications") ask for a refinement factor above 1.3. 1.3 itself is accepted; below it, refused."""

AUTO_RATIO_DEFAULT = "1.5"
"""PROVISIONAL (our own pick, G6.5.2.f): the refinement ratio of --auto when --ratio is not given,
as typed text (read as an exact fraction)."""

AUTO_MAX_STEPS_DEFAULT = 5
"""PROVISIONAL (our own pick, G6.5.2.f, inside the 1 to 10 of Ansys Mechanical's Max Refinement
Loops): the most steps of --auto when --max-steps is not given."""

AUTO_MAX_STEPS_RANGE = (2, 10)
"""--max-steps takes a whole number from 2 to 10 (G6.5.2.f): one step gives no change to judge,
and above 10 is above the range of Ansys Mechanical's Max Refinement Loops."""

AUTO_DROPPED_LINE = "The --auto record of this study is dropped: sizes were added by hand."
"""The one line of a --sizes call on a study made by --auto (G6.5.2.f): its `auto` record is not
kept beside sizes it did not choose."""

AUTO_KEPT_LINE = ("The stop {stop} is that of the --auto run (judged then on {names} with those "
                  "limits); the verdicts below are judged now.")
"""The one line of an add call (G6.5.2.d) on a study made by --auto (G6.5.2.f): `auto` is kept
unchanged and the verdicts are judged again."""

HEX_ELEMENT_WORDS = "20-node hexahedra"
"""The element type of the size runs of a hex study, as the summary and the report name it."""

HEX_NO_ESTIMATE_LINE = ("This hex study was recorded before hex studies stored their element "
                        "counts, so it gives no extrapolated value; any new `fea converge ... "
                        "--sizes` call on it records them for every size.")
"""The one line a hex study prints in place of its extrapolated values ONLY for the reason
hex_study (G6.8.2.a; G6.5.2.j): a point of the series holds no `divisions` or no `cell_size` (a
hex study recorded before G6.5.2.j). A `--sizes` call writes `cell_size` on every hex record it
keeps (_study), so after it the study gives its values by the rule of hex_estimate_reason."""

HEX_NULL_REASON = "hex_study"
"""Why an estimate is null in a hex study whose points hold no element counts (`divisions`) or no
`cell_size` (a study recorded before G6.5.2.j): EXTRAPOLATION_REASONS, the manifest
`peeq_extrapolation_null_reason`, the report data."""

HEX_NOT_ALL_DIRECTIONS = "hex_not_all_directions"
"""Why an estimate is null in a hex study (G6.5.2.j): of the three points whose h enters the
arithmetic (the finest three by estimate_h), the two refinements between them (coarsest -> middle,
middle -> finest) did not EACH raise all three element counts (along the length, across a, across
b) strictly. Only then is h = (V/N)^(1/3) one refinement measure of the three meshes."""

HEX_NOT_ALL_DIRECTIONS_LINE = ("No extrapolated value or band: the last two refinements did not "
                               "each raise all three element counts ({meshes}); a hex study is "
                               "extrapolated only then (h = (V/N)^(1/3), Celik et al. 2008).")
"""The one line of the reason hex_not_all_directions (G6.5.2.j); {meshes} names the three meshes
of the two refinements, coarsest first, as 'AxBxC -> AxBxC -> AxBxC' (hex_direction_line)."""

GCI_SAFETY_FACTOR = 1.25
"""The factor of safety of the Grid Convergence Index of three sizes: GCI_fine21 =
1.25 e_a21 / (r21^p - 1), e_a21 = |(phi1 - phi2) / phi1| (Celik, Ghia, Roache, Freitas, Coleman,
Raad 2008, "Procedure for Estimation and Reporting of Uncertainty Due to Discretization in CFD
Applications", J. Fluids Eng. 130(7) 078001, eq. (5) and (7); its Table 1 is the worked example).
Two sizes give no band: Roache's two-size factor 3 is not used."""

FEWER_THAN_THREE = "fewer_than_three"
ZERO_DIFFERENCE = "zero_difference"
OSCILLATORY = "oscillatory"
NOT_MONOTONE = "not_monotone"
ORDER_OUT_OF_RANGE = "order_out_of_range"
EXTRAPOLATED_ZERO = "extrapolated_zero"
FINEST_ZERO = "finest_zero"
NOT_FINITE = "not_finite"
BOUNDARY_STATUS_UNKNOWN = "boundary_status_unknown"
EXTRAPOLATION_REASONS = (TOUCHES_CONDITION, NO_VALUE, NEAR_ZERO, BOUNDARY_STATUS_UNKNOWN,
                         HEX_NULL_REASON, FEWER_THAN_THREE, HEX_NOT_ALL_DIRECTIONS,
                         ZERO_DIFFERENCE, OSCILLATORY, NOT_MONOTONE, ORDER_OUT_OF_RANGE,
                         EXTRAPOLATED_ZERO, FINEST_ZERO, NOT_FINITE)
"""Why an extrapolated value has no discretisation band (G6.5.2.e), in the one order they are
checked (_estimate_with_reason), ONE order for tet and hex (G6.5.2.j): the withheld words first:
for a watched quantity whose verdict is not_judged its own reason word (touches_condition,
no_value, near_zero), and no_value also when one of the finest three values is null; for the peak
stress the boundary state of the last record (boundary_status_unknown: peak_on_boundaries null, the
raw peak with no clean figure; touches_condition: a list of names, a legacy record shape); then, on
a hex study only (hex_estimate_reason), hex_study (a point holds no `divisions` or no `cell_size`:
a study recorded before G6.5.2.j), fewer_than_three, hex_not_all_directions (the two refinements
between the finest three did not each raise all three counts); then the arithmetic
(extrapolate_with_reason): fewer_than_three, zero_difference (a difference of the finest three is
0), oscillatory (the two differences change sign), not_monotone (|eps21| >= |eps32|),
order_out_of_range (the iteration fails, a bad denominator, p not finite, <= 0 or > 20),
extrapolated_zero (the extrapolated value is 0), not_finite (the extrapolated value or its distance
not finite) - each of these with no estimate; then, with the estimate kept, finest_zero (the finest
value is 0, e_a21 undefined) and not_finite (e_a21 or gci_fine not finite). The plastic estimate
keeps its own words (peeq_extrapolation), with the hex words of hex_estimate_reason."""


def is_hex_study(records: list[dict[str, Any]]) -> bool:
    """THE one rule on which study is a hex study: a record that says `mesher_type` "hex".

    Every site that gives an extrapolated value asks here (through `_estimate_with_reason` and
    peeq_extrapolation): the manifest, the summary, the plots, plastic strain and the report. A tet
    record holds no `mesher_type` key (a tet manifest keeps exactly its earlier keys).
    """
    return any(record.get("mesher_type") == "hex" for record in records)


def hex_cell_size(geometry: dict[str, Any], divisions) -> float:
    """The representative cell size of a hex mesh (G6.5.2.j), mm: h = (V / N)^(1/3), Celik et al.
    2008 eq. (1) in 3-D (h = [(1/N) sum dV_i]^(1/3)), with V = L a b the volume of the one hex block
    the mesher fills (the lengths of meshing.mesh_sizing.hex_geometry: axial_length, side_a_length,
    side_b_length) and N = nx ny nz the product of the mesh's own division counts (one
    transfinite block: every element is one of those cells). Written in every hex record of a
    study as `cell_size` when the record is made (_solve_size) and on every hex record a --sizes
    call keeps (_study); never on the add path, which reads no geometry."""
    volume = (float(geometry["axial_length"]) * float(geometry["side_a_length"])
              * float(geometry["side_b_length"]))
    count = int(divisions[0]) * int(divisions[1]) * int(divisions[2])
    return float(math.cbrt(volume / count))


def estimate_h(record: dict[str, Any]) -> float | None:
    """THE one h of a point of a study for its extrapolated value and band (G6.5.2.j): on a tet
    record its `element_size` (the typed size, or the nominal size of --auto); on a hex record its
    `cell_size` = (V/N)^(1/3) (hex_cell_size), or None when the record holds none (a hex study
    recorded before G6.5.2.j: hex_estimate_reason then gives hex_study). Every estimate site takes
    its h here: the manifest (both series), the watched quantities, plastic strain, the plots and
    the report."""
    if record.get("mesher_type") == "hex":
        size = record.get("cell_size")
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            return None
        return float(size) if math.isfinite(size) and size > 0 else None
    return record["element_size"]


def _counts_of(record: dict[str, Any]) -> list[int] | None:
    """The three division counts of a hex record, or None when it holds none that can be read."""
    divisions = record.get("divisions")
    if not isinstance(divisions, (list, tuple)) or len(divisions) != 3:
        return None
    if not all(_is_int(count) and count >= 1 for count in divisions):
        return None
    return [int(count) for count in divisions]


def _finest_three(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The three points whose h enters extrapolate_with_reason, COARSEST FIRST: the finest three by
    estimate_h, picked as that function picks them (a stable sort by h)."""
    order = sorted(range(len(points)), key=lambda index: estimate_h(points[index]))[:3]
    return [points[index] for index in reversed(order)]


def hex_estimate_reason(points: list[dict[str, Any]]) -> str | None:
    """THE hex rule of an extrapolated value (G6.5.2.j), on exactly the points of one series (the
    records of the largest displacement, the subset with a peak stress, a watched quantity's
    finest three, the plastic records), in this order: hex_study when a point holds no
    `divisions` or no `cell_size`; fewer_than_three below three points; hex_not_all_directions
    when of the finest three by estimate_h the refinement coarsest -> middle or middle -> finest
    did not raise ALL THREE counts strictly; else None (the arithmetic decides, fed h =
    estimate_h). Records[-2:] of the study's order is never the test."""
    if any(_counts_of(point) is None or estimate_h(point) is None for point in points):
        return HEX_NULL_REASON
    if len(points) < 3:
        return FEWER_THAN_THREE
    three = _finest_three(points)
    for before, after in zip(three, three[1:]):
        if not all(new > old for old, new in zip(_counts_of(before), _counts_of(after))):
            return HEX_NOT_ALL_DIRECTIONS
    return None


def hex_direction_line(points: list[dict[str, Any]]) -> str:
    """The one line of hex_not_all_directions for the points of one series: the three meshes of the
    finest three by estimate_h, coarsest first ('10x4x4 -> 32x4x4 -> 80x4x4')."""
    meshes = " -> ".join("x".join(str(count) for count in _counts_of(point))
                         for point in _finest_three(points))
    return HEX_NOT_ALL_DIRECTIONS_LINE.format(meshes=meshes)


def hex_reason_lines(series: list[tuple[str | None, list[dict[str, Any]]]]) -> list[str]:
    """The human lines of the hex reasons of a study's series ((reason, points) pairs), each line
    once, in order: HEX_NO_ESTIMATE_LINE for hex_study, hex_direction_line for
    hex_not_all_directions; nothing for any other word (G6.5.2.j)."""
    lines: list[str] = []
    for reason, points in series:
        line = (HEX_NO_ESTIMATE_LINE if reason == HEX_NULL_REASON else
                hex_direction_line(points) if reason == HEX_NOT_ALL_DIRECTIONS else None)
        if line is not None and line not in lines:
            lines.append(line)
    return lines


def _estimate_with_reason(records: list[dict[str, Any]], sizes: list[float], values: list,
                          withheld: str | None = None,
                          points: list[dict[str, Any]] | None = None
                          ) -> tuple[dict | None, str | None]:
    """THE one place that yields an estimate, its discretisation band and the reason for no band
    (G6.5.2.e), in the order of EXTRAPOLATION_REASONS, one order for tet and hex (G6.5.2.j):
    (None, withheld) when the caller gives a word of its own (a watched quantity's not_judged
    reason or null value, the peak stress's boundary state); on a hex study (is_hex_study of
    `records`) (None, word) when hex_estimate_reason of the points gives one (the arithmetic is
    not called); else extrapolate_with_reason(sizes, values). `points` (every site of the
    pipeline gives them): the records of the values, in their order; then sizes = estimate_h of
    each (the typed size on tet, cell_size on hex) and `sizes` is not read. A hex study given no
    points has no points to judge: hex_study. The reason is not null exactly when the answer holds
    no band (gci_fine not a number)."""
    if points is not None:
        sizes = [estimate_h(point) for point in points]
    if withheld is not None:
        return None, withheld
    if is_hex_study(records):
        reason = HEX_NULL_REASON if points is None else hex_estimate_reason(points)
        if reason is not None:
            return None, reason
    return extrapolate_with_reason(sizes, values)


def stress_boundary_reason(peak_on_boundaries) -> str | None:
    """The word that withholds the peak stress's estimate, by the last record's
    peak_on_boundaries: [] (the peak away from constraints) None, the arithmetic decides;
    None (no clean figure: the raw peak, or every node excluded) boundary_status_unknown; a list
    of names (a legacy record shape, no study writes it today) touches_condition."""
    if peak_on_boundaries == []:
        return None
    if peak_on_boundaries is None:
        return BOUNDARY_STATUS_UNKNOWN
    return TOUCHES_CONDITION


def _three_significant(value: float) -> str:
    """value to three significant digits, trailing zeros kept, no bare trailing point."""
    text = f"{value:#.3g}"
    return text[:-1] if text.endswith(".") else text


def band_line(name: str, estimate: dict | None, unit: str) -> str | None:
    """THE one human line of a discretisation band (G6.5.2.e), or None when the estimate holds
    none: 'Discretisation band (GCI, Celik et al. 2008) of <name>: <finest value> <unit> +/-
    <band> <unit> (<gci_fine> %), discretisation only.' The finest value as the report prints it
    (6 significant digits); the band |finest value| x gci_fine and the percent to 3 significant
    digits. ASCII only."""
    if not estimate or estimate.get("gci_fine") is None:
        return None
    finest, gci = estimate["finest_value"], estimate["gci_fine"]
    return (f"Discretisation band (GCI, Celik et al. 2008) of {name}: {finest:.6g} {unit} +/- "
            f"{_three_significant(abs(finest) * gci)} {unit} ({_three_significant(100 * gci)} %), "
            f"discretisation only.")


def _divisions_text(divisions) -> str:
    return " x ".join(str(int(count)) for count in divisions)


def plan_hex_children(geometry: dict[str, Any], sizes: list[float]) -> list[dict[str, Any]]:
    """The plan of a hex study, made before any build: for each typed size the divisions
    (along the length, across a, across b) by the rule of `fea mesh --hex --size`
    (meshing.mesh_sizing.hex_divisions_for_size) and the exact node count of that mesh.

    Args:
        geometry: what meshing.mesh_sizing.hex_geometry returns (lengths and curve tags).
        sizes: typed element sizes, mm, in the order of the study.
    """
    from meshing import mesh_sizing

    plan = []
    for size in sizes:
        if not size > 0:
            raise StudyRefused(NOT_POSITIVE_SIZE.format(size=size))
        divisions = mesh_sizing.hex_divisions_for_size(
            size, geometry["axial_length"], geometry["side_a_length"], geometry["side_b_length"])
        plan.append({"size": size, "divisions": [int(count) for count in divisions],
                     "nodes": int(mesh_sizing.hex_node_count(*divisions))})
    return plan


def hex_repeats(plan: list[dict[str, Any]], kept_records: list[dict[str, Any]]) -> list[str]:
    """Every pair that is ONE mesh under two typed sizes, as text: two sizes of this call, or a
    size of this call and a child the study keeps (one this call does not solve again). The base
    run is not compared: it is a reference, not a point of the study."""
    found = []
    for index, entry in enumerate(plan):
        for other in plan[index + 1:]:
            if other["divisions"] == entry["divisions"]:
                found.append(f"{entry['size']:g} mm and {other['size']:g} mm both give "
                             f"{_divisions_text(entry['divisions'])} divisions")
        for record in kept_records:
            if list(record.get("divisions") or []) == entry["divisions"]:
                found.append(f"{entry['size']:g} mm gives {_divisions_text(entry['divisions'])} "
                             f"divisions, the mesh of the {record['element_size']:g} mm size run "
                             f"already in the study")
    return found


def hex_refinement(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """What the LAST refinement of a hex study changed, read from the `divisions` of its last
    two records: {"note": one sentence, "all_directions": True only when all three counts
    rose}. None for a tet study, for fewer than two records, or when a record has no divisions."""
    if not is_hex_study(records) or len(records) < 2:
        return None
    before, after = records[-2].get("divisions"), records[-1].get("divisions")
    if not before or not after or len(before) != 3 or len(after) != 3:
        return None
    rose = [after[i] > before[i] for i in range(3)]
    if all(rose):
        return {"all_directions": True,
                "note": (f"Refined in all three directions ({_divisions_text(before)} -> "
                         f"{_divisions_text(after)} elements, along the length x across x across).")}
    if rose[0] and list(after[1:]) == list(before[1:]):
        return {"all_directions": False,
                "note": (f"Refined along the length only ({before[0]} -> {after[0]} elements, "
                         f"{before[1]} x {before[2]} across in both): convergence is shown along the "
                         f"length only; the cross-section was not refined.")}
    return {"all_directions": False,
            "note": (f"The last refinement changed the divisions from {_divisions_text(before)} to "
                     f"{_divisions_text(after)} (along the length x across x across): not all three "
                     f"directions were refined; convergence is shown only in the directions whose "
                     f"count rose.")}


# The reason a plastic verdict of a hex study is "provisional" when the last refinement did
# not raise all three counts (peeq_clean_assessment).
HEX_NOT_ALL_DIRECTIONS_WHY = "the last refinement did not refine all three directions"


def refined_all_directions(records: list[dict[str, Any]]) -> bool | None:
    """ONE rule for every verdict of a hex study: True only when the divisions of the last two
    records show that all three counts rose; False when they do not show it (also when a record
    has no divisions: not seen is not refined). None for a tet study and for fewer than two
    records: nothing there is limited by this rule."""
    if not is_hex_study(records) or len(records) < 2:
        return None
    refinement = hex_refinement(records)
    return bool(refinement and refinement["all_directions"])


def _study_manifest_path(project_dir: Path, run_name: str) -> Path:
    return run_layout.study_manifest_file(run_layout.run_root(project_dir, run_name))


# --------------------------------------------------------------------------- #
# The study record: ONE read side and ONE write side (GM.20.2.b4)
# --------------------------------------------------------------------------- #

REPLACED_NOT_COMPLETED = "replaced_not_completed"
"""The ONE key that names the sizes which were on the study's record, which a later study began to
solve again, and which that study did not record (a list of element sizes, mm, coarsest first).
It stands in the manifest, in `manifest` of `fea converge --json` and in the report data ONLY
when it is not empty: a study that ended well holds exactly its earlier keys."""


def replaced_line(sizes: list[float], withheld: bool = False) -> str:
    """The ONE line every door gives for the sizes of REPLACED_NOT_COMPLETED. It says what the
    record can show (the size was on record; a later study began to solve it again and did not
    record it) and nothing about a folder or about how that solve ended. `withheld`: the reader
    itself dropped a point, so the stored extrapolated values and plots are not shown either."""
    one = len(sizes) == 1
    listed = ", ".join(f"{size:g}" for size in sizes)
    text = (f"Not a point of this study: {listed} mm. "
            f"{'That size was' if one else 'Those sizes were'} on record; a later study began to "
            f"solve {'it' if one else 'them'} again and did not record {'it' if one else 'them'}. "
            f"Run the study again with {'that size' if one else 'those sizes'} to record "
            f"{'it' if one else 'them'}.")
    if withheld:
        text += (" The extrapolated values and the plots on record were made with "
                 f"{'that point' if one else 'those points'} and are not shown.")
    return text


def _time_of(text: Any) -> datetime | None:
    """An ISO time of a record as a time with a zone, or None when it is none."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _size_run_dir(base_run_dir: Path, size: float) -> Path:
    """The folder of the size run of a base run (the folder as it is named on disk NOW: a rename
    of the base run does not rewrite `records[].run_name`)."""
    base_run_dir = Path(base_run_dir)
    child_name = run_layout.child_ref(base_run_dir.name, size).rsplit("/", 1)[1]
    return run_layout.study_dir(base_run_dir) / child_name


def _point_holds(base_run_dir: Path, record: dict[str, Any], updated_at: Any) -> bool:
    """Does the size run of a recorded point still hold the solve the record describes? False when
    the folder is missing, when the marker of a run not completed stands in it, when the parsed
    results file the point was read from is missing, or when the folder's run record was created
    LATER than the study record was last written (the folder was made again after the point was
    recorded). The last test is made only when both times can be read; no file is changed."""
    child = _size_run_dir(base_run_dir, record["element_size"])
    if not child.is_dir():
        return False
    results = run_layout.results_dir(child)
    if run_layout.solve_failed_file(results).is_file():
        return False
    if not run_layout.parsed_results_file(results).is_file():
        return False
    try:
        child_record = json.loads(run_layout.record_file(child).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    made = _time_of(child_record.get("created_at") if isinstance(child_record, dict) else None)
    written = _time_of(updated_at)
    return not (made is not None and written is not None and made > written)


def read_study_record(base_run_dir: Path) -> dict[str, Any] | None:
    """THE one read side of the study record (GM.20.2.b4): every door that shows or carries a
    point of a study takes the record from here. None when the base run has no study manifest.

    The answer is the manifest as it stands on disk, except that a recorded point whose size run
    does not hold the solve the record describes (`_point_holds`) is DROPPED from `records` and
    `sizes`, and its size is named, with the sizes the study itself wrote there, under
    REPLACED_NOT_COMPLETED (absent when no size is named). Only when THIS function dropped a
    point, the stored values that were made with it are withheld: `plots`,
    `displacement_extrapolation`, `stress_extrapolation`, their two `*_extrapolation_reason` keys
    (G6.5.2.e) and, where the manifest holds them,
    `peeq_extrapolation`, its null reason (on a hex study too since G6.5.2.j: the hex reason
    depends on the points), `refinement_note` and `watched` (the watched quantities, G6.5.2.a)
    are null (`derived_withheld`). Nothing is computed and nothing is written."""
    base_run_dir = Path(base_run_dir)
    manifest_path = run_layout.study_manifest_file(base_run_dir)
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    dropped = [record["element_size"] for record in records
               if not _point_holds(base_run_dir, record, manifest.get("updated_at"))]
    if dropped:
        manifest["records"] = [r for r in records if r["element_size"] not in dropped]
        manifest["sizes"] = [entry for entry in manifest.get("sizes", [])
                             if entry["size"] not in dropped]
        manifest["plots"] = None
        for key in ("displacement_extrapolation", "stress_extrapolation", "peeq_extrapolation",
                    "displacement_extrapolation_reason", "stress_extrapolation_reason",
                    "peeq_extrapolation_null_reason", "refinement_note", "watched"):
            if key in manifest:
                manifest[key] = None
    named = sorted({float(size) for size in manifest.get(REPLACED_NOT_COMPLETED) or []}
                   | {float(size) for size in dropped}, reverse=True)
    manifest.pop(REPLACED_NOT_COMPLETED, None)
    if named:
        manifest[REPLACED_NOT_COMPLETED] = named
    return manifest


def derived_withheld(record: dict[str, Any]) -> bool:
    """True when `read_study_record` itself dropped a point of this record, so that the stored
    extrapolated values and plots are withheld (the study always writes `plots` as an object)."""
    return record.get("plots") is None


def write_study_record(base_run_dir: Path, run_name: str, base_size: float,
                       records: list[dict[str, Any]], persisted: list[tuple[float, str]],
                       created_at: str, replaced: list[float],
                       watch: "WatchPlan | None" = None,
                       allow: dict[str, float] | None = None,
                       auto: dict[str, Any] | None = None) -> tuple[Path, dict[str, Path]]:
    """THE one write side of the study record (GM.20.2.b4): the WHOLE manifest from a list of
    points. Plots, both extrapolations, the plastic estimate and the refinement note are made
    anew from exactly these points; REPLACED_NOT_COMPLETED is written only when it is not empty.
    With a watch (G6.5.2.a) the key `watched` is made anew from the same points
    (watch_assessment); without one the manifest holds no such key.
    With `allow` (G6.5.2.c, the items of --allow as parse_allow gives them) the manifest holds
    `displacement_limit` and `stress_limit`, the fractions the study's two verdicts are held
    against (a key not given in --allow holds its default); without it neither key is written, and
    a reader takes the defaults (study_limits, manifest_limits).
    With `auto` (G6.5.2.f: the record of a study made by --auto) the manifest holds it under
    `auto`; without it no such key is written (every other study keeps exactly its key set).
    The plots are written first and the manifest last, through a temporary file in the same
    folder and os.replace, so that a stop or a kill inside a write leaves the earlier whole file.
    G6.5.5.a: the plots are drawn AFTER the extrapolations and `watched` are made, from exactly
    those objects (generate_convergence_plots reads them, it computes no estimate of its own), and
    with a watch `plots` also names one plot per watched quantity under watched_plot_key.
    `records` and `persisted` are in study order (coarsest first). Returns the manifest path and
    the plot paths. With no point the manifest holds no record, no plot and the list."""
    base_run_dir = Path(base_run_dir)
    manifest_path = run_layout.study_manifest_file(base_run_dir)

    # Extrapolation is computed here, using the exact same guarded
    # logic build_report() itself uses (never for stress unless
    # peak_on_boundaries == [] - see richardson_extrapolate()'s own hard
    # rule) - so the manifest can carry the finished numbers directly
    # rather than a report consumer needing to re-import and re-run this
    # module's own extrapolation logic a second time. Always computed
    # against the FULL list of points of this write.
    displacement_extrapolation = stress_extrapolation = None
    displacement_reason = stress_reason = FEWER_THAN_THREE
    if records:
        # G6.5.2.j: each series gives its own points; h = estimate_h of each (cell_size on hex).
        displacement_extrapolation, displacement_reason = _estimate_with_reason(
            records, None, [record["max_displacement"] for record in records], points=records)
        stress_records = [r for r in records if r.get("peak_mises") is not None]
        stress_extrapolation, stress_reason = _estimate_with_reason(
            records, None, [record["peak_mises"] for record in stress_records],
            withheld=stress_boundary_reason(records[-1].get("peak_on_boundaries")),
            points=stress_records,
        )
    watched = watch_assessment(base_run_dir, records, watch) if watch is not None else None
    plot_paths = (generate_convergence_plots(records, run_layout.study_dir(base_run_dir),
                                             displacement_extrapolation, stress_extrapolation,
                                             watched)
                  if records else {})

    manifest = {
        "run_name": run_name,
        "base_element_size": base_size,
        "sizes": [
            {"size": size, "run_name": persisted_name}
            for size, persisted_name in persisted
        ],
        "created_at": created_at,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        # WINDOWS-UNTESTED [W-018]: the convergence manifest stores each plot path relative to the run folder with forward slashes (it stored an absolute, machine-specific path before Prompt 20), and viewing/report_writer.py resolves a relative entry against the run folder (an old absolute entry inside the run folder still works; one outside it is omitted with a warning, as before): verified headless on Windows Server 2025 and 2022 (T16, run 10: entries relative with forward slashes and no drive letter; after the folder was copied elsewhere the entry still resolved with the real resolver; an old absolute entry pointing at the first location was refused) | RISK: MEDIUM | VERIFY: copy a project containing a real convergence study between macOS and Windows and open its report
        "plots": manifest_plot_entries(plot_paths, base_run_dir),
        "records": records,
        "displacement_extrapolation": displacement_extrapolation,
        "stress_extrapolation": stress_extrapolation,
        # G6.5.2.e: why there is no discretisation band (EXTRAPOLATION_REASONS); null with one
        "displacement_extrapolation_reason": displacement_reason,
        "stress_extrapolation_reason": stress_reason,
    }
    if any("max_peeq" in record for record in records):
        # Plastic studies only; an elastic manifest keeps exactly its old key set.
        peeq_estimate, peeq_null_reason = peeq_extrapolation(records)
        manifest["peeq_extrapolation"] = peeq_estimate
        manifest["peeq_extrapolation_null_reason"] = peeq_null_reason
    if is_hex_study(records):
        # Hex studies only: what the last refinement changed (None with fewer than two records).
        refinement = hex_refinement(records)
        manifest["refinement_note"] = refinement["note"] if refinement else None
    if replaced:
        manifest[REPLACED_NOT_COMPLETED] = sorted((float(size) for size in replaced), reverse=True)
    if watch is not None:
        manifest["watched"] = watched
    if allow is not None:
        manifest["displacement_limit"], manifest["stress_limit"] = study_limits(allow)
    if auto is not None:
        manifest["auto"] = auto
    # WINDOWS-UNTESTED [W-084]: the manifest is written to <name>.tmp in the study folder and put in place with os.replace, which replaces an existing file in one step on POSIX; on Windows os.replace raises PermissionError when another program holds the manifest open | RISK: MEDIUM | VERIFY: on Windows run a study of two sizes while the report of the base run is read in a loop and confirm that the study ends and the manifest is whole
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    run_layout.ensure_parent(temporary).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    return manifest_path, plot_paths


def _persisted_run(project_dir: Path, run_name: str, element_size: float,
                   before_replace=None) -> tuple[str, Path]:
    """
    Create a permanently-named run directory for one tested element size.

    Element size is no longer a run_config.py field (that file's own
    ELEMENT_SIZE was retired in Part 2 - a run's mesh, including its size,
    is now owned exclusively by the "Mesh (Create/Edit)" menu's tracked
    state, meshing.mesh_run_state). run_config.py is therefore copied
    UNMODIFIED; the persisted run's own mesh at this size is built
    separately, explicitly, via tools.mesh_menu.build_run_mesh() - see
    run_convergence_study() below - rather than by relying on run.py's old
    implicit "mesh if not already meshed" behaviour, which no longer exists.

    before_replace: called with no argument when a folder of this size stands, AFTER the lock
    check and BEFORE the folder is removed (GM.20.2.b4: the study takes the size's point off its
    record there, so that a kill at any later moment leaves a record without that point).
    """
    parent_dir = run_layout.run_root(project_dir, run_name)
    run_layout.require_current_layout(parent_dir)
    source = run_layout.config_file(parent_dir)
    if not source.is_file():
        raise PipelineError(f"No run configuration at {source}")

    from tagging import run_record

    run_layout.require_manifest(parent_dir)

    persisted_name = run_layout.child_ref(run_name, element_size)
    target_dir = run_layout.run_root(project_dir, persisted_name)
    # WINDOWS-UNTESTED [W-040]: a convergence child now lives inside its base run (<run>/studies/convergence/<size>mm), which makes every path of a child about 23 characters longer than a run at the runs/ level (the file names inside it are unchanged); a long project name, run name and size on Windows could therefore reach the path length limit sooner | RISK: MEDIUM | VERIFY: on a real Windows machine run a convergence study of a run with a 40-character name in a project with a 40-character name and confirm the child is created and solved
    if target_dir.exists():
        # Never under a live solve or mesh build of that child (GM.20.2.b2): RunLocked, a
        # PipelineError, before the folder is removed.
        run_lock.refuse_if_locked(target_dir)
        if before_replace is not None:
            before_replace()
        remove_tree(target_dir)
    target_dir.mkdir(parents=True)

    # The child has the tags of the run it studies, byte for byte, and a record of kind
    # "convergence_child" (never "the previous run").
    run_record.replicate_manifest(parent_dir, target_dir)
    shutil.copy2(source, run_layout.config_file(target_dir))
    run_record.write_record(target_dir, run_record.KIND_CONVERGENCE_CHILD,
                            tags_source=run_name, parent=run_name)
    return persisted_name, target_dir


def delete_convergence_study(project_dir: Path, run_name: str) -> None:
    """
    Delete an existing convergence study's persisted run folders and its
    manifest.

    Reads which folders to delete from the manifest itself, not by guessing
    the naming convention, so a study built under a future naming change is
    still deleted correctly by whichever version of this function wrote it.

    Raises:
        PipelineError: If no study exists for this run_name.
    """
    project_dir = Path(project_dir).resolve()
    manifest_path = _study_manifest_path(project_dir, run_name)

    # Never under a live study, solve or mesh build (GM.20.2.b2): the lock of the base run and of
    # each size run is read FIRST, before the manifest is looked for (round 2: a study that is
    # being written has no manifest yet); RunLocked (a PipelineError, the lock's one line),
    # nothing removed.
    run_lock.refuse_if_locked(run_layout.run_root(project_dir, run_name))

    if not manifest_path.is_file():
        raise PipelineError(
            f"No convergence study exists for '{run_name}' - nothing to delete."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for size_entry in manifest.get("sizes", []):
        folder_name = size_entry.get("run_name")
        if not folder_name:
            continue
        folder = run_layout.run_root(project_dir, folder_name)
        if folder.exists():
            remove_tree(folder, best_effort=True)

    # WINDOWS-UNTESTED [W-012]: deleting a file that another program holds open succeeds, but on Windows it raises PermissionError: the two former bare unlink calls (cli.py, when a tag is removed, and tools/convergence.py, when a convergence study is deleted) now go through core.fs_safety.remove_file, which clears a read-only flag and otherwise reports a blocked file by name (untag: a note, because the stale tagging file is rebuilt on demand; study delete: a PipelineError that says to close the program and repeat): verified headless on Windows Server 2025 and 2022 (T16, run 10): with a file really held open a plain unlink fails, remove_file returns False in best-effort mode and otherwise raises a PipelineError naming the file (PermissionError WinError 32), a convergence study whose manifest is held open stops with a named error, and the file is removed once the handle is closed | RISK: LOW | VERIFY: with Gmsh open on the tagging file run fea untag on a real desktop and read the note
    remove_file(manifest_path)
    # The plots and everything else the study created in its own folder go with it.
    study_folder = run_layout.study_dir(run_layout.run_root(project_dir, run_name))
    if study_folder.exists():
        remove_tree(study_folder, best_effort=True)
    studies_folder = run_layout.studies_dir(run_layout.run_root(project_dir, run_name))
    if studies_folder.is_dir() and not any(studies_folder.iterdir()):
        studies_folder.rmdir()


def existing_study_sizes(project_dir: Path, run_name: str) -> set[float]:
    """
    The mesh sizes already present in a run's convergence record, or an
    empty set if no record exists yet.

    Lets a caller (cli.py's menu) decide, BEFORE calling
    run_convergence_study(), which of the sizes the user just typed are
    genuinely new versus already-recorded and need a re-solve confirmation -
    the "decide what to do" step this project keeps separate from "do it",
    matching how other menu actions (e.g. delete confirmations) already
    resolve the user's intent in cli.py before calling into core logic.
    """
    project_dir = Path(project_dir).resolve()
    # Through the one read side (GM.20.2.b4): a size whose run does not hold the solve the record
    # describes is not "already present".
    manifest = read_study_record(run_layout.run_root(project_dir, run_name))
    if manifest is None:
        return set()
    return {float(entry["size"]) for entry in manifest.get("sizes", [])}


def _node_sets_from_input(inp_path: Path) -> dict[str, set[int]]:
    """
    Read the named node sets out of a CalculiX input file.

    The sets are written by the pipeline from the tagged faces and edges, so
    they are exactly the boundary conditions. Reading them back is cheaper and
    more reliable than threading them through the run.
    """
    sets: dict[str, set[int]] = {}
    current: str | None = None

    for line in Path(inp_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("**"):
            continue
        if stripped.startswith("*"):
            upper = stripped.upper()
            current = None
            if upper.startswith("*NSET"):
                for part in stripped.split(","):
                    if part.strip().upper().startswith("NSET="):
                        current = part.split("=", 1)[1].strip().upper()
                        sets.setdefault(current, set())
            continue
        if current is None:
            continue
        for piece in stripped.split(","):
            piece = piece.strip()
            if piece.isdigit():
                sets[current].add(int(piece))

    return sets


def _generated_node_sets(inp_path: Path) -> set[str]:
    """The names (uppercased, as _node_sets_from_input names them) of the node sets that a
    CalculiX input file writes with GENERATE (`*NSET,NSET=A,GENERATE` and then first, last, step).
    _node_sets_from_input reads such a line as three node ids, so a watched quantity (G6.5.2.a)
    reads no value from such a set: it fails closed on it (A4). The clean-stress use of
    _node_sets_from_input is unchanged."""
    generated: set[str] = set()
    # WINDOWS-UNTESTED [W-088]: the solver input is read as UTF-8 with universal newlines, as _node_sets_from_input reads it, while pygccx writes it in the platform's default encoding with CRLF on Windows (W-029); the deck is ASCII, so the NSET lines and the GENERATE word are assumed to read the same | RISK: LOW | VERIFY: on Windows a study with --watch on a tag of a solved run gives the same watched values as on macOS
    for line in Path(inp_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.upper().startswith("*NSET"):
            continue
        parts = [part.strip() for part in stripped.split(",")]
        names = [part.split("=", 1)[1].strip().upper() for part in parts
                 if part.upper().startswith("NSET=")]
        if names and any(part.upper() == "GENERATE" for part in parts[1:]):
            generated.update(names)
    return generated


def richardson_extrapolate(sizes: list[float], values: list[float]) -> dict | None:
    """
    Estimate the mesh-independent (h -> 0) limit of a converging sequence
    using the finest three points, via generalized Richardson extrapolation
    for UNEQUAL refinement ratios (Celik et al. 2008 / Roache's GCI method) -
    NOT the simple constant-ratio two-point formula, which silently produces
    a wrong limit and a wrong apparent order when the refinement ratio
    between steps is not constant (confirmed against real literature before
    implementing, since this project's sizes list is user-supplied and has
    no reason to be evenly spaced, e.g. [5, 4, 3, 2.5]).

    Args:
        sizes: Element sizes, mm. Any order - internally sorted ascending
            (finest first) to select the finest three points.
        values: The corresponding result values (e.g. max displacement or
            peak stress) at each size, same order as `sizes`.

    Returns:
        A dict with keys "extrapolated_value", "apparent_order",
        "finest_size", "finest_value", "percent_from_estimate" (how far the
        finest tested value sits from the extrapolated estimate, as a
        fraction), and (G6.5.2.e) "e_a21" (|(f1 - f2) / f1|, a fraction) and
        "gci_fine" (the discretisation band GCI_fine21 = GCI_SAFETY_FACTOR
        e_a21 / (r21^p - 1), a fraction of f1; both null when f1 is 0 or
        either is not finite) - or None if fewer than 3 points are available, or the
        computed apparent order is nonsensical (non-positive, meaning the
        sequence is not actually behaving like a converging power series -
        e.g. diverging without bound, as peak stress does at a singularity).
        A None result must be treated as "cannot estimate," never defaulted
        to a printed zero or an omitted-but-implied value. The arithmetic and
        the reason word of a None (or of a null band) are
        extrapolate_with_reason's; this function returns its estimate.

    KNOWN, NAMED LIMITATION (a genuine mathematical property of 3-point
    Richardson extrapolation, not an implementation gap): the monotonic-
    convergence-ratio guard used here (same sign, and the finer pair's
    difference smaller in magnitude than the coarser pair's - the standard
    GCI/Celik et al. criterion, 0 < eps21/eps32 < 1) correctly rejects
    oscillating sequences and STRONG/FAST divergence (confirmed directly:
    a synthetic f(h)=1/h singularity-mimic correctly returns None). It
    CANNOT, from only 3 points, always distinguish genuine slow
    convergence from a WEAK power-law divergence (e.g. a synthetic
    f(h)=100*h^-0.3 case still satisfies the same local ratio test and
    produces a plausible-looking but wrong extrapolated value - confirmed
    directly, not theorised). This is a known property of small-sample
    Richardson extrapolation in the literature, not something a stricter
    threshold can cleanly close without also risking rejecting genuinely
    slow-but-real engineering convergence, so no such threshold is applied
    here. For THIS pipeline's actual singularity behaviour (a re-entrant
    corner or point-load stress concentration), the growth is typically
    much sharper than a weak 0.3-order case, so the guard is expected to
    catch the practically-relevant failure mode - but this is not an
    airtight guarantee for an arbitrary sequence, and should not be
    represented as one.
    """
    return extrapolate_with_reason(sizes, values)[0]


def extrapolate_with_reason(sizes: list[float], values: list) -> tuple[dict | None, str | None]:
    """THE arithmetic of richardson_extrapolate (see its docstring), with the reason word when it
    gives no estimate or no band (G6.5.2.e; EXTRAPOLATION_REASONS): (estimate, None) with a band;
    (estimate, "finest_zero" or "not_finite") with e_a21 and gci_fine null; (None, word) with no
    estimate. The band (Celik et al. 2008, eq. (5), (7)): e_a21 = |(f1 - f2) / f1| and
    GCI_fine21 = GCI_SAFETY_FACTOR e_a21 / (r21^p - 1), with f1 the finest value and r21 = h2/h1."""
    if len(sizes) < 3:
        return None, FEWER_THAN_THREE

    paired = sorted(zip(sizes, values), key=lambda pair: pair[0])
    (h1, f1), (h2, f2), (h3, f3) = paired[0], paired[1], paired[2]

    eps21 = f2 - f1
    eps32 = f3 - f2

    # Both differences must be non-zero and of the same sign for the
    # three-point series to behave like a single converging power law at
    # all - if the sequence has reversed direction or gone flat between
    # steps, there is no sensible order to fit.
    if eps21 == 0 or eps32 == 0:
        return None, ZERO_DIFFERENCE
    if (eps32 > 0) != (eps21 > 0):
        return None, OSCILLATORY

    # GENUINE CONVERGENCE REQUIRES THE FINER PAIR'S DIFFERENCE TO BE
    # SMALLER IN MAGNITUDE THAN THE COARSER PAIR'S - this is what "closing
    # in on a limit as h -> 0" actually means, and it is NOT automatically
    # guaranteed by a positive fitted apparent order alone. A sequence like
    # f(h) = 1/h (a genuine singularity-growth pattern) technically fits a
    # power law with a positive-looking p from the formula below, but its
    # successive differences GROW rather than shrink as the mesh refines -
    # confirmed directly by testing this exact case before relying on the
    # order check alone, which missed it. Reject before ever computing an
    # apparent order from a sequence that is not actually behaving this way.
    if abs(eps21) >= abs(eps32):
        return None, NOT_MONOTONE

    r21 = h2 / h1
    r32 = h3 / h2
    s = 1 if (eps32 / eps21) > 0 else -1

    try:
        # Fixed-point iteration for the implicit apparent-order equation
        # (Celik et al. 2008): p = (1/ln r21) * |ln|eps32/eps21| + q(p)|,
        # q(p) = ln((r21^p - s) / (r32^p - s)). Starting from q=0 and
        # iterating converges quickly for a genuinely well-behaved sequence;
        # a sequence that does not actually converge like a power law
        # (diverging, oscillating) will fail to settle or produce a
        # nonsensical p, caught below rather than trusted.
        q = 0.0
        p = abs(np.log(abs(eps32 / eps21)) + q) / np.log(r21)
        for _ in range(50):
            denom21 = r21 ** p - s
            denom32 = r32 ** p - s
            if denom21 == 0 or denom32 == 0 or denom21 / denom32 <= 0:
                return None, ORDER_OUT_OF_RANGE
            q = np.log(denom21 / denom32)
            new_p = abs(np.log(abs(eps32 / eps21)) + q) / np.log(r21)
            if abs(new_p - p) < 1e-9:
                p = new_p
                break
            p = new_p
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return None, ORDER_OUT_OF_RANGE

    # A non-positive or absurdly large apparent order means the three
    # points are not actually behaving like a converging power series -
    # exactly the diverging-toward-a-singularity case this function must
    # refuse to extrapolate, per this project's own founding discipline
    # against confident wrong numbers.
    if not np.isfinite(p) or p <= 0 or p > 20:
        return None, ORDER_OUT_OF_RANGE

    growth = r21 ** p - 1
    extrapolated = f1 + (f1 - f2) / growth
    if not np.isfinite(extrapolated):
        return None, NOT_FINITE
    if not extrapolated:
        return None, EXTRAPOLATED_ZERO

    percent_from_estimate = (
        abs((f1 - extrapolated) / extrapolated) if extrapolated else None
    )
    if percent_from_estimate is None or not np.isfinite(percent_from_estimate):
        return None, NOT_FINITE

    estimate = {
        "extrapolated_value": float(extrapolated),
        "apparent_order": float(p),
        "finest_size": float(h1),
        "finest_value": float(f1),
        "percent_from_estimate": float(percent_from_estimate),
        "e_a21": None,
        "gci_fine": None,
    }
    if f1 == 0:
        return estimate, FINEST_ZERO
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        e_a21 = np.abs(np.float64(f1 - f2) / np.float64(f1))
        gci_fine = GCI_SAFETY_FACTOR * e_a21 / np.float64(growth)
    if not (np.isfinite(e_a21) and np.isfinite(gci_fine)):
        return estimate, NOT_FINITE
    estimate["e_a21"] = float(e_a21)
    estimate["gci_fine"] = float(gci_fine)
    return estimate, None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _plastic_fields(results_dir: Path) -> dict[str, Any]:
    """
    The plastic keys of a convergence record, read from the child run's OWN
    plasticity_report.json (the all-node maximum and the state the run decided)
    and plasticity_boundary_report.json (the boundary-excluded maximum, written by
    run.py with the run's live node sets). One computation per run: nothing is
    recomputed here.

    Returns {} for a child with no plasticity_report.json (every elastic run), so
    an elastic study's records and manifest are exactly what they were.
    Otherwise: max_peeq (all nodes), peeq_clean (None unless status "ok"),
    peeq_clean_node, peeq_clean_status ("ok" | "all_excluded" | "unavailable" |
    "not_recorded" when the child has no readable boundary report, for example a
    run made by older code), peeq_clean_reason, plastic_state.
    """
    status = _read_json(run_layout.plasticity_report_file(results_dir))
    if status is None:
        return {}
    fields: dict[str, Any] = {
        "max_peeq": status.get("max_peeq"),
        "plastic_state": status.get("state"),
        "peeq_clean": None,
        "peeq_clean_node": None,
        "peeq_clean_status": "not_recorded",
        "peeq_clean_reason": "the run has no readable plasticity_boundary_report.json",
    }
    boundary = _read_json(run_layout.plasticity_boundary_report_file(results_dir))
    if boundary is not None and boundary.get("boundary_excluded_status") in (
            "ok", "all_excluded", "unavailable"):
        fields["peeq_clean_status"] = boundary["boundary_excluded_status"]
        fields["peeq_clean_reason"] = boundary.get("boundary_excluded_reason")
        if boundary["boundary_excluded_status"] == "ok":
            fields["peeq_clean"] = boundary.get("boundary_excluded_max_peeq")
            fields["peeq_clean_node"] = boundary.get("boundary_excluded_max_peeq_node")
    return fields


def _plastic_failure_reason(results_dir: Path) -> str | None:
    """
    A reason for the failed entry of a size that exited non-zero, ONLY when the
    child's own plasticity_report.json says its plastic result is not valid (state
    not passed). Exit code 2 can also come from the equilibrium, symmetry or
    validation checks, so for a child whose plastic state is passed (or that has no
    plastic record) nothing is said: a plastic explanation of a failure that was
    caused by something else would be a wrong explanation that looks fine. The text
    does not claim to be the only cause. The refusal itself (not recording the size)
    is roadmap item 29 and is not repeated here.
    """
    status = _read_json(run_layout.plasticity_report_file(results_dir))
    if status is None or status.get("passed") is not False:
        return None
    fields = _plastic_fields(results_dir)
    clean = fields["peeq_clean"]
    clean_text = (f"{clean:.4g}" if isinstance(clean, (int, float))
                  else f"n/a ({fields['peeq_clean_status']})")
    limit = status.get("curve_limit_peeq")
    limit_text = f"{limit:g}" if isinstance(limit, (int, float)) else "none (perfectly plastic)"
    peak = status.get("max_peeq")
    peak_text = f"{peak:.4g}" if isinstance(peak, (int, float)) else "n/a"
    return (f"the plastic result of this size is not valid (plastic state "
            f"{status.get('state')}): all-node max PEEQ {peak_text}, boundary-excluded max "
            f"PEEQ {clean_text}, curve limit {limit_text}. (Other checks may also have failed.)")


def peeq_extrapolation(records: list[dict[str, Any]]) -> tuple[dict | None, str | None]:
    """
    Richardson estimate of the boundary-excluded max PEEQ, with the reason when there
    is none. (None, None) for a study with no plastic record (elastic: nothing to say).

    Guard, same discipline as the stress guard: the estimate is made ONLY if every
    plastic record has peeq_clean_status "ok", there are at least three sizes, and
    richardson_extrapolate accepts the series (monotone, order in (0, 20]), AND
    peeq_clean_assessment(records)["state"] is "converged" (reason
    "convergence_not_established" otherwise; one rule for console, manifest, report
    data and HTML, so no estimate is printed next to "NOT established"). The
    ALL-NODE series is never extrapolated: it is known not to converge at a clamp,
    and a Richardson fit of a weak divergence can look plausible (see
    richardson_extrapolate's own note). PROVISIONAL (rule validated on one geometry).

    G6.5.2.j: on a hex study the rule of hex_estimate_reason on the plastic records (hex_study,
    fewer_than_three, hex_not_all_directions) comes after not_ok_status and before the tet rules,
    the order of EXTRAPOLATION_REASONS; richardson_extrapolate is fed h = estimate_h (the same h
    as every other estimate: cell_size on hex).
    """
    plastic = [r for r in records if "max_peeq" in r]
    if not plastic:
        return None, None
    if len(plastic) != len(records):
        # A plastic study that also holds records made without plastic output (older
        # code or a non-plastic child): the series is not one quantity, so no estimate.
        return None, "mixed_plastic_and_non_plastic_records"
    if any(r.get("peeq_clean_status") != "ok" or r.get("peeq_clean") is None for r in plastic):
        return None, "not_ok_status"
    if is_hex_study(records):
        hex_reason = hex_estimate_reason(plastic)
        if hex_reason is not None:
            return None, hex_reason
    if len(plastic) < 3:
        return None, "fewer_than_three"
    estimate = richardson_extrapolate([estimate_h(r) for r in plastic],
                                      [r["peeq_clean"] for r in plastic])
    if estimate is None:
        return None, "not_monotone"
    # G1 (CRITIC_3): the estimate is a convergence claim, so it is gated on the SAME
    # verdict as the printed convergence statement. Richardson sees only the three
    # finest sizes; the verdict sees the whole series (clause iii of the pre-fixed gate).
    verdict = peeq_clean_assessment(records)
    if verdict is None or verdict["state"] != "converged":
        return None, "convergence_not_established"
    return estimate, None


# --------------------------------------------------------------------------- #
# The plots of a study (G6.5.5.a: one plot per watched quantity; the estimates read, not made)
# --------------------------------------------------------------------------- #

WATCH_PLOT_KEY_PREFIX = "watched:"
"""The key of a watched quantity's plot in the manifest's `plots` (G6.5.5.a): this prefix and the
quantity as its entry names it (for example 'watched:mises:FIX'). The keys displacement, stress and
peeq keep their names."""

PLOT_VERDICT_WORDS = {CONVERGED: "CONVERGED", NOT_SETTLED: "NOT SETTLED",
                      NOT_ESTABLISHED: "CONVERGENCE NOT ESTABLISHED", NOT_JUDGED: "NOT JUDGED"}
"""The verdict words as the menu's verdict block prints them (watch_verdict_line), for the legend of
a watched plot and the report page (G6.5.5.a); a null verdict reads 'no verdict'."""

_FILE_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def watched_plot_key(quantity: str) -> str:
    """The key of the plot of a watched quantity in the manifest's `plots` (G6.5.5.a)."""
    return WATCH_PLOT_KEY_PREFIX + quantity


def watched_plot_names(watched: list[dict[str, Any]]) -> dict[str, str]:
    """THE file name of the plot of each watched quantity of one write (G6.5.5.a), {quantity: name}:
    'convergence_watch_<kind>_<tag>.png', each character of kind and tag that is not an ASCII
    letter, a digit, '_' or '-' written as '-' (no ':' in a file name: Windows). A name already
    given in this write, compared ignoring capital letters (macOS and Windows treat two such names
    as one file), gets '_2', '_3', ... before '.png', in the order of the list, so two quantities
    never share a file."""
    # WINDOWS-UNTESTED [W-G655A-1]: a watched plot is named convergence_watch_<kind>_<tag>.png with every character outside [A-Za-z0-9_-] written as '-' and names that differ only by capital letters numbered apart, so the name is legal and distinct on NTFS; a very long tag makes a long path (the 260-character limit) | RISK: LOW | VERIFY: on Windows run a study with --watch mises:<tag> on a tag with a long name and on two tags that differ only by case, and open both plots from the report
    names: dict[str, str] = {}
    taken: set[str] = set()
    for entry in watched:
        stem = (f"convergence_watch_{_FILE_UNSAFE.sub('-', str(entry['kind']))}_"
                f"{_FILE_UNSAFE.sub('-', str(entry['tag']))}")
        name, count = stem, 1
        while name.lower() in taken:
            count += 1
            name = f"{stem}_{count}"
        taken.add(name.lower())
        names[entry["quantity"]] = name + ".png"
    return names


def touches_condition(entry: dict[str, Any]) -> bool:
    """THE gate of every report door on a watched entry's extrapolated value and band (G6.5.5.a):
    True when the entry names a condition its tag shares a node with, or carries the word
    touches_condition as its reason or its extrapolation_reason. Read from the entry itself, never
    trusting that its stored extrapolation is null: such an entry shows no extrapolated value and
    no band on the report page, in the report data file or on its plot."""
    return (bool(entry.get("condition")) or entry.get("reason") == TOUCHES_CONDITION
            or entry.get("extrapolation_reason") == TOUCHES_CONDITION)


def shown_extrapolation(entry: dict[str, Any]) -> dict | None:
    """The extrapolation of a watched entry as the plot and the report show it (G6.5.5.a): None
    when the entry touches a condition (touches_condition) or holds no extrapolated value, else the
    stored object unchanged."""
    if touches_condition(entry):
        return None
    estimate = entry.get("extrapolation")
    if not isinstance(estimate, dict) or estimate.get("extrapolated_value") is None:
        return None
    return estimate


def band_limits(estimate: dict | None) -> list[float] | None:
    """[low, high] of the discretisation band of an estimate (G6.5.5.a): its finest value -/+
    |finest value| x gci_fine, the band of band_line; None when the estimate holds no band."""
    if not estimate or estimate.get("gci_fine") is None:
        return None
    finest = float(estimate["finest_value"])
    half = abs(finest) * float(estimate["gci_fine"])
    return [finest - half, finest + half]


def verdict_word_shown(word: str | None) -> str:
    """A verdict word as the menu prints it (PLOT_VERDICT_WORDS); null and an unknown word read
    'no verdict'."""
    return PLOT_VERDICT_WORDS.get(word, "no verdict") if word is not None else "no verdict"


def watched_plot_data(entry: dict[str, Any]) -> dict[str, Any]:
    """THE data of the plot of one watched quantity (G6.5.5.a), a pure function of its entry; the
    drawing only renders it. {quantity, title, x, y, estimate, band, legend, touches}:
    x the node count of each row, coarsest first (the axis is the node count on a log scale: the
    typed size of a hex study is not its element size); y each row's value (null where the row has
    none: not drawn); estimate the extrapolated value of shown_extrapolation and band its
    band_limits, both null where the entry touches a condition or holds none; legend the label of
    the solved values with the verdict word; touches True where the entry touches a condition,
    whose tag the second line of the title then names."""
    estimate = shown_extrapolation(entry)
    touches = touches_condition(entry)
    title = f"{entry['quantity']} ({entry['unit']})"
    if touches:
        condition = entry.get("condition")
        tag = condition.get("tag") if isinstance(condition, dict) else None
        title += (f"\n(shares a node with {tag or 'a boundary condition'}: no verdict, no "
                  f"extrapolated value)")
    return {
        "quantity": entry["quantity"],
        "title": title,
        "x": [row["nodes"] for row in entry["rows"]],
        "y": [row["value"] for row in entry["rows"]],
        "estimate": estimate["extrapolated_value"] if estimate else None,
        "band": band_limits(estimate),
        "legend": f"solved values (verdict: {verdict_word_shown(entry.get('verdict'))})",
        "touches": touches,
    }


_BAND_LABEL = "discretisation band (GCI, finest size)"


def _draw_band_and_estimate(ax, estimate: float | None, band: list[float] | None) -> None:
    """The shaded band and the dashed estimated value of one plot, each only where it is given."""
    if band is not None:
        ax.axhspan(band[0], band[1], color="#d1242f", alpha=0.12, label=_BAND_LABEL)
    if estimate is not None:
        ax.axhline(estimate, color="#d1242f", linestyle="--", label="estimated converged value")


def _draw_watched_plot(plt, data: dict[str, Any], path: Path) -> None:
    """Render watched_plot_data to a PNG: the solved values against the node count (log x, one tick
    per node count), the band and the estimate where the data holds them."""
    from matplotlib.ticker import NullLocator

    fig, ax = plt.subplots(figsize=(7, 5))
    pairs = [(x, y) for x, y in zip(data["x"], data["y"]) if y is not None]
    if pairs:
        ax.plot([p[0] for p in pairs], [p[1] for p in pairs], "o-", color="#1f6feb",
                label=data["legend"])
    else:
        ax.text(0.5, 0.5, "no value was recorded", transform=ax.transAxes, ha="center",
                va="center", color="#666666")
    _draw_band_and_estimate(ax, data["estimate"], data["band"])
    ax.set_xscale("log")
    ticks = sorted({x for x in data["x"] if isinstance(x, (int, float)) and x > 0})
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{tick:,}" for tick in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Nodes (log scale; finer mesh to the right)")
    ax.set_ylabel(data["title"].split("\n")[0])
    ax.set_title(data["title"])
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def generate_convergence_plots(records: list[dict[str, Any]], output_dir: Path,
                               displacement_extrapolation: dict | None = None,
                               stress_extrapolation: dict | None = None,
                               watched: list[dict[str, Any]] | None = None) -> dict[str, Path]:
    """
    Render displacement-vs-size and stress-vs-size PNG charts for a
    completed convergence study.

    Args:
        records: The study's records, sorted coarsest-first (as
            run_convergence_study() builds them).
        output_dir: Where to save the PNGs - the study's own folder inside
            the base run (run_layout.study_dir), next to the study manifest,
            so deleting the study removes its plots with it.
        displacement_extrapolation, stress_extrapolation (G6.5.5.a): the two
            objects the manifest holds (write_study_record makes them first):
            the dashed line is READ from them, never computed here, and the
            shaded discretisation band is drawn where the object holds
            gci_fine (band_limits). The stress plot keeps its own gate: no
            estimate and no band unless the finest record's
            peak_on_boundaries is [] (confirmed away from every boundary).
        watched (G6.5.5.a): the manifest's watched entries, or None: one plot
            per entry (watched_plot_data, drawn AFTER `watched` is made),
            named by watched_plot_names, under the key watched_plot_key.

    Returns:
        {"displacement": Path, "stress": Path} - only the "stress" key is
        present if any record actually has a peak_mises value. A plastic study
        (records with "max_peeq") also gets "peeq"; a study with watched
        quantities one "watched:<quantity>" key per quantity.
    """
    import matplotlib
    matplotlib.use("Agg")  # Headless: this runs from a CLI/solver context
                            # with no guaranteed display, same reasoning as
                            # every other non-interactive image this
                            # pipeline writes to disk.
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    sizes = [record["element_size"] for record in records]
    displacements = [record["max_displacement"] for record in records]

    # The x axis stays the element size of each record; the dashed line is the manifest's own
    # estimate (G6.5.5.a: read, not recomputed), the band where it holds one.
    disp_extrap = displacement_extrapolation

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sizes, displacements, "o-", color="#1f6feb", label="solved values")
    _draw_band_and_estimate(
        ax, disp_extrap["extrapolated_value"] if disp_extrap else None, band_limits(disp_extrap))
    ax.set_xlabel("Element size (mm)")
    ax.set_ylabel("Max displacement (mm)")
    ax.set_title("Mesh convergence - displacement")
    ax.invert_xaxis()  # Finer mesh (smaller size) reads left-to-right as
                        # "more refined", matching the printed table's own
                        # coarsest-to-finest reading order reversed visually
                        # for the more common "refining rightward" chart
                        # convention.
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    disp_path = output_dir / "convergence_displacement.png"
    fig.savefig(disp_path, dpi=150)
    plt.close(fig)
    paths["displacement"] = disp_path

    stresses = [record.get("peak_mises") for record in records]
    if all(value is not None for value in stresses):
        on_boundaries = records[-1].get("peak_on_boundaries")
        # Guard, per the hard rule confirmed with Alekh: extrapolation for
        # stress is computed ONLY when the peak is confirmed away from
        # every boundary condition (on_boundaries == [], the empty-list
        # case _clean_peak_stress produces for "checked and genuinely away
        # from all of them" - distinct from None, which means unknown or
        # unavailable, not confirmed either way). G6.5.5.a: the estimate is
        # the manifest's own object, read here behind the same gate.
        stress_extrap = stress_extrapolation if on_boundaries == [] else None

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(sizes, stresses, "o-", color="#1f6feb", label="solved values")
        _draw_band_and_estimate(
            ax, stress_extrap["extrapolated_value"] if stress_extrap else None,
            band_limits(stress_extrap))
        ax.set_xlabel("Element size (mm)")
        ax.set_ylabel("Peak von Mises stress (MPa)")
        if on_boundaries:
            ax.set_title(
                "Mesh convergence - peak stress\n"
                "(expected divergence at a boundary condition - not a mesh-quality failure)"
            )
        else:
            ax.set_title("Mesh convergence - peak stress")
        ax.invert_xaxis()
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        stress_path = output_dir / "convergence_stress.png"
        fig.savefig(stress_path, dpi=150)
        plt.close(fig)
        paths["stress"] = stress_path

    # Plastic studies only: PEEQ vs size. An elastic study gets no third image.
    plastic = [r for r in records if "max_peeq" in r]
    if plastic:
        peeq_extrap, _ = peeq_extrapolation(records)
        fig, ax = plt.subplots(figsize=(7, 5))
        all_pairs = [(r["element_size"], r["max_peeq"]) for r in plastic
                     if r.get("max_peeq") is not None]
        if all_pairs:
            ax.plot([p[0] for p in all_pairs], [p[1] for p in all_pairs], "s--",
                    color="#8b949e",
                    label="all nodes (not expected to converge at a clamp)")
        ok_pairs = [(r["element_size"], r["peeq_clean"]) for r in plastic
                    if r.get("peeq_clean_status") == "ok" and r.get("peeq_clean") is not None]
        if ok_pairs:
            ax.plot([p[0] for p in ok_pairs], [p[1] for p in ok_pairs], "o-",
                    color="#1f6feb", label="away from constraints (PROVISIONAL rule)")
        if peeq_extrap is not None:
            ax.axhline(peeq_extrap["extrapolated_value"], color="#d1242f", linestyle="--",
                       label="estimated converged value (away from constraints)")
        ax.set_xlabel("Element size (mm)")
        ax.set_ylabel("Max equivalent plastic strain")
        ax.set_title("Mesh convergence - plastic strain\n"
                     "(the boundary-excluded rule is PROVISIONAL, one geometry only)")
        ax.invert_xaxis()
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        peeq_path = output_dir / "convergence_peeq.png"
        fig.savefig(peeq_path, dpi=150)
        plt.close(fig)
        paths["peeq"] = peeq_path

    # G6.5.5.a: one plot per watched quantity, from its entry alone (watched_plot_data).
    names = watched_plot_names(watched or [])
    for entry in watched or []:
        watch_path = output_dir / names[entry["quantity"]]
        _draw_watched_plot(plt, watched_plot_data(entry), watch_path)
        paths[watched_plot_key(entry["quantity"])] = watch_path

    return paths


def _clean_peak_stress(
    run_dir: Path, results_dir: Path, element_size: float
) -> dict[str, Any] | None:
    """
    Peak von Mises stress excluding nodes near a constraint, for one
    persisted convergence run - the SAME figure the pipeline's own regular
    per-run report already computes and prints as "Peak away from
    constraints" (postprocessing/clean_stress.py's compute_clean_stress()).

    This is deliberately a second CALL to that existing function, not a
    second implementation of its exclusion-radius logic - it re-derives
    compute_clean_stress()'s inputs from the persisted run's own files
    (parsed_results.npz for node ids/coordinates/mises, run_config.py for
    CONSTRAINTS, the solved .inp for node-set membership) because
    run.run() does not return these to its caller.

    Returns:
        None if there is nothing to compute (no stress result, no
        constraints, or the run's own files are missing) - the same "no
        result" convention compute_clean_stress() itself uses. Otherwise
        the raw dict compute_clean_stress() returns.
    """
    import run as run_module
    from postprocessing import clean_stress

    archive = run_layout.parsed_results_file(results_dir)
    inp_files = run_layout.inp_files(results_dir)
    if not archive.is_file() or not inp_files:
        return None

    try:
        data = np.load(archive)
        if "mises" not in data or "coordinates" not in data:
            return None
        parsed = {
            "node_ids": data["node_ids"],
            "coordinates": data["coordinates"],
            "mises": data["mises"],
        }
    except (KeyError, OSError, ValueError):
        return None

    config_path = run_layout.config_file(run_dir)
    if not config_path.is_file():
        return None
    module = run_module.load_config_module(config_path, "_convergence_clean_stress_config")
    constraints = list(getattr(module, "CONSTRAINTS", []))
    if not constraints:
        return None

    node_sets = {
        name: list(ids) for name, ids in _node_sets_from_input(inp_files[0]).items()
    }

    return clean_stress.compute_clean_stress(parsed, node_sets, constraints, element_size)


def run_convergence_study(
    project_dir: Path,
    run_name: str,
    sizes: list[float],
    force: bool = False,
    watch: list[dict[str, str]] | None = None,
    allow: dict[str, float] | None = None,
    auto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ONE door of a convergence study (terminal, menu and background job): `_study` below,
    under the lock of the BASE run (GM.20.2.b2). A study writes under `studies/` of its base run,
    so it is a writer of that run for its whole length.

    First a process that carries the token of a background job adopts the job's lock on the base
    run (run_lock.adopt_job; round 2: BEFORE every refusal, so the job's lock is released on
    each way out of this door; without a token, the terminal and the menu, it does nothing).
    Then a size that is not finite (inf, -inf, nan) is refused, before anything is read or
    written and before the lock of the base run is taken (StudyRefused, NOT_FINITE_SIZE). Then
    a base run whose run_config.py asks for an analysis type other than static is refused, before
    the lock is taken, before the mesh record is read and before any size run or folder under
    studies/ exists, on a tet and a hex base alike (G5.1.2.d1): StudyRefused with the one line of
    solving.analysis_options.refuse_unless_static; a type that cannot be read is that reader's
    PipelineError (status "error" of --json). Then
    the base run is held (what = "study") until the study has ended on any way out,
    KeyboardInterrupt included. A base run held by another live process, or a lock that cannot
    be checked: StudyLocked with the lock's own line, nothing read or written. Args and result:
    see `_study`.

    watch (G6.5.2.a): the items of --watch as parse_watch gives them, or None (the menu gives them
    when a quantity is watched, G6.5.3.c; a background job gives them when `fea start-study` was
    given --watch, G6.5.2.g). With items,
    after the analysis-type refusal and BEFORE the lock of
    the base run is taken, each tag is checked against the base run's tag list and, for a watched
    stress, the run's supports and loads are read (watch_plan): a tag that is not in the list is
    refused there (StudyRefused), before anything is built or written; so is a watched reaction
    that the reaction probe's rules refuse on the base run's run_config.py (G6.5.2.b).

    allow (G6.5.2.c): the items of --allow as parse_allow gives them ({"disp": fraction,
    "stress": fraction}, either key or both), or None (the menu gives none when no limit is typed
    and the study stores none, G6.5.3.c, nor does a background job whose `fea start-study` was not
    given --allow: the defaults). It sets the limit of the
    study's two verdicts and is written in the manifest.

    auto (G6.5.2.f): what parse_auto gives for --auto ({ratio, ratio_text, max_steps}), or None.
    With it `sizes` is [] and the study chooses its sizes step by step (_auto_study)."""
    project_dir = Path(project_dir).resolve()
    base_run_dir = run_layout.require_existing_run(project_dir, run_name)
    adopted = hold = plan = None
    try:
        try:
            adopted = run_lock.adopt_job(base_run_dir)
            for size in sizes:
                if not math.isfinite(size):
                    raise StudyRefused(NOT_FINITE_SIZE.format(size=size))
            _refuse_unless_static(base_run_dir, project_dir, run_name)
            if watch is not None:
                plan = watch_plan(base_run_dir, f"{project_dir.name}/{run_name}", watch)
            hold = run_lock.take(base_run_dir, run_lock.WHAT_STUDY)
        except run_lock.RunLocked as locked:
            raise StudyLocked(str(locked)) from None
        return _study(project_dir, run_name, sizes, force, plan, allow, auto)
    finally:
        if hold is not None:
            run_lock.release(hold)
        if adopted is not None:
            run_lock.release(adopted)


def _refuse_unless_static(base_run_dir: Path, project_dir: Path, run_name: str) -> None:
    """G5.1.2.d1: the guard of G5.1.2.d for the study door. NotStaticRun becomes StudyRefused
    with its text unchanged; the reader's PipelineError (a type that cannot be read) passes.
    G8.2.2.c: HistoryRun (a base run with a load history) becomes StudyRefused the same way, before
    any mesh, size run or folder under studies/ exists.
    G7.1.2.a (PLAN_AMENDMENT_A A1): then a base run whose run_config.py holds CENTRIFUGAL (a
    centrifugal load, read as run.py reads it: solving.centrifugal_options.run_has_centrifugal) is
    StudyRefused with the one line of centrifugal_options.study_line, before any size is meshed
    (--sizes, --auto and start-study alike: all reach this door): `fea run` would stop every size run
    after its mesh, since the solver input does not carry the load yet. A base run of another type or
    with a load history keeps the refusal above.
    G7.2.2.a (PLAN.md E5, Amendment A4): then a base run with local axes (LOCAL_AXES, or any entry with
    a "system", read as run.py reads them: solving.local_axes_options.run_has_local_axes) is
    StudyRefused with the one line of local_axes_options.study_line, before any size is meshed, for the
    same reason (`fea run` stops such a run)."""
    from solving import analysis_options, centrifugal_options, local_axes_options
    try:
        analysis_options.refuse_unless_static(base_run_dir, DOOR_CONVERGE,
                                              f"{project_dir.name}/{run_name}")
    except analysis_options.NotStaticRun as refusal:
        raise StudyRefused(str(refusal)) from None
    except analysis_options.HistoryRun as refusal:
        raise StudyRefused(str(refusal)) from None
    if centrifugal_options.run_has_centrifugal(base_run_dir):
        raise StudyRefused(centrifugal_options.study_line(f"{project_dir.name}/{run_name}"))
    if local_axes_options.run_has_local_axes(base_run_dir):
        raise StudyRefused(local_axes_options.study_line(f"{project_dir.name}/{run_name}"))


# --------------------------------------------------------------------------- #
# Adding watched quantities to a finished study from its stored results (G6.5.2.d)
# --------------------------------------------------------------------------- #

SIZES_OR_WATCH = ("the following arguments are required: --sizes (or --watch alone, which adds "
                  "watched quantities to a finished study from its stored results)")
"""The usage error of `fea converge` given neither --sizes nor --watch (exit 2, status usage_error)."""

ADD_FORCE = ("Nothing was added: --force belongs to a call that builds size runs (with --sizes); "
             "--watch without --sizes meshes and solves nothing. Leave out --force, or give --sizes.")

ADD_NO_STUDY = ("refused (no_study): the run {where} holds no convergence study (no study manifest "
                "with a recorded size), so --watch without --sizes has no stored results to add to. "
                "Give --sizes to build a study: fea converge {project} {run} --sizes a,b,c --watch ...")

ADD_UNUSABLE = ("refused (stored_size_unusable, cause {cause}): the {size:g} mm size run of the study "
                "of {where} {why}, so no watched quantity is added from its stored results; nothing "
                "was added or written. Solve that size again with --sizes {size:g} and the same "
                "--watch (it is built and solved anew), or delete the study.")

ADD_CAUSES = ("no_folder", "locked", "solve_failed", "no_results", "no_input", "remade",
              "config_changed")
"""The cause words of the refusal stored_size_unusable (G6.5.2.d), in the order they are checked
for each recorded size: the size run's folder is missing; it is held by a live lock of another
process (or its lock cannot be checked); it holds the marker of a solve that did not complete; it
has no parsed results file; it has not exactly one solver input; its run record was made after the
study record was last written (the folder was made again: _point_holds); its run_config.py differs
by sha256 from the base run's (a study copies the base run's file byte for byte into every size
run, _persisted_run)."""

WATCHED_RECORD_KEYS = ("watched_values", "watched_components", "watched_problems")
"""The keys of a record that belong to the watched quantities; an add call makes them anew."""


def added_line(sizes: list[float]) -> str:
    """The one line an add call prints before the report of the study."""
    listed = ", ".join(f"{size:g}" for size in sizes)
    noun = "size" if len(sizes) == 1 else "sizes"
    return (f"Added from the stored results of {len(sizes)} {noun} ({listed} mm); nothing was "
            f"meshed or solved.")


def add_watched_quantities(project_dir: Path, run_name: str, watch: list[dict[str, Any]],
                           allow: dict[str, float] | None = None) -> dict[str, Any]:
    """G6.5.2.d: `fea converge <project> <run> --watch KIND:TAG[,...] [--allow ...]` with NO
    --sizes. Adds watched quantities to the run's finished convergence study from the STORED
    results and solver input of every recorded size run: nothing is meshed or solved, no geometry
    is read, and no size run is created, removed or changed.

    Order: the typed items (parse_watch, already checked) are checked against the base run alone
    (the analysis-type refusal, then watch_plan: tags, the reaction refusals), before the lock;
    then the base run is held as a study holds it (run_lock.WHAT_STUDY; StudyLocked); then the RAW
    manifest is read (never through read_study_record, which drops a point quietly): no manifest,
    or one with no record, is refused (ADD_NO_STUDY); then every recorded size is checked
    (ADD_UNUSABLE, cause words ADD_CAUSES) before anything is computed or written. A refusal
    writes nothing and leaves no lock.

    The watched list after the call (KEEP): the stored `watched` entries in their stored order,
    each with its stored limit, then each typed item in the order typed; a quantity typed again
    keeps its place and takes the limit as typed now (no @PCT: its kind's default). The WatchPlan
    is made by watch_plan over that WHOLE list, so the stress guard, the conditions, the supports
    and the reaction readings cover stored and typed quantities alike. Every quantity of the list
    is computed again for EVERY recorded size (each record's watched_values, watched_components and
    watched_problems are made anew, never merged), and every recorded size is in watch.solved.

    Limits: with `allow` (--allow given) the study's two verdicts take it, as a --sizes call;
    without it the manifest's displacement_limit and stress_limit are carried (absent stays
    absent). created_at, run_name, base_element_size, sizes, records (but their watched keys) and
    replaced_not_completed are carried from the raw manifest; updated_at is the call's time; the
    plots are drawn again from the same records. One write (write_study_record).

    Returns the outcome of a study (records, report, plots, failed [], manifest_path, watched) and
    `added_from_stored` True and `sizes` (the recorded sizes in the manifest's order)."""
    project_dir = Path(project_dir).resolve()
    base_run_dir = run_layout.require_existing_run(project_dir, run_name)
    where = f"{project_dir.name}/{run_name}"
    adopted = hold = None
    try:
        try:
            adopted = run_lock.adopt_job(base_run_dir)
            _refuse_unless_static(base_run_dir, project_dir, run_name)
            # the typed words alone, as a --sizes call checks them (A1): refused before the lock
            watch_plan(base_run_dir, where, watch)
            hold = run_lock.take(base_run_dir, run_lock.WHAT_STUDY)
        except run_lock.RunLocked as locked:
            raise StudyLocked(str(locked)) from None
        return _add_from_stored(project_dir, run_name, base_run_dir, where, watch, allow)
    finally:
        if hold is not None:
            run_lock.release(hold)
        if adopted is not None:
            run_lock.release(adopted)


def _raw_study_manifest(base_run_dir: Path, project: str, run_name: str) -> dict[str, Any]:
    """The study manifest as it stands on disk (no point dropped), or StudyRefused (no_study) when
    it is absent or holds no record."""
    where = f"{project}/{run_name}"
    manifest_path = run_layout.study_manifest_file(base_run_dir)
    if not manifest_path.is_file():
        raise StudyRefused(ADD_NO_STUDY.format(where=where, project=project, run=run_name))
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise PipelineError(f"The study manifest of {where} cannot be read ({exc}); nothing was "
                            f"added.") from None
    if not isinstance(manifest, dict):
        raise PipelineError(f"The study manifest of {where} is not an object; nothing was added.")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise StudyRefused(ADD_NO_STUDY.format(where=where, project=project, run=run_name))
    for key in ("base_element_size", "created_at", "sizes"):
        if key not in manifest:
            raise PipelineError(f"The study manifest of {where} has no {key}; nothing was added.")
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("element_size"), (int, float)):
            raise PipelineError(f"The study manifest of {where} holds a record without an element "
                                f"size; nothing was added.")
    return manifest


def _unusable_cause(base_run_dir: Path, record: dict[str, Any],
                    updated_at: Any) -> tuple[str, str] | None:
    """(cause word, what is wrong in plain words) when the size run of a recorded point cannot
    give its stored results to an add call, else None. Read only."""
    import hashlib
    child = _size_run_dir(base_run_dir, record["element_size"])
    if not child.is_dir():
        return "no_folder", "has no folder"
    try:
        run_lock.refuse_if_locked(child)
    except run_lock.RunLocked as locked:
        return "locked", f"is in use ({str(locked).strip().rstrip('.')})"
    results = run_layout.results_dir(child)
    if run_layout.solve_failed_file(results).is_file():
        return "solve_failed", "holds the marker of a solve that did not complete"
    if not run_layout.parsed_results_file(results).is_file():
        return "no_results", "has no parsed results file"
    decks = run_layout.inp_files(results)
    if len(decks) != 1:
        return "no_input", ("has no solver input" if not decks else
                            f"has {len(decks)} solver inputs and none is chosen")
    if not _point_holds(base_run_dir, record, updated_at):
        return "remade", ("was made again after the study record was last written (its run "
                          "record is newer)")
    try:
        same = (hashlib.sha256(run_layout.config_file(child).read_bytes()).hexdigest()
                == hashlib.sha256(run_layout.config_file(base_run_dir).read_bytes()).hexdigest())
    except OSError:
        same = False
    if not same:
        return "config_changed", ("holds a run configuration that is not the base run's as it "
                                  "stands now (the two run_config files differ, or one cannot be "
                                  "read)")
    return None


def merged_watch_items(stored: Any, typed: list[dict[str, Any]], where: str) -> list[dict[str, Any]]:
    """The items of the watched list after an add call (KEEP, G6.5.2.d): the stored entries in
    their stored order, each with its stored `limit` fraction, then the typed items in the order
    typed; a typed quantity that is already stored (kind and tag compared case-insensitively)
    takes its place and the limit as typed (no @PCT: no limit, its kind's default). A stored
    entry that cannot be read is a PipelineError (never skipped)."""
    items: list[dict[str, Any]] = []
    for entry in stored or []:
        kind = entry.get("kind") if isinstance(entry, dict) else None
        tag = entry.get("tag") if isinstance(entry, dict) else None
        limit = entry.get("limit") if isinstance(entry, dict) else None
        if (kind not in WATCH_KINDS or not isinstance(tag, str) or not tag.strip()
                or isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or not 0 < limit < 1):
            raise PipelineError(f"The study manifest of {where} holds a watched entry that cannot "
                                f"be read ({entry!r}); nothing was added.")
        items.append({"kind": kind, "typed_tag": tag, "item": f"{kind}:{tag}",
                      "limit": float(limit)})
    for item in typed:
        key = (item["kind"], item["typed_tag"].upper())
        for index, held in enumerate(items):
            if (held["kind"], held["typed_tag"].upper()) == key:
                items[index] = item
                break
        else:
            items.append(item)
    return items


def _stored_allow(manifest: dict[str, Any]) -> dict[str, float] | None:
    """The limits a study manifest holds as the items of --allow, or None when it holds neither
    key (manifest_limits: a key that is not a fraction is a PipelineError)."""
    if "displacement_limit" not in manifest and "stress_limit" not in manifest:
        return None
    displacement_limit, stress_limit = manifest_limits(manifest)
    return {"disp": displacement_limit, "stress": stress_limit}


def _add_from_stored(project_dir: Path, run_name: str, base_run_dir: Path, where: str,
                     typed: list[dict[str, Any]],
                     allow: dict[str, float] | None) -> dict[str, Any]:
    """The part of add_watched_quantities under the lock of the base run."""
    manifest = _raw_study_manifest(base_run_dir, project_dir.name, run_name)
    records = manifest["records"]
    for record in records:
        unusable = _unusable_cause(base_run_dir, record, manifest.get("updated_at"))
        if unusable is not None:
            cause, why = unusable
            raise StudyRefused(ADD_UNUSABLE.format(cause=cause, size=record["element_size"],
                                                   where=where, why=why))
    watch = watch_plan(base_run_dir, where, merged_watch_items(manifest.get("watched"), typed, where))
    sizes = [record["element_size"] for record in records]
    watch.solved.update(sizes)
    made: list[dict[str, Any]] = []
    for record in records:
        size = record["element_size"]
        values, problems, components = watched_record_values(
            watch, size, _size_run_dir(base_run_dir, size), project_dir,
            run_layout.child_ref(run_name, size))
        point = {key: value for key, value in record.items() if key not in WATCHED_RECORD_KEYS}
        point["watched_values"] = values
        if components:
            point["watched_components"] = components
        if problems:
            point["watched_problems"] = problems
        made.append(point)
    limits = allow if allow is not None else _stored_allow(manifest)
    replaced = list(manifest.get(REPLACED_NOT_COMPLETED) or [])
    persisted = [(entry["size"], entry["run_name"]) for entry in manifest["sizes"]]
    # G6.5.2.f: the `auto` record of a study made by --auto is kept unchanged (never dropped); one
    # line says its stop is that of the --auto run and the verdicts are judged now.
    stored_auto = manifest.get("auto")
    manifest_path, plot_paths = write_study_record(
        base_run_dir, manifest.get("run_name", run_name), manifest["base_element_size"], made,
        persisted, manifest["created_at"], replaced, watch, limits, stored_auto)
    report = (build_report(made, limits) if len(made) >= 2 else
              "  Fewer than two sizes were recorded, so there is no convergence verdict.")
    auto_note = None
    if stored_auto is not None:
        names = ", ".join(stored_auto.get("judged") or []) if isinstance(stored_auto, dict) else ""
        stop = stored_auto.get("stop") if isinstance(stored_auto, dict) else None
        auto_note = AUTO_KEPT_LINE.format(stop=stop, names=names or "(none recorded)")
        report = f"\n  {added_line(sizes)}\n  {auto_note}\n{report}"
    else:
        report = f"\n  {added_line(sizes)}\n{report}"
    if replaced:
        report += "\n\n  " + replaced_line(sorted(replaced, reverse=True)) + "\n"
    watched = watch_assessment(base_run_dir, made, watch)
    report += watch_report(watched)
    outcome = {"records": made, "report": report, "plots": plot_paths, "failed": [],
               "manifest_path": manifest_path, "watched": watched, "added_from_stored": True,
               "sizes": sizes}
    if stored_auto is not None:
        outcome["auto"] = stored_auto
        outcome["auto_note"] = auto_note
    return outcome


STEP_RECORDED = "recorded"
STEP_FAILED = "failed"
STEP_HALTED = "halted"
"""What _solve_size did with one size: recorded its point; failed (the size is in `failed` and the
study may go on); halted (a resource stop by time or memory: the remaining sizes are not started)."""


class _StudyPoints:
    """The points a study holds and the ONE write of its record (GM.20.2.b4): the record as read,
    then changed ONLY at (a), when the folder of a recorded size is about to be removed
    (take_off_record), and at (b), when a new point is made (_solve_size). A size that is refused
    before its folder is touched, or that is never started, keeps its point. Every write of the
    record is write_record: the whole record from these. `auto` (G6.5.2.f, the record of a study
    made by --auto) is written only when it is set."""

    def __init__(self, project_dir: Path, run_name: str, base_run_dir: Path, base_size: float,
                 existing_manifest: dict[str, Any] | None, watch: "WatchPlan | None",
                 allow: dict[str, float] | None):
        self.project_dir, self.run_name, self.base_run_dir = project_dir, run_name, base_run_dir
        self.base_size, self.watch, self.allow = base_size, watch, allow
        self.auto: dict[str, Any] | None = None
        self.failed: list[dict[str, Any]] = []
        self.points: dict[float, dict[str, Any]] = {
            record["element_size"]: record
            for record in (existing_manifest or {}).get("records", [])}
        self.persisted_names: dict[float, str] = {
            entry["size"]: entry["run_name"]
            for entry in (existing_manifest or {}).get("sizes", [])}
        self.replaced: list[float] = list(
            (existing_manifest or {}).get(REPLACED_NOT_COMPLETED) or [])
        self.created_at = (existing_manifest["created_at"] if existing_manifest is not None
                           else datetime.now(timezone.utc).isoformat())

    def write_record(self) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        records_now = sorted(self.points.values(), key=lambda r: r["element_size"], reverse=True)
        persisted_now = sorted(self.persisted_names.items(), key=lambda p: p[0], reverse=True)
        _, plots_now = write_study_record(self.base_run_dir, self.run_name, self.base_size,
                                          records_now, persisted_now, self.created_at,
                                          self.replaced, self.watch, self.allow, self.auto)
        return records_now, plots_now

    def take_off_record(self, size: float) -> None:
        """(a): the folder of `size` is about to be removed. A size on record loses its point and
        is named in the list, and the record is written BEFORE the folder goes."""
        if size not in self.points and size not in self.persisted_names:
            return
        self.points.pop(size, None)
        self.persisted_names.pop(size, None)
        if self.watch is not None:
            self.watch.forget(_size_run_dir(self.base_run_dir, size))
        if size not in self.replaced:
            self.replaced.append(size)
        self.write_record()


def _solve_size(study: _StudyPoints, index: int, total: int, size: float,
                planned: dict[str, Any] | None, hex_geometry: dict[str, Any]) -> str:
    """THE one step of a study for one size, after its guard; shared by the --sizes loop of _study
    and the step loop of --auto (G6.5.2.f), never copied. It makes the size run's folder
    (_persisted_run), builds its mesh (the tet door, or the hex door with the planned divisions),
    solves it (run.run) and, when the solve is trusted, makes its point (b) and writes the record.
    Returns STEP_RECORDED, STEP_FAILED (the size is in study.failed) or STEP_HALTED (a resource
    stop by time or memory; the size is in study.failed)."""
    import run as run_module
    from core import resource_policy
    from meshing import mesh_run_state
    from tools import mesh_menu

    project_dir, watch = study.project_dir, study.watch
    failed, points, persisted_names, replaced = (study.failed, study.points,
                                                 study.persisted_names, study.replaced)
    persisted_name, target_dir = _persisted_run(
        project_dir, study.run_name, size,
        before_replace=lambda size=size: study.take_off_record(size))

    print(f"  [{index + 1}/{total}]  {size:g} mm ...", end="", flush=True)

    # run.py no longer meshes implicitly (Part 2) - each persisted
    # size-run needs its own mesh built explicitly first, via the same
    # build path the "Mesh (Create/Edit)" menu itself uses: the tet door for a
    # tet base, the hex door (with the planned divisions) for a hex base. Both
    # doors hold the one-writer lock of the child's folder themselves.
    try:
        if planned is not None:
            mesh_menu.build_run_hex_mesh(
                project_dir, persisted_name, planned["divisions"][0], planned["divisions"][1],
                planned["divisions"][2], hex_geometry["side_a_tag"], hex_geometry["side_b_tag"],
            )
        else:
            mesh_menu.build_run_mesh(
                project_dir, persisted_name, mesh_run_state.MESHER_TET, size,
            )
        exit_code = run_module.run(
            project_dir=project_dir,
            run_name=persisted_name,
            export_vtu=False,
            quiet=True,
        )
    except resource_policy.ResourceStop as exc:
        # The actual node count (checked by run.run's own preflight) or the
        # solve time exceeded a limit for this size: report it and go on.
        failed.append({"element_size": size, "run_name": persisted_name,
                       "exit_code": resource_policy.EXIT_CODE_RESOURCE_STOP,
                       "reason": str(exc)})
        print(f"  STOPPED (resource policy: {exc.reason})")
        if exc.reason in ("time_limit", "memory_exceeded"):
            # A solve that ran out of time or memory is a resource stop:
            # the remaining sizes are NOT started (exit 3: resource stop).
            print("  The study is stopped here: the remaining sizes were not started.")
            return STEP_HALTED
        return STEP_FAILED

    # run.run() returns a non-zero exit code (2) for a result it does not
    # trust: an invalid plastic result or a failed or inconclusive
    # validation. Such a solve is NOT recorded as a point of the study -
    # its numbers would otherwise be plotted and extrapolated as if they
    # were valid (roadmap item 29). Its run folder is kept so the failure
    # can be inspected.
    if exit_code != 0:
        failed_entry = {"element_size": size, "run_name": persisted_name,
                        "exit_code": exit_code}
        # Only when the child's own plastic state is not valid; see
        # _plastic_failure_reason (nothing is added for any other cause).
        plastic_reason = _plastic_failure_reason(run_layout.results_dir(target_dir))
        if plastic_reason:
            failed_entry["reason"] = plastic_reason
        failed.append(failed_entry)
        print(f"  FAILED (exit code {exit_code})")
        print(f"  The {size:g} mm solve ended with exit code {exit_code}: its result "
              f"is not trusted, so it is NOT recorded in the study. See the run "
              f"{persisted_name} for the reason.")
        return STEP_FAILED

    archive = run_layout.parsed_results_file(run_layout.results_dir(target_dir))
    data = np.load(archive)
    record = {
        "element_size": size,
        "run_name": persisted_name,
        "nodes": int(len(data["node_ids"])),
        "max_displacement": float(np.max(data["disp_magnitude"])),
    }
    if planned is not None:
        # Hex records only (a tet record keeps exactly its earlier keys).
        record["mesher_type"] = mesh_run_state.MESHER_HEX
        record["divisions"] = list(planned["divisions"])
        # G6.5.2.j: the h of the extrapolation, (V/N)^(1/3) from the lengths of the hex block and
        # this mesh's own counts (hex_cell_size, Celik et al. 2008 eq. (1)).
        record["cell_size"] = hex_cell_size(hex_geometry, planned["divisions"])

    # Plastic children only: the all-node and boundary-excluded max PEEQ, read
    # from the child's own report files. An elastic child adds nothing.
    record.update(_plastic_fields(run_layout.results_dir(target_dir)))

    # Stress metric: the SAME boundary-excluded "peak away from
    # constraints" value the run's own regular report already computes
    # and prints - not the raw, unfiltered whole-model peak, which
    # routinely sits on a constrained/loaded node and climbs without
    # bound under refinement (a modelling-singularity artefact, not a
    # real result - see module docstring). Falls back to the raw peak,
    # with no boundary claim, only when clean stress genuinely cannot
    # be computed (e.g. a run with no CONSTRAINTS at all).
    clean = None
    if "mises" in data:
        stress_size = size
        if planned is not None:
            # A hex child's own report (run.py) uses the size STORED in its mesh record
            # (the mean edge length), not the typed size: the study uses the same value.
            child_state = mesh_run_state.load_built_state(target_dir)
            if child_state is None:
                raise PipelineError(
                    f"The size run {persisted_name} has no mesh record after its build, so "
                    f"the element size of its stress figure cannot be read.")
            stress_size = float(child_state["element_size"])
        clean = _clean_peak_stress(target_dir, run_layout.results_dir(target_dir), stress_size)
    if clean is not None and not clean["all_excluded"]:
        record["peak_mises"] = clean["peak_clean"]
        record["peak_node"] = clean["peak_clean_node"]
        record["peak_on_boundaries"] = []
    elif clean is not None and clean["all_excluded"]:
        # Every node fell within a constraint's own exclusion radius -
        # there is no region away from a boundary condition to quote a
        # clean peak from at all, on this mesh. Report no usable stress
        # metric rather than silently falling back to the raw peak,
        # which would reintroduce exactly the bug this fix closes.
        record["peak_mises"] = None
        record["peak_node"] = None
        record["peak_on_boundaries"] = None
    elif "mises" in data:
        record["peak_mises"] = float(np.max(data["mises"]))
        record["peak_node"] = int(data["node_ids"][int(np.argmax(data["mises"]))])
        record["peak_on_boundaries"] = None
    else:
        record["peak_mises"] = None
        record["peak_node"] = None
        record["peak_on_boundaries"] = None

    if watch is not None:
        # G6.5.2.a: the watched values of THIS size, from its own results and solver input
        # (read anew: the folder was made by this call).
        watch.solved.add(size)
        values, problems, components = watched_record_values(watch, size, target_dir,
                                                             project_dir, persisted_name)
        record["watched_values"] = values
        if components:
            # G6.5.2.b: only when a reaction is watched, the components beside the magnitude
            record["watched_components"] = components
        if problems:
            record["watched_problems"] = problems

    # (b): the point is made; the record is written with it, and the size is no longer named
    # as replaced and not completed.
    points[size] = record
    persisted_names[size] = persisted_name
    if size in replaced:
        replaced.remove(size)
    study.write_record()
    print(f"  {record['nodes']:>7} nodes   "
          f"{record['max_displacement']:.6g} mm", end="")
    if record["peak_mises"] is not None:
        print(f"   {record['peak_mises']:.6g} MPa", end="")
    if "max_peeq" in record:
        clean = record["peeq_clean"]
        print(f"   PEEQ all-node {record['max_peeq']:.5g}, away from constraints "
              f"{f'{clean:.5g}' if clean is not None else 'n/a'}", end="")
    print()
    return STEP_RECORDED


# --------------------------------------------------------------------------- #
# Refine until settled: `fea converge <project> <run> --auto` (G6.5.2.f)
# --------------------------------------------------------------------------- #

STOP_RULE_DISPLACEMENT = "displacement"
"""The name of the study's largest displacement in the stop rule of --auto (auto.judged, held_by)."""

AUTO_HELD = ("refused: {where} already holds a convergence study; --auto starts a study of its own "
             "and never mixes with older records, so nothing was built. Remove the study first "
             "(fea delete-study {project} {run} --yes), then repeat.")


def parse_auto(auto_given: bool, sizes_given: bool, force_given: bool, ratio_text: str | None,
               max_steps_text: str | None) -> dict[str, Any] | None:
    """The items of --auto [--ratio R] [--max-steps N] (G6.5.2.f), checked before anything is
    read or written; None without --auto (then --ratio and --max-steps are refused). StudyRefused,
    each line naming the typed value: --auto with --sizes or with --force; R not a number, not
    finite, or below 1.3 (AUTO_RATIO_FLOOR, Celik et al. 2008); N not a whole number from 2 to 10
    (AUTO_MAX_STEPS_RANGE). The typed text of R is read as an exact fraction (Fraction('1.35') is
    27/20), so the hex counts ceil(R x n) are exact. Returns {ratio (Fraction), ratio_text,
    max_steps}."""
    if not auto_given:
        if ratio_text is not None or max_steps_text is not None:
            raise StudyRefused("--ratio and --max-steps belong to --auto (refine until settled); "
                               "nothing was built. Add --auto, or leave them out.")
        return None
    if sizes_given:
        raise StudyRefused("--auto chooses its own sizes, so it is refused with --sizes; nothing "
                           "was built. Give --auto or --sizes, not both.")
    if force_given:
        raise StudyRefused("--auto is refused with --force: the node ceilings are where --auto "
                           "stops, so they cannot be passed; nothing was built. Leave out --force.")
    text = AUTO_RATIO_DEFAULT if ratio_text is None else ratio_text
    try:
        number = float(text)
    except ValueError:
        raise StudyRefused(f"--ratio must be a number, got {text!r}; nothing was built.") from None
    if not math.isfinite(number):
        raise StudyRefused(f"--ratio must be a finite number, got {text!r}; nothing was built.")
    try:
        ratio = Fraction(text.strip())
    except (ValueError, ZeroDivisionError):
        raise StudyRefused(f"--ratio {text!r} cannot be read as an exact decimal number; nothing "
                           f"was built.") from None
    if ratio < AUTO_RATIO_FLOOR:
        raise StudyRefused(f"--ratio {text} is below 1.3, the lowest refinement ratio --auto takes "
                           f"(Celik et al. 2008 ask for a refinement factor above 1.3); nothing was "
                           f"built.")
    low, high = AUTO_MAX_STEPS_RANGE
    steps_text = str(AUTO_MAX_STEPS_DEFAULT) if max_steps_text is None else max_steps_text
    try:
        max_steps: int | None = int(steps_text.strip())
    except ValueError:
        max_steps = None
    if max_steps is None or not low <= max_steps <= high:
        raise StudyRefused(f"--max-steps must be a whole number from {low} to {high}, got "
                           f"{steps_text!r}; nothing was built (one step gives no change to judge, "
                           f"and above {high} is above the range of Ansys Mechanical's Max "
                           f"Refinement Loops).")
    return {"ratio": ratio, "ratio_text": text, "max_steps": max_steps}


def auto_judgement(records: list[dict[str, Any]], watched: list[dict[str, Any]] | None,
                   displacement_limit: float) -> dict[str, list]:
    """The stop rule of --auto (G6.5.2.f) on the records as they stand: the study's largest
    displacement and every watched quantity, except a watched quantity whose verdict is not_judged
    with touches_condition or near_zero (`excluded`, [{quantity, reason}]). A quantity HOLDS the
    study (`held_by`) unless its verdict is converged: not_settled, not_established, a null verdict
    (fewer than two records, or since G6.5.2.b2 an older value of 0 on the last refinement: no
    verdict, reason zero_value) and a watched not_judged no_value all hold (fail closed): a
    displacement that is exactly 0 at every step holds every step, so such a study runs to its
    stop by max_steps, a node ceiling or the memory budget. The peak stress is not part of the
    rule. Returns {judged, held_by, excluded}; held_by [] = settled."""
    judged, held, excluded = [STOP_RULE_DISPLACEMENT], [], []
    if displacement_verdict(records, displacement_limit) != CONVERGED:
        held.append(STOP_RULE_DISPLACEMENT)
    for entry in watched or []:
        if entry["verdict"] == NOT_JUDGED and entry["reason"] in (TOUCHES_CONDITION, NEAR_ZERO):
            excluded.append({"quantity": entry["quantity"], "reason": entry["reason"]})
            continue
        judged.append(entry["quantity"])
        if entry["verdict"] != CONVERGED:
            held.append(entry["quantity"])
    return {"judged": judged, "held_by": held, "excluded": excluded}


def _base_node_count(base_run_dir: Path, where: str, project: str, run: str) -> int:
    """The MEASURED node count of the base run (step 0 of a tet --auto study): the node ids of its
    parsed results. No results file, a file that cannot be read or holds no node ids: StudyRefused
    (fail closed, nothing built)."""
    results = run_layout.parsed_results_file(run_layout.results_dir(base_run_dir))
    if not results.is_file():
        raise StudyRefused(
            f"No size run was built: --auto predicts each tet step from the node count of the step "
            f"before, and the base run {where} has no results file to give that count for step 0. "
            f"Solve the base run first (fea run {project} {run}), then repeat.")
    try:
        with np.load(results) as data:
            count = int(len(data["node_ids"]))
    except Exception as exc:    # KeyError (no node_ids), OSError, a file numpy cannot read
        raise StudyRefused(
            f"No size run was built: the results file of the base run {where} cannot give its node "
            f"count ({type(exc).__name__}: {exc}), and --auto predicts each tet step from it. Solve "
            f"the base run again (fea run {project} {run}), then repeat.") from None
    if count < 1:
        raise StudyRefused(f"No size run was built: the results file of the base run {where} holds "
                           f"no node, and --auto predicts each tet step from its node count.")
    return count


def _auto_change_text(name: str, records: list[dict[str, Any]], watched: list[dict[str, Any]] | None,
                      displacement_limit: float) -> str:
    """One holding quantity of a non-settled stop, with its last change and limit. The change of
    the displacement is last_refinement's; for an older value of 0 there is none, and the text
    says that the displacement has no verdict (G6.5.2.b2), never a percent."""
    if name == STOP_RULE_DISPLACEMENT:
        last = last_refinement(records, FIELD_DISPLACEMENT)
        if last is None:
            return "displacement (fewer than two steps were recorded)"
        change, older, _ = last
        if change is None:
            return (f"displacement has no verdict: its value at {older['element_size']:g} mm is "
                    f"zero")
        return (f"displacement changed {change * 100:.6g}% on the last refinement (limit "
                f"{percent_text(displacement_limit)})")
    for entry in watched or []:
        if entry["quantity"] != name:
            continue
        if entry["verdict"] == NOT_JUDGED:
            return f"{name} has no value to judge ({entry.get('problem') or entry['reason']})"
        change = entry["rows"][-1]["change"] if entry["rows"] else None
        if entry["verdict"] is None or change is None:
            return f"{name} (fewer than two steps with a value)"
        return (f"{name} changed {change * 100:.6g}% on the last refinement (limit "
                f"{percent_text(entry['limit'])})")
    return name


def auto_stop_text(auto: dict[str, Any], stop_line: str, records: list[dict[str, Any]],
                   watched: list[dict[str, Any]] | None, displacement_limit: float) -> str:
    """The human stop lines of --auto (G6.5.2.f), printed after the report: the stop word, then at
    every stop but settled 'The study did not settle:' with each holding quantity's last change
    and limit, then the watched quantities left out of the stop rule. The head and the
    not-settled sentence are auto_stop_head and auto_held_text (G6.5.3.b: the menu's ended line of
    a background --auto study uses the same two)."""
    lines = [f"Stopped: {auto_stop_head(auto, stop_line)}"]
    if auto["stop"] != "settled":
        lines.append(f"{auto_held_text(auto, records, watched, displacement_limit)} The verdicts "
                     f"above are each quantity's own last change.")
    if auto["excluded"]:
        lines.append("Not part of the stop rule: " + ", ".join(
            f"{entry['quantity']} (not_judged, {entry['reason']})" for entry in auto["excluded"])
            + ".")
    return "\n" + "\n".join(f"  {line}" for line in lines) + "\n"


def auto_stop_head(auto: dict[str, Any], stop_line: str | None = None) -> str:
    """The head of the stop lines of --auto without its "Stopped: " (G6.5.2.f; one source, G6.5.3.b,
    of the door's stop lines and of the menu's ended line of a background --auto study). stop_line:
    the door's own clause of a node_ceiling or memory_budget stop. None (a stored body, which does
    not hold that clause): it is made from auto["stop_detail"] {which, limit, predicted}
    (auto_detail_clause), so this one text differs from the door's by that clause."""
    stop, steps = auto["stop"], auto["steps"]
    ratio = auto["ratio"]
    if stop == "settled":
        return (f"settled at step {steps} (ratio {ratio:g}): the displacement and every judged "
                f"watched quantity changed within their limits on the last refinement.")
    if stop_line is None and stop in ("node_ceiling", "memory_budget"):
        stop_line = auto_detail_clause(auto)
    return {
        "max_steps": f"max_steps, after {auto['max_steps']} steps (ratio {ratio:g}).",
        "node_ceiling": f"node_ceiling after step {steps}: {stop_line}; nothing of that step was "
                        f"built.",
        "memory_budget": f"memory_budget after step {steps}: {stop_line}; nothing of that step was "
                         f"built.",
        "resource_stop": f"resource_stop: a resource stop inside step "
                         f"{len(auto['predicted_nodes'])} (the failed size below).",
        "size_failed": f"size_failed: the solve of step {len(auto['predicted_nodes'])} failed (the "
                       f"failed size below).",
    }[stop]


def auto_detail_clause(auto: dict[str, Any]) -> str:
    """The clause of a node_ceiling or memory_budget stop made from the stored stop_detail
    {which, limit, predicted} (G6.5.3.b): the step after the last recorded one, its predicted node
    count rounded UP as the run guard is given it (_auto_study), the limit in nodes, or for the
    memory budget in bytes. A stop_detail that cannot be read gives a clause that says so."""
    detail = auto.get("stop_detail")
    try:
        nodes = math.ceil(detail["predicted"])
        limit = int(detail["limit"])
        which = detail["which"]
    except (KeyError, TypeError, ValueError, OverflowError):
        return "the next step was above a limit (the stored record does not say which)"
    step = auto["steps"] + 1
    if auto["stop"] == "memory_budget":
        return (f"step {step} would have {nodes:,} nodes (predicted), above the run guard's memory "
                f"budget of {limit:,} bytes")
    where = "the study's ceiling" if which == "study" else "the run guard's node ceiling"
    return f"step {step} would have {nodes:,} nodes (predicted), above {where} of {limit:,} nodes"


def auto_held_text(auto: dict[str, Any], records: list[dict[str, Any]],
                   watched: list[dict[str, Any]] | None, displacement_limit: float) -> str:
    """'The study did not settle: <each holding quantity's last change and limit>.' (G6.5.2.f; one
    source, G6.5.3.b, of the door's stop lines and of the menu's ended line)."""
    held = "; ".join(_auto_change_text(name, records, watched, displacement_limit)
                     for name in auto["held_by"])
    return f"The study did not settle: {held}."


def _auto_study(project_dir: Path, run_name: str, base_run_dir: Path, base_state: dict[str, Any],
                base_size: float, hex_base: bool, watch: "WatchPlan | None",
                allow: dict[str, float] | None, auto: dict[str, Any]) -> dict[str, Any]:
    """`fea converge <project> <run> --auto` (G6.5.2.f): refine until settled. The base run is the
    reference (step 0), never a record. Refused before anything is built (StudyRefused): a run
    that already holds a study (any study manifest), a hex base with a nonlinear analysis, a hex
    base whose mesh record holds no division counts, a tet base whose results give no node count,
    and a first step above a ceiling or the memory budget.

    Step k = 1..max_steps: TET size h0 / R^k, predicted nodes = the MEASURED count of step k-1 x
    R^3 (step 0: the base's node ids), unrounded; HEX counts = ceil(R x the counts of step k-1) in
    exact arithmetic, from the base's stored counts, at the nominal size h0 / R^k, predicted =
    the exact node count. Then NODE_CEILING (250,000), then the run guard
    (resource_policy.check_nodes with this prediction rounded UP), then the step (_solve_size,
    the one per-size step), then from k = 2 the settle test (auto_judgement) BEFORE the next step
    is predicted. Stops: settled, max_steps, node_ceiling, memory_budget (status ok), resource_stop
    and size_failed (a failed entry). Returns the outcome of a study with `sizes` (the attempted
    steps), `auto` (also in the manifest) and, on a hex base, `hex_plan` (the attempted steps)."""
    from core import resource_policy
    from meshing import mesh_sizing

    project, where = project_dir.name, f"{project_dir.name}/{run_name}"
    ratio, max_steps = auto["ratio"], auto["max_steps"]
    if run_layout.study_manifest_file(base_run_dir).is_file():
        raise StudyRefused(AUTO_HELD.format(where=where, project=project, run=run_name))
    guard_kind = mesh_sizing.run_kind(project_dir, run_name)
    hex_geometry: dict[str, Any] = {}
    previous_counts: list[int] = []
    measured = 0
    if hex_base:
        if guard_kind == resource_policy.KIND_NONLINEAR:
            raise StudyRefused(
                f"No size run was built: --auto is not offered for a hex base run with a nonlinear "
                f"analysis ({where}): its across counts may come out odd, and the even rule of hex "
                f"sizes exists for plasticity (PROVISIONAL). Use --sizes, or a tet base run.")
        stats = base_state.get("stats") or {}
        counts = [stats.get(key) for key in ("divisions_axial", "divisions_cross_a",
                                             "divisions_cross_b")]
        if not all(_is_int(count) and count >= 1 for count in counts):
            raise StudyRefused(
                f"No size run was built: --auto refines a hex mesh from its division counts, and "
                f"the mesh record of {where} holds none that can be read (found {counts}). Build "
                f"the hex mesh of the base run again (fea mesh {project} {run_name} --hex), then "
                f"repeat.")
        previous_counts = [int(count) for count in counts]
        from meshing import mesh_state
        step_path = mesh_state.current_fingerprint_for_run(project_dir, run_name)["step_path"]
        try:
            hex_geometry = mesh_sizing.hex_geometry(step_path)
        except PipelineError as exc:
            raise StudyRefused(
                f"No size run was built: the hex mesher refuses this part: {exc}") from exc
    else:
        measured = _base_node_count(base_run_dir, where, project, run_name)

    displacement_limit = study_limits(allow)[0]
    study = _StudyPoints(project_dir, run_name, base_run_dir, base_size, None, watch, allow)
    sizes: list[float] = []
    hex_plan: list[dict[str, Any]] = []
    predicted_nodes: list[float | int] = []
    stop = stop_detail = None
    stop_line = ""
    header_printed = False
    for step in range(1, max_steps + 1):
        size = float(Fraction(base_size) / ratio ** step)
        planned = None
        if hex_base:
            divisions = [int(math.ceil(ratio * count)) for count in previous_counts]
            exact = int(mesh_sizing.hex_node_count(*divisions))
            predicted: float | int = exact
            guard_nodes = exact
            planned = {"size": size, "divisions": divisions, "nodes": exact}
            what = f"Step {step} of --auto, a hex mesh of {_divisions_text(divisions)} divisions"
        else:
            exact_prediction = Fraction(measured) * ratio ** 3
            predicted = float(exact_prediction)
            guard_nodes = int(math.ceil(exact_prediction))
            what = f"Step {step} of --auto, a mesh of {size:g} mm (predicted)"
        detail = line = None
        if guard_nodes > NODE_CEILING:
            stop, detail = "node_ceiling", {"which": "study", "limit": NODE_CEILING,
                                            "predicted": predicted}
            line = (f"step {step} would have {guard_nodes:,} nodes (predicted), above the study's "
                    f"ceiling of {NODE_CEILING:,} nodes")
        else:
            try:
                resource_policy.check_nodes(guard_nodes, "hex" if hex_base else "tet", guard_kind,
                                            what=what, command="`fea converge`")
            except resource_policy.ResourceStop as exc:
                if exc.reason == "node_ceiling":
                    ceiling = int(exc.detail.get("ceiling"))
                    lowered = ("" if ceiling >= resource_policy.own_node_ceiling(guard_kind) else
                               f", lowered for a test by {resource_policy.TEST_NODE_CEILING_ENV}")
                    stop, detail = "node_ceiling", {"which": "guard", "limit": ceiling,
                                                    "predicted": predicted}
                    line = (f"step {step} would have {guard_nodes:,} nodes (predicted), above the "
                            f"run guard's node ceiling of {ceiling:,} nodes{lowered}")
                elif exc.reason == "memory_budget":
                    budget = int(exc.detail.get("budget_bytes"))
                    estimate = int(exc.detail.get("estimate_bytes"))
                    stop, detail = "memory_budget", {"which": "budget", "limit": budget,
                                                     "predicted": predicted}
                    line = (f"step {step} would have {guard_nodes:,} nodes (predicted), an "
                            f"estimated {estimate:,} bytes, above the run guard's memory budget "
                            f"of {budget:,} bytes")
                elif step == 1:
                    raise StudyRefused(f"No size run was built: the first step of --auto is "
                                       f"refused by the resource policy: {exc}") from None
                else:
                    # Any other refusal of the guard: the step is refused as a --sizes size is
                    # (a failed entry, exit 3), and the study stops there.
                    predicted_nodes.append(predicted)
                    sizes.append(size)
                    study.failed.append({"element_size": size, "run_name": "(not created)",
                                         "exit_code": resource_policy.EXIT_CODE_RESOURCE_STOP,
                                         "reason": str(exc)})
                    stop = "resource_stop"
                    break
        if stop is not None:
            if step == 1:
                raise StudyRefused(f"No size run was built: --auto stops before its first step: "
                                   f"{line}. Nothing would be built; use a coarser base run.")
            predicted_nodes.append(predicted)
            stop_detail, stop_line = detail, line
            break
        if not header_printed:
            _auto_header(project_dir, run_name, base_size, hex_base, auto)
            header_printed = True
        predicted_nodes.append(predicted)
        sizes.append(size)
        if planned is not None:
            hex_plan.append(planned)
        print(f"  Step {step}: predicted {guard_nodes:,} nodes"
              + (f" ({_divisions_text(planned['divisions'])} divisions)" if planned else ""))
        if _solve_size(study, step - 1, max_steps, size, planned, hex_geometry) != STEP_RECORDED:
            last = study.failed[-1]
            stop = ("resource_stop" if last["exit_code"] == resource_policy.EXIT_CODE_RESOURCE_STOP
                    else "size_failed")
            break
        if hex_base:
            previous_counts = planned["divisions"]
        else:
            measured = study.points[size]["nodes"]
        if step >= 2:
            records_now = sorted(study.points.values(), key=lambda r: r["element_size"],
                                 reverse=True)
            watched_now = (watch_assessment(base_run_dir, records_now, watch)
                           if watch is not None else None)
            if not auto_judgement(records_now, watched_now, displacement_limit)["held_by"]:
                stop = "settled"
                break
    if stop is None:
        stop = "max_steps"

    records = sorted(study.points.values(), key=lambda r: r["element_size"], reverse=True)
    watched = watch_assessment(base_run_dir, records, watch) if watch is not None else None
    limits = {STOP_RULE_DISPLACEMENT: displacement_limit}
    for entry in watched or []:
        limits[entry["quantity"]] = entry["limit"]
    study.auto = {"ratio": float(ratio), "max_steps": max_steps, "steps": len(records),
                  "stop": stop, "predicted_nodes": predicted_nodes,
                  **auto_judgement(records, watched, displacement_limit),
                  "limits": limits, "stop_detail": stop_detail}
    stop_text = auto_stop_text(study.auto, stop_line, records, watched, displacement_limit)
    outcome: dict[str, Any]
    if not records:
        # The first step failed: nothing to plot or write (no manifest), as a --sizes study
        # whose every size failed.
        outcome = {"records": [], "report": stop_text, "plots": {}, "failed": study.failed,
                   "manifest_path": None}
    else:
        records, plot_paths = study.write_record()
        report = (build_report(records, allow) if len(records) >= 2 else
                  "  Fewer than two sizes were recorded, so there is no convergence verdict.")
        if watch is not None:
            report += watch_report(watched)
        report += stop_text
        outcome = {"records": records, "report": report, "plots": plot_paths,
                   "failed": study.failed,
                   "manifest_path": run_layout.study_manifest_file(base_run_dir)}
    outcome["sizes"] = sizes
    outcome["auto"] = study.auto
    # G6.5.3.b: the stop lines alone, for the menu (printed after the verdict block); not a key of
    # the --json body (_study_body copies named keys) nor of the manifest.
    outcome["auto_stop"] = stop_text
    if hex_base:
        outcome["hex_plan"] = hex_plan
    if watch is not None:
        outcome["watched"] = watched
    return outcome


def _auto_header(project_dir: Path, run_name: str, base_size: float, hex_base: bool,
                 auto: dict[str, Any]) -> None:
    """The lines an --auto study prints before its first step (G6.5.2.f)."""
    print()
    print("=" * 70)
    print(f"  MESH CONVERGENCE  -  {project_dir.name} / {run_name}")
    print("=" * 70)
    print("  Refining until the answer settles (--auto): each step is finer than the one")
    print("  before by the ratio, until the displacement and every judged watched quantity")
    print("  change within their limits, or a limit stops it.")
    print()
    if hex_base:
        print(f"  Reference (step 0): this run's own mesh is hex ({HEX_ELEMENT_WORDS}); the mean "
              f"edge length of its elements is {base_size:g} mm.")
    else:
        print(f"  Reference (step 0): this run's own current ELEMENT_SIZE is {base_size:g} mm.")
    print(f"  Ratio {auto['ratio_text']}, at most {auto['max_steps']} steps.")
    print()


def _study(
    project_dir: Path,
    run_name: str,
    sizes: list[float],
    force: bool = False,
    watch: "WatchPlan | None" = None,
    allow: dict[str, float] | None = None,
    auto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Solve a set of user-supplied mesh sizes and MERGE them into the run's
    own, growing convergence record.

    This is additive, not one-shot: every call solves whatever sizes it is
    given and adds (or, for a size already in the record, replaces) just
    those entries - it never replaces the record as a whole. Confirmed
    directly with Alekh after live testing showed the previous all-or-
    nothing model wasting a full re-solve of every size just to check one
    more. "Delete study" (delete_convergence_study()) remains the only way
    to clear the record entirely.

    RE-SOLVING A SIZE ALREADY IN THE RECORD IS THIS FUNCTION'S CALLER'S
    DECISION, NOT THIS FUNCTION'S: any size passed in `sizes` that is
    already present in the existing record is solved and its entry is
    replaced, unconditionally - this function does not prompt or refuse.
    A caller that wants to ask the user first (e.g. cli.py's interactive
    menu) must check existing_study_sizes() itself BEFORE calling this
    function, and simply omit any size the user declined to re-solve from
    its `sizes` argument - matching this project's existing separation
    between "decide what to do" (menu layer) and "do it" (core function).

    Args:
        project_dir: Project root.
        run_name: The run to base the study on. Its own current element size
            (from its tracked mesh state, meshing.mesh_run_state) is a
            REFERENCE POINT the report can mention, not a value the sizes
            list is required to include - sizes may all be finer, all be
            coarser, or straddle it.
        sizes: Element sizes to solve at THIS CALL, mm. At least one. If this
            is the very first call for this run (no existing record), at
            least two are required - a single point says nothing about
            convergence. Sorted descending (coarsest first) and
            deduplicated internally regardless of input order.
        force: Attempt the study even if the finest NEWLY SOLVED mesh (not
            the record's historical finest) looks unreasonably large.
        watch: the watched quantities (watch_plan, G6.5.2.a), or None. With one, each size
            recorded by this call gets `watched_values` (and `watched_problems` when a value is
            null; `watched_components` when a reaction is watched, G6.5.2.b), every write of the record holds `watched`, the report ends with one block per
            quantity (watch_report) and the outcome holds `watched`. Without one nothing of this.

    Returns:
        A dictionary of the FULL, merged record's results - not just this
        call's own newly-solved sizes - since build_report(), the plots,
        and the extrapolation must always reflect everything ever merged
        in (Prompt C's report section reads the same manifest and must
        show the same thing "View results" would). Its "failed" entry lists
        the sizes of THIS call whose solve returned a non-zero exit code
        ({"element_size", "run_name", "exit_code"}); those sizes are not in
        the record, except a size that was refused before its folder was
        touched: that size keeps the point it had. An empty list means every
        size of this call was recorded.

    The record on disk (GM.20.2.b4). The earlier record is read through
    read_study_record. The study writes the WHOLE record through
    write_study_record (a) before it removes the folder of a size that is on
    record: without that point, the size named under replaced_not_completed;
    (b) after each size whose point is made: with the point, the size no
    longer named; (c) at its end. So a stop or a kill at any moment leaves a
    record of exactly the points whose size runs hold their solve, with its
    plots and extrapolated values made from those points.
    """
    import run as run_module
    from core import resource_policy
    from meshing import mesh_run_state
    from meshing import mesh_sizing
    from tools import mesh_menu

    project_dir = Path(project_dir).resolve()
    base_config = run_layout.config_file(run_layout.require_existing_run(project_dir, run_name))

    if auto is None and len(sizes) < 1:
        raise StudyRefused("A convergence study needs at least one mesh size.")

    # The base run's own current element size is now read from its tracked
    # mesh state (meshing.mesh_run_state), not from run_config.py - that
    # file no longer carries ELEMENT_SIZE at all (Part 2 of the mesh-menu
    # restructure: a run's mesh, including its size, is owned exclusively
    # by the "Mesh (Create/Edit)" menu).
    base_run_dir = run_layout.run_root(project_dir, run_name)
    base_state = mesh_run_state.load_built_state(base_run_dir)
    if base_state is None:
        raise StudyRefused(
            f"{run_name} has no mesh built yet (via 'Mesh (Create/Edit)'), so "
            f"there is no reference element size to report a convergence study "
            f"against. Build its mesh first."
        )
    base_size = float(base_state["element_size"])
    # The size runs take the mesher of the base run (G6.8.2.a). No default (hard rule 13): a
    # record whose `mesher_type` is absent or not one of VALID_MESHER_TYPES is refused before
    # any build, as `fea run` refuses it; it is never read as "tet".
    _missing = object()
    base_mesher = base_state.get("mesher_type", _missing)
    if base_mesher is _missing or base_mesher not in mesh_run_state.VALID_MESHER_TYPES:
        found = "missing" if base_mesher is _missing else repr(base_mesher)
        accepted = " or ".join(f'"{word}"' for word in mesh_run_state.VALID_MESHER_TYPES)
        raise StudyRefused(
            f"No size run was built: the mesh record of {project_dir.name}/{run_name} has no usable "
            f"mesher_type (found: {found}). A convergence study builds its size runs with the mesher "
            f"of the base run ({accepted}) and does not guess. Build the mesh of the base run again "
            f"(fea mesh {project_dir.name} {run_name}), then repeat."
        )
    hex_base = base_mesher == mesh_run_state.MESHER_HEX

    if auto is not None:
        # G6.5.2.f: --auto chooses its sizes step by step (no typed size, no plan made here).
        return _auto_study(project_dir, run_name, base_run_dir, base_state, base_size, hex_base,
                           watch, allow, auto)

    sizes_sorted_raw = sorted(sizes, reverse=True)
    reordered = sizes_sorted_raw != list(sizes)

    # Deduplicate BEFORE any node-ceiling estimate or run folder is created,
    # so a repeated size (e.g. "3,2,2.5,2,1.75") is solved once, not twice -
    # a real, wasted-compute bug found in live testing. Exact-value dedup
    # only (not a tolerance): a user typing the same size twice is what this
    # guards against, not two close-but-distinct sizes that happen to round
    # the same way. This is dedup WITHIN this call's own input list; merging
    # against the record's OTHER, previously-solved sizes happens later,
    # keyed by size, once this call's own solves are done.
    sizes_to_solve = []
    duplicates_seen = []
    for size in sizes_sorted_raw:
        if size in sizes_to_solve:
            duplicates_seen.append(size)
            continue
        sizes_to_solve.append(size)

    manifest_path = _study_manifest_path(project_dir, run_name)
    # The ONE read side: a point whose size run does not hold its solve is not carried, and its
    # size is carried in the list of replaced_not_completed.
    existing_manifest = read_study_record(base_run_dir)

    if existing_manifest is None and len(sizes_to_solve) < 2:
        raise StudyRefused(
            "A convergence study needs at least two distinct mesh densities "
            "to say anything about convergence - this run has no existing "
            f"record yet, and only {sizes_to_solve} mm was given."
        )

    # One study, one mesher: the records this call KEEPS (it does not solve them again) must be
    # of the base run's mesher. A study made under a hex base before G6.8.2.a holds tet children.
    kept_records = [
        record for record in (existing_manifest or {}).get("records", [])
        if record["element_size"] not in set(sizes_to_solve)
    ]
    if any((record.get("mesher_type") == mesh_run_state.MESHER_HEX) != hex_base
           for record in kept_records):
        on_record, base_word = ("tet", "hex") if hex_base else ("hex", "tet")
        raise StudyRefused(
            f"The study on record was made with {on_record} meshes and the base run is {base_word}: "
            f"delete the study (`fea delete-study {project_dir.name} {run_name} --yes`) and run it again."
        )

    # Hex base: the geometry is read ONCE and every child is PLANNED before any folder exists.
    hex_plan: list[dict[str, Any]] = []
    hex_geometry: dict[str, Any] = {}
    repeats: list[str] = []
    if hex_base:
        from meshing import mesh_state
        # The STEP file the hex build door itself reads (tools.mesh_menu.build_run_hex_mesh), so
        # the two curve tags name the same curves in the plan and in every build.
        step_path = mesh_state.current_fingerprint_for_run(project_dir, run_name)["step_path"]
        try:
            hex_geometry = mesh_sizing.hex_geometry(step_path)
        except PipelineError as exc:
            raise StudyRefused(
                f"No size run was built: the hex mesher refuses this part: {exc}") from exc
        hex_plan = plan_hex_children(hex_geometry, sizes_to_solve)
        repeats = hex_repeats(hex_plan, kept_records)
    else:
        # A size that is not positive is refused on a tet base too, before the first line the
        # study prints (GM.20.2.b, A1): a zero size divided by zero below and a negative one
        # went on to the loop. The hex base refuses it in plan_hex_children, with the same text.
        for size in sizes_to_solve:
            if not size > 0:
                raise StudyRefused(NOT_POSITIVE_SIZE.format(size=size))

    print()
    print("=" * 70)
    print(f"  MESH CONVERGENCE  -  {project_dir.name} / {run_name}")
    print("=" * 70)
    print("  Solving the same problem at progressively finer meshes. If the")
    print("  answer keeps moving, the coarse mesh was not good enough to trust.")
    print()
    if duplicates_seen:
        for size in sorted(set(duplicates_seen), reverse=True):
            print(f"  Note: {size:g}mm was entered twice; solving it once.")
        print()
    if hex_base:
        print(f"  Reference: this run's own mesh is hex ({HEX_ELEMENT_WORDS}); the mean edge "
              f"length of its elements is {base_size:g} mm.")
    else:
        print(f"  Reference: this run's own current ELEMENT_SIZE is {base_size:g} mm.")
    if reordered:
        print(f"  Sizes to solve this time, reordered to coarsest-first: "
              f"{', '.join(f'{s:g}' for s in sizes_to_solve)} mm")
    else:
        print(f"  Sizes to solve this time: "
              f"{', '.join(f'{s:g}' for s in sizes_to_solve)} mm")
    # Element count grows with the cube of refinement, so the finest mesh
    # ACTUALLY BEING SOLVED THIS CALL is estimated before anything is
    # solved - not the record's overall historical finest, since sizes
    # already solved in a previous call cost nothing this time and must not
    # block a small addition just because the record has grown large.
    # Anchored to the base run's own current ELEMENT_SIZE, not the coarsest
    # requested size, since that is where an actual solved node count
    # already exists to scale from.
    finest_size = min(sizes_to_solve)
    growth = 0.0
    if hex_base:
        # A hex mesh is structured: the plan holds the divisions and the EXACT node count of
        # every size, so nothing is estimated by the cube law here.
        print("  Plan of the hex size runs (typed size: divisions along the length x across x "
              "across, exact node count):")
        for entry in hex_plan:
            print(f"    {entry['size']:g} mm: {_divisions_text(entry['divisions'])}, "
                  f"{entry['nodes']:,} nodes")
        print()
        if repeats:
            raise StudyRefused(
                "No size run was built: " + "; ".join(repeats) + ". Two sizes with the same "
                "divisions are ONE mesh (the divisions follow the rule of `fea mesh --hex --size`), "
                "and one mesh cannot be two points of a study. Change one of the two sizes and repeat."
            )
        largest = max(hex_plan, key=lambda entry: entry["nodes"])
        if largest["nodes"] > NODE_CEILING and not force:
            raise StudyRefused(
                f"The finest hex mesh being solved this time ({largest['size']:g} mm, "
                f"{_divisions_text(largest['divisions'])} divisions) would have "
                f"{largest['nodes']:,} nodes, above the {NODE_CEILING:,} ceiling.\n"
                f"\n"
                f"That is likely to be very slow, and may exhaust memory and "
                f"have the solver killed.\n"
                f"\n"
                f"Request coarser sizes, or pass --force to attempt it anyway."
            )
    else:
        growth = (base_size / finest_size) ** 3
        print(f"  The finest mesh being solved this time ({finest_size:g} mm) will "
              f"have roughly {growth:.1f}x the elements of the current run's own "
              f"mesh.")
        print()

    existing_results = run_layout.parsed_results_file(run_layout.results_dir(base_run_dir))
    if existing_results.is_file() and not force and not hex_base:
        try:
            current_nodes = int(len(np.load(existing_results)["node_ids"]))
            projected = current_nodes * growth
            if projected > NODE_CEILING:
                raise StudyRefused(
                    f"The finest mesh being solved this time ({finest_size:g} mm) "
                    f"would have roughly {projected:,.0f} nodes, above the "
                    f"{NODE_CEILING:,} ceiling.\n"
                    f"\n"
                    f"That is likely to be very slow, and may exhaust memory and "
                    f"have the solver killed.\n"
                    f"\n"
                    f"Request coarser sizes, or pass --force to attempt it anyway."
                )
        except (KeyError, OSError):
            pass

    # The points the study holds and the one write of its record (GM.20.2.b4): _StudyPoints.
    study = _StudyPoints(project_dir, run_name, base_run_dir, base_size, existing_manifest, watch,
                         allow)
    failed = study.failed
    points = study.points
    replaced = study.replaced
    if hex_base:
        # G6.5.2.j (A6): every hex record this call KEEPS gets its cell_size from its stored
        # divisions and the geometry read above, so a --sizes call on a hex study recorded
        # before cell_size existed records it for every size (a record with no readable
        # divisions gets none: hex_study).
        for record in points.values():
            counts = _counts_of(record)
            if counts is not None:
                record["cell_size"] = hex_cell_size(hex_geometry, counts)
    # G6.5.2.f: a study made by --auto loses its `auto` record when sizes are added by hand (every
    # write below is made without it), and the report says so in one line.
    auto_dropped = existing_manifest is not None and "auto" in existing_manifest

    # The resource guard (core/resource_policy.py) is applied to EVERY requested
    # size: a size whose predicted node count would exceed the ceiling or the
    # memory budget is refused and reported, and the other sizes still run.
    guard_kind = mesh_sizing.run_kind(project_dir, run_name)
    base_nodes = int((base_state.get("stats") or {}).get("nodes") or 0)

    for index, size in enumerate(sizes_to_solve):
        planned = hex_plan[index] if hex_base else None
        if planned is not None:
            # Hex: the guard takes the exact planned count, before the child's folder exists.
            try:
                resource_policy.check_nodes(
                    planned["nodes"], "hex", guard_kind,
                    what=(f"A hex mesh of {size:g} mm "
                          f"({_divisions_text(planned['divisions'])} divisions)"),
                    command="`fea converge`")
            except resource_policy.ResourceStop as exc:
                failed.append({"element_size": size, "run_name": "(not created)",
                               "exit_code": resource_policy.EXIT_CODE_RESOURCE_STOP,
                               "reason": str(exc)})
                print(f"  [{index + 1}/{len(sizes_to_solve)}]  {size:g} mm ...  REFUSED "
                      f"(resource policy, {planned['nodes']:,} nodes planned)")
                continue
        elif base_nodes > 0:
            predicted = resource_policy.predicted_nodes_from_base(base_nodes, base_size, size)
            try:
                resource_policy.check_nodes(int(predicted), "tet", guard_kind,
                                            what=f"A mesh of {size:g} mm (predicted)",
                                            command="`fea converge`")
            except resource_policy.ResourceStop as exc:
                failed.append({"element_size": size, "run_name": "(not created)",
                               "exit_code": resource_policy.EXIT_CODE_RESOURCE_STOP,
                               "reason": str(exc)})
                print(f"  [{index + 1}/{len(sizes_to_solve)}]  {size:g} mm ...  REFUSED "
                      f"(resource policy, about {predicted:,.0f} nodes predicted)")
                continue
        # The one per-size step (build, solve, record), shared with --auto (G6.5.2.f).
        if _solve_size(study, index, len(sizes_to_solve), size, planned,
                       hex_geometry) == STEP_HALTED:
            break

    # MERGE: `points` holds this call's newly-solved records with whatever the
    # existing record already had, keyed by element_size - a size just
    # (re)solved replaces its old entry; every other previously-solved size
    # is carried over untouched, including its own persisted run folder,
    # which this call never touches. This is what makes "Create study"
    # additive rather than one-shot: build_report(), the plots, and the
    # extrapolation all read this FULL merged list, not just the
    # sizes solved in this particular call.
    # A size whose folder this call removed (_persisted_run) and whose solve was
    # not recorded is NOT in it: its old entry would describe results that no
    # longer exist. It was taken off the record at (a) and is named in
    # `replaced`. With no failure the list is the sizes recorded so far.
    records = sorted(points.values(), key=lambda r: r["element_size"], reverse=True)

    if not records and not replaced:
        # Every size failed, nothing was carried over and no size that was on
        # record was touched: there is no study to plot, extrapolate or write.
        # The manifest (if any) is left as it was.
        outcome = {"records": [], "report": "", "plots": {}, "failed": failed,
                   "manifest_path": None}
        if hex_base:
            outcome["hex_plan"] = hex_plan
        if watch is not None:
            outcome["watched"] = watch_assessment(base_run_dir, [], watch)
        return outcome

    # (c): the end of the study. The same write as (a) and (b), from the points held now.
    records, plot_paths = study.write_record()

    report = (build_report(records, allow) if len(records) >= 2 else
              "  Fewer than two sizes were recorded, so there is no convergence verdict.")
    if replaced:
        # The one line for a size that was on record and is no longer a point of the study.
        report += "\n\n  " + replaced_line(sorted(replaced, reverse=True)) + "\n"
    if auto_dropped:
        report += f"\n  {AUTO_DROPPED_LINE}\n"
    watched = None
    if watch is not None:
        # G6.5.2.a: after today's text, one block per watched quantity; the same entries as the
        # manifest's `watched` (the same function, the same points).
        watched = watch_assessment(base_run_dir, records, watch)
        report += watch_report(watched)
    # "manifest_path": the manifest file THIS call wrote (None when it wrote none); the --json
    # door reads the file itself (through read_study_record), so the body holds the content on
    # disk and no second copy.
    outcome = {"records": records, "report": report, "plots": plot_paths,
               "failed": failed, "manifest_path": manifest_path}
    if hex_base:
        outcome["hex_plan"] = hex_plan
    if watch is not None:
        outcome["watched"] = watched
    if auto_dropped:
        outcome["auto_note"] = AUTO_DROPPED_LINE
    return outcome


def manifest_plot_entries(plot_paths: dict[str, Path], run_dir: Path) -> dict[str, str]:
    """
    The "plots" entry of the convergence manifest: each plot's path RELATIVE to
    the run folder, with forward slashes, so a project copied to another
    machine or drive letter still finds its plots. A plot outside the run
    folder (not expected) is stored absolute, as before.
    """
    run_dir = Path(run_dir).resolve()
    entries: dict[str, str] = {}
    for key, path in plot_paths.items():
        try:
            entries[key] = Path(path).resolve().relative_to(run_dir).as_posix()
        except ValueError:
            entries[key] = str(path)
    return entries


def failure_summary(failed: list[dict[str, Any]]) -> str:
    """Plain lines naming every size whose solve was not recorded, for the
    menu and the command line to show after a study call."""
    lines = ["", "  NOT RECORDED - these solves ended with a non-zero exit code (3 = resource stop):"]
    for entry in failed:
        lines.append(f"    {entry['element_size']:g} mm  exit code {entry['exit_code']}  "
                     f"(run {entry['run_name']})")
        if entry.get("reason"):
            lines.append(f"      {entry['reason']}")
    lines.append("  Their results are not trusted and are not part of the study.")
    return "\n".join(lines) + "\n"


def _change_text(previous: float | None, current: float | None) -> str:
    if previous is None or current is None or not previous:
        return "     -"
    return f"{(current - previous) / previous:+8.2%}"


def _signed_changes(values: list[float]) -> list[float]:
    """Successive relative changes (later - earlier) / |earlier| of a series."""
    return [(b - a) / (abs(a) or 1.0) for a, b in zip(values, values[1:])]


def _fmt_changes(changes: list[float]) -> str:
    return ", ".join(f"{c:+.3%}" for c in changes)


def peeq_clean_assessment(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    The verdict on the boundary-excluded max PEEQ ("B") of a plastic study, shared by
    the console report and viewing/report_writer so both say the same thing. None for a
    study with no plastic record. Records are in study order (coarsest first, finest
    last). PROVISIONAL: thresholds are placeholders and the quantity is validated on
    one geometry only.

    "state" is one of:
      "not_assessed"  the finest record, or the one before it, has no usable B (the
                      last refinement cannot be judged; "reason" says which size);
      "converged"     the last-step change is within PEEQ_TOLERANCE AND the series is
                      monotone AND its successive changes never grow (the pre-fixed
                      gate's clause iii, applied to the printed claim);
      "provisional"   the last-step change is within PEEQ_TOLERANCE but the series is
                      not monotone, its successive changes grow, or only two sizes are
                      usable (no trend can be judged): convergence is NOT established
                      ("why" lists the reasons);
      "not_settled"   the last-step change exceeds PEEQ_TOLERANCE.
    The last refinement is always the last TWO plastic records, named by size; a size
    in between with no usable B is never silently spanned (state "not_assessed").
    """
    plastic = [r for r in records if "max_peeq" in r]
    if not plastic:
        return None

    def usable(r: dict[str, Any]) -> bool:
        return r.get("peeq_clean_status") == "ok" and r.get("peeq_clean") is not None

    last = records[-1]
    if not usable(last):
        return {"state": "not_assessed", "size_last": last.get("element_size"),
                "reason": (f"at the finest size ({last.get('peeq_clean_status', 'not recorded')}: "
                           f"{last.get('peeq_clean_reason') or 'no reason recorded'})")}
    if len(plastic) < 2:
        return None
    previous = plastic[-2]
    if not usable(previous):
        return {"state": "not_assessed", "size_last": last.get("element_size"),
                "reason": (f"between {previous['element_size']:g} and "
                           f"{last['element_size']:g} mm: the {previous['element_size']:g} mm size "
                           f"has no usable value ({previous.get('peeq_clean_status', 'not recorded')})")}
    sizes = [r["element_size"] for r in plastic if usable(r)]
    values = [r["peeq_clean"] for r in plastic if usable(r)]
    changes = _signed_changes(values)
    last_change = abs(changes[-1])
    monotone = all(c >= 0 for c in changes) or all(c <= 0 for c in changes)
    magnitudes = [abs(c) for c in changes]
    # Strictly: a later change larger than an earlier one counts as growth.
    grows = any(b > a for a, b in zip(magnitudes, magnitudes[1:]))
    why: list[str] = []
    if len(values) < 3:
        # One change only: monotone and non-growing hold by emptiness (CRITIC_3 C1).
        why.append("only two sizes: no trend can be judged")
    if not monotone:
        why.append("the series is not monotone")
    if grows:
        why.append("successive changes do not shrink")
    if refined_all_directions(records) is False:
        # Hex only: a change inside the threshold for a refinement of fewer than three
        # directions does not establish convergence (state "provisional").
        why.append(HEX_NOT_ALL_DIRECTIONS_WHY)
    if last_change > PEEQ_TOLERANCE:
        state = "not_settled"
    elif why:
        state = "provisional"
    else:
        state = "converged"
    return {"state": state, "size_from": previous["element_size"],
            "size_to": last["element_size"], "last_change": last_change,
            "changes": changes, "sizes": sizes, "monotone": monotone, "grows": grows,
            "why": why}


def _not_established_why(verdict: dict[str, Any] | None) -> str:
    """Plain-words reason a verdict is not "converged" (for the no-extrapolation line)."""
    if verdict is None:
        return "no verdict"
    if verdict["state"] == "not_settled":
        return (f"the last change of {verdict['last_change']:.2%} exceeds the threshold of "
                f"{PEEQ_TOLERANCE:.0%}")
    if verdict.get("why"):
        return " and ".join(verdict["why"])
    return str(verdict.get("reason") or verdict["state"])


def _peeq_report_lines(records: list[dict[str, Any]]) -> list[str]:
    """
    The plastic-strain block of build_report, or [] for a study with no plastic
    record (elastic studies print exactly what they printed before). Two series:
    the all-node maximum (not expected to converge at a clamp, never extrapolated)
    and the maximum away from constraints. Thresholds and the rule are PROVISIONAL.
    """
    if not any("max_peeq" in record for record in records):
        return []
    lines = [
        "",
        "  PLASTIC STRAIN (maximum equivalent plastic strain, PEEQ)",
        f"  {'element size':>14}  {'all nodes':>11}  {'change':>9}  "
        f"{'away from constraints':>21}  {'change':>9}  state",
        "  " + "-" * 82,
    ]
    previous_all: float | None = None
    previous_clean: float | None = None
    for record in records:
        a = record.get("max_peeq")
        b = record.get("peeq_clean") if record.get("peeq_clean_status") == "ok" else None
        a_text = f"{a:>11.5g}" if a is not None else f"{'n/a':>11}"
        if "max_peeq" not in record:
            b_text = f"{'not recorded':>21}"
        elif b is not None:
            b_text = f"{b:>21.5g}"
        else:
            b_text = f"{'n/a (' + str(record.get('peeq_clean_status')) + ')':>21}"
        lines.append(
            f"  {record['element_size']:>11g} mm  {a_text}  {_change_text(previous_all, a):>9}  "
            f"{b_text}  {_change_text(previous_clean, b):>9}  {record.get('plastic_state', '-')}"
        )
        previous_all, previous_clean = a, b
    lines.append("")

    plastic = [r for r in records if "max_peeq" in r]
    verdict = peeq_clean_assessment(records)
    if verdict is not None and verdict["state"] == "not_assessed":
        lines.append(f"  PLASTIC STRAIN AWAY FROM CONSTRAINTS WAS NOT ASSESSED {verdict['reason']}.")
    elif verdict is not None:
        span = f"between {verdict['size_from']:g} and {verdict['size_to']:g} mm"
        if verdict["state"] == "provisional":
            lines += [
                f"  PEAK PLASTIC STRAIN (away from constraints) moved {verdict['last_change']:.2%} "
                f"on the last refinement ({span}), within the threshold of {PEEQ_TOLERANCE:.0%},",
                f"  but convergence is NOT established (PROVISIONAL): "
                f"{' and '.join(verdict['why'])}.",
                f"  Successive changes over sizes {', '.join(f'{x:g}' for x in verdict['sizes'])} mm: "
                f"{_fmt_changes(verdict['changes'])}.",
            ]
        else:
            word = "HAS CONVERGED" if verdict["state"] == "converged" else "HAS NOT SETTLED"
            lines.append(
                f"  PEAK PLASTIC STRAIN (away from constraints) {word}, moving "
                f"{verdict['last_change']:.2%} on the last refinement ({span}; threshold "
                f"{PEEQ_TOLERANCE:.0%})."
            )
    all_pairs = [(r["element_size"], r["max_peeq"]) for r in plastic
                 if r.get("max_peeq") is not None]
    if len(all_pairs) >= 2 and all_pairs[-2][1]:
        (size_prev, a_prev), (size_last, a_last) = all_pairs[-2], all_pairs[-1]
        all_change = (a_last - a_prev) / abs(a_prev)
        total_change = (a_last - all_pairs[0][1]) / abs(all_pairs[0][1]) if all_pairs[0][1] else None
        span = f"between {size_prev:g} and {size_last:g} mm"
        if all_change > PEEQ_TOLERANCE:
            lines += [
                f"  The all-node maximum rose {all_change:.2%} on the last refinement ({span}). At a",
                "  clamp it is expected to keep rising with refinement (the idealised",
                "  constraint is singular), so it must not be quoted as a converged value.",
                "  It is still the value the plastic state and the exit code use.",
            ]
        elif all_change < -PEEQ_TOLERANCE:
            lines += [
                f"  The all-node maximum fell {abs(all_change):.2%} on the last refinement ({span}).",
                "  A single fall does not show that it has converged; at a clamp it may still",
                "  rise on further refinement. It is still the value the plastic state and the",
                "  exit code use.",
            ]
        if total_change is not None and total_change > PEEQ_TOLERANCE and all_change <= PEEQ_TOLERANCE:
            lines += [
                f"  Note (not a verdict): over the whole series the all-node maximum rose "
                f"{total_change:.2%} from {all_pairs[0][0]:g} to {size_last:g} mm.",
            ]
    estimate, null_reason = peeq_extrapolation(records)
    if estimate is not None:
        lines += [
            "",
            f"  Estimated converged peak plastic strain away from constraints: "
            f"{estimate['extrapolated_value']:.5g} (finest mesh is "
            f"{estimate['percent_from_estimate']:.2%} from this estimate).",
        ]
    elif null_reason is not None:
        if null_reason == "convergence_not_established":
            null_reason = f"convergence not established: {_not_established_why(verdict)}"
        lines += ["", f"  No extrapolation of plastic strain was made ({null_reason}); the "
                      f"all-node maximum is never extrapolated."]
    lines += ["", f"  {PEEQ_PROVISIONAL_NOTE}"]
    return lines


FIELD_DISPLACEMENT = "max_displacement"
FIELD_STRESS = "peak_mises"
"""The two record fields of the study's own verdicts (displacement_verdict, stress_verdict)."""


def last_refinement(records: list[dict[str, Any]],
                    field: str) -> tuple[float | None, dict[str, Any], dict[str, Any]] | None:
    """THE pair of records the last refinement of a study is judged on, and its change (G6.5.3.a):
    (change, older record, newer record), or None when there is no such pair.

    FIELD_DISPLACEMENT: the last two records; None with fewer than two records.
    FIELD_STRESS: the finest record and the last record before it that has a peak stress; None
    with fewer than two records, when the finest record has no peak stress, or when fewer than two
    records have one.

    change: |new - old| / |old| as a fraction, or None when the older value is 0 (no relative
    change can be taken from it). study_verdict (so displacement_verdict and stress_verdict) takes
    its change from here and gives no verdict, reason zero_value, for None (G6.5.2.b2); the menu's
    verdict block (study_verdict_lines), build_report and the --auto stop text take the change and
    the two sizes from here."""
    if len(records) < 2:
        return None
    if field == FIELD_DISPLACEMENT:
        older, newer = records[-2], records[-1]
    else:
        points = [record for record in records if record.get(field) is not None]
        if records[-1].get(field) is None or len(points) < 2:
            return None
        older, newer = points[-2], records[-1]
    old = older[field]
    change = abs((newer[field] - old) / old) if old else None
    return change, older, newer


def study_verdict(records: list[dict[str, Any]], field: str,
                  limit: float) -> tuple[str | None, str | None]:
    """THE decision of a study's own verdict on one quantity (FIELD_DISPLACEMENT or FIELD_STRESS):
    (word, reason), the word one of core/study_json.py VERDICT_WORDS or None, the reason None or
    ZERO_VALUE. Every reader of the two verdicts takes them from here: displacement_verdict,
    stress_verdict, build_report's two headlines and the body of `fea converge --json`
    (_study_body), which carries the reason as displacement_verdict_reason / stress_verdict_reason.

    In this order, on last_refinement's pair:
      no pair (fewer than two records; the stress: none on the finest record, or fewer than two
          records with one)                        -> (None, None)
      the older value is exactly 0 (G6.5.2.b2)    -> (None, ZERO_VALUE): no relative change can be
          taken, so no verdict; tested BEFORE the limit and the hex rule, on tet and hex alike
      the change is above limit                   -> (NOT_SETTLED, None), whatever the mesh type
      a hex study whose last refinement did not raise all three counts
                                                  -> (NOT_ESTABLISHED, None)
      else                                        -> (CONVERGED, None)
    limit (G6.5.2.c): the allowable change, a fraction (--allow; defaults DISPLACEMENT_TOLERANCE,
    STRESS_TOLERANCE). Exact 0 only: a record holds no peak of its field, so there is no
    "millionth of the field" rule here (the watched quantities' near_zero has one)."""
    last = last_refinement(records, field)
    if last is None:
        return None, None
    change = last[0]
    if change is None:
        return None, ZERO_VALUE
    if change > limit:
        return NOT_SETTLED, None
    # Hex: "converged" only when the last refinement raised all three counts.
    return (NOT_ESTABLISHED if refined_all_directions(records) is False else CONVERGED), None


def displacement_verdict(records: list[dict[str, Any]],
                         limit: float = DISPLACEMENT_TOLERANCE) -> str | None:
    """The verdict word for displacement (core/study_json.py: converged, not_settled,
    not_established), or None: fewer than two records, or (G6.5.2.b2) the older value of the last
    refinement is 0, so no relative change can be taken. The word of study_verdict: ONE decision
    for the report's DISPLACEMENT headline and for `fea converge --json`.
    limit (G6.5.2.c): the allowable change, a fraction (--allow disp=PCT; default
    DISPLACEMENT_TOLERANCE). A change above it is not_settled, whatever the mesh type."""
    return study_verdict(records, FIELD_DISPLACEMENT, limit)[0]


def stress_verdict(records: list[dict[str, Any]],
                   limit: float = STRESS_TOLERANCE) -> str | None:
    """The verdict word for the peak stress, or None: no PEAK STRESS headline (fewer than two
    records with a stress value, or none on the finest record), or (G6.5.2.b2) the older value of
    the pair is 0, and the headline is "PEAK STRESS: NO VERDICT". The word of study_verdict.
    limit (G6.5.2.c): the allowable change, a fraction (--allow stress=PCT; default
    STRESS_TOLERANCE)."""
    return study_verdict(records, FIELD_STRESS, limit)[0]


# --------------------------------------------------------------------------- #
# The allowable change: `--allow disp=PCT,stress=PCT` and KIND:TAG@PCT (G6.5.2.c)
# --------------------------------------------------------------------------- #

ALLOW_KEYS = ("disp", "stress")
"""The keys of --allow: disp sets the limit of the study's displacement verdict (the largest
displacement), stress that of its peak stress verdict. --allow sets ONLY these two; a watched
quantity takes its own allowable change as KIND:TAG@PCT, or its kind's default."""

ALLOW_BAD_PERCENT = ("No size run was built: the allowable change {text!r} in {slot} {item!r} is "
                     "{why}; give a percent above 0 and below 100 as a plain decimal (for example "
                     "1.5 for 1.5 %).")
ALLOW_MALFORMED = ("No size run was built: the --allow item {item!r} is not KEY=PCT (one '=' "
                   "between disp or stress and a percent, items joined by commas).")
ALLOW_UNKNOWN_KEY = ("No size run was built: the --allow key {key!r} (in {item!r}) is not one of "
                     "disp, stress; a watched quantity takes its own allowable change as "
                     "KIND:TAG@PCT.")
ALLOW_TWICE = ("No size run was built: the --allow key {key} is given twice ({first!r} and "
               "{item!r}); give each key once.")

_PLAIN_DECIMAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


def allowable_change(text: str, slot: str, item: str) -> float:
    """The allowable change typed as a percent (`text`, as typed) as a FRACTION (PCT / 100).
    Refused (StudyRefused, the item and the text as typed in the line): empty, not a number, not
    finite (nan, inf), not a plain decimal (such as 1e1), 0 or less, 100 or more. `slot` names
    where it was typed ("the --watch item" or "the --allow item"; never a bare option word, the
    hand-pair rule of mcp_server/surface.py)."""
    typed = text.strip()

    def refuse(why: str) -> StudyRefused:
        return StudyRefused(ALLOW_BAD_PERCENT.format(text=text, slot=slot, item=item, why=why))

    if not typed:
        raise refuse("empty")
    try:
        value = float(typed)
    except ValueError:
        raise refuse("not a number") from None
    if not math.isfinite(value):
        raise refuse("not finite")
    if not _PLAIN_DECIMAL.fullmatch(typed):
        raise refuse("not a plain decimal")
    if value <= 0:
        raise refuse("0 or less")
    if value >= 100:
        raise refuse("100 or more")
    return value / 100.0


def parse_allow(texts: list[str] | None) -> dict[str, float] | None:
    """The items of every --allow word, or None when --allow was not given: {"disp": fraction,
    "stress": fraction}, either key or both. The option may be given more than once: all its
    words are joined, none is dropped. Refused (StudyRefused, before anything is read, built or
    written): an item that is not KEY=PCT (an empty item too), a key that is not one of
    ALLOW_KEYS, a key given twice (across words too), a percent allowable_change refuses."""
    if texts is None:
        return None
    allow: dict[str, float] = {}
    seen: dict[str, str] = {}
    for text in texts:
        for item in text.split(","):
            pieces = item.split("=")
            if len(pieces) != 2 or not pieces[0].strip():
                raise StudyRefused(ALLOW_MALFORMED.format(item=item))
            key = pieces[0].strip().lower()
            if key not in ALLOW_KEYS:
                raise StudyRefused(ALLOW_UNKNOWN_KEY.format(key=pieces[0].strip(), item=item))
            if key in seen:
                raise StudyRefused(ALLOW_TWICE.format(key=key, first=seen[key], item=item))
            seen[key] = item
            allow[key] = allowable_change(pieces[1], "the --allow item", item)
    return allow


def study_limits(allow: dict[str, float] | None) -> tuple[float, float]:
    """(displacement limit, stress limit) of the study's two verdicts: the --allow value where
    given, else DISPLACEMENT_TOLERANCE and STRESS_TOLERANCE."""
    allow = allow or {}
    return (allow.get("disp", DISPLACEMENT_TOLERANCE), allow.get("stress", STRESS_TOLERANCE))


def manifest_limits(manifest: dict[str, Any]) -> tuple[float, float]:
    """(displacement limit, stress limit) a study manifest was judged with: its keys
    displacement_limit and stress_limit (written only by a study given --allow), else the
    defaults. A key that is present and not a finite number above 0 and below 1 is a PipelineError
    (never a quiet default)."""
    limits = []
    for key, default in (("displacement_limit", DISPLACEMENT_TOLERANCE),
                         ("stress_limit", STRESS_TOLERANCE)):
        if key not in manifest:
            limits.append(default)
            continue
        value = manifest[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value < 1):
            raise PipelineError(f"The study manifest holds {key} {value!r}, which is not a "
                                f"fraction above 0 and below 1; the verdict cannot be given.")
        limits.append(float(value))
    return limits[0], limits[1]


def percent_text(limit: float) -> str:
    """A limit (a fraction) as printed: its percent with up to six significant digits and no
    trailing zeros ('2%', '5%', '1.5%'), so the default lines print as `{limit:.0%}` did and a
    typed limit of up to six significant digits is printed as typed."""
    return f"{limit * 100:g}%"


# --------------------------------------------------------------------------- #
# Watched quantities: `--watch KIND:TAG[,KIND:TAG...]` (G6.5.2.a)
# --------------------------------------------------------------------------- #

WATCH_KINDS = ("disp", "ux", "uy", "uz", "mises", "reaction")
"""The kind words of --watch (read case-insensitively): disp = the largest displacement magnitude
over the nodes of the tag's node set (mm); ux, uy, uz = the component of largest size over those
nodes, with its sign (mm); mises = the largest nodal von Mises stress over those nodes (MPa);
reaction (G6.5.2.b) = the magnitude of the resultant reaction force of the tag, a support (N),
by the arithmetic of `fea reaction` (tools.reaction_probe.probe, which sums the printed nodal
force over the tag's nodes at the directions the tag's OWN constraint entries hold, through
postprocessing.equilibrium.tag_resultant); its three components are recorded beside it, with the
sign of the printed nodal force (the force the support exerts on the body)."""

WATCH_FIELDS = {"disp": "disp_magnitude", "ux": "displacement", "uy": "displacement",
                "uz": "displacement", "mises": "mises", "reaction": "nodal_force"}
"""The array of the parsed results file (postprocessing/frd_parser.py) each kind reads. The
reaction kind reads it through tools.reaction_probe.probe (with the node ids and coordinates),
never through _watched_value."""

WATCH_PEAK_FIELDS = {"disp": "disp_magnitude", "ux": "disp_magnitude", "uy": "disp_magnitude",
                     "uz": "disp_magnitude", "mises": "mises", "reaction": "nodal_force"}
"""The array whose largest value over ALL nodes of a size is the scale of the zero rule. For an
array of three components per node (nodal_force) the value of a node is its magnitude."""

WATCH_VECTOR_FIELDS = ("displacement", "nodal_force")
"""The arrays of the parsed results file with three components per node (n, 3)."""

WATCH_COMPONENTS = {"ux": 0, "uy": 1, "uz": 2}

WATCH_UNITS = {"disp": "mm", "ux": "mm", "uy": "mm", "uz": "mm", "mises": "MPa", "reaction": "N"}

WATCH_NEAR_ZERO = 1e-6
"""PROVISIONAL (no physical basis beyond "a millionth of the peak is noise"): an OLD value whose
size is at most this fraction of the largest value of the same field over ALL nodes of that size
(the displacement kinds: the largest displacement magnitude; mises: the largest nodal von Mises
stress; reaction: the largest nodal force magnitude, G6.5.2.b) is read as zero, and no relative
change is taken from it: the change of that step is null (printed '-', never 0 %), and on the
last step the verdict is not_judged, reason near_zero. It catches a value that is zero to a
millionth of the model's peak; a component that is zero by symmetry, read on a mesh that is not
symmetric, may lie above it and is judged as any value."""

WATCH_MALFORMED = ("No size run was built: the --watch item {item!r} is not KIND:TAG (one ':' "
                   "between a kind word and a tag name, items joined by commas).")
WATCH_UNKNOWN_KIND = ("No size run was built: the --watch kind {kind!r} (in {item!r}) is not one of "
                      "{kinds}.")
WATCH_TWICE = ("No size run was built: the --watch quantity {quantity} is named twice ({first!r} and "
               "{item!r}); name each quantity once.")
WATCH_UNKNOWN_TAG = ("No size run was built: the --watch tag {tag!r} (in {item!r}) is not a tag of "
                     "{where} (its tags: {tags}).")
WATCH_TWO_TAGS = ("No size run was built: the --watch tag {tag!r} (in {item!r}) names more than one "
                  "tag of {where} when case is ignored ({names}); the study does not choose.")
WATCH_NO_TAGS = "No size run was built: the tags of {where} cannot be read for --watch: {why}"
WATCH_NO_CONFIG = ("No size run was built: the run configuration of {where} cannot be read to find "
                   "the supports and loads a watched stress is judged against or a watched reaction "
                   "is read at: {why}")
WATCH_REACTION_REFUSED = ("No size run was built: the --watch quantity {quantity} (in {item!r}) is "
                          "refused by the rules of the reaction probe (fea reaction), reason "
                          "{reason}: {message}")
"""G6.5.2.b: a watched reaction that the reaction probe would refuse on every size run, read from
the base run's run_config.py alone (tools.reaction_probe.config_refusal): reason gravity_run,
nonlinear_run, loaded_tag or no_held_dof, the probe's own word and text. With --json the line is
the body's `message` (status refused)."""


def parse_watch(texts: list[str] | None) -> list[dict[str, str]] | None:
    """The items of every --watch word in the order typed, or None when --watch was not given.
    The option may be given more than once: all its words are joined, none is dropped. Each item
    is {"kind": the kind word, "typed_tag": the tag as typed, "item": the item as typed}, and,
    only when the item ends in @PCT (G6.5.2.c, KIND:TAG@PCT), "limit": its allowable change as a
    fraction (allowable_change). The tag and the quantity are the text before '@'.

    Refused (StudyRefused, before anything is read, built or written): an item without exactly
    one ':' or with an empty kind or tag (an empty item too), a kind that is not one of
    WATCH_KINDS, the same quantity twice (kind and tag compared case-insensitively, without the
    @PCT part), and a percent after '@' that allowable_change refuses ('@' with nothing after it
    too). A tag that is not in the base run's tag list is refused by watch_plan."""
    if texts is None:
        return None
    items: list[dict[str, str]] = []
    seen: dict[tuple[str, str], str] = {}
    for text in texts:
        for item in text.split(","):
            pieces = item.split(":")
            if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
                raise StudyRefused(WATCH_MALFORMED.format(item=item))
            tag_text, at, percent = pieces[1].partition("@")
            if not tag_text.strip():
                raise StudyRefused(WATCH_MALFORMED.format(item=item))
            kind, tag = pieces[0].strip().lower(), tag_text.strip()
            if kind not in WATCH_KINDS:
                raise StudyRefused(WATCH_UNKNOWN_KIND.format(kind=pieces[0].strip(), item=item,
                                                             kinds=", ".join(WATCH_KINDS)))
            limit = allowable_change(percent, "the --watch item", item) if at else None
            key = (kind, tag.upper())
            if key in seen:
                raise StudyRefused(WATCH_TWICE.format(quantity=f"{kind}:{tag}", first=seen[key],
                                                      item=item))
            seen[key] = item
            parsed: dict[str, Any] = {"kind": kind, "typed_tag": tag, "item": item}
            if limit is not None:
                parsed["limit"] = limit
            items.append(parsed)
    return items


class WatchPlan:
    """What one study call watches (watch_plan): the quantities in the order typed, each
    {"quantity": "<kind>:<TAG>", "kind", "tag"} with the tag as the base run's tag list spells it;
    for a watched stress (empty otherwise; _guarded_conditions): `candidates`, every support and
    every load that is not a judged pressure, in the order of the configuration, each {"tag",
    "what", "nset", "static", "group"}; `conditions`, those of them GUARDED by themselves
    (static); `supports`, the supports (all constraint entries of one tag together) that the
    per-size rules read (G6.5.2.b1: _support_rule); the sizes this call recorded (`solved`); and,
    per size run folder, what was read from it (kept for the call; a size this call solves is read
    anew after its solve). `forces` (G6.5.2.b): a reaction is watched, so each reading also loads
    the nodal forces (the scale of its zero rule)."""

    def __init__(self, quantities: list[dict[str, str]], conditions: list[dict[str, Any]],
                 candidates: list[dict[str, Any]] | None = None,
                 supports: list[dict[str, Any]] | None = None):
        self.quantities = quantities
        self.conditions = conditions
        self.candidates = list(conditions) if candidates is None else candidates
        self.supports = list(supports or [])
        self.forces = any(quantity["kind"] == "reaction" for quantity in quantities)
        self.solved: set[float] = set()
        self._readings: dict[str, dict[str, Any]] = {}

    def reading(self, child_dir: Path, fresh: bool = False) -> dict[str, Any]:
        key = str(Path(child_dir))
        if fresh or key not in self._readings:
            self._readings[key] = _read_size_run(Path(child_dir), forces=self.forces)
        return self._readings[key]

    def forget(self, child_dir: Path) -> None:
        self._readings.pop(str(Path(child_dir)), None)


def _tags_named(tags: dict[str, Any], word: str) -> list[str]:
    """The names of the tag list that equal `word` when case is ignored."""
    return [name for name in tags if str(name).upper() == str(word).upper()]


def watch_plan(base_run_dir: Path, where: str, items: list[dict[str, str]]) -> WatchPlan:
    """The plan of the watched quantities of a study, made BEFORE anything is built (the base run
    need not be solved). Each tag is looked up in the base run's tag list (the tags the study
    replicates into every size run), case-insensitively. Refused (StudyRefused): a tag list that
    cannot be read, a tag that is not in it, a tag that names two tags of it when case is
    ignored, and (only when a stress or a reaction is watched) a run configuration that cannot be
    read.

    A watched reaction (G6.5.2.b), after every tag is found in the list: the base run's
    run_config.py is read by tools.reaction_probe.config_refusal, the probe's own rules (which
    every size run, a copy of that file, would meet): refused (WATCH_REACTION_REFUSED, the probe's
    reason word and text in the line) when it gives gravity_run, centrifugal_run (G7.1.2.f; a base
    run with CENTRIFUGAL is refused before, by _refuse_unless_static), nonlinear_run, loaded_tag or
    no_held_dof; WATCH_NO_CONFIG when the file cannot be read. The quantities are checked in the
    order typed; the first refusal is given.

    Only the refusals and the reading of the configuration happen here. Which supports guard a
    stress TOGETHER (one face held by two tags, G6.5.2.b1) is decided after the sizes are solved,
    per size, from that size run's own mesh record and solver input (_support_rule)."""
    from tagging import fingerprint
    base_run_dir = Path(base_run_dir)
    try:
        tags = fingerprint.load_manifest(run_layout.manifest_file(base_run_dir))["tags"]
    except PipelineError as exc:
        raise StudyRefused(WATCH_NO_TAGS.format(where=where, why=exc)) from None
    quantities = []
    for item in items:
        named = _tags_named(tags, item["typed_tag"])
        if not named:
            raise StudyRefused(WATCH_UNKNOWN_TAG.format(tag=item["typed_tag"], item=item["item"],
                                                        where=where, tags=", ".join(tags)))
        if len(named) > 1:
            raise StudyRefused(WATCH_TWO_TAGS.format(tag=item["typed_tag"], item=item["item"],
                                                     where=where, names=", ".join(named)))
        quantity = {"quantity": f"{item['kind']}:{named[0]}", "kind": item["kind"],
                    "tag": named[0]}
        if "limit" in item:
            # G6.5.2.c: the quantity's own allowable change (KIND:TAG@PCT), a fraction
            quantity["limit"] = item["limit"]
        quantities.append(quantity)
    for item, quantity in zip(items, quantities):
        if quantity["kind"] == "reaction":
            _refuse_reaction(base_run_dir, where, item, quantity)
    candidates: list[dict[str, Any]] = []
    supports: list[dict[str, Any]] = []
    if any(q["kind"] == "mises" for q in quantities):
        candidates, supports = _guarded_conditions(base_run_dir, where, tags)
    conditions = [candidate for candidate in candidates if candidate["static"]]
    return WatchPlan(quantities, conditions, candidates, supports)


def _refuse_reaction(base_run_dir: Path, where: str, item: dict[str, str],
                     quantity: dict[str, str]) -> None:
    """StudyRefused when the reaction probe's rules that need only run_config.py refuse the
    watched reaction on the base run (tools.reaction_probe.config_refusal, G6.5.2.b)."""
    from tools import reaction_probe
    refusal = reaction_probe.config_refusal(run_layout.config_file(base_run_dir), quantity["tag"])
    if refusal is None:
        return
    reason, message = refusal
    if reason == "no_config":
        raise StudyRefused(WATCH_NO_CONFIG.format(where=where, why=message))
    raise StudyRefused(WATCH_REACTION_REFUSED.format(quantity=quantity["quantity"], item=item["item"],
                                                     reason=reason, message=message))


def _directions_text(dofs) -> str:
    letters = ["xyz"[d - 1] for d in sorted(dofs) if d in (1, 2, 3)]
    if len(letters) < 2:
        return "".join(letters)
    return ", ".join(letters[:-1]) + " and " + letters[-1]


def _guarded_conditions(base_run_dir: Path, where: str,
                        tags: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(candidates, supports) of the base run (its run_config.py, which every size run copies
    unchanged). A watched stress whose tag shares a node with a GUARDED candidate is not judged
    (reason touches_condition).

    candidates: in the order of the configuration (entries that name no tag where they stand,
    then the supports in the order their tag first appears, then the loads), each {"tag", "what",
    "nset", "static", "group"}. A SUPPORT is ALL constraint entries of one tag (the target compared
    case-insensitively), held or driven. GUARDED BY ITSELF (static True, at every size): a support
    whose entries together hold 2 or 3 directions (G6.5.2.a A1; never less, whatever a mesh record
    says); every load that is not a pressure (the pipeline's force is a resultant spread over the
    face by a coupling, so the stress at that face depends on the mesh); every support or load on a
    tag whose dimension in the run's tag list is not 2 (an edge), or cannot be read (fail safe),
    whatever its directions; an entry that names no tag, or a support whose directions cannot be
    read (its node set or its directions are then unknown). A support on a FACE tag whose entries
    together hold ONE direction (a symmetry plane, a roller) is a candidate with static False: it
    is guarded at a size only when the per-size rule (_support_rule, G6.5.2.b1) finds it holds a
    clamp together with another support there. A pressure on a FACE tag is no candidate (judged).
    Gravity has no node set.

    supports: every support that names a tag, each {"tag", "target", "nset", "dofs", "readable",
    "driven", "dim", "face", "held"}: face True for a support on a FACE tag with readable
    directions; held = the directions it holds for the per-size rules ({1, 2, 3} when its
    directions cannot be read: an unknown direction is never read as none)."""
    from core.config_loader import load_config_module
    from tagging import fingerprint
    try:
        module = load_config_module(run_layout.config_file(base_run_dir), "_convergence_watch_config")
        constraints = list(getattr(module, "CONSTRAINTS", None) or [])
        loads = list(getattr(module, "LOADS", None) or [])
    except Exception as exc:         # any fault of the file: refused, never read as "no condition"
        raise StudyRefused(WATCH_NO_CONFIG.format(where=where, why=f"{type(exc).__name__}: {exc}")) \
            from None
    from solving import local_axes_options
    if local_axes_options.has_local_axes(getattr(module, "LOCAL_AXES", None), constraints, loads):
        # G7.2.2.e: the held directions below are read as global x, y, z; a run with local axes is
        # refused in the study's own one line (G7.2.2.a), never guarded in the wrong axes.
        raise StudyRefused(local_axes_options.study_line(where))

    def place(target: str) -> tuple[str, Any]:
        named = _tags_named(tags, target)
        if len(named) != 1:
            return target, None
        return named[0], tags[named[0]].get("dim")

    def on(dim) -> str:
        if dim == fingerprint.DIM_FACE:
            return ""
        if dim == fingerprint.DIM_EDGE:
            return " on an edge"
        return " on a tag whose dimension cannot be read"

    def candidate(tag, what, nset, static=True, group=None) -> dict[str, Any]:
        return {"tag": tag, "what": what, "nset": nset, "static": static, "group": group}

    candidates: list[dict[str, Any]] = []
    groups: dict[str, dict[str, Any]] = {}
    for entry in constraints:
        target = entry.get("target") if isinstance(entry, dict) else None
        if not isinstance(target, str) or not target.strip():
            candidates.append(candidate(None, "a constraint of the run configuration that names no tag",
                                        None))
            continue
        group = groups.setdefault(target.upper(), {"target": target, "nset": target.upper(),
                                                   "dofs": set(), "readable": True, "driven": False})
        try:
            dofs = {int(d) for d in entry["dof"]}
        except (KeyError, TypeError, ValueError):
            dofs = set()
        if not dofs or not dofs <= {1, 2, 3}:
            group["readable"] = False
        group["dofs"] |= dofs
        if entry.get("value") is not None:
            group["driven"] = True
    supports: list[dict[str, Any]] = []
    for nset, group in groups.items():
        tag, dim = place(group["target"])
        group.update(tag=tag, dim=dim, face=group["readable"] and dim == fingerprint.DIM_FACE,
                     held=set(group["dofs"]) if group["readable"] else {1, 2, 3})
        supports.append(group)
        held = "held or driven" if group["driven"] else "held"
        if not group["readable"]:
            what, static = f"a support whose directions cannot be read{on(dim)}", True
        elif dim != fingerprint.DIM_FACE:
            what, static = f"a support {held} in {_directions_text(group['dofs'])}{on(dim)}", True
        else:
            # a face held in 2 or 3 directions: guarded by itself; in ONE direction: guarded only
            # where the per-size rule finds a clamp it holds with another support
            what, static = f"a support {held} in {_directions_text(group['dofs'])}", len(group["dofs"]) >= 2
        candidates.append(candidate(tag, what, nset, static, group))
    for entry in loads:
        target = entry.get("target") if isinstance(entry, dict) else None
        if not isinstance(target, str) or not target.strip():
            candidates.append(candidate(None, "a load of the run configuration that names no tag", None))
            continue
        tag, dim = place(target)
        load_type = str(entry.get("type", "force")).lower()
        if load_type == "pressure":
            if dim == fingerprint.DIM_FACE:
                continue             # a pressure on a face: judged
            what = f"a pressure{on(dim)}"
        elif load_type == "force":
            what = f"a concentrated force (a resultant spread by a coupling){on(dim)}"
        else:
            what = f"a load of type {load_type!r}{on(dim)}"
        candidates.append(candidate(tag, what, target.upper()))
    return candidates, supports


def _read_size_run(child_dir: Path, forces: bool = False) -> dict[str, Any]:
    """What --watch reads from one size run: the node sets of its ONE solver input (read as
    _node_sets_from_input reads them), the sets written there with GENERATE, and the arrays of its
    parsed results file (node_ids, displacement, disp_magnitude, mises, and nodal_force only with
    `forces`: a reaction is watched, G6.5.2.b). A fault is kept as a cause, never raised: what
    cannot be read gives no value (null), never a guess. Its mesh record (the face ids of its tags,
    G6.5.2.b1) is read only when the guard of a watched stress needs it (_entity_ids). The value
    of a watched reaction is not read here: tools.reaction_probe.probe reads it (_reaction_value)."""
    reading: dict[str, Any] = {"sets": None, "generated": set(), "deck_problem": None,
                               "arrays": {}, "index": {}, "results_problem": None,
                               "dir": Path(child_dir)}
    results = run_layout.results_dir(child_dir)
    decks = run_layout.inp_files(results)
    if len(decks) != 1:
        reading["deck_problem"] = ("it has no solver input" if not decks else
                                   f"it has {len(decks)} solver inputs and none is chosen")
    else:
        try:
            reading["sets"] = _node_sets_from_input(decks[0])
            reading["generated"] = _generated_node_sets(decks[0])
        except (OSError, UnicodeDecodeError) as exc:
            reading["deck_problem"] = f"its solver input cannot be read ({exc})"
    keys = ("node_ids", "displacement", "disp_magnitude", "mises") + (("nodal_force",) if forces else ())
    try:
        with np.load(run_layout.parsed_results_file(results)) as data:
            reading["arrays"] = {key: np.asarray(data[key]) for key in keys if key in data.files}
    except (OSError, ValueError, KeyError) as exc:
        reading["results_problem"] = f"its results cannot be read ({exc})"
        return reading
    node_ids = reading["arrays"].get("node_ids")
    if node_ids is None or node_ids.ndim != 1:
        reading["results_problem"] = "its results hold no list of node ids"
        return reading
    reading["index"] = {int(node): row for row, node in enumerate(node_ids)}
    return reading


def _set_of(reading: dict[str, Any], nset: str | None) -> tuple[set[int] | None, str | None]:
    """(the node ids of a node set of a size run, None) or (None, the cause)."""
    if nset is None:
        return None, "a condition of the run configuration names no tag"
    if reading["deck_problem"]:
        return None, reading["deck_problem"]
    if nset in reading["generated"]:
        return None, (f"its node set {nset} is written with GENERATE, which the study's reader of "
                      f"node sets does not read")
    ids = reading["sets"].get(nset)
    if ids is None:
        return None, f"its solver input has no node set {nset}"
    return ids, None


def _field(reading: dict[str, Any], field: str) -> tuple[Any, str | None]:
    """(one array of the results with one entry per node, None) or (None, the cause)."""
    if reading["results_problem"]:
        return None, reading["results_problem"]
    values = reading["arrays"].get(field)
    if values is None:
        return None, f"its results hold no {field} field"
    count = len(reading["index"])
    shape_ok = (values.ndim == 2 and values.shape == (count, 3)) if field in WATCH_VECTOR_FIELDS \
        else (values.ndim == 1 and values.shape[0] == count)
    if not shape_ok or count == 0:
        return None, f"its {field} field does not hold one value per node"
    return values, None


def _watched_value(reading: dict[str, Any], quantity: dict[str, str]) -> tuple[float | None, str | None]:
    """(the value of a watched quantity at one size run, None) or (None, the cause)."""
    kind, nset = quantity["kind"], quantity["tag"].upper()
    ids, cause = _set_of(reading, nset)
    if ids is None:
        return None, cause
    if not ids:
        return None, f"its node set {nset} is empty"
    values, cause = _field(reading, WATCH_FIELDS[kind])
    if values is None:
        return None, cause
    rows = []
    for node in sorted(ids):
        row = reading["index"].get(node)
        if row is None:
            return None, f"node {node} of the set {nset} is not in its results"
        rows.append(row)
    picked = values[rows]
    if kind in WATCH_COMPONENTS:
        picked = picked[:, WATCH_COMPONENTS[kind]]
    if not np.all(np.isfinite(picked)):
        return None, f"a value of its {WATCH_FIELDS[kind]} field on the set {nset} is not a finite number"
    if kind not in WATCH_COMPONENTS:
        return float(np.max(picked)), None
    largest = float(np.max(np.abs(picked)))
    if largest == 0.0:
        return 0.0, None
    up, down = bool(np.any(picked == largest)), bool(np.any(picked == -largest))
    if up and down:
        return None, (f"the largest |{kind}| on the set {nset}, {largest:g} mm, is reached with both "
                      f"signs (a tie: no sign is chosen)")
    return (largest if up else -largest), None


def _field_peak(reading: dict[str, Any], kind: str) -> tuple[float | None, str | None]:
    """(the largest value of the field of the zero rule over ALL nodes of a size run, None) or
    (None, the cause). For a field of three components per node (nodal_force) the value of a node
    is its magnitude."""
    values, cause = _field(reading, WATCH_PEAK_FIELDS[kind])
    if values is None:
        return None, cause
    if not np.all(np.isfinite(values)):
        return None, f"a value of its {WATCH_PEAK_FIELDS[kind]} field is not a finite number"
    if values.ndim == 2:
        return float(np.max(np.linalg.norm(values, axis=1))), None
    return float(np.max(np.abs(values))), None


def _reaction_value(project_dir: Path | None, child_ref: str | None,
                    quantity: dict[str, str]) -> tuple[float | None, list[float] | None, str | None]:
    """(magnitude N, [Fx, Fy, Fz] N, None) of a watched reaction at one size run, or (None, None,
    the cause). THE arithmetic of `fea reaction`: tools.reaction_probe.probe on that size run (its
    own run_config.py, solver input and parsed results), which sums with
    postprocessing.equilibrium.tag_resultant and makes every refusal of its own (dof_held_twice,
    unknown_tag, no_results, results_incomplete, no_nodes_in_result among them); a refusal gives
    no value, the cause naming the probe's reason word. A force or magnitude that is not finite
    (NaN, inf) gives no value either (G6.5.2.b Amendment A1): no change and no verdict is taken
    from it."""
    from tools import reaction_probe
    tag = quantity["tag"].upper()
    if project_dir is None or child_ref is None:
        return None, None, "the size run of the reaction probe is not known"
    try:
        result = reaction_probe.probe(Path(project_dir), child_ref, tag)
    except (OSError, ValueError, KeyError, PipelineError) as exc:
        return None, None, f"the reaction probe could not read it ({type(exc).__name__}: {exc})"
    if result.get("status") != "ok":
        message = str(result.get("message", "")).rstrip(". ")
        return None, None, (f"the reaction probe refused the tag {tag} ({result.get('reason')}): "
                            f"{message}")
    force = [float(value) for value in result["force"]]
    magnitude = float(result["force_magnitude"])
    if not (all(math.isfinite(value) for value in force) and math.isfinite(magnitude)):
        shown = ", ".join(f"{value:g}" for value in force)
        return None, None, (f"the reaction of the tag {tag} is not finite (force ({shown}) N, "
                            f"magnitude {magnitude:g} N), so no value is taken from it")
    return magnitude, force, None


def watched_record_values(watch: WatchPlan, size: float, child_dir: Path,
                          project_dir: Path | None = None,
                          child_ref: str | None = None) -> tuple[dict, dict, dict]:
    """({quantity: value or None}, {quantity: one line naming the size and the cause} for each
    None, {reaction quantity: [Fx, Fy, Fz] or None}) of one size run that this call solved, read
    anew from its own files. A watched reaction (G6.5.2.b) is read by the reaction probe on the
    size run `child_ref` of `project_dir` (_reaction_value); the third map holds only the watched
    reactions."""
    reading = watch.reading(child_dir, fresh=True)
    values: dict[str, float | None] = {}
    problems: dict[str, str] = {}
    components: dict[str, list[float] | None] = {}
    for quantity in watch.quantities:
        if quantity["kind"] == "reaction":
            value, vector, cause = _reaction_value(project_dir, child_ref, quantity)
            components[quantity["quantity"]] = vector
        else:
            value, cause = _watched_value(reading, quantity)
        values[quantity["quantity"]] = value
        if value is None:
            problems[quantity["quantity"]] = f"{size:g} mm: {cause}"
    return values, problems, components


def _record_value(record: dict[str, Any], name: str) -> float | None:
    values = record.get("watched_values")
    if not isinstance(values, dict):
        return None
    value = values.get(name)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _record_components(record: dict[str, Any], name: str) -> list[float] | None:
    """The three components of a watched reaction as the record keeps them (`watched_components`,
    G6.5.2.b), or None when the record has no three finite numbers for it."""
    vectors = record.get("watched_components")
    vector = vectors.get(name) if isinstance(vectors, dict) else None
    if not isinstance(vector, list) or len(vector) != 3:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in vector):
        return None
    return [float(v) for v in vector]


def _near_zero(value: float, peak: float) -> bool:
    return abs(value) <= WATCH_NEAR_ZERO * peak


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _shown(value: Any) -> str:
    """A short text of a value read from a record, for a line that names it."""
    try:
        text = json.dumps(value)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _entity_ids(reading: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None, bool]:
    """(stats.entity_tags of the size run's own mesh record, None, False) or (None, why there is
    none, True). The record is meshing.mesh_run_state's (<size run>/mesh/mesh_state.json); its
    stats.entity_tags is {TAG: [dimension, [the Gmsh ids of the entities the tag resolved to]]},
    written by every mesh build. A record that is missing, cannot be read or holds no entity_tags
    (an older record) gives no face ids, named, never a guess; solving that size again writes a
    record that holds them (the last item: True). Read once per reading, only for a watched
    stress."""
    if "entity" not in reading:
        from meshing import mesh_run_state
        try:
            state = mesh_run_state.load_state(reading["dir"])
        except (PipelineError, OSError, ValueError, AttributeError, TypeError) as exc:
            reading["entity"] = (None, f"its mesh record cannot be read ({exc})", True)
        else:
            stats = state.get("stats") if isinstance(state, dict) else None
            entity = stats.get("entity_tags") if isinstance(stats, dict) else None
            if isinstance(entity, dict):
                reading["entity"] = (entity, None, False)
            elif state is None:
                reading["entity"] = (None, "it has no mesh record", True)
            else:
                reading["entity"] = (None, "its mesh record holds no face ids (no stats.entity_tags)",
                                     True)
    return reading["entity"]


def _support_faces(reading: dict[str, Any], supports: list[dict[str, Any]]
                   ) -> tuple[dict[str, set[int]] | None, str | None, bool]:
    """({nset: the face ids of that support}, None, False) for the supports on FACE tags when the
    size run's mesh record holds a well-formed entry for EVERY support on a face tag (the face
    rule), else (None, the cause, whether solving the size again gives the record what it lacks)
    (the node rule). Only the supports on FACE tags (dimension 2 in the run's tag list) decide
    which rule a size takes (ROUND2 G6.5.2.b1, R2-1): the entry of a support on an EDGE tag is not
    read, well formed, malformed or missing, and is no member of the face union; that support is
    guarded by itself (_guarded_conditions). A support on a tag whose dimension cannot be read
    gives the node rule (fail safe), named, before the record is read (solving again would not
    mend it). An entry of a face support (found by the tag's name, case ignored) is well formed
    when it is [2, [one or more integer ids]]: one that is empty, holds no face id (another
    dimension) or is not [dimension, [ids]] is malformed (PLAN G6.5.2.b1 Amendment A1 (c)) and
    named. The tag list holds no point (fingerprint.load_manifest takes dimensions 1 and 2 only)."""
    from tagging import fingerprint
    for group in supports:
        if group["dim"] not in (fingerprint.DIM_FACE, fingerprint.DIM_EDGE):
            return None, (f"the dimension of {group['tag']} in the run's tag list cannot be "
                          f"read"), False
    entity, why, remedy = _entity_ids(reading)
    if entity is None:
        return None, why, remedy
    faces: dict[str, set[int]] = {}
    for group in supports:
        if group["dim"] != fingerprint.DIM_FACE:
            continue                 # an edge support: left out of the face rule (R2-1)
        keys = [key for key in entity if str(key).upper() == group["nset"]]
        if not keys:
            return None, f"its mesh record has no face ids of {group['tag']}", True
        if len(keys) > 1:
            return None, (f"its mesh record has {len(keys)} entries for {group['tag']} when case "
                          f"is ignored ({', '.join(str(key) for key in keys)})"), False
        entry = entity[keys[0]]
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2 and _is_int(entry[0])
                and isinstance(entry[1], (list, tuple)) and all(_is_int(i) for i in entry[1])):
            return None, (f"the entry of {group['tag']} in its mesh record, {_shown(entry)}, is not "
                          f"[dimension, [ids]]"), False
        if entry[0] != fingerprint.DIM_FACE or not entry[1]:
            return None, (f"the entry of {group['tag']} in its mesh record, {_shown(entry)}, holds "
                          f"no face id"), False
        faces[group["nset"]] = {int(i) for i in entry[1]}
    return faces, None, False


def _support_rule(reading: dict[str, Any], watch: WatchPlan, size: float) -> dict[str, Any]:
    """The per-size decision of G6.5.2.b1 (PLAN B1, B2, Amendment A1, A2): which supports on a FACE
    tag hold a clamp at this size run TOGETHER with the other supports of the run. Cached in the
    reading. {"problem", "rule", "why", "remedy", "sets", "guarded"}:
      problem: a line naming the size and a support whose node set cannot be read at this size (no
          solver input, no NSET of that name, a set written with GENERATE): the directions held
          there are not known (a lost direction is never read as none), so a watched stress reads
          no_value unless it touches a candidate guarded by itself (A1 (a)); nothing else is decided.
      rule "face" (B1): the size run's mesh record holds well-formed face ids of EVERY support on
          a face tag (_support_faces; a support on an edge tag is left out, ROUND2 R2-1): a face is
          clamped when the union of the directions of all supports on face tags (held or driven)
          that hold it is 2 or 3.
      rule "node" (B2), otherwise (why: the cause, named; remedy: True when solving the size again
          writes a record with the face ids): a node is a clamp node when the union of the
          directions of all supports whose node set holds it is 2 or 3. It never judges a clamp; it
          may leave unjudged two planes held in one direction each that meet at an edge.
      sets: {nset: node ids} of every support at this size.
      guarded: {nset: {"with", "count", "directions"}} of each support on a face tag that holds a
          clamped face (rule face) or a clamp node (rule node), or that holds 2 or 3 directions
          itself (never less than G6.5.2.a A1: A1 (b)); with = the sorted names of the other
          supports that hold one of those faces or nodes ([] when none, A2); count = how many
          clamped faces or clamp nodes it holds; directions = their union of directions."""
    if "decision" in reading:
        return reading["decision"]
    decision: dict[str, Any] = {"problem": None, "rule": None, "why": None, "remedy": False,
                                "sets": {}, "guarded": {}}
    reading["decision"] = decision
    for group in watch.supports:
        ids, cause = _set_of(reading, group["nset"])
        if ids is None:
            decision["problem"] = (f"{size:g} mm: {cause}, so the directions the support "
                                   f"{group['tag']} holds at that size are not known, and whether "
                                   f"a watched stress touches a clamp cannot be decided")
            return decision
        decision["sets"][group["nset"]] = ids
    if not watch.supports:
        return decision
    faces, why, remedy = _support_faces(reading, watch.supports)
    if faces is not None:
        decision["rule"], members = "face", faces
    else:
        decision.update(rule="node", why=why, remedy=remedy)
        members = decision["sets"]
    held_at: dict[int, set[int]] = {}
    for group in watch.supports:
        for member in members.get(group["nset"], ()):    # rule face: no edge support (R2-1)
            held_at.setdefault(member, set()).update(group["held"])
    for group in watch.supports:
        if not group["face"]:
            continue                 # guarded by itself (an edge, unknown dimension or directions)
        clamped = {member for member in members[group["nset"]] if len(held_at[member]) >= 2}
        if not clamped and len(group["dofs"]) < 2:
            continue
        others = sorted(str(other["tag"]) for other in watch.supports
                        if other is not group and clamped & members.get(other["nset"], set()))
        directions = (set().union(*(held_at[member] for member in clamped)) if clamped
                      else set(group["dofs"]))
        decision["guarded"][group["nset"]] = {"with": others, "count": len(clamped),
                                              "directions": directions}
    return decision


def _clamp_words(guarded: dict[str, Any], decision: dict[str, Any], size: float) -> str:
    """The words added to `what` of a support that holds a clamp WITH other supports: their names,
    the directions held together, and, by the node rule, that the faces could not be told apart at
    that size (and the remedy, when solving the size again gives the record the face ids)."""
    names = guarded["with"]
    together = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    directions, count = _directions_text(guarded["directions"]), guarded["count"]
    if decision["rule"] == "face":
        held = "one face" if count == 1 else f"{count} faces"
        return f", which with {together} holds {held} in {directions}: a clamp"
    held = "one node" if count == 1 else f"{count} nodes"
    words = (f", which with {together} holds {held} in {directions}: a clamp at "
             f"{'that node' if count == 1 else 'those nodes'} by the node rule (at {size:g} mm "
             f"{decision['why']}, so the faces could not be told apart: two faces held in one "
             f"direction each that meet at an edge also share such nodes")
    if decision["remedy"]:
        words += ("; solving that size again writes a mesh record with face ids, so the faces can "
                  "then be told apart")
    return words + ")"


def _condition_named(candidate: dict[str, Any], sizes: list[int], records: list[dict[str, Any]],
                     decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """{tag, what, with, rule} of a touched candidate. For a support on a face tag, with and rule
    come from the per-size rule at the first size (coarsest first) at which it touches and that rule
    decided it: rule "face" or "node", with the sorted other supports that hold the clamp with it
    ([] when none); `what` then also says which clamp they hold together. A load, a support on an
    edge or on a tag of unknown dimension, a support whose directions cannot be read and an entry
    that names no tag are guarded for what they are: with [], rule null (rule null also when no
    size of the touch had a decision)."""
    condition = {"tag": candidate["tag"], "what": candidate["what"], "with": [], "rule": None}
    group = candidate["group"]
    if group is None or not group["face"]:
        return condition
    for at in sizes:
        decision = decisions[at]
        guarded = None if decision["problem"] else decision["guarded"].get(candidate["nset"])
        if guarded is None:
            continue
        condition["with"], condition["rule"] = list(guarded["with"]), decision["rule"]
        if guarded["with"]:
            condition["what"] += _clamp_words(guarded, decision, records[at]["element_size"])
        break
    return condition


def _guard(records: list[dict[str, Any]], readings: list[dict[str, Any]], watch: WatchPlan,
           quantity: dict[str, str]) -> tuple[dict[str, Any] | None, str | None]:
    """(the condition a watched stress touches, as the entry names it ({tag, what, with, rule},
    _condition_named); None when none does) and (when none does: the line of the first size at
    which that cannot be decided; else None).

    A candidate (_guarded_conditions) touches when its node set shares at least one node with the
    watched tag's node set at a size at which it is guarded: at ANY size for one guarded by itself
    (static); for a support on a face tag held in one direction, at a size at which the per-size
    rule (_support_rule) finds it holds a clamp with other supports. The first touching candidate
    in the order of the configuration is named. When a support's node set cannot be read at some
    size (Amendment A1 (a)), only a candidate guarded by itself can still be named; otherwise the
    line of that size is given (no_value), before the line of a size at which a node set of either
    side of a candidate is unknown."""
    nset = quantity["tag"].upper()
    decisions = [_support_rule(reading, watch, record["element_size"])
                 for record, reading in zip(records, readings)]
    undecided = None
    touched: list[tuple[dict[str, Any], list[int]]] = []
    for candidate in watch.candidates:
        sizes = []
        for at, (record, reading) in enumerate(zip(records, readings)):
            if not candidate["static"] and (decisions[at]["problem"]
                                            or candidate["nset"] not in decisions[at]["guarded"]):
                continue
            watched, cause = _set_of(reading, nset)
            held = None
            if watched is not None:
                held, cause = _set_of(reading, candidate["nset"])
            if watched is None or held is None:
                if undecided is None:
                    undecided = (f"{record['element_size']:g} mm: {cause}, so whether the tag "
                                 f"{quantity['tag']} shares a node with "
                                 f"{candidate['tag'] or 'that condition'} ({candidate['what']}) "
                                 f"cannot be decided")
                continue
            if watched & held:
                sizes.append(at)
        if sizes:
            touched.append((candidate, sizes))
    problem = next((decision["problem"] for decision in decisions if decision["problem"]), None)
    named = [touch for touch in touched if touch[0]["static"]] if problem else touched
    if named:
        return _condition_named(named[0][0], named[0][1], records, decisions), None
    return None, problem or undecided


def watch_assessment(base_run_dir: Path, records: list[dict[str, Any]],
                     watch: WatchPlan) -> list[dict[str, Any]]:
    """THE one decision on every watched quantity (G6.5.2.a), for the manifest, the --json body
    and the human report alike: a list in the order typed of {quantity, kind, tag, unit, limit,
    rows, verdict, reason, condition, problem, extrapolation, extrapolation_reason} (the schema:
    core.study_json.build_body).

    rows: one per record (coarsest first), {element_size, nodes, value, change}; value from the
    record's `watched_values` (null when the record has none for this quantity); change
    |v - v_before| / |v_before|, null for the first record, beside a null value, and when v_before
    is near zero (WATCH_NEAR_ZERO; the scale is read from the size run of v_before). A watched
    reaction (G6.5.2.b): value = the magnitude (N), and each of its rows also holds `components`,
    [Fx, Fy, Fz] (N) from the record's `watched_components`, null beside a null value; the rows of
    the other kinds hold no such key. Its limit is DISPLACEMENT_TOLERANCE (an integral quantity),
    and no guard is applied (a resultant is not a peak).

    verdict, from the LAST TWO records (null with fewer than two), checked in this order:
      not_judged, touches_condition (mises only): the tag's node set shares a node, at any size of
          the series, with the node set of a GUARDED condition (_guarded_conditions, _guard): one
          guarded by itself, or a support on a face held in one direction that holds a clamp with
          other supports at that size (G6.5.2.b1, _support_rule: by the face ids of the size run's
          mesh record, else by the nodes). The condition is named as {tag, what, with, rule}.
          When a support's node set cannot be read at some size, or no condition is found to touch
          but at some size a node set of either side is unknown, the guard cannot be decided:
          not_judged, no_value (fail closed).
      not_judged, no_value: a value of the last two records is null, or a record that this call
          did not record (kept from an earlier call) has no value of this quantity; the problem
          names the size and the cause.
      not_judged, near_zero: the old value is near zero (WATCH_NEAR_ZERO).
      not_settled: the change of the last step is above the limit (DISPLACEMENT_TOLERANCE for the
          displacement kinds and reaction, STRESS_TOLERANCE for mises);
      not_established: within it, on a hex study whose last refinement did not raise all three
          division counts (refined_all_directions False);
      converged: otherwise.
    extrapolation (G6.5.2.e): the estimate of the finest three sizes with its discretisation band
    (the dict of richardson_extrapolate, e_a21 and gci_fine inside), by _estimate_with_reason, or
    null; extrapolation_reason: null exactly when the dict holds a band, else the word
    (EXTRAPOLATION_REASONS): with not_judged the verdict's own reason; no_value when one of the
    finest three values is null; on a hex study the word of hex_estimate_reason (G6.5.2.j); else
    the word of the arithmetic. Every kind alike. The finest three are the finest by estimate_h
    (cell_size on hex)."""
    entries = []
    for quantity in watch.quantities:
        readings = [watch.reading(_size_run_dir(base_run_dir, record["element_size"]))
                    for record in records]
        entries.append(_assess(records, readings, watch, quantity))
    return entries


def _assess(records, readings, watch: WatchPlan, quantity: dict[str, str]) -> dict[str, Any]:
    """The watched entry: the verdict (_judge), then on every path its extrapolation and
    extrapolation_reason (G6.5.2.e), never the verdict's `reason` key. The finest three are taken
    by estimate_h (G6.5.2.j); a hex record with no cell_size has none, so all the points go to
    _estimate_with_reason, which gives hex_study for them."""
    entry = _judge(records, readings, watch, quantity)
    withheld = entry["reason"] if entry["verdict"] == NOT_JUDGED else None
    values = [row["value"] for row in entry["rows"]]
    sizes = [estimate_h(record) for record in records]
    if any(size is None for size in sizes):
        points, series = list(records), values
    else:
        finest = sorted(range(len(records)), key=lambda index: sizes[index])[:3]
        points = [records[index] for index in finest]
        series = [values[index] for index in finest]
        if withheld is None and len(finest) == 3 and any(value is None for value in series):
            withheld = NO_VALUE
    estimate, reason = _estimate_with_reason(records, None, series, withheld=withheld,
                                             points=points)
    entry["extrapolation"] = estimate
    entry["extrapolation_reason"] = reason
    return entry


def _judge(records, readings, watch: WatchPlan, quantity: dict[str, str]) -> dict[str, Any]:
    name, kind = quantity["quantity"], quantity["kind"]
    # G6.5.2.c: the quantity's own allowable change (KIND:TAG@PCT), else its kind's default.
    # --allow never reaches a watched quantity.
    limit = quantity.get("limit",
                         STRESS_TOLERANCE if kind == "mises" else DISPLACEMENT_TOLERANCE)
    values = [_record_value(record, name) for record in records]
    rows = []
    for index, record in enumerate(records):
        change = None
        if index > 0 and values[index] is not None and values[index - 1] is not None:
            peak, _ = _field_peak(readings[index - 1], kind)
            if peak is not None and not _near_zero(values[index - 1], peak):
                change = abs(values[index] - values[index - 1]) / abs(values[index - 1])
        row = {"element_size": record["element_size"], "nodes": record["nodes"],
               "value": values[index], "change": change}
        if kind == "reaction":
            # G6.5.2.b: only the rows of a watched reaction carry its components
            row["components"] = (_record_components(record, name) if values[index] is not None
                                 else None)
        rows.append(row)
    entry = {"quantity": name, "kind": kind, "tag": quantity["tag"], "unit": WATCH_UNITS[kind],
             "limit": limit, "rows": rows, "verdict": None, "reason": None, "condition": None,
             "problem": None}
    if len(records) < 2:
        return entry

    def not_judged(reason: str, condition=None, problem=None) -> dict[str, Any]:
        entry.update(verdict=NOT_JUDGED, reason=reason, condition=condition, problem=problem)
        return entry

    if kind == "mises":
        touched, undecided = _guard(records, readings, watch, quantity)
        if touched is not None:
            return not_judged(TOUCHES_CONDITION, condition=touched)
        if undecided is not None:
            return not_judged(NO_VALUE, problem=undecided)
    for index in (len(records) - 2, len(records) - 1):
        if values[index] is None:
            return not_judged(NO_VALUE, problem=_missing_line(records[index], name, watch))
    for index, record in enumerate(records):
        if values[index] is None and record["element_size"] not in watch.solved:
            return not_judged(NO_VALUE, problem=_missing_line(record, name, watch))
    old_size = records[-2]["element_size"]
    peak, cause = _field_peak(readings[-2], kind)
    if peak is None:
        return not_judged(NO_VALUE, problem=(f"{old_size:g} mm: {cause}, so whether its value is "
                                             f"zero cannot be decided"))
    if _near_zero(values[-2], peak):
        return not_judged(NEAR_ZERO)
    change = rows[-1]["change"]
    if change > limit:
        entry["verdict"] = NOT_SETTLED
    elif refined_all_directions(records) is False:
        entry["verdict"] = NOT_ESTABLISHED
    else:
        entry["verdict"] = CONVERGED
    return entry


def _missing_line(record: dict[str, Any], name: str, watch: WatchPlan) -> str:
    """The one line for a record that has no value of a watched quantity."""
    size = record["element_size"]
    problems = record.get("watched_problems")
    if isinstance(problems, dict) and isinstance(problems.get(name), str):
        return problems[name]
    if size not in watch.solved:
        # G6.5.2.d: the remedy names both ways
        return (f"{size:g} mm: this size was recorded by an earlier call of the study without a "
                f"value of {name}; solve it again with this --watch, or give this --watch without "
                f"--sizes to add it from the stored results")
    return f"{size:g} mm: no value of {name} was recorded"


_WATCH_KIND_WORDS = {"disp": "largest displacement magnitude", "ux": "x displacement of largest size",
                     "uy": "y displacement of largest size", "uz": "z displacement of largest size",
                     "mises": "largest nodal von Mises stress",
                     "reaction": "magnitude of the resultant reaction force (the directions the "
                                 "tag holds)"}
_WATCH_PEAK_WORDS = {"disp_magnitude": "displacement magnitude", "mises": "nodal von Mises stress",
                     "nodal_force": "nodal force magnitude"}


def watch_quantity_text(entry: dict[str, Any]) -> str:
    """'<quantity>: the <what it is> on the tag <tag>, <unit>', the head of a watched quantity's
    table in the terminal's block (watch_report) and on the report page (G6.5.5.a)."""
    return (f"{entry['quantity']}: the {_WATCH_KIND_WORDS[entry['kind']]} on the tag "
            f"{entry['tag']}, {entry['unit']}")


def watch_verdict_line(entry: dict[str, Any]) -> str:
    """The ONE plain line of a watched entry's verdict (its word is entry["verdict"]). The limit
    is printed by percent_text (G6.5.2.c: '1.5%' for 1.5, '2%' for the default)."""
    name, limit, rows = entry["quantity"], entry["limit"], entry["rows"]
    limit_text = percent_text(limit)
    verdict = entry["verdict"]
    if verdict is None:
        return f"{name}: no verdict: fewer than two sizes are points of the study."
    span = f"{rows[-2]['element_size']:g} -> {rows[-1]['element_size']:g} mm"
    if verdict == NOT_JUDGED:
        if entry["reason"] == TOUCHES_CONDITION:
            condition = entry["condition"]
            return (f"{name}: NOT JUDGED: the tag {entry['tag']} shares a node with "
                    f"{condition['tag']}, {condition['what']}; a stress there depends on the mesh, "
                    f"so no verdict on the {limit_text} limit and no extrapolated value are given.")
        if entry["reason"] == NEAR_ZERO:
            field = _WATCH_PEAK_WORDS[WATCH_PEAK_FIELDS[entry["kind"]]]
            return (f"{name}: NOT JUDGED: its value at {rows[-2]['element_size']:g} mm "
                    f"({rows[-2]['value']:.6g} {entry['unit']}) is zero to a millionth of the "
                    f"largest {field} of that size, so no relative change is taken from it "
                    f"(limit {limit_text}).")
        return f"{name}: NOT JUDGED: no value: {entry['problem']}."
    change = rows[-1]["change"]
    if verdict == NOT_SETTLED:
        return (f"{name}: NOT SETTLED: the last refinement ({span}) moved it by {change:.2%}, "
                f"above the {limit_text} limit. Refine further and repeat.")
    if verdict == NOT_ESTABLISHED:
        return (f"{name}: CONVERGENCE NOT ESTABLISHED: the last refinement ({span}) moved it by "
                f"{change:.2%}, within the {limit_text} limit, but did not refine all three "
                f"directions.")
    return (f"{name}: CONVERGED: the last refinement ({span}) moved it by {change:.2%}, within the "
            f"{limit_text} limit.")


# --------------------------------------------------------------------------- #
# The verdict block of the menu's Mesh Convergence screen (G6.5.3.a)
# --------------------------------------------------------------------------- #

VERDICT_WIDTH = 90
"""The width, in columns, at which a line of the menu's verdict block is wrapped (study_verdict_lines);
its continuation lines are indented 6 spaces."""

PROVISIONAL_DEFAULT = " (provisional default)"
"""Said after a limit of the block that equals DISPLACEMENT_TOLERANCE resp. STRESS_TOLERANCE: both
are PROVISIONAL (no source found)."""


def _wrapped(text: str, indent: str = "    ") -> list[str]:
    """One line of the verdict block, wrapped at VERDICT_WIDTH; continuation lines are indented 6
    spaces. No word is broken, so a line joined to its continuations by one space is `text`."""
    return textwrap.wrap(text, width=VERDICT_WIDTH, initial_indent=indent,
                         subsequent_indent=" " * 6, break_long_words=False,
                         break_on_hyphens=False)


def _study_verdict_text(records: list[dict[str, Any]], field: str, limit: float) -> str:
    """The one line (not wrapped) of the study's largest displacement (FIELD_DISPLACEMENT) or peak
    stress (FIELD_STRESS) in the verdict block. The word is displacement_verdict / stress_verdict
    of the records under `limit`; the change and the two sizes are last_refinement's."""
    stress = field == FIELD_STRESS
    quantity = "Peak stress" if stress else "Largest displacement"
    last = last_refinement(records, field)
    if last is None:
        if not stress:
            return f"{quantity}: no verdict: fewer than two sizes are recorded."
        if records[-1].get(FIELD_STRESS) is None:
            return (f"{quantity}: no verdict: the finest size ({records[-1]['element_size']:g} mm) "
                    f"has no peak stress.")
        return f"{quantity}: no verdict: fewer than two sizes have a peak stress."
    change, older, newer = last
    if change is None:
        # The decision (study_verdict) gives no word here either, reason zero_value (G6.5.2.b2):
        # the block and `fea converge` agree, and no percent the code did not compute is given.
        return (f"{quantity}: no verdict: its value at {older['element_size']:g} mm is zero, so no "
                f"relative change can be taken.")
    word = (stress_verdict if stress else displacement_verdict)(records, limit)
    default = STRESS_TOLERANCE if stress else DISPLACEMENT_TOLERANCE
    limit_text = f"{percent_text(limit)} limit{PROVISIONAL_DEFAULT if limit == default else ''}"
    moved = (f"the last refinement ({older['element_size']:g} -> {newer['element_size']:g} mm) "
             f"moved it by {change:.2%}")
    if word == CONVERGED:
        return f"{quantity}: CONVERGED: {moved}, within the {limit_text}."
    if word == NOT_ESTABLISHED:
        return (f"{quantity}: CONVERGENCE NOT ESTABLISHED: {moved}, within the {limit_text}, but did "
                f"not refine all three directions. Add a size whose mesh refines all three "
                f"directions.")
    if word != NOT_SETTLED:
        raise PipelineError(f"The {quantity.lower()} verdict word {word!r} is not one of the study's "
                            f"words; the verdict cannot be given.")
    text = f"{quantity}: NOT SETTLED: {moved}, above the {limit_text}."
    on_boundaries = records[-1].get("peak_on_boundaries") if stress else []
    if on_boundaries:
        names = ", ".join(on_boundaries)
        return (f"{text} The peak sits on {names}, which carries a boundary condition: a peak there "
                f"never settles, so refining will not help; read the stress away from {names}.")
    if on_boundaries is None:
        return (f"{text} Where the peak sits was not found: on a boundary condition it never "
                f"settles; in open material, refine further and repeat.")
    return f"{text} Refine further and repeat."


def study_verdict_texts(manifest: dict[str, Any] | None) -> list[str]:
    """The lines of the verdict block of a stored study NOT wrapped (G6.5.5.a: the one source of
    the menu's block, study_verdict_lines, and of the headline of the HTML report and its data
    file), read ONLY from the study record (the dict of read_study_record). [] when there is no
    record, or the record holds no "records" list or an empty one.

    Lines: a head with the recorded sizes in record order; the largest displacement and the peak
    stress, each judged by displacement_verdict / stress_verdict (the decision of `fea converge`
    and its --json) under manifest_limits (the limits the record stores, else the two PROVISIONAL
    defaults, then named so); then one line per stored watched entry, in the stored order, exactly
    watch_verdict_line (none when `watched` is null, as after a dropped point, or absent). A
    watched entry that line cannot read gives one no-verdict line. A stored limit that is not a
    fraction is manifest_limits' PipelineError."""
    if not manifest:
        return []
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        return []
    displacement_limit, stress_limit = manifest_limits(manifest)
    sizes = ", ".join(f"{record['element_size']:g}" for record in records)
    noun = "size" if len(records) == 1 else "sizes"
    texts = [f"Verdict of this study ({len(records)} {noun}: {sizes} mm):",
             _study_verdict_text(records, FIELD_DISPLACEMENT, displacement_limit),
             _study_verdict_text(records, FIELD_STRESS, stress_limit)]
    watched = manifest.get("watched")
    for entry in watched if isinstance(watched, list) else []:
        try:
            text = watch_verdict_line(entry)
        except (KeyError, TypeError, IndexError, ValueError):
            name = entry.get("quantity") if isinstance(entry, dict) else None
            name = name if isinstance(name, str) and name else "A watched quantity"
            text = f"{name}: no verdict: its stored entry is incomplete."
        texts.append(text)
    return texts


def study_verdict_lines(manifest: dict[str, Any] | None) -> list[str]:
    """The verdict block of a stored study, as the menu's Mesh Convergence screen prints it above
    its title (G6.5.3.a): the lines of study_verdict_texts, each wrapped at VERDICT_WIDTH columns
    (the head indented 2 spaces, every other line 4), continuation lines indented 6 spaces. []
    when there is no record, or the record holds no "records" list or an empty one."""
    lines: list[str] = []
    for index, text in enumerate(study_verdict_texts(manifest)):
        lines += _wrapped(text, "  " if index == 0 else "    ")
    return lines


def watch_report(watched: list[dict[str, Any]]) -> str:
    """The human block of the watched quantities, added after the report of the study: per
    quantity a table (size, nodes, value, change from the size before in %) and its verdict line."""
    lines = ["", "", "=" * 70, "  WATCHED QUANTITIES", "=" * 70]
    for entry in watched:
        unit = entry["unit"]
        lines += [
            "",
            f"  {watch_quantity_text(entry)}",
            f"  {'element size':>14}  {'nodes':>9}  {'value':>15}  {'change':>9}",
            "  " + "-" * 54,
        ]
        for row in entry["rows"]:
            value = (f"{row['value']:>11.6g} {unit:<3}" if row["value"] is not None
                     else f"{'n/a':>15}")
            change = f"{row['change']:8.2%}" if row["change"] is not None else "     -"
            lines.append(f"  {row['element_size']:>11g} mm  {row['nodes']:>9}  {value}  {change:>9}")
        lines += ["", f"  {watch_verdict_line(entry)}"]
        band = band_line(entry["quantity"], entry.get("extrapolation"), unit)
        if band:
            lines.append(f"  {band}")
    return "\n".join(lines) + "\n"


def build_report(records: list[dict[str, Any]], allow: dict[str, float] | None = None) -> str:
    """Render the comparison and a verdict. allow (G6.5.2.c): the items of --allow (parse_allow)
    or None. The verdicts are held against study_limits(allow). The DISPLACEMENT lines print the
    limit used; the PEAK STRESS line gains "(limit X%)" only when --allow gives stress, so a study
    without --allow prints exactly as before. Each headline is study_verdict's word; where it gives
    no verdict for an older value of 0 (reason zero_value, G6.5.2.b2) the headline is "NO VERDICT"
    with the size of that zero, with no percent and no advice after it. The changes printed are
    last_refinement's."""
    displacement_limit, stress_limit = study_limits(allow)
    stress_given = allow is not None and "stress" in allow
    lines = [
        "",
        "=" * 70,
        "  RESULT",
        "=" * 70,
        "",
        f"  {'element size':>14}  {'nodes':>9}  {'max disp':>14}  {'change':>9}",
        "  " + "-" * 54,
    ]

    for index, record in enumerate(records):
        if index == 0:
            change = "     -"
        else:
            previous = records[index - 1]["max_displacement"]
            current = record["max_displacement"]
            change = f"{(current - previous) / previous:+8.2%}" if previous else "     -"
        lines.append(
            f"  {record['element_size']:>11g} mm  {record['nodes']:>9}  "
            f"{record['max_displacement']:>11.6g} mm  {change:>9}"
        )

    hex_study = is_hex_study(records)
    if hex_study:
        lines += [
            "",
            f"  Element type of the size runs: {HEX_ELEMENT_WORDS} (a hex study).",
            "  Divisions of each mesh (along the length x across x across):",
        ]
        for record in records:
            divisions = record.get("divisions")
            lines.append(f"  {record['element_size']:>11g} mm  "
                         f"{_divisions_text(divisions) if divisions else 'n/a'}")

    if records[-1].get("peak_mises") is not None:
        lines += [
            "",
            f"  {'element size':>14}  {'peak stress':>14}  {'change':>9}",
            "  " + "-" * 44,
        ]
        for index, record in enumerate(records):
            current = record["peak_mises"]
            if current is None:
                # No usable stress metric at this size (e.g. every node fell
                # within a constraint's own exclusion radius on a coarse
                # mesh) - state that plainly rather than showing a stale or
                # fabricated number.
                lines.append(
                    f"  {record['element_size']:>11g} mm  {'n/a':>11}      "
                    f"{'-':>9}"
                )
                continue
            previous = records[index - 1]["peak_mises"] if index > 0 else None
            change = (
                f"{(current - previous) / previous:+8.2%}"
                if previous else "     -"
            )
            lines.append(
                f"  {record['element_size']:>11g} mm  {current:>11.6g} MPa"
                f"  {change:>9}"
            )

    lines.append("")
    lines.append("  " + "-" * 66)

    # ------------------------------------------------------------ verdict
    displacement_last = last_refinement(records, FIELD_DISPLACEMENT)
    final_change = displacement_last[0] if displacement_last is not None else None

    refinement = hex_refinement(records)
    displacement_word, displacement_reason = study_verdict(records, FIELD_DISPLACEMENT,
                                                           displacement_limit)
    if displacement_reason == ZERO_VALUE:
        # G6.5.2.b2: no relative change can be taken from a value of 0, so no verdict and no
        # percent the code did not compute.
        lines += [
            f"  DISPLACEMENT: NO VERDICT. Its value at "
            f"{displacement_last[1]['element_size']:g} mm is zero, so no relative change can be "
            f"taken.",
        ]
    elif displacement_word == NOT_ESTABLISHED:
        # Hex: "converged" and the sentence that the coarsest mesh is adequate are printed only
        # when the last refinement raised all three counts.
        lines += [
            f"  DISPLACEMENT: CONVERGENCE NOT ESTABLISHED. The last refinement moved it by "
            f"{final_change:.2%}, within the {percent_text(displacement_limit)} threshold, but did "
            f"not refine all three directions.",
        ]
    elif displacement_word == CONVERGED:
        lines += [
            f"  DISPLACEMENT HAS CONVERGED. The last refinement moved it by "
            f"{final_change:.2%},",
            f"  within the {percent_text(displacement_limit)} threshold. The coarsest mesh in "
            f"this study is",
            "  adequate for displacement.",
        ]
    else:
        lines += [
            f"  DISPLACEMENT HAS NOT SETTLED. The last refinement moved it by "
            f"{final_change:.2%},",
            f"  above the {percent_text(displacement_limit)} threshold. The mesh is still too "
            f"coarse - refine",
            "  further and repeat before relying on this result.",
        ]

    if refinement:
        lines += ["", f"  {refinement['note']}"]

    # G6.5.2.j: both estimates of the report by the one rule (h = estimate_h), computed here so
    # that a hex study prints the line of its reason once: HEX_NO_ESTIMATE_LINE only for
    # hex_study, the direction line for hex_not_all_directions (each line once).
    disp_extrap, disp_reason = _estimate_with_reason(
        records, None, [record["max_displacement"] for record in records], points=records)
    stress_records = [r for r in records if r.get("peak_mises") is not None]
    on_boundaries = records[-1].get("peak_on_boundaries")
    stress_extrap = stress_reason = None
    if (records[-1].get("peak_mises") is not None and len(stress_records) >= 2
            and on_boundaries == []):
        stress_extrap, stress_reason = _estimate_with_reason(
            records, None, [record["peak_mises"] for record in stress_records],
            points=stress_records)
    if hex_study:
        for line in hex_reason_lines([(disp_reason, records), (stress_reason, stress_records)]):
            lines += ["", f"  {line}"]

    if disp_extrap is not None:
        lines += [
            "",
            f"  Estimated true converged displacement: "
            f"{disp_extrap['extrapolated_value']:.6g} mm "
            f"(finest mesh is {disp_extrap['percent_from_estimate']:.2%} from "
            f"this estimate).",
        ]
        band = band_line("the max displacement", disp_extrap, "mm")
        if band:
            lines.append(f"  {band}")

    if records[-1].get("peak_mises") is not None and len(stress_records) >= 2:
        stress_change, stress_older, _ = last_refinement(records, FIELD_STRESS)

        lines.append("")
        stress_word, stress_word_reason = study_verdict(records, FIELD_STRESS, stress_limit)
        # G6.5.2.c (A1): the limit is named only when --allow gave it.
        stress_limit_text = f"limit {percent_text(stress_limit)}" if stress_given else ""
        if stress_word_reason == ZERO_VALUE:
            # G6.5.2.b2: no verdict, no percent and no advice on where the peak sits.
            lines.append(
                f"  PEAK STRESS: NO VERDICT. Its value at {stress_older['element_size']:g} mm is "
                f"zero, so no relative change can be taken."
            )
        elif stress_word == NOT_ESTABLISHED:
            inside = (f"{stress_limit_text}; " if stress_given else "")
            lines.append(
                f"  PEAK STRESS: CONVERGENCE NOT ESTABLISHED, moving {stress_change:.2%} on the "
                f"last refinement ({inside}not all three directions were refined)."
            )
        elif stress_word == CONVERGED:
            lines.append(
                f"  PEAK STRESS HAS CONVERGED, moving {stress_change:.2%} on the last "
                f"refinement{f' ({stress_limit_text})' if stress_given else ''}."
            )
        else:
            lines.append(
                f"  PEAK STRESS HAS NOT SETTLED, moving {stress_change:.2%} on the last "
                f"refinement{f' ({stress_limit_text})' if stress_given else ''}."
            )
            lines.append("")
            if on_boundaries:
                names = ", ".join(on_boundaries)
                lines += [
                    f"  The peak sits on {names}, which carries a boundary condition.",
                    "",
                    "  IT WILL NEVER SETTLE, and that is not a fault of the mesh. Where a",
                    "  load or a constraint meets a sharp corner the elastic solution is",
                    "  singular - the true stress there is infinite - so the computed peak",
                    "  climbs with every refinement without limit. Refining further is",
                    "  chasing a number that does not exist.",
                    "",
                    "  Quote a stress from away from the boundary conditions instead, or",
                    "  model the fillet that the real part has and the idealisation does",
                    "  not. The displacement result above is unaffected by this.",
                ]
            elif on_boundaries == []:
                lines += [
                    "  The peak is in open material, away from every boundary condition,",
                    "  so it should converge and has not. The mesh genuinely is too coarse",
                    "  there. Refine further and repeat.",
                ]
            else:
                lines += [
                    "  Check where the peak is before refining further. On a boundary",
                    "  condition it will never settle, because the elastic solution there",
                    "  is singular. In open material it should, and has not.",
                ]

        # HARD RULE, not a style choice: extrapolation for stress is
        # computed and shown ONLY when the peak is confirmed away from
        # every boundary condition (on_boundaries == [], not merely
        # falsy/unknown). Showing an estimated "true converged value" for a
        # sequence that is genuinely diverging toward a singularity would
        # itself be exactly the confident wrong number this project exists
        # to prevent.
        # (stress_extrap is computed above, only when on_boundaries == [].)
        if on_boundaries == []:
            if stress_extrap is not None:
                lines += [
                    "",
                    f"  Estimated true converged peak stress: "
                    f"{stress_extrap['extrapolated_value']:.6g} MPa "
                    f"(finest mesh is {stress_extrap['percent_from_estimate']:.2%} "
                    f"from this estimate).",
                ]
                band = band_line("the peak stress", stress_extrap, "MPa")
                if band:
                    lines.append(f"  {band}")

    lines += _peeq_report_lines(records)

    lines += [
        "",
        "  " + "-" * 66,
        "  Convergence means the answer has stopped depending on the mesh. It",
        "  does not mean the answer is right: the material, the loads and the",
        "  idealisation all still have to be correct.",
        "",
    ]
    return "\n".join(lines)


def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Solve a set of mesh sizes and merge them into the run's "
                     "convergence record."
    )
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name", type=str)
    parser.add_argument("--sizes", type=str,
                        help="Comma-separated element sizes to solve at, mm "
                             "(e.g. \"5,4,3,2.5\"). These are ADDED to (or, "
                             "for a size already recorded, replace within) "
                             "the run's existing convergence record - at "
                             "least one; at least two if no record exists "
                             "yet for this run. Without it, --watch adds its "
                             "quantities to the run's finished study from the "
                             "stored results of its sizes (nothing is meshed "
                             "or solved).")
    parser.add_argument("--force", action="store_true",
                        help="Attempt the study even if the finest newly-"
                             "solved mesh looks unreasonably large.")
    parser.add_argument("--json", action="store_true",
                        help="Write ONE JSON object to stdout (schema: core/study_json.py, "
                             "build_body); progress and the report go to stderr.")
    parser.add_argument("--watch", action="append", metavar="KIND:TAG[,KIND:TAG...]",
                        help="Watch chosen quantities at a tag (kinds: disp, ux, uy, uz, mises, "
                             "reaction; "
                             "the tag as in the run's tag list). May be given more than once; "
                             "every item is kept. Each gets a table and one verdict. KIND:TAG@PCT "
                             "sets that quantity's allowable change in percent (default 2, 5 for "
                             "mises).")
    parser.add_argument("--allow", action="append", metavar="disp=PCT,stress=PCT",
                        help="The allowable change of the study's displacement and peak stress "
                             "verdicts, in percent (above 0, below 100; defaults 2 and 5, "
                             "PROVISIONAL). Either key or both; may be given more than once, a "
                             "key once. Watched quantities take KIND:TAG@PCT instead.")
    parser.add_argument("--auto", action="store_true",
                        help="Refine until settled (no --sizes): each step is finer than the one "
                             "before by --ratio, until the displacement and every judged watched "
                             "quantity change within their limits, --max-steps is reached, or a "
                             "node ceiling or the memory budget stops it. Needs a run with no "
                             "study.")
    parser.add_argument("--ratio", type=str, metavar="R",
                        help="With --auto: the refinement ratio, at least 1.3 (Celik et al. "
                             "2008); default 1.5 (PROVISIONAL).")
    parser.add_argument("--max-steps", type=str, metavar="N",
                        help="With --auto: the most steps, a whole number from 2 to 10; default "
                             "5 (PROVISIONAL).")
    return parser


def _parse_sizes(text: str) -> list[float]:
    try:
        return [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError:
        raise StudyRefused(
            f"--sizes must be a comma-separated list of numbers, got: {text!r}"
        )


def _study_body(words: list[str]) -> dict:
    """The body of `--json` for one command line (core/study_json.build_body). Called with
    standard output already turned to stderr: everything printed here is human text."""
    import sys
    import traceback

    from core import resource_policy, study_json
    from core.logging_setup import setup_logging

    build = study_json.build_body

    def block(title: str, text) -> None:
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}\n{text}\n", file=sys.stderr)

    class _Usage(Exception):
        pass

    def refuse_usage(message: str):
        raise _Usage(message)

    parser = _build_parser()
    parser.error = refuse_usage
    try:
        args = parser.parse_args(words)
        if args.sizes is None and args.watch is None and not args.auto:
            parser.error(SIZES_OR_WATCH)
    except _Usage as exc:
        parser.print_usage(sys.stderr)
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return build(study_json.USAGE_ERROR, 2, f"The command line was not accepted: {exc}")
    except SystemExit:
        # --help: argparse printed the help (it is on stderr here) and asked to leave.
        return build(study_json.USAGE_ERROR, 2,
                     "--help was given with --json: the usage text is on stderr; nothing was started.")

    project_dir = Path(args.project_dir).resolve()
    project, run = project_dir.name, args.run_name
    if not project_dir.is_dir():
        message = f"The project folder is not a directory: {project_dir}"
        block("PIPELINE ERROR", message)
        return build(study_json.UNKNOWN_PROJECT, 1, message)
    try:
        run_layout.require_existing_run(project_dir, run)
    except PipelineError as exc:
        block("PIPELINE ERROR", exc)
        return build(study_json.UNKNOWN_RUN, 1, str(exc), project=project)

    sizes: list[float] = []
    watch = None
    allow = None
    auto = None
    try:
        # G6.5.2.f: --auto is tested FIRST, before the add form and ADD_FORCE.
        auto = parse_auto(args.auto, args.sizes is not None, args.force, args.ratio,
                          args.max_steps)
        if auto is not None:
            pass
        elif args.sizes is not None:
            sizes = _parse_sizes(args.sizes)
        elif args.force:
            raise StudyRefused(ADD_FORCE)
        watch = parse_watch(args.watch)
        allow = parse_allow(args.allow)
        setup_logging()
        if auto is None and args.sizes is None:
            # G6.5.2.d: --watch without --sizes adds to the finished study, nothing is solved
            outcome = add_watched_quantities(project_dir, run, watch, allow)
        else:
            # --watch (G6.5.2.a) and --allow (G6.5.2.c) are handed on only when given: without
            # them the call is as before.
            outcome = run_convergence_study(project_dir=project_dir, run_name=run, sizes=sizes,
                                            force=args.force,
                                            **({"watch": watch} if watch is not None else {}),
                                            **({"allow": allow} if allow is not None else {}),
                                            **({"auto": auto} if auto is not None else {}))
    except StudyRefused as exc:
        block("PIPELINE ERROR", exc)
        return build(study_json.REFUSED, 1, str(exc), project=project, run=run)
    except StudyLocked as exc:
        # The base run is held by another live process: nothing was read or written (GM.20.2.b2).
        block("PIPELINE ERROR", exc)
        return build(study_json.LOCKED, 1, str(exc), project=project, run=run)
    except resource_policy.ResourceStop as exc:
        # The second shape of resource_stop: the study has no outcome (null = not known).
        # The limits of --allow are known from the command line, so they are carried as given.
        block("RESOURCE STOP", exc)
        return build(study_json.RESOURCE_STOP, 3, str(exc), project=project, run=run,
                     sizes=sizes, failed=None, manifest_path=None, manifest=None,
                     displacement_verdict=None, stress_verdict=None,
                     **({"watched": None} if watch is not None else {}),
                     **_limit_keys(allow))
    except PipelineError as exc:
        block("PIPELINE ERROR", exc)
        return build(study_json.ERROR, 1, str(exc), project=project, run=run)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return build(study_json.ERROR, 1, f"{type(exc).__name__}: {exc}", project=project, run=run)

    print(outcome["report"])
    failed = outcome["failed"]
    if failed:
        print(failure_summary(failed))
    manifest_file = outcome.get("manifest_path")
    manifest = relative = None
    if manifest_file is not None:
        # Through the one read side (GM.20.2.b4): for a study that ended well this is the file
        # as written, key for key.
        manifest = read_study_record(run_layout.run_root(project_dir, run))
        relative = Path(manifest_file).relative_to(project_dir).as_posix()
    records = outcome["records"]
    extra = {"hex_plan": outcome["hex_plan"]} if "hex_plan" in outcome else {}
    if watch is not None:
        extra["watched"] = outcome["watched"]
    if outcome.get("added_from_stored"):
        # G6.5.2.d: an add call. sizes = the recorded sizes; the limits are those the manifest
        # holds after the call (carried, or replaced by --allow), the values report_writer reads,
        # and the two keys stand in the body exactly when the manifest holds them.
        sizes = list(outcome["sizes"])
        extra["added_from_stored"] = True
        displacement_limit, stress_limit = manifest_limits(manifest)
        if "displacement_limit" in manifest or "stress_limit" in manifest:
            extra.update(displacement_limit=displacement_limit, stress_limit=stress_limit)
    else:
        extra.update(_limit_keys(allow))
        displacement_limit, stress_limit = study_limits(allow)
    if auto is not None:
        # G6.5.2.f: sizes = the steps attempted, in step order
        sizes = list(outcome["sizes"])
    for key in ("auto", "auto_note"):
        if key in outcome:
            extra[key] = outcome[key]
    if not failed:
        status, code, message = study_json.OK, 0, ""
    elif any(entry["exit_code"] == resource_policy.EXIT_CODE_RESOURCE_STOP for entry in failed):
        status, code, message = (study_json.RESOURCE_STOP, resource_policy.EXIT_CODE_RESOURCE_STOP,
                                 failure_summary(failed).strip())
    else:
        status, code, message = study_json.SIZE_FAILED, 2, failure_summary(failed).strip()
    # G6.5.2.b2: word and reason from the ONE decision (study_verdict); a reason key stands only
    # beside the null verdict the zero rule gave, so every other body keeps its keys.
    displacement_word, displacement_reason = study_verdict(records, FIELD_DISPLACEMENT,
                                                           displacement_limit)
    stress_word, stress_reason = study_verdict(records, FIELD_STRESS, stress_limit)
    for key, reason in (("displacement_verdict_reason", displacement_reason),
                        ("stress_verdict_reason", stress_reason)):
        if reason is not None:
            extra[key] = reason
    return build(status, code, message, project=project, run=run, sizes=sizes, failed=failed,
                 manifest_path=relative, manifest=manifest,
                 displacement_verdict=displacement_word, stress_verdict=stress_word, **extra)


def _limit_keys(allow: dict[str, float] | None) -> dict[str, float]:
    """The body keys displacement_limit and stress_limit (G6.5.2.c): only when --allow was given,
    each the fraction its verdict is held against (a key not given holds its default)."""
    if allow is None:
        return {}
    displacement_limit, stress_limit = study_limits(allow)
    return {"displacement_limit": displacement_limit, "stress_limit": stress_limit}


def _main_json(words: list[str]) -> int:
    """`--json`: ONE JSON object and one newline on stdout, whatever the study did. File
    descriptor 1 is turned to stderr for the whole study (so a print, a mesh build, run.run or a
    child process cannot write into the answer) and the body is written after it is put back."""
    import os
    import sys

    from core import study_json

    out = sys.stdout
    out.flush()
    # WINDOWS-UNTESTED [W-082]: os.dup / os.dup2 on file descriptors 1 and 2 turn the standard output of this process and of its children to stderr while the study runs | RISK: MEDIUM | VERIFY: on Windows `fea converge <project> <run> --sizes a,b --json` must put exactly one JSON object on stdout and the progress text on stderr
    saved = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        try:
            body = _study_body(words)
            text = study_json.dumps(body)
        except Exception as exc:    # a fault of this door itself: still one body
            body = study_json.build_body(study_json.ERROR, 1, f"{type(exc).__name__}: {exc}")
            text = study_json.dumps(body)
    finally:
        sys.stderr.flush()
        sys.stdout = out
        os.dup2(saved, 1)
        os.close(saved)
    raw = getattr(out, "buffer", None)
    if raw is None:
        out.write(text)
    else:
        raw.write(text.encode("ascii"))
    out.flush()
    return body["exit_code"]


def main(argv: list[str] | None = None) -> int:
    import sys

    from core.logging_setup import setup_logging

    words = list(sys.argv[1:] if argv is None else argv)
    if "--json" in words:
        return _main_json(words)
    parser = _build_parser()
    args = parser.parse_args(words)
    if args.json:
        # Only the exact word --json selects the JSON answer (cli.py looks for that word).
        parser.error("write the word --json in full")
    if args.sizes is None and args.watch is None and not args.auto:
        parser.error(SIZES_OR_WATCH)

    # G6.5.2.f: --auto is tested FIRST, before the add form and ADD_FORCE.
    auto = parse_auto(args.auto, args.sizes is not None, args.force, args.ratio, args.max_steps)
    if auto is None and args.sizes is None:
        # G6.5.2.d: --watch without --sizes adds to the finished study; nothing is solved
        if args.force:
            raise StudyRefused(ADD_FORCE)
        watch = parse_watch(args.watch)
        allow = parse_allow(args.allow)
        setup_logging()
        outcome = add_watched_quantities(args.project_dir, args.run_name, watch, allow)
        print(outcome["report"])
        return 0

    sizes = [] if auto is not None else _parse_sizes(args.sizes)
    watch = parse_watch(args.watch)
    allow = parse_allow(args.allow)

    setup_logging()
    from core import resource_policy
    outcome = run_convergence_study(
        project_dir=args.project_dir,
        run_name=args.run_name,
        sizes=sizes,
        force=args.force,
        **({"watch": watch} if watch is not None else {}),
        **({"allow": allow} if allow is not None else {}),
        **({"auto": auto} if auto is not None else {}),
    )
    print(outcome["report"])
    if outcome["failed"]:
        print(failure_summary(outcome["failed"]))
        if any(entry["exit_code"] == resource_policy.EXIT_CODE_RESOURCE_STOP
               for entry in outcome["failed"]):
            return resource_policy.EXIT_CODE_RESOURCE_STOP     # resource stop
        return 2
    return 0


if __name__ == "__main__":
    import sys
    from core.resource_policy import EXIT_CODE_RESOURCE_STOP, ResourceStop
    try:
        sys.exit(main())
    except ResourceStop as exc:
        print(f"\n{'=' * 70}\nRESOURCE STOP\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(EXIT_CODE_RESOURCE_STOP)
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
