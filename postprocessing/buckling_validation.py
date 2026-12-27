"""
Validation case "buckling_euler_column" (G5.2.2.j): the beam of `STEP files/beam_400x20x20.step`
(400 x 20 x 20 mm) held at one end face in x, y and z and pressed along its axis by ONE force of 1000 N
on the other end face, against Euler's column fixed at one end and free at the other, with every mode
NAMED FROM ITS BUCKLED SHAPE (bending order and plane), never from its place in the list or its factor.

WHERE THE INPUTS COME FROM
  * results/buckling_factors.json and results/buckled_shapes.npz of the run (core.run_layout; written
    and read back by run.save_buckling_result), never the .dat or .frd again;
  * the coordinates of the mesh nodes by node id, and the node ids of the held face's tag, read by
    run.py from the mesh the run loaded BEFORE build_model (run._modal_case_geometry), so the pilot
    node build_model adds for the force is not among them;
  * the REFERENCE values: computed here from the case's own constants (E, nu below; L, a and the force
    from solving.analysis_options, the numbers its set-up rule holds the run to), never from the run's
    material, mesh or VALIDATION block, so a run whose material E is 10 % off ends FAIL.

THE NAMING RULE (BENCHMARK.md of G5.2.2.j, K1 to K5, as its annex PLAN_CASES.md copies it)
  The frame, the 20 slices and the rigid-section fit of every slice are those of the modal case,
  IMPORTED from postprocessing.modal_validation (held_end, frame_of, slice_fits: G5.1.2.g N1 to N3; one
  source): x = the long bounding-box axis, xi = |x - x_held| / L, 20 equal slices of >= 6 nodes not on
  one line (else every mode UNNAMED), per slice u = t + theta x (p - c_s); shares b, a, tau as N4.
  K1 BENDING iff the fit q >= 0.90 and the bending share b >= 0.90 (the modal case's NAME_THRESHOLD),
     else UNNAMED.
  K2 d = the leading eigenvector of sum t_s t_s^T over the two transverse axes; the plane
     phi = atan2(d_2, d_1) mod 180 degrees (d_1, d_2 along the two transverse axes in their order).
  K3 w_s = t_s . d; the slope s_j = w_(j+1) - w_j at xi_j = j/20, j = 1..19.
  K4 the order n in 1..4 = argmax MAC_n = (sum s_j g_n(xi_j))^2 / (sum s_j^2 sum g_n(xi_j)^2),
     g_n(xi) = sin((2n - 1) pi xi / 2); named "bending n" iff MAC_n >= 0.90 (MAC_THRESHOLD,
     PROVISIONAL: a naming threshold, not a tolerance), else UNNAMED. The deflection of a fixed-free
     column, 1 - cos, never changes sign, so the order is read from the slope, never from sign changes.
  K5 group n = every mode of order n; a PAIR = exactly 2 modes with |d1 . d2| <= 0.5.

THE VERDICT, in this order
  V1 FAIL: any factor of the table <= 0 (uniform compression has no factor <= 0).
  V2 INCONCLUSIVE: fewer than 4 factors; the mesh's bounding box not 400 x 20 x 20 mm within 0.01 mm;
     any mode UNNAMED; a group of more than 2 modes, or two modes of one order with |d1 . d2| > 0.5.
     Also (hard rule 13, a verdict that cannot be established): the buckled shapes and the table name
     other modes or factors; the table's applied loads are not the case's one force of 1000 N; more
     than ONE result node that is not a mesh node (the case has one force, so one pilot node; that one
     is left out and said); a mesh node the shapes do not hold; no held node; a long axis that cannot
     be told.
  V3 FAIL: bending pair 1 or bending pair 2 not complete, or a group below the highest order found
     holding fewer than 2 modes (a factor was skipped); P1 (each mode of pair 1 within 1.0 %) or P2
     (each mode of pair 2 within 2.5 %) outside its gate, dev = factor x |F| / P_n - 1 against Euler's
     P_n = (2n - 1)^2 pi^2 E I / (4 L^2).
  V4 PASS: all inside.
  Reported, never gated: pair 3 against Euler, the split f2/f1 - 1 within each complete pair, and the
  Engesser (shear) estimates.
The exit code is run.py's (PLAN J3): PASS exit 0, the run trusted; FAIL and INCONCLUSIVE both exit 2,
status untrusted; the state word ("pass", "fail", "inconclusive") is what tells them apart.

Status: built and tested on factor and shape sets made by formula (tests/test_buckling_validation_g522j.py);
no real solve yet (leaf G5.2.2.l).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from postprocessing.modal_validation import (AXES, NAME_THRESHOLD, PAIR_DOT_LIMIT, SLICES, frame_of,
                                             held_end, slice_fits)
from solving.analysis_options import (BUCKLING_CASE, BUCKLING_CASE_FORCE_N, BUCKLING_CASE_FORCE_REL_TOL,
                                      BUCKLING_CASE_LENGTH_MM, BUCKLING_CASE_LENGTH_TOL_MM,
                                      BUCKLING_CASE_MIN_FACTORS, BUCKLING_CASE_SECTION_SIDE_MM)

CASE = BUCKLING_CASE

# --------------------------------------------------------------------------- the reference
# BENCHMARK.md of G5.2.2.j, "Case definition" (as PLAN_CASES.md copies it): units mm N MPa.
YOUNGS_MODULUS_MPA = 210000.0
POISSON_RATIO = 0.3
LENGTH_MM = BUCKLING_CASE_LENGTH_MM
SECTION_SIDE_MM = BUCKLING_CASE_SECTION_SIDE_MM
FORCE_N = BUCKLING_CASE_FORCE_N
"""The case's one force: the critical load of a mode is its factor x FORCE_N."""
SHEAR_COEFFICIENT = 10.0 * (1.0 + POISSON_RATIO) / (12.0 + 11.0 * POISSON_RATIO)
"""Cowper's shear coefficient of a rectangle, 10 (1 + nu) / (12 + 11 nu) (J. Appl. Mech. 33, 1966). Used
for the Engesser estimates, which are REPORTED ONLY (never gated)."""

MIN_FACTORS = BUCKLING_CASE_MIN_FACTORS
"""V2: the case needs at least 4 factors; set-up refuses fewer (and more than 8)
(solving.analysis_options.buckling_case_problems, the one source of the numbers)."""
BOX_TOL_MM = BUCKLING_CASE_LENGTH_TOL_MM
"""V2: the mesh's bounding box must be 400 x 20 x 20 mm within this many mm on each extent."""

# --------------------------------------------------------------------------- the naming rule
ORDERS = (1, 2, 3, 4)
"""K4: the orders the case names (bending pairs 1 to 4: at most 8 modes)."""
MAC_THRESHOLD = 0.90
"""K4: the MAC a slope needs with g_n to be named order n. PROVISIONAL (a naming threshold, not a
tolerance; exact shapes give ~1, the slope of the next order is orthogonal)."""

# --------------------------------------------------------------------------- the gates
FACTOR_GATES = {"P1": 0.010, "P2": 0.025}
"""Relative gates of the gated factors (BENCHMARK.md rows P1, P2)."""

BENDING, UNNAMED = "bending", "unnamed"
PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"

PILOT_LEFT_OUT_LINE = "result node(s) that are not mesh nodes left out"


# --------------------------------------------------------------------------- closed forms
def euler_load_n(n: int) -> float:
    """Euler, fixed-free: P_n = (2n - 1)^2 pi^2 E I / (4 L^2), I = a^4 / 12 (N)."""
    inertia = SECTION_SIDE_MM ** 4 / 12.0
    return (2 * n - 1) ** 2 * math.pi ** 2 * YOUNGS_MODULUS_MPA * inertia / (4.0 * LENGTH_MM ** 2)


def engesser_load_n(n: int) -> float:
    """Engesser's shear correction P = P_e / (1 + P_e / (kappa G A)), kappa = SHEAR_COEFFICIENT (N).
    Reported only."""
    shear = YOUNGS_MODULUS_MPA / (2.0 * (1.0 + POISSON_RATIO))
    stiffness = SHEAR_COEFFICIENT * shear * SECTION_SIDE_MM ** 2
    euler = euler_load_n(n)
    return euler / (1.0 + euler / stiffness)


def reference_factors() -> dict[str, Any]:
    """The reference factors (load / FORCE_N) of orders 1 to 4, Euler and Engesser, from the constants
    above only."""
    return {"euler": {n: euler_load_n(n) / FORCE_N for n in ORDERS},
            "engesser": {n: engesser_load_n(n) / FORCE_N for n in ORDERS}}


def slope_shape(n: int, xi) -> np.ndarray:
    """g_n(xi) = sin((2n - 1) pi xi / 2): the slope of the fixed-free buckled shape 1 - cos (K4)."""
    return np.sin((2 * n - 1) * math.pi * np.asarray(xi, dtype=float) / 2.0)


# --------------------------------------------------------------------------- the naming rule
@dataclass
class BuckledName:
    """The name of one buckled shape (K1 to K4). family BENDING or UNNAMED; order None when unnamed;
    direction the main transverse direction d (two numbers along the two transverse axes), plane_deg
    its angle phi, mac the MAC of the named order (or the best one), why says why a mode is unnamed."""
    mode: int
    factor: float
    family: str
    order: int | None
    bending: float
    fit: float
    mac: float | None = None
    direction: tuple[float, float] | None = None
    plane_deg: float | None = None
    why: str = ""

    @property
    def label(self) -> str:
        return UNNAMED if self.family == UNNAMED else f"{self.family} {self.order}"


def name_buckled_modes(coordinates, x_held: float, displacement, modes, factors) -> tuple[list[BuckledName], str]:
    """K1 to K4 on arrays: coordinates (n, 3) of the nodes in the order of displacement's second axis,
    x_held, displacement (m, n, 3), the mode numbers and factors (m). Returns the names and, when the
    frame or the slices cannot be made (every mode then UNNAMED), the reason; else ""."""
    coords = np.asarray(coordinates, dtype=float)
    shapes = np.asarray(displacement, dtype=float)
    modes = [int(m) for m in modes]
    factors = [float(f) for f in factors]

    def all_unnamed(why: str) -> tuple[list[BuckledName], str]:
        return [BuckledName(mode, factor, UNNAMED, None, 0.0, 0.0, why=why)
                for mode, factor in zip(modes, factors)], why

    if shapes.ndim != 3 or shapes.shape[1] != len(coords) or shapes.shape[2] != 3 or shapes.shape[0] != len(modes):
        return all_unnamed("the buckled shapes do not match the node set")
    if len(coords) == 0:
        return all_unnamed("the node set is empty")
    frame, why = frame_of(coords, x_held)
    if frame is None:
        return all_unnamed(why)
    fitted = slice_fits(coords, frame, shapes)
    if isinstance(fitted, str):
        return all_unnamed(fitted)
    t, theta, residual, norm = fitted
    rho_p = SECTION_SIDE_MM / math.sqrt(6.0)
    tr = list(frame.transverse)
    xi = np.arange(1, SLICES) / SLICES                     # K3: the slice-centre differences sit at j/20
    slopes_ref = {n: slope_shape(n, xi) for n in ORDERS}
    names = []
    for i, (mode, factor) in enumerate(zip(modes, factors)):
        bend = float((t[i][:, tr] ** 2).sum())
        axial = float((t[i][:, frame.axis] ** 2).sum())
        twist = float(((rho_p * theta[i][:, frame.axis]) ** 2).sum())
        total = bend + axial + twist
        if norm[i] <= 0 or total <= 0:
            names.append(BuckledName(mode, factor, UNNAMED, None, 0.0, 0.0, why="the buckled shape is zero"))
            continue
        b = bend / total
        q = float(1.0 - residual[i] / norm[i])
        if not (q >= NAME_THRESHOLD and b >= NAME_THRESHOLD):
            names.append(BuckledName(mode, factor, UNNAMED, None, b, q, why=(
                f"not a bending shape: bending share {b:.3f}, fit {q:.3f} (each needs {NAME_THRESHOLD:.2f})")))
            continue
        transverse_t = t[i][:, tr]                                       # (S, 2)
        _, vectors = np.linalg.eigh(transverse_t.T @ transverse_t)
        d = vectors[:, -1]
        direction = (float(d[0]), float(d[1]))
        plane = math.degrees(math.atan2(d[1], d[0])) % 180.0
        w = transverse_t @ d
        s = w[1:] - w[:-1]
        energy = float(s @ s)
        if energy <= 0:
            names.append(BuckledName(mode, factor, UNNAMED, None, b, q, direction=direction, plane_deg=plane,
                                     why="the slope along the beam is zero"))
            continue
        macs = {n: float((s @ g) ** 2 / (energy * float(g @ g))) for n, g in slopes_ref.items()}
        best = max(ORDERS, key=lambda n: macs[n])
        if macs[best] < MAC_THRESHOLD:
            names.append(BuckledName(mode, factor, UNNAMED, None, b, q, macs[best], direction, plane, why=(
                f"the slope matches no order 1 to {ORDERS[-1]}: best MAC {macs[best]:.3f} (order {best}), "
                f"needs {MAC_THRESHOLD:.2f}")))
            continue
        names.append(BuckledName(mode, factor, BENDING, best, b, q, macs[best], direction, plane))
    return names, ""


# --------------------------------------------------------------------------- the verdict
@dataclass
class Row:
    """One row of the case: a gated row (P1, P2) or a reported one (R1 pair 3, R2 a pair's split)."""
    id: str
    quantity: str
    modes: list[int]
    value: float
    reference: float | None
    deviation: float
    kind: str                     # "relative" (value x |F| / P_n - 1) or "split" (f2 / f1 - 1)
    tolerance: float | None       # None for a reported row
    unit: str

    @property
    def gates(self) -> bool:
        return self.tolerance is not None

    @property
    def within(self) -> bool | None:
        return None if self.tolerance is None else abs(self.deviation) <= self.tolerance


@dataclass
class BucklingEulerColumnResult:
    """Outcome of the case. `state` is "pass", "fail" or "inconclusive", explicit and separate from the
    narrative; `passed` is True only for "pass"; `reasons` say why a verdict is FAIL or INCONCLUSIVE
    (empty on a PASS); `left_out` the result node ids that are not mesh nodes and were left out (at
    most one)."""
    state: str
    names: list[BuckledName]
    rows: list[Row]
    reasons: list[str]
    frame: dict[str, Any] = field(default_factory=dict)
    left_out: list[int] = field(default_factory=list)
    case: str = CASE

    @property
    def passed(self) -> bool:
        return self.state == PASS

    @property
    def status(self) -> str:
        return self.state.upper()

    def report(self) -> str:
        lines = ["BUCKLING VALIDATION (buckling_euler_column: Euler column 400 x 20 x 20 mm, one end face held, "
                 "one force of 1000 N; modes named by their buckled shape)",
                 "=" * 60,
                 f"Case               : {self.case}",
                 f"Overall status     : {self.status}"]
        label = {FAIL: "Why fail           : ", INCONCLUSIVE: "Why inconclusive   : "}.get(self.state, "Reason             : ")
        lines += [f"{label}{reason}" for reason in self.reasons]
        if self.left_out:
            lines.append(f"Left out           : {len(self.left_out)} {PILOT_LEFT_OUT_LINE} "
                         f"({', '.join(str(n) for n in self.left_out)}; the force's pilot node)")
        gated = [r for r in self.rows if r.gates]
        reported = [r for r in self.rows if not r.gates]
        if gated:
            lines += ["", "Gated rows (deviation = factor x 1000 N / Euler's P_n - 1):"]
            lines += [self._row_line(r) for r in gated]
        if reported:
            lines += ["", "Reported only (not gated):"]
            lines += [self._row_line(r) for r in reported]
        lines += ["", "Modes, named from their buckled shape (never from their place in the list or their factor):"]
        for name in self.names:
            text = (f"  mode {name.mode:>3}  factor {name.factor:>12.6g}  critical load "
                    f"{name.factor * FORCE_N:>12.6g} N  {name.label:<10}")
            if name.plane_deg is not None:
                text += f"  plane {name.plane_deg:6.1f} deg"
            if name.mac is not None:
                text += f"  MAC {name.mac:.3f}"
            text += f"  bending share {name.bending:.3f}, fit {name.fit:.3f}"
            if name.why:
                text += f"  ({name.why})"
            lines.append(text)
        ref = reference_factors()
        lines += ["",
                  f"Reference: E {YOUNGS_MODULUS_MPA:g} MPa, nu {POISSON_RATIO:g}, L {LENGTH_MM:g} mm, a "
                  f"{SECTION_SIDE_MM:g} mm, force {FORCE_N:g} N: the case's own constants, never the run's "
                  f"material or mesh.",
                  "Euler factors (fixed-free): " + ", ".join(f"order {n} {ref['euler'][n]:.6g}" for n in ORDERS) + ".",
                  "Engesser estimates (shear, reported only): "
                  + ", ".join(f"order {n} {ref['engesser'][n]:.6g}" for n in ORDERS) + ".",
                  f"Naming thresholds {NAME_THRESHOLD:.2f} (fit, bending share) and {MAC_THRESHOLD:.2f} (MAC) "
                  f"are PROVISIONAL.",
                  "FAIL and INCONCLUSIVE both make the run untrusted (exit 2); the state word tells them apart."]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _row_line(r: Row) -> str:
        modes = ", ".join(str(m) for m in r.modes)
        if r.kind == "relative":
            ref = f", reference {r.reference:.6g}" if r.reference is not None else ""
            dev = f"deviation {r.deviation:+.3%}"
        else:
            ref = ""
            dev = f"split {r.deviation:+.3%}"
        gate = "" if r.tolerance is None else f", gate +-{r.tolerance:.1%}"
        verdict = "" if r.within is None else (": within" if r.within else ": OUTSIDE")
        return f"  {r.id:<3} {r.quantity} (mode {modes}): {r.value:.6g}{ref}, {dev}{gate}{verdict}"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings, booleans and nulls for results/validation_report.json."""
        ref = reference_factors()
        return {
            "case": self.case,
            "status": self.status,
            "state": self.state,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "left_out_nodes": list(self.left_out),
            "rows": [{"id": r.id, "quantity": r.quantity, "modes": list(r.modes), "value": float(r.value),
                      "reference": None if r.reference is None else float(r.reference),
                      "deviation": float(r.deviation), "deviation_kind": r.kind,
                      "tolerance": None if r.tolerance is None else float(r.tolerance),
                      "gates": r.gates, "within_tolerance": r.within, "unit": r.unit} for r in self.rows],
            "modes": [{"mode": n.mode, "factor": n.factor, "critical_load_n": n.factor * FORCE_N,
                       "family": n.family, "order": n.order, "plane_deg": n.plane_deg, "mac": n.mac,
                       "bending_share": n.bending, "fit": n.fit,
                       "direction": None if n.direction is None else list(n.direction),
                       "why_unnamed": n.why or None} for n in self.names],
            "frame": dict(self.frame),
            "reference": {"youngs_modulus_mpa": YOUNGS_MODULUS_MPA, "poisson_ratio": POISSON_RATIO,
                          "length_mm": LENGTH_MM, "section_side_mm": SECTION_SIDE_MM, "force_n": FORCE_N,
                          "euler_factors": {str(n): v for n, v in ref["euler"].items()},
                          "engesser_factors": {str(n): v for n, v in ref["engesser"].items()}},
            "thresholds": {"min_factors": MIN_FACTORS, "name_threshold": NAME_THRESHOLD,
                           "mac_threshold": MAC_THRESHOLD, "pair_dot_limit": PAIR_DOT_LIMIT,
                           "box_tolerance_mm": BOX_TOL_MM, "factor_gates": dict(FACTOR_GATES),
                           "provisional": ["name_threshold", "mac_threshold"]},
        }


def _inconclusive(names: list[BuckledName], reasons: list[str], frame: dict | None = None,
                  left_out: list[int] | None = None) -> BucklingEulerColumnResult:
    return BucklingEulerColumnResult(INCONCLUSIVE, names, [], reasons, frame or {}, list(left_out or []))


def _applied_load_problem(table: dict) -> str | None:
    """The case's one force of FORCE_N as the factor table records it (applied_loads), or the reason why
    not: the critical loads of the report are factor x FORCE_N only for that load."""
    loads = table.get("applied_loads")
    if not isinstance(loads, list) or len(loads) != 1 or not isinstance(loads[0], dict):
        return (f"the factor table's applied loads are not ONE load "
                f"({len(loads) if isinstance(loads, list) else 'none'} recorded)")
    entry = loads[0]
    kind = entry.get("type", "force")
    vector = entry.get("vector")
    if not (isinstance(kind, str) and kind.lower() == "force") or not isinstance(vector, list) or len(vector) != 3 \
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vector):
        return "the factor table's one applied load is not a force with three numbers"
    size = math.sqrt(sum(float(v) ** 2 for v in vector))
    if abs(size - FORCE_N) > BUCKLING_CASE_FORCE_REL_TOL * FORCE_N:
        return f"the factor table's one force has the size {size:.6g} N, the case's force is {FORCE_N:g} N"
    return None


def judge(coordinates, x_held: float, table: dict, displacement) -> BucklingEulerColumnResult:
    """THE case, one pure function on arrays: coordinates (n, 3) of the mesh nodes in the order of
    displacement's second axis, x_held (N1 of the modal case), the factor table as
    results/buckling_factors.json holds it (factors [{number, factor}] in file order, applied_loads),
    displacement (m, n, 3) in the order of the table's factors. Naming K1 to K5, then the verdict V1 to
    V4 (module docstring)."""
    entries = list(table["factors"])
    modes = [int(e["number"]) for e in entries]
    factors = [float(e["factor"]) for e in entries]
    names, frame_why = name_buckled_modes(coordinates, x_held, displacement, modes, factors)
    coords = np.asarray(coordinates, dtype=float)
    frame, _ = frame_of(coords, x_held) if len(coords) else (None, "")
    frame_data = {} if frame is None else {
        "long_axis": AXES[frame.axis], "length_mm": frame.length, "x_held_mm": frame.x_held,
        "section_centre_mm": list(frame.centre), "transverse_axes": [AXES[i] for i in frame.transverse]}

    # The groups (K5) and the rows, also on a verdict that is not PASS (for information).
    groups: dict[int, list[int]] = {}
    for i, n in enumerate(names):
        if n.family == BENDING:
            groups.setdefault(n.order, []).append(i)

    def pair(order: int) -> list[int] | None:
        members = groups.get(order)
        if members is None or len(members) != 2:
            return None
        d1, d2 = (np.asarray(names[i].direction) for i in members)
        return members if abs(float(d1 @ d2)) <= PAIR_DOT_LIMIT else None

    ref = reference_factors()
    rows: list[Row] = []

    def factor_rows(row_id, quantity, members, order, tolerance):
        reference = ref["euler"][order]
        for i in members:
            rows.append(Row(row_id, quantity, [modes[i]], factors[i], reference,
                            factors[i] * FORCE_N / euler_load_n(order) - 1.0, "relative", tolerance, ""))

    pairs = {order: pair(order) for order in ORDERS}
    if pairs[1]:
        factor_rows("P1", "bending pair 1 (Euler)", pairs[1], 1, FACTOR_GATES["P1"])
    if pairs[2]:
        factor_rows("P2", "bending pair 2 (Euler)", pairs[2], 2, FACTOR_GATES["P2"])
    if pairs[3]:
        factor_rows("R1", "bending pair 3 (Euler)", pairs[3], 3, None)
    for order in ORDERS:
        if pairs[order]:
            first, second = sorted(pairs[order], key=lambda i: factors[i])
            split = factors[second] / factors[first] - 1.0 if factors[first] != 0 else float("nan")
            if math.isfinite(split):
                rows.append(Row("R2", f"split within bending pair {order} (f2 / f1 - 1)",
                                [modes[first], modes[second]], split, None, split, "split", None, ""))

    # V1 FAIL: a factor that is not positive
    not_positive = [f"factor {factors[i]:.6g} of mode {modes[i]} is not positive (uniform compression has "
                    f"no factor <= 0: the load is reversed or the result is wrong)"
                    for i in range(len(factors)) if not factors[i] > 0]
    if not_positive:
        return BucklingEulerColumnResult(FAIL, names, rows, not_positive, frame_data)

    # V2 INCONCLUSIVE
    reasons: list[str] = []
    if len(entries) < MIN_FACTORS:
        reasons.append(f"only {len(entries)} factors were found; the case needs at least {MIN_FACTORS}")
    applied = _applied_load_problem(table)
    if applied:
        reasons.append(applied)
    if len(coords):
        extent = sorted((coords.max(axis=0) - coords.min(axis=0)).tolist(), reverse=True)
        wanted = [LENGTH_MM, SECTION_SIDE_MM, SECTION_SIDE_MM]
        if any(abs(e - w) > BOX_TOL_MM for e, w in zip(extent, wanted)):
            reasons.append(f"the mesh's bounding box is {extent[0]:.6g} x {extent[1]:.6g} x {extent[2]:.6g} mm, "
                           f"the case's beam is {LENGTH_MM:g} x {SECTION_SIDE_MM:g} x {SECTION_SIDE_MM:g} mm "
                           f"(within {BOX_TOL_MM:g} mm)")
    if frame_why:
        reasons.append(f"no mode can be named: {frame_why}")
    else:
        reasons += [f"mode {n.mode} could not be named: {n.why}" for n in names if n.family == UNNAMED]
    for order, members in sorted(groups.items()):
        listed = ", ".join(str(names[i].mode) for i in members)
        if len(members) > 2:
            reasons.append(f"bending {order}: {len(members)} modes ({listed}); an order holds at most 2 (a pair)")
        elif len(members) == 2:
            d1, d2 = (np.asarray(names[i].direction) for i in members)
            dot = abs(float(d1 @ d2))
            if dot > PAIR_DOT_LIMIT:
                reasons.append(f"bending {order}: the two modes ({listed}) bend in one plane "
                               f"(|d1.d2| = {dot:.3f} > {PAIR_DOT_LIMIT})")
    if reasons:
        return BucklingEulerColumnResult(INCONCLUSIVE, names, rows, reasons, frame_data)

    # V3 FAIL: a pair incomplete or a factor skipped below the highest order, a gated row outside
    failures: list[str] = []
    for order, label in ((1, "bending pair 1"), (2, "bending pair 2")):
        if not pairs[order]:
            failures.append(f"{label} is not complete ({len(groups.get(order, []))} mode(s) named bending "
                            f"{order}; a pair needs 2)")
    highest = max(groups) if groups else 0
    for order in range(3, highest):
        if len(groups.get(order, [])) < 2:
            failures.append(f"bending {order} holds {len(groups.get(order, []))} mode(s) below bending "
                            f"{highest}: a factor below the highest one found was skipped")
    failures += [f"{r.id} {r.quantity}, mode {r.modes[0]}: deviation {r.deviation:+.3%} lies outside its "
                 f"gate +-{r.tolerance:.1%}" for r in rows if r.gates and not r.within]
    if failures:
        return BucklingEulerColumnResult(FAIL, names, rows, failures, frame_data)
    return BucklingEulerColumnResult(PASS, names, rows, [], frame_data)


# --------------------------------------------------------------------------- the files of a run
def validate_buckling_euler_column(*, table_path, shapes_path, node_ids, coordinates,
                                   held_node_ids) -> BucklingEulerColumnResult:
    """The case on the files of a run: results/buckling_factors.json (table_path),
    results/buckled_shapes.npz (shapes_path, read with allow_pickle=False) and the mesh the run solved,
    read before build_model: node_ids (n) with their coordinates (n, 3), and the node ids of the held
    face's tag. A mismatch of the files with each other or with the mesh is INCONCLUSIVE with its reason
    (never a guess); ONE result node that is not a mesh node (the force's pilot node) is left out and
    said; a file that cannot be read raises (the run then ends as an error)."""
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    with np.load(Path(shapes_path), allow_pickle=False) as stored:
        shape_modes = [int(m) for m in stored["modes"]]
        shape_factors = [float(f) for f in stored["factors"]]
        shape_ids = np.asarray(stored["node_ids"], dtype=np.int64)
        displacement = np.asarray(stored["displacement"], dtype=float)
    table_modes = [int(e["number"]) for e in table["factors"]]
    table_factors = [float(e["factor"]) for e in table["factors"]]
    empty = [BuckledName(m, f, UNNAMED, None, 0.0, 0.0, why="not named")
             for m, f in zip(table_modes, table_factors)]
    if shape_modes != table_modes or shape_factors != table_factors:
        return _inconclusive(empty, [f"the buckled shapes hold modes {shape_modes} with factors {shape_factors}, "
                                     f"the factor table modes {table_modes} with factors {table_factors}"])
    ids = np.asarray(node_ids, dtype=np.int64)
    coords = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    row_of = {int(n): j for j, n in enumerate(ids)}
    extra = [int(n) for n in shape_ids if int(n) not in row_of]
    if len(extra) > 1:
        return _inconclusive(empty, [f"the buckled shapes hold {len(extra)} nodes that are not mesh nodes "
                                     f"(first {extra[:5]}); the case leaves out one at most (the pilot node of "
                                     f"its one force)"])
    kept = np.asarray([j for j, n in enumerate(shape_ids) if int(n) in row_of], dtype=np.int64)
    kept_ids = shape_ids[kept]
    missing = sorted(set(row_of) - {int(n) for n in kept_ids})
    if missing:
        return _inconclusive(empty, [f"{len(missing)} of the {len(ids)} mesh nodes are not in the buckled shapes "
                                     f"(first {missing[:5]})"], left_out=extra)
    held = [row_of[int(n)] for n in held_node_ids if int(n) in row_of]
    if not held:
        return _inconclusive(empty, ["the held face's tag holds no node of the mesh"], left_out=extra)
    shape_coords = coords[[row_of[int(n)] for n in kept_ids]]
    x_held = held_end(shape_coords, coords[held])
    if x_held is None:
        return _inconclusive(empty, ["the long axis of the node set cannot be told (two equal bounding-box "
                                     "extents), so the held end is not known"], left_out=extra)
    result = judge(shape_coords, x_held, table, displacement[:, kept, :])
    result.left_out = extra
    return result
