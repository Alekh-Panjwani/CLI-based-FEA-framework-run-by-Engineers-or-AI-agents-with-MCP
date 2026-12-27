"""
Validation case "modal_cantilever" (G5.1.2.g): the clamped beam of `STEP files/beam_400x20x20.step`
(400 x 20 x 20 mm, one end face held in x, y and z, no load) against the closed forms, with every mode
NAMED FROM ITS SHAPE (bending, axial or torsion, and its order), never from its place in the list.

WHERE THE INPUTS COME FROM (CRITIC_PLAN C-1, C-2, C-3 of the leaf)
  * results/mode_table.json and results/mode_shapes.npz of the run (core.run_layout; written by
    run.save_modal_result), never the .dat or .frd again;
  * the coordinates of the nodes of the mesh the run solved, by node id, read by run.py from the mesh
    the run loads (solving.pygccx_builder.load_mesh_into_model -> model.mesh.nodes), and the node ids of
    the held face's tag (model.mesh.get_node_set_by_name);
  * the REFERENCE values: computed here from the case's own constants (E, nu, density, L, a below),
    never from the run's material, mesh or VALIDATION block, so a run whose material density is 10 %
    off ends FAIL.

THE NAMING RULE (BENCHMARK.md of G5.1.2.g, N1 to N7, as the annex PLAN_CASES.md copies it)
  N1 frame: x = the long bounding-box axis of the node set; xi = |x - x_held| / L (L the bounding-box
     length along x); section centre = the bounding-box centre of the two other axes; rho_p = a/sqrt6.
     x_held = the end of the long axis nearer the centroid of the held face's nodes (held_end).
  N2 20 equal slices in xi (a node in slice min(floor(20 xi), 19)), each with >= 6 nodes not on one
     line, else every mode UNNAMED.
  N3 per slice, least squares u = t + theta x (p - c_s), c_s = (slice-mid x, section centre).
  N4 B = sum_s (t_y^2 + t_z^2), A = sum t_x^2, T = sum (rho_p theta_x)^2; shares b, a, tau of A+B+T;
     fit q = 1 - sum|u - fit|^2 / sum|u|^2.
  N5 q >= 0.90 and (b >= 0.90: BENDING; a >= 0.90: AXIAL; tau >= 0.90: TORSION), else UNNAMED
     (0.90 PROVISIONAL: naming thresholds, not tolerances).
  N6 order n = 1 + sign changes along xi of w_s (bending: t_s on the main transverse direction d, the
     leading eigenvector of sum t t^T over the two transverse axes; axial t_x; torsion theta_x), slices
     with |w_s| < 0.05 max dropped.
  N7 groups: BENDING n exactly 2 modes with |d1.d2| <= 0.5; AXIAL n and TORSION n exactly 1.

THE VERDICT, in this order
  V1 INCONCLUSIVE: fewer than 10 modes; any mode UNNAMED; a group of wrong size; group B1, B2 or A1
     missing; a gap in the orders of a family (G5.1.2.g CRITIC_WORK C-1: each order from 1 up to the
     highest named order of a family must hold a group, else a mode below the highest one listed was
     not returned; names only, never a position or a frequency). Also (hard rule 13, a verdict that
     cannot be established): a gated share that the mode
     table holds as null, mode shapes whose modes differ from the table's, node ids the mesh does not
     hold, no held node, a long axis that cannot be told (two equal bounding-box extents).
  V2 FAIL: any gated row outside its gate: F1 each mode of bending pair 1 within 1.0 %, F2 each mode
     of bending pair 2 within 2.5 %, F3 axial 1 within 1.0 % (dev = f/f_ref - 1); M1 the share of pair 1
     in each transverse direction (sum over its 2 modes) and M2 the share of axial 1 along the beam,
     each within 0.020 absolute (PROVISIONAL).
  V3 PASS: all inside.
  Reported, never gated: torsion 1, bending pairs 3 and 4, the share of pair 2.
The exit code is run.py's (G5.1.2.g CRITIC_PLAN C-4): FAIL and INCONCLUSIVE both end exit 2, status
untrusted; the state word ("pass", "fail", "inconclusive") is what tells them apart.

Status: built and tested on mode sets made by formula (tests/test_modal_validation_g512g.py); no real
solve yet (leaf G5.1.2.i).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from solving.analysis_options import MODAL_CASE, MODAL_CASE_MIN_MODES

CASE = MODAL_CASE

# --------------------------------------------------------------------------- the reference (C-3)
# BENCHMARK.md of G5.1.2.g, line 7 (as PLAN_CASES.md copies it): units mm N s t, so cycles/time = Hz.
YOUNGS_MODULUS_MPA = 210000.0
POISSON_RATIO = 0.3
DENSITY_T_PER_MM3 = 7.8e-9
LENGTH_MM = 400.0
SECTION_SIDE_MM = 20.0
TORSION_CONSTANT_FACTOR = 0.140577
"""Saint-Venant torsion constant of a square section, J = 0.140577 a^4 (the series value of the
Saint-Venant solution, Timoshenko and Goodier, Theory of Elasticity, the square bar; usually rounded
0.1406). Used for torsion 1, which is REPORTED ONLY (never gated)."""

MIN_MODES = MODAL_CASE_MIN_MODES
"""The case needs at least 10 modes (the first axial mode is the 8th); setup refuses fewer
(solving.analysis_options.modal_case_problems, the one source of the number)."""

# --------------------------------------------------------------------------- the naming rule
SLICES = 20
SLICE_MIN_NODES = 6
NAME_THRESHOLD = 0.90
"""N5: the energy share and the fit a mode needs to be named. PROVISIONAL (a naming threshold, not a
tolerance; Poisson and warping parts are about 1 % of the amplitude, INFERRED in BENCHMARK.md)."""
WEAK_SLICE_FRACTION = 0.05
"""N6: slices whose |w_s| is below this fraction of the largest are left out of the sign count."""
PAIR_DOT_LIMIT = 0.5
"""N7: the two modes of a bending pair must have |d1.d2| <= this (across both transverse directions)."""
TIE_REL = 1e-9
"""Two bounding-box extents within this relative difference cannot tell the long axis (no tie is broken)."""

# --------------------------------------------------------------------------- the gates
FREQUENCY_GATES = {"F1": 0.010, "F2": 0.025, "F3": 0.010}
"""Relative gates of the gated frequencies (BENCHMARK.md lines 19 to 21)."""
SHARE_GATE = 0.020
"""Absolute gate of the gated shares M1 and M2. PROVISIONAL (BENCHMARK.md lines 22, 23)."""

BENDING, AXIAL, TORSION, UNNAMED = "bending", "axial", "torsion", "unnamed"
PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"
AXES = "XYZ"

NODES_NOT_IN_MESH_LINE = "the mode shapes name nodes the mesh does not hold"


# --------------------------------------------------------------------------- closed forms
def cantilever_root(n: int) -> float:
    """lambda_n of a clamped-free beam: the n-th root of cos(l) cosh(l) + 1 = 0, by bisection in
    [(2n-1) pi/2 - 0.5, (2n-1) pi/2 + 0.5] (one sign change there for every n >= 1)."""
    def f(x: float) -> float:
        return math.cos(x) * math.cosh(x) + 1.0

    low = (2 * n - 1) * math.pi / 2 - 0.5
    high = (2 * n - 1) * math.pi / 2 + 0.5
    f_low = f(low)
    if f_low * f(high) > 0:
        raise ValueError(f"no root of cos(l)cosh(l)+1 bracketed for n = {n}")
    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = f(mid)
        if f_low * f_mid <= 0:
            high = mid
        else:
            low, f_low = mid, f_mid
    return 0.5 * (low + high)


def cantilever_sigma(n: int) -> float:
    """sigma_n = (sinh l - sin l) / (cosh l + cos l) of the clamped-free mode shape
    phi_n(xi) = cosh(l xi) - cos(l xi) - sigma_n (sinh(l xi) - sin(l xi)), l = lambda_n."""
    lam = cantilever_root(n)
    return (math.sinh(lam) - math.sin(lam)) / (math.cosh(lam) + math.cos(lam))


def bending_frequency_hz(n: int) -> float:
    """Euler-Bernoulli: f_n = lambda_n^2 / (2 pi) sqrt(E I / (rho A L^4)), I = a^4/12, A = a^2."""
    a = SECTION_SIDE_MM
    inertia, area = a ** 4 / 12.0, a * a
    lam = cantilever_root(n)
    return lam ** 2 / (2 * math.pi) * math.sqrt(YOUNGS_MODULUS_MPA * inertia
                                                 / (DENSITY_T_PER_MM3 * area * LENGTH_MM ** 4))


def bending_share(n: int) -> float:
    """The effective-mass fraction of bending mode n in its own direction, (2 sigma_n / lambda_n)^2
    (= (integral of phi_n)^2 / integral of phi_n^2 over 0..1; a ratio, density-free)."""
    return (2.0 * cantilever_sigma(n) / cantilever_root(n)) ** 2


def axial_frequency_hz(n: int) -> float:
    """Clamped-free bar: f_n = (2n - 1) / (4 L) sqrt(E / rho)."""
    return (2 * n - 1) / (4.0 * LENGTH_MM) * math.sqrt(YOUNGS_MODULUS_MPA / DENSITY_T_PER_MM3)


def axial_share(n: int) -> float:
    """The effective-mass fraction of axial mode n along the beam, 8 / ((2n - 1) pi)^2."""
    return 8.0 / ((2 * n - 1) * math.pi) ** 2


def torsion_frequency_hz(n: int) -> float:
    """Saint-Venant, clamped-free: f_n = (2n - 1) / (4 L) sqrt(G J / (rho Ip)), G = E / (2 (1 + nu)),
    J = TORSION_CONSTANT_FACTOR a^4, Ip = a^4 / 6 (approximate: reported only)."""
    a = SECTION_SIDE_MM
    shear = YOUNGS_MODULUS_MPA / (2.0 * (1.0 + POISSON_RATIO))
    j, polar = TORSION_CONSTANT_FACTOR * a ** 4, a ** 4 / 6.0
    return (2 * n - 1) / (4.0 * LENGTH_MM) * math.sqrt(shear * j / (DENSITY_T_PER_MM3 * polar))


def reference_values() -> dict[str, float]:
    """The reference of every row, from the constants above only."""
    return {"F1": bending_frequency_hz(1), "F2": bending_frequency_hz(2), "F3": axial_frequency_hz(1),
            "M1": bending_share(1), "M2": axial_share(1), "R1": torsion_frequency_hz(1),
            "R2": bending_frequency_hz(3), "R3": bending_frequency_hz(4), "R4": bending_share(2)}


# --------------------------------------------------------------------------- the naming rule
@dataclass
class ModeName:
    """The name of one mode from its shape (N1 to N6). family is BENDING, AXIAL, TORSION or UNNAMED;
    order None when unnamed; direction the main transverse direction of a bending mode (two numbers,
    along the two transverse axes), else None; why says why a mode is unnamed."""
    mode: int
    frequency_hz: float
    family: str
    order: int | None
    bending: float
    axial: float
    torsion: float
    fit: float
    direction: tuple[float, float] | None = None
    why: str = ""

    @property
    def label(self) -> str:
        return UNNAMED if self.family == UNNAMED else f"{self.family} {self.order}"


@dataclass
class Frame:
    """N1: the frame of the node set."""
    axis: int
    transverse: tuple[int, int]
    length: float
    x_held: float
    toward_free: float           # +1 when the free end lies at larger coordinates along `axis`
    centre: tuple[float, float]  # the section centre on the two transverse axes


def _extent_axis(coordinates: np.ndarray) -> tuple[int | None, np.ndarray, np.ndarray]:
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    extent = high - low
    order = np.argsort(extent)[::-1]
    if extent[order[0]] <= 0 or extent[order[1]] >= extent[order[0]] * (1.0 - TIE_REL):
        return None, low, high
    return int(order[0]), low, high


def held_end(coordinates, held_coordinates) -> float | None:
    """x_held (N1): the end of the long bounding-box axis of `coordinates` nearer the centroid of the
    held face's nodes. None when the long axis cannot be told or no held node is given."""
    coords = np.asarray(coordinates, dtype=float)
    held = np.asarray(held_coordinates, dtype=float).reshape(-1, 3)
    if len(coords) == 0 or len(held) == 0:
        return None
    axis, low, high = _extent_axis(coords)
    if axis is None:
        return None
    centroid = float(held[:, axis].mean())
    return float(low[axis]) if abs(centroid - low[axis]) <= abs(high[axis] - centroid) else float(high[axis])


def frame_of(coordinates: np.ndarray, x_held: float) -> tuple[Frame | None, str]:
    """N1, or (None, why)."""
    axis, low, high = _extent_axis(coordinates)
    if axis is None:
        return None, "the long axis of the node set cannot be told (two equal bounding-box extents)"
    transverse = tuple(i for i in range(3) if i != axis)
    centre = (0.5 * (low[transverse[0]] + high[transverse[0]]), 0.5 * (low[transverse[1]] + high[transverse[1]]))
    mid = 0.5 * (low[axis] + high[axis])
    return Frame(axis=axis, transverse=transverse, length=float(high[axis] - low[axis]), x_held=float(x_held),
                 toward_free=1.0 if mid >= x_held else -1.0, centre=(float(centre[0]), float(centre[1]))), ""


def _skew(r: np.ndarray) -> np.ndarray:
    """(n, 3, 3): skew(r) v = r x v."""
    out = np.zeros((len(r), 3, 3))
    out[:, 0, 1], out[:, 0, 2] = -r[:, 2], r[:, 1]
    out[:, 1, 0], out[:, 1, 2] = r[:, 2], -r[:, 0]
    out[:, 2, 0], out[:, 2, 1] = -r[:, 1], r[:, 0]
    return out


def slice_fits(coordinates: np.ndarray, frame: Frame, displacement: np.ndarray):
    """N2 and N3 for every mode at once. Returns (t (m, S, 3), theta (m, S, 3), residual (m,), norm (m,))
    or a text why the slices cannot be fitted (N2)."""
    m = displacement.shape[0]
    xi = np.abs(coordinates[:, frame.axis] - frame.x_held) / frame.length
    index = np.minimum(np.floor(SLICES * xi).astype(int), SLICES - 1)
    t = np.zeros((m, SLICES, 3))
    theta = np.zeros((m, SLICES, 3))
    residual = np.zeros(m)
    norm = np.zeros(m)
    for s in range(SLICES):
        members = np.nonzero(index == s)[0]
        points = coordinates[members]
        if len(members) < SLICE_MIN_NODES:
            return f"slice {s + 1} of {SLICES} holds {len(members)} nodes (needs at least {SLICE_MIN_NODES})"
        singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        if singular[0] <= 0 or singular[1] <= singular[0] * 1e-9:
            return f"the nodes of slice {s + 1} of {SLICES} lie on one line"
        centre = np.empty(3)
        centre[frame.axis] = frame.x_held + frame.toward_free * (s + 0.5) / SLICES * frame.length
        centre[frame.transverse[0]], centre[frame.transverse[1]] = frame.centre
        r = points - centre
        system = np.zeros((3 * len(members), 6))
        system[:, :3] = np.tile(np.eye(3), (len(members), 1))
        system[:, 3:] = (-_skew(r)).reshape(3 * len(members), 3)
        values = displacement[:, members, :].reshape(m, 3 * len(members)).T      # (3n, m)
        solution, *_ = np.linalg.lstsq(system, values, rcond=None)                 # (6, m)
        fitted = system @ solution
        residual += ((values - fitted) ** 2).sum(axis=0)
        norm += (values ** 2).sum(axis=0)
        t[:, s, :] = solution[:3].T
        theta[:, s, :] = solution[3:].T
    return t, theta, residual, norm


def _sign_changes(w: np.ndarray) -> int:
    big = np.abs(w).max()
    if big <= 0:
        return 0
    kept = w[np.abs(w) >= WEAK_SLICE_FRACTION * big]
    signs = np.sign(kept)
    return int(np.count_nonzero(signs[1:] != signs[:-1]))


def name_modes(coordinates, x_held: float, displacement, modes, frequencies) -> tuple[list[ModeName], str]:
    """N1 to N6 on arrays: coordinates (n, 3) of the nodes in the order of displacement's second axis,
    x_held, displacement (m, n, 3), the mode numbers and frequencies (m). Returns the names and, when
    the frame or the slices cannot be made (every mode then UNNAMED), the reason; else ""."""
    coords = np.asarray(coordinates, dtype=float)
    shapes = np.asarray(displacement, dtype=float)
    modes = [int(m) for m in modes]
    frequencies = [float(f) for f in frequencies]

    def all_unnamed(why: str) -> tuple[list[ModeName], str]:
        return [ModeName(mode, freq, UNNAMED, None, 0.0, 0.0, 0.0, 0.0, why=why)
                for mode, freq in zip(modes, frequencies)], why

    if shapes.ndim != 3 or shapes.shape[1] != len(coords) or shapes.shape[2] != 3 or shapes.shape[0] != len(modes):
        return all_unnamed("the mode shapes do not match the node set")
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
    names = []
    for i, (mode, freq) in enumerate(zip(modes, frequencies)):
        bend = float((t[i][:, tr] ** 2).sum())
        axial = float((t[i][:, frame.axis] ** 2).sum())
        twist = float(((rho_p * theta[i][:, frame.axis]) ** 2).sum())
        total = bend + axial + twist
        if norm[i] <= 0 or total <= 0:
            names.append(ModeName(mode, freq, UNNAMED, None, 0.0, 0.0, 0.0, 0.0, why="the mode shape is zero"))
            continue
        b, a, tau = bend / total, axial / total, twist / total
        q = float(1.0 - residual[i] / norm[i])
        direction = None
        if q >= NAME_THRESHOLD and b >= NAME_THRESHOLD:
            family = BENDING
            transverse_t = t[i][:, tr]                                   # (S, 2)
            _, vectors = np.linalg.eigh(transverse_t.T @ transverse_t)
            d = vectors[:, -1]
            direction = (float(d[0]), float(d[1]))
            w = transverse_t @ d
        elif q >= NAME_THRESHOLD and a >= NAME_THRESHOLD:
            family, w = AXIAL, t[i][:, frame.axis]
        elif q >= NAME_THRESHOLD and tau >= NAME_THRESHOLD:
            family, w = TORSION, theta[i][:, frame.axis]
        else:
            names.append(ModeName(mode, freq, UNNAMED, None, b, a, tau, q, why=(
                f"no family reaches {NAME_THRESHOLD:.2f} (bending {b:.3f}, axial {a:.3f}, torsion {tau:.3f}, "
                f"fit {q:.3f})")))
            continue
        names.append(ModeName(mode, freq, family, 1 + _sign_changes(w), b, a, tau, q, direction))
    return names, ""


# --------------------------------------------------------------------------- the verdict
@dataclass
class Row:
    """One row of the case: a gated row (F1-F3, M1, M2) or a reported one (R1-R4)."""
    id: str
    quantity: str
    modes: list[int]
    value: float
    reference: float
    deviation: float
    kind: str                     # "relative" (f / f_ref - 1) or "absolute" (value - reference)
    tolerance: float | None       # None for a reported row
    unit: str

    @property
    def gates(self) -> bool:
        return self.tolerance is not None

    @property
    def within(self) -> bool | None:
        return None if self.tolerance is None else abs(self.deviation) <= self.tolerance


@dataclass
class ModalCantileverResult:
    """Outcome of the case. `state` is "pass", "fail" or "inconclusive", explicit and separate from the
    narrative; `passed` is True only for "pass"; `reasons` say why a verdict is INCONCLUSIVE."""
    state: str
    names: list[ModeName]
    rows: list[Row]
    reasons: list[str]
    frame: dict[str, Any] = field(default_factory=dict)
    case: str = CASE

    @property
    def passed(self) -> bool:
        return self.state == PASS

    @property
    def status(self) -> str:
        return self.state.upper()

    def report(self) -> str:
        lines = ["MODAL VALIDATION (modal_cantilever: clamped beam 400 x 20 x 20 mm, modes named by their shape)",
                 "=" * 60,
                 f"Case               : {self.case}",
                 f"Overall status     : {self.status}"]
        lines += [f"Why inconclusive   : {reason}" for reason in self.reasons]
        gated = [r for r in self.rows if r.gates]
        reported = [r for r in self.rows if not r.gates]
        if gated:
            lines += ["", "Gated rows:"]
            lines += [self._row_line(r) for r in gated]
        if reported:
            lines += ["", "Reported only (not gated):"]
            lines += [self._row_line(r) for r in reported]
        lines += ["", "Modes, named from their shape (never from their place in the list):"]
        for name in self.names:
            text = (f"  mode {name.mode:>3}  {name.frequency_hz:>12.6g} Hz  {name.label:<12}"
                    f"  shares bending {name.bending:.3f} axial {name.axial:.3f} torsion {name.torsion:.3f},"
                    f" fit {name.fit:.3f}")
            if name.why:
                text += f"  ({name.why})"
            lines.append(text)
        lines += ["",
                  f"Reference: E {YOUNGS_MODULUS_MPA:g} MPa, nu {POISSON_RATIO:g}, density {DENSITY_T_PER_MM3:g} "
                  f"t/mm^3, L {LENGTH_MM:g} mm, a {SECTION_SIDE_MM:g} mm: the case's own constants, never the "
                  f"run's material or mesh.",
                  f"Naming threshold {NAME_THRESHOLD:.2f} and share gate {SHARE_GATE:.3f} are PROVISIONAL.",
                  "FAIL and INCONCLUSIVE both make the run untrusted (exit 2); the state word tells them apart."]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _row_line(r: Row) -> str:
        modes = ", ".join(str(m) for m in r.modes)
        if r.kind == "relative":
            dev = f"deviation {r.deviation:+.3%}"
            gate = "" if r.tolerance is None else f", gate +-{r.tolerance:.1%}"
        else:
            dev = f"deviation {r.deviation:+.4f}"
            gate = "" if r.tolerance is None else f", gate +-{r.tolerance:.3f}"
        verdict = "" if r.within is None else (": within" if r.within else ": OUTSIDE")
        unit = f" {r.unit}" if r.unit else ""
        return (f"  {r.id:<3} {r.quantity} (mode {modes}): {r.value:.6g}{unit}, reference "
                f"{r.reference:.6g}{unit}, {dev}{gate}{verdict}")

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings, booleans and nulls for results/validation_report.json."""
        return {
            "case": self.case,
            "status": self.status,
            "state": self.state,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "rows": [{"id": r.id, "quantity": r.quantity, "modes": list(r.modes), "value": float(r.value),
                      "reference": float(r.reference), "deviation": float(r.deviation),
                      "deviation_kind": r.kind,
                      "tolerance": None if r.tolerance is None else float(r.tolerance),
                      "gates": r.gates, "within_tolerance": r.within, "unit": r.unit} for r in self.rows],
            "modes": [{"mode": n.mode, "frequency_hz": n.frequency_hz, "family": n.family, "order": n.order,
                       "shares": {"bending": n.bending, "axial": n.axial, "torsion": n.torsion},
                       "fit": n.fit, "direction": None if n.direction is None else list(n.direction),
                       "why_unnamed": n.why or None} for n in self.names],
            "frame": dict(self.frame),
            "reference": {"youngs_modulus_mpa": YOUNGS_MODULUS_MPA, "poisson_ratio": POISSON_RATIO,
                          "density_t_per_mm3": DENSITY_T_PER_MM3, "length_mm": LENGTH_MM,
                          "section_side_mm": SECTION_SIDE_MM},
            "thresholds": {"min_modes": MIN_MODES, "name_threshold": NAME_THRESHOLD,
                           "frequency_gates": dict(FREQUENCY_GATES), "share_gate": SHARE_GATE,
                           "provisional": ["name_threshold", "share_gate"]},
        }


def _inconclusive(names: list[ModeName], reasons: list[str], frame: dict | None = None) -> ModalCantileverResult:
    return ModalCantileverResult(INCONCLUSIVE, names, [], reasons, frame or {})


def judge(coordinates, x_held: float, table: dict, displacement) -> ModalCantileverResult:
    """THE case, one pure function on arrays (CRITIC_PLAN C-2): coordinates (n, 3) of the nodes in the
    order of displacement's second axis, x_held (N1), the mode table as results/mode_table.json holds it
    (its "modes": mode, frequency_hz, share_of_total [6]), displacement (m, n, 3) in the order of the
    table's modes. Naming N1 to N7, then the verdict V1 to V3 (module docstring)."""
    entries = list(table["modes"])
    modes = [int(e["mode"]) for e in entries]
    frequencies = [float(e["frequency_hz"]) for e in entries]
    names, frame_why = name_modes(coordinates, x_held, displacement, modes, frequencies)
    coords = np.asarray(coordinates, dtype=float)
    frame, _ = frame_of(coords, x_held) if len(coords) else (None, "")
    frame_data = {} if frame is None else {
        "long_axis": AXES[frame.axis], "length_mm": frame.length, "x_held_mm": frame.x_held,
        "section_centre_mm": list(frame.centre), "transverse_axes": [AXES[i] for i in frame.transverse]}

    reasons: list[str] = []
    if len(entries) < MIN_MODES:
        reasons.append(f"only {len(entries)} modes were found; the case needs at least {MIN_MODES}")
    if frame_why:
        reasons.append(f"no mode can be named: {frame_why}")
    else:
        reasons += [f"mode {n.mode} could not be named: {n.why}" for n in names if n.family == UNNAMED]

    groups: dict[tuple[str, int], list[int]] = {}
    for i, n in enumerate(names):
        if n.family != UNNAMED:
            groups.setdefault((n.family, n.order), []).append(i)
    for (family, order), members in sorted(groups.items()):
        listed = ", ".join(str(names[i].mode) for i in members)
        if family == BENDING:
            if len(members) != 2:
                reasons.append(f"bending {order}: {len(members)} mode(s) ({listed}); a bending order needs "
                               f"exactly 2 (a pair across both transverse directions)")
            else:
                d1, d2 = (np.asarray(names[i].direction) for i in members)
                dot = abs(float(d1 @ d2))
                if dot > PAIR_DOT_LIMIT:
                    reasons.append(f"bending {order}: the two modes ({listed}) are not across both transverse "
                                   f"directions (|d1.d2| = {dot:.3f} > {PAIR_DOT_LIMIT})")
        elif len(members) != 1:
            reasons.append(f"{family} {order}: {len(members)} modes ({listed}); it needs exactly 1")
    for key, label in (((BENDING, 1), "bending pair 1"), ((BENDING, 2), "bending pair 2"), ((AXIAL, 1), "axial 1")):
        if key not in groups:
            reasons.append(f"{label} is missing (no mode was named {key[0]} {key[1]})")
    # A gap in the orders of a family (CRITIC_WORK C-1): every order from 1 up to the highest named
    # order must hold a group, else the solver did not return a mode lying below the highest one listed.
    for family in sorted({f for f, _ in groups}):
        highest = max(order for f, order in groups if f == family)
        for order in range(1, highest):
            if (family, order) not in groups:
                reasons.append(f"{family} {order} is missing below {family} {highest}: a mode below the "
                               f"highest listed was not returned")

    # The rows, where the group stands as N7 asks (also on an INCONCLUSIVE verdict, for information).
    ref = reference_values()
    frame_ok = frame is not None and not frame_why
    rows: list[Row] = []

    def good_group(key, size) -> list[int] | None:
        members = groups.get(key)
        if members is None or len(members) != size:
            return None
        if key[0] == BENDING:
            d1, d2 = (np.asarray(names[i].direction) for i in members)
            if abs(float(d1 @ d2)) > PAIR_DOT_LIMIT:
                return None
        return members

    def share(i: int, column: int) -> float | None:
        values = entries[i].get("share_of_total")
        if not isinstance(values, (list, tuple)) or len(values) <= column:
            return None
        value = values[column]
        return None if value is None or isinstance(value, bool) else float(value)

    def frequency_rows(row_id, quantity, members, reference, tolerance):
        for i in members:
            f = frequencies[i]
            rows.append(Row(row_id, quantity, [modes[i]], f, reference, f / reference - 1.0, "relative",
                            tolerance, "Hz"))

    def share_row(row_id, quantity, members, column, reference, tolerance):
        values = [share(i, column) for i in members]
        if any(v is None for v in values):
            if tolerance is not None:
                reasons.append(f"{row_id} {quantity}: the mode table holds no share for mode(s) "
                               f"{', '.join(str(modes[i]) for i in members)} in {AXES[column]} (null)")
            return
        total = float(sum(values))
        rows.append(Row(row_id, quantity, [modes[i] for i in members], total, reference, total - reference,
                        "absolute", tolerance, ""))

    if frame_ok:
        pair1, pair2 = good_group((BENDING, 1), 2), good_group((BENDING, 2), 2)
        axial1 = good_group((AXIAL, 1), 1)
        if pair1:
            frequency_rows("F1", "bending pair 1", pair1, ref["F1"], FREQUENCY_GATES["F1"])
        if pair2:
            frequency_rows("F2", "bending pair 2", pair2, ref["F2"], FREQUENCY_GATES["F2"])
        if axial1:
            frequency_rows("F3", "axial 1", axial1, ref["F3"], FREQUENCY_GATES["F3"])
        if pair1:
            for column in frame.transverse:
                share_row("M1", f"share of bending pair 1 in {AXES[column]}", pair1, column, ref["M1"], SHARE_GATE)
        if axial1:
            share_row("M2", f"share of axial 1 in {AXES[frame.axis]}", axial1, frame.axis, ref["M2"], SHARE_GATE)
        torsion1 = good_group((TORSION, 1), 1)
        if torsion1:
            frequency_rows("R1", "torsion 1 (Saint-Venant)", torsion1, ref["R1"], None)
        pair3, pair4 = good_group((BENDING, 3), 2), good_group((BENDING, 4), 2)
        if pair3:
            frequency_rows("R2", "bending pair 3 (Euler-Bernoulli)", pair3, ref["R2"], None)
        if pair4:
            frequency_rows("R3", "bending pair 4 (Euler-Bernoulli)", pair4, ref["R3"], None)
        if pair2:
            for column in frame.transverse:
                share_row("R4", f"share of bending pair 2 in {AXES[column]}", pair2, column, ref["R4"], None)

    if reasons:
        return ModalCantileverResult(INCONCLUSIVE, names, rows, reasons, frame_data)
    state = PASS if all(r.within for r in rows if r.gates) else FAIL
    return ModalCantileverResult(state, names, rows, [], frame_data)


# --------------------------------------------------------------------------- the files of a run
def validate_modal_cantilever(*, table_path, shapes_path, node_ids, coordinates,
                              held_node_ids) -> ModalCantileverResult:
    """The case on the files of a run: results/mode_table.json (table_path), results/mode_shapes.npz
    (shapes_path, read with allow_pickle=False) and the mesh the run solved: node_ids (n) with their
    coordinates (n, 3), and the node ids of the held face's tag. A mismatch of the files with each
    other or with the mesh is INCONCLUSIVE with its reason (never a guess); a file that cannot be read
    raises (the run then ends as an error)."""
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    with np.load(Path(shapes_path), allow_pickle=False) as stored:
        shape_modes = [int(m) for m in stored["modes"]]
        shape_ids = np.asarray(stored["node_ids"], dtype=np.int64)
        displacement = np.asarray(stored["displacement"], dtype=float)
    table_modes = [int(e["mode"]) for e in table["modes"]]
    empty = [ModeName(int(e["mode"]), float(e["frequency_hz"]), UNNAMED, None, 0.0, 0.0, 0.0, 0.0,
                      why="not named") for e in table["modes"]]
    if shape_modes != table_modes:
        return _inconclusive(empty, [f"the mode shapes hold modes {shape_modes}, the mode table {table_modes}"])
    ids = np.asarray(node_ids, dtype=np.int64)
    coords = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    row_of = {int(n): j for j, n in enumerate(ids)}
    missing = [int(n) for n in shape_ids if int(n) not in row_of]
    if missing:
        return _inconclusive(empty, [f"{NODES_NOT_IN_MESH_LINE} ({len(missing)} of {len(shape_ids)}, "
                                     f"first {missing[:5]})"])
    held = [row_of[int(n)] for n in held_node_ids if int(n) in row_of]
    if not held:
        return _inconclusive(empty, ["the held face's tag holds no node of the mesh"])
    shape_coords = coords[[row_of[int(n)] for n in shape_ids]]
    x_held = held_end(shape_coords, coords[held])
    if x_held is None:
        return _inconclusive(empty, ["the long axis of the node set cannot be told (two equal bounding-box "
                                     "extents), so the held end is not known"])
    return judge(shape_coords, x_held, table, displacement)
