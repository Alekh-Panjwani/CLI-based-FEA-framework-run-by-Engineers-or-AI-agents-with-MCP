"""
Validator "cantilever_plastic_large_deflection" (plastic-cantilever-gate-and-tolerances
loop, round 1; the clauses, the PASS rule, the estimator and the stations are FIXED by
the Tester's PREREG_1.txt and its amendment, and are not changed to obtain a pass).

WHAT IT CHECKS. A cantilever with a linear-hardening plastic section under a transverse DEAD
tip load, solved with plasticity AND large deflection (nlgeom, the fixed 20-increment
schedule of D12.2), against the first-principles reference of plastic_ld_reference.py,
BEYOND a gating station x1 = 20 mm only (the reference is started from the FE-measured
pose at x1, so the clamp layer is excluded by construction). Its scope sentence, printed in
every report:

    beyond x1 = 20 mm only; tet meshes only; whole-tip and clamp-layer behaviour not checked;
    PROVISIONAL (one platform, one geometry)

CLAUSES (all are computed and printed on every run, also when the verdict is INCONCLUSIVE)

    C0   preconditions (element type tet; control, twin, slab, mesh, material, schedule, yielded)
    C1   lever-arm identity of the dead load: | |M0|/|sum RF_y| - x_tip | / x_tip <= tol_C1,
         tol_C1 = (1/3)(L - x_tip_ref)/x_tip_ref computed at run time. A miss on valid data is a FAIL.
    C1F  force sum: | |sum RF_y| - F_cfg | / F_cfg <= 1e-4 (an ASSUMED floor, D12's force constant)
    C2   beyond-station pose against the reference: dy and sin(theta) (discriminating)
    C3   within-pair nlgeom effect against the same ratio of the reference (discriminating)
    C4   elastic control against beam theory with shear (non-discriminating, measurement chain)

VERDICT ORDER (fixed): (a) any precondition failed or any needed datum missing/unusable/non-finite
-> INCONCLUSIVE; (b) else any gated clause with a computed miss on valid data -> FAIL; (c) else any
clause not gateable (tolerance UNSET, tolerance above its discrimination ceiling or cap, tolerance
too small to resolve) -> INCONCLUSIVE, NEVER PASS; (d) else PASS. A PASS therefore needs C0, C1, C1F,
C2, C3 and C4 all gated and met.

TOLERANCES. The four calibrated tolerances are set PROVISIONAL in core/pipeline_config.py
(VALIDATION_PLASTIC_LD_*, PREREG_2 section 4). An unset tolerance (None) is an explicit not-gateable
check, never a comparison with NaN: no code path here has the form not (err > tol). Every error value is
printed whether or not its tolerance is set. PROVISIONAL.

SIGNS. "Positive" is the direction of the load (the sign of the configured force along y).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from postprocessing import plastic_ld_reference as ref

log = get_logger(__name__)

CASE = "cantilever_plastic_large_deflection"
# validation_report.json field (PREREG_2 amendment A1.2): the rotation observable of clause C3.e_Rs
C3_ROTATION_OBSERVABLE = "theta"
# label of the one number that still uses the PREREG_1 twin d(sin) (reported, never an error line)
DEFECTIVE_LABEL = "defective for a linear twin, reported only"
ROLES = ("plastic_nlgeom", "control")
TET_TYPES = ("C3D10",)

SCOPE_SENTENCE = ("beyond x1 = 20 mm only; tet meshes only; whole-tip and clamp-layer behaviour "
                  "not checked; PROVISIONAL (one platform, one geometry)")
# PREREG_2 amendment A3.2 wording. The tolerance values are those of PREREG_2 section 4 (a test keeps
# this text and the constants in step).
PASS_SENTENCE = ("PASS = consistency within 0.6 / 0.4 / 0.6 / 0.3 (dy percent / d(sin) percent / R and "
                 "Rs percentage points / C4 percent; assumed floors for three of four), not accuracy. "
                 "Verified out of sample on one held-out mesh at the development load (V1, mesh only), "
                 "one partly seen load at a development mesh (V2, load only) and both together (V3, mesh "
                 "and load); 400 N is a seen load; on the calibration cells this is consistency only. "
                 "Scope: beyond-station quantities (x1 = 20 mm) only, not the clamp layer or the "
                 "whole-tip deflection. PROVISIONAL: macOS arm64, one platform, one geometry, tet "
                 "meshes; discrimination rests on the pre-registered break tests")
CONTROL_PASS_SENTENCE = ("PASS of the elastic control shows the measurement chain (estimator, clamp, "
                         "coupling) against beam theory with shear; it says nothing about plasticity "
                         "or large deflection. PROVISIONAL")
STALENESS_LIMIT = ("Residual limit: a current solved .inp does not prove that the saved displacement "
                   "results of the twin or the control were produced from it.")

TOLERANCE_NAMES = {
    "dy": "VALIDATION_PLASTIC_LD_DY_REL_TOL",
    "ds": "VALIDATION_PLASTIC_LD_DSIN_REL_TOL",
    "R": "VALIDATION_PLASTIC_LD_R_PP_TOL",
    "C4": "VALIDATION_PLASTIC_LD_C4_REL_TOL",
}

# the reported (never gated) stations of the plateau study
SENSITIVITY_STATIONS = (30.0, 40.0, 60.0)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #

@dataclass
class Check:
    """One named clause or precondition. status: met, missed, not_gateable, inconclusive."""
    name: str
    kind: str            # "precondition" or "gated"
    status: str
    detail: str = ""
    error: float | None = None
    tolerance: float | None = None
    ceiling: float | None = None


def _json_safe(value: Any) -> Any:
    """Plain JSON: numpy scalars to Python, NaN and infinity to None (the file is parsed with
    allow_nan off by the Tester)."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _fmt(v: float | None, spec: str = ".6g") -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "n/a"
    return format(v, spec)


def _pct(v: float | None) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{100.0 * v:+.4f} %"


@dataclass
class PlasticLargeDeflectionResult:
    """Outcome of the plasticity + nlgeom cantilever validation. `state` is "pass", "fail" or
    "inconclusive"; INCONCLUSIVE never counts as passed."""

    case: str
    role: str
    state: str
    passed: bool
    reason: str = ""
    checks: list[Check] = field(default_factory=list)
    numbers: dict[str, Any] = field(default_factory=dict)
    tolerances: dict[str, float | None] = field(default_factory=dict)
    tolerance_problems: dict[str, str] = field(default_factory=dict)
    ceilings: dict[str, Any] = field(default_factory=dict)
    sizes: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    no_numbers: bool = False

    # ------------------------------------------------------------------ text
    def report(self) -> str:
        label = {"pass": "PASS", "fail": "FAIL", "inconclusive": "INCONCLUSIVE"}[self.state]
        lines = [
            "CANTILEVER PLASTICITY + LARGE DEFLECTION VALIDATION (dead tip load)",
            "=" * 70,
            f"Case               : {self.case}",
            f"Role               : {self.role}",
            f"Scope              : {SCOPE_SENTENCE}",
            "",
            f"Result             : {label}",
        ]
        if self.reason:
            lines.append(f"Reason             : {self.reason}")
        if self.no_numbers:
            lines.append("No numbers are given: this run is outside what the validator measures.")
            return "\n".join(lines) + "\n"

        n = self.numbers
        lines += ["", "Run and reference", "-" * 70,
                  f"Element type       : {n.get('element_type', 'n/a')}   "
                  f"mesh element size {_fmt(n.get('element_size_mm'))} mm   "
                  f"slab half-width {_fmt(n.get('slab_half_width_mm'))} mm",
                  f"Configured force   : {_fmt(n.get('force_cfg_n'))} N (signed, along y)   "
                  f"length {_fmt(n.get('length_mm'))} mm   station x1 {_fmt(n.get('station_mm'))} mm",
                  f"Slab nodes         : {n.get('n_slab_nodes', 'n/a')}   end-face nodes "
                  f"{n.get('n_face_nodes', 'n/a')}",
                  f"Reference          : small-strain plane-section law, dead load, M-parametrised "
                  f"large-deflection integration, {ref.N_STEPS_GATE} RK4 steps; Timoshenko shear "
                  f"term included",
                  ""]
        lines += ["Clauses (an error is printed whether or not its tolerance is set)", "-" * 70]
        for c in self.checks:
            tol = "UNSET" if c.tolerance is None else f"{100.0 * c.tolerance:.4f} %"
            ceil = "" if c.ceiling is None else f"   ceiling {100.0 * c.ceiling:.4f} %"
            err = "n/a" if c.error is None else f"{100.0 * c.error:+.4f} %"
            if c.kind == "gated" and c.name.startswith(("C2", "C3", "C4")):
                lines.append(f"  {c.name:<22} error {err:>14}   tolerance {tol:>10}{ceil}   -> {c.status}")
            elif c.kind == "gated":
                lines.append(f"  {c.name:<22} error {err:>14}   tolerance {tol:>10}   -> {c.status}")
            else:
                lines.append(f"  {c.name:<22} {c.status}")
            if c.detail:
                lines.append(f"      {c.detail}")
        if self.tolerance_problems:
            lines.append("")
            for problem in self.tolerance_problems.values():
                lines.append(f"  {problem}")
        if self.ceilings:
            c = self.ceilings
            lines += ["", "Discrimination ceilings at this load (computed now from the reference; a gated "
                          "tolerance must not exceed them)",
                      f"  dy {_pct(c.get('dy'))}   d(sin) {_pct(c.get('d_sin'))}   R (percentage points) "
                      f"{_pct(c.get('R'))}   limited by {c.get('limiting_dy', 'n/a')} / "
                      f"{c.get('limiting_d_sin', 'n/a')}"]
        lines += ["", "Reported, not gated", "-" * 70]
        for key, text in self.reported_lines():
            lines.append(f"  {key:<34} {text}")
        lines += ["", "PROVISIONAL: every tolerance of this case is calibrated from observed errors "
                      "(one platform macOS arm64, CalculiX 2.23, one geometry); k = 3 is a "
                      "convention, not a statistical bound. An unset tolerance gives NO VERDICT.",
                  STALENESS_LIMIT]
        if self.state == "pass":
            lines += ["", PASS_SENTENCE if self.role == "plastic_nlgeom" else CONTROL_PASS_SENTENCE]
        for note in self.notes:
            lines.append(note)
        return "\n".join(lines) + "\n"

    def reported_lines(self) -> list[tuple[str, str]]:
        n = self.numbers
        out: list[tuple[str, str]] = []
        for key, label in (("dy_fe_nl_mm", "dy FE (nl) beyond x1, mm"), ("dy_ref_nl_mm", "dy reference (nl), mm"),
                           ("dsin_fe_nl", "d(sin) FE (nl)"), ("dsin_ref_nl", "d(sin) reference (nl)"),
                           ("dy_fe_lin_mm", "dy FE (lin twin), mm"), ("dy_ref_lin_mm", "dy reference (lin), mm"),
                           ("twin_e_dy", "twin's own e_dy vs the linear reference"),
                           ("theta1_fe_lin", "theta1 FE (lin twin; the eta coefficient IS theta), rad"),
                           ("dtheta_fe_lin", "d(theta) FE (lin twin), rad"), ("dtheta_ref_lin", "d(theta) reference (lin), rad"),
                           ("twin_e_dtheta", "twin's own e_dtheta"),
                           ("dtheta_fe_nl", "d(theta) FE (nl), rad"), ("dtheta_ref_nl", "d(theta) reference (nl), rad"),
                           ("nl_e_dtheta", "nl run's own e_dtheta"),
                           ("plastic_zone_length_ref_mm", "plastic zone length (reference), mm"),
                           ("R_fe", "R FE (nl/lin - 1)"), ("R_ref", "R reference"),
                           ("Rs_fe", "R(theta) FE"), ("Rs_ref", "R(theta) reference"),
                           ("e_Rs_sin_defective", f"PREREG_1 d(sin) R-difference: {DEFECTIVE_LABEL}"),
                           ("D_fe_control_mm", "control D_FE, mm"), ("D_ref_control_mm", "control D beam+shear, mm"),
                           ("M0_nmm", "clamp moment M0, N mm"), ("sum_rf_y_n", "sum RF_y, N"),
                           ("x_tip_fit_mm", "x_tip from the tip fit, mm"), ("x_tip_ref_mm", "x_tip reference, mm"),
                           ("tol_c1", "tol_C1 (1/3 of lever-arm effect)"),
                           ("moment_station_ref_nmm", "reference moment at x1, N mm (yield 1.2 My = "
                                                      f"{_fmt(n.get('yield_moment_threshold_nmm'))})"),
                           ("theta_atan2_station", "theta at x1 by atan2, rad"),
                           ("theta_atan2_tip", "theta at the tip by atan2, rad"),
                           ("whole_tip_y_error", "whole-tip y vs from-clamp reference"),
                           ("whole_tip_sin_error", "whole-tip sin(theta) vs from-clamp reference"),
                           ("shortening_mm", "shortening L - x_tip, mm"),
                           ("max_peeq", "max PEEQ"), ("max_mises_mpa", "max von Mises, MPa")):
            if key in n and n[key] is not None:
                v = n[key]
                if key in ("whole_tip_y_error", "whole_tip_sin_error", "R_fe", "R_ref", "Rs_fe", "Rs_ref",
                           "twin_e_dy", "twin_e_dtheta", "nl_e_dtheta", "e_Rs_sin_defective"):
                    out.append((label, _pct(v)))
                else:
                    out.append((label, _fmt(v)))
        for st in n.get("stations", []):
            out.append((f"station {st['station_mm']:g} mm (sensitivity)",
                        f"e_dy {_pct(st.get('e_dy'))}   e_dsin {_pct(st.get('e_ds'))}   n={st.get('n')}"))
        for name, v in n.get("variants", {}).items():
            out.append((f"reference variant {name}",
                        f"dy_ref {_fmt(v.get('dy_ref_mm'))} mm   e_dy {_pct(v.get('e_dy'))}   "
                        f"e_dsin {_pct(v.get('e_ds'))}"))
        return out

    # ------------------------------------------------------------------ data
    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json. Unset tolerances
        and non-finite numbers are written as null, never as NaN."""
        return _json_safe({
            "case": self.case,
            "role": self.role,
            "state": self.state,
            "passed": bool(self.passed),
            "reason": self.reason,
            "scope": SCOPE_SENTENCE,
            "provisional": True,
            # PREREG_2 amendment A1.2: Rs_fe / Rs_ref / e_Rs of this report are d(theta) ratios. A report without
            # this field (round 1) holds d(sin) ratios under the same key names and is superseded.
            **({"c3_rotation_observable": C3_ROTATION_OBSERVABLE} if self.role == "plastic_nlgeom" else {}),
            "checks": [{"name": c.name, "kind": c.kind, "status": c.status, "detail": c.detail,
                        "error": c.error, "tolerance": c.tolerance, "ceiling": c.ceiling}
                       for c in self.checks],
            "tolerances": self.tolerances,
            "tolerance_problems": self.tolerance_problems,
            "ceilings": self.ceilings,
            "reference_sizes": self.sizes,
            "numbers": self.numbers,
            "notes": self.notes,
        })


# --------------------------------------------------------------------------- #
# Tolerances: explicit unset check, never a comparison with NaN
# --------------------------------------------------------------------------- #

def _tolerance_problem(key: str, value: Any) -> str | None:
    """None when the tolerance is usable, else the reason. Runs BEFORE any comparison."""
    name = TOLERANCE_NAMES[key]
    if value is None:
        return f"tolerance {name} UNSET - NO VERDICT"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"tolerance {name} is not a number - NO VERDICT"
    if not math.isfinite(float(value)):
        return f"tolerance {name} is not finite - NO VERDICT"
    if not float(value) > 0.0:
        return f"tolerance {name} is not positive - NO VERDICT"
    if key == "C4" and float(value) > cfg.VALIDATION_PLASTIC_LD_C4_CAP:
        return (f"tolerance {name} {float(value):.4g} is above its cap "
                f"{cfg.VALIDATION_PLASTIC_LD_C4_CAP:.4g} - NO VERDICT")
    return None


def _resolve_tolerances(overrides: dict[str, Any] | None) -> tuple[dict[str, float | None], dict[str, str]]:
    values = {
        "dy": cfg.VALIDATION_PLASTIC_LD_DY_REL_TOL,
        "ds": cfg.VALIDATION_PLASTIC_LD_DSIN_REL_TOL,
        "R": cfg.VALIDATION_PLASTIC_LD_R_PP_TOL,
        "C4": cfg.VALIDATION_PLASTIC_LD_C4_REL_TOL,
    }
    if overrides:
        for key, v in overrides.items():
            if key not in values:
                raise PipelineError(f"Unknown tolerance key {key!r}; known: {', '.join(values)}.")
            values[key] = v
    problems: dict[str, str] = {}
    usable: dict[str, float | None] = {}
    for key, v in values.items():
        problem = _tolerance_problem(key, v)
        if problem:
            problems[key] = problem
            usable[key] = None
        else:
            usable[key] = float(v)
    return usable, problems


def _classify(name: str, error: float | None, tol: float | None, tol_problem: str | None,
              ceiling: float | None, kind: str = "gated") -> Check:
    """One gated quantity: inconclusive on a missing or non-finite error; not gateable when the
    tolerance is unset/invalid or above its ceiling or the ceiling is unavailable; otherwise met or
    missed. The comparison is only made on two finite numbers."""
    if error is None or not math.isfinite(error):
        return Check(name, kind, "inconclusive", "error not available or not finite", None, tol, ceiling)
    if tol is None:
        return Check(name, kind, "not_gateable", tol_problem or "tolerance unset", error, None, ceiling)
    if ceiling is not None:
        if not math.isfinite(ceiling):
            return Check(name, kind, "not_gateable", "discrimination ceiling not finite", error, tol, ceiling)
        if tol > ceiling:
            return Check(name, kind, "not_gateable",
                         f"tolerance {100 * tol:.4f} % is above the discrimination ceiling "
                         f"{100 * ceiling:.4f} % at this load: the clause cannot tell a wrong "
                         f"solution from a right one here", error, tol, ceiling)
    if abs(error) <= tol:
        return Check(name, kind, "met", "", error, tol, ceiling)
    return Check(name, kind, "missed", "", error, tol, ceiling)


def _verdict(checks: list[Check]) -> tuple[str, str]:
    """The fixed order of PREREG 2.5: (a) inconclusive data, (b) a gated miss on valid data -> FAIL,
    (c) a clause not gateable -> INCONCLUSIVE, (d) PASS."""
    inc = [c for c in checks if c.status == "inconclusive"]
    if inc:
        return "inconclusive", "; ".join(f"{c.name}: {c.detail}" for c in inc)
    missed = [c for c in checks if c.status == "missed"]
    if missed:
        return "fail", "; ".join(
            f"{c.name} error {100 * (c.error or 0.0):+.4f} % beyond tolerance {100 * (c.tolerance or 0.0):.4f} %"
            for c in missed)
    not_gateable = [c for c in checks if c.status == "not_gateable"]
    if not_gateable:
        return "inconclusive", "NO VERDICT, not gateable: " + "; ".join(
            f"{c.name}: {c.detail}" for c in not_gateable)
    return "pass", ""


# --------------------------------------------------------------------------- #
# Reading the solved input file
# --------------------------------------------------------------------------- #

def read_inp_facts(inp_path: Path) -> dict[str, Any]:
    """What the validator needs from a solved CalculiX input file: element types, node and element
    counts, whether the step carries NLGEOM, the *PLASTIC rows, the *STATIC data line."""
    facts: dict[str, Any] = {"element_types": set(), "n_nodes": 0, "n_elements": 0, "nlgeom": False,
                             "plastic_rows": [], "static_row": None, "n_steps": 0}
    keyword = ""
    with open(inp_path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                upper = line.upper()
                keyword = upper.split(",")[0].strip()
                if keyword == "*ELEMENT":
                    match = re.search(r"TYPE\s*=\s*([A-Z0-9]+)", upper)
                    if match:
                        facts["element_types"].add(match.group(1))
                elif keyword == "*STEP":
                    facts["n_steps"] += 1
                    match = re.search(r"NLGEOM(?:\s*=\s*([A-Z]+))?", upper)
                    if match and (match.group(1) or "YES") != "NO":
                        facts["nlgeom"] = True
                continue
            if keyword == "*NODE":
                facts["n_nodes"] += 1
            elif keyword == "*ELEMENT":
                facts["n_elements"] += 1
            elif keyword == "*PLASTIC":
                try:
                    facts["plastic_rows"].append(tuple(float(v) for v in line.split(",") if v.strip()))
                except ValueError:
                    pass
            elif keyword == "*STATIC" and facts["static_row"] is None:
                try:
                    facts["static_row"] = tuple(float(v) for v in line.split(",") if v.strip())
                except ValueError:
                    pass
    return facts


def _inp_facts_of_run(run_dir: Path | None) -> tuple[dict[str, Any] | None, str]:
    """Facts of the single solved .inp of a run, or (None, why not)."""
    if run_dir is None:
        return None, "no run folder given"
    results = run_layout.results_dir(Path(run_dir))
    files = run_layout.inp_files(results)
    if len(files) != 1:
        return None, f"expected exactly one solved .inp in {run_layout.raw_dir(Path(run_dir))}, found {len(files)}"
    try:
        return read_inp_facts(files[0]), ""
    except OSError as exc:
        return None, f"the solved .inp could not be read ({exc})"


# --------------------------------------------------------------------------- #
# FE estimators (PREREG 2.3, fixed)
# --------------------------------------------------------------------------- #

def _rows(parsed: dict[str, Any], node_ids: list[int]) -> np.ndarray:
    index_of = {int(n): i for i, n in enumerate(parsed["node_ids"])}
    return np.array([index_of[int(n)] for n in node_ids if int(n) in index_of], dtype=int)


def section_centre(parsed: dict[str, Any], face_ids: list[int]) -> tuple[float, float]:
    """Section centre (Y, Z) from the end-face node extent (reference coordinates)."""
    rows = _rows(parsed, face_ids)
    if rows.size == 0:
        raise PipelineError("The end-face node set has no node in the results.")
    xyz = parsed["coordinates"][rows]
    return (0.5 * (xyz[:, 1].min() + xyz[:, 1].max()), 0.5 * (xyz[:, 2].min() + xyz[:, 2].max()))


def fit_station_pose(parsed: dict[str, Any], x1: float, half_width: float, yc: float, zc: float,
                     load_sign: float) -> dict[str, float]:
    """Least squares over the slab nodes |X - x1| <= half_width of u_x and u_y separately on
    (1, X - x1, eta, zeta, (X - x1) eta), eta = Y - yc, zeta = Z - zc. Returns the intercept
    displacements (axis point), sin(theta) = coefficient of eta in u_x (sign by the load
    direction), cos(theta) - 1 = coefficient of eta in u_y, and the node count."""
    xyz = parsed["coordinates"]
    disp = parsed["displacement"]
    mask = np.abs(xyz[:, 0] - x1) <= half_width
    n = int(np.count_nonzero(mask))
    if n < 5:
        raise PipelineError(f"Only {n} nodes fall in the slab |X-{x1:g}|<={half_width:g}; the fit needs 5.")
    if not (np.all(np.isfinite(xyz[mask])) and np.all(np.isfinite(disp[mask]))):
        raise PipelineError(f"The slab at x1 = {x1:g} holds a non-finite coordinate or displacement.")
    dx = xyz[mask, 0] - x1
    eta = xyz[mask, 1] - yc
    zeta = xyz[mask, 2] - zc
    design = np.column_stack([np.ones(n), dx, eta, zeta, dx * eta])
    cx, _, rank, _ = np.linalg.lstsq(design, disp[mask, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(design, disp[mask, 1], rcond=None)
    if rank < 5:
        raise PipelineError(f"The slab fit at x1 = {x1:g} is rank deficient (rank {rank} of 5).")
    return {"n": n, "ux0": float(cx[0]), "uy0": float(cy[0]),
            "sin_theta": float(-load_sign * cx[2]), "cos_minus_1": float(cy[2])}


def fit_face_pose(parsed: dict[str, Any], face_ids: list[int], yc: float, zc: float,
                  load_sign: float) -> dict[str, float]:
    """The same fit on the end-face nodes, basis (1, eta, zeta). x_tip = face X + intercept of u_x."""
    rows = _rows(parsed, face_ids)
    n = int(rows.size)
    if n < 3:
        raise PipelineError(f"Only {n} end-face nodes are in the results; the fit needs 3.")
    xyz = parsed["coordinates"][rows]
    disp = parsed["displacement"][rows]
    if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(disp))):
        raise PipelineError("The end face holds a non-finite coordinate or displacement.")
    design = np.column_stack([np.ones(n), xyz[:, 1] - yc, xyz[:, 2] - zc])
    cx, _, rank, _ = np.linalg.lstsq(design, disp[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(design, disp[:, 1], rcond=None)
    if rank < 3:
        raise PipelineError("The end-face fit is rank deficient.")
    return {"n": n, "x_face": float(np.mean(xyz[:, 0])), "ux0": float(cx[0]), "uy0": float(cy[0]),
            "sin_theta": float(-load_sign * cx[1]), "cos_minus_1": float(cy[1])}


def reaction_summary(parsed: dict[str, Any], node_sets: dict[str, list[int]], clamp_target: str,
                     dofs: list[int]) -> dict[str, Any] | None:
    """Masked reaction forces over the clamp node set (only the held components count, the rule of
    equilibrium.py): the force sum (3) and the z moment about the origin. None when the data are
    missing or the node set is empty."""
    if "nodal_force" not in parsed or "coordinates" not in parsed:
        return None
    rows = _rows(parsed, node_sets.get(clamp_target, []))
    if rows.size == 0:
        return None
    forces = np.zeros((rows.size, 3))
    for dof in dofs:
        forces[:, dof - 1] = parsed["nodal_force"][rows, dof - 1]
    xyz = parsed["coordinates"][rows]
    moment_z = float(np.sum(xyz[:, 0] * forces[:, 1] - xyz[:, 1] * forces[:, 0]))
    return {"sum": forces.sum(axis=0), "moment_z": moment_z, "n": int(rows.size)}


# --------------------------------------------------------------------------- #
# The validator
# --------------------------------------------------------------------------- #

def _station_pose_numbers(parsed, x1, half_width, yc, zc, load_sign, face_ids):
    st = fit_station_pose(parsed, x1, half_width, yc, zc, load_sign)
    tip = fit_face_pose(parsed, face_ids, yc, zc, load_sign)
    return st, tip, load_sign * (tip["uy0"] - st["uy0"]), tip["sin_theta"] - st["sin_theta"]


def _safe_ratio_error(measured: float, reference: float) -> float | None:
    if not (math.isfinite(measured) and math.isfinite(reference)) or reference == 0.0:
        return None
    return measured / reference - 1.0


def validate_cantilever_plastic_large_deflection(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    project_dir: Path | None = None,
    run_dir: Path | None = None,
    tolerances: dict[str, Any] | None = None,
) -> PlasticLargeDeflectionResult:
    """
    Validate a plasticity + nlgeom cantilever run (role "plastic_nlgeom") or the elastic control
    (role "control") of the same benchmark.

    analytical_spec carries (VALIDATION block, written by the user): "role", "target" (end face),
    "clamp_target", "direction" (1), "force" (signed, checked against LOADS by run.py),
    "length", "width", "height", "station" (must be 20), "slab_half_width", and for the nlgeom
    role "control_run" and "twin_run" (folder names in the same project).

    Injected by run.py from the run's own files, never from the VALIDATION block: "nlgeom",
    "plasticity", "force_n" (the y-sum of this run's LOADS on the target), "clamp_dofs", and for the
    nlgeom role "twin_config" and "control_config", each a dict {"force_n", "material",
    "plasticity", "nlgeom"} read from THAT run's run_config.py, or None when that file is missing
    (a missing sibling gives INCONCLUSIVE, never PASS).

    `tolerances` (keys dy, ds, R, C4) overrides the pipeline_config constants; used by tests and by
    the Tester's calibration scripts. A value of None is the unset state.
    """
    role = str(analytical_spec.get("role", "")).lower()
    if role not in ROLES:
        raise PipelineError(
            f"Validation case '{CASE}' needs analytical_spec['role'] to be one of "
            f"{', '.join(ROLES)}; got {role!r}. (The geometrically linear twin carries no "
            f"VALIDATION block of this case: it is read by the nlgeom run.)")
    if not material_loader.has_plasticity(material):
        raise PipelineError(f"Validation case '{CASE}' needs a material with a plasticity curve.")
    for key in ("target", "clamp_target", "length", "width", "height", "station", "slab_half_width"):
        if key not in analytical_spec:
            raise PipelineError(f"Validation case '{CASE}' needs analytical_spec['{key}'].")
    if int(analytical_spec.get("direction", 1)) != 1:
        raise PipelineError(f"Validation case '{CASE}' supports a load along y (direction 1) only.")

    target = str(analytical_spec["target"]).upper()
    clamp_target = str(analytical_spec["clamp_target"]).upper()
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    x1 = float(analytical_spec["station"])
    half_width = float(analytical_spec["slab_half_width"])
    if min(length, width, height) <= 0.0:
        raise PipelineError(f"Validation case '{CASE}' needs a positive length, width and height.")

    tol, tol_problems = _resolve_tolerances(tolerances)
    result = PlasticLargeDeflectionResult(case=CASE, role=role, state="inconclusive", passed=False)
    result.tolerances = {TOLERANCE_NAMES[k]: v for k, v in tol.items()}
    result.tolerance_problems = {k: p for k, p in tol_problems.items()}
    checks = result.checks
    numbers = result.numbers
    pre = {"ok": True}

    def precondition(name: str, ok: bool, detail: str) -> bool:
        checks.append(Check(name, "precondition", "met" if ok else "inconclusive",
                            "" if ok else detail))
        if not ok:
            pre["ok"] = False
        return ok

    def finish() -> PlasticLargeDeflectionResult:
        state, reason = _verdict(checks)
        result.state, result.reason = state, reason
        result.passed = state == "pass"
        log.info("Validation (%s, role %s): %s%s", CASE, role, state.upper(),
                 f" - {reason}" if reason else "")
        return result

    # ---- C0: the element type comes from the solved input file; hex is not measured -----
    this_facts, why = _inp_facts_of_run(run_dir)
    if this_facts is None:
        result.reason = f"The solved input file of this run is not readable: {why}."
        checks.append(Check("C0.element_type", "precondition", "inconclusive", result.reason))
        result.no_numbers = True
        return result
    types = sorted(this_facts["element_types"])
    if not types or any(t not in TET_TYPES for t in types):
        result.reason = (f"Not measured for this element type ({', '.join(types) or 'none found'}): this "
                         f"validator is measured on second-order tetrahedral meshes (C3D10) only (rulebook 5.9; "
                         f"the hexahedral case is out of scope).")
        checks.append(Check("C0.element_type", "precondition", "inconclusive", result.reason))
        result.no_numbers = True
        return result
    checks.append(Check("C0.element_type", "precondition", "met", ", ".join(types)))
    numbers["element_type"] = ", ".join(types)

    # ---- C0: station, slab, mesh size ---------------------------------------------------
    precondition("C0.station", abs(x1 - cfg.VALIDATION_PLASTIC_LD_STATION_MM) <= 1e-9,
                 f"the gating station is fixed at {cfg.VALIDATION_PLASTIC_LD_STATION_MM:g} mm; this run "
                 f"asks for {x1:g} mm")
    element_size = None
    if run_dir is not None:
        try:
            from meshing import mesh_run_state
            state = mesh_run_state.load_built_state(Path(run_dir))
            if state is not None:
                element_size = float(state["element_size"])
        except Exception:  # noqa: BLE001
            element_size = None
    numbers.update(element_size_mm=element_size, slab_half_width_mm=half_width, length_mm=length,
                   station_mm=x1)
    if element_size is None:
        precondition("C0.slab", False, "the mesh element size of this run is not readable")
    else:
        precondition("C0.slab", abs(half_width - element_size) <= 1e-9,
                     f"slab half-width {half_width:.6g} mm differs from the mesh element size "
                     f"{element_size:.6g} mm (the gate is measured with the slab equal to the element size)")

    # ---- this run's own configuration facts ---------------------------------------------
    force_cfg = analytical_spec.get("force_n")
    if force_cfg is None or not math.isfinite(float(force_cfg)) or float(force_cfg) == 0.0:
        precondition("C0.force", False, "this run's configured force along y is missing or zero")
        force_cfg = None
    else:
        force_cfg = float(force_cfg)
        numbers["force_cfg_n"] = force_cfg
    load_sign = 1.0 if (force_cfg or -1.0) > 0 else -1.0
    this_plasticity = analytical_spec.get("plasticity")
    this_nlgeom = analytical_spec.get("nlgeom")
    clamp_dofs = [int(d) for d in analytical_spec.get("clamp_dofs", (1, 2, 3))]
    material_name = str(material.get("name", ""))

    if role == "plastic_nlgeom":
        precondition("C0.analysis", this_plasticity is True and this_nlgeom is True,
                     "this run must have ANALYSIS plasticity True and nlgeom True")
        precondition("C0.nlgeom_inp", bool(this_facts["nlgeom"]), "the solved .inp of this run has no NLGEOM")
        row = this_facts["static_row"]
        ok_sched = (row is not None and len(row) >= 4 and row[3] > 0
                    and abs(row[0] - row[3]) <= 1e-9 * max(1.0, row[3])
                    and abs(row[1] / row[3] - 20.0) <= 1e-6)
        precondition("C0.increments", ok_sched,
                     f"the solved .inp does not carry the fixed 20-increment schedule (*STATIC row {row})")
    else:
        precondition("C0.analysis", this_plasticity is True and this_nlgeom is False,
                     "the control run must have ANALYSIS plasticity True and nlgeom False")
        precondition("C0.nlgeom_inp", not this_facts["nlgeom"], "the solved .inp of the control has NLGEOM")

    # the table in the .inp equals the material file's table
    curve = material["plasticity"]["hardening_curve"]
    expected_rows = [(float(p["true_stress"]), float(p["plastic_strain"])) for p in curve]
    got_rows = [(r[0], r[1]) for r in this_facts["plastic_rows"] if len(r) >= 2]
    same_table = (len(got_rows) == len(expected_rows) and all(
        math.isclose(a[0], b[0], rel_tol=1e-6, abs_tol=1e-9) and math.isclose(a[1], b[1], rel_tol=1e-6, abs_tol=1e-9)
        for a, b in zip(got_rows, expected_rows)))
    precondition("C0.plastic_table", same_table,
                 "the *PLASTIC table of the solved .inp differs from the material file's hardening curve")

    # ---- reference law and shear stiffness ----------------------------------------------
    try:
        law = ref.SectionLaw.from_material(material, width, height)
    except PipelineError as exc:
        precondition("C0.reference_law", False, str(exc))
        return finish()
    e_mod = float(material["youngs_modulus"])
    nu = float(material["poissons_ratio"])
    kga = ref.shear_stiffness(e_mod, nu, width, height)
    lrem = length - x1

    # ---- FE data of this run ------------------------------------------------------------
    face_ids = node_sets.get(target, [])
    try:
        yc, zc = section_centre(parsed, face_ids)
        st, tip, dy_fe, ds_fe = _station_pose_numbers(parsed, x1, half_width, yc, zc, load_sign, face_ids)
    except PipelineError as exc:
        precondition("C0.fe_fit", False, str(exc))
        return finish()
    numbers.update(n_slab_nodes=st["n"], n_face_nodes=tip["n"])
    min_nodes = cfg.VALIDATION_PLASTIC_LD_MIN_NODES
    precondition("C0.node_counts", st["n"] >= min_nodes and tip["n"] >= min_nodes,
                 f"the slab ({st['n']} nodes) and the end face ({tip['n']} nodes) need at least {min_nodes} each")
    peeq = parsed.get("peeq")
    mises = parsed.get("mises")
    numbers["max_peeq"] = float(np.max(peeq)) if peeq is not None and np.size(peeq) else None
    numbers["max_mises_mpa"] = float(np.max(mises)) if mises is not None and np.size(mises) else None
    numbers["x_tip_fit_mm"] = tip["x_face"] + tip["ux0"]
    numbers["shortening_mm"] = length - numbers["x_tip_fit_mm"]
    numbers["theta_atan2_station"] = math.atan2(st["sin_theta"], 1.0 + st["cos_minus_1"])
    numbers["theta_atan2_tip"] = math.atan2(tip["sin_theta"], 1.0 + tip["cos_minus_1"])
    numbers.update(sin_theta1_fe=st["sin_theta"], dy_fe_nl_mm=dy_fe, dsin_fe_nl=ds_fe)

    # ================= elastic control role =============================================
    if role == "control":
        if force_cfg is None:
            return finish()
        p_c = abs(force_cfg)
        elastic_ok = p_c * lrem <= cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_MOMENT_FRACTION * law.My
        precondition("C0.control_elastic", elastic_ok and (numbers["max_peeq"] is not None
                                                           and numbers["max_peeq"] < cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_PEEQ),
                     f"the control must be elastic (F Lrem <= {cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_MOMENT_FRACTION} My "
                     f"and FE max PEEQ < {cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_PEEQ:g})")
        _c4_numbers(numbers, st, dy_fe, p_c, lrem, e_mod, nu, width, height)
        checks.append(_classify("C4.e_control", numbers.get("e_C4"), tol["C4"], tol_problems.get("C4"), None))
        return finish()

    # ================= nlgeom role ======================================================
    if force_cfg is None:
        return finish()
    p_cfg = abs(force_cfg)

    # siblings: twin and control, by folder name, from their own configs and solved files
    twin_name, control_name = analytical_spec.get("twin_run"), analytical_spec.get("control_run")
    sib_this_plastic_rows = this_facts["plastic_rows"]
    twin = _read_sibling(
        "twin", twin_name, analytical_spec.get("twin_config"), project_dir, element_size,
        precondition, material_name, load_sign, p_cfg, this_facts, sib_this_plastic_rows,
        want_nlgeom=False)
    control = _read_sibling(
        "control", control_name, analytical_spec.get("control_config"), project_dir, element_size,
        precondition, material_name, load_sign, None, None, None, want_nlgeom=False)

    # reference, nonlinear, started from the FE station pose
    phi1_nl = math.asin(max(-1.0, min(1.0, st["sin_theta"])))
    ref_nl = None
    try:
        ref_nl = ref.large_deflection_from_station(p_cfg, lrem, phi1_nl, law, kga, ref.N_STEPS_GATE)
        numbers.update(dy_ref_nl_mm=ref_nl["dy"], dsin_ref_nl=ref_nl["d_sin"],
                       moment_station_ref_nmm=ref_nl["moment_start"],
                       yield_moment_threshold_nmm=cfg.VALIDATION_PLASTIC_LD_YIELD_MOMENT_FACTOR * law.My)
        precondition("C0.yielded", ref_nl["moment_start"] >= cfg.VALIDATION_PLASTIC_LD_YIELD_MOMENT_FACTOR * law.My,
                     f"the reference moment at x1 ({ref_nl['moment_start']:.6g} N mm) is below "
                     f"{cfg.VALIDATION_PLASTIC_LD_YIELD_MOMENT_FACTOR} My: the run did not yield enough to test plasticity")
    except PipelineError as exc:
        precondition("C0.reference", False, f"reference refused: {exc}")

    # control elastic precondition for the sibling control run
    control_parsed = control.get("parsed")
    if control_parsed is not None and control.get("config_force") is not None:
        p_ctl = abs(float(control["config_force"]))
        c_peeq = control_parsed.get("peeq")
        c_peeq_max = float(np.max(c_peeq)) if c_peeq is not None and np.size(c_peeq) else None
        precondition("C0.control_elastic",
                     p_ctl * lrem <= cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_MOMENT_FRACTION * law.My
                     and c_peeq_max is not None and c_peeq_max < cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_PEEQ,
                     f"the control must be elastic (F Lrem <= {cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_MOMENT_FRACTION} My "
                     f"and FE max PEEQ < {cfg.VALIDATION_PLASTIC_LD_CONTROL_MAX_PEEQ:g}; "
                     f"max PEEQ read {c_peeq_max})")
        try:
            c_st, c_tip, c_dy, _ = _station_pose_numbers(control_parsed, x1, half_width, yc, zc,
                                                         1.0 if float(control["config_force"]) > 0 else -1.0, face_ids)
            _c4_numbers(numbers, c_st, c_dy, p_ctl, lrem, e_mod, nu, width, height)
        except PipelineError as exc:
            precondition("C0.control_fit", False, str(exc))
    else:
        numbers["e_C4"] = None

    # twin pose and the pair
    twin_parsed = twin.get("parsed")
    ref_lin = None
    old_twin_ds_fe = old_twin_ds_ref = None      # reported-only PREREG_1 formula, see below
    if twin_parsed is not None and twin.get("config_force") is not None:
        try:
            t_sign = 1.0 if float(twin["config_force"]) > 0 else -1.0
            t_st, t_tip, dy_lin_fe, ds_lin_fe = _station_pose_numbers(twin_parsed, x1, half_width, yc, zc,
                                                                      t_sign, face_ids)
            # TWIN: geometrically linear field; this eta coefficient of u_x IS theta (not a sine); the dict key
            # keeps its name 'sin_theta' because it is shared with the nl role; no asin, no clip
            coef_st_lin = t_st["sin_theta"]
            coef_tip_lin = t_tip["sin_theta"]
            theta1_lin = coef_st_lin
            dth_fe_lin = coef_tip_lin - coef_st_lin
            ref_lin = ref.linear_twin_from_station(abs(float(twin["config_force"])), lrem, theta1_lin, law, kga)
            numbers.update(dy_fe_lin_mm=dy_lin_fe, dy_ref_lin_mm=ref_lin["dy"],
                           theta1_fe_lin=theta1_lin, dtheta_fe_lin=dth_fe_lin, dtheta_ref_lin=ref_lin["d_theta"],
                           twin_e_dy=_safe_ratio_error(dy_lin_fe, ref_lin["dy"]),
                           twin_e_dtheta=_safe_ratio_error(dth_fe_lin, ref_lin["d_theta"]))
            # reported only: the PREREG_1 formula (twin coefficient read as a sine, asin start); DEFECTIVE
            # for a linear twin, never gated and never an error line (amendment A1.4)
            # (the PREREG_1 twin reference d(sin) = sin(asin(c1) + d_theta) - c1; d_theta does not depend on the
            # start angle, so no second call of the reference function is made and the spy of the tests sees one)
            phi1_old = math.asin(max(-1.0, min(1.0, theta1_lin)))
            old_twin_ds_fe = ds_lin_fe
            old_twin_ds_ref = math.sin(phi1_old + ref_lin["d_theta"]) - theta1_lin
        except PipelineError as exc:
            precondition("C0.twin_fit", False, str(exc))
            ref_lin = None

    # errors (always computed when the data exist)
    e_dy = e_ds = e_R = e_Rs = None
    if ref_nl is not None:
        e_dy = _safe_ratio_error(dy_fe, ref_nl["dy"])
        e_ds = _safe_ratio_error(ds_fe, ref_nl["d_sin"])
        # nl run: the rotation increment in theta, by the exact map asin of the sine coefficient
        dth_fe_nl = (math.asin(max(-1.0, min(1.0, tip["sin_theta"])))
                     - math.asin(max(-1.0, min(1.0, st["sin_theta"]))))
        numbers.update(dtheta_fe_nl=dth_fe_nl, dtheta_ref_nl=ref_nl["d_theta"],
                       nl_e_dtheta=_safe_ratio_error(dth_fe_nl, ref_nl["d_theta"]))
        if ref_lin is not None:
            r_fe = _safe_ratio_error(dy_fe, numbers["dy_fe_lin_mm"])
            r_ref = _safe_ratio_error(ref_nl["dy"], ref_lin["dy"])
            # PREREG_2 2.2: BOTH runs in theta, each reference by its own d_theta
            rs_fe = _safe_ratio_error(dth_fe_nl, numbers["dtheta_fe_lin"])
            rs_ref = _safe_ratio_error(ref_nl["d_theta"], ref_lin["d_theta"])
            numbers.update(R_fe=r_fe, R_ref=r_ref, Rs_fe=rs_fe, Rs_ref=rs_ref)
            if None not in (r_fe, r_ref):
                e_R = r_fe - r_ref
            if None not in (rs_fe, rs_ref):
                e_Rs = rs_fe - rs_ref
            if old_twin_ds_fe is not None:
                old_fe = _safe_ratio_error(ds_fe, old_twin_ds_fe)
                old_ref = _safe_ratio_error(ref_nl["d_sin"], old_twin_ds_ref)
                if None not in (old_fe, old_ref):
                    numbers["e_Rs_sin_defective"] = old_fe - old_ref
                    numbers["e_Rs_sin_defective_label"] = DEFECTIVE_LABEL
    numbers.update(e_dy=e_dy, e_dsin=e_ds, e_R=e_R, e_Rs=e_Rs)

    # discrimination ceilings from the reference, at run time
    ceilings: dict[str, Any] = {}
    try:
        sizes = ref.discrimination_sizes(p_cfg, length, x1, law, kga, ref.N_STEPS_SENSITIVITY)
        ceilings = ref.discrimination_ceilings(sizes, cfg.VALIDATION_PLASTIC_LD_DISCRIMINATION_K)
        result.sizes = sizes
    except PipelineError as exc:
        precondition("C0.ceilings", False, f"the discrimination ceilings could not be computed: {exc}")
    result.ceilings = ceilings

    # C1 / C1F from the reactions
    _c1_checks(checks, numbers, parsed, node_sets, clamp_target, clamp_dofs, p_cfg, force_cfg, length,
               law, kga, precondition)

    # C2, C3, C4
    checks.append(_classify("C2.e_dy", e_dy, tol["dy"], tol_problems.get("dy"), ceilings.get("dy")))
    checks.append(_classify("C2.e_dsin", e_ds, tol["ds"], tol_problems.get("ds"), ceilings.get("d_sin")))
    checks.append(_classify("C3.e_R", e_R, tol["R"], tol_problems.get("R"), ceilings.get("R")))
    checks.append(_classify("C3.e_Rs", e_Rs, tol["R"], tol_problems.get("R"), ceilings.get("R")))
    checks.append(_classify("C4.e_control", numbers.get("e_C4"), tol["C4"], tol_problems.get("C4"), None))

    # reported, not gated
    _reported(numbers, parsed, ref_nl, p_cfg, length, x1, half_width, yc, zc, load_sign, face_ids, law, kga,
              st, tip, material, e_mod, width, height)
    return finish()


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #

def _c4_numbers(numbers, st, dy_fe, p_c, lrem, e_mod, nu, width, height) -> None:
    """D_FE = (tip - station y difference) - phi1 Lrem on the control; D_ref = beam + shear."""
    phi1 = math.asin(max(-1.0, min(1.0, st["sin_theta"])))
    d_fe = dy_fe - phi1 * lrem
    d_ref = ref.elastic_beyond_station(p_c, lrem, e_mod, nu, width, height)
    numbers.update(D_fe_control_mm=d_fe, D_ref_control_mm=d_ref, e_C4=_safe_ratio_error(d_fe, d_ref))


def _read_sibling(label, run_name, config, project_dir, element_size, precondition, material_name,
                  load_sign, this_force, this_facts, this_plastic_rows, want_nlgeom) -> dict[str, Any]:
    """Load the twin or the control by folder name and check it against this run (C0). Returns
    {"parsed", "config_force"}; entries are absent when the data cannot be used."""
    from postprocessing import validation as _validation

    out: dict[str, Any] = {}
    if not run_name:
        precondition(f"C0.{label}_named", False, f"the VALIDATION block names no {label} run")
        return out
    if isinstance(config, dict) and config.get("history"):
        # G8.2.2.c: the sibling has a load history (the pre-solve check
        # VALIDATION_CONTROL_RUN_HAS_HISTORY refuses it before the solve; this is the defence):
        # the one line, nothing of that run read
        precondition(f"C0.{label}_history", False, str(config["history"]))
        return out
    if not isinstance(config, dict):
        precondition(f"C0.{label}_config", False,
                     f"the {label} run '{run_name}' has no readable run_config.py (missing file)")
        return out
    out["config_force"] = config.get("force_n")
    parsed = _validation._load_control_run_results(project_dir, str(run_name))
    if parsed is None:
        precondition(f"C0.{label}_results", False,
                     f"the {label} run '{run_name}' has no readable saved results "
                     f"(results/raw/parsed_results.npz): solve it first")
        return out
    out["parsed"] = parsed
    size = _validation._load_control_run_element_size(project_dir, str(run_name))
    precondition(f"C0.{label}_mesh", size is not None and element_size is not None
                 and abs(size - element_size) <= 1e-9,
                 f"the {label} element size ({size}) differs from this run's ({element_size})")
    facts, why = _inp_facts_of_run(run_layout.run_root(project_dir, str(run_name)))
    if facts is None:
        precondition(f"C0.{label}_inp", False, f"the {label} solved .inp is not readable: {why}")
    else:
        precondition(f"C0.{label}_nlgeom_inp", not facts["nlgeom"],
                     f"the solved .inp of the {label} run carries NLGEOM")
        if this_facts is not None:
            precondition(f"C0.{label}_counts",
                         facts["n_nodes"] == this_facts["n_nodes"] and facts["n_elements"] == this_facts["n_elements"],
                         f"the {label} mesh counts ({facts['n_nodes']} nodes, {facts['n_elements']} elements) "
                         f"differ from this run's ({this_facts['n_nodes']}, {this_facts['n_elements']})")
        if this_plastic_rows is not None:
            precondition(f"C0.{label}_plastic_table", facts["plastic_rows"] == this_plastic_rows,
                         f"the *PLASTIC table text of the {label} solved .inp differs from this run's")
    precondition(f"C0.{label}_material", str(config.get("material", "")) == material_name,
                 f"the {label} material ({config.get('material')!r}) differs from this run's ({material_name!r})")
    precondition(f"C0.{label}_analysis", config.get("plasticity") is True and config.get("nlgeom") is False,
                 f"the {label} run must have ANALYSIS plasticity True and nlgeom False")
    f = config.get("force_n")
    sign_ok = isinstance(f, (int, float)) and f != 0 and (f > 0) == (load_sign > 0)
    precondition(f"C0.{label}_direction", sign_ok, f"the {label} load direction differs from this run's")
    if this_force is not None:
        precondition(f"C0.{label}_force",
                     isinstance(f, (int, float)) and abs(abs(f) - this_force) <= 1e-3 * this_force,
                     f"the {label} force ({f}) differs from this run's ({this_force}) by more than 1e-3 relative")
    return out


def _c1_checks(checks, numbers, parsed, node_sets, clamp_target, dofs, p_cfg, force_cfg, length, law, kga,
               precondition) -> None:
    summary = reaction_summary(parsed, node_sets, clamp_target, dofs)
    if summary is None:
        checks.append(Check("C1.lever_arm", "gated", "inconclusive",
                            "reaction data missing or the FIXED_END mask is empty"))
        checks.append(Check("C1F.force_sum", "gated", "inconclusive",
                            "reaction data missing or the FIXED_END mask is empty"))
        return
    sum_ry = float(summary["sum"][1])
    numbers.update(sum_rf_y_n=sum_ry, sum_rf_x_n=float(summary["sum"][0]), M0_nmm=summary["moment_z"],
                   n_clamp_nodes=summary["n"])
    if abs(sum_ry) < cfg.VALIDATION_PLASTIC_LD_MIN_REACTION_FRACTION * p_cfg:
        detail = (f"|sum RF_y| = {abs(sum_ry):.6g} N is below {cfg.VALIDATION_PLASTIC_LD_MIN_REACTION_FRACTION} "
                  f"x the configured force: the reaction data cannot support the check")
        checks.append(Check("C1.lever_arm", "gated", "inconclusive", detail))
        checks.append(Check("C1F.force_sum", "gated", "inconclusive", detail))
        return
    x_tip_fit = numbers["x_tip_fit_mm"]
    e_l = abs(abs(summary["moment_z"]) / abs(sum_ry) - x_tip_fit) / x_tip_fit
    e_f = abs(abs(sum_ry) - p_cfg) / p_cfg
    numbers.update(e_L=e_l, e_F=e_f)
    # C1F
    checks.append(_classify("C1F.force_sum", e_f, cfg.VALIDATION_PLASTIC_LD_FORCE_REL_TOL, None, None))
    # C1: the tolerance is a fixed fraction of the lever-arm effect, from the reference x_tip
    try:
        tol_c1, x_tip_ref = ref.tolerance_c1(p_cfg, length, law, kga, cfg.VALIDATION_PLASTIC_LD_C1_FRACTION)
    except PipelineError as exc:
        checks.append(Check("C1.lever_arm", "gated", "inconclusive",
                            f"the reference x_tip for the C1 tolerance is refused: {exc}", e_l))
        return
    numbers.update(tol_c1=tol_c1, x_tip_ref_mm=x_tip_ref)
    if tol_c1 < cfg.VALIDATION_PLASTIC_LD_C1_MIN_TOL:
        checks.append(Check("C1.lever_arm", "gated", "not_gateable",
                            f"tol_C1 = {tol_c1:.3g} is below the resolvable {cfg.VALIDATION_PLASTIC_LD_C1_MIN_TOL:g}: "
                            f"the lever-arm effect is too small at this load", e_l, tol_c1))
        return
    checks.append(_classify("C1.lever_arm", e_l, tol_c1, None, None))


def _reported(numbers, parsed, ref_nl, p_cfg, length, x1, half_width, yc, zc, load_sign, face_ids, law, kga,
              st, tip, material, e_mod, width, height) -> None:
    """Reference sensitivities, the plateau stations and the whole-tip comparison: never gated, and a
    failure here is a missing report line, never a verdict."""
    # whole tip against the from-clamp reference (clamp-layer dominated)
    try:
        clamp = ref.large_deflection_from_clamp(p_cfg, length, x1, law, kga, ref.N_STEPS_GATE)
        y_tip_fe = load_sign * tip["uy0"]
        numbers["whole_tip_y_error"] = _safe_ratio_error(y_tip_fe, clamp["y_tip"])
        numbers["whole_tip_sin_error"] = _safe_ratio_error(tip["sin_theta"], clamp["sin_tip"])
        # length (along X from the clamp) over which the reference moment exceeds the yield moment
        numbers["plastic_zone_length_ref_mm"] = max(0.0, (clamp["M0"] - law.My) / p_cfg)
    except PipelineError:
        pass
    # reference variants (sensitivity of the reference model, not of the FE)
    variants: dict[str, Any] = {}
    phi1 = math.asin(max(-1.0, min(1.0, st["sin_theta"])))
    lrem = length - x1
    dy_fe, ds_fe = numbers["dy_fe_nl_mm"], numbers["dsin_fe_nl"]
    try:
        et_law = ref.SectionLaw.from_tangent(law.E, law.sy, law.H, law.b, law.h, law.limit)
        r = ref.large_deflection_from_station(p_cfg, lrem, phi1, et_law, kga, ref.N_STEPS_SENSITIVITY)
        variants["Et = H (hardening-convention error)"] = {
            "dy_ref_mm": r["dy"], "e_dy": _safe_ratio_error(dy_fe, r["dy"]), "e_ds": _safe_ratio_error(ds_fe, r["d_sin"])}
    except PipelineError:
        pass
    try:
        fs = ref.finite_strain_variant(law)
        r = ref.large_deflection_from_station(p_cfg, lrem, phi1, fs, kga, ref.N_STEPS_SENSITIVITY)
        variants["finite-strain section law"] = {
            "dy_ref_mm": r["dy"], "e_dy": _safe_ratio_error(dy_fe, r["dy"]), "e_ds": _safe_ratio_error(ds_fe, r["d_sin"])}
    except PipelineError:
        pass
    numbers["variants"] = variants
    # plateau stations
    stations = []
    for xs in SENSITIVITY_STATIONS:
        if xs >= length:
            continue
        try:
            s_st = fit_station_pose(parsed, xs, half_width, yc, zc, load_sign)
            dy_s = load_sign * (tip["uy0"] - s_st["uy0"])
            ds_s = tip["sin_theta"] - s_st["sin_theta"]
            p1 = math.asin(max(-1.0, min(1.0, s_st["sin_theta"])))
            r = ref.large_deflection_from_station(p_cfg, length - xs, p1, law, kga, ref.N_STEPS_GATE)
            stations.append({"station_mm": xs, "n": s_st["n"], "e_dy": _safe_ratio_error(dy_s, r["dy"]),
                             "e_ds": _safe_ratio_error(ds_s, r["d_sin"])})
        except PipelineError:
            continue
    numbers["stations"] = stations


# --------------------------------------------------------------------------- #
# What run.py injects and refuses (the wiring of the case)
# --------------------------------------------------------------------------- #

def _force_y(loads: list[dict[str, Any]], target: str) -> float:
    """The y component summed over every force-type LOADS entry aimed at `target` (as run.py does
    for the D11 case)."""
    return sum(float(e["vector"][1]) for e in loads
               if str(e.get("target", "")).upper() == target.upper()
               and str(e.get("type", "")).lower() == "force")


def refuse_bad_configuration(spec: dict[str, Any], constraints: list[dict[str, Any]],
                             loads: list[dict[str, Any]], nlgeom: bool, plasticity: bool) -> None:
    """Pre-solve refusals for the new case (PipelineError, nothing is solved): the role, the ANALYSIS
    each role needs, a clamp target that is a real constraint, a non-zero force on the target. Called
    by run.py before meshing or solving, so a mistake costs no solver time."""
    role = str(spec.get("role", "")).lower()
    if role not in ROLES:
        raise PipelineError(
            f"Validation case '{CASE}' needs VALIDATION['role'] to be one of {', '.join(ROLES)}; got "
            f"{spec.get('role')!r}. The geometrically linear twin carries no VALIDATION block of this case.")
    if not plasticity:
        raise PipelineError(
            f"Validation case '{CASE}' is only meaningful with plasticity switched on. Add ANALYSIS = "
            f'{{"plasticity": True}} (and "nlgeom": True for the role plastic_nlgeom) to this run\'s '
            f"configuration, with a material that has a plasticity curve.")
    if role == "plastic_nlgeom" and not nlgeom:
        raise PipelineError(
            f"Validation case '{CASE}' with role 'plastic_nlgeom' needs BOTH plasticity and large "
            f'deflection: ANALYSIS = {{"plasticity": True, "nlgeom": True}}.')
    if role == "control" and nlgeom:
        raise PipelineError(
            f"Validation case '{CASE}' with role 'control' is the ELASTIC, geometrically linear control: "
            f"ANALYSIS must have nlgeom False.")
    clamp = str(spec.get("clamp_target", "")).upper()
    if not clamp or clamp not in {str(c.get("target", "")).upper() for c in constraints}:
        raise PipelineError(
            f"Validation case '{CASE}': VALIDATION['clamp_target'] ({spec.get('clamp_target')!r}) is not the "
            f"target of any CONSTRAINTS entry of this run.")
    target = str(spec.get("target", "")).upper()
    if not target or _force_y(loads, target) == 0.0:
        raise PipelineError(
            f"Validation case '{CASE}': this run has no non-zero force along y on VALIDATION['target'] "
            f"({spec.get('target')!r}).")


def _sibling_config(project_dir: Path, run_name: Any, target: str,
                    key: str = "control_run") -> dict[str, Any] | None:
    """The twin's or the control's own configuration facts, read from THAT run's run_config.py;
    None when the file is missing or unreadable (the validator then answers INCONCLUSIVE).
    G8.2.2.c: {"history": <the one line>} when that run has a load history
    (solving.analysis_options.sibling_history_line): the validator answers INCONCLUSIVE with that
    line and reads nothing of the run. `key`: the VALIDATION key that names the run ("twin_run" or
    "control_run"), named in that line."""
    from core.config_loader import load_config_module
    from solving.analysis_options import parse_analysis, sibling_history_line

    if not run_name:
        return None
    path = run_layout.config_file(run_layout.run_root(project_dir, str(run_name)))
    if not path.is_file():
        return None
    history = sibling_history_line(project_dir, CASE, key, str(run_name))
    if history is not None:
        return {"history": history}
    try:
        module = load_config_module(path, "ld_sibling_run_config")
        options = parse_analysis(getattr(module, "ANALYSIS", None))
        return {"force_n": _force_y(list(getattr(module, "LOADS", [])), target),
                "material": str(getattr(module, "MATERIAL", "")),
                "plasticity": bool(options.plasticity), "nlgeom": bool(options.nlgeom)}
    except Exception:  # noqa: BLE001 - an unreadable sibling is INCONCLUSIVE, never a crash
        return None


def complete_spec(spec: dict[str, Any], constraints: list[dict[str, Any]], loads: list[dict[str, Any]],
                  nlgeom: bool, plasticity: bool, project_dir: Path) -> dict[str, Any]:
    """The VALIDATION spec plus what the validator must take from the run's own files, never from the
    VALIDATION block: nlgeom, plasticity, this run's force along y, the clamp's constrained DOFs, and
    (role plastic_nlgeom) the twin's and the control's own configuration facts. A run whose
    constraints name a system of local axes is refused in one line (G7.2.2.e): the clamp's DOFs are
    read as global axes here and in reaction_summary."""
    from postprocessing import equilibrium
    from solving.local_axes_options import RUN_TEXTS

    equilibrium.refuse_local_entries(constraints, RUN_TEXTS["with_validation"])
    out = dict(spec)
    target = str(spec["target"]).upper()
    clamp = str(spec["clamp_target"]).upper()
    dofs: set[int] = set()
    for entry in constraints:
        if str(entry.get("target", "")).upper() == clamp:
            dofs.update(int(d) for d in entry["dof"])
    out.update(nlgeom=bool(nlgeom), plasticity=bool(plasticity), force_n=_force_y(loads, target),
               clamp_dofs=sorted(dofs))
    if str(spec.get("role", "")).lower() == "plastic_nlgeom":
        out["twin_config"] = _sibling_config(project_dir, spec.get("twin_run"), target, "twin_run")
        out["control_config"] = _sibling_config(project_dir, spec.get("control_run"), target, "control_run")
    return out
