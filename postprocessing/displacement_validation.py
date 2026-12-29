"""
Validation case "bar_prescribed_displacement" (L2.2 follow-up, D1; PK-6).

A straight prismatic bar, held at one end and stretched (or compressed) by a prescribed displacement
delta of the other end, has the closed-form reaction  F = E A delta / L  (axial, free lateral
contraction away from the clamped end). This case compares the run against that number.

WHY THE NUMBER COMES FROM THE VALIDATION BLOCK, NOT FROM CONSTRAINTS
The equilibrium check of a displacement run cannot see a wrong prescribed value: the driven reaction
and the support reactions cancel whatever value was prescribed (equilibrium._displacement_report says
so in its own text). If this validator read delta from the run's CONSTRAINTS "value", a x0.9 value would
reach both the solver and the expected number and the case would PASS. So the VALIDATION block states,
independently, delta (mm, signed), length, width and height (mm) and Young's modulus (MPa); the closed
form is made from those only. Nothing about the expected number is read from CONSTRAINTS, from the
mesh or from the material. The material's own modulus and the measured mesh extents are REPORTED beside
it, never gating, so a mismatch is visible and (through the reaction) fails.

GATED QUANTITIES (both signed, against E A delta / L; PROVISIONAL tolerance
cfg.VALIDATION_PRESCRIBED_REACTION_REL_TOL, chosen before any solve, not tuned):
  (1) the reaction of the DRIVEN entry along its dof: +E A delta / L (the force the support exerts on
      the body points the way the driven face is moved);
  (2) the reaction of all the plain supports along that dof: -E A delta / L.
Both are RAW sums of the printed nodal force over the held node-DOFs (there is no gravity, so the raw
sum and the corrected sum are equal). They come from equilibrium.constrained_reaction, the same
function the equilibrium check uses: a shared-code dependence, so (2) is not independent evidence of
that function; (1) and (2) are only independent of each other through the solver's own force balance.
REPORTED ONLY: the mean displacement of the driven tag against delta. That is the boundary condition
being honoured, circular as a test of the value, so it never gates.

DIRECTION ONLY on a coarse mesh and never "validated" (rulebook 2.12). The all-dof clamp adds a
Saint-Venant end effect to the reaction; its size is for the Tester to measure, not assumed here. The
equilibrium defects PK-9 are untouched and could affect the reaction numbers; this case is DIRECTION
ONLY on that account too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

CASE = "bar_prescribed_displacement"
REFUSAL_PREFIX = "Prescribed-displacement validation refused after the solve: "
_AXIS = "xyz"


def _refuse(reason: str) -> PipelineError:
    return PipelineError(REFUSAL_PREFIX + reason)


@dataclass
class ReactionCheck:
    """One gating (or reported-only) quantity."""

    quantity: str
    simulated: float
    expected: float
    unit: str
    relative_error: float
    tolerance: float
    gates: bool = True
    note: str = ""

    @property
    def passed(self) -> bool:
        return abs(self.relative_error) <= self.tolerance


@dataclass
class PrescribedDisplacementResult:
    """Outcome of the case. `status` is "PASS" or "FAIL", explicit and separate from the narrative;
    `passed` is True only when every gating check passed. Refusals are not results: they raise."""

    case: str
    checks: list[ReactionCheck]
    given: dict[str, Any]
    measured: dict[str, Any]
    notes: list[str]

    @property
    def gating(self) -> list[ReactionCheck]:
        return [c for c in self.checks if c.gates]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.gating)

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    state = property(lambda self: "pass" if self.passed else "fail")

    def _block(self, c: ReactionCheck) -> list[str]:
        lines = [
            f"Case               : {self.case}",
            f"Quantity           : {c.quantity}",
            f"Simulated          : {c.simulated:.6g} {c.unit}",
            f"Expected           : {c.expected:.6g} {c.unit}   (error {c.relative_error:+.3%})",
            f"Tolerance          : {c.tolerance:.1%}",
        ]
        if c.note:
            lines.append(f"Basis              : {c.note}")
        lines.append(f"Result             : {'PASS' if c.passed else 'FAIL'}")
        return lines

    def report(self) -> str:
        # One Case/Quantity/Simulated/Tolerance/Result block per GATING quantity. viewing/report_writer
        # ._parse_validation reads the FIRST block only, so a failing block is written first: the report
        # banner can never show PASS while a gating quantity failed.
        gating = sorted(self.gating, key=lambda c: c.passed)
        lines = ["ANALYTICAL VALIDATION (prescribed displacement)", "=" * 60]
        for index, check in enumerate(gating):
            if index:
                lines.append("")
            lines += self._block(check)
        lines += ["", f"Overall status     : {self.status} "
                      f"({sum(c.passed for c in gating)} of {len(gating)} gating quantities pass)"]
        for c in (c for c in self.checks if not c.gates):
            lines.append(f"Reported only      : {c.quantity}: simulated {c.simulated:.6g} {c.unit} vs "
                         f"{c.expected:.6g} {c.unit} (error {c.relative_error:+.3%}; does not gate)")
        g = self.given
        lines += ["", "Stated in the VALIDATION block (the closed form uses only these): "
                      f"delta {g['delta']:.10g} mm along {g['axis']}, length {g['length']:.6g} mm, "
                      f"section {g['width']:.6g} x {g['height']:.6g} mm, E {g['youngs_modulus']:.6g} MPa; "
                      f"E A delta / L = {g['expected_force_n']:.6g} N."]
        m = self.measured
        lines.append(f"Read from the run (reported, not gating): material E {m['material_e']}, "
                     f"driven value in CONSTRAINTS {m['constraint_value']}, measured length along "
                     f"{g['axis']} {m['measured_length']}.")
        lines += [""] + self.notes
        return "\n".join(lines) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json."""
        return {
            "case": self.case,
            "status": self.status,
            "state": self.state,
            "passed": bool(self.passed),
            "given": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                      for k, v in self.given.items()},
            "measured": dict(self.measured),
            "checks": [{
                "quantity": c.quantity, "simulated": float(c.simulated),
                "expected": float(c.expected), "unit": c.unit,
                "relative_error": float(c.relative_error), "tolerance": float(c.tolerance),
                "gates": bool(c.gates), "within_tolerance": bool(c.passed), "basis": c.note,
            } for c in self.checks],
            "notes": list(self.notes),
        }


def validate_bar_prescribed_displacement(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> PrescribedDisplacementResult:
    """
    analytical_spec is built by run.py: {"case", "delta", "length", "width", "height",
    "youngs_modulus" (all from the VALIDATION block, already checked before meshing), "constraints":
    the run's CONSTRAINTS (used only to find which node-DOFs are driven and held), "loads": must be
    empty}. The expected number uses ONLY the VALIDATION numbers.
    """
    from postprocessing import equilibrium
    from solving import displacement_options
    from solving.local_axes_options import RUN_TEXTS

    if analytical_spec.get("loads"):
        raise PipelineError("Prescribed-displacement validation needs a run with no LOADS; run.py "
                            "refuses this before meshing, so this call did not come from run.py.")
    constraints = list(analytical_spec.get("constraints") or [])
    # G7.2.2.e: the driven axis and the sums below are global; a run held in local axes is refused.
    equilibrium.refuse_local_entries(constraints, RUN_TEXTS["with_validation"])
    driven_entries = displacement_options.valued_entries(constraints)
    if len(driven_entries) != 1 or len(driven_entries[0].get("dof", [])) != 1:
        raise PipelineError("Prescribed-displacement validation needs exactly one driven constraint "
                            "entry with exactly one dof; run.py refuses anything else before meshing.")
    problem = displacement_options.bar_validation_refusal(
        {k: v for k, v in analytical_spec.items() if k == "case" or k in displacement_options.BAR_VALIDATION_KEYS},
        constraints)
    if problem:
        raise PipelineError(problem)
    for needed in ("nodal_force", "node_ids"):
        if needed not in parsed:
            raise PipelineError(f"Prescribed-displacement validation needs '{needed}' in the "
                                f"parsed results.")
    delta = float(analytical_spec["delta"])
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    modulus = float(analytical_spec["youngs_modulus"])
    expected = modulus * width * height * delta / length            # signed, N

    driven = driven_entries[0]
    axis = int(driven["dof"][0]) - 1
    held = equilibrium.constrained_reaction(parsed, node_sets, constraints)
    if held.missing_driven:
        raise _refuse(f"the driven tag {', '.join(held.missing_driven)} matched no node in the result.")
    if not held.per_constraint:
        raise _refuse("no constrained node was found in the result.")
    driven_total = 0.0
    for (name, total, _count), entry in zip(held.per_constraint, held.per_constraint_entry):
        if displacement_options.has_value(entry):
            driven_total += float(total[axis])
    net = float(held.reaction_for_balance[axis])
    support_total = net - driven_total

    scale = abs(expected)
    tol = cfg.VALIDATION_PRESCRIBED_REACTION_REL_TOL
    checks = [
        ReactionCheck(
            quantity=f"reaction of the driven entry along {_AXIS[axis]} (signed)",
            simulated=driven_total, expected=expected, unit="N",
            relative_error=(driven_total - expected) / scale, tolerance=tol,
            note="raw sum of the printed nodal force over the driven entry's held node-DOFs "
                 "(equilibrium.constrained_reaction, shared with the equilibrium check); "
                 "expected +E A delta / L from the VALIDATION block only"),
        ReactionCheck(
            quantity=f"reaction of the plain supports along {_AXIS[axis]} (signed)",
            simulated=support_total, expected=-expected, unit="N",
            relative_error=(support_total + expected) / scale, tolerance=tol,
            note="raw sum over the other held node-DOFs along the driven direction "
                 "(same shared function, so not independent evidence of it); expected -E A delta / L"),
    ]
    tip_note = ""
    if "displacement" in parsed:
        rows = {int(n): i for i, n in enumerate(parsed["node_ids"])}
        members = [rows[int(n)] for n in node_sets.get(str(driven["target"]).upper(), []) if int(n) in rows]
        if members:
            mean_u = float(np.asarray(parsed["displacement"], dtype=float)[members, axis].mean())
            checks.append(ReactionCheck(
                quantity=f"mean displacement of the driven tag along {_AXIS[axis]}",
                simulated=mean_u, expected=delta, unit="mm",
                relative_error=(mean_u - delta) / abs(delta), tolerance=tol, gates=False,
                note="the boundary condition being honoured; circular as a test of the value"))
        else:
            tip_note = "The driven tag has no node with a displacement in the result; not reported. "

    coords = np.asarray(parsed["coordinates"], dtype=float) if "coordinates" in parsed else None
    measured_length = "unknown (no coordinates)" if coords is None else \
        f"{float(coords[:, axis].max() - coords[:, axis].min()):.6g} mm"
    material_e = material.get("youngs_modulus")
    measured = {
        "material_e": "unknown" if material_e is None else f"{float(material_e):.6g} MPa",
        "constraint_value": f"{float(driven['value']):.10g} mm",
        "measured_length": measured_length,
    }
    given = {"delta": delta, "axis": _AXIS[axis], "length": length, "width": width,
             "height": height, "youngs_modulus": modulus, "expected_force_n": abs(expected)}
    result = PrescribedDisplacementResult(
        case=CASE, checks=checks, given=given, measured=measured,
        notes=[tip_note + "PROVISIONAL tolerance, chosen before any solve. A clamp holding every dof at "
               "one end adds a Saint-Venant end effect to the reaction that the closed form E A delta / L "
               "does not contain. On a coarse mesh the result is DIRECTION ONLY and never 'validated'.",
               "A passing check is evidence only about what it checked: the reactions come from the same "
               "function as the equilibrium check, and the equilibrium defects of PK-9 are not fixed."],
    )
    log.info("Validation: bar prescribed displacement, driven reaction error %+.3f%%, support error "
             "%+.3f%% -> %s", checks[0].relative_error * 100.0, checks[1].relative_error * 100.0,
             result.status)
    return result
