"""
ANALYSIS configuration: geometric nonlinearity (v1) and its version-1 scope limits.

A run's optional ANALYSIS block in run_config.py chooses between the
pipeline's existing linear-static path (the default, unchanged) and a
geometrically nonlinear one. This module is deliberately small and pure:
parse_analysis() turns the raw config dict into a validated, typed
AnalysisOptions, and refuse_unsupported() states plainly what v1 does not
yet support rather than silently producing a result that was never
validated for that combination - see 01_PROJECT_AND_PHILOSOPHY.txt's
guiding principle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError
from solving import displacement_options

ALLOWED_KEYS = {"nlgeom", "max_increments", "plasticity", "strain"}
DEFAULT_MAX_INCREMENTS = 100
MAX_INCREMENTS_LIMIT = 10000


@dataclass(frozen=True)
class AnalysisOptions:
    """Parsed, validated ANALYSIS configuration for one run."""

    nlgeom: bool = False
    max_increments: int = DEFAULT_MAX_INCREMENTS
    plasticity: bool = False
    strain: bool = False
    """O1.1: also request the total strain (E) from the solver. OPT-IN, default off, so
    the .inp of every run that does not ask for it stays byte-identical."""


def analysis_problem(spec: Any) -> tuple[str, str] | None:
    """
    The one place the ANALYSIS block rules live. Returns None when `spec` (the raw value of
    run_config.ANALYSIS, not None) is acceptable, else (branch, message): the branch is a stable short
    name (the presolve check list builds its ids from it) and the message is the refusal text, byte for
    byte what parse_analysis has always raised.
    """
    if not isinstance(spec, dict):
        return ("not_dict", "ANALYSIS in run_config.py must be a dictionary.")
    unknown = sorted(set(spec) - ALLOWED_KEYS)
    if unknown:
        return ("unknown_key",
                f"ANALYSIS has unrecognised key(s): {', '.join(map(str, unknown))}. "
                f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}.")
    if not isinstance(spec.get("nlgeom", False), bool):
        return ("nlgeom_not_bool", "ANALYSIS 'nlgeom' must be True or False.")
    if not isinstance(spec.get("plasticity", False), bool):
        return ("plasticity_not_bool", "ANALYSIS 'plasticity' must be True or False.")
    if not isinstance(spec.get("strain", False), bool):
        return ("strain_not_bool", "ANALYSIS 'strain' must be True or False.")
    if spec.get("strain", False) and spec.get("plasticity", False):
        return ("strain_with_plasticity",
                "ANALYSIS 'strain' is not supported together with plasticity in this slice: the "
                "strain output (O1.1) has only been checked on elastic runs, so the run is refused "
                "rather than risk a wrong answer. Turn 'strain' off, or turn plasticity off.")
    inc = spec.get("max_increments", DEFAULT_MAX_INCREMENTS)
    if isinstance(inc, bool) or not isinstance(inc, int) \
            or not 1 <= inc <= MAX_INCREMENTS_LIMIT:
        return ("max_increments_invalid",
                f"ANALYSIS 'max_increments' must be a whole number from 1 to "
                f"{MAX_INCREMENTS_LIMIT}.")
    return None


def parse_analysis(spec: Any) -> AnalysisOptions:
    """
    Parse and validate a run configuration's optional ANALYSIS block.

    Args:
        spec: The value of run_config.ANALYSIS, or None if absent.

    Returns:
        AnalysisOptions(nlgeom=False, max_increments=DEFAULT_MAX_INCREMENTS)
        when spec is None - absent ANALYSIS is completely unchanged, linear
        behaviour.

    Raises:
        PipelineError: If spec is present but malformed (the text of analysis_problem).
    """
    if spec is None:
        return AnalysisOptions()
    problem = analysis_problem(spec)
    if problem is not None:
        raise PipelineError(problem[1])
    return AnalysisOptions(nlgeom=spec.get("nlgeom", False),
                           max_increments=spec.get("max_increments", DEFAULT_MAX_INCREMENTS),
                           plasticity=spec.get("plasticity", False),
                           strain=spec.get("strain", False))


def _unsupported_combinations(loads: list[dict[str, Any]],
                              symmetry_plane: str | None) -> list[str]:
    """Plain descriptions of the load and symmetry features that neither
    large deflection nor plasticity has been validated with."""
    problems = []
    for entry in loads:
        name = str(entry.get("target", "?"))
        kind = str(entry.get("type", "force")).lower()
        if kind == "pressure":
            problems.append(f"the pressure load on '{name}'")
        else:
            offset = entry.get("offset")
            if offset and any(float(v) != 0.0 for v in offset):
                problems.append(f"the offset (eccentric) force on '{name}'")
    if symmetry_plane:
        problems.append("the symmetry plane")
    return problems


def _gravity_combination_problems(options: AnalysisOptions,
                                  loads: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """L1.2: GRAVITY (a body load) is validated for linear-static, elastic
    runs with force loads only. (branch, message) for each combination that is not."""
    found: list[tuple[str, str]] = []
    if options.nlgeom or options.plasticity:
        which = " and ".join(
            name for name, on in (("large deflection (nlgeom)", options.nlgeom),
                                  ("plasticity", options.plasticity)) if on)
        found.append((
            "gravity_with_nlgeom_or_plasticity",
            f"GRAVITY is not supported together with {which}: the self-weight "
            f"load has only been validated for linear-static elastic analysis, "
            f"so the run is refused rather than risk a wrong answer. Remove "
            f"GRAVITY, or turn {which} off."
        ))
    try:
        has_pressure = any(str(e.get("type", "force")).lower() == "pressure" for e in loads)
    except Exception:
        # O3.1 round 4, F14: the legacy code raised the nlgeom/plasticity refusal BEFORE it looked at
        # the loads, so a malformed load entry must not replace a refusal already found here.
        # Nothing found yet: the crash propagates exactly as in the legacy code.
        if not found:
            raise
        return found
    if has_pressure:
        found.append((
            "gravity_with_pressure_load",
            "GRAVITY together with a pressure load is not supported yet: the "
            "equilibrium check can compare a pressure load by magnitude only "
            "(its direction comes from the CAD face normal and is not "
            "reliable), so it cannot be combined with a signed body force. "
            "Use a force load instead of the pressure, or remove GRAVITY."
        ))
    return found


def _eccentric_force_pressure_problems(loads: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """G2.13.2.a: an eccentric (offset) force load together with a pressure load is refused. The
    moment check cannot compute the moment of a pressure load (its resultant depends on the CAD
    face orientation), so such a run could not be judged for moment balance."""
    has_pressure = False
    eccentric = False
    for entry in loads:
        kind = str(entry.get("type", "force")).lower()
        if kind == "pressure":
            has_pressure = True
            continue
        offset = entry.get("offset")
        if not offset:
            continue
        try:
            if any(float(v) != 0.0 for v in offset):
                eccentric = True
        except (TypeError, ValueError):
            # Not decided here: the legacy branches below (pinned by test_presolve_checks) and the
            # equilibrium check (a PipelineError, equilibrium._is_eccentric) own a malformed offset.
            continue
    if has_pressure and eccentric:
        return [(
            "eccentric_force_with_pressure_load",
            "An offset (eccentric) force load together with a pressure load is not supported "
            "yet: the moment check cannot compute the moment of a pressure load, so the run "
            "could not be judged for moment balance and is refused rather than risk a wrong "
            "answer. Remove the offset, or use a force load instead of the pressure."
        )]
    return []


def _refuse_gravity_combinations(options: AnalysisOptions,
                                 loads: list[dict[str, Any]]) -> None:
    """L1.2: GRAVITY (a body load) is validated for linear-static, elastic
    runs with force loads only. Refused loudly, never silently wrong."""
    found = _gravity_combination_problems(options, loads)
    if found:
        raise PipelineError(found[0][1])


def unsupported_problems(options: AnalysisOptions, loads: list[dict[str, Any]],
                         symmetry_plane: str | None, gravity: Any = None,
                         constraints: Any = None) -> list[tuple[str, str]]:
    """The rules of refuse_unsupported in (branch, message) form, ALL that apply, in the order the
    legacy code raised them (the first entry is the one refuse_unsupported raises). The displacement
    combination sentences stay ONE entry, joined with " " as before (one legacy message)."""
    found: list[tuple[str, str]] = []
    displacement_problems = displacement_options.combination_problems(
        constraints, options, loads, symmetry_plane, gravity)
    if displacement_problems:
        found.append(("displacement_combination", " ".join(displacement_problems)))
    # Each later branch runs behind its own guard (O3.1 round 3, F9/F9b): the legacy code raised
    # the FIRST problem and never evaluated the branches after it, so malformed input that only a
    # later branch trips over (for example a non-numeric load "offset") must not replace a problem
    # already found. A crash with nothing found yet propagates exactly as in the legacy code.
    if gravity is not None:
        try:
            found.extend(_gravity_combination_problems(options, loads))
        except Exception:
            if not found:
                raise
            return found
    try:
        found.extend(_eccentric_force_pressure_problems(loads))
    except Exception:
        if not found:
            raise
        return found
    if not (options.nlgeom or options.plasticity):
        return found
    try:
        problems = _unsupported_combinations(loads, symmetry_plane)
    except Exception:
        if not found:
            raise
        return found
    if not problems:
        return found
    if options.nlgeom:
        found.append((
            "nlgeom_unsupported_features",
            "Large-deflection analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for geometric nonlinearity, so "
            "the run is refused rather than risk a wrong answer. Remove them, "
            "or turn large deflection off."
        ))
    else:
        found.append((
            "plasticity_unsupported_features",
            "Plasticity analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for plasticity, so the run is "
            "refused rather than risk a wrong answer. Remove them, or choose a "
            "material without a plasticity curve."
        ))
    return found


CASE_ANALYSIS_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "cantilever_large_deflection": ("nlgeom",),
    "bar_bilinear_plastic": ("plasticity",),
    "bar_plastic_finite_strain": ("plasticity", "nlgeom"),
    "cantilever_plastic_increment": ("plasticity",),
}
"""The VALIDATION cases that are only meaningful with an ANALYSIS setting on, and which settings.
These are exactly the requirements run.py has always enforced, after the solve (its inline raises
in the validation stage, now defence only). A case not listed here has no requirement: in particular
bar_bilinear_plastic with nlgeom on is NOT refused here (its validator reports INCONCLUSIVE), and
cantilever_large_deflection needs nlgeom only (plasticity on or off is accepted)."""

_SETTING_WORDS = {
    "nlgeom": "large deflection",
    "plasticity": "plasticity",
}


def case_analysis_problem(case: Any, options: AnalysisOptions) -> str | None:
    """The ONE rule and text of "this validation case needs <ANALYSIS setting>". Returns the refusal
    message, or None when the case has no requirement or every required setting is on in `options`.
    Used by solving.presolve_checks (id VALIDATION_CASE_NEEDS_ANALYSIS) and tagging.setup_config
    (validate_config), so both entry points give the same text. `case` is lower-cased here; an
    absent ANALYSIS is the caller's AnalysisOptions() (every setting off = missing)."""
    name = str(case).lower()
    needs = CASE_ANALYSIS_REQUIREMENTS.get(name)
    if needs is None or all(getattr(options, key) for key in needs):
        return None
    words = " and ".join(_SETTING_WORDS[k] for k in needs)
    switched = f"BOTH {words} switched on" if len(needs) > 1 else f"{words} switched on"
    python_form = "{" + ", ".join(f'"{k}": True' for k in needs) + "}"
    json_form = "{" + ", ".join(f'"{k}": true' for k in needs) + "}"
    curve = ("with a material that has a plasticity curve, " if "plasticity" in needs else "")
    return (
        f"Validation case '{name}' is only meaningful with {switched}. Add ANALYSIS = "
        f"{python_form} to this run's configuration (run_config.py), or \"analysis\": "
        f"{json_form} to a headless JSON configuration, {curve}or choose a different "
        f"validation case."
    )


def refuse_unsupported(options: AnalysisOptions, loads: list[dict[str, Any]],
                       symmetry_plane: str | None, gravity: Any = None,
                       constraints: Any = None) -> None:
    """Version 1 scope limits: validated or refused, never silently wrong.

    Large deflection and plasticity are each validated on their own, narrow
    scope only. D12 (2026-10-05) lifts the refusal of their COMBINATION: N1/N2
    measured, on CalculiX 2.23, that nlgeom + plasticity converges cleanly on
    the finite-strain bar (uniform strain up to e=0.20, identities within
    1.4e-5 to 5e-6) and on the plasticity_cantilever (0 cutbacks); see
    validate_bar_plastic_finite_strain for the gated comparison and D12.3 for
    why the two EXISTING plastic validators (whose own reference is
    linear-geometry) return INCONCLUSIVE, never PASS/FAIL, under nlgeom.
    Each of nlgeom and plasticity, alone or combined, with an offset force, a
    pressure load or a symmetry plane remains refused (D12.4): none of those
    three has been checked at all, under either flag.

    gravity: the parsed GRAVITY (solving.gravity_options.GravityOptions) or
    None (default: every existing 3-argument caller is unchanged). When given,
    gravity with nlgeom, with plasticity, or with a pressure load is refused.

    constraints: the CONSTRAINTS list or None (default: every existing caller is
    unchanged). When an entry carries a "value" (a prescribed displacement, L2.2) the run
    is refused with nlgeom, plasticity, GRAVITY, any load or a symmetry plane, each with
    its own message.

    The rules and their text are in unsupported_problems; this raises the first one.
    """
    found = unsupported_problems(options, loads, symmetry_plane, gravity, constraints)
    if found:
        raise PipelineError(found[0][1])


def material_analysis_problem(options: AnalysisOptions, material_name: str,
                              material_is_plastic: bool) -> tuple[str, str] | None:
    """The rules of check_material_matches_analysis in (branch, message) form (the presolve check
    list builds its ids from the branch); None when the material and the ANALYSIS fit."""
    if material_is_plastic and not options.plasticity:
        return ("plastic_material_elastic_analysis",
                f"Material '{material_name}' has a plasticity curve, but this run's "
                f"ANALYSIS does not switch plasticity on. Solving it would treat the "
                f"material as purely elastic and report stresses beyond yield as if "
                f"they were valid, so the run is refused. Add \"plasticity\": True to "
                f"ANALYSIS, or choose a material without a plasticity curve.")
    if options.plasticity and not material_is_plastic:
        return ("plasticity_without_curve",
                f"ANALYSIS switches plasticity on, but material '{material_name}' has "
                f"no plasticity curve, so there is nothing to apply. Choose a material "
                f"with a plasticity curve, or remove \"plasticity\" from ANALYSIS.")
    return None


def check_material_matches_analysis(options: AnalysisOptions, material_name: str,
                                    material_is_plastic: bool) -> None:
    """A material with a plasticity curve must never be solved as if elastic,
    and plasticity must never be switched on for a material that has no curve."""
    problem = material_analysis_problem(options, material_name, material_is_plastic)
    if problem is not None:
        raise PipelineError(problem[1])
