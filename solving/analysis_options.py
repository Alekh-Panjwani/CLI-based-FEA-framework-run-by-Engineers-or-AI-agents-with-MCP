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
        PipelineError: If spec is present but malformed.
    """
    if spec is None:
        return AnalysisOptions()
    if not isinstance(spec, dict):
        raise PipelineError("ANALYSIS in run_config.py must be a dictionary.")
    unknown = sorted(set(spec) - ALLOWED_KEYS)
    if unknown:
        raise PipelineError(
            f"ANALYSIS has unrecognised key(s): {', '.join(map(str, unknown))}. "
            f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}."
        )
    nlgeom = spec.get("nlgeom", False)
    if not isinstance(nlgeom, bool):
        raise PipelineError("ANALYSIS 'nlgeom' must be True or False.")
    plasticity = spec.get("plasticity", False)
    if not isinstance(plasticity, bool):
        raise PipelineError("ANALYSIS 'plasticity' must be True or False.")
    strain = spec.get("strain", False)
    if not isinstance(strain, bool):
        raise PipelineError("ANALYSIS 'strain' must be True or False.")
    if strain and plasticity:
        raise PipelineError(
            "ANALYSIS 'strain' is not supported together with plasticity in this slice: the "
            "strain output (O1.1) has only been checked on elastic runs, so the run is refused "
            "rather than risk a wrong answer. Turn 'strain' off, or turn plasticity off."
        )
    inc = spec.get("max_increments", DEFAULT_MAX_INCREMENTS)
    if isinstance(inc, bool) or not isinstance(inc, int) \
            or not 1 <= inc <= MAX_INCREMENTS_LIMIT:
        raise PipelineError(
            f"ANALYSIS 'max_increments' must be a whole number from 1 to "
            f"{MAX_INCREMENTS_LIMIT}."
        )
    return AnalysisOptions(nlgeom=nlgeom, max_increments=inc, plasticity=plasticity,
                           strain=strain)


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


def _refuse_gravity_combinations(options: AnalysisOptions,
                                 loads: list[dict[str, Any]]) -> None:
    """L1.2: GRAVITY (a body load) is validated for linear-static, elastic
    runs with force loads only. Refused loudly, never silently wrong."""
    if options.nlgeom or options.plasticity:
        which = " and ".join(
            name for name, on in (("large deflection (nlgeom)", options.nlgeom),
                                  ("plasticity", options.plasticity)) if on)
        raise PipelineError(
            f"GRAVITY is not supported together with {which}: the self-weight "
            f"load has only been validated for linear-static elastic analysis, "
            f"so the run is refused rather than risk a wrong answer. Remove "
            f"GRAVITY, or turn {which} off."
        )
    if any(str(e.get("type", "force")).lower() == "pressure" for e in loads):
        raise PipelineError(
            "GRAVITY together with a pressure load is not supported yet: the "
            "equilibrium check can compare a pressure load by magnitude only "
            "(its direction comes from the CAD face normal and is not "
            "reliable), so it cannot be combined with a signed body force. "
            "Use a force load instead of the pressure, or remove GRAVITY."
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
    """
    displacement_problems = displacement_options.combination_problems(
        constraints, options, loads, symmetry_plane, gravity)
    if displacement_problems:
        raise PipelineError(" ".join(displacement_problems))
    if gravity is not None:
        _refuse_gravity_combinations(options, loads)
    if not (options.nlgeom or options.plasticity):
        return
    problems = _unsupported_combinations(loads, symmetry_plane)
    if not problems:
        return
    if options.nlgeom:
        raise PipelineError(
            "Large-deflection analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for geometric nonlinearity, so "
            "the run is refused rather than risk a wrong answer. Remove them, "
            "or turn large deflection off."
        )
    raise PipelineError(
        "Plasticity analysis does not yet support: "
        + "; ".join(problems)
        + ". These have not been validated for plasticity, so the run is "
        "refused rather than risk a wrong answer. Remove them, or choose a "
        "material without a plasticity curve."
    )


def check_material_matches_analysis(options: AnalysisOptions, material_name: str,
                                    material_is_plastic: bool) -> None:
    """A material with a plasticity curve must never be solved as if elastic,
    and plasticity must never be switched on for a material that has no curve."""
    if material_is_plastic and not options.plasticity:
        raise PipelineError(
            f"Material '{material_name}' has a plasticity curve, but this run's "
            f"ANALYSIS does not switch plasticity on. Solving it would treat the "
            f"material as purely elastic and report stresses beyond yield as if "
            f"they were valid, so the run is refused. Add \"plasticity\": True to "
            f"ANALYSIS, or choose a material without a plasticity curve."
        )
    if options.plasticity and not material_is_plastic:
        raise PipelineError(
            f"ANALYSIS switches plasticity on, but material '{material_name}' has "
            f"no plasticity curve, so there is nothing to apply. Choose a material "
            f"with a plasticity curve, or remove \"plasticity\" from ANALYSIS."
        )
