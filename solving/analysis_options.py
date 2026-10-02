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

ALLOWED_KEYS = {"nlgeom", "max_increments"}
DEFAULT_MAX_INCREMENTS = 100
MAX_INCREMENTS_LIMIT = 10000


@dataclass(frozen=True)
class AnalysisOptions:
    """Parsed, validated ANALYSIS configuration for one run."""

    nlgeom: bool = False
    max_increments: int = DEFAULT_MAX_INCREMENTS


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
    inc = spec.get("max_increments", DEFAULT_MAX_INCREMENTS)
    if isinstance(inc, bool) or not isinstance(inc, int) \
            or not 1 <= inc <= MAX_INCREMENTS_LIMIT:
        raise PipelineError(
            f"ANALYSIS 'max_increments' must be a whole number from 1 to "
            f"{MAX_INCREMENTS_LIMIT}."
        )
    return AnalysisOptions(nlgeom=nlgeom, max_increments=inc)


def refuse_unsupported(options: AnalysisOptions, loads: list[dict[str, Any]],
                       symmetry_plane: str | None) -> None:
    """Version 1 scope limit: validated or refused, never silently wrong."""
    if not options.nlgeom:
        return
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
    if problems:
        raise PipelineError(
            "Large-deflection analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for geometric nonlinearity, so "
            "the run is refused rather than risk a wrong answer. Remove them, "
            "or turn large deflection off."
        )
