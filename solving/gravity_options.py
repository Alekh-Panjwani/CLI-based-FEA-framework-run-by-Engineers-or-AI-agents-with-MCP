"""
GRAVITY configuration (L1.2): a body (self-weight) load, kept apart from LOADS.

A run's optional GRAVITY block in run_config.py is

    GRAVITY = {"direction": [dx, dy, dz], "g": 9810.0}

direction is the direction the acceleration points (the way a free body would
fall), any non-zero vector, normalised here; it is REQUIRED and never
defaulted. g is the magnitude of the acceleration in mm/s^2 (the pipeline's
unit system is mm-N-MPa-tonne, so standard gravity is 9810 mm/s^2, NOT 9.81);
it defaults to 9810.0 and must be finite and positive. G8.2.2.b: "curve", the
name of a load curve of the run's load history (solving/history_options.py
holds its rules; this module only lets the key stand and carries it in
GravityOptions.curve). Any other key is refused. Absent GRAVITY (None) is
completely unchanged behaviour.

This module is deliberately small and pure, modelled on
solving/analysis_options.py: parse_gravity() turns the raw dict into a typed,
frozen GravityOptions, and has_any_load() is the one shared "does this run have
anything pushing on it" predicate used at every no-load refusal point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError

ALLOWED_KEYS = {"direction", "g", "curve"}
STANDARD_GRAVITY_MM_S2 = 9810.0
UNIT = "mm/s^2"


@dataclass(frozen=True)
class GravityOptions:
    """Parsed, validated GRAVITY configuration for one run."""

    direction: tuple[float, float, float]
    g: float = STANDARD_GRAVITY_MM_S2
    curve: Any = None
    """G8.2.2.b: the "curve" of the block as written (the name of a load curve), or None when the
    block names none. Its rules are solving.history_options.history_problems'."""

    @property
    def unit_direction(self) -> tuple[float, float, float]:
        """The direction normalised to unit length."""
        norm = math.sqrt(sum(c * c for c in self.direction))
        return (self.direction[0] / norm, self.direction[1] / norm,
                self.direction[2] / norm)

    @property
    def vector(self) -> tuple[float, float, float]:
        """The acceleration vector g * unit direction, in mm/s^2."""
        u = self.unit_direction
        return (self.g * u[0], self.g * u[1], self.g * u[2])


def _is_finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def gravity_problem(spec: Any) -> tuple[str, str] | None:
    """
    The one place the GRAVITY block rules live. Returns None when `spec` (the raw value of
    run_config.GRAVITY, not None) is acceptable, else (branch, message): the branch is a stable
    short name (the presolve check list builds its ids from it, solving/presolve_checks.py) and the
    message is the refusal text, byte for byte what parse_gravity has always raised.
    """
    if not isinstance(spec, dict):
        return ("not_dict",
                'GRAVITY in run_config.py must be a dictionary such as '
                '{"direction": [0, 0, -1], "g": 9810.0} (g in mm/s^2).')
    unknown = sorted(set(spec) - ALLOWED_KEYS)
    if unknown:
        return ("unknown_key",
                f"GRAVITY has unrecognised key(s): {', '.join(map(str, unknown))}. "
                f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}.")
    if "direction" not in spec:
        return ("direction_missing",
                "GRAVITY needs a 'direction' [dx, dy, dz]; it is never defaulted "
                "(a guessed direction would give a confident wrong result).")
    direction = spec["direction"]
    if (not isinstance(direction, (list, tuple)) or len(direction) != 3
            or not all(_is_finite_number(c) for c in direction)):
        return ("direction_invalid",
                "GRAVITY 'direction' must be a list of three finite numbers "
                f"[dx, dy, dz], got {direction!r}.")
    if all(float(c) == 0.0 for c in direction):
        return ("direction_zero", "GRAVITY 'direction' is the zero vector; it needs a direction.")
    vector = (float(direction[0]), float(direction[1]), float(direction[2]))
    if not math.isfinite(math.sqrt(sum(c * c for c in vector))):
        return ("direction_too_large", "GRAVITY 'direction' is too large to normalise.")
    g = spec.get("g", STANDARD_GRAVITY_MM_S2)
    if not _is_finite_number(g) or not g > 0:
        return ("g_invalid",
                f"GRAVITY 'g' must be a finite number greater than zero, in {UNIT} "
                f"(standard gravity is {STANDARD_GRAVITY_MM_S2:g} {UNIT}, not 9.81), "
                f"got {g!r}.")
    return None


def parse_gravity(spec: Any) -> GravityOptions | None:
    """
    Parse and validate a run configuration's optional GRAVITY block.

    Args:
        spec: The value of run_config.GRAVITY, or None if absent.

    Returns:
        None when spec is None (no gravity: unchanged behaviour), else a
        GravityOptions.

    Raises:
        PipelineError: If spec is present but malformed (the text of gravity_problem).
    """
    if spec is None:
        return None
    problem = gravity_problem(spec)
    if problem is not None:
        raise PipelineError(problem[1])
    direction = spec["direction"]
    vector = (float(direction[0]), float(direction[1]), float(direction[2]))
    g = spec.get("g", STANDARD_GRAVITY_MM_S2)
    return GravityOptions(direction=vector, g=float(g), curve=spec.get("curve"))


NO_LOADS_TEXT = "The run configuration defines no loads and no prescribed displacement."
"""The one refusal text of a run with nothing driving it (L2.2): no face load, no gravity and
no constraint entry with a "value"."""


def has_any_load(loads: Any, gravity: Any = None, constraints: Any = None,
                 centrifugal: Any = None) -> bool:
    """
    True when a run has something driving it: at least one face load, gravity, a
    centrifugal load (G7.1.2.a), or a prescribed displacement (a constraint entry with a
    "value", L2.2). This is the single predicate behind every "no loads" refusal
    (build_model, guided setup, headless setup).

    Args:
        loads: The LOADS list (may be empty or None).
        gravity: The parsed GRAVITY (a GravityOptions) or None.
        constraints: The CONSTRAINTS list or None (default: unchanged behaviour).
        centrifugal: The parsed CENTRIFUGAL (solving.centrifugal_options.CentrifugalOptions) or
            None (default: unchanged behaviour; the guided setup and the deck builder hand none
            in this version).
    """
    if bool(loads) or gravity is not None or centrifugal is not None:
        return True
    return any(isinstance(e, dict) and "value" in e
               for e in (constraints if isinstance(constraints, (list, tuple)) else ()))


# --------------------------------------------------------------------------- #
# Gravity validation cases (L1.2 Session B)
# --------------------------------------------------------------------------- #

GRAVITY_VALIDATION_CASES = ("hanging_bar_self_weight", "cantilever_self_weight")
"""The validation cases that compare a gravity run against a self-weight closed
form. They need GRAVITY and nothing else pushing on the part; every other case is
refused on a gravity run (its closed form knows nothing of self-weight)."""

_GRAVITY_VALIDATION_KEYS = {"case", "target"}


def gravity_validation_branch(validation: Any, gravity: Any, loads: Any,
                              gravity_key_present: bool | None = None) -> tuple[str, str] | None:
    """
    The rules of gravity_validation_refusal in (branch, message) form: the branch is a stable short
    name (the presolve check list builds its ids from it), the message is the refusal text. None when
    the pairing is allowed. The pre-mesh pairing rules between GRAVITY and the VALIDATION block (one
    place, used by run.py and by headless setup):

      - a gravity validation case on a run without GRAVITY: refused;
      - a gravity validation case with any LOADS entry (face load or pressure):
        refused (the closed form carries self-weight only);
      - a gravity validation case with keys other than "case" and "target", or the
        cantilever case without a "target" tip tag: refused;
      - GRAVITY with any other validation case: refused, naming the reason.

    Geometry-dependent refusals (axis, direction, extents) cannot be made here;
    the validators make them after the solve and label them so.

    gravity_key_present: pass False when GRAVITY is absent from a config that is
    being checked, True when present but possibly refused already (then the
    "no GRAVITY" message is not repeated). Default: derived from `gravity`.
    """
    if not validation or not isinstance(validation, dict):
        return None
    case = str(validation.get("case", "")).lower()
    if gravity_key_present is None:
        gravity_key_present = gravity is not None
    if case in GRAVITY_VALIDATION_CASES:
        if not gravity_key_present:
            return ("needs_gravity", f"Validation case '{case}' compares the run against a self-weight closed "
                    f"form, so the run needs a GRAVITY block. Add GRAVITY, or choose a "
                    f"different validation case.")
        if loads:
            return ("with_loads", f"Validation case '{case}' needs a run whose only load is gravity: LOADS "
                    f"must be empty (a face load or pressure would be compared against a "
                    f"closed form that does not contain it). Remove the LOADS entries, or "
                    f"choose a different validation case.")
        unknown = sorted(set(validation) - _GRAVITY_VALIDATION_KEYS)
        if unknown:
            return ("extra_keys", f"Validation case '{case}' takes only the keys 'case' and 'target', not "
                    f"{', '.join(map(str, unknown))}: everything else (gravity, material, "
                    f"geometry) is read from the run itself.")
        if case == "cantilever_self_weight" and not (
                isinstance(validation.get("target"), str) and validation["target"]):
            return ("target_missing", "Validation case 'cantilever_self_weight' needs \"target\": the name of the "
                    "tag on the free end (the tip), where the deflection is measured.")
        if "target" in validation and not (isinstance(validation["target"], str)
                                           and validation["target"]):
            return ("target_empty", f"Validation case '{case}': \"target\" must be a non-empty tag name.")
        return None
    if gravity is not None:
        return ("non_gravity_case", f"Validation case '{case}' cannot be used on a run with GRAVITY: its closed "
                f"form knows nothing of self-weight, so the verdict would be meaningless. "
                f"Remove GRAVITY, or use one of the gravity validation cases "
                f"({', '.join(GRAVITY_VALIDATION_CASES)}).")
    return None


def gravity_validation_refusal(validation: Any, gravity: Any, loads: Any,
                               gravity_key_present: bool | None = None) -> str | None:
    """
    The pre-mesh pairing rules between GRAVITY and the VALIDATION block (one place, used by run.py
    and by headless setup; the rules and their text are in gravity_validation_branch). Returns a
    refusal message, or None when the pairing is allowed.

    gravity_key_present: pass False when GRAVITY is absent from a config that is being checked, True
    when present but possibly refused already (then the "no GRAVITY" message is not repeated).
    Default: derived from `gravity`.
    """
    found = gravity_validation_branch(validation, gravity, loads, gravity_key_present)
    return None if found is None else found[1]
