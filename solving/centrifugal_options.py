"""
CENTRIFUGAL configuration (G7.1.2.a): the body load of a part spinning about a fixed axis, kept apart
from LOADS as GRAVITY is.

A run's optional CENTRIFUGAL block in run_config.py (the JSON key "centrifugal" of `fea setup --config`)
is

    CENTRIFUGAL = {"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}

  speed           the rotational speed, a finite number greater than zero, in `unit`.
  unit            REQUIRED, one of UNITS: "rpm" (revolutions per minute), "rad/s" or "Hz" (revolutions
                  per second). Matched without regard to letter case and written in the spelling of
                  UNITS. Never defaulted: a guessed unit is wrong by a factor of 2 pi or 60.
  axis_point      [x, y, z] in mm, a point of the rotation axis.
  axis_direction  [a, b, c], any vector along the axis that is not zero; its unit vector is used
                  (unit_direction) and its sign is kept.

Scope: the whole part (SCOPE), as for GRAVITY. One centrifugal load per run: the block is one
dictionary, and a list or any other value is refused. Any other key is refused. Absent CENTRIFUGAL
(None) is completely unchanged behaviour. Needs a material with a density (require_material_density).

Units: omega in rad/s and omega^2 in (rad/s)^2; with the density in tonne/mm^3 and lengths in mm, the
body force density rho omega^2 r is in N/mm^3 with no further factor (the pipeline's mm-N-MPa-tonne
system). 1 rpm = 2 pi / 60 rad/s; f in Hz gives omega = 2 pi f.

THE ONE conversion of a speed is omega_rad_s (with omega_squared beside it), and THE ONE normalisation
of an axis direction is unit_direction: every reader of this block (set-up, pre-solve checks, read-back,
and the solver input of a later leaf) calls these two and has no conversion of its own.

The rules of the block live in centrifugal_problems (every problem, each as (branch, message): the
pre-solve check list builds the ids CENTRIFUGAL_* from the branches, solving/presolve_checks.py);
parse_centrifugal turns an accepted block into a frozen CentrifugalOptions.

Not solved in this version: `fea run` stops a run that holds CENTRIFUGAL with NOT_BUILT_TEXT, after the
pre-solve checks and before any mesh test or solver work (run.py), and the convergence study refuses
such a base run before any size is meshed (tools/convergence.py, study_line).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError

ALLOWED_KEYS = {"speed", "unit", "axis_point", "axis_direction"}
UNITS = ("rpm", "rad/s", "Hz")
"""The speed units, in the spelling the block is written with (a unit is matched without regard to
letter case: "RPM" and "hz" are accepted and written as "rpm" and "Hz")."""
SCOPE = "whole part"
"""Where the load acts: every element of the part, as GRAVITY (selected bodies are not offered)."""
TWO_PI = 2.0 * math.pi

BRANCHES = ("not_dict", "unknown_key", "speed_missing", "speed_invalid", "unit_missing", "unit_unknown",
            "omega_too_large", "omega_too_small", "point_missing", "point_invalid",
            "direction_missing", "direction_invalid", "direction_zero")
"""Every branch of centrifugal_problems, in the order they are reported."""

NOT_BUILT_TEXT = ("This run has a centrifugal load, which the solver input does not carry yet; it is "
                  "not solved, so it is never solved without its load. Nothing was meshed or solved.")
"""The ONE line of `fea run` (run.py) on a run with CENTRIFUGAL, until the solver input carries the load.
Not a pre-solve check id."""

_SHOWN_MAX = 80     # characters of a refused value shown in a message


def _shown(value: Any) -> str:
    """repr(value), cut to _SHOWN_MAX characters (a 400-digit number is not printed whole)."""
    text = repr(value)
    if len(text) <= _SHOWN_MAX:
        return text
    return f"{text[:_SHOWN_MAX - 20]}... ({len(text)} characters)"


def _finite(value: Any) -> float | None:
    """The value as a float when it is a finite int or float (never a bool); else None. A number
    too large for a float (a JSON integer of 400 digits) is None, never an OverflowError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _vector3(value: Any) -> tuple[float, float, float] | None:
    """Three finite numbers (a list or tuple) as floats, else None."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    numbers = [_finite(c) for c in value]
    if any(n is None for n in numbers):
        return None
    return (numbers[0], numbers[1], numbers[2])


def exact_text(value: float) -> str:
    """The shortest text that reads back as exactly `value` (repr), without a trailing ".0":
    3000.0 -> "3000", 0.1 -> "0.1", 7.9e-09 -> "7.9e-09". How a number as entered is printed."""
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def canonical_unit(word: Any) -> str | None:
    """The spelling of UNITS that `word` names, without regard to letter case; None for any other
    value (a text that is not a unit, a number, None)."""
    if not isinstance(word, str):
        return None
    for unit in UNITS:
        if word.lower() == unit.lower():
            return unit
    return None


def omega_rad_s(speed: Any, unit: Any) -> float:
    """THE one conversion of a rotational speed to the angular velocity omega in rad/s: rpm x 2 pi / 60,
    Hz x 2 pi, rad/s unchanged. `unit` is matched as canonical_unit matches it. The result may be
    infinite for a huge speed (centrifugal_problems refuses that).

    Raises:
        PipelineError: For a unit that is not one of UNITS, or a speed that is not a finite number.
    """
    canonical = canonical_unit(unit)
    if canonical is None:
        raise PipelineError(_unit_unknown_text(unit))
    value = _finite(speed)
    if value is None:
        raise PipelineError(_speed_invalid_text(speed))
    if canonical == "rpm":
        return value * TWO_PI / 60.0
    if canonical == "Hz":
        return value * TWO_PI
    return value


def omega_squared(speed: Any, unit: Any) -> float:
    """omega^2 in (rad/s)^2 (omega_rad_s squared, as a product: inf for a huge speed, never an
    OverflowError)."""
    omega = omega_rad_s(speed, unit)
    return omega * omega


def unit_direction(vector: Any) -> tuple[float, float, float]:
    """THE one normalisation of an axis direction: the vector is divided first by its largest absolute
    component (so the sum of squares can neither overflow nor underflow: [1e200, 1e200, 0] and
    [1e-200, 0, 0] give (0.7071..., 0.7071..., 0) and (1, 0, 0)), then by its length. The sign is
    kept; a component -0.0 is given as 0.0.

    Raises:
        PipelineError: For a value that is not three finite numbers, or the zero vector.
    """
    numbers = _vector3(vector)
    if numbers is None:
        raise PipelineError(_direction_invalid_text(vector))
    largest = max(abs(c) for c in numbers)
    if largest == 0.0:
        raise PipelineError(DIRECTION_ZERO_TEXT)
    scaled = [c / largest for c in numbers]
    length = math.sqrt(sum(c * c for c in scaled))
    return (scaled[0] / length + 0.0, scaled[1] / length + 0.0, scaled[2] / length + 0.0)


@dataclass(frozen=True)
class CentrifugalOptions:
    """Parsed, validated CENTRIFUGAL configuration of one run. Two are equal when the speed, the unit
    (in the spelling of UNITS), the axis point and the axis direction (as entered, as floats) are."""

    speed: float
    unit: str
    axis_point: tuple[float, float, float]
    axis_direction: tuple[float, float, float]

    @property
    def omega(self) -> float:
        """The angular velocity in rad/s (omega_rad_s)."""
        return omega_rad_s(self.speed, self.unit)

    @property
    def omega_squared(self) -> float:
        """omega^2 in (rad/s)^2 (omega_squared)."""
        return omega_squared(self.speed, self.unit)

    @property
    def unit_direction(self) -> tuple[float, float, float]:
        """The axis direction normalised to unit length, sign kept (unit_direction)."""
        return unit_direction(self.axis_direction)

    def block(self) -> dict[str, Any]:
        """The block as it is written into run_config.py: the keys in the order speed, unit,
        axis_point, axis_direction; the unit in the spelling of UNITS; numbers as floats."""
        return {"speed": self.speed, "unit": self.unit, "axis_point": list(self.axis_point),
                "axis_direction": list(self.axis_direction)}


# --------------------------------------------------------------------------- #
# The rules (one message per branch)
# --------------------------------------------------------------------------- #

DIRECTION_ZERO_TEXT = "CENTRIFUGAL 'axis_direction' is the zero vector; it needs a direction along the axis."


def _units_text() -> str:
    return ", ".join(UNITS)


def _speed_invalid_text(speed: Any) -> str:
    return f"CENTRIFUGAL 'speed' must be a finite number greater than zero, got {_shown(speed)}."


def _unit_unknown_text(unit: Any) -> str:
    return (f"CENTRIFUGAL 'unit' must be one of {_units_text()} (letter case does not matter), "
            f"got {_shown(unit)}.")


def _direction_invalid_text(direction: Any) -> str:
    return ("CENTRIFUGAL 'axis_direction' must be a list of three finite numbers [a, b, c], "
            f"got {_shown(direction)}.")


def centrifugal_problems(spec: Any) -> list[tuple[str, str]]:
    """
    THE place the CENTRIFUGAL block rules live: every problem of `spec` (the raw value of
    run_config.CENTRIFUGAL, not None; at set-up the value of the JSON key "centrifugal"), each as
    (branch, message), in the order of BRANCHES; [] when the block is accepted. The branch is a stable
    short name (the pre-solve check list builds its ids from it, solving/presolve_checks.py), the
    message is the refusal text. A value that is not a dictionary gives that one problem; otherwise
    an unknown key, the speed, the unit, the axis point and the axis direction are each judged. The
    size of omega^2 is judged only when the speed and the unit are accepted: refused when it is not a
    finite number (a huge speed) or not greater than zero (a speed so small that its square is 0).
    """
    if not isinstance(spec, dict):
        return [("not_dict",
                 'CENTRIFUGAL in run_config.py must be a dictionary such as {"speed": 3000, "unit": "rpm", '
                 '"axis_point": [0, 0, 0], "axis_direction": [0, 0, 1]} (one centrifugal load per run; '
                 f"got {_shown(spec)}).")]
    found: list[tuple[str, str]] = []
    unknown = sorted(set(map(str, spec)) - ALLOWED_KEYS)
    if unknown:
        found.append(("unknown_key",
                      f"CENTRIFUGAL has unrecognised key(s): {', '.join(unknown)}. "
                      f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}."))
    speed = None
    if "speed" not in spec:
        found.append(("speed_missing",
                      "CENTRIFUGAL needs a 'speed' (the rotational speed, in its 'unit'); it is never "
                      "defaulted."))
    else:
        speed = _finite(spec["speed"])
        if speed is None or not speed > 0:
            found.append(("speed_invalid", _speed_invalid_text(spec["speed"])))
            speed = None
    unit = None
    if "unit" not in spec:
        found.append(("unit_missing",
                      f"CENTRIFUGAL needs a 'unit' for its 'speed', one of {_units_text()}; it is never "
                      f"defaulted (a guessed unit would be wrong by a factor of 2 pi or 60)."))
    else:
        unit = canonical_unit(spec["unit"])
        if unit is None:
            found.append(("unit_unknown", _unit_unknown_text(spec["unit"])))
    if speed is not None and unit is not None:
        square = omega_squared(speed, unit)
        if not math.isfinite(square):
            found.append(("omega_too_large",
                          f"CENTRIFUGAL 'speed' {exact_text(speed)} {unit} is too large: the square of the "
                          f"angular velocity (omega^2, in (rad/s)^2) is not a finite number."))
        elif not square > 0:
            found.append(("omega_too_small",
                          f"CENTRIFUGAL 'speed' {exact_text(speed)} {unit} is too small: the square of the "
                          f"angular velocity (omega^2, in (rad/s)^2) comes out as 0, so the load would be "
                          f"zero."))
    if "axis_point" not in spec:
        found.append(("point_missing",
                      "CENTRIFUGAL needs an 'axis_point' [x, y, z] in mm, a point of the rotation axis; it "
                      "is never defaulted."))
    elif _vector3(spec["axis_point"]) is None:
        found.append(("point_invalid",
                      "CENTRIFUGAL 'axis_point' must be a list of three finite numbers [x, y, z] in mm, "
                      f"got {_shown(spec['axis_point'])}."))
    if "axis_direction" not in spec:
        found.append(("direction_missing",
                      "CENTRIFUGAL needs an 'axis_direction' [a, b, c], the direction of the rotation "
                      "axis; it is never defaulted."))
    else:
        direction = _vector3(spec["axis_direction"])
        if direction is None:
            found.append(("direction_invalid", _direction_invalid_text(spec["axis_direction"])))
        elif all(c == 0.0 for c in direction):
            found.append(("direction_zero", DIRECTION_ZERO_TEXT))
    return found


def parse_centrifugal(spec: Any) -> CentrifugalOptions | None:
    """
    Parse and validate a run configuration's optional CENTRIFUGAL block.

    Args:
        spec: The value of run_config.CENTRIFUGAL, or None if absent.

    Returns:
        None when spec is None (no centrifugal load: unchanged behaviour), else a CentrifugalOptions.

    Raises:
        PipelineError: If spec is present but refused (the message of its first problem,
            centrifugal_problems).
    """
    if spec is None:
        return None
    problems = centrifugal_problems(spec)
    if problems:
        raise PipelineError(problems[0][1])
    return CentrifugalOptions(speed=_finite(spec["speed"]), unit=canonical_unit(spec["unit"]),
                              axis_point=_vector3(spec["axis_point"]),
                              axis_direction=_vector3(spec["axis_direction"]))


def require_material_density(material: dict[str, Any]) -> float:
    """The density (tonne/mm^3) of the loaded material of a run with a centrifugal load, by the
    pipeline's one density check (core.materials.material_loader.require_density).

    Raises:
        PipelineError: "The centrifugal load needs the material's density: " and the text of that
            check (a material without density, or with one outside its range).
    """
    from core.materials import material_loader

    try:
        return material_loader.require_density(material)
    except PipelineError as exc:
        raise PipelineError(f"The centrifugal load needs the material's density: {exc}") from None


# --------------------------------------------------------------------------- #
# Read-back, summary and the doors that do not solve it yet
# --------------------------------------------------------------------------- #

READBACK_DIGITS = 12
"""Significant digits of omega, omega^2 and the unit direction on the read-back lines."""


def _sig(value: float) -> str:
    return f"{value:.{READBACK_DIGITS}g}"


def readback_lines(options: CentrifugalOptions, material_name: str, density: float) -> list[str]:
    """The read-back of a written run with a centrifugal load (the message of `fea setup --config`,
    tagging.setup_config.written_message): the speed as entered with its unit, omega in rad/s and
    omega^2 in (rad/s)^2 (READBACK_DIGITS significant digits), the scope, the axis point as entered,
    the unit direction (READBACK_DIGITS significant digits), the material's density in tonne/mm^3 as
    its file holds it, and the line that `fea run` does not solve it in this version."""
    point = ", ".join(exact_text(c) for c in options.axis_point)
    direction = ", ".join(_sig(c) for c in options.unit_direction)
    return [
        f"Centrifugal load ({SCOPE}): speed {exact_text(options.speed)} {options.unit} -> omega "
        f"{_sig(options.omega)} rad/s, omega^2 {_sig(options.omega_squared)} (rad/s)^2",
        f"Rotation axis: through ({point}) mm, unit direction ({direction})",
        f"Density of {material_name}: {exact_text(density)} tonne/mm^3",
        "fea run does not solve a run with a centrifugal load in this version (the solver input does "
        "not carry it yet).",
    ]


def summary_record(options: CentrifugalOptions) -> dict[str, Any]:
    """What run.py records for the run summary (postprocessing/run_summary.py): the speed as entered,
    its unit, omega in rad/s, the axis point and the unit direction."""
    return {"speed": options.speed, "unit": options.unit, "omega": options.omega,
            "axis_point": list(options.axis_point), "unit_direction": list(options.unit_direction)}


def describe_line(options: CentrifugalOptions, digits: int = 6) -> str:
    """G7.1.2.f: one display line of a parsed block, for the menu's copy summary
    (tagging.copy_run.summarize) and the report's run summary (viewing.report_writer): "3000 rpm
    (omega 314.159 rad/s) about the axis through (0, 10, 10) mm along (0, 0, 1)". The speed and the
    axis point as entered (exact_text); omega (omega_rad_s) and the unit direction (unit_direction)
    with `digits` significant digits. No conversion of its own: omega and the direction are the
    module's own."""
    point = ", ".join(exact_text(c) for c in options.axis_point)
    direction = ", ".join(f"{c:.{digits}g}" for c in options.unit_direction)
    return (f"{exact_text(options.speed)} {options.unit} (omega {options.omega:.{digits}g} rad/s) about "
            f"the axis through ({point}) mm along ({direction})")


def run_has_centrifugal(run_dir) -> bool:
    """True when the run's run_config.py holds CENTRIFUGAL (any value but None), read as `fea run`
    reads it: the file imported by core.config_loader.load_config_module (the one importer) and
    CENTRIFUGAL by getattr. False when the run holds none, and also when the file is missing or cannot
    be imported or executed: no verdict is given then, and the door goes on as it is built (the reader
    of the analysis type names the file's fault at its own place)."""
    from core import run_layout
    from core.config_loader import load_config_module

    try:
        module = load_config_module(run_layout.config_file(run_dir), "_run_config_centrifugal")
    except Exception:  # noqa: BLE001 - no verdict on a file that cannot be read; never a guess
        return False
    return getattr(module, "CENTRIFUGAL", None) is not None


def study_line(run_label: str) -> str:
    """The ONE line of the convergence study on a base run with a centrifugal load (refused before any
    size is meshed, tools/convergence.py)."""
    return (f"Run {run_label} has a centrifugal load, which the solver input does not carry yet: a "
            f"convergence study of it would solve its size runs without the load, so it is refused. "
            f"Nothing was meshed or solved.")
