"""
LOCAL AXES run settings (G7.2.2.a; feature G7.2, FreeCAD row C08): named coordinate systems that a
support or a driven displacement names, kept apart from the entries as CENTRIFUGAL is. The frames
themselves are solving/local_axes.py's (G7.2.2.b; imported, never copied).

A run's optional LOCAL_AXES block in run_config.py (the JSON key "local_axes" of `fea setup --config`)
is a dictionary of NAMED systems (PLAN.md B1, DECISIONS D-designer-20261230-0025-15 and -16):

    LOCAL_AXES = {
        "FRAME": {"type": "rectangular", "x_direction": [1, 1, 0], "xy_direction": [0, 1, 0]},
        "BORE": {"type": "cylindrical", "axis_point": [0, 10, 10], "axis_direction": [1, 0, 0]},
    }

and a CONSTRAINTS entry names one with the key "system":

    {"target": "BORE_FACE", "dof": [1], "system": "BORE"}                  held in r only
    {"target": "END", "dof": [1], "value": 0.1, "system": "FRAME"}          0.1 mm along x'

  name            letters, digits and underscores, beginning with a letter; matched without regard to
                  letter case (in the block and in "system") and written in upper case, as tag names
                  are. At most MAX_SYSTEMS systems (PROVISIONAL).
  rectangular     x' along "x_direction"; y' the part of "xy_direction" at right angles to x'; z' =
                  x' x y'. The frame of CalculiX's *TRANSFORM TYPE=R with a = x_direction, b =
                  xy_direction; the solver input carries the unit x' and y' of solving/local_axes.py as
                  a and b, never the directions as entered (calculix_points; G7.2.2.c E2).
                  Refused: a direction that is the zero vector, and the two directions parallel, that
                  is the sine of the angle between them below RECTANGULAR_PARALLEL_LIMIT (1e-3,
                  PROVISIONAL, Amendment A3: the solver input prints 8 significant digits, which then
                  moves y' by under 1e-4 rad).
  cylindrical     the axis through "axis_point" (mm) along "axis_direction", the same form as the axis
                  of a centrifugal load (solving/centrifugal_options.py, whose unit_direction is THE
                  one normalisation of an axis direction): x' radial, y' tangential, z' axial (the dofs
                  1, 2, 3 read as r, t, z). Refused: an axis direction shorter than AXIS_ZERO_RELATIVE
                  (1e-9) of max(1 mm, the largest |coordinate| of the point). The two CalculiX points
                  are a = axis_point and b = axis_point + the unit direction x L, L = max(1 mm, the
                  largest |coordinate| of axis_point, the extent along the axis of the tags the system
                  holds) (calculix_points; Amendment A3 and G7.2.2.c E2 with its Amendment A2: one L per
                  system; the direction is never written at the length it was given).

Which entries may name a system (PLAN.md B3 with Amendment A1): a plain support and a driven
displacement (a CONSTRAINTS entry), in either type. Refused, each in its own words: a FORCE (every
force is applied through a distributing coupling of its face, where CalculiX does not allow local
axes, and its "vector" and "offset" are read in global axes by every check and report), a PRESSURE
(normal to its face in every frame). GRAVITY and CENTRIFUGAL take no "system" key: their own
unknown-key rules refuse it (GRAVITY_UNKNOWN_KEY, CENTRIFUGAL_UNKNOWN_KEY: gravity is one global
vector, a centrifugal load turns about its own axis). SYMMETRY_PLANE is a plane word and has no place
for one.

A RUN WITH LOCAL AXES (Amendment A4) is a run whose LOCAL_AXES is not None OR that has any CONSTRAINTS
or LOADS entry with the key "system" (has_local_axes). On such a run these are refused, each with its
own words (PLAN.md B4, Amendment A2): a modal run, a buckling run, nlgeom, plasticity, a load history
(CURVES or HISTORY), any VALIDATION block and a CENTRIFUGAL load. GRAVITY stays allowed.

Tag-level rules (the node-level rules are G7.2.2.c's, with solving/local_axes.node_conflicts): one tag
in two systems; a tag in a local entry and in a global entry that holds fewer than three dofs or a
value; a force on a tag that a local entry holds (Critic C-2's tag-level case; the node level, a local
support whose nodes touch a force's coupling face, is G7.2.2.c's).

THE place the rules live is local_axes_problems (every problem, each as (branch, message): the
pre-solve check list builds the ids LOCAL_AXES_* from the branches, solving/presolve_checks.py);
parse_local_axes turns an accepted block into a frozen LocalAxesOptions.

Not solved in this version: `fea run` stops a run with local axes with NOT_BUILT_TEXT, after the
pre-solve checks and before any mesh test or solver work (run.py), and the convergence study refuses
such a base run before any size is meshed (tools/convergence.py, study_line).

Left out (PLAN.md B5): spherical systems, results shown in local axes, element material orientation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError
from solving import centrifugal_options, displacement_options

SYSTEM_KEY = "system"
"""The key by which a CONSTRAINTS entry names a system (in setup_config.CONSTRAINT_KEYS and its twin
displacement_options.ALLOWED_ENTRY_KEYS)."""

RECTANGULAR = "rectangular"
CYLINDRICAL = "cylindrical"
SYSTEM_TYPES = ("rectangular", "cylindrical")
"""The words of a system's "type" (matched without regard to letter case, written in this spelling)."""

ALLOWED_KEYS = {
    "rectangular": ("type", "x_direction", "xy_direction"),
    "cylindrical": ("type", "axis_point", "axis_direction"),
}
"""The keys of one system of each type; every key is required."""

_CALCULIX_TYPE = {RECTANGULAR: "R", CYLINDRICAL: "C"}
LETTERS = {RECTANGULAR: ("x'", "y'", "z'"), CYLINDRICAL: ("r", "t", "z")}
"""The names of the dofs 1, 2, 3 of an entry in a system of each type."""
_CYLINDRICAL_WORDS = ("radial", "tangential", "axial")
_MEANING = {"x_direction": "the direction of the x' axis",
            "xy_direction": "a direction in the x'-y' plane, off the x' axis",
            "axis_point": "a point of the cylinder axis, in mm",
            "axis_direction": "the direction of the cylinder axis (z')"}

MAX_SYSTEMS = 32
"""PROVISIONAL (PLAN.md B2, no physical basis): the largest number of systems one run may define."""

RECTANGULAR_PARALLEL_LIMIT = 1e-3
"""PROVISIONAL (PLAN.md Amendment A3): a rectangular system is refused when |x_direction x
xy_direction| < 1e-3 |x_direction| |xy_direction| (an angle under about 0.057 degrees from 0 or 180).
Stricter than solving/local_axes.PARALLEL_LIMIT_RAD (1e-9), which every accepted system then passes."""

AXIS_ZERO_RELATIVE = 1e-9
"""Amendment A3: a cylindrical axis direction shorter than 1e-9 x max(1 mm, the largest |coordinate| of
axis_point) is refused as zero."""

B_SCALE_FLOOR_MM = 1.0
"""Amendment A3: the length (mm) below which the scale of a cylindrical system's point b is not taken."""

NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

BRANCHES = (
    # the block
    "not_dict", "empty", "too_many", "name_invalid", "name_repeated", "system_not_dict", "type_missing",
    "type_unknown", "unknown_key", "key_missing", "vector_invalid", "direction_zero",
    "directions_parallel", "axis_zero",
    # the entries
    "system_not_name", "system_unknown", "system_without_block", "force_with_system",
    "pressure_with_system",
    # the tags
    "tag_two_systems", "tag_mixed_global", "force_on_local_tag",
    # the rest of a run with local axes
    "with_modal", "with_buckling", "with_nlgeom", "with_plasticity", "with_history", "with_validation",
    "with_centrifugal",
)
"""Every branch of local_axes_problems, in the order of its groups (the block, the entries, the tags,
the rest of the run)."""

NOT_BUILT_TEXT = ("This run has local axes, which the solver input does not carry yet; it is not solved, "
                  "so it is never solved in global axes by mistake. Nothing was meshed or solved.")
"""The ONE line of `fea run` (run.py) on a run with local axes, until the solver input carries them.
Not a pre-solve check id."""

NOT_SOLVED_LINE = ("fea run does not solve a run with local axes in this version (the solver input does not "
                   "carry them yet).")
"""The last read-back line of a written run with local axes."""

READBACK_DIGITS = 6
"""The unit axes x', y', z' on the read-back and in the run summary: rounded to 6 decimals (6 digits for
the components of a unit vector)."""

_SHOWN_MAX = 80     # characters of a refused value shown in a message

RUN_TEXTS = {
    "with_modal": ("A modal run with local axes is refused: local axes are checked for a linear static run "
                   "only (no modal run with local supports has been validated)."),
    "with_buckling": ("A buckling run with local axes is refused: local axes are checked for a linear static "
                      "run only (no buckling run with local supports has been validated)."),
    "with_nlgeom": ("Large deflection (nlgeom) with local axes is refused: whether the solver turns the "
                    "local axes with the part is not established, and local axes are checked for a linear "
                    "static run only."),
    "with_plasticity": ("Plasticity with local axes is refused: local axes are checked for a linear elastic "
                        "static run only."),
    "with_history": ("A load history with local axes is refused: a load history is not solved yet, and "
                     "local axes are checked for one static step only."),
    "with_validation": ("A validation case with local axes is refused: every validation case reads "
                        "displacements and reactions in global axes, and none judges a run with local "
                        "supports."),
    "with_centrifugal": ("A centrifugal load with local axes is refused: the share of the centrifugal load "
                         "taken by held dofs is computed in global axes only, and it is not converted into "
                         "local axes in this version."),
}
"""The words of each refusal of the rest of a run with local axes (branch -> text, in BRANCHES order):
local_axes_problems (set-up and pre-solve) and the deck writer's second guard
(solving/pygccx_builder.py, G7.2.2.c) both take them from here."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _shown(value: Any) -> str:
    """repr(value), cut to _SHOWN_MAX characters."""
    text = repr(value)
    if len(text) <= _SHOWN_MAX:
        return text
    return f"{text[:_SHOWN_MAX - 20]}... ({len(text)} characters)"


def _finite(value: Any) -> float | None:
    """The value as a float when it is a finite int or float (never a bool); else None (a number too
    large for a float too)."""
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
    found = [_finite(c) for c in value]
    if any(n is None for n in found):
        return None
    return (found[0], found[1], found[2])


def _length(vector: tuple[float, float, float]) -> float:
    """|vector| without overflow or underflow (scaled by the largest component first)."""
    largest = max(abs(c) for c in vector)
    if largest == 0.0:
        return 0.0
    return largest * math.sqrt(sum((c / largest) ** 2 for c in vector))


def _six(value: float) -> str:
    """A component of a unit vector rounded to READBACK_DIGITS decimals: 0.7071067811865476 ->
    "0.707107", 1e-17 -> "0", -0.0 -> "0"."""
    return f"{round(float(value), READBACK_DIGITS) + 0.0:.{READBACK_DIGITS}g}"


def _triple(values, form) -> str:
    return "(" + ", ".join(form(v) for v in values) + ")"


def canonical_type(word: Any) -> str | None:
    """The spelling of SYSTEM_TYPES that `word` names, without regard to letter case; else None."""
    if not isinstance(word, str):
        return None
    for kind in SYSTEM_TYPES:
        if word.strip().lower() == kind:
            return kind
    return None


def name_of(value: Any) -> str | None:
    """The stored form of a system name (stripped, upper case) when `value` is a non-empty text; else
    None. Says nothing about whether the name is valid or defined."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().upper()


def _tag_of(entry: dict) -> str:
    target = entry.get("target")
    return target.strip().upper() if isinstance(target, str) and target.strip() else "?"


def _label(kind: str, index: int, entry: dict) -> str:
    return f"{kind}[{index}] (tag {_tag_of(entry)!r})"


def _entries(value: Any) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def entry_label(kind: str, index: int, entry: dict) -> str:
    """How a message names an entry: "constraints[0] (tag 'FIXED_END')" (kind "constraints" or
    "loads")."""
    return _label(kind, index, entry)


def constraint_system_problem(index: int, entry: Any, has_block: bool,
                              defined: list | None) -> tuple[str, str] | None:
    """The problem of the "system" key of ONE CONSTRAINTS entry, as (branch, message), or None (no
    "system", or a name the block defines). `has_block`: the run has LOCAL_AXES; `defined`: the
    upper-case names it defines, sorted (None when the block is not a dictionary: no verdict on the
    name then). Used by local_axes_problems and by the deck writer's second guard (G7.2.2.c)."""
    if not isinstance(entry, dict) or SYSTEM_KEY not in entry:
        return None
    label = entry_label("constraints", index, entry)
    name = name_of(entry[SYSTEM_KEY])
    if name is None:
        return ("system_not_name",
                f"{label}: \"system\" must be the name of a system of LOCAL_AXES (a text), got "
                f"{_shown(entry[SYSTEM_KEY])}; an entry in global axes has no \"system\".")
    if not has_block:
        return ("system_without_block",
                f"{label} names the system {name!r}, but the run has no LOCAL_AXES block that defines it.")
    if defined is not None and name not in defined:
        return ("system_unknown",
                f"{label} names the system {name!r}, which LOCAL_AXES does not define (defined: "
                f"{', '.join(defined) or 'none'}).")
    return None


def load_system_problem(index: int, entry: Any) -> tuple[str, str] | None:
    """The problem of the "system" key of ONE LOADS entry, as (branch, message), or None (no "system"):
    any "system" on a pressure or on a force is refused. Used by local_axes_problems and by the deck
    writer's second guard (G7.2.2.c)."""
    if not isinstance(entry, dict) or SYSTEM_KEY not in entry:
        return None
    label = entry_label("loads", index, entry)
    if str(entry.get("type", "force")).strip().lower() == "pressure":
        return ("pressure_with_system",
                f"{label}: a pressure may not name a system of local axes: it acts normal to its "
                f"face in every frame, so a system adds nothing. Remove \"system\".")
    return ("force_with_system",
            f"{label}: a force may not name a system of local axes in this version. Its "
            f"\"vector\" (and \"offset\") are read in global axes by every check and report, "
            f"and the solver applies a force through a distributing coupling of its face, where "
            f"CalculiX does not allow local axes. Remove \"system\" and give the vector in "
            f"global axes.")


def has_local_axes(spec: Any, constraints: Any = None, loads: Any = None) -> bool:
    """A RUN WITH LOCAL AXES (Amendment A4): LOCAL_AXES is not None, or any CONSTRAINTS or LOADS entry
    holds the key "system" (whatever its value)."""
    if spec is not None:
        return True
    return any(isinstance(entry, dict) and SYSTEM_KEY in entry
               for entry in _entries(constraints) + _entries(loads))


# --------------------------------------------------------------------------- #
# The parsed block
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LocalSystem:
    """One accepted system: its name (upper case), its type (a word of SYSTEM_TYPES) and its two
    vectors as entered (floats): x_direction and xy_direction, or axis_point and axis_direction."""

    name: str
    type: str
    first: tuple[float, float, float]
    second: tuple[float, float, float]

    @property
    def keys(self) -> tuple[str, str]:
        """The names of the two vectors (ALLOWED_KEYS of the type, without "type")."""
        return ALLOWED_KEYS[self.type][1], ALLOWED_KEYS[self.type][2]

    @property
    def letters(self) -> tuple[str, str, str]:
        """The names of the dofs 1, 2, 3 in this system (LETTERS)."""
        return LETTERS[self.type]

    def spec(self) -> dict[str, Any]:
        """The system as it is written into run_config.py: "type" first, then its two vectors."""
        first, second = self.keys
        return {"type": self.type, first: list(self.first), second: list(self.second)}

    def calculix_points(self, extent: float = 0.0) -> tuple[str, tuple[float, float, float],
                                                             tuple[float, float, float]]:
        """THE points of the CalculiX *TRANSFORM card of this system, (TYPE, a, b), the form
        solving/local_axes.py takes (G7.2.2.c E2 with its Amendment A2; the deck writer, its node
        rules and its metadata use these numbers and no others):
          ("R", x', y'): the unit x' and y' of solving/local_axes.rectangular_frame (orthonormal), never
              the directions as entered (G7.2.2.b CRITIC_WORK N-1: near-parallel directions printed at
              8 digits could tilt y' in the solver);
          ("C", axis_point, axis_point + unit direction x L), L = max(1 mm, the largest |coordinate| of
              axis_point, `extent`) (Amendment A3), `extent` the largest extent (mm) along the axis of
              the tags the system holds (axial_extent; 0 when none is known).
        Raises PipelineError for an extent that is not a finite number of at least 0."""
        if self.type == RECTANGULAR:
            x, y, _ = self.rectangular_axes()
            return _CALCULIX_TYPE[RECTANGULAR], (x[0], x[1], x[2]), (y[0], y[1], y[2])
        span = _finite(extent)
        if span is None or span < 0.0:
            raise PipelineError(f"Local axes {self.name!r}: the extent along the axis must be a finite number "
                                f"of at least 0 mm, got {_shown(extent)}.")
        unit = centrifugal_options.unit_direction(self.second)
        scale = max(B_SCALE_FLOOR_MM, max(abs(c) for c in self.first), span)
        b = tuple(p + u * scale for p, u in zip(self.first, unit))
        return _CALCULIX_TYPE[CYLINDRICAL], self.first, (b[0], b[1], b[2])

    def axial_extent(self, points) -> float:
        """The extent (mm) of `points` (x, y, z) along the axis of a cylindrical system: the largest
        minus the smallest (p - axis_point) . z' (z' = unit_axis); 0.0 for no points. Raises
        PipelineError on a rectangular system."""
        if self.type != CYLINDRICAL:
            raise PipelineError(f"Local axes {self.name!r} is rectangular: it has no axis.")
        unit = self.unit_axis()
        along = [sum((float(p[i]) - self.first[i]) * unit[i] for i in range(3)) for p in points]
        return max(along) - min(along) if along else 0.0

    def rectangular_axes(self) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """x', y', z' of a rectangular system in global components, from solving/local_axes.py
        (rectangular_frame of its CalculiX points). Raises PipelineError on a cylindrical system."""
        if self.type != RECTANGULAR:
            raise PipelineError(f"Local axes {self.name!r} is cylindrical: its frame turns from node to node.")
        from solving import local_axes
        frame = local_axes.rectangular_frame(self.first, self.second)
        return tuple(tuple(float(c) for c in row) for row in frame)

    def unit_axis(self) -> tuple[float, float, float]:
        """z' of a cylindrical system: the unit axis direction (centrifugal_options.unit_direction)."""
        return centrifugal_options.unit_direction(self.second)


@dataclass(frozen=True)
class LocalAxesOptions:
    """The parsed, accepted LOCAL_AXES of one run: its systems in the order given. Two are equal when
    every system's name, type and vectors (as floats) are."""

    systems: tuple[LocalSystem, ...]

    def get(self, name: Any) -> LocalSystem | None:
        """The system that `name` names (matched without regard to letter case), or None."""
        wanted = name_of(name)
        for system in self.systems:
            if system.name == wanted:
                return system
        return None

    def block(self) -> dict[str, dict[str, Any]]:
        """The block as it is written into run_config.py: {NAME: spec} in the order given."""
        return {system.name: system.spec() for system in self.systems}


# --------------------------------------------------------------------------- #
# The rules (one message per branch)
# --------------------------------------------------------------------------- #

def _system_problems(name: str, spec: Any) -> list[tuple[str, str]]:
    """The problems of ONE system of the block (its name already stored upper case)."""
    head = f"LOCAL_AXES system {name!r}"
    if not isinstance(spec, dict):
        return [("system_not_dict",
                 f"{head} must be a dictionary with a \"type\" (\"rectangular\" or \"cylindrical\") and its "
                 f"two vectors, got {_shown(spec)}.")]
    if "type" not in spec:
        return [("type_missing",
                 f"{head} needs a \"type\": \"rectangular\" or \"cylindrical\"; it is never defaulted.")]
    kind = canonical_type(spec["type"])
    if kind is None:
        return [("type_unknown",
                 f"{head}: \"type\" must be \"rectangular\" or \"cylindrical\" (letter case does not matter), "
                 f"got {_shown(spec['type'])}. Spherical systems are not offered.")]
    found: list[tuple[str, str]] = []
    allowed = ALLOWED_KEYS[kind]
    unknown = sorted(set(map(str, spec)) - set(allowed))
    if unknown:
        found.append(("unknown_key",
                      f"{head} ({kind}) has unrecognised key(s): {', '.join(unknown)}. A {kind} system "
                      f"takes: {', '.join(allowed)}."))
    missing = [key for key in allowed[1:] if key not in spec]
    if missing:
        found.append(("key_missing",
                      f"{head} ({kind}) needs " + " and ".join(f"\"{key}\" ({_MEANING[key]})" for key in missing)
                      + "; never defaulted."))
    vectors = {}
    for key in allowed[1:]:
        if key not in spec:
            continue
        vector = _vector3(spec[key])
        if vector is None:
            found.append(("vector_invalid",
                          f"{head}: \"{key}\" must be three finite numbers [x, y, z], got {_shown(spec[key])}."))
        else:
            vectors[key] = vector
    if kind == RECTANGULAR:
        zero = [key for key in allowed[1:] if key in vectors and _length(vectors[key]) == 0.0]
        for key in zero:
            found.append(("direction_zero",
                          f"{head}: \"{key}\" is the zero vector; it needs a direction ({_MEANING[key]})."))
        if len(vectors) == 2 and not zero:
            a = centrifugal_options.unit_direction(vectors["x_direction"])
            b = centrifugal_options.unit_direction(vectors["xy_direction"])
            cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            if _length(cross) < RECTANGULAR_PARALLEL_LIMIT:
                found.append(("directions_parallel",
                              f"{head}: \"x_direction\" and \"xy_direction\" are parallel (the sine of the angle "
                              f"between them is below {RECTANGULAR_PARALLEL_LIMIT:g}, an angle under about 0.057 "
                              f"degrees from 0 or 180), so the x'-y' plane is not defined. Give an "
                              f"\"xy_direction\" well off the x' axis."))
    elif "axis_direction" in vectors:
        size = max(B_SCALE_FLOOR_MM, max(abs(c) for c in vectors.get("axis_point", (0.0, 0.0, 0.0))))
        if _length(vectors["axis_direction"]) < AXIS_ZERO_RELATIVE * size:
            found.append(("axis_zero",
                          f"{head}: \"axis_direction\" is the zero vector (or shorter than {AXIS_ZERO_RELATIVE:g} "
                          f"of the size of \"axis_point\"), so the cylinder axis is not defined."))
    return found


def block_problems(spec: Any) -> list[tuple[str, str]]:
    """Every problem of the LOCAL_AXES block itself (not None), each as (branch, message): its form,
    its names, and each system in the order given. [] when the block is accepted."""
    if not isinstance(spec, dict):
        return [("not_dict",
                 'LOCAL_AXES in run_config.py must be a dictionary of named systems such as {"BORE": {"type": '
                 '"cylindrical", "axis_point": [0, 0, 0], "axis_direction": [0, 0, 1]}} (got '
                 f"{_shown(spec)}).")]
    if not spec:
        return [("empty", "LOCAL_AXES holds no system: define at least one named system, or remove the block.")]
    found: list[tuple[str, str]] = []
    if len(spec) > MAX_SYSTEMS:
        found.append(("too_many", f"LOCAL_AXES holds {len(spec)} systems; at most {MAX_SYSTEMS} are accepted."))
    seen: dict[str, list] = {}
    for raw in spec:
        if not isinstance(raw, str) or NAME_PATTERN.fullmatch(raw.strip()) is None:
            found.append(("name_invalid",
                          f"LOCAL_AXES system name {_shown(raw)} is not valid: a name is letters, digits and "
                          f"underscores and begins with a letter (it is matched without regard to letter case "
                          f"and written in upper case)."))
            continue
        seen.setdefault(raw.strip().upper(), []).append(raw)
    for name, spellings in seen.items():
        if len(spellings) > 1:
            found.append(("name_repeated",
                          f"LOCAL_AXES names the system {name!r} more than once ({', '.join(map(repr, spellings))}): "
                          f"names are matched without regard to letter case."))
    for raw, system in spec.items():
        if isinstance(raw, str) and NAME_PATTERN.fullmatch(raw.strip()) is not None:
            found.extend(_system_problems(raw.strip().upper(), system))
    return found


def _entry_problems(spec: Any, constraints: list, loads: list) -> list[tuple[str, str]]:
    """The problems of the "system" key of each entry, in the order of the entries (constraints first)."""
    defined = None
    if isinstance(spec, dict):
        defined = sorted({raw.strip().upper() for raw in spec if isinstance(raw, str) and raw.strip()})
    found: list[tuple[str, str]] = []
    for index, entry in enumerate(constraints):
        problem = constraint_system_problem(index, entry, spec is not None, defined)
        if problem is not None:
            found.append(problem)
    for index, entry in enumerate(loads):
        problem = load_system_problem(index, entry)
        if problem is not None:
            found.append(problem)
    return found


def _rows(constraints: list) -> list[tuple[int, str, str | None, set, bool]]:
    """(index, TAG, SYSTEM or None, dofs, driven) of every constraint entry the tag rules can judge: a
    dictionary with a tag name, a usable "dof" and, when it has "system", a text there. Entries that
    are not well-formed are left to their own checks."""
    rows = []
    for index, entry in enumerate(constraints):
        if not isinstance(entry, dict) or _tag_of(entry) == "?":
            continue
        if displacement_options.dof_problem(entry.get("dof")) is not None:
            continue
        system = None
        if SYSTEM_KEY in entry:
            system = name_of(entry[SYSTEM_KEY])
            if system is None:
                continue
        rows.append((index, _tag_of(entry), system, set(entry["dof"]), "value" in entry))
    return rows


def _dof_words(dofs: set) -> str:
    return f"dof {sorted(dofs)}"


def _tag_problems(constraints: list, loads: list) -> list[tuple[str, str]]:
    """The tag-level rules: one tag in two systems; a tag local in one entry and global in another
    that holds fewer than three dofs or a value; a force on a tag a local entry holds."""
    rows = _rows(constraints)
    found: list[tuple[str, str]] = []
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            i, tag_i, system_i, _, _ = rows[a]
            j, tag_j, system_j, dofs_j, driven_j = rows[b]
            if tag_i != tag_j or system_i == system_j:
                continue
            if system_i is not None and system_j is not None:
                found.append(("tag_two_systems",
                              f"constraints[{i}] and constraints[{j}] put tag {tag_i!r} in two systems of local "
                              f"axes ({system_i!r} and {system_j!r}). A node takes one system: CalculiX applies "
                              f"only the last local axes given for a node, so the dofs of the other entry would "
                              f"be read in the wrong axes. Give both entries one system."))
                continue
            local, glob = (rows[a], rows[b]) if system_i is not None else (rows[b], rows[a])
            _, _, _, dofs_g, driven_g = glob
            if len(dofs_g) == 3 and not driven_g:
                continue
            found.append(("tag_mixed_global",
                          f"constraints[{local[0]}] holds tag {tag_i!r} in local axes {local[2]!r} and "
                          f"constraints[{glob[0]}] holds it in GLOBAL axes ({_dof_words(dofs_g)}"
                          f"{' with a value' if driven_g else ''}). On a node in local axes the solver reads "
                          f"every dof in those axes, so the global dof would act along a local axis. Nothing "
                          f"is converted: put constraints[{glob[0]}] in local axes {local[2]!r} too, or hold "
                          f"all three of its dofs without a value."))
    local_rows = [row for row in rows if row[2] is not None]
    for j, entry in enumerate(loads):
        if not isinstance(entry, dict) or str(entry.get("type", "force")).strip().lower() == "pressure":
            continue
        tag = _tag_of(entry)
        holder = next((row for row in local_rows if row[1] == tag), None)
        if holder is not None:
            found.append(("force_on_local_tag",
                          f"loads[{j}] puts a force on tag {tag!r}, which constraints[{holder[0]}] holds in "
                          f"local axes {holder[2]!r}. The solver applies a force through a distributing "
                          f"coupling of its face, and CalculiX does not allow local axes on the nodes of such "
                          f"a coupling. Put the force on another face, or hold this tag in global axes."))
    return found


def _run_problems(analysis: Any, validation: Any, centrifugal: Any, curves: Any,
                  history: Any) -> list[tuple[str, str]]:
    """What a run with local axes may not stand with (PLAN.md B4, Amendment A2), in BRANCHES order."""
    from solving import analysis_options, history_options

    found: list[tuple[str, str]] = []
    if analysis_options.is_modal(analysis):
        found.append(("with_modal", RUN_TEXTS["with_modal"]))
    if analysis_options.is_buckling(analysis):
        found.append(("with_buckling", RUN_TEXTS["with_buckling"]))
    if isinstance(analysis, dict) and analysis.get("nlgeom") is True:
        found.append(("with_nlgeom", RUN_TEXTS["with_nlgeom"]))
    if isinstance(analysis, dict) and analysis.get("plasticity") is True:
        found.append(("with_plasticity", RUN_TEXTS["with_plasticity"]))
    if history_options.has_history(curves, history):
        found.append(("with_history", RUN_TEXTS["with_history"]))
    if validation is not None:
        found.append(("with_validation", RUN_TEXTS["with_validation"]))
    if centrifugal is not None:
        found.append(("with_centrifugal", RUN_TEXTS["with_centrifugal"]))
    return found


def local_axes_problems(spec: Any, *, constraints: Any = None, loads: Any = None, analysis: Any = None,
                        validation: Any = None, centrifugal: Any = None, curves: Any = None,
                        history: Any = None) -> list[tuple[str, str]]:
    """
    THE place the rules of local axes live: every problem, each as (branch, message); [] for a run
    that passes, and always [] for a run without LOCAL_AXES and without any "system" key.

    `spec` is the raw LOCAL_AXES (None: absent); the other arguments are the raw CONSTRAINTS, LOADS,
    ANALYSIS, VALIDATION, CENTRIFUGAL, CURVES and HISTORY of the run (at set-up the values of the JSON
    keys). The order: the block's problems (block_problems), then the "system" of each entry
    (constraints first, then loads), then the tag rules, then, on a run with local axes
    (has_local_axes), what it may not stand with. Never raises on a value of any form: what it cannot
    judge is left to that value's own checks.
    """
    constraints_list, loads_list = _entries(constraints), _entries(loads)
    found: list[tuple[str, str]] = []
    if spec is not None:
        found.extend(block_problems(spec))
    found.extend(_entry_problems(spec, constraints_list, loads_list))
    found.extend(_tag_problems(constraints_list, loads_list))
    if has_local_axes(spec, constraints, loads):
        found.extend(_run_problems(analysis, validation, centrifugal, curves, history))
    return found


def parse_local_axes(spec: Any) -> LocalAxesOptions | None:
    """
    Parse and validate a run configuration's optional LOCAL_AXES block.

    Returns:
        None when spec is None (no local axes block), else a LocalAxesOptions: each system with its
        name in upper case, its type in the spelling of SYSTEM_TYPES and its two vectors as floats, in
        the order given.

    Raises:
        PipelineError: If the block itself is refused (the message of its first problem,
            block_problems). The entries and the rest of the run are judged by local_axes_problems.
    """
    if spec is None:
        return None
    problems = block_problems(spec)
    if problems:
        raise PipelineError(problems[0][1])
    systems = []
    for raw, system in spec.items():
        kind = canonical_type(system["type"])
        first, second = ALLOWED_KEYS[kind][1], ALLOWED_KEYS[kind][2]
        systems.append(LocalSystem(name=raw.strip().upper(), type=kind, first=_vector3(system[first]),
                                   second=_vector3(system[second])))
    return LocalAxesOptions(systems=tuple(systems))


# --------------------------------------------------------------------------- #
# Read-back, summary and the doors that do not solve it yet
# --------------------------------------------------------------------------- #

def held_words(dofs, system: LocalSystem | None) -> str:
    """The dofs of an entry in its system's own letters: "r (radial), t (tangential)" (cylindrical),
    "x', y'" (rectangular); "dof [..]" when the system is not known."""
    if system is None:
        return _dof_words(set(dofs))
    names = []
    for d in sorted(dofs):
        letter = system.letters[d - 1]
        names.append(f"{letter} ({_CYLINDRICAL_WORDS[d - 1]})" if system.type == CYLINDRICAL else letter)
    return ", ".join(names)


def describe_system(system: LocalSystem) -> str:
    """One line of a system: its type, its vectors as entered and its unit axes to 6 digits. Rectangular:
    "FRAME (rectangular): x_direction (1, 1, 0), xy_direction (0, 1, 0) -> x' (0.707107, 0.707107, 0), y'
    (-0.707107, 0.707107, 0), z' (0, 0, 1)". Cylindrical: "BORE (cylindrical): axis_point (0, 10, 10) mm,
    axis_direction (2, 0, 0) -> x' radial, y' tangential, z' axial along (1, 0, 0)"."""
    exact = centrifugal_options.exact_text
    first, second = system.keys
    if system.type == RECTANGULAR:
        x, y, z = system.rectangular_axes()
        return (f"{system.name} (rectangular): {first} {_triple(system.first, exact)}, {second} "
                f"{_triple(system.second, exact)} -> x' {_triple(x, _six)}, y' {_triple(y, _six)}, z' "
                f"{_triple(z, _six)}")
    return (f"{system.name} (cylindrical): {first} {_triple(system.first, exact)} mm, {second} "
            f"{_triple(system.second, exact)} -> x' radial, y' tangential, z' axial along "
            f"{_triple(system.unit_axis(), _six)}")


def describe_entry(entry: dict, options: LocalAxesOptions | None) -> str:
    """A CONSTRAINTS entry that names a system, in that system's letters: "held in r (radial) in local
    axes BORE" or "prescribed 0.1 mm in x' in local axes FRAME"."""
    name = name_of(entry.get(SYSTEM_KEY)) or "?"
    system = options.get(name) if options is not None else None
    words = held_words(entry.get("dof", []), system)
    if "value" in entry:
        value = format(float(entry["value"]), ".10g")
        return f"prescribed {value} {displacement_options.UNIT} in {words} in local axes {name}"
    return f"held in {words} in local axes {name}"


def readback_lines(options: LocalAxesOptions, constraints: Any) -> list[str]:
    """The read-back of a written run with local axes (the message of `fea setup --config`,
    tagging.setup_config.written_message): one line per system (describe_system), one line per
    CONSTRAINTS entry that names a system (its tag and held dofs in the system's letters,
    describe_entry), and the line that `fea run` does not solve it in this version."""
    lines = [f"Local axes {describe_system(system)}" for system in options.systems]
    for index, entry in enumerate(_entries(constraints)):
        if isinstance(entry, dict) and SYSTEM_KEY in entry:
            kind = "Driven displacement" if "value" in entry else "Support"
            lines.append(f"{kind} {_tag_of(entry)} (constraints[{index}]): {describe_entry(entry, options)}")
    lines.append(NOT_SOLVED_LINE)
    return lines


def summary_record(options: LocalAxesOptions) -> dict[str, Any]:
    """What run.py records for the run summary (postprocessing/run_summary.py): the block as written
    (LocalAxesOptions.block, plain lists and texts) and one line per system (describe_system)."""
    return {"block": options.block(), "lines": [describe_system(system) for system in options.systems]}


def options_of_record(record: Any) -> LocalAxesOptions | None:
    """The LocalAxesOptions of a summary_record (its "block" parsed again), or None when the record
    does not hold an accepted block."""
    try:
        return parse_local_axes(record.get("block")) if isinstance(record, dict) else None
    except PipelineError:
        return None


def run_has_local_axes(run_dir) -> bool:
    """True when the run is a run with local axes (has_local_axes of its LOCAL_AXES, CONSTRAINTS and
    LOADS), read as `fea run` reads them: the file imported by core.config_loader.load_config_module
    (the one importer), the names by getattr. False when the run has none, and also when the file is
    missing or cannot be imported or executed: no verdict is given then, and the door goes on as it is
    built (the reader of the analysis type names the file's fault at its own place)."""
    from core import run_layout
    from core.config_loader import load_config_module

    try:
        module = load_config_module(run_layout.config_file(run_dir), "_run_config_local_axes")
        return has_local_axes(getattr(module, "LOCAL_AXES", None), getattr(module, "CONSTRAINTS", None),
                              getattr(module, "LOADS", None))
    except Exception:  # noqa: BLE001 - no verdict on a file that cannot be read; never a guess
        return False


def study_line(run_label: str) -> str:
    """The ONE line of the convergence study on a base run with local axes (refused before any size is
    meshed, tools/convergence.py)."""
    return (f"Run {run_label} has local axes, which the solver input does not carry yet: fea run stops such "
            f"a run, so a convergence study of it is refused before any size is meshed. Nothing was meshed "
            f"or solved.")
