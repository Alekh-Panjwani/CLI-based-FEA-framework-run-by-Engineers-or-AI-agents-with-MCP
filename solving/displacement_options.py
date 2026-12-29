"""
Prescribed displacement (L2.2): the optional "value" of a constraint entry.

A CONSTRAINTS entry in run_config.py is

    {"target": TAG, "dof": [1, 2, 3]}                      a plain support (held at zero)
    {"target": TAG, "dof": [1], "value": 0.1}              prescribed displacement

"value" is the displacement in mm, ONE number for every dof of that entry
(dof stays contiguous within 1..3, so a different value per dof needs a
separate entry). Absent "value" is completely unchanged behaviour: the entry is
a support at zero and the .inp is byte-identical to before.

G8.2.2.b: a valued entry may also carry "curve", the name of a load curve of the
run's load history (solving/history_options.py holds its rules, among them that
a support without "value" takes no curve). The key stands in ALLOWED_ENTRY_KEYS,
the twin of tagging/setup_config.py's CONSTRAINT_KEYS; DisplacementEntry does
not carry it (no load history is solved in this version).

G7.2.2.a: an entry may also carry "system", the name of a system of local axes
(solving/local_axes_options.py holds its rules); it stands in ALLOWED_ENTRY_KEYS
for the same reason, and DisplacementEntry does not carry it (a run with local
axes is not solved in this version).

Rules (D2 and R3 of the L2/O2 plan, decided before any measurement):
  * the value is a finite real number: a bool, NaN, inf or a string is refused;
  * the value 0 is REFUSED, with the message that a plain support (an entry
    without "value") is used for zero, so there is one way to say "held at zero";
  * dof 4..6 (rotations) stay refused: solid elements have no rotation;
  * a valued entry and another entry of the SAME tag with an overlapping dof is
    refused (CalculiX gives no warning when one node-DOF has two boundary
    conditions; the last one wins, so the result would be wrong and look fine).
    This module checks the config level only; the node-set level (two tags
    sharing a node) is checked where the node sets are known.

This module is deliberately small and pure, modelled on
solving/gravity_options.py: no I/O, no pipeline imports beyond PipelineError.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError

ALLOWED_ENTRY_KEYS = {"target", "dof", "value", "curve", "system"}
UNIT = "mm"

TEMPORARY_STOP_TEXT = "Prescribed displacement is not complete yet (L2.2 in progress)"
"""TEMPORARY(L2.2-C2a1): the one text of every temporary stop (run.py, build_model,
guided setup and Edit values). It is removed stop by stop as L2.2 completes."""


@dataclass(frozen=True)
class DisplacementEntry:
    """One parsed, validated prescribed-displacement entry."""

    target: str
    dof: tuple[int, ...]
    value: float


def has_value(entry: Any) -> bool:
    """True when this constraint entry carries a "value" key (a prescribed displacement)."""
    return isinstance(entry, dict) and "value" in entry


def valued_entries(constraints: Any) -> list[dict]:
    """The entries of a CONSTRAINTS list that carry a "value" (empty for None or a plain list)."""
    if not isinstance(constraints, (list, tuple)):
        return []
    return [e for e in constraints if has_value(e)]


def has_valued_entry(constraints: Any) -> bool:
    """True when at least one constraint entry carries a "value"."""
    return bool(valued_entries(constraints))


def value_problem(value: Any) -> str | None:
    """None when `value` is a usable prescribed displacement, else the reason (one sentence)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return (f"\"value\" must be a finite number of {UNIT} (not a string, not true/false), "
                f"got {value!r}.")
    if not math.isfinite(value):
        return f"\"value\" must be a finite number, got {value!r} (NaN and infinity are refused)."
    if value == 0:
        return ("\"value\" is 0: a displacement of zero is a plain support. Remove \"value\" "
                "from the entry; a plain support (an entry without \"value\") holds the "
                "degrees of freedom at zero.")
    return None


_AXIS_LETTER = {1: "x", 2: "y", 3: "z"}


def describe_entry(entry: Any) -> str:
    """
    One wording for a valued constraint entry, used by the report, the run summary, the
    equilibrium text and the Copy-a-run summary so they never disagree: the value (mm) and
    the direction, for example "prescribed 0.1 mm in x" or "prescribed -0.05 mm in x, y".
    The value is shown to 10 significant digits, so what is printed is what is applied.
    """
    value = format(float(entry["value"]), ".10g")
    axes = ", ".join(_AXIS_LETTER.get(d, str(d)) for d in entry.get("dof", []))
    return f"prescribed {value} {UNIT} in {axes}"


def dof_problem(dof: Any) -> str | None:
    """None when `dof` is a non-empty, contiguous list of integers within 1..3, else the reason."""
    if (not isinstance(dof, (list, tuple)) or not dof
            or not all(isinstance(d, int) and not isinstance(d, bool) for d in dof)):
        return "\"dof\" must be a non-empty list of integers from 1 to 3."
    if any(d < 1 or d > 3 for d in dof):
        return (f"\"dof\" {list(dof)} has a value outside 1 (x), 2 (y), 3 (z); rotations "
                f"(4 to 6) are not supported (solid elements have no rotation).")
    if sorted(dof) != list(range(min(dof), max(dof) + 1)):
        return f"\"dof\" {list(dof)} is not contiguous; split it into separate constraint entries."
    return None


def parse_displacement_entry(entry: Any) -> DisplacementEntry:
    """
    Parse and validate one valued constraint entry.

    Raises:
        PipelineError: if the entry is not a dict, has an unknown key, has no usable
            target or dof, or has no valid "value" (a plain entry is not parsed here).
    """
    if not isinstance(entry, dict):
        raise PipelineError("A prescribed-displacement entry must be a dictionary "
                            "{\"target\", \"dof\", \"value\"}.")
    unknown = sorted(set(entry) - ALLOWED_ENTRY_KEYS)
    if unknown:
        raise PipelineError(
            f"Constraint entry has unrecognised key(s): {', '.join(map(str, unknown))}. "
            f"Allowed keys: {', '.join(sorted(ALLOWED_ENTRY_KEYS))}.")
    target = entry.get("target")
    if not isinstance(target, str) or not target.strip():
        raise PipelineError("A prescribed-displacement entry needs a non-empty \"target\" tag name.")
    if "value" not in entry:
        raise PipelineError(f"Constraint on '{target}' has no \"value\": it is a plain support.")
    problem = dof_problem(entry.get("dof"))
    if problem:
        raise PipelineError(f"Constraint on '{target}': {problem}")
    problem = value_problem(entry["value"])
    if problem:
        raise PipelineError(f"Constraint on '{target}': {problem}")
    return DisplacementEntry(target=target.upper(),
                             dof=tuple(sorted(entry["dof"])), value=float(entry["value"]))


def same_tag_overlap_problems(constraints: Any) -> list[str]:
    """
    R3, config level: one sentence for every pair of entries of the same tag whose dofs
    overlap when at least one of the two carries a "value". Entries that are not
    well-formed are skipped here (their own checks report them). Plain entries that
    overlap each other (the existing behaviour) are not reported.
    """
    problems: list[str] = []
    if not isinstance(constraints, (list, tuple)):
        return problems
    usable: list[tuple[int, str, set[int], bool]] = []
    for i, entry in enumerate(constraints):
        if not isinstance(entry, dict) or not isinstance(entry.get("target"), str):
            continue
        dof = entry.get("dof")
        if (not isinstance(dof, (list, tuple))
                or not all(isinstance(d, int) and not isinstance(d, bool) for d in dof)):
            continue
        usable.append((i, entry["target"].strip().upper(), set(dof), "value" in entry))
    for a in range(len(usable)):
        for b in range(a + 1, len(usable)):
            i, tag_i, dof_i, valued_i = usable[a]
            j, tag_j, dof_j, valued_j = usable[b]
            if tag_i != tag_j or not (valued_i or valued_j):
                continue
            shared = sorted(dof_i & dof_j)
            if shared:
                problems.append(
                    f"constraints[{i}] and constraints[{j}] both act on tag {tag_i!r} in "
                    f"dof {shared}, and one of them carries a \"value\". A node-DOF with two "
                    f"boundary conditions is refused (the solver would silently use the last "
                    f"one); give each dof to one entry only.")
    return problems


# --------------------------------------------------------------------------- #
# L2.2-C2a2: the combinations a prescribed displacement is refused with (R1) and
# the node-set level overlap (R3).
# --------------------------------------------------------------------------- #

def _valued_names(constraints: Any) -> str:
    return ", ".join(sorted({str(e.get("target", "?")).upper() for e in valued_entries(constraints)}))


def combination_problems(constraints: Any, options: Any, loads: Any, symmetry_plane: Any,
                         gravity: Any) -> list[str]:
    """
    R1: one sentence per unsupported combination of a prescribed displacement (a constraint
    entry with a "value") with large deflection, plasticity, GRAVITY, any load or a symmetry
    plane. Empty when no entry carries a value. A prescribed displacement has been checked
    in a linear-static, elastic, load-free run only (one bar, tet and hex); every other
    combination is refused rather than risk a wrong answer that looks fine.
    """
    if not has_valued_entry(constraints):
        return []
    names = _valued_names(constraints)
    head = f"A prescribed displacement (constraint \"value\" on {names})"
    tail = "so the run is refused rather than risk a wrong answer."
    problems: list[str] = []
    if getattr(options, "nlgeom", False):
        problems.append(
            f"{head} is not supported together with large deflection (nlgeom): it has only "
            f"been checked for linear-static analysis, {tail} Turn large deflection off, or "
            f"remove the \"value\".")
    if getattr(options, "plasticity", False):
        problems.append(
            f"{head} is not supported together with plasticity: it has only been checked for "
            f"elastic analysis, {tail} Use a material without a plasticity curve, or remove "
            f"the \"value\".")
    if gravity is not None:
        problems.append(
            f"{head} is not supported together with GRAVITY: it has only been checked on a "
            f"run driven by the displacement alone, {tail} Remove GRAVITY, or remove the "
            f"\"value\".")
    if loads:
        problems.append(
            f"{head} is not supported together with a load (LOADS is not empty): the "
            f"equilibrium reading for a run driven by a displacement has been checked "
            f"without any applied load, {tail} Remove the loads, or remove the \"value\".")
    if symmetry_plane:
        problems.append(
            f"{head} is not supported together with a symmetry plane ({symmetry_plane}): "
            f"that combination has not been checked, {tail} Remove the symmetry plane, or "
            f"remove the \"value\".")
    return problems


def node_dof_conflicts(constraints: Any, nodes_by_tag: dict[str, Any]) -> list[str]:
    """
    R3, node-set level. One sentence for every node-DOF that sits in a valued entry and in
    ANY other entry (valued or plain, the same tag or another tag, shared nodes included).
    `nodes_by_tag` maps the upper-case tag name to its node ids. Different dofs at a shared
    node are not a conflict. CalculiX gives no warning for two conditions on one node-DOF
    and the last one wins (MEASURED at C1), so this is refused before solving.
    """
    problems: list[str] = []
    if not isinstance(constraints, (list, tuple)):
        return problems
    rows: list[tuple[int, str, set[int], set[int], bool]] = []
    for i, entry in enumerate(constraints):
        tag = str(entry["target"]).upper()
        rows.append((i, tag, {int(d) for d in entry["dof"]},
                     {int(n) for n in nodes_by_tag.get(tag, ())}, has_value(entry)))
    for a in range(len(rows)):
        for b in range(a + 1, len(rows)):
            i, tag_i, dof_i, nodes_i, valued_i = rows[a]
            j, tag_j, dof_j, nodes_j, valued_j = rows[b]
            if not (valued_i or valued_j):
                continue
            dofs = sorted(dof_i & dof_j)
            nodes = sorted(nodes_i & nodes_j)
            if dofs and nodes:
                problems.append(
                    f"constraints[{i}] (tag {tag_i!r}) and constraints[{j}] (tag {tag_j!r}) "
                    f"both act on dof {dofs} of {len(nodes)} shared node(s) (for example node "
                    f"{nodes[0]}), and at least one carries a \"value\". CalculiX gives no "
                    f"warning for two conditions on one node-DOF and the last one wins, so the "
                    f"result would be wrong and look fine; the run is refused. Give each "
                    f"node-DOF to one entry only.")
    return problems


# --------------------------------------------------------------------------- #
# D1 (L2.2 follow-up): the validation case "bar_prescribed_displacement"
# --------------------------------------------------------------------------- #

BAR_VALIDATION_CASE = "bar_prescribed_displacement"
"""The validation case that compares a displacement run against E A delta / L."""

BAR_VALIDATION_KEYS = ("delta", "length", "width", "height", "youngs_modulus")
"""The numbers the VALIDATION block of that case states itself (delta in mm, signed; length, width,
height in mm; Young's modulus in MPa). The closed form is made from these only, never from the run's
CONSTRAINTS "value": the equilibrium check cannot see a wrong value, and a validator that read the value
from CONSTRAINTS could not either."""


def bar_validation_branch(validation: Any, constraints: Any) -> tuple[str, str] | None:
    """
    The rules of bar_validation_refusal in (branch, message) form: the branch is a stable short name (the
    presolve check list builds its ids from it), the message is the refusal text. The pre-mesh rules of the case "bar_prescribed_displacement"
    (one place; run.py, headless setup and
    the validator itself use it). None when the VALIDATION block and the CONSTRAINTS fit the case,
    else one refusal. Returns None for any other case or a non-dict.

    The other combinations the case cannot run with (nlgeom, plasticity, a symmetry plane, GRAVITY, any
    load) are already refused for every run that carries a "value" (combination_problems), and a
    gravity run with a non-gravity case is refused by gravity_validation_refusal; they are not repeated.
    """
    if not isinstance(validation, dict) or str(validation.get("case", "")).lower() != BAR_VALIDATION_CASE:
        return None
    head = f"Validation case '{BAR_VALIDATION_CASE}'"
    valued = valued_entries(constraints)
    if len(valued) != 1:
        return ("valued_entry_count", f"{head} needs exactly one CONSTRAINTS entry with a \"value\" (the driven end); this "
                f"run has {len(valued)}. Add or remove the prescribed displacement, or choose a "
                f"different validation case.")
    if len(valued[0].get("dof", [])) != 1:
        return ("dof_count", f"{head} needs the driven entry to name exactly one dof (the bar axis); "
                f"got {valued[0].get('dof')!r}.")
    allowed = {"case", *BAR_VALIDATION_KEYS}
    unknown = sorted(set(validation) - allowed)
    if unknown:
        return ("unknown_keys", f"{head} takes only the keys 'case', {', '.join(map(repr, BAR_VALIDATION_KEYS))}, "
                f"not {', '.join(map(str, unknown))}.")
    missing = [k for k in BAR_VALIDATION_KEYS if k not in validation]
    if missing:
        return ("missing_keys", f"{head} states the closed form itself and needs {', '.join(missing)} in the "
                f"VALIDATION block: delta (mm, signed, the displacement you expect to be prescribed), "
                f"length, width, height (mm) and youngs_modulus (MPa). It never reads delta from "
                f"CONSTRAINTS (the equilibrium check cannot see a wrong value, so neither could "
                f"this case).")
    for key in BAR_VALIDATION_KEYS:
        number = validation[key]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            return ("not_finite", f"{head}: \"{key}\" must be a finite number, got {number!r}.")
        if key == "delta":
            if number == 0:
                return ("delta_zero", f"{head}: \"delta\" must not be 0 (a zero displacement drives no reaction).")
        elif number <= 0:
            return ("not_positive", f"{head}: \"{key}\" must be positive, got {number!r}.")
    return None


def bar_validation_refusal(validation: Any, constraints: Any) -> str | None:
    """
    The pre-mesh rules of the case "bar_prescribed_displacement" (one place; run.py, headless setup and
    the validator itself use it; the rules and their text are in bar_validation_branch). None when the
    VALIDATION block and the CONSTRAINTS fit the case, else one refusal message. Returns None for any
    other case or a non-dict.
    """
    found = bar_validation_branch(validation, constraints)
    return None if found is None else found[1]
