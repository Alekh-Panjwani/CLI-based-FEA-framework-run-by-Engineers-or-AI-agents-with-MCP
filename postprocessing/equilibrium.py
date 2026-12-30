"""
Equilibrium check: do the reactions balance the applied load?

WHY THIS MATTERS MORE THAN IT SOUNDS
------------------------------------
Every validation case in this pipeline compares against a known answer - a
closed-form expression or a published benchmark. A real part has neither. The
only thing available is engineering judgement, and "it looks about right" is
the least reliable check there is, because a result can look entirely
reasonable while answering a different question to the one intended.

Equilibrium needs no reference answer. Whatever load goes in must come back out
through the constraints, on any geometry, under any loading. If the two do not
balance, something is wrong regardless of how plausible the picture looks.

WHAT IT CATCHES
---------------
- a load applied to the wrong face, or in the wrong direction
- a constraint nobody intended quietly carrying part of the load
- an over-constrained model where extra restraint absorbs force
- a magnitude entered in the wrong units
- a coupling that failed to attach to the surface it was meant to

WHAT IT DOES NOT CATCH
----------------------
A model that is in equilibrium can still be wrong: the mesh may be too coarse,
the material may be wrong, the load may be a bad idealisation of reality. This
is a necessary condition, not a sufficient one, and it is reported as such.

ON NODAL FORCES
---------------
CalculiX writes nodal forces at every node, not only at constrained ones. Away
from a constraint these are internal forces that cancel against neighbouring
elements, so summing over the whole model always gives approximately zero and
tells you nothing. The sum has to be taken over the constrained nodes alone,
which is where the reactions actually live.

A LOAD HISTORY (G8.2.2.e)
-------------------------
check_history_equilibrium checks the balance at EACH output time of a load
history, with every load at its nominal value times its curve factor at that
time, by the same rule as check_equilibrium (it calls it once per time, with the
floors of the history), and checks that the driven nodes of a prescribed
displacement followed value x factor. Its text has one head, one line per time
(and one driven-value line per time), and the full block of check_equilibrium
for the first time that does not balance only. Nothing here is wired into
`fea run` yet (run.py refuses every history before the mesh; G8.2.2.g).

SUPPORTS HELD IN LOCAL AXES (G7.2.2.e)
--------------------------------------
A constraint entry may name a system of local axes (its key "system", G7.2.2.a);
its dofs 1, 2, 3 are then the local x', y', z' (r, t, z of a cylindrical
system) of each of its nodes. The printed nodal force RF is taken in GLOBAL
axes, as the parser gives it. For such a run (any entry names a system) the
held part of RF is formed per node, in that node's own frame Q (rows x', y', z',
solving.local_axes; one frame per node for a cylindrical system):

    held force of a node  =  P f,   P = Q^T diag(m) Q

with m the UNION of the local dofs that every entry of the node's system holds
there, so a node-DOF held by two entries counts once; a node that a global
entry holds in all three dofs has P = I (held in every direction, whatever the
frame). Nodes held only by global entries keep the global rule (P = diag of the
held global dofs). The reaction, the gravity load on the held node-DOFs and the
moments about the origin are summed from these per-node held forces, back in
global axes; ConstrainedReaction.mask is then None (no global mask describes a
local hold) and its held_force / held_part give the held part per node. Each
entry's own row is the sum of Q^T diag(m_e) Q f over its own nodes and dofs, and
the reaction scale of a driven run takes, for an entry in local axes, the NORM
OF ITS SUMMED HELD LOCAL COMPONENTS, S = sum over its nodes of diag(m_e) Q f
(for a cylindrical entry the sums of radial, tangential and axial force over
the dofs it holds): for a frame equal to the global axes this is the norm of
the entry's global sum, the rule of a global entry; around a ring held radially
it is the sum of the radial forces, where the vector sum in global axes cancels
(G7.2.2.e round 2: a sum of per-node magnitudes would inflate the scale of an
entry whose node forces cancel, a clamp under bending). The frames come from the
build metadata, metadata["local_axes"] of solving/pygccx_builder.py, handed in
as `local_axes`; an entry whose system or tag that record does not hold, a
cylindrical system without node coordinates, and every node the node rules of
solving.local_axes refuse (two systems on a node, a node on the axis, a local
node with a global entry of fewer than three dofs or a value) are refused in
one line (LocalAxesRefused), never read in global axes. Runs whose entries name
no system take the path above unchanged.
"""

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

RELATIVE_TOLERANCE = 0.005
"""Residual above 0.5% of the applied load is reported as an imbalance."""

ABSOLUTE_FLOOR = 1e-3
"""Residuals below this many newtons are numerical noise, not an imbalance."""

MOMENT_ABSOLUTE_FLOOR = 1.0
"""Residuals below this many newton-millimetres are numerical noise, not an
imbalance. Force and moment are different units (N versus N*mm), so this
needs its own floor rather than reusing ABSOLUTE_FLOOR - a force-scale
floor would be meaningless applied to a moment."""


# ---------------------------------------------------------------------------------------------
# G7.2.2.e: supports held in local axes (module docstring, SUPPORTS HELD IN LOCAL AXES)
# ---------------------------------------------------------------------------------------------

class LocalAxesRefused(PipelineError):
    """G7.2.2.e (PLAN.md E2, E5): a sum over held node-DOFs that cannot be formed as given for a
    constraint entry held in local axes (it names a system): refused in ONE line (no line break),
    never read in global axes. The reaction probe answers it with its reason word local_axes_run."""


MOMENT_MASK_LOCAL_TEXT = (
    "Moment check: a constraint entry is held in local axes, and no mask of global dofs describes a "
    "local hold, so the reaction moment is not formed from a mask; it needs the held force per node "
    "(constrained_reaction with the run's local axes). Refusing to compute it.")
"""The one line of reaction_moment_about_origin on a run with local axes given no held_force."""

TAG_LOCAL_TEXT = (
    "Tag {tag} is held in local axes {systems}. The reaction of one tag (fea reaction) reads the DOFs "
    "a tag holds in global axes only in this version, so the reaction of this tag is not given. "
    "Refused.")
"""The one line of tag_resultant (and of the reaction probe, reason local_axes_run) for a tag whose
own constraint entries name a system of local axes."""

_LOCAL_TYPE_WORD = {"R": "rectangular", "C": "cylindrical"}
"""metadata["local_axes"] "type" letter (CalculiX's *TRANSFORM TYPE) -> the word of
solving.local_axes_options (its LETTERS)."""


def names_local_axes(constraints: Any) -> bool:
    """True when any constraint entry holds the key "system" (solving.local_axes_options.SYSTEM_KEY),
    whatever its value: a run with local axes by its entries (G7.2.2.e)."""
    from solving.local_axes_options import SYSTEM_KEY

    return any(isinstance(entry, dict) and SYSTEM_KEY in entry for entry in (constraints or ()))


def entry_system(entry: dict[str, Any]) -> str | None:
    """The upper-case name of the system of local axes a constraint entry names (its "system", as
    solving.local_axes_options.name_of stores it), or None for an entry in global axes (no key). An
    entry whose "system" is not a usable name is refused (LocalAxesRefused): never read in global
    axes."""
    from solving.local_axes_options import SYSTEM_KEY, name_of

    if not isinstance(entry, dict) or SYSTEM_KEY not in entry:
        return None
    name = name_of(entry[SYSTEM_KEY])
    if name is None:
        raise LocalAxesRefused(
            f"Equilibrium check: the constraint entry on {str(entry.get('target', '?')).upper()} has "
            f"\"system\" {entry[SYSTEM_KEY]!r:.60}, which names no system of local axes; it is never "
            f"read in global axes. Refusing to check it.")
    return name


def refuse_local_entries(constraints: Any, text: str) -> None:
    """LocalAxesRefused(text) when any constraint entry names a system of local axes: the one-line
    refusal of a reader that sums or reads held dofs in global axes only (G7.2.2.e, PLAN.md E2)."""
    if names_local_axes(constraints):
        raise LocalAxesRefused(text)


def applied_resultant(
    loads: list[dict[str, Any]],
    manifest_tags: dict[str, dict[str, Any]],
) -> tuple[np.ndarray | None, str]:
    """
    Work out the total applied force vector.

    Force loads give it exactly. A pressure load's resultant is the pressure
    times the face's vector area, but the sign depends on how the CAD kernel
    happened to orient that face's normal, which is not reliable. So when any
    pressure is present only the magnitude is compared, and the report says so
    rather than implying a direction it cannot vouch for.

    Returns:
        Tuple of (resultant vector or None, a note on how it was obtained).
    """
    total = np.zeros(3)
    has_pressure = False

    for entry in loads:
        kind = _load_kind(entry)
        if kind == "force":
            total += _load_vector3(entry, "vector")
        else:
            has_pressure = True
            if "magnitude" not in entry or "target" not in entry:
                raise PipelineError(
                    f"Equilibrium check: a pressure load ({_load_name(entry)}) has no "
                    "'magnitude' or no 'target'. Refusing to guess it."
                )
            name = str(entry["target"]).upper()
            tag = manifest_tags.get(name)
            if tag is None:
                return None, "a pressure load's face is not in the manifest"
            # A pressure acts on every member of the tag, and the members may
            # have different normals, so each contributes its own vector area.
            from tagging import fingerprint

            for member in fingerprint.as_members(tag):
                area = float(member["size"])
                normal = np.asarray(member["direction"], dtype=float)
                magnitude = np.linalg.norm(normal)
                if magnitude == 0:
                    return None, "a pressure load's face has no usable normal"
                total += -float(entry["magnitude"]) * area * (normal / magnitude)

    if has_pressure:
        return total, "magnitude only, since a pressure resultant depends on face orientation"
    return total, "exact"


def _load_kind(entry: dict[str, Any]) -> str:
    """The load's type ('force' when none is given, as the builder reads it). Anything
    other than force or pressure is refused: the check never skips what it cannot read."""
    kind = str(entry.get("type", "force")).lower()
    if kind not in ("force", "pressure"):
        raise PipelineError(
            f"Equilibrium check cannot read a load of type '{kind}' ({_load_name(entry)}): "
            "only force and pressure loads are known. Refusing to skip it."
        )
    return kind


def _load_name(entry: dict[str, Any]) -> str:
    return f"target {entry.get('target', '?')}"


def _load_vector3(entry: dict[str, Any], key: str) -> np.ndarray:
    """A force load's finite 3-vector under `key`, or a PipelineError naming the load and
    the key (never a KeyError, never a default)."""
    if key not in entry:
        raise PipelineError(
            f"Equilibrium check: a force load ({_load_name(entry)}) has no '{key}'. "
            "Refusing to assume one."
        )
    try:
        arr = np.asarray(entry[key], dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineError(
            f"Equilibrium check: the '{key}' of a force load ({_load_name(entry)}) is not numeric."
        ) from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise PipelineError(
            f"Equilibrium check: the '{key}' of a force load ({_load_name(entry)}) must be "
            f"three finite numbers, got {entry[key]!r}."
        )
    return arr


def _is_eccentric(entry: dict[str, Any]) -> bool:
    offset = entry.get("offset")
    if not offset:
        return False
    try:
        return not all(float(v) == 0.0 for v in offset)
    except (TypeError, ValueError) as exc:
        raise PipelineError(
            f"Equilibrium check: the 'offset' of a load ({_load_name(entry)}) is not numeric: "
            f"{offset!r}."
        ) from exc


def has_eccentric_load(loads: list[dict[str, Any]]) -> bool:
    """True when at least one load has a non-zero offset. This alone decides whether the
    moment check runs (it is not changed by which other loads exist)."""
    return any(_is_eccentric(entry) for entry in loads)


def has_pressure_load(loads: list[dict[str, Any]]) -> bool:
    return any(_load_kind(entry) == "pressure" for entry in loads)


def validate_loads(loads: list[dict[str, Any]]) -> None:
    """Every load entry is read BEFORE any branch of the check: the type is known, every
    force load has a finite vector, and when any load is eccentric every force load also has
    a pilot_position. An eccentric force together with a pressure load is refused (the moment
    of a pressure load is not computed; run.py refuses it before the solve, this is the
    defence for any other caller). Raises PipelineError, never skips an entry."""
    kinds = [_load_kind(entry) for entry in loads]
    eccentric = has_eccentric_load(loads)
    if eccentric and "pressure" in kinds:
        raise PipelineError(
            "Equilibrium check: an offset (eccentric) force load together with a pressure "
            "load is not supported - the moment of a pressure load is not computed, so no "
            "moment verdict can be given. Refusing to check it."
        )
    for entry, kind in zip(loads, kinds):
        if kind == "force":
            _load_vector3(entry, "vector")
            if eccentric:
                _load_vector3(entry, "pilot_position")


def applied_moment_about_origin(loads: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
    """
    The applied moment about the global origin, summed over EVERY force load
    (cross(pilot_position, vector), eccentric or not), as the gravity path does.

    The moment check runs only when at least one load is eccentric (has_eccentric_load).
    A plain force's moment about the origin is part of what the reactions carry, so it
    must be in the sum whenever the check runs. Pressure entries (no vector, no
    pilot_position) are skipped by type first. A force load without a pilot_position
    when the check runs is a PipelineError, never the origin.

    Returns:
        Tuple of (moment vector in N*mm, whether ANY load was eccentric). When no load is
        eccentric the vector is zero and the caller skips the moment report, so a run with
        no eccentric load is completely unaffected.
    """
    any_eccentric = has_eccentric_load(loads)
    total = np.zeros(3)
    if not any_eccentric:
        return total, False
    for entry in loads:
        if _load_kind(entry) != "force":
            continue
        vector = _load_vector3(entry, "vector")
        pilot_position = _load_vector3(entry, "pilot_position")
        total += np.cross(pilot_position, vector)
    return total, True


def reaction_moment_about_origin(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    mask: np.ndarray | None = None,
    *,
    held_force: np.ndarray | None = None,
) -> np.ndarray:
    """
    Sum r x F over every held node-DOF, about the global origin - the moment
    counterpart to the force summation in check_equilibrium().

    Each node-DOF counts ONCE, whatever number of constraint entries hold it: the
    boolean `mask` (the one constrained_reaction builds) is used, or built here from the
    same rule when not given. Only held components contribute; an unconstrained component
    is an internal force that cancels against neighbouring elements.

    held_force (G7.2.2.e): the held part of the nodal force per node in global axes
    (ConstrainedReaction.held_force); when given it is the force summed, and `mask` is not
    read. A run whose entries name a system of local axes MUST give it: no mask of global
    dofs describes a local hold, so this function never builds or takes one for such a run
    (LocalAxesRefused, one line).

    Raises PipelineError when node coordinates or nodal forces are missing: the caller only
    uses this when the moment check is required, so a data gap is never a zero moment.
    """
    if "coordinates" not in parsed or "nodal_force" not in parsed:
        raise PipelineError(
            "Moment check: the result has no node coordinates or no nodal forces, so the "
            "reaction moment cannot be computed. Refusing to report it as zero."
        )

    node_ids = parsed["node_ids"]
    coordinates = np.asarray(parsed["coordinates"], dtype=float)
    forces = parsed["nodal_force"]
    if held_force is not None:
        return np.cross(coordinates, np.asarray(held_force, dtype=float)).sum(axis=0)
    if names_local_axes(constraints):
        raise LocalAxesRefused(MOMENT_MASK_LOCAL_TEXT)
    if mask is None:
        index_of = {int(n): i for i, n in enumerate(node_ids)}
        mask = np.zeros_like(forces)
        for entry in constraints:
            name = str(entry["target"]).upper()
            rows = [index_of[int(n)] for n in node_sets.get(name, []) if int(n) in index_of]
            for dof in [int(d) - 1 for d in entry["dof"]]:
                if rows:
                    mask[rows, dof] = 1.0

    return np.cross(coordinates, forces * mask).sum(axis=0)


def _vector3(value: Any, what: str) -> np.ndarray:
    """A finite 3-vector, or a loud error naming what was malformed."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineError(f"Gravity metadata is malformed: {what} is not numeric.") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise PipelineError(
            f"Gravity metadata is malformed: {what} must be three finite numbers, got {value!r}."
        )
    return arr


def validated_gravity(gravity: Any) -> dict[str, Any]:
    """
    Check the build_metadata["gravity"] record and return it with arrays.

    Raises PipelineError (never skips) if it is not a dict, lacks a key, or has
    a malformed vector: a gravity run whose body force cannot be read must not
    quietly be checked as if there were none.
    """
    if not isinstance(gravity, dict):
        raise PipelineError(
            f"Gravity metadata is malformed: expected a dict, got {type(gravity).__name__}."
        )
    for key in ("weight", "centroid", "constrained_node_loads"):
        if key not in gravity:
            raise PipelineError(f"Gravity metadata is malformed: key '{key}' is missing.")
    loads = gravity["constrained_node_loads"]
    if not isinstance(loads, dict):
        raise PipelineError("Gravity metadata is malformed: constrained_node_loads is not a dict.")
    node_loads: dict[int, np.ndarray] = {}
    for node, vec in loads.items():
        try:
            node_id = int(node)
        except (TypeError, ValueError) as exc:
            raise PipelineError(
                f"Gravity metadata is malformed: node id {node!r} is not an integer."
            ) from exc
        node_loads[node_id] = _vector3(vec, f"the load of node {node_id}")
    return {
        "weight": _vector3(gravity["weight"], "weight"),
        "centroid": _vector3(gravity["centroid"], "centroid"),
        "node_loads": node_loads,
    }


def _vector_line(label: str, vec: np.ndarray, unit: str = "N", width: int = 26) -> str:
    return (f"{label:<{width}} ({vec[0]:>12.4g}, {vec[1]:>12.4g}, {vec[2]:>12.4g}) {unit}")


def _floor_governs(given_floor: float | None, magnitude: float) -> bool:
    """True when a floor was GIVEN (a load history, G8.2.2.e) and it is the tolerance: it lies
    above RELATIVE_TOLERANCE x the applied magnitude. Then a verdict line states the residual and
    the floor in N (N*mm), never a percentage of the applied load (0 % of a load of 0 says
    nothing). Without a given floor (every run without a history) always False."""
    return given_floor is not None and RELATIVE_TOLERANCE * magnitude < given_floor


def _checked_floor(value: Any, what: str) -> float | None:
    """A floor argument of check_equilibrium: None, or a finite number >= 0 (not a bool). Anything
    else is refused: a NaN floor would drop out of max() in silence."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise PipelineError(f"Equilibrium check: the {what} floor must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise PipelineError(
            f"Equilibrium check: the {what} floor must be a finite number of at least 0, got {value!r}."
        )
    return number


def _gravity_force_total(loads: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
    """Sum of the force loads and whether a pressure load is present. A load of
    any other kind is refused: the gravity path never skips what it cannot read."""
    total = np.zeros(3)
    has_pressure = False
    for entry in loads:
        kind = str(entry.get("type", "force")).lower()
        if kind == "force":
            total += _vector3(entry.get("vector"), "a force load's vector")
        elif kind == "pressure":
            has_pressure = True
        else:
            raise PipelineError(
                f"Equilibrium check with gravity cannot read a load of type '{kind}'."
            )
    return total, has_pressure


def _gravity_applied_moment(loads: list[dict[str, Any]], grav: dict[str, Any]) -> np.ndarray:
    """cross(pilot_position, vector) over ALL force loads (eccentric or not),
    plus cross(centroid, W), about the global origin."""
    total = np.cross(grav["centroid"], grav["weight"])
    for entry in loads:
        position = _vector3(entry.get("pilot_position"), "a force load's pilot_position")
        total = total + np.cross(position, _vector3(entry["vector"], "a force load's vector"))
    return total



def _gravity_lines(parsed, loads, grav, held, forces, index_of, reaction, correction,
                   corrected, other_loads, moment_floor=None, facts=None) -> list[str]:
    """The gravity block and the moment check of a gravity run, appended after
    the force report. New line labels do not start with "Applied load" or
    "Residual" (viewing/report_writer.py parses those by label).

    held: the ConstrainedReaction of the run; the reaction moment is summed from the held part
    of (printed force - gravity load) per node (held.held_part: the global mask of a run in
    global axes, P = Q^T diag(m) Q per node on a run with local axes, G7.2.2.e).
    moment_floor: None = MOMENT_ABSOLUTE_FLOOR (every run without a history: the text is as it
    always was); a number = the moment floor of a load history (G8.2.2.e); where that floor
    governs, the verdict line gives the residual and the floor in N*mm, not a percentage.
    facts: a dict that receives the moment figures (for check_history_equilibrium), or None."""
    if "coordinates" not in parsed:
        raise PipelineError(
            "Gravity run: the result has no node coordinates, so the moment "
            "check cannot be done. Refusing to skip it."
        )
    weight = grav["weight"]
    lines = [
        "",
        "Gravity (body force)",
        "Gravity acts on the whole body. Its weight W is part of the applied",
        "load above, as its own term next to any other load.",
        "",
        _vector_line("Body force W", weight),
        _vector_line("Other applied loads", other_loads),
        _vector_line("Printed reaction", reaction),
        _vector_line("Gravity load on held DOFs", correction),
        _vector_line("Corrected reaction", corrected),
        "CalculiX leaves the gravity load that sits directly on the held",
        "node-DOFs out of the reaction it prints there. It is computed here from",
        "the element shape functions and removed from the printed reaction; the",
        "force balance above uses the corrected reaction.",
    ]

    coordinates = np.asarray(parsed["coordinates"], dtype=float)
    correction_array = np.zeros_like(forces)
    for node, vec in grav["node_loads"].items():
        row = index_of.get(node)
        if row is not None:
            correction_array[row] = vec
    corrected_forces = held.held_part(forces - correction_array)
    reaction_moment = np.cross(coordinates, corrected_forces).sum(axis=0)
    applied_moment = _gravity_applied_moment(loads, grav)
    moment_total = applied_moment + reaction_moment
    moment_residual = float(np.linalg.norm(moment_total))
    applied_moment_magnitude = float(np.linalg.norm(applied_moment))
    floor = MOMENT_ABSOLUTE_FLOOR if moment_floor is None else moment_floor
    moment_tolerance = max(RELATIVE_TOLERANCE * applied_moment_magnitude, floor)
    moment_balanced = moment_residual <= moment_tolerance
    moment_fraction = (
        moment_residual / applied_moment_magnitude if applied_moment_magnitude else 0.0
    )
    floor_words = _floor_governs(moment_floor, applied_moment_magnitude)
    if facts is not None:
        facts.update(moment_checked=True, applied_moment=applied_moment,
                     moment_residual=moment_residual, moment_tolerance=moment_tolerance,
                     moment_balanced=moment_balanced, reaction_moment=reaction_moment)

    any_eccentric = has_eccentric_load(loads)
    lines.append("")
    if any_eccentric:
        lines += [
            "At least one load has an off-centroid pilot node, which introduces",
            "a moment as well as a force. Gravity is present too, so the moment of",
            "every force load and of the weight at the body centroid is checked,",
            "about the global origin.",
        ]
    else:
        c = grav["centroid"]
        lines += [
            "Gravity is present, so the moment is checked too: about the global",
            f"origin, with the weight acting at the body centroid {c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g} mm.",
        ]
    lines += [
        "",
        _vector_line("Applied moment (about origin)", applied_moment, "N*mm", 30),
        _vector_line("Reaction moment", reaction_moment, "N*mm", 30),
        _vector_line("Moment residual", moment_total, "N*mm", 30),
        "The reaction moment is taken from the corrected reaction.",
        "",
    ]
    if moment_balanced and floor_words:
        lines.append(
            f"  MOMENT BALANCED - residual is {moment_residual:.4g} N*mm, within the floor "
            f"{moment_tolerance:.4g} N*mm."
        )
    elif moment_balanced:
        lines.append(
            f"  MOMENT BALANCED - residual is {moment_fraction:.2%} of the applied moment."
        )
    else:
        lines.append("  *** MOMENT DOES NOT BALANCE ***")
        if floor_words:
            lines.append(
                f"  Residual is {moment_residual:.4g} N*mm, above the floor {moment_tolerance:.4g} "
                f"N*mm (the floor of the load history, PROVISIONAL)."
            )
        else:
            lines.append(
                f"  Residual is {moment_fraction:.2%} of the applied moment, above the "
                f"{RELATIVE_TOLERANCE:.1%} threshold."
            )
        lines.append("")
        lines.append("  The moment of the loads and the weight is not being fully reacted.")
        lines.append("  Usual causes are the same as for a force imbalance: check the tagged")
        lines.append("  constraint faces before trusting this result.")

    log.info(
        "Gravity moment equilibrium: reaction %s vs applied %s N*mm, residual %.4g (%.3f%%) -> %s",
        np.round(reaction_moment, 4), np.round(applied_moment, 4), moment_residual,
        moment_fraction * 100.0, "balanced" if moment_balanced else "IMBALANCED",
    )
    return lines


@dataclass(frozen=True)
class ConstrainedReaction:
    """The reaction at the held node-DOFs, as check_equilibrium uses it.

    mask: array like the nodal forces, 1.0 where that node-DOF is held (each
    node-DOF once, whatever the number of constraint entries naming it).
    reaction: sum of the printed nodal force over the held node-DOFs.
    gravity_correction: the gravity load sitting on those same held node-DOFs,
    or None when there is no gravity. reaction_for_balance: reaction minus that
    correction (equal to reaction without gravity); the value to balance
    against the applied load. per_constraint: (name, per-entry sum, node count)
    for entries that matched nodes in the result.

    G7.2.2.e (a run whose entries name a system of local axes, `local_axes` True): mask is
    None (no mask of global dofs describes a local hold; a reader that needs one refuses the
    run in one line), and the held part per node is held_force (n x 3, global axes, P f per
    node with P = Q^T diag(m) Q, m the union of the local dofs held there; module docstring).
    held_part(vectors) applies the same per-node selection to any per-node vectors (the gravity
    load on the held node-DOFs, the moment arm sums). On every run held_force is the held part
    (forces * mask on a run in global axes). per_constraint_scale: parallel to per_constraint,
    the reaction scale of each entry (the norm of its sum; for an entry in local axes the norm
    of its summed held LOCAL components, ROUND2.md of G7.2.2.e). per_constraint_local:
    parallel to per_constraint on a run with local axes (empty on a run in global axes): for an
    entry in local axes (its held dofs, 0-based, and the 3-vector of its summed held local
    components, 0 in a dof it does not hold), None for an entry in global axes.
    local_system_types: {system name: "R" or "C"} of the systems the entries name (empty on a
    global run).
    """

    mask: np.ndarray | None
    reaction: np.ndarray
    reaction_for_balance: np.ndarray
    gravity_correction: np.ndarray | None
    per_constraint: list[tuple[str, np.ndarray, int]]
    # L2.2 (displacement-aware, optional, defaults keep every old caller unchanged):
    # per_constraint_entry is PARALLEL to per_constraint (same length and order): the
    # config entry each row came from, so a row whose entry carries a "value" is a driven
    # entry. per_constraint itself stays a list of 3-tuples (unpacked by check_equilibrium
    # and read by the gravity validators). missing_driven: the targets of valued entries
    # that matched no node in the result (a driven entry that cannot be read).
    per_constraint_entry: list[dict[str, Any]] = field(default_factory=list)
    missing_driven: list[str] = field(default_factory=list)
    # G7.2.2.e (defaults keep every old caller unchanged):
    local_axes: bool = False
    held_force: np.ndarray | None = None
    projector_rows: np.ndarray | None = None
    projectors: np.ndarray | None = None
    per_constraint_scale: list[float] = field(default_factory=list)
    per_constraint_local: list[tuple[tuple[int, ...], np.ndarray] | None] = field(default_factory=list)
    local_system_types: dict[str, str] = field(default_factory=dict)

    def held_part(self, vectors: Any) -> np.ndarray:
        """The held part of per-node vectors (one row per node of the result, in global axes):
        vectors x mask on a run in global axes; on a run with local axes P v at every held node
        (P = Q^T diag(m) Q, or I where a global entry holds all three dofs) and 0 elsewhere."""
        if self.mask is not None:
            return vectors * self.mask
        values = np.asarray(vectors, dtype=float)
        out = np.zeros_like(values)
        if self.projector_rows is not None and len(self.projector_rows):
            out[self.projector_rows] = np.einsum("kij,kj->ki", self.projectors,
                                                 values[self.projector_rows])
        return out


def _is_driven(entry: Any) -> bool:
    """A constraint entry that carries a "value" is a prescribed displacement (L2.2)."""
    return isinstance(entry, dict) and "value" in entry


def constrained_reaction(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    gravity: dict[str, Any] | None = None,
    local_axes: dict[str, Any] | None = None,
) -> ConstrainedReaction:
    """
    The single place where the constrained node-DOF mask, the reaction sum and
    the gravity correction are made. check_equilibrium and the gravity
    validators both call it, so there is one mask and no second copy of the
    arithmetic.

    gravity: build_metadata["gravity"] or None. Needs parsed["nodal_force"] and
    parsed["node_ids"]; raises PipelineError if gravity is malformed.

    local_axes (G7.2.2.e): build_metadata["local_axes"] of the run (solving/pygccx_builder.py:
    {SYSTEM: {"type": "R" or "C", "a", "b", "tags", "node_counts"}}), or None. Read only when an
    entry names a system (names_local_axes): the held part is then formed per node in its own
    frame (_local_reaction; module docstring, SUPPORTS HELD IN LOCAL AXES) and mask is None. Such
    a run is refused in one line (LocalAxesRefused) when an entry's system or tag is not in that
    record, a cylindrical system has no node coordinates, or a node breaks the node rules. A run
    whose entries name no system takes the path below, unchanged (`local_axes` is not read).
    """
    grav = validated_gravity(gravity) if gravity is not None else None
    node_ids = parsed["node_ids"]
    forces = parsed["nodal_force"]
    index_of = {int(n): i for i, n in enumerate(node_ids)}
    if names_local_axes(constraints):
        return _local_reaction(parsed, node_sets, constraints, grav, local_axes, index_of)

    # A node held in only one direction has a true reaction in that direction
    # only. Its other two force components are internal forces, which cancel
    # against neighbouring elements and are meaningless taken alone. Summing all
    # three at a symmetry plane produces a large spurious imbalance, so each
    # node contributes only its constrained components.
    mask = np.zeros_like(forces)
    per_constraint: list[tuple[str, np.ndarray, int]] = []
    per_constraint_entry: list[dict[str, Any]] = []
    per_constraint_scale: list[float] = []
    missing_driven: list[str] = []

    for entry in constraints:
        name = str(entry["target"]).upper()
        dofs = [int(d) - 1 for d in entry["dof"]]
        rows = [index_of[int(n)] for n in node_sets.get(name, [])
                if int(n) in index_of]
        if not rows:
            if _is_driven(entry):
                missing_driven.append(name)
            continue

        contribution = np.zeros(3)
        for dof in dofs:
            contribution[dof] = forces[rows, dof].sum()
            mask[rows, dof] = 1.0
        per_constraint.append((name, contribution, len(rows)))
        per_constraint_entry.append(entry)
        per_constraint_scale.append(float(np.linalg.norm(contribution)))

    held_force = forces * mask
    reaction = held_force.sum(axis=0)
    reaction_for_balance = reaction
    gravity_correction = None
    if grav is not None:
        # The gravity load on the held node-DOFs: the same boolean mask as the
        # reaction sum, so each node-DOF counts once whatever the entries are.
        correction_array = np.zeros_like(forces)
        for node, vec in grav["node_loads"].items():
            row = index_of.get(node)
            if row is not None:
                correction_array[row] = vec
        gravity_correction = (correction_array * mask).sum(axis=0)
        reaction_for_balance = reaction - gravity_correction

    return ConstrainedReaction(
        mask=mask,
        reaction=reaction,
        reaction_for_balance=reaction_for_balance,
        gravity_correction=gravity_correction,
        per_constraint=per_constraint,
        per_constraint_entry=per_constraint_entry,
        missing_driven=missing_driven,
        held_force=held_force,
        per_constraint_scale=per_constraint_scale,
    )


def _local_entry_rows(constraints, node_sets, index_of) -> list[list[int]]:
    """The result rows of each entry's node set (nodes not in the result left out), in entry order."""
    return [[index_of[int(n)] for n in node_sets.get(str(entry["target"]).upper(), []) if int(n) in index_of]
            for entry in constraints]


def _local_systems(constraints: list[dict[str, Any]], local_axes: Any) -> dict[str, tuple]:
    """{system: (type letter, a, b)} of every system an entry names, as metadata["local_axes"] records
    it. Refused in one line (LocalAxesRefused): no record given; a named system the record does not
    hold; an entry's tag that the record of its system does not list among its tags (no *TRANSFORM
    of the deck carries it, so the solver read that entry in global axes: Critic N-5); a type that
    is not "R" or "C". The points themselves are judged by solving.local_axes (node_conflicts)."""
    systems: dict[str, tuple] = {}
    for entry in constraints:
        name = entry_system(entry)
        if name is None:
            continue
        tag = str(entry["target"]).upper()
        if not isinstance(local_axes, dict):
            raise LocalAxesRefused(
                f"Equilibrium check: the constraint entry on {tag} is held in local axes {name}, and "
                f"no local axes of the run's build metadata were given (metadata['local_axes']), so "
                f"the frame of its nodes is not known; it is never read in global axes. Refusing to "
                f"check it.")
        record = local_axes.get(name)
        if not isinstance(record, dict):
            held = ", ".join(str(key) for key in local_axes) or "none"
            raise LocalAxesRefused(
                f"Equilibrium check: the constraint entry on {tag} is held in local axes {name}, and "
                f"the local axes of the run's build metadata hold no system {name} (they hold: "
                f"{held}); it is never read in global axes. Refusing to check it.")
        tags = record.get("tags")
        listed = [str(t).upper() for t in tags] if isinstance(tags, (list, tuple)) else []
        if tag not in listed:
            raise LocalAxesRefused(
                f"Equilibrium check: the constraint entry on {tag} names local axes {name}, and the "
                f"build metadata of {name} lists no *TRANSFORM for the tag {tag} (its tags: "
                f"{', '.join(listed) or 'none'}), so the solver did not read that entry in {name}. "
                f"Refusing to check it.")
        if name not in systems:
            letter = record.get("type")
            if letter not in _LOCAL_TYPE_WORD:
                raise LocalAxesRefused(
                    f"Equilibrium check: local axes {name} of the run's build metadata has the type "
                    f"{letter!r:.40}, not \"R\" (rectangular) or \"C\" (cylindrical). Refusing to check it.")
            systems[name] = (letter, record.get("a"), record.get("b"))
    return systems


def _frames_at(name: str, system: tuple, coordinates: np.ndarray | None, rows: Any) -> np.ndarray:
    """The frames (k, 3, 3), rows x', y', z' in global components, of `system` at the result rows
    `rows` (solving.local_axes: one frame for "R", one per node for "C")."""
    from solving import local_axes as frames

    letter, a, b = system
    rows = np.asarray(rows, dtype=int)
    try:
        if letter == "R":
            return np.broadcast_to(frames.rectangular_frame(a, b), (rows.size, 3, 3))
        return frames.cylindrical_frames(a, b, coordinates[rows])
    except PipelineError as error:
        raise LocalAxesRefused(f"Equilibrium check: local axes {name}: {error} Refusing to check it.") \
            from error


def _local_reaction(parsed: dict[str, Any], node_sets: dict[str, list[int]],
                    constraints: list[dict[str, Any]], grav: dict[str, Any] | None,
                    local_axes: Any, index_of: dict[int, int]) -> ConstrainedReaction:
    """constrained_reaction of a run whose entries name a system of local axes (G7.2.2.e, PLAN.md E1,
    E4, E5 with Amendment A1, A2). Per node ONE projector P = Q^T diag(m) Q, m the union of the
    local dofs every entry of its system holds there; P = I where a global entry holds all three
    dofs; P = diag(held global dofs) at a node held by global entries only. The node rules of
    solving.local_axes (node_conflicts: two systems on a node, a node on a cylinder axis, a local
    node with a global entry of fewer than three dofs or a value) refuse the run in one line, so a
    node never gets two frames. Each entry's row: the sum over its own nodes of Q^T diag(m_e) Q f
    (its own dofs), its scale the norm of its summed held local components S = sum of
    diag(m_e) Q f over its nodes (ROUND2.md of G7.2.2.e: equal to the global rule for a frame
    equal to the global axes; 80 N for the ring of 8 nodes each held at 10 N radially), kept in
    per_constraint_local for its row of text (a global entry: its global sum and the norm of it,
    as on a run in global axes)."""
    from solving import local_axes as frames

    node_ids = parsed["node_ids"]
    forces = np.asarray(parsed["nodal_force"], dtype=float)
    count = len(node_ids)
    systems = _local_systems(constraints, local_axes)
    rows_of = _local_entry_rows(constraints, node_sets, index_of)
    cylindrical = [entry_system(entry) for entry in constraints
                   if systems.get(entry_system(entry), ("",))[0] == "C"]
    cylinder_rows = sorted({row for entry, rows in zip(constraints, rows_of)
                            if entry_system(entry) in cylindrical for row in rows})
    coordinates = None
    if cylinder_rows:
        if "coordinates" not in parsed:
            raise LocalAxesRefused(
                f"Equilibrium check: local axes {cylindrical[0]} are cylindrical, so the frame turns "
                f"from node to node, and the result holds no node coordinates (no solver input beside "
                f"the result file), so no frame can be formed. Refusing to check it.")
        coordinates = np.asarray(parsed["coordinates"], dtype=float)

    # The node rules of the deck (solving.local_axes.node_conflicts), on the nodes in the result.
    nodes_by_tag: dict[str, list[int]] = {}
    rule_entries = []
    for entry, rows in zip(constraints, rows_of):
        tag = str(entry["target"]).upper()
        nodes_by_tag.setdefault(tag, [])
        nodes_by_tag[tag].extend(int(node_ids[row]) for row in rows)
        rule_entries.append((tag, entry_system(entry), [int(d) for d in entry["dof"]], _is_driven(entry)))
    points = {int(node_ids[row]): coordinates[row] for row in cylinder_rows}
    try:
        conflicts = frames.node_conflicts(nodes_by_tag, points, systems, rule_entries)
    except PipelineError as error:
        raise LocalAxesRefused(f"Equilibrium check (local axes): {error} Refusing to check it.") from error
    if conflicts:
        raise LocalAxesRefused("Equilibrium check (local axes): "
                               + " ".join(conflict.message for conflict in conflicts)
                               + " Refusing to check it.")

    global_mask = np.zeros((count, 3))
    local_mask = {name: np.zeros((count, 3)) for name in systems}
    for entry, rows in zip(constraints, rows_of):
        name = entry_system(entry)
        for dof in [int(d) - 1 for d in entry["dof"]]:
            if rows:
                (global_mask if name is None else local_mask[name])[rows, dof] = 1.0
    every_dof = global_mask.sum(axis=1) == 3.0
    projectors = np.zeros((count, 3, 3))
    diagonal = np.arange(3)
    projectors[:, diagonal, diagonal] = global_mask
    for name, system in systems.items():
        rows = np.nonzero(local_mask[name].any(axis=1))[0]
        if rows.size == 0:
            continue
        frame = _frames_at(name, system, coordinates, rows)
        part = np.einsum("kji,kj,kjl->kil", frame, local_mask[name][rows], frame)
        part[every_dof[rows]] = np.eye(3)
        projectors[rows] = part
    held_rows = np.nonzero(np.any(projectors != 0.0, axis=(1, 2)))[0]
    held_projectors = projectors[held_rows]
    held_force = np.zeros((count, 3))
    held_force[held_rows] = np.einsum("kij,kj->ki", held_projectors, forces[held_rows])

    per_constraint: list[tuple[str, np.ndarray, int]] = []
    per_constraint_entry: list[dict[str, Any]] = []
    per_constraint_scale: list[float] = []
    per_constraint_local: list[tuple[tuple[int, ...], np.ndarray] | None] = []
    missing_driven: list[str] = []
    for entry, rows in zip(constraints, rows_of):
        tag = str(entry["target"]).upper()
        if not rows:
            if _is_driven(entry):
                missing_driven.append(tag)
            continue
        dofs = [int(d) - 1 for d in entry["dof"]]
        name = entry_system(entry)
        if name is None:
            contribution = np.zeros(3)
            for dof in dofs:
                contribution[dof] = forces[rows, dof].sum()
            scale = float(np.linalg.norm(contribution))
            local_sums = None
        else:
            frame = _frames_at(name, systems[name], coordinates, rows)
            kept = np.zeros(3)
            kept[dofs] = 1.0
            local = np.einsum("kij,kj->ki", frame, forces[rows]) * kept
            contribution = np.einsum("kji,kj->ki", frame, local).sum(axis=0)
            summed = local.sum(axis=0)
            scale = float(np.linalg.norm(summed))
            local_sums = (tuple(sorted(set(dofs))), summed)
        per_constraint.append((tag, contribution, len(rows)))
        per_constraint_entry.append(entry)
        per_constraint_scale.append(scale)
        per_constraint_local.append(local_sums)

    reaction = held_force.sum(axis=0)
    held = ConstrainedReaction(
        mask=None, reaction=reaction, reaction_for_balance=reaction, gravity_correction=None,
        per_constraint=per_constraint, per_constraint_entry=per_constraint_entry,
        missing_driven=missing_driven, local_axes=True, held_force=held_force,
        projector_rows=held_rows, projectors=held_projectors, per_constraint_scale=per_constraint_scale,
        per_constraint_local=per_constraint_local,
        local_system_types={name: system[0] for name, system in systems.items()},
    )
    if grav is None:
        return held
    # E4: the gravity load on the held node-DOFs, by the same per-node selection.
    correction_array = np.zeros((count, 3))
    for node, vec in grav["node_loads"].items():
        row = index_of.get(node)
        if row is not None:
            correction_array[row] = vec
    gravity_correction = held.held_part(correction_array).sum(axis=0)
    return replace(held, gravity_correction=gravity_correction,
                   reaction_for_balance=reaction - gravity_correction)


@dataclass(frozen=True)
class TagResultant:
    """
    The force and moment of ONE tag's own held node-DOFs (O2.1, the reaction probe).

    force: sum of the printed nodal force (RF) over the tag's rows at the DOFs held by the
    tag's OWN constraint entries (N). RF is the force the support exerts on the body.
    moment: sum over the same node-DOFs of (r - reference_point) x F, r = UNDEFORMED
    coordinates (N*mm); linear static only, where the undeformed position is the right lever.
    reference_point, reference_method: the point used and how it was made (always reported).
    dofs_held: the DOFs (1..3) named by the tag's own entries. node_count: tag nodes found in the
    result. nodes_in_set: nodes in the tag's node set (the rest are not in the result, for
    example a pilot node). entries: the tag's own constraint entries.
    """

    tag: str
    force: np.ndarray
    moment: np.ndarray
    reference_point: np.ndarray
    reference_method: str
    dofs_held: list[int]
    node_count: int
    nodes_in_set: int
    entries: list[dict[str, Any]]


BBOX_CENTRE_METHOD = "bounding_box_centre"
USER_REFERENCE_METHOD = "user_supplied"


def tag_bounding_box_centre(parsed: dict[str, Any], node_sets: dict[str, list[int]],
                            tag: str) -> np.ndarray:
    """
    The geometric centre of a tag's nodes: the middle of their axis-aligned bounding box in the
    undeformed coordinates. Unlike the mean of the node coordinates it is NOT pulled toward the
    corner nodes by the mid-side nodes of a quadratic tetrahedron face (measured in round 1: the
    node mean of a 5 mm C3D10 face sits 0.10 mm off the face centre and turns a pure axial
    reaction into a spurious moment of about 2000 N*mm). Exact for a face whose outline is a
    rectangle aligned with the axes, or any outline symmetric about the centre of its box (disc,
    ellipse, ring); NOT the area centroid of an unsymmetric outline (L shape, triangle).
    """
    index_of = {int(n): i for i, n in enumerate(parsed["node_ids"])}
    rows = [index_of[int(n)] for n in node_sets.get(str(tag).upper(), []) if int(n) in index_of]
    if not rows:
        raise PipelineError(f"Tag {tag}: none of its nodes is in the result, so it has no centre.")
    xyz = np.asarray(parsed["coordinates"], dtype=float)[rows]
    return (xyz.min(axis=0) + xyz.max(axis=0)) / 2.0


def tag_resultant(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    tag: str,
    reference_point: Any = None,
) -> TagResultant:
    """
    The per-tag force and moment of the reaction (O2.1). The mask logic is constrained_reaction's
    own: it is called with ONLY the tag's own constraint entries, so the mask holds exactly the
    node-DOFs those entries hold (not the union over all entries, and nothing a neighbouring tag
    holds on a shared node). The sums of different tags may therefore overlap on a shared node.

    reference_point: None = the tag's bounding-box centre (tag_bounding_box_centre); otherwise
    three numbers, used as given. Raises PipelineError when the tag has no entry or no node in the
    result (the caller decides what to refuse: nothing is guessed here).

    G7.2.2.e: a tag whose own entries name a system of local axes is refused in one line
    (LocalAxesRefused, TAG_LOCAL_TEXT), before any sum: its mask and its dofs_held would be read in
    global axes. A tag in global axes on a run with local axes is summed as before (its own entries
    name no system, so constrained_reaction takes the global path).
    """
    name = str(tag).upper()
    own = [e for e in constraints if str(e.get("target", "")).upper() == name]
    if not own:
        raise PipelineError(f"Tag {name} has no constraint entry: it holds no DOF, so it has no reaction.")
    if names_local_axes(own):
        systems = sorted({entry_system(e) or "?" for e in own if isinstance(e, dict) and "system" in e})
        raise LocalAxesRefused(TAG_LOCAL_TEXT.format(tag=name, systems=", ".join(systems)))
    held = constrained_reaction(parsed, node_sets, own)
    index_of = {int(n): i for i, n in enumerate(parsed["node_ids"])}
    rows = [index_of[int(n)] for n in node_sets.get(name, []) if int(n) in index_of]
    if not rows:
        raise PipelineError(f"Tag {name}: none of its nodes is in the result.")
    if reference_point is None:
        ref = tag_bounding_box_centre(parsed, node_sets, name)
        method = BBOX_CENTRE_METHOD
    else:
        ref = np.asarray([float(v) for v in reference_point], dtype=float)
        if ref.shape != (3,) or not np.all(np.isfinite(ref)):
            raise PipelineError("The reference point must be three finite numbers x, y, z.")
        method = USER_REFERENCE_METHOD
    xyz = np.asarray(parsed["coordinates"], dtype=float)
    force_array = np.asarray(parsed["nodal_force"], dtype=float) * held.mask
    moment = np.cross(xyz[rows] - ref, force_array[rows]).sum(axis=0)
    dofs = sorted({int(d) for e in own for d in e["dof"]})
    return TagResultant(
        tag=name, force=held.reaction.copy(), moment=moment, reference_point=ref,
        reference_method=method, dofs_held=dofs, node_count=len(rows),
        nodes_in_set=len(node_sets.get(name, [])), entries=own,
    )


def _reaction_scale(held: ConstrainedReaction) -> float:
    """The reaction scale of a prescribed-displacement run: the largest reaction of one entry
    (the norm of each entry's own sum), in N. The ONE rule, read by _displacement_report and by
    check_history_equilibrium for the peak over the output times.

    G7.2.2.e (ROUND2.md, replacing PLAN.md Amendment A2): the reaction of an entry in local axes is
    the NORM OF ITS SUMMED HELD LOCAL COMPONENTS (held.per_constraint_scale): equal to the norm of
    its global sum for a frame equal to the global axes, and the sum of the radial forces of a ring
    held radially, never the norm of a global vector sum that cancels around it; a global entry
    keeps the norm of its sum (the same number as before)."""
    if held.per_constraint_scale:
        return max(held.per_constraint_scale)
    return max(float(np.linalg.norm(total)) for (_, total, _), _ in
               zip(held.per_constraint, held.per_constraint_entry))


def _letters_of(letter: str) -> tuple[str, ...]:
    """The names of the dofs 1, 2, 3 in a system of type `letter` ("R": x', y', z'; "C": r, t, z;
    solving.local_axes_options.LETTERS)."""
    from solving.local_axes_options import LETTERS

    return LETTERS[_LOCAL_TYPE_WORD[letter]]


def _local_letters(held: ConstrainedReaction, name: str) -> tuple[str, ...] | None:
    """The names of the dofs 1, 2, 3 in system `name` of a run with local axes, or None when the run
    does not hold that system."""
    letter = held.local_system_types.get(name)
    return _letters_of(letter) if letter in _LOCAL_TYPE_WORD else None


def _entry_words(entry: dict[str, Any], held: ConstrainedReaction) -> str:
    """A driven entry in words: solving.displacement_options.describe_entry for an entry in global
    axes (unchanged: "prescribed 0.1 mm in x"); for an entry in local axes the value and the dofs
    in its system's own letters (G7.2.2.e): "prescribed 0.05 mm in r in local axes BORE"."""
    from solving.displacement_options import UNIT, describe_entry

    name = entry_system(entry)
    if name is None:
        return describe_entry(entry)
    letters = _local_letters(held, name) or ("1", "2", "3")
    dofs = ", ".join(letters[int(d) - 1] for d in entry.get("dof", []))
    return f"prescribed {format(float(entry['value']), '.10g')} {UNIT} in {dofs} in local axes {name}"


def _local_suffix(entry: dict[str, Any]) -> str:
    """'   in local axes NAME' after the row of an entry in local axes (its sum in global axes); ''
    for an entry in global axes (the row as it always was)."""
    name = entry_system(entry)
    return "" if name is None else f"   in local axes {name}"


def _local_sums_words(held: ConstrainedReaction, index: int, entry: dict[str, Any]) -> str:
    """'   local sums: r = -80 N' after the row of a DRIVEN entry in local axes (G7.2.2.e round 2,
    CRITIC_WORK N-1): the sums over its nodes of the held local components, in its system's
    letters, beside its sum in global axes (which cancels around a ring); '' for an entry in
    global axes or a run without them."""
    local = held.per_constraint_local[index] if index < len(held.per_constraint_local) else None
    name = entry_system(entry)
    if local is None or name is None:
        return ""
    dofs, sums = local
    letters = _local_letters(held, name) or ("1", "2", "3")
    parts = ", ".join(f"{letters[dof]} = {float(sums[dof]):.4g}" for dof in dofs)
    return f"   local sums: {parts} N"


LOCAL_HELD_LINES = (
    "  A node held in local axes contributes its force along the local directions it is held in",
    "  (its own frame, each node-DOF once), turned back to global axes; an entry in local axes is",
    "  shown by its sum in global axes.",
)
"""G7.2.2.e: the lines a balance text of a run with local axes adds under "Each node contributes
only the directions it is actually held in." (none starts with a label the report parses)."""


def _displacement_report(held: ConstrainedReaction, zero_time: bool = False,
                         zero_floor: float | None = None, facts: dict | None = None) -> str:
    """
    The equilibrium text of a run that carries at least one prescribed displacement
    (a constraint entry with a "value"; L2.2). Nothing is applied as a load, so the
    reactions over ALL held node-DOFs, driven entries included, must add up to zero.

    The residual is judged against the REACTION SCALE (the largest reaction of one
    entry), not against an applied load (there is none: 0/0 would print a meaningless
    0.00%) and not against ABSOLUTE_FLOOR alone: CalculiX prints a reaction to about 7
    significant digits, so a 1.9e4 N reaction leaves a 3e-3 N rounding residual that a fixed
    1e-3 N floor would call an imbalance. The threshold is RELATIVE_TOLERANCE (0.5 %) of the
    reaction scale; there is no absolute floor on the residual. A reaction scale that is
    itself at or below ABSOLUTE_FLOOR means the displacement drives no reaction at all
    (a value that was not applied, or a body that is free to translate); that is reported as
    a failure, never as a pass. PROVISIONAL, like every threshold here.

    New line labels deliberately do not start with "Applied load", "Residual" or "Reaction
    at constraints" (viewing/report_writer.py parses those by label). The FAIL text never
    contains the word BALANCED and the PASS text never contains DOES NOT BALANCE, because
    the verdict consumers (equilibrium_failed, equilibrium_banner, report_writer, run.py's
    exit code) all test those substrings.

    zero_time (G8.2.2.e, a load history only; False for every other run, whose text is as it
    always was): at this output time every driven factor is zero, so no reaction is expected.
    Such a time balances when the reaction scale AND the net force are both at or below
    zero_floor (None = ABSOLUTE_FLOOR); check_history_equilibrium gives
    max(ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION x the largest reaction scale over the output
    times), PROVISIONAL. Every other time keeps the rule above. facts: a dict that receives the
    figures of the verdict, or None.

    G7.2.2.e, a run with local axes (held.local_axes): a driven entry in local axes is named in its
    system's letters (_entry_words) and its row gives its local sums in those letters beside its
    sum in global axes (_local_sums_words), each support in local axes is shown by its sum in
    global axes with "in local axes NAME" after it, and the reaction scale of such an entry is the
    norm of its summed held local components (_reaction_scale), said in one line under the scale.
    The text of a run in global axes is as it was.
    """
    entries = list(zip(held.per_constraint, held.per_constraint_entry))
    scale = _reaction_scale(held)
    reaction = held.reaction
    residual_magnitude = float(np.linalg.norm(reaction))
    if zero_time:
        tolerance = ABSOLUTE_FLOOR if zero_floor is None else zero_floor
        scale_usable = True
        balanced = scale <= tolerance and residual_magnitude <= tolerance
        percent = float("nan")
    else:
        tolerance = RELATIVE_TOLERANCE * scale
        scale_usable = scale > ABSOLUTE_FLOOR
        balanced = scale_usable and residual_magnitude <= tolerance
        percent = residual_magnitude / scale * 100.0 if scale_usable else float("nan")
    if facts is not None:
        facts.update(checked=True, driven=True, zero_time=zero_time, reaction_scale=scale,
                     scale_usable=scale_usable, force_residual=residual_magnitude,
                     force_tolerance=tolerance, force_balanced=balanced)

    lines = [
        "",
        "EQUILIBRIUM",
        "-" * 60,
        "This run is driven by a prescribed displacement and has no applied load, so",
        "the reactions at all held node-DOFs, driven entries included, must add up to",
        "zero. Each node contributes only the directions it is actually held in.",
        *(LOCAL_HELD_LINES if held.local_axes else ()),
        "",
        "Driven entries (the reaction is REPORTED: it is what the displacement causes):",
    ]
    for index, ((name, total, count), entry) in enumerate(entries):
        if _is_driven(entry):
            lines.append(
                f"  {name:<14} {_entry_words(entry, held)}: ({total[0]:>12.4g}, {total[1]:>12.4g}, "
                f"{total[2]:>12.4g}) N   over {count} nodes{_local_sums_words(held, index, entry)}"
            )
    plain = [(n, t, c, e) for (n, t, c), e in entries if not _is_driven(e)]
    if plain:
        lines.append("Supports (held at zero):")
        for name, total, count, entry in plain:
            lines.append(
                f"  {name:<14} ({total[0]:>12.4g}, {total[1]:>12.4g}, "
                f"{total[2]:>12.4g}) N   over {count} nodes{_local_suffix(entry)}"
            )
    lines += [
        "",
        _vector_line("Net force, all held DOFs", reaction, "N", 30),
        f"{'Reaction scale':<30} {scale:.6g} N   (the largest reaction of one entry)",
    ]
    if held.local_axes:
        lines.append(f"{'':<30} (an entry in local axes: the norm of the sums of its held local "
                     f"components)")
    if zero_time:
        lines.append(
            f"{'Tolerance':<30} {tolerance:.4g} N   (a floor in place of {RELATIVE_TOLERANCE:.1%} "
            f"of the reaction scale: every driven factor is zero at this time)"
        )
    else:
        lines.append(
            f"{'Tolerance':<30} {tolerance:.4g} N   ({RELATIVE_TOLERANCE:.1%} of the reaction scale)"
        )
    lines.append("")
    if zero_time and balanced:
        lines.append(
            f"  BALANCED - every driven factor is zero at this time and no reaction stands: the "
            f"reaction scale {scale:.4g} N and the net force {residual_magnitude:.4g} N are within "
            f"{tolerance:.4g} N."
        )
    elif zero_time:
        lines.append("  *** DOES NOT BALANCE ***")
        lines.append(
            f"  Every driven factor is zero at this time, so no reaction is expected, but the "
            f"reaction scale is {scale:.4g} N and the net force {residual_magnitude:.4g} N, against "
            f"a floor of {tolerance:.4g} N (the floor of the load history, PROVISIONAL)."
        )
        lines.append("  A reaction where none is expected: the result may belong to another output")
        lines.append("  time, or a constraint carries a load. Check the tagged faces and the time")
        lines.append("  of this result before trusting any number from this run.")
    elif balanced:
        lines.append(f"  BALANCED - residual is {percent:.6f}% of the reaction scale.")
        lines.append("  The driven reaction is carried by the supports, as it must be.")
    else:
        lines.append("  *** DOES NOT BALANCE ***")
        if scale_usable:
            lines.append(
                f"  The residual is {percent:.6f}% of the reaction scale, above the "
                f"{RELATIVE_TOLERANCE:.1%} threshold."
            )
            lines.append("  The reaction of the driven entries is not being carried by the held")
            lines.append("  DOFs. Usual causes: a driven or supporting face missing from the")
            lines.append("  constraints, or an unintended constraint. Check the tagged faces")
            lines.append("  before trusting any number from this run.")
        else:
            lines.append(
                f"  The reaction scale is {scale:.4g} N, not above {ABSOLUTE_FLOOR:g} N: the "
                f"prescribed displacement drives no reaction, so nothing can be compared."
            )
            lines.append("  Usual causes: the body is free to move in the driven direction, or the")
            lines.append("  value was not applied. Check the tagged faces and the value.")
    lines += [
        "",
        "  This check cannot see a wrong prescribed value: the driven reaction and the",
        "  support reactions cancel whatever value was prescribed. A wrong value is",
        "  caught only by an independent comparison with a hand calculation (for a bar",
        "  stretched by delta, A E delta / L).",
        "  No moment check is made: with no applied load there is no eccentric load.",
    ]
    if zero_time:
        log.info(
            "Equilibrium (prescribed displacement, every driven factor zero): net force %s N, "
            "reaction scale %.6g N, floor %.6g N -> %s",
            np.round(reaction, 4), scale, tolerance, "balanced" if balanced else "IMBALANCED",
        )
        return "\n".join(lines)
    log.info(
        "Equilibrium (prescribed displacement): net force %s N, reaction scale %.6g N, "
        "residual %.6f%% of the scale -> %s",
        np.round(reaction, 4), scale, percent, "balanced" if balanced else "IMBALANCED",
    )
    return "\n".join(lines)


def check_equilibrium(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    manifest_tags: dict[str, dict[str, Any]],
    gravity: dict[str, Any] | None = None,
    *,
    floor_force: float | None = None,
    floor_moment: float | None = None,
    driven_zero_time: bool = False,
    driven_zero_floor: float | None = None,
    local_axes: dict[str, Any] | None = None,
) -> str:
    """
    Sum the reactions at the constrained nodes and compare to the applied load.

    gravity: build_metadata["gravity"] of a gravity run, or None (every other
    run: the output is then exactly what it was before gravity existed). With
    gravity the body weight W joins the applied load as its own term; the
    printed reaction is corrected by the gravity load that sits on the held
    node-DOFs (CalculiX leaves it out of the reaction it prints there; the
    SAME node-DOF mask as the reaction sum is used, each node-DOF once); and the
    moment is checked about the origin whenever gravity is present. This check
    cannot see a wrong density or g input: they scale W and the reaction alike.

    G8.2.2.e, the inputs of one output time of a load history (check_history_equilibrium sets
    them; all are off by default, and a call without them gives the text it always gave):
    floor_force (N) and floor_moment (N*mm) replace ABSOLUTE_FLOOR and MOMENT_ABSOLUTE_FLOOR in
    the force and the moment tolerance (the moment floor also in the gravity block); where such a
    floor governs, the verdict line gives the residual and the floor in N or N*mm, not a
    percentage. driven_zero_time: a prescribed-displacement run at a time where every driven
    factor is zero (the rule of _displacement_report), with driven_zero_floor as its floor (None
    = ABSOLUTE_FLOOR); refused on a run without a driven entry. A floor is None or a finite number
    of at least 0, else refused.

    local_axes (G7.2.2.e): build_metadata["local_axes"] of the run, read when a constraint entry
    names a system of local axes (constrained_reaction; module docstring, SUPPORTS HELD IN LOCAL
    AXES): the held part is then taken per node in its own frame, the moment about the origin and
    the gravity block from the same held part, and a run whose record lacks a system or tag an
    entry names is refused in one line (LocalAxesRefused). None, or a run whose entries name no
    system: the text is as it always was. `fea run` does not pass it yet (G7.2.2.g wires it; run.py
    stops a run with local axes before the mesh in this version).

    Returns:
        A report for the summary. Empty if reaction data is unavailable.
    """
    return _equilibrium_state(
        parsed, node_sets, constraints, loads, manifest_tags, gravity, floor_force=floor_force,
        floor_moment=floor_moment, driven_zero_time=driven_zero_time,
        driven_zero_floor=driven_zero_floor, local_axes=local_axes,
    )[0]


def _equilibrium_state(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    manifest_tags: dict[str, dict[str, Any]],
    gravity: dict[str, Any] | None,
    *,
    floor_force: float | None,
    floor_moment: float | None,
    driven_zero_time: bool,
    driven_zero_floor: float | None,
    local_axes: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    check_equilibrium's text and the figures behind its verdicts (G8.2.2.e): the ONE body of the
    balance rule, called by check_equilibrium (text only) and by check_history_equilibrium (once
    per output time). facts["checked"] is False when no verdict was given (the text is "", or the
    reactions are reported without a comparison); otherwise it holds driven, applied, how,
    gravity_correction, force_residual, force_tolerance, force_balanced, moment_checked and, when
    the moment is checked, applied_moment, moment_residual, moment_tolerance, moment_balanced
    (a driven run: zero_time, reaction_scale, scale_usable in place of the applied figures), and
    reaction_moment (N*mm, the moment of the held reactions about the origin; G7.2.2.e).
    """
    floor_force = _checked_floor(floor_force, "force")
    floor_moment = _checked_floor(floor_moment, "moment")
    driven_zero_floor = _checked_floor(driven_zero_floor, "driven zero-time")
    if not isinstance(driven_zero_time, bool):
        raise PipelineError(
            f"Equilibrium check: driven_zero_time must be true or false, got {driven_zero_time!r}."
        )
    force_floor = ABSOLUTE_FLOOR if floor_force is None else floor_force
    moment_floor = MOMENT_ABSOLUTE_FLOOR if floor_moment is None else floor_moment
    facts: dict[str, Any] = {
        "checked": False, "driven": False, "applied": None, "how": None,
        "gravity_correction": None, "moment_checked": False, "applied_moment": None,
        "moment_residual": None, "moment_tolerance": None, "moment_balanced": None,
    }
    grav = validated_gravity(gravity) if gravity is not None else None
    # L2.2: a run with at least one prescribed displacement (a constraint entry with a
    # "value") is read differently (see _displacement_report). Every other run takes
    # exactly the path below it always took.
    displacement_run = any(_is_driven(e) for e in constraints)
    if displacement_run and (grav is not None or loads):
        raise PipelineError(
            "Prescribed displacement run: the equilibrium check reads a run driven by the "
            "displacement alone, and this one also has a load or gravity. Refusing to "
            "check it as if it had none."
        )
    if driven_zero_time and not displacement_run:
        raise PipelineError(
            "Equilibrium check: driven_zero_time is set, but this run has no prescribed "
            "displacement (no constraint entry with a value). Refusing to guess what it means."
        )

    validate_loads(loads)

    if "nodal_force" not in parsed:
        if grav is not None:
            raise PipelineError(
                "Gravity run: the result has no nodal forces, so the equilibrium "
                "check cannot be done. Refusing to skip it."
            )
        if displacement_run:
            raise PipelineError(
                "Prescribed displacement run: the result has no nodal forces, so the "
                "equilibrium check cannot be done. Refusing to skip it."
            )
        return "", facts

    node_ids = parsed["node_ids"]
    forces = parsed["nodal_force"]
    index_of = {int(n): i for i, n in enumerate(node_ids)}

    held = constrained_reaction(parsed, node_sets, constraints, gravity, local_axes=local_axes)
    per_constraint = held.per_constraint

    if displacement_run and (not per_constraint or held.missing_driven):
        # never a silent "" (which run.py turns into "not checked") for a driven run
        raise PipelineError(
            "Prescribed displacement run: "
            + (f"the driven entr{'y' if len(held.missing_driven) == 1 else 'ies'} "
               f"{', '.join(held.missing_driven)} matched no node in the result"
               if held.missing_driven else "no constrained node was found in the result")
            + ", so the equilibrium check cannot be done. Refusing to skip it."
        )

    if not per_constraint:
        if grav is not None:
            raise PipelineError(
                "Gravity run: no constrained node was found in the result, so the "
                "equilibrium check cannot be done. Refusing to skip it."
            )
        return "", facts

    if displacement_run:
        text = _displacement_report(held, zero_time=driven_zero_time,
                                    zero_floor=driven_zero_floor, facts=facts)
        return text, facts

    reaction = held.reaction
    reaction_for_balance = held.reaction_for_balance
    gravity_correction = held.gravity_correction

    applied_force_total = None
    if grav is not None:
        applied_force_total, has_pressure = _gravity_force_total(loads)
        applied = applied_force_total + grav["weight"]
        how = "exact"
    else:
        applied, how = applied_resultant(loads, manifest_tags)

    lines = [
        "",
        "EQUILIBRIUM",
        "-" * 60,
        "Whatever load goes in must come back out through the constraints.",
        "This check needs no reference answer, so it works on a part that has",
        "none.",
        "",
        f"{'Reaction at constraints':<26} "
        f"({reaction[0]:>12.4g}, {reaction[1]:>12.4g}, {reaction[2]:>12.4g}) N",
        "  Each node contributes only the directions it is actually held in.",
        *(LOCAL_HELD_LINES if held.local_axes else ()),
    ]

    if len(per_constraint) > 1:
        for (name, total, count), entry in zip(per_constraint, held.per_constraint_entry):
            lines.append(
                f"  {name:<24} ({total[0]:>12.4g}, {total[1]:>12.4g}, "
                f"{total[2]:>12.4g}) N   over {count} nodes{_local_suffix(entry)}"
            )

    if grav is not None and has_pressure:
        lines += [
            "",
            "Force and moment balance not checked: gravity is combined with a pressure",
            "load, and a pressure resultant's direction cannot be vouched for, so it",
            "cannot be added to the signed body weight. The reactions above are",
            "reported without a comparison.",
        ]
        return "\n".join(lines), facts

    if applied is None:
        lines += [
            "",
            f"The applied resultant could not be determined: {how}.",
            "The reactions above are reported without a comparison.",
        ]
        return "\n".join(lines), facts

    lines.append(
        f"{'Applied load':<26} "
        f"({applied[0]:>12.4g}, {applied[1]:>12.4g}, {applied[2]:>12.4g}) N"
    )

    applied_magnitude = float(np.linalg.norm(applied))
    tolerance = max(RELATIVE_TOLERANCE * applied_magnitude, force_floor)
    floor_words = _floor_governs(floor_force, applied_magnitude)

    if how == "exact":
        residual = reaction_for_balance + applied
        residual_magnitude = float(np.linalg.norm(residual))
        lines.append(
            f"{'Residual':<26} "
            f"({residual[0]:>12.4g}, {residual[1]:>12.4g}, {residual[2]:>12.4g}) N"
        )
    else:
        residual_magnitude = abs(
            float(np.linalg.norm(reaction)) - applied_magnitude
        )
        lines.append(f"{'Compared by':<26} {how}")
        lines.append(
            f"{'Magnitude difference':<26} {residual_magnitude:.4g} N"
        )

    balanced = residual_magnitude <= tolerance
    fraction = residual_magnitude / applied_magnitude if applied_magnitude else 0.0
    facts.update(checked=True, applied=np.asarray(applied, dtype=float).copy(), how=how,
                 gravity_correction=gravity_correction, force_residual=residual_magnitude,
                 force_tolerance=tolerance, force_balanced=balanced)

    lines.append("")
    if balanced:
        if floor_words:
            lines.append(
                f"  BALANCED - residual is {residual_magnitude:.4g} N, within the floor "
                f"{tolerance:.4g} N."
            )
        else:
            lines.append(
                f"  BALANCED - residual is {fraction:.2%} of the applied load."
            )
        lines.append(
            "  The load is being reacted where it should be. This is a necessary"
        )
        lines.append(
            "  check, not a sufficient one: a balanced model can still have too"
        )
        lines.append("  coarse a mesh or the wrong material.")
    else:
        lines.append(f"  *** DOES NOT BALANCE ***")
        if floor_words:
            lines.append(
                f"  Residual is {residual_magnitude:.4g} N, above the floor {tolerance:.4g} N "
                f"(the floor of the load history, PROVISIONAL)."
            )
        else:
            lines.append(
                f"  Residual is {fraction:.2%} of the applied load, above the "
                f"{RELATIVE_TOLERANCE:.1%} threshold."
            )
        lines.append("")
        lines.append("  The load is not being fully reacted at the constraints.")
        lines.append("  Usual causes: a load on the wrong face or in the wrong")
        lines.append("  direction, a constraint nobody intended carrying part of")
        lines.append("  the load, or a coupling that did not attach. Check the")
        lines.append("  tagged faces before trusting any number from this run.")

    log.info(
        "Equilibrium: reaction %s vs applied %s, residual %.4g N (%.3f%%) -> %s",
        np.round(reaction_for_balance, 4), np.round(applied, 4), residual_magnitude,
        fraction * 100.0, "balanced" if balanced else "IMBALANCED",
    )

    if grav is not None:
        lines += _gravity_lines(parsed, loads, grav, held, forces, index_of, reaction,
                                gravity_correction, reaction_for_balance, applied_force_total,
                                moment_floor=floor_moment, facts=facts)
        return "\n".join(lines), facts

    applied_moment, any_eccentric = applied_moment_about_origin(loads)
    if any_eccentric:
        if held.mask is not None:
            reaction_moment = reaction_moment_about_origin(parsed, node_sets, constraints, held.mask)
        else:       # G7.2.2.e: a run with local axes, from the same held part per node
            reaction_moment = reaction_moment_about_origin(parsed, node_sets, constraints,
                                                           held_force=held.held_force)
        moment_total = applied_moment + reaction_moment
        moment_residual = float(np.linalg.norm(moment_total))
        applied_moment_magnitude = float(np.linalg.norm(applied_moment))
        moment_tolerance = max(
            RELATIVE_TOLERANCE * applied_moment_magnitude, moment_floor
        )
        moment_balanced = moment_residual <= moment_tolerance
        moment_fraction = (
            moment_residual / applied_moment_magnitude if applied_moment_magnitude else 0.0
        )
        moment_floor_words = _floor_governs(floor_moment, applied_moment_magnitude)
        facts.update(moment_checked=True, applied_moment=applied_moment,
                     moment_residual=moment_residual, moment_tolerance=moment_tolerance,
                     moment_balanced=moment_balanced, reaction_moment=reaction_moment)

        lines += [
            "",
            "At least one load has an off-centroid pilot node, which introduces",
            "a moment as well as a force. Checked the same way as force above,",
            "about the global origin.",
            "",
            f"{'Applied moment (about origin)':<30} "
            f"({applied_moment[0]:>12.4g}, {applied_moment[1]:>12.4g}, "
            f"{applied_moment[2]:>12.4g}) N*mm",
            f"{'Reaction moment':<30} "
            f"({reaction_moment[0]:>12.4g}, {reaction_moment[1]:>12.4g}, "
            f"{reaction_moment[2]:>12.4g}) N*mm",
            f"{'Moment residual':<30} "
            f"({moment_total[0]:>12.4g}, {moment_total[1]:>12.4g}, "
            f"{moment_total[2]:>12.4g}) N*mm",
            "",
        ]
        if moment_balanced and moment_floor_words:
            lines.append(
                f"  MOMENT BALANCED - residual is {moment_residual:.4g} N*mm, within the floor "
                f"{moment_tolerance:.4g} N*mm."
            )
        elif moment_balanced:
            lines.append(
                f"  MOMENT BALANCED - residual is {moment_fraction:.2%} of the applied moment."
            )
        else:
            lines.append(f"  *** MOMENT DOES NOT BALANCE ***")
            if moment_floor_words:
                lines.append(
                    f"  Residual is {moment_residual:.4g} N*mm, above the floor "
                    f"{moment_tolerance:.4g} N*mm (the floor of the load history, PROVISIONAL)."
                )
            else:
                lines.append(
                    f"  Residual is {moment_fraction:.2%} of the applied moment, above the "
                    f"{RELATIVE_TOLERANCE:.1%} threshold."
                )
            lines.append("")
            lines.append("  An eccentric load's moment is not being fully reacted. Usual")
            lines.append("  causes are the same as for a force imbalance: check the tagged")
            lines.append("  constraint faces before trusting this result.")

        log.info(
            "Moment equilibrium: reaction %s vs applied %s N*mm, residual %.4g (%.3f%%) -> %s",
            np.round(reaction_moment, 4), np.round(applied_moment, 4), moment_residual,
            moment_fraction * 100.0, "balanced" if moment_balanced else "IMBALANCED",
        )

    return "\n".join(lines), facts


def equilibrium_failed(report: str) -> bool:
    """True when the force or the moment balance failed. The same text test as
    the banner, so the banner and the exit code can never disagree."""
    return "DOES NOT BALANCE" in report


def is_displacement_report(report: str) -> bool:
    """True when the equilibrium text is that of a prescribed-displacement run (L2.2): its residual is
    judged "of the reaction scale". The ONE text test the banner and run.py's untrusted reason share, so
    the two can never name different causes."""
    return "of the reaction scale" in report


def equilibrium_banner(report: str) -> str:
    """A short final banner, printed only when the model does not balance."""
    if "DOES NOT BALANCE" not in report:
        return ""
    rule = "=" * 70
    if is_displacement_report(report):
        # a prescribed-displacement run (L2.2): there is no applied load to speak of
        return (
            f"{rule}\n"
            f"  *** EQUILIBRIUM CHECK FAILED ***\n"
            f"  The reactions at the held DOFs do not add up to zero (prescribed displacement run).\n"
            f"  See the EQUILIBRIUM section above before trusting this result.\n"
            f"{rule}"
        )
    return (
        f"{rule}\n"
        f"  *** EQUILIBRIUM CHECK FAILED ***\n"
        f"  The applied load is not being fully reacted at the constraints.\n"
        f"  See the EQUILIBRIUM section above before trusting this result.\n"
        f"{rule}"
    )


# ---------------------------------------------------------------------------------------------
# G8.2.2.e: the balance at each output time of a load history
# ---------------------------------------------------------------------------------------------

HISTORY_FLOOR_FRACTION = 1e-5
"""PROVISIONAL (G8.2.2.e). The floors of a load history are the fixed floor or this fraction of the
peak over its output times, whichever is larger: force max(ABSOLUTE_FLOOR, 1e-5 x the largest
|A(t)|), moment max(MOMENT_ABSOLUTE_FLOOR, 1e-5 x the largest |M(t)|), and at a driven time whose
factors are all zero max(ABSOLUTE_FLOOR, 1e-5 x the largest reaction scale). Reasons, none
measured: (i) 1e-5 is the default of CalculiX's own zero-force criterion (*CONTROLS); that
criterion judges the largest NODAL residual against the time-averaged nodal force, not a reaction
sum against the total load, so it gives the order of the number only; (ii) the peak, never a time
average, which depends on increments this check cannot see; (iii) at a time whose factor is 0 the
reaction is what the earlier steps leave, so its noise scales with the load carried before, never
with 0 (INFERRED: one step per output time, G8.2.2.f); (iv) the fixed floors stay lower bounds, so
a history is never judged stricter than a run without one. G8.2.2.j measures the residual of a
zero time on real tet and hex runs against these floors."""

ZERO_FACTOR_FRACTION = 1e-5
"""PROVISIONAL (G8.2.2.e): a driven factor counts as zero at a time when |f| is at most this
fraction of the largest |f| of ITS OWN curve over the output times; a time of a driven history is
a zero time when every driven factor is zero there."""

DRIVEN_VALUE_FRACTION = 2e-5
"""PROVISIONAL (G8.2.2.e): the tolerance of the driven-value check, |u - value x f(t)| at most this
x |value| x the largest |f| of the entry's own curve over the output times, at every driven node
and dof. Basis: the .frd keeps 6 significant digits (%12.5E, CalculiX src/frd.c, read in the
public source, not measured), a rounding of at most 5e-6 x |u|; and a sampled factor of at least 6
significant digits in the solver input (G8.2.2.f must write them so); together about 2.75e-6 x
|value| x max|f|, a margin of about 3.6."""

DRIVEN_VALUE_WRONG = "*** DRIVEN VALUE WRONG ***"
"""The marker of a failed driven-value line (driven_value_failed tests it). It never holds "DOES NOT
BALANCE": equilibrium_failed and equilibrium_banner stay about the reactions."""

DRIVEN_VALUE_REASON = "the driven nodes did not follow the prescribed value times its curve factor"
"""The cause words of a failed driven-value check, for the run's untrusted reason and its banner
(wired into `fea run` by G8.2.2.g)."""

HISTORY_REFUSALS = (
    "history_invalid", "frame_invalid", "frame_count", "load_count", "load_mismatch",
    "unknown_curve", "gravity_mismatch", "no_displacement", "applied_unknown", "not_checked",
)
"""Every branch a HistoryEquilibriumError can carry."""


class HistoryEquilibriumError(PipelineError):
    """A load history whose balance cannot be checked as given: refused, never guessed (no
    frame paired with a time by position when the counts differ, no factor 1 for an unknown
    curve, no skipped value check). `branch` is one of HISTORY_REFUSALS."""

    def __init__(self, branch: str, message: str):
        super().__init__(message)
        self.branch = branch


@dataclass(frozen=True)
class TimeBalance:
    """
    The check at ONE output time of a load history (check_history_equilibrium).

    time: the output time. load_factors: the factor of each LOADS entry, in LOADS order (1.0 for a
    load without a curve); gravity_factor: the factor of GRAVITY (None without gravity);
    driven_factors: the factor of each driven CONSTRAINTS entry, in CONSTRAINTS order.
    applied: A(t), the applied load the check formed from the nominal loads times their factors
    (N; None for a driven history, which has no applied load); applied_moment: M(t) about the
    global origin (N*mm), None when no moment is checked; gravity_correction: the gravity load on
    the held node-DOFs at that time (N), None without gravity.
    force_residual, force_tolerance (N): |reaction + A(t)| (with a pressure load the difference of
    the magnitudes; a driven history the net force over all held DOFs) and its tolerance;
    force_balanced. moment_residual, moment_tolerance (N*mm), moment_balanced: None when no moment
    is checked. balanced: the force and (when checked) the moment balanced.
    zero_time: a driven history at a time whose driven factors are all zero; reaction_scale (N):
    a driven history only. value_ok, value_difference, value_tolerance (mm), value_node,
    value_dof: the driven-value check of a driven history (None otherwise), reported at the driven
    node and dof with the largest difference / tolerance. line, value_line: the time's lines of
    the text (value_line None without a driven entry).
    """

    time: float
    load_factors: tuple[float, ...]
    gravity_factor: float | None
    driven_factors: tuple[float, ...]
    applied: np.ndarray | None
    applied_moment: np.ndarray | None
    gravity_correction: np.ndarray | None
    force_residual: float
    force_tolerance: float
    force_balanced: bool
    moment_residual: float | None
    moment_tolerance: float | None
    moment_balanced: bool | None
    balanced: bool
    zero_time: bool
    reaction_scale: float | None
    value_ok: bool | None
    value_difference: float | None
    value_tolerance: float | None
    value_node: int | None
    value_dof: int | None
    line: str
    value_line: str | None


@dataclass(frozen=True)
class HistoryEquilibrium:
    """
    The result of check_history_equilibrium: one TimeBalance per output time (rows, in the order of
    times), the floors used and the text.

    driven: the history has a prescribed displacement. floor_force (N), floor_moment (N*mm),
    peak_force, peak_moment: the floors of a load history and the peaks they come from (None for a
    driven history); driven_zero_floor (N) and peak_reaction_scale: a driven history only.
    balance_failed: some time does not balance (equilibrium_failed(text) says the same);
    value_failed: some time's driven value is wrong (driven_value_failed(text) says the same).
    """

    times: tuple[float, ...]
    rows: tuple[TimeBalance, ...]
    driven: bool
    floor_force: float | None
    floor_moment: float | None
    peak_force: float | None
    peak_moment: float | None
    driven_zero_floor: float | None
    peak_reaction_scale: float | None
    balance_failed: bool
    value_failed: bool
    text: str


def driven_value_failed(report: str) -> bool:
    """True when a driven-value line of a load history failed (DRIVEN_VALUE_WRONG stands in the
    text). A predicate of its own, apart from equilibrium_failed: the reactions can balance while
    the driven nodes did not move value x factor."""
    return DRIVEN_VALUE_WRONG in report


def _t(time: float) -> str:
    """A time of the text: ten significant digits, so it reads back within 1e-9 of the duration."""
    return format(float(time) + 0.0, ".10g")


def _g(number: float) -> str:
    return format(float(number) + 0.0, ".6g")


def _history_times(curves: Any, history: Any) -> tuple[list[float], dict]:
    """The output times of the history (core.load_curves.output_times of its duration, output count
    and the curves of CURVES in their order) and name -> Curve."""
    from core import load_curves

    if not isinstance(history, dict) or "duration" not in history or "output_count" not in history:
        raise HistoryEquilibriumError(
            "history_invalid",
            f"The load history must be an object with 'duration' and 'output_count', but it is "
            f"{history!r:.80}.")
    if not isinstance(curves, dict):
        raise HistoryEquilibriumError(
            "history_invalid",
            f"The curves of a load history must be an object of named curves, but they are "
            f"{curves!r:.80}.")
    built = {name: load_curves.curve_from_spec(spec) for name, spec in curves.items()}
    times = load_curves.output_times(history["duration"], history["output_count"],
                                     list(built.values()))
    return [float(time) for time in times], built


def _named_curve(entry: Any, built: dict, what: str, curve_key: str):
    """The Curve an entry names under curve_key, or None when it names none (factor 1). A name
    that is not a curve of the history is refused: never taken as factor 1."""
    if not isinstance(entry, dict) or curve_key not in entry:
        return None
    name = entry[curve_key]
    if not isinstance(name, str) or name not in built:
        raise HistoryEquilibriumError(
            "unknown_curve",
            f"{what} names the curve {name!r:.60}, which is not a curve of the history (curves: "
            f"{', '.join(built) or 'none'}); its factor is never taken as 1.")
    return built[name]


def _factor(curve: Any, time: float) -> float:
    # + 0.0: a factor of -0.0 (a pulse at its start with a negative value) is 0.0
    return 1.0 if curve is None else float(curve.factor(time)) + 0.0


def _join_loads(loads: list, metadata_loads: list) -> None:
    """A load's curve joins its build-metadata load by index in LOADS (the builder writes one
    metadata load per LOADS entry, in order, without the curve key). Refused unless both lists
    have the same length and, per index, the same kind (_load_kind: "force" when no "type") and
    target (str(target).upper(), as solving/pygccx_builder.py writes it)."""
    if len(loads) != len(metadata_loads):
        raise HistoryEquilibriumError(
            "load_count",
            f"The run has {len(loads)} load entries and its build metadata {len(metadata_loads)}: a "
            f"curve factor joins a metadata load by its index in LOADS, so the two lists must be "
            f"equally long.")
    for number, (raw, meta) in enumerate(zip(loads, metadata_loads), 1):
        if not (isinstance(raw, dict) and isinstance(meta, dict)
                and "target" in raw and "target" in meta):
            raise HistoryEquilibriumError(
                "load_mismatch",
                f"Load {number}: the run's entry or the build metadata's is not a load with a "
                f"target, so its curve cannot be joined to it.")
        raw_kind, meta_kind = _load_kind(raw), _load_kind(meta)
        raw_target, meta_target = str(raw["target"]).upper(), str(meta["target"]).upper()
        if (raw_kind, raw_target) != (meta_kind, meta_target):
            raise HistoryEquilibriumError(
                "load_mismatch",
                f"Load {number}: the run's entry is a {raw_kind} on {raw_target} and the build "
                f"metadata's a {meta_kind} on {meta_target}, so its curve cannot be joined to it.")


def _scaled_loads(metadata_loads: list, factors: tuple) -> list[dict]:
    """The metadata loads at one time: a force's vector and a pressure's magnitude times the
    factor of its LOADS entry (pilot position and offset unchanged; the builder's
    "applied_moment", which the check does not read, is left out rather than kept unscaled)."""
    scaled = []
    for entry, factor in zip(metadata_loads, factors):
        copy = {key: value for key, value in entry.items() if key != "applied_moment"}
        if _load_kind(entry) == "force":
            copy["vector"] = [float(v) * factor + 0.0 for v in _load_vector3(entry, "vector")]
        elif "magnitude" in entry:
            try:
                magnitude = float(entry["magnitude"])
            except (TypeError, ValueError) as exc:
                raise PipelineError(
                    f"Equilibrium check: the magnitude of a pressure load ({_load_name(entry)}) is "
                    f"not a number: {entry['magnitude']!r}.") from exc
            copy["magnitude"] = magnitude * factor + 0.0
        scaled.append(copy)
    return scaled


def _scaled_gravity(grav: dict, factor: float) -> dict:
    """build_metadata["gravity"] at one time: weight and constrained node loads times the
    gravity factor; the centroid unchanged."""
    return {
        "weight": [float(v) * factor + 0.0 for v in grav["weight"]],
        "centroid": [float(v) for v in grav["centroid"]],
        "constrained_node_loads": {
            str(node): [float(v) * factor + 0.0 for v in vec] for node, vec in grav["node_loads"].items()
        },
    }


def _scaled_constraints(constraints: list, driven: list, factors: tuple) -> list:
    """CONSTRAINTS at one time: each driven entry's value times its factor (the value the full
    block of that time names); supports unchanged."""
    scaled = list(constraints)
    for (index, entry), factor in zip(driven, factors):
        copy = dict(entry)
        copy["value"] = _driven_value(entry) * factor + 0.0
        scaled[index] = copy
    return scaled


def _driven_value(entry: dict) -> float:
    value = entry["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PipelineError(
            f"Equilibrium check: the value of the driven entry on {entry.get('target', '?')} is "
            f"not a finite number: {value!r}.")
    return float(value)


def _applied_and_moment(loads: list, gravity: dict | None, manifest_tags: dict,
                        time: float) -> tuple[np.ndarray, np.ndarray | None]:
    """A(t) and M(t) (None when no moment is checked) at one time, by the functions the balance
    itself uses, so the peaks of the floors are known before any frame is read. A time whose
    applied load cannot be formed is refused: the floors need it at every time."""
    validate_loads(loads)
    if gravity is not None:
        grav = validated_gravity(gravity)
        total, has_pressure = _gravity_force_total(loads)
        if has_pressure:
            raise HistoryEquilibriumError(
                "applied_unknown",
                f"At t = {_t(time)} gravity stands with a pressure load, whose direction cannot be "
                f"vouched for, so the applied load of the history cannot be formed.")
        return total + grav["weight"], _gravity_applied_moment(loads, grav)
    applied, how = applied_resultant(loads, manifest_tags)
    if applied is None:
        raise HistoryEquilibriumError(
            "applied_unknown",
            f"At t = {_t(time)} the applied load cannot be formed: {how}; the floors of a load "
            f"history need it at every output time.")
    moment, eccentric = applied_moment_about_origin(loads)
    return applied, (moment if eccentric else None)


def _driven_value_check(frame: dict, node_sets: dict, driven: list, values: list,
                        factors: tuple, own_max: list, local_axes: dict | None = None) -> dict:
    """The driven-value check at one time: at every driven node (of the entry's node set, in the
    result) and every dof of the entry, |u - value x f| <= DRIVEN_VALUE_FRACTION x |value| x
    the largest |f| of the entry's own curve. Reported at the node and dof with the largest
    difference / tolerance (a difference that is not a finite number counts as the largest).

    G7.2.2.e (PLAN.md E3 with Amendment A4): for an entry that names a system of local axes, u is
    the LOCAL component (Q u)[dof] of the node's displacement (Q the node's frame from `local_axes`,
    build_metadata["local_axes"]; the frame's "coordinates" for a cylindrical system), and the
    report names the dof in the system's letters ("dof r of local axes BORE"); an entry whose
    system or tag `local_axes` does not hold, or a cylindrical frame without coordinates, is
    refused in one line (LocalAxesRefused), never judged in global axes. Its only production caller,
    check_history_equilibrium, refuses a run with local axes first (a load history with local axes
    is refused at set-up), so this path is reached by a direct call only."""
    index_of = {int(n): i for i, n in enumerate(frame["node_ids"])}
    displacement = np.asarray(frame["displacement"], dtype=float)
    ok, worst, checked = True, None, 0
    for (_, entry), value, factor, top in zip(driven, values, factors, own_max):
        expected = value * factor + 0.0
        tolerance = DRIVEN_VALUE_FRACTION * abs(value) * top
        name = entry_system(entry)
        members = [(int(node), index_of[int(node)]) for node in node_sets.get(str(entry["target"]).upper(), [])
                   if int(node) in index_of]
        moved_by_row = displacement
        words = None
        if name is not None and members:
            system = _local_systems([entry], local_axes)[name]
            coordinates = None
            if system[0] == "C":
                if "coordinates" not in frame:
                    raise LocalAxesRefused(
                        f"Driven value check: local axes {name} are cylindrical, and the result holds "
                        f"no node coordinates, so the frame of a driven node cannot be formed. "
                        f"Refusing to check it.")
                coordinates = np.asarray(frame["coordinates"], dtype=float)
            rows = [row for _, row in members]
            local = np.einsum("kij,kj->ki", _frames_at(name, system, coordinates, rows), displacement[rows])
            moved_by_row = dict(zip(rows, local))
            letters = _letters_of(system[0])
            words = {int(d): f"dof {letters[int(d) - 1]} of local axes {name}" for d in entry["dof"]}
        for node, row in members:
            for dof in entry["dof"]:
                moved = float(moved_by_row[row][int(dof) - 1])
                difference = abs(moved - expected)
                passed = difference <= tolerance
                if not math.isfinite(difference):
                    ratio = math.inf
                elif tolerance > 0:
                    ratio = difference / tolerance
                else:
                    ratio = 0.0 if difference == 0 else math.inf
                checked += 1
                ok = ok and passed
                if worst is None or ratio > worst["ratio"]:
                    worst = {"ratio": ratio, "node": int(node), "dof": int(dof), "moved": moved,
                             "expected": expected, "difference": difference,
                             "tolerance": tolerance, "local": words is not None,
                             "dof_words": words[int(dof)] if words else f"dof {int(dof)}"}
    if not checked:
        raise HistoryEquilibriumError(
            "not_checked", "No driven node of the history is in the result, so the driven value "
                           "cannot be checked. It is never skipped.")
    worst["ok"] = ok
    return worst


def _time_line(time: float, facts: dict, balanced: bool) -> str:
    verdict = "BALANCED" if balanced else "*** DOES NOT BALANCE ***"
    residual, tolerance = facts["force_residual"], facts["force_tolerance"]
    if facts["driven"]:
        scale = facts["reaction_scale"]
        if facts["zero_time"]:
            detail = (f"every driven factor is zero, so no reaction is expected: reaction scale "
                      f"{_g(scale)} N, net force {_g(residual)} N, floor {_g(tolerance)} N")
        elif not facts["scale_usable"]:
            detail = (f"reaction scale {_g(scale)} N, not above {ABSOLUTE_FLOOR:g} N: the prescribed "
                      f"displacement drives no reaction")
        else:
            detail = (f"net force {_g(residual)} N of tolerance {_g(tolerance)} N, "
                      f"{RELATIVE_TOLERANCE:.1%} of the reaction scale {_g(scale)} N")
        return f"t = {_t(time)}: {verdict} ({detail})"
    what = "force residual" if facts["how"] == "exact" else "magnitude difference"
    detail = f"{what} {_g(residual)} N of tolerance {_g(tolerance)} N"
    if facts["moment_checked"]:
        detail += f"; moment {_g(facts['moment_residual'])} of {_g(facts['moment_tolerance'])} N*mm"
    if not balanced:
        failed = [name for name, passed in (("force", facts["force_balanced"]),
                                            ("moment", facts["moment_balanced"])) if passed is False]
        detail += f"; failed: {' and '.join(failed)}"
    return f"t = {_t(time)}: {verdict} ({detail})"


def _value_line(time: float, worst: dict) -> str:
    where = f" at node {worst['node']} {worst['dof_words']}" if worst.get("local") else ""
    if worst["ok"]:
        return (f"Driven value at t = {_t(time)}: every driven node and dof follows value x factor "
                f"(largest difference {_g(worst['difference'])} mm{where}, tolerance "
                f"{_g(worst['tolerance'])} mm).")
    dof_words = worst.get("dof_words", f"dof {worst['dof']}")
    return (f"{DRIVEN_VALUE_WRONG} at t = {_t(time)}: node {worst['node']} {dof_words} moved "
            f"{_g(worst['moved'])} mm, expected {_g(worst['expected'])} mm (difference "
            f"{_g(worst['difference'])} mm, tolerance {_g(worst['tolerance'])} mm).")


_FLOOR_BASIS = [
    f"Basis of the floors (PROVISIONAL, none measured): (i) {HISTORY_FLOOR_FRACTION:g} is the default of",
    "CalculiX's own zero-force criterion (*CONTROLS), which judges the largest nodal residual against",
    "the time-averaged nodal force, not a reaction sum against the total load, so it gives the order",
    "of the number only; (ii) the peak, never a time average, which depends on increments this check",
    "cannot see; (iii) at a time whose factor is 0 the reaction is what the earlier steps leave, so",
    "its noise scales with the load carried before (INFERRED); (iv) the fixed floors stay lower",
    "bounds: a history is never judged stricter than a run without one.",
]


def check_history_equilibrium(
    frames: list[dict[str, Any]],
    *,
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    metadata_loads: list[dict[str, Any]],
    curves: dict[str, Any],
    history: dict[str, Any],
    manifest_tags: dict[str, dict[str, Any]] | None = None,
    gravity_spec: dict[str, Any] | None = None,
    gravity_metadata: dict[str, Any] | None = None,
) -> HistoryEquilibrium:
    """
    The force and moment balance at EACH output time of a load history (G8.2.2.e), and for a
    prescribed displacement the check that the driven nodes moved value x factor.

    frames: one parse_frd-shaped dict per output time (node_ids, nodal_force, coordinates, and
    for a driven history displacement), in the order of the output times, which are
    core.load_curves.output_times(HISTORY duration, output_count, the curves of CURVES in their
    order). A count that differs is refused (frame_count): a frame is never paired with a time by
    position in silence. node_sets: the node sets by upper-case tag. constraints, loads: the RAW
    CONSTRAINTS and LOADS of run_config.py ("curve" keys included). metadata_loads:
    build_metadata["loads"] (no curve key; joined to LOADS by index after the check of
    _join_loads). curves, history: CURVES and HISTORY. manifest_tags: the tags of the manifest
    (for a pressure load's face). gravity_spec: the raw GRAVITY (its "curve"), with
    gravity_metadata, build_metadata["gravity"]; both or neither.

    At each time t every load is its nominal value times f(t) = Curve.factor(t) of the curve its
    entry names (no curve: 1), gravity likewise, and check_equilibrium's own rule is applied
    (_equilibrium_state, one body of the rule) with the floors of the history: force
    max(ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION x the largest |A(t)|), moment
    max(MOMENT_ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION x the largest |M(t)|), both PROVISIONAL and
    known from the loads alone before any frame is read. A driven history: at a time where every
    driven factor is zero (ZERO_FACTOR_FRACTION of its own curve's largest |f|) no reaction is
    expected and the floor is max(ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION x the largest reaction
    scale over the times); every other time keeps the rule of a driven run; and at every time
    every driven node and dof must follow value x f(t) within DRIVEN_VALUE_FRACTION x |value| x
    max|f| (a line and a predicate of its own, driven_value_failed).

    Text: ONE head (what is checked, the floors and their basis; a pressure load's magnitude-only
    comparison once; for a driven history the line that the balance cannot see a wrong prescribed
    value, followed by the statement of the value check), ONE line per time, "t = <t>: BALANCED
    (...)" or "t = <t>: *** DOES NOT BALANCE *** (...)", residuals in N and N*mm, plus one
    driven-value line per time for a driven history ("Driven value at t = <t>: ..." or
    DRIVEN_VALUE_WRONG + " at t = <t>: node ... dof ..."); and the full block of
    check_equilibrium for the FIRST time that does not balance only. equilibrium_failed,
    equilibrium_banner and is_displacement_report read it as they read a text of one state.

    Refused (HistoryEquilibriumError, one of HISTORY_REFUSALS; or the PipelineError of the check or
    of core.load_curves): a history or curves that are not objects, a frame that is not a result,
    a frame count that differs from the output times, LOADS and the metadata loads of another
    length or another kind or target at an index, a curve name that is not in CURVES, gravity_spec
    without gravity_metadata or the other way, a frame of a driven history without displacements,
    a time whose applied load cannot be formed, a time whose balance gives no verdict.

    Not done here (named): the pressure sign (by magnitude, as without a history); wiring into
    `fea run` (G8.2.2.g; run.py refuses every history before the mesh).

    G7.2.2.e: a history whose CONSTRAINTS name a system of local axes is refused first, in one line
    (LocalAxesRefused, the words of solving.local_axes_options.RUN_TEXTS["with_history"]): a load
    history with local axes is refused at set-up, and this check never reads one in global axes.
    """
    from solving.history_options import CURVE_KEY
    from solving.local_axes_options import RUN_TEXTS

    refuse_local_entries(constraints, RUN_TEXTS["with_history"])
    times, built = _history_times(curves, history)
    if not isinstance(frames, (list, tuple)):
        raise HistoryEquilibriumError(
            "frame_invalid",
            f"The results of a load history must be a list of frames, one per output time, but "
            f"they are a {type(frames).__name__}.")
    frames = list(frames)
    for number, frame in enumerate(frames, 1):
        if not isinstance(frame, dict) or "node_ids" not in frame:
            raise HistoryEquilibriumError(
                "frame_invalid", f"Frame {number} of the load history is not a parsed result (no node_ids).")
    if len(frames) != len(times):
        raise HistoryEquilibriumError(
            "frame_count",
            f"The load history has {len(times)} output times and {len(frames)} result frames were "
            f"given: a frame is never paired with a time by position when the counts differ.")
    loads = list(loads or ())
    metadata_loads = list(metadata_loads or ())
    constraints = list(constraints or ())
    tags = manifest_tags if manifest_tags is not None else {}
    _join_loads(loads, metadata_loads)
    if (gravity_spec is None) != (gravity_metadata is None):
        raise HistoryEquilibriumError(
            "gravity_mismatch",
            "Gravity is given " + ("without its build metadata (weight, centroid, node loads)"
                                   if gravity_metadata is None else "in the build metadata but not "
                                   "in the run (GRAVITY, with its curve)")
            + ", so its factor cannot be applied.")
    if gravity_spec is not None and not isinstance(gravity_spec, dict):
        raise HistoryEquilibriumError(
            "gravity_mismatch",
            f"GRAVITY of the run must be an object (with its curve), but it is {gravity_spec!r:.60}.")
    load_curve = [_named_curve(entry, built, f"Load {number} ({_load_name(entry)})", CURVE_KEY)
                  for number, entry in enumerate(loads, 1)]
    gravity_curve = (_named_curve(gravity_spec, built, "Gravity", CURVE_KEY)
                     if gravity_spec is not None else None)
    driven = [(index, entry) for index, entry in enumerate(constraints) if _is_driven(entry)]
    driven_curve = [_named_curve(entry, built, f"Constraint {index + 1} (a driven displacement on "
                                 f"{str(entry.get('target', '?')).upper()})", CURVE_KEY)
                    for index, entry in driven]
    driven_values = [_driven_value(entry) for _, entry in driven]
    if driven:
        for time, frame in zip(times, frames):
            shape = (len(frame["node_ids"]), 3)
            if "displacement" not in frame or np.shape(frame["displacement"]) != shape:
                raise HistoryEquilibriumError(
                    "no_displacement",
                    f"The result at t = {_t(time)} holds no displacements of every node, so the "
                    f"driven value of the history cannot be checked; it is never skipped.")

    grav = validated_gravity(gravity_metadata) if gravity_metadata is not None else None
    validate_loads(metadata_loads)
    load_factors = [tuple(_factor(curve, time) for curve in load_curve) for time in times]
    gravity_factors = [_factor(gravity_curve, time) if grav is not None else None for time in times]
    driven_factors = [tuple(_factor(curve, time) for curve in driven_curve) for time in times]
    scaled_loads = [_scaled_loads(metadata_loads, factors) for factors in load_factors]
    scaled_gravity = [_scaled_gravity(grav, factor) if grav is not None else None
                      for factor in gravity_factors]
    scaled_constraints = [_scaled_constraints(constraints, driven, factors)
                          for factors in driven_factors]

    floor_force = floor_moment = peak_force = peak_moment = None
    zero_floor = peak_scale = None
    zero = [False] * len(times)
    own_max: list[float] = []
    moment_checked = False
    if driven:
        own_max = [max(abs(factors[j]) for factors in driven_factors) for j in range(len(driven))]
        zero = [all(abs(factors[j]) <= ZERO_FACTOR_FRACTION * own_max[j] for j in range(len(driven)))
                for factors in driven_factors]
        scales = []
        for frame, scaled in zip(frames, scaled_constraints):
            if "nodal_force" not in frame:
                continue    # the check of that time refuses it
            held = constrained_reaction(frame, node_sets, scaled)
            if held.per_constraint and not held.missing_driven:
                scales.append(_reaction_scale(held))
        peak_scale = max(scales, default=0.0)
        zero_floor = max(ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION * peak_scale)
    else:
        formed = [_applied_and_moment(scaled, gravity, tags, time)
                  for time, scaled, gravity in zip(times, scaled_loads, scaled_gravity)]
        peak_force = max(float(np.linalg.norm(applied)) for applied, _ in formed)
        moments = [float(np.linalg.norm(moment)) for _, moment in formed if moment is not None]
        moment_checked = bool(moments)
        peak_moment = max(moments, default=0.0)
        floor_force = max(ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION * peak_force)
        floor_moment = max(MOMENT_ABSOLUTE_FLOOR, HISTORY_FLOOR_FRACTION * peak_moment)

    rows: list[TimeBalance] = []
    first_failure = None
    for k, time in enumerate(times):
        text, facts = _equilibrium_state(
            frames[k], node_sets, scaled_constraints[k], scaled_loads[k], tags, scaled_gravity[k],
            floor_force=floor_force, floor_moment=floor_moment, driven_zero_time=zero[k],
            driven_zero_floor=zero_floor if zero[k] else None)
        if not facts["checked"]:
            raise HistoryEquilibriumError(
                "not_checked",
                f"At t = {_t(time)} the balance gives no verdict (the result holds no nodal forces "
                f"or no held node, or the applied load cannot be compared); a time of a load "
                f"history is never left out.")
        balanced = bool(facts["force_balanced"]) and facts["moment_balanced"] is not False
        if not balanced and first_failure is None:
            first_failure = (time, text)
        worst = (_driven_value_check(frames[k], node_sets, driven, driven_values,
                                     driven_factors[k], own_max) if driven else None)
        rows.append(TimeBalance(
            time=time, load_factors=load_factors[k], gravity_factor=gravity_factors[k],
            driven_factors=driven_factors[k], applied=facts["applied"],
            applied_moment=facts["applied_moment"], gravity_correction=facts["gravity_correction"],
            force_residual=facts["force_residual"], force_tolerance=facts["force_tolerance"],
            force_balanced=bool(facts["force_balanced"]), moment_residual=facts["moment_residual"],
            moment_tolerance=facts["moment_tolerance"], moment_balanced=facts["moment_balanced"],
            balanced=balanced, zero_time=zero[k], reaction_scale=facts.get("reaction_scale"),
            value_ok=None if worst is None else worst["ok"],
            value_difference=None if worst is None else worst["difference"],
            value_tolerance=None if worst is None else worst["tolerance"],
            value_node=None if worst is None else worst["node"],
            value_dof=None if worst is None else worst["dof"],
            line=_time_line(time, facts, balanced),
            value_line=None if worst is None else _value_line(time, worst),
        ))

    lines = ["", "EQUILIBRIUM OF A LOAD HISTORY", "-" * 60]
    if driven:
        lines += [
            "This run is driven by a prescribed displacement on a load curve and has no applied load,",
            f"so at each of its {len(times)} output times the reactions at all held node-DOFs, driven",
            f"entries included, must add up to zero, within {RELATIVE_TOLERANCE:.1%} of the reaction "
            f"scale (the largest",
            "reaction of one entry) at that time. Each node contributes only the directions it is held in.",
            f"At a time where every driven factor is zero (|factor| at most {ZERO_FACTOR_FRACTION:g} x the "
            f"largest |factor|",
            "of its own curve) no reaction is expected: the reaction scale and the net force must both be",
            f"within the floor max({ABSOLUTE_FLOOR:g} N, {HISTORY_FLOOR_FRACTION:g} x the peak reaction "
            f"scale {_g(peak_scale)} N) = {_g(zero_floor)} N (PROVISIONAL).",
            *_FLOOR_BASIS,
            "This check cannot see a wrong prescribed value: the driven reaction and the support",
            "reactions cancel whatever value was prescribed.",
            "So the driven value is checked on its own: at every output time every driven node and dof",
            f"must have moved value x factor, within {DRIVEN_VALUE_FRACTION:g} x |value| x the largest "
            f"|factor| of its",
            "own curve (PROVISIONAL: the result file keeps 6 significant digits).",
            "No moment check is made: with no applied load there is no eccentric load.",
        ]
    else:
        lines += [
            f"Whatever load goes in must come back out through the constraints, at each of the "
            f"{len(times)} output",
            "times: every load at its nominal value times its curve factor at that time (a load without",
            "a curve at its full value), checked by the rule of a run without a history.",
            f"Force: the tolerance at each time is the larger of {RELATIVE_TOLERANCE:.1%} of the applied "
            f"load at that time",
            f"and the floor max({ABSOLUTE_FLOOR:g} N, {HISTORY_FLOOR_FRACTION:g} x the peak applied load "
            f"{_g(peak_force)} N) = {_g(floor_force)} N (PROVISIONAL).",
        ]
        if moment_checked:
            lines += [
                f"Moment, about the global origin: the larger of {RELATIVE_TOLERANCE:.1%} of the applied "
                f"moment at that time",
                f"and the floor max({MOMENT_ABSOLUTE_FLOOR:g} N*mm, {HISTORY_FLOOR_FRACTION:g} x the peak "
                f"applied moment {_g(peak_moment)} N*mm) = {_g(floor_moment)} N*mm (PROVISIONAL).",
            ]
        lines += _FLOOR_BASIS
        if any(_load_kind(entry) == "pressure" for entry in metadata_loads):
            lines += [
                "Compared by magnitude only, since a pressure resultant depends on face orientation:",
                "the sign of a pressure load's factor is not seen.",
            ]
        if grav is not None:
            lines += [
                "Gravity: the weight and the gravity load on the held node-DOFs are taken at the",
                "gravity curve's factor at each time; the printed reaction is corrected by that load.",
            ]
    lines.append("")
    for row in rows:
        lines.append(row.line)
        if row.value_line is not None:
            lines.append(row.value_line)
    if first_failure is not None:
        lines += ["", f"Full check at the first output time that does not balance, t = "
                      f"{_t(first_failure[0])}:"]
        lines += first_failure[1].split("\n")
    text = "\n".join(lines)

    balance_failed = any(not row.balanced for row in rows)
    value_failed = any(row.value_ok is False for row in rows)
    log.info(
        "Equilibrium of a load history: %d output times, %d do not balance, %d with a wrong "
        "driven value -> %s",
        len(rows), sum(not row.balanced for row in rows),
        sum(row.value_ok is False for row in rows),
        "IMBALANCED" if balance_failed or value_failed else "balanced",
    )
    return HistoryEquilibrium(
        times=tuple(times), rows=tuple(rows), driven=bool(driven), floor_force=floor_force,
        floor_moment=floor_moment, peak_force=peak_force, peak_moment=peak_moment,
        driven_zero_floor=zero_floor, peak_reaction_scale=peak_scale,
        balance_failed=balance_failed, value_failed=value_failed, text=text,
    )
