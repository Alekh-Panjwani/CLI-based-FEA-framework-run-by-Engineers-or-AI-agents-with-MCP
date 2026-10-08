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
"""

from typing import Any

import numpy as np

from core.logging_setup import get_logger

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
        kind = str(entry.get("type", "force")).lower()
        if kind == "force":
            total += np.asarray(entry["vector"], dtype=float)
        elif kind == "pressure":
            has_pressure = True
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


def applied_moment_about_origin(loads: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
    """
    Sum the moment every ECCENTRIC force load introduces, about the global
    origin.

    The origin is used as the reference point for every run, regardless of
    how many eccentric loads exist - not because it is special, but because
    moment equilibrium genuinely holds about ANY consistent reference point,
    and a reference that depended on which single load happened to be
    eccentric would silently change meaning the moment a second eccentric
    load was added to the same run. A load with no offset (or an
    all-zero offset) contributes nothing, matching build_model()'s own
    "no offset -> no moment" behaviour exactly.

    Returns:
        Tuple of (moment vector in N*mm, whether ANY load was eccentric).
        The second value lets the caller skip the entire moment-balance
        report when it is False, so a run with no eccentric load is
        completely unaffected by this feature.
    """
    total = np.zeros(3)
    any_eccentric = False
    for entry in loads:
        offset = entry.get("offset")
        if not offset or all(float(v) == 0.0 for v in offset):
            continue
        vector = np.asarray(entry["vector"], dtype=float)
        pilot_position = np.asarray(entry["pilot_position"], dtype=float)
        total += np.cross(pilot_position, vector)
        any_eccentric = True
    return total, any_eccentric


def reaction_moment_about_origin(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
) -> np.ndarray:
    """
    Sum r x F over every constrained node, about the global origin - the
    moment counterpart to the existing per-node force summation in
    check_equilibrium() below.

    Reuses the exact same per-node, per-constrained-DOF masking logic as
    the force sum: only the DOF components a node is ACTUALLY held in
    contribute, since an unconstrained (or partially constrained)
    component is an internal force that cancels against neighbouring
    elements and must not leak into either the force or the moment check.

    Returns a zero vector (not an error) if node coordinates are
    unavailable or there is nothing to sum - the caller only uses this
    when applied_moment_about_origin() has already confirmed an eccentric
    load exists, and a genuine data gap is reported the same way the
    existing force-balance check already reports one, rather than raising.
    """
    if "coordinates" not in parsed or "nodal_force" not in parsed:
        return np.zeros(3)

    node_ids = parsed["node_ids"]
    coordinates = parsed["coordinates"]
    forces = parsed["nodal_force"]
    index_of = {int(n): i for i, n in enumerate(node_ids)}

    total = np.zeros(3)
    for entry in constraints:
        name = str(entry["target"]).upper()
        dofs = [int(d) - 1 for d in entry["dof"]]
        rows = [index_of[int(n)] for n in node_sets.get(name, [])
                if int(n) in index_of]
        for row in rows:
            masked_force = np.zeros(3)
            for dof in dofs:
                masked_force[dof] = forces[row, dof]
            total += np.cross(coordinates[row], masked_force)

    return total


def check_equilibrium(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    manifest_tags: dict[str, dict[str, Any]],
) -> str:
    """
    Sum the reactions at the constrained nodes and compare to the applied load.

    Returns:
        A report for the summary. Empty if reaction data is unavailable.
    """
    if "nodal_force" not in parsed:
        return ""

    node_ids = parsed["node_ids"]
    forces = parsed["nodal_force"]
    index_of = {int(n): i for i, n in enumerate(node_ids)}

    # A node held in only one direction has a true reaction in that direction
    # only. Its other two force components are internal forces, which cancel
    # against neighbouring elements and are meaningless taken alone. Summing all
    # three at a symmetry plane produces a large spurious imbalance, so each
    # node contributes only its constrained components.
    mask = np.zeros_like(forces)
    per_constraint: list[tuple[str, np.ndarray, int]] = []

    for entry in constraints:
        name = str(entry["target"]).upper()
        dofs = [int(d) - 1 for d in entry["dof"]]
        rows = [index_of[int(n)] for n in node_sets.get(name, [])
                if int(n) in index_of]
        if not rows:
            continue

        contribution = np.zeros(3)
        for dof in dofs:
            contribution[dof] = forces[rows, dof].sum()
            mask[rows, dof] = 1.0
        per_constraint.append((name, contribution, len(rows)))

    if not per_constraint:
        return ""

    reaction = (forces * mask).sum(axis=0)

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
    ]

    if len(per_constraint) > 1:
        for name, total, count in per_constraint:
            lines.append(
                f"  {name:<24} ({total[0]:>12.4g}, {total[1]:>12.4g}, "
                f"{total[2]:>12.4g}) N   over {count} nodes"
            )

    if applied is None:
        lines += [
            "",
            f"The applied resultant could not be determined: {how}.",
            "The reactions above are reported without a comparison.",
        ]
        return "\n".join(lines)

    lines.append(
        f"{'Applied load':<26} "
        f"({applied[0]:>12.4g}, {applied[1]:>12.4g}, {applied[2]:>12.4g}) N"
    )

    applied_magnitude = float(np.linalg.norm(applied))
    tolerance = max(RELATIVE_TOLERANCE * applied_magnitude, ABSOLUTE_FLOOR)

    if how == "exact":
        residual = reaction + applied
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

    lines.append("")
    if balanced:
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
        np.round(reaction, 4), np.round(applied, 4), residual_magnitude,
        fraction * 100.0, "balanced" if balanced else "IMBALANCED",
    )

    applied_moment, any_eccentric = applied_moment_about_origin(loads)
    if any_eccentric:
        reaction_moment = reaction_moment_about_origin(parsed, node_sets, constraints)
        moment_total = applied_moment + reaction_moment
        moment_residual = float(np.linalg.norm(moment_total))
        applied_moment_magnitude = float(np.linalg.norm(applied_moment))
        moment_tolerance = max(
            RELATIVE_TOLERANCE * applied_moment_magnitude, MOMENT_ABSOLUTE_FLOOR
        )
        moment_balanced = moment_residual <= moment_tolerance
        moment_fraction = (
            moment_residual / applied_moment_magnitude if applied_moment_magnitude else 0.0
        )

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
        if moment_balanced:
            lines.append(
                f"  MOMENT BALANCED - residual is {moment_fraction:.2%} of the applied moment."
            )
        else:
            lines.append(f"  *** MOMENT DOES NOT BALANCE ***")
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

    return "\n".join(lines)


def equilibrium_failed(report: str) -> bool:
    """True when the force or the moment balance failed. The same text test as
    the banner, so the banner and the exit code can never disagree."""
    return "DOES NOT BALANCE" in report


def equilibrium_banner(report: str) -> str:
    """A short final banner, printed only when the model does not balance."""
    if "DOES NOT BALANCE" not in report:
        return ""
    rule = "=" * 70
    return (
        f"{rule}\n"
        f"  *** EQUILIBRIUM CHECK FAILED ***\n"
        f"  The applied load is not being fully reacted at the constraints.\n"
        f"  See the EQUILIBRIUM section above before trusting this result.\n"
        f"{rule}"
    )
