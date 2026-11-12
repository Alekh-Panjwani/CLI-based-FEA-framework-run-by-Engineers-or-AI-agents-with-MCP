"""
Pre-solve KEY and VALUE check of the VALIDATION block of two known-answer cases:
nafems_le10 and cantilever_plastic_increment.

Until now nothing looked at these two blocks before the solve: a missing key was a KeyError, a zero
reference a division by zero, and a bad role a PipelineError, all raised by postprocessing.validation
(or run.py) AFTER meshing and solving. This module holds the ONE rule and text, used by the pre-solve
check VALIDATION_BLOCK_INVALID (solving/presolve_checks.py, so run.py and `fea presolve-check` refuse
before meshing) and by tagging.setup_config.validate_config (headless setup and the guided menu), the
same way solving.analysis_options.case_analysis_problem is shared.

Every rule below was derived from what the two validators (and run.py's dispatch for the plastic case)
read or divide by; see the tables under KEYS_READ_BY_VALIDATOR. A test (tests/test_validation_block_options)
parses the validators' source and fails when a key they read is not listed here.

WHAT THIS DOES NOT CHECK (each needs the mesh, a result file or a sibling run, so it stays a failure or
an INCONCLUSIVE at the solve):
  - nafems_le10: that the "point" lies within 1 mm of a mesh node (the validator measures this against
    the built mesh); that the point lies on the plate at all; that "reference" is the published value.
  - cantilever_plastic_increment: that "slab_half_width" equals the mesh element size (the validator
    compares it with the element size of the built mesh); that at least 4 nodes fall in the slab; that
    "target" names a tag that exists; that the control run named by "control_run" exists, has been
    solved, has the same mesh and a force of the same sign; that "length", "width", "height" agree
    with the geometry actually meshed; that "control_run" is not this very run.
  - the ANALYSIS setting (that is VALIDATION_CASE_NEEDS_ANALYSIS) and the load/validation agreement
    (VALIDATION_LOAD_MISMATCH).
  - any other VALIDATION case, and unknown extra keys (the validators ignore them).
The check says nothing about whether a block is RIGHT, only that the validator can read it.
"""

from __future__ import annotations

import math
from typing import Any

LE10_CASE = "nafems_le10"
PLASTIC_INCREMENT_CASE = "cantilever_plastic_increment"
CASES = (LE10_CASE, PLASTIC_INCREMENT_CASE)

STRESS_COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "zx")
"""Copied from postprocessing.validation.STRESS_COMPONENTS (solving does not import postprocessing);
a test compares the two."""

PLASTIC_ROLES = ("control", "plastic")

KEYS_READ_BY_VALIDATOR: dict[str, frozenset[str]] = {
    LE10_CASE: frozenset({"point", "component", "reference", "tolerance"}),
    PLASTIC_INCREMENT_CASE: frozenset({
        "role", "target", "length", "width", "height", "station", "slab_half_width",
        "control_run", "tolerance"}),
}
"""Keys of the VALIDATION block each validator (and, for the plastic case, run.py's dispatch) reads.
The single source for the drift test: a key read in postprocessing.validation that is not in this table
(or in KEYS_SET_BY_RUN) fails that test."""

KEYS_SET_BY_RUN: dict[str, frozenset[str]] = {
    LE10_CASE: frozenset(),
    PLASTIC_INCREMENT_CASE: frozenset({"nlgeom", "plasticity", "control_force_n", "plastic_force_n"}),
}
"""Keys run.py writes into its own copy of the block before calling the validator. They are never
user input, so this check does not read them."""

REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    LE10_CASE: ("point", "reference"),
    PLASTIC_INCREMENT_CASE: ("role", "target", "length", "width", "height", "station", "slab_half_width"),
}
"""Keys without which the validator raises KeyError (component and tolerance have defaults; control_run
is required only for role 'plastic')."""


def _is_number(value: Any) -> bool:
    """A finite int or float (not a bool). NaN and infinity pass `float()` but break the comparisons."""
    return (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value))


def _number_problem(head: str, key: str, value: Any, *, positive: bool = False) -> str | None:
    if not _is_number(value):
        return f"{head}: \"{key}\" must be a finite number, got {value!r}."
    if positive and value <= 0:
        return f"{head}: \"{key}\" must be positive, got {value!r}."
    return None


def _le10_problems(block: dict[str, Any]) -> list[str]:
    head = f"Validation case '{LE10_CASE}'"
    found: list[str] = []
    if "point" not in block:
        found.append(f"{head} needs \"point\" (the [x, y, z] coordinate in mm of the node where the stress "
                     f"is read).")
    else:
        point = block["point"]
        if (not isinstance(point, (list, tuple)) or len(point) != 3
                or not all(_is_number(v) for v in point)):
            found.append(f"{head}: \"point\" must be three finite numbers [x, y, z] in mm, got {point!r}.")
    if "reference" not in block:
        found.append(f"{head} needs \"reference\" (the published stress in MPa, not zero: the error is "
                     f"divided by it).")
    else:
        reference = block["reference"]
        problem = _number_problem(head, "reference", reference)
        if problem:
            found.append(problem)
        elif reference == 0:
            found.append(f"{head}: \"reference\" must not be 0 (the relative error divides by it).")
    if "component" in block:
        component = str(block["component"]).lower()
        if component not in STRESS_COMPONENTS:
            found.append(f"{head}: \"component\" must be one of {', '.join(sorted(STRESS_COMPONENTS))}, "
                         f"got {block['component']!r}.")
    if "tolerance" in block:
        problem = _number_problem(head, "tolerance", block["tolerance"], positive=True)
        if problem:
            found.append(problem)
    return found


def _plastic_increment_problems(block: dict[str, Any]) -> list[str]:
    head = f"Validation case '{PLASTIC_INCREMENT_CASE}'"
    found: list[str] = []
    role = None
    if "role" not in block:
        found.append(f"{head} needs \"role\": 'control' (the elastic control run) or 'plastic'.")
    else:
        raw = block["role"]
        lowered = str(raw).lower()
        if lowered not in PLASTIC_ROLES:
            found.append(f"{head}: \"role\" must be 'control' or 'plastic', got {raw!r}.")
        elif lowered == "control" and raw != "control":
            # run.py reads the control force only when the role is exactly 'control'; any other
            # spelling is treated as a plastic run there and the control validator then finds no force.
            found.append(f"{head}: \"role\" must be written exactly 'control' (lower case), got {raw!r}.")
        else:
            role = lowered
    if "target" not in block:
        found.append(f"{head} needs \"target\" (the tip face tag the force acts on).")
    elif not isinstance(block["target"], str) or not block["target"].strip():
        found.append(f"{head}: \"target\" must be a non-empty tag name, got {block['target']!r}.")
    good: dict[str, float] = {}
    for key in ("length", "width", "height"):
        if key not in block:
            found.append(f"{head} needs \"{key}\" (mm).")
            continue
        problem = _number_problem(head, key, block[key], positive=True)
        if problem:
            found.append(problem)
        else:
            good[key] = float(block[key])
    if "station" not in block:
        found.append(f"{head} needs \"station\" (x1, mm from the fixed end).")
    else:
        problem = _number_problem(head, "station", block["station"])
        if problem:
            found.append(problem)
        elif block["station"] < 0:
            found.append(f"{head}: \"station\" must not be negative, got {block['station']!r}.")
        elif "length" in good and block["station"] >= good["length"]:
            found.append(f"{head}: \"station\" ({block['station']!r}) must be less than \"length\" "
                         f"({good['length']!r}); a station at or beyond the tip leaves nothing to compare.")
    if "slab_half_width" not in block:
        found.append(f"{head} needs \"slab_half_width\" (mm; the benchmark pins it to the mesh element size).")
    else:
        problem = _number_problem(head, "slab_half_width", block["slab_half_width"], positive=True)
        if problem:
            found.append(problem)
    if role == "plastic":
        run = block.get("control_run")
        if not isinstance(run, str) or not run.strip():
            found.append(f"{head} with role 'plastic' needs \"control_run\" naming the control run folder "
                         f"of this project, got {run!r}.")
    if "tolerance" in block:
        problem = _number_problem(head, "tolerance", block["tolerance"], positive=True)
        if problem:
            found.append(problem)
    return found


def validation_block_problems(validation: Any) -> list[str]:
    """Every refusal sentence for a nafems_le10 or cantilever_plastic_increment VALIDATION block, in a
    fixed order; empty when the block can be read by its validator, when the case is another case, or
    when `validation` is not a dict (the callers handle that themselves). The case name is lower-cased."""
    if not isinstance(validation, dict):
        return []
    case = str(validation.get("case", "")).lower()
    if case == LE10_CASE:
        return _le10_problems(validation)
    if case == PLASTIC_INCREMENT_CASE:
        return _plastic_increment_problems(validation)
    return []


def validation_block_problem(validation: Any) -> str | None:
    """The ONE rule and text of "this block cannot be read by its validator": the refusal message (all
    sentences, space-joined, with the closing advice), or None. Used by solving.presolve_checks (id
    VALIDATION_BLOCK_INVALID) and tagging.setup_config (validate_config). See the module docstring for
    what it does NOT check."""
    found = validation_block_problems(validation)
    if not found:
        return None
    return (" ".join(found) + " Fix the VALIDATION block in run_config.py (or \"validation\" in a "
            "headless JSON configuration); this would otherwise fail only after meshing and solving.")
