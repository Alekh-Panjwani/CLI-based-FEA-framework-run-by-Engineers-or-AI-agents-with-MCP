"""
Non-interactive run setup: write run_config.py from a JSON file.

    fea setup <project> <run> --config <file.json>

The guided setup (tagging/setup_run.py) asks questions and opens a Gmsh window;
this module is its scriptable counterpart for an agent or a script. It validates
the file, collects EVERY problem (not only the first), and only if there is none
writes the run through setup_run.render_config - the same function the guided
setup uses, so the file cannot be told apart from a guided one.

It never defaults a physical input. The material, the constraints and the loads
must be given, and every load must carry its type, its target and its vector (or
magnitude). A missing field is a refusal that lists ALL missing fields at once.

JSON format (all keys lower case):

    {
      "material": "ss304",
      "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
      "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}],
      "analysis": {"nlgeom": true, "plasticity": false, "max_increments": 100},
      "symmetry_plane": "XY",
      "validation": {"case": "cantilever_end_load", "target": "LOAD_FACE", ...},
      "tags": "replicate"
    }

Required: material, constraints, loads. Optional: analysis, symmetry_plane,
validation, tags, gravity, curves, history, centrifugal, local_axes. "loads" may be absent (or empty) ONLY
when "gravity" or "centrifugal" is given: a run needs a face load or a body load. A modal run
(G5.1.2.a: "analysis": {"type": "modal", "modes": N, "frequency_range": [low, high] optional, in
Hz}) is the exception: it takes
NO load, so "loads" may be absent or empty, and a load, gravity, a prescribed displacement, a
symmetry plane, a validation block, a material without density or with a plasticity curve, and a
part with no support are refused (solving.analysis_options.modal_problems).
A buckling run (G5.2.2.a: "analysis": {"type": "buckling", "modes": N}) needs supports AND at
least one force or pressure ("loads" stays required; all loads are scaled together), and a
prescribed displacement, gravity, a symmetry plane, a validation block (G5.2.2.j: other than the
buckling case "buckling_euler_column"), a free part, a material with a plasticity curve, a frequency
range and nlgeom, plasticity or strain are refused
(solving.analysis_options.buckling_problems and analysis_problems). A material without density is
accepted. The message of a written buckling run carries analysis_options.BUCKLING_LOADS_SCALED.
The buckling case (G5.2.2.j) is held to solving.analysis_options.buckling_case_problems, whose face
tests read the geometry of the run's tags: with "tags": {"new": ...} the entries this validator builds
for the new tags (tagging.pick.entries_for_project), with "replicate" the previous run's manifest.
G5.2.3.c: a caller that holds the run's tags already (the guided set-up of a new run, which writes no
"tags" setting) gives them as `run_tags`; the face tests then read those.

"gravity": {"direction": [dx, dy, dz], "g": 9810.0} is a self-weight body load on the
whole body (direction required and never defaulted; g in mm/s^2, default 9810.0). It
needs a material with a density, and is refused together with a pressure load, large
deflection or plasticity (see solving/gravity_options.py).

G7.1.2.a: "centrifugal": {"speed": S, "unit": "rpm" | "rad/s" | "Hz", "axis_point": [x, y, z],
"axis_direction": [a, b, c]} is the body load of the whole part spinning about the axis through
axis_point (mm) along axis_direction. Every key is required and none is defaulted (the unit is
matched without regard to letter case); it needs a material with a density. Its rules, the one
conversion to omega and the one unit direction are solving/centrifugal_options.py's. It is written
as CENTRIFUGAL after GRAVITY, compared in the read-back, and the message of a written run carries
its read-back lines (centrifugal_options.readback_lines). `fea run` does not solve it yet.
G7.1.2.b: a centrifugal load stands with supports, forces (an offset too) and gravity. Refused, each
in its own words, by the same rules as the pre-solve checks: a prescribed displacement, nlgeom,
plasticity, a pressure load or a symmetry plane (analysis_options.refuse_unsupported with
centrifugal_present), any validation block (analysis_options.centrifugal_validation_problem), a modal
run (modal_with_centrifugal), a buckling run (buckling_with_centrifugal) and a load history
(history_options, with_centrifugal). The load is present when "centrifugal" is given and not null,
also when its block is refused (so every combination is named at once).

G7.2.2.a: "local_axes": {"NAME": {"type": "rectangular", "x_direction": [..], "xy_direction": [..]} or
{"type": "cylindrical", "axis_point": [..], "axis_direction": [..]}, ...} defines named systems of local
axes, and a constraint entry names one with "system": "NAME" (its dofs 1, 2, 3 are then x', y', z' or
r, t, z). Every rule is solving.local_axes_options.local_axes_problems' (the same as the pre-solve ids
LOCAL_AXES_*): a force or a pressure may not name a system, and a run with local axes takes no modal or
buckling type, nlgeom, plasticity, load history, validation block or centrifugal load. Names are
matched without regard to letter case and written in upper case. It is written as LOCAL_AXES after
CENTRIFUGAL, compared in the read-back with the "system" of every entry, and the message of a written
run carries its read-back lines (local_axes_options.readback_lines). `fea run` does not solve it yet.

The "tags" setting says where the run's tags come from (tags live inside each run):

    "tags": "replicate"      the tags of the previous run, copied byte for byte (the default
                             when the key is absent; refused when no run can be replicated)
    "tags": {"new": {"faces": {"FIXED_END": [1], "OUTER": [3, 7]}, "edges": {"EDGE_A": [5]}}}
                             new tags given as entity numbers, the numbers that
                             `fea tag <project> --list` prints (the same description as the
                             coordinate route, tagging/pick.py); at least one tag; faces and
                             edges are both optional

A run made with new tags is created in ONE step: everything is validated first (including that
every entity number exists in the geometry), the run is built in a staging folder next to runs/
and renamed into place, so a failure leaves no run folder behind. It records tags_source "new". A load is {"target", "type": "force", "vector": [fx, fy, fz],
optional "offset": [dx, dy, dz]} or {"target", "type": "pressure", "magnitude"}.

G8.2.2.b, a LOAD HISTORY (all optional; a configuration without these keys writes the same file as
before, byte for byte): "curves" {"<name>": {"shape": ..., <its parameters>}} (a table curve by
"points" or by "csv", the path of a CSV file: read ONCE here, its points stored in run_config.py,
with one comment line naming the file and its sha256; a relative path is taken from the folder of
the configuration file, and refused for a configuration read from standard input), "history"
{"duration": D, "output_count": n, "response": "<TAG>" optional}, and "curve": "<name>" inside a
force or pressure entry, a constraint entry with "value" and "gravity". Every rule is
solving.history_options.history_problems'; the message of a written run carries the read-back of
the history (history_options.readback_lines). `fea run` does not solve a load history yet.
"""

from __future__ import annotations

import json
import math
import os
import pprint
import sys
import time
from pathlib import Path
from typing import Any

from core import names, pipeline_config, run_layout
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from tagging import run_record
from solving.validation_block_options import validation_block_problem
from solving import history_options
from solving.analysis_options import (
    AnalysisOptions,
    BUCKLING_CASE,
    BUCKLING_CASE_MAX_FACTORS,
    BUCKLING_CASE_MIN_FACTORS,
    BUCKLING_LOADS_SCALED,
    analysis_problems,
    buckling_case_problems,
    buckling_problems,
    case_analysis_problem,
    centrifugal_validation_problem,
    check_material_matches_analysis,
    is_buckling,
    is_modal,
    MODAL_CASE,
    MODAL_CASE_MIN_MODES,
    modal_case_problems,
    modal_problems,
    parse_analysis,
    read_back_settings,
    refuse_unsupported,
)
from solving import displacement_options
from solving import centrifugal_options
from solving import local_axes_options
from solving.gravity_options import (
    GRAVITY_VALIDATION_CASES, NO_LOADS_TEXT, STANDARD_GRAVITY_MM_S2, UNIT as GRAVITY_UNIT,
    gravity_validation_refusal, has_any_load, parse_gravity)

log = get_logger(__name__)

REQUIRED_KEYS = ("material", "constraints", "loads")
OPTIONAL_KEYS = ("analysis", "symmetry_plane", "validation", "tags", "gravity", "curves", "history", "centrifugal", "local_axes")

# The PHYSICAL values this validator fills in when a configuration leaves them out: the ONE table.
# Each row: (block key, value key, the value that is filled in, its unit). The value itself is
# never written here: it is the constant of the module that fills it in. With
# physical_defaults=False (`fea setup ... --no-physical-defaults`, the word the MCP tool setup_run
# always passes) a configuration that holds the block and leaves the value out is refused, and
# the check reads this table and nothing else (physical_default_problems). Not physical values,
# and so not here: "tags" absent (replicate), "analysis" absent (the default analysis settings),
# a force "offset" absent (no offset is written), a constraint "value" absent (a fixed support),
# a default of a load-curve parameter (G8.2.2.b: a curve shapes a factor of the load the analyst
# gives; its value 1, start 0 or peak_at 0.5 is no physical value).
PHYSICAL_DEFAULTS = (
    ("gravity", "g", STANDARD_GRAVITY_MM_S2, GRAVITY_UNIT),
)
NO_PHYSICAL_DEFAULTS_WORD = "--no-physical-defaults"
SYMMETRY_PLANES = ("XY", "YZ", "XZ")
VALIDATION_CASES = (
    "cantilever_end_load", "cantilever_udl", "nafems_le10", "cantilever_large_deflection",
    "bar_bilinear_plastic", "cantilever_plastic_increment", "bar_plastic_finite_strain",
    "cantilever_plastic_large_deflection",
    "hanging_bar_self_weight", "cantilever_self_weight",
    "bar_prescribed_displacement",
    "modal_cantilever",
    "buckling_euler_column",
)
"""The cases run.py can validate (kept in step with run.py's three validators tables, the static one,
MODAL_VALIDATORS and BUCKLING_VALIDATORS; a test asserts it). modal_cantilever (G5.1.2.g) is the one
case of a modal run (its set-up rule: solving.analysis_options.modal_case_problems);
buckling_euler_column (G5.2.2.j) the one case of a buckling run (its set-up rule:
solving.analysis_options.buckling_case_problems)."""

PLASTIC_LD_TOLERANCE_CONSTANTS = (
    "VALIDATION_PLASTIC_LD_DY_REL_TOL", "VALIDATION_PLASTIC_LD_DSIN_REL_TOL",
    "VALIDATION_PLASTIC_LD_R_PP_TOL", "VALIDATION_PLASTIC_LD_C4_REL_TOL",
)


def available_cases_text() -> str:
    """The 'available' list of the refusal message. cantilever_plastic_large_deflection is always
    marked with where its tolerances stand (it is tet-only, INCOMPLETE, rulebook 4.2). The mark says PROVISIONAL once all four constants are set, 'unset' while any is None (then the
    case can give no verdict; PREREG_2 amendment A10.2)."""
    unset = any(getattr(pipeline_config, name) is None for name in PLASTIC_LD_TOLERANCE_CONSTANTS)
    mark = " (tolerances " + ("unset" if unset else "PROVISIONAL") + ")"
    gravity_mark = " (needs GRAVITY and no loads)"
    displacement_mark = " (needs one prescribed displacement, states its own delta, no loads)"
    modal_mark = (f" (a modal run only: one face held in dof [1, 2, 3], at least {MODAL_CASE_MIN_MODES} "
                  f"modes, no frequency_range)")
    buckling_mark = (f" (a buckling run only: one end face held in dof [1, 2, 3], one force of 1000 N "
                     f"pressing the other end face along the beam, {BUCKLING_CASE_MIN_FACTORS} to "
                     f"{BUCKLING_CASE_MAX_FACTORS} factors)")
    return ", ".join(case + (mark if case == "cantilever_plastic_large_deflection"
                             else gravity_mark if case in GRAVITY_VALIDATION_CASES
                             else displacement_mark if case == displacement_options.BAR_VALIDATION_CASE
                             else modal_mark if case == MODAL_CASE
                             else buckling_mark if case == BUCKLING_CASE
                             else "")
                     for case in VALIDATION_CASES)

CONSTRAINT_KEYS = {"target", "dof", "value", "curve", "system"}   # "value": prescribed displacement in mm (L2.2)
FORCE_KEYS = {"target", "type", "vector", "offset", "curve"}
PRESSURE_KEYS = {"target", "type", "magnitude", "curve"}
# "curve" (G8.2.2.b): the name of a load curve of the load history (solving/history_options.py)
# "system" (G7.2.2.a): the name of a system of local axes (solving/local_axes_options.py). It is in no
# load table: on a force or a pressure it is refused in its own words (force_with_system,
# pressure_with_system), not as an unknown key.


class ConfigRefused(PipelineError):
    """The configuration file was refused; `problems` lists every reason."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        body = "\n".join(f"  {i}. {p}" for i, p in enumerate(problems, 1))
        super().__init__(
            f"The run configuration was REFUSED ({len(problems)} problem"
            f"{'s' if len(problems) != 1 else ''}); nothing was written:\n{body}"
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector3(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_is_number(v) for v in value)


def _check_constraints(constraints: Any, tags: dict[str, int] | None, problems: list[str],
                       modal: bool = False) -> None:
    """`modal`: True on a modal or a buckling run (G5.1.2.a, G5.2.2.a): the static sentence of an
    empty list gives way to the type's own rule (modal_problems, buckling_problems)."""
    if not isinstance(constraints, list):
        problems.append("constraints must be a list of {\"target\", \"dof\"} objects "
                        "(an entry may carry a \"value\", a prescribed displacement in mm).")
        return
    if not constraints and not modal:      # a modal or buckling run: its own rule says it
        problems.append("constraints is empty: at least one constrained region is required "
                        "(an unconstrained part is singular).")
    for i, entry in enumerate(constraints):
        label = f"constraints[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{label} must be an object with \"target\" and \"dof\".")
            continue
        missing = [k for k in ("target", "dof") if k not in entry]
        if missing:
            problems.append(f"{label}: missing {', '.join(repr(k) for k in missing)}.")
        extra = sorted(set(entry) - CONSTRAINT_KEYS)
        if extra:
            problems.append(f"{label}: unknown key(s) {', '.join(map(repr, extra))}; allowed: target, dof, value, "
                            f"curve, system.")
        target = entry.get("target")
        if "target" in entry:
            if not isinstance(target, str) or not target.strip():
                problems.append(f"{label}: \"target\" must be a non-empty tag name.")
            elif tags is not None and target.upper() not in tags:
                problems.append(f"{label}: tag {target.upper()!r} is not in the tag manifest "
                                f"(tags: {', '.join(sorted(tags)) or 'none'}).")
        if "dof" in entry:
            dof = entry["dof"]
            if (not isinstance(dof, list) or not dof
                    or not all(isinstance(d, int) and not isinstance(d, bool) for d in dof)):
                problems.append(f"{label}: \"dof\" must be a non-empty list of integers from 1 to 3.")
            elif any(d < 1 or d > 3 for d in dof):
                problems.append(f"{label}: \"dof\" {dof} has a value outside 1 (x), 2 (y), 3 (z).")
            elif sorted(dof) != list(range(min(dof), max(dof) + 1)):
                problems.append(f"{label}: \"dof\" {dof} is not contiguous; split it into separate "
                                f"constraint entries.")
        if "value" in entry:
            reason = displacement_options.value_problem(entry["value"])
            if reason:
                problems.append(f"{label}: {reason}")
    problems.extend(displacement_options.same_tag_overlap_problems(constraints))


def _check_loads(loads: Any, tags: dict[str, int] | None, problems: list[str],
                 gravity: Any = None, constraints: Any = None, modal: bool = False,
                 centrifugal: Any = None) -> None:
    """`modal`: True on a modal or a buckling run (G5.1.2.a, G5.2.2.a): the static no-load sentence
    (which counts gravity and a constraint "value") gives way to the type's own rule.
    `centrifugal` (G7.1.2.a): the parsed CENTRIFUGAL or None; it counts as a load as gravity does."""
    if not isinstance(loads, list):
        problems.append("loads must be a list of load objects.")
        return
    # ONE rule (L2.2-C2a2): has_any_load counts a face load, gravity, a centrifugal load (G7.1.2.a)
    # or a prescribed displacement (a constraint entry with "value"), so a displacement-driven run
    # may have an empty list here. A modal run takes no load at all (G5.1.2.a).
    if not modal and not has_any_load(loads, gravity, constraints, centrifugal=centrifugal):
        problems.append(f"{NO_LOADS_TEXT} (loads is empty: at least one load, gravity or a "
                        f"constraint with a \"value\" is required; with nothing driving it every "
                        f"displacement would be zero).")
    for i, entry in enumerate(loads):
        label = f"loads[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{label} must be an object.")
            continue
        if "type" not in entry:
            problems.append(f"{label}: missing 'type' (\"force\" or \"pressure\"); it is never defaulted.")
        kind = entry.get("type")
        if "type" in entry and kind not in ("force", "pressure"):
            problems.append(f"{label}: type {kind!r} is not supported; use \"force\" or \"pressure\".")
        if "target" not in entry:
            problems.append(f"{label}: missing 'target' (the face that carries the load).")
        else:
            target = entry["target"]
            if not isinstance(target, str) or not target.strip():
                problems.append(f"{label}: \"target\" must be a non-empty tag name.")
            elif tags is not None:
                if target.upper() not in tags:
                    problems.append(f"{label}: tag {target.upper()!r} is not in the tag manifest "
                                    f"(tags: {', '.join(sorted(tags)) or 'none'}).")
                elif tags[target.upper()] != 2:
                    problems.append(f"{label}: tag {target.upper()!r} is an edge; a load needs a "
                                    f"FACE (apply it to a small face instead).")
        if kind == "force":
            if "vector" not in entry:
                problems.append(f"{label}: missing 'vector' [fx, fy, fz] in newtons; it is never defaulted.")
            elif not _vector3(entry["vector"]):
                problems.append(f"{label}: 'vector' must be three finite numbers [fx, fy, fz].")
            elif all(v == 0 for v in entry["vector"]):
                problems.append(f"{label}: 'vector' is the zero vector.")
            if "offset" in entry and not _vector3(entry["offset"]):
                problems.append(f"{label}: 'offset' must be three finite numbers [dx, dy, dz] in mm.")
            extra = sorted(set(entry) - FORCE_KEYS - {local_axes_options.SYSTEM_KEY})
        elif kind == "pressure":
            if "magnitude" not in entry:
                problems.append(f"{label}: missing 'magnitude' in MPa (positive acts INTO the face); "
                                f"it is never defaulted.")
            elif not _is_number(entry["magnitude"]) or entry["magnitude"] == 0:
                problems.append(f"{label}: 'magnitude' must be a finite non-zero number (MPa).")
            extra = sorted(set(entry) - PRESSURE_KEYS - {local_axes_options.SYSTEM_KEY})
        else:
            extra = []
        if extra:
            problems.append(f"{label}: unknown key(s) {', '.join(map(repr, extra))} for a {kind} load "
                            f"(the pipeline would silently ignore them).")


def _check_tag_setting(config: dict[str, Any], problems: list[str]) -> tuple[str | None, dict | None]:
    """The "tags" setting of a configuration: ("replicate", None) when absent or "replicate",
    ("new", {"faces": {NAME: [numbers]}, "edges": {NAME: [numbers]}}) with normalised names for
    new tags, or (None, None) after adding the reasons to `problems`."""
    from tagging import fingerprint
    from meshing.physical_groups import BODY_GROUP_NAME

    if "tags" not in config:
        return "replicate", None
    value = config["tags"]
    form = ('"tags" must be "replicate" or {"new": {"faces": {"NAME": [entity numbers]}, '
            '"edges": {"NAME": [entity numbers]}}}.')
    if value == "replicate":
        return "replicate", None
    if not isinstance(value, dict) or set(value) != {"new"} or not isinstance(value["new"], dict):
        problems.append(f"tags: {form}")
        return None, None
    section = value["new"]
    unknown = sorted(set(section) - {"faces", "edges"})
    if unknown:
        problems.append(f"tags.new: unknown key(s) {', '.join(map(repr, unknown))}; allowed: "
                        f"faces, edges.")
        return None, None
    found = {"faces": {}, "edges": {}}
    seen: set[str] = set()
    count = 0
    bad = False
    for kind in ("faces", "edges"):
        group = section.get(kind, {})
        if not isinstance(group, dict):
            problems.append(f"tags.new.{kind}: must be an object {{\"NAME\": [entity numbers]}}.")
            bad = True
            continue
        for raw_name, numbers in group.items():
            label = f"tags.new.{kind}[{raw_name!r}]"
            count += 1
            try:
                name = fingerprint.normalise_name(str(raw_name))
            except PipelineError as exc:
                problems.append(f"{label}: {exc}")
                bad = True
                continue
            if name == BODY_GROUP_NAME:
                problems.append(f"{label}: the name {BODY_GROUP_NAME} is reserved for the whole body.")
                bad = True
            if name in seen:
                problems.append(f"{label}: the tag name {name!r} is given more than once (names are "
                                f"normalised to upper case; a name is wholly faces or wholly edges).")
                bad = True
            seen.add(name)
            if (not isinstance(numbers, list) or not numbers
                    or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 1
                               for n in numbers)):
                problems.append(f"{label}: must be a non-empty list of entity numbers (whole "
                                f"numbers from 1).")
                bad = True
            elif len(set(numbers)) != len(numbers):
                problems.append(f"{label}: lists the same entity number more than once.")
                bad = True
            else:
                found[kind][name] = list(numbers)
    if count == 0:
        problems.append("tags.new: at least one tag is required (a run without tags cannot hold "
                        "a constraint or a load).")
        bad = True
    return (None, None) if bad else ("new", found)


def _pick_arguments(new_tags: dict) -> tuple[list[str], list[str]]:
    """The new tags as the coordinate route takes them ("NAME=3,7"), for tagging.pick."""
    def arguments(group: dict) -> list[str]:
        return [f"{name}={','.join(str(n) for n in numbers)}" for name, numbers in group.items()]
    return arguments(new_tags["faces"]), arguments(new_tags["edges"])


def _replicable_tags(project_dir: Path, previous: str | None, problems: list[str]) -> dict[str, Any] | None:
    """The tags of the previous run's manifest (NAME -> entry: its dimension and its members' centroid,
    normal and area), or None after adding why not. G5.2.2.j: the whole entries, not only the
    dimensions, so the buckling case's face tests can read them (validate_config)."""
    from tagging import fingerprint

    if previous is None:
        problems.append(
            "Tags: this project has no earlier run whose tags could be replicated (a run needs "
            "both a run record and a tag manifest). Give the run its own tags with "
            "\"tags\": {\"new\": {\"faces\": {\"NAME\": [entity numbers]}}} (the numbers "
            "printed by fea tag <project> --list), or create the first run through the menu.")
        return None
    try:
        manifest_path = run_layout.require_manifest(run_layout.run_root(project_dir, previous))
        manifest = fingerprint.load_manifest(manifest_path)
        return {str(k).upper(): v for k, v in manifest["tags"].items()}
    except PipelineError as exc:
        problems.append(f"The tag manifest of run {previous!r} cannot be used: {exc}")
        return None


def physical_default_problems(config: Any) -> list[str]:
    """One sentence for every row of PHYSICAL_DEFAULTS whose block stands in `config` as an
    object that leaves the value out. Reads the table and nothing else; [] for a configuration
    that is not an object (validate_config says that itself)."""
    problems = []
    if not isinstance(config, dict):
        return problems
    for block, key, value, unit in PHYSICAL_DEFAULTS:
        section = config.get(block)
        if isinstance(section, dict) and key not in section:
            problems.append(
                f"{block}: \"{key}\" is missing. With {NO_PHYSICAL_DEFAULTS_WORD} a physical value "
                f"is never filled in (without that word {value!r} {unit} would be written): give "
                f"\"{key}\" in the configuration.")
    return problems


def validate_config(project_dir: Path, run_name: str, config: Any,
                    physical_defaults: bool = True, *,
                    run_tags: dict[str, Any] | None = None,
                    refused_curves: dict | None = None) -> list[str]:
    """Every problem with this configuration, as plain sentences (empty = valid).
    physical_defaults=False also refuses a configuration that leaves out a physical value this
    validator would fill in (the table PHYSICAL_DEFAULTS).
    run_tags (G5.2.3.c): the run's tags as a tag manifest holds them (NAME -> entry), from a caller
    that holds them already: the guided set-up of a new run, whose tags were replicated or picked
    before this check and which gives no "tags" setting. When given, the buckling case's face tests
    read them in place of the geometry found from the "tags" setting; nothing else reads them, and
    the rule is the same one (buckling_case_problems).
    refused_curves (G8.2.2.b): name -> (branch, message) of a CSV curve that write_run_from_config
    could not read (history_options.read_csv_curves); listed with the history's problems."""
    from tagging import config_patch, fingerprint

    problems: list[str] = []
    if not isinstance(config, dict):
        return ["The configuration must be a JSON object."]
    if not physical_defaults:
        problems.extend(physical_default_problems(config))

    # G5.1.2.a: whether the run is modal is read from the RAW value of "analysis", so the modal
    # rules hold also when another key of the block is refused.
    modal = is_modal(config.get("analysis"))
    # G5.2.2.a: likewise a buckling run; "loads" stays required for it (it needs a force or a pressure)
    buckling = is_buckling(config.get("analysis"))
    # "loads" is required unless gravity or (G7.1.2.a) a centrifugal load is given (a run needs a
    # face load or a body load), or the run is modal (a modal run takes no load).
    required = [k for k in REQUIRED_KEYS
                if not (k == "loads" and ("gravity" in config or "centrifugal" in config or modal))]
    missing = [k for k in required if k not in config]
    if missing:
        problems.append("Missing required field(s): " + ", ".join(missing) + ". "
                        "The material, the constraints and the loads are never defaulted.")
    unknown = sorted(set(config) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS))
    if unknown:
        problems.append("Unknown top-level key(s): " + ", ".join(unknown) + ". Allowed: "
                        + ", ".join(REQUIRED_KEYS + OPTIONAL_KEYS) + ".")

    # run name
    project_dir = Path(project_dir)
    existing = run_record.taken_run_names(project_dir)
    run_folder = run_layout.run_root(project_dir, run_name)
    if run_folder.exists() and not run_record.is_leftover_run_folder(run_folder):
        problems.append(f"Run {run_name!r} already exists; a run is never overwritten. Choose a new name.")
    else:
        reason = names.check_directory_name(run_name, existing)
        if reason:
            problems.append(f"Invalid run name {run_name!r}: {reason}.")

    # tags: replicate the previous run's, or new ones given in the configuration
    tags: dict[str, int] | None = None
    # G5.2.2.j (PLAN_AMENDMENT_A B1): the geometry of the run's tags for the buckling case's face tests:
    # the entries built here for new tags (kept, no longer thrown away), or the previous run's manifest
    # for "replicate"; None when neither could be had (the case is then refused, never passed unchecked).
    tag_geometry: dict[str, Any] | None = None
    mode, new_tags = _check_tag_setting(config, problems)
    if mode == "new":
        tags = {name: fingerprint.DIM_FACE for name in new_tags["faces"]}
        tags.update({name: fingerprint.DIM_EDGE for name in new_tags["edges"]})
        face_args, edge_args = _pick_arguments(new_tags)
        try:
            from tagging import pick
            entries, _ = pick.entries_for_project(project_dir, face_args, edge_args)
            tag_geometry = {str(name).upper(): entry for name, entry in entries.items()}
        except PipelineError as exc:
            problems.append(f"tags: the new tags cannot be recorded: {exc}")
    elif mode is None:
        pass        # the setting itself was refused; the problems say why
    else:
        previous = run_record.previous_run(
            project_dir, warn=lambda line: print(line, file=sys.stderr))
        tag_geometry = _replicable_tags(project_dir, previous, problems)
        if tag_geometry is not None:
            tags = {name: int(entry["dim"]) for name, entry in tag_geometry.items()}

    # material
    material = None
    if "material" in config:
        name = config["material"]
        if not isinstance(name, str) or not name:
            problems.append("material must be a non-empty string naming a library material.")
        else:
            try:
                material = material_loader.load_material(name)
            except PipelineError as exc:
                problems.append(f"material {name!r}: {exc}")

    if "constraints" in config:
        _check_constraints(config["constraints"], tags, problems, modal=modal or buckling)

    # gravity (L1.2): parsed with the pipeline's own parser; None when absent or refused
    gravity = None
    if "gravity" in config:
        try:
            gravity = parse_gravity(config["gravity"])
        except PipelineError as exc:
            problems.append(f"gravity: {exc}")
        if gravity is None and config["gravity"] is None:
            problems.append("gravity is null: give {\"direction\": [dx, dy, dz]} or remove the key.")
    if gravity is not None and material is not None:
        try:
            material_loader.require_density(material)
        except PipelineError as exc:
            problems.append(str(exc))
    # G7.1.2.a: the centrifugal load, every problem of its block by the ONE rule module
    # (solving.centrifugal_options); None when absent or refused. It needs the material's density.
    centrifugal = None
    if "centrifugal" in config:
        if config["centrifugal"] is None:
            problems.append('centrifugal is null: give {"speed": S, "unit": "rpm", "axis_point": [x, y, z], '
                            '"axis_direction": [a, b, c]} or remove the key.')
        else:
            block_problems = centrifugal_options.centrifugal_problems(config["centrifugal"])
            problems.extend(f"centrifugal: {message}" for _, message in block_problems)
            if not block_problems:
                centrifugal = centrifugal_options.parse_centrifugal(config["centrifugal"])
    if centrifugal is not None and material is not None:
        try:
            centrifugal_options.require_material_density(material)
        except PipelineError as exc:
            problems.append(str(exc))
    # G7.1.2.b: the load is PRESENT for the combination rules when the key is given and not null, also
    # when its block is refused (the pre-solve checks read the raw CENTRIFUGAL the same way)
    centrifugal_present = config.get("centrifugal") is not None
    # G7.2.2.a: local axes, every problem by the ONE rule module (solving.local_axes_options): the block,
    # the "system" of each entry, the tag rules and what a run with local axes may not stand with (the
    # same rule and texts as the pre-solve ids LOCAL_AXES_*). Nothing for a configuration without the
    # key and without any "system".
    if "local_axes" in config and config["local_axes"] is None:
        problems.append('local_axes is null: give {"NAME": {"type": "rectangular", "x_direction": [x, y, z], '
                        '"xy_direction": [x, y, z]}} or remove the key.')
    problems.extend(f"local_axes: {message}" for _, message in local_axes_options.local_axes_problems(
        config.get("local_axes"), constraints=config.get("constraints"), loads=config.get("loads"),
        analysis=config.get("analysis"), validation=config.get("validation"),
        centrifugal=config.get("centrifugal"), curves=config.get("curves"), history=config.get("history")))
    if "loads" in config:
        _check_loads(config["loads"], tags, problems, gravity, config.get("constraints"),
                     modal=modal or buckling, centrifugal=centrifugal)

    # symmetry plane
    symmetry_plane = None
    if "symmetry_plane" in config and config["symmetry_plane"] is not None:
        raw = config["symmetry_plane"]
        if not isinstance(raw, str) or raw.upper() not in SYMMETRY_PLANES:
            problems.append(f"symmetry_plane {raw!r} is not valid; it must be exactly one of "
                            f"{', '.join(SYMMETRY_PLANES)} (a misspelling would fail only AFTER "
                            f"the solve).")
        else:
            symmetry_plane = raw.upper()

    # analysis, with the pipeline's own pairing and scope rules
    options = None
    analysis_unparsable = False
    if "analysis" in config and config["analysis"] is not None:
        # every problem of the block (G5.1.2.a: the list form; a block without the new keys gives
        # the one problem parse_analysis raises, as before)
        block_problems = analysis_problems(config["analysis"])
        if block_problems:
            analysis_unparsable = True
            problems.extend(f"analysis: {message}" for _, message in block_problems)
        else:
            options = parse_analysis(config["analysis"])
    if modal or buckling:
        # G5.1.2.a, G5.2.2.a: the material rule of a modal or buckling run takes the place of the two
        # below (they would tell the user to switch plasticity on)
        pass
    elif options is not None and material is not None:
        try:
            check_material_matches_analysis(options, config["material"], material_loader.has_plasticity(material))
        except PipelineError as exc:
            problems.append(str(exc))
    elif options is None and material is not None and material_loader.has_plasticity(material):
        problems.append(f"Material {config['material']!r} has a plasticity curve, so \"analysis\" must "
                        f"switch plasticity on ({{\"plasticity\": true}}); a plastic material is never "
                        f"solved as elastic.")
    loads_ok = isinstance(config.get("loads"), list) and all(isinstance(e, dict) for e in config["loads"])
    if (gravity is not None or centrifugal_present or modal) and "loads" not in config:
        loads_ok = True          # gravity-only, centrifugal-only or modal: the load list is simply empty
    loads_list = config.get("loads") or []
    # A valued constraint (prescribed displacement) must always reach the check (L2.2-C2a2):
    # it is refused with nlgeom, plasticity, gravity, any load or a symmetry plane.
    constraints_list = config.get("constraints")
    valued = displacement_options.has_valued_entry(constraints_list)
    if buckling:
        # G5.2.2.a: of these rules only an eccentric force beside a pressure is left for a buckling
        # run (gravity, a prescribed displacement, nlgeom and plasticity are refused below, in
        # buckling words), as in the pre-solve check list
        if loads_ok:
            try:
                refuse_unsupported(options if options is not None else AnalysisOptions(),
                                   loads_list, symmetry_plane, None, None)
            except PipelineError as exc:
                problems.append(str(exc))
    elif loads_ok and (options is not None or gravity is not None or valued or centrifugal_present):
        # G7.1.2.b: a centrifugal load reaches the rule with or without an "analysis" key; on a modal
        # run it is not handed on (modal_with_centrifugal below refuses it in modal words)
        try:
            refuse_unsupported(options if options is not None else AnalysisOptions(),
                               loads_list, symmetry_plane, gravity, constraints_list,
                               centrifugal_present=centrifugal_present and not modal)
        except PipelineError as exc:
            problems.append(str(exc))

    # G5.1.2.a: a modal run against the rest of its configuration, every rule that applies
    if modal:
        problems.extend(message for _, message in modal_problems(
            constraints=config.get("constraints"),
            loads=config.get("loads") if isinstance(config.get("loads"), list) else [],
            symmetry_plane=config.get("symmetry_plane"),
            gravity_present=config.get("gravity") is not None,
            validation=config.get("validation"),
            material_name=config.get("material"),
            has_density=None if material is None else material_loader.DENSITY_KEY in material,
            is_plastic=None if material is None else material_loader.has_plasticity(material),
            centrifugal_present=centrifugal_present))
    # G5.2.2.a: a buckling run against the rest of its configuration, every rule that applies
    if buckling:
        problems.extend(message for _, message in buckling_problems(
            constraints=config.get("constraints"),
            loads=config.get("loads"),
            symmetry_plane=config.get("symmetry_plane"),
            gravity_present=config.get("gravity") is not None,
            validation=config.get("validation"),
            material_name=config.get("material"),
            is_plastic=None if material is None else material_loader.has_plasticity(material),
            centrifugal_present=centrifugal_present))
    # G5.1.2.g: the modal validation case against the run (a static run too), the same rule and text
    # as the pre-solve checks MODAL_CASE_* (the face test with the tag dimensions known here); not on
    # a buckling run (G5.2.2.a: buckling_with_validation says it)
    if not buckling:
        problems.extend(message for _, message in modal_case_problems(
            config.get("validation"), analysis_spec=config.get("analysis"),
            constraints=config.get("constraints"), tag_dims=tags))
    # G5.2.2.j: the buckling validation case against the run (a static run too), the same rule and text
    # as the pre-solve checks BUCKLING_CASE_* (the face tests on the geometry of the tags known here);
    # not on a modal run (modal_with_validation says it)
    if not modal:
        if run_tags is not None:
            tag_geometry = {str(name).upper(): entry for name, entry in run_tags.items()}
        problems.extend(message for _, message in buckling_case_problems(
            config.get("validation"), analysis_spec=config.get("analysis"),
            constraints=config.get("constraints"), loads=config.get("loads"), geometry=tag_geometry))

    # validation (only when asked for)
    if "validation" in config and config["validation"] is not None:
        validation = config["validation"]
        if not isinstance(validation, dict):
            problems.append("validation must be an object with at least a \"case\".")
        else:
            case = str(validation.get("case", "")).lower()
            if case not in VALIDATION_CASES:
                problems.append(f"validation case {validation.get('case')!r} is not implemented; "
                                f"available: {available_cases_text()}.")
            else:
                # GRAVITY and VALIDATION pair as in run.py (one shared rule, solving.gravity_options)
                pairing = gravity_validation_refusal(
                    validation, gravity, loads_list if loads_ok else [], gravity_key_present="gravity" in config)
                bar_refusal = displacement_options.bar_validation_refusal(
                    validation, config.get("constraints"))
                if pairing:
                    problems.append(pairing)
                elif bar_refusal:
                    problems.append(bar_refusal)
                elif loads_ok:
                    mismatch = config_patch.check_validation_matches_loads(loads_list, validation)
                    if mismatch:
                        problems.append(mismatch)
        # A case that is only meaningful with an ANALYSIS setting on: a separate rule, NOT part of the
        # chain above (it must not be masked by, nor mask, a pairing, bar or load problem). An absent
        # analysis is the default AnalysisOptions() (setting missing); an analysis that failed to
        # parse is skipped so the user sees only the parse problem. The same rule and text as the
        # pre-solve check VALIDATION_CASE_NEEDS_ANALYSIS (solving.analysis_options).
        # Not on a buckling run (G5.2.2.a): the setting it would ask for is refused there, and
        # buckling_with_validation refuses the block.
        if isinstance(validation, dict) and not analysis_unparsable and not buckling:
            needs = case_analysis_problem(
                validation.get("case", ""), options if options is not None else AnalysisOptions())
            if needs:
                problems.append(needs)
        # The keys and values of a nafems_le10 / cantilever_plastic_increment block (solving.
        # validation_block_options, the same rule and text as the pre-solve check
        # VALIDATION_BLOCK_INVALID). Separate again: independent of the loads, analysis and pairing.
        block = validation_block_problem(validation)
        if block:
            problems.append(block)
    # G7.1.2.b: a centrifugal load takes no validation case, a gravity case neither (none judges a
    # spinning body): the same rule and text as the pre-solve check CENTRIFUGAL_WITH_VALIDATION_CASE.
    # Not on a modal or a buckling run (modal_/buckling_with_centrifugal refuse the load there).
    if centrifugal_present and not modal and not buckling:
        found = centrifugal_validation_problem(config.get("validation"))
        if found is not None:
            problems.append(found[1])

    # G8.2.2.b: the load history ("curves", "history" and the "curve" a load names): every problem
    # of the ONE rule module, solving.history_options, after all the others; none at all for a
    # configuration without these keys. The response place is held against the tags known here.
    # G7.1.2.b: with the "centrifugal" given (with_centrifugal, last).
    problems.extend(message for _, message in history_options.history_problems(
        curves=config.get("curves"), history=config.get("history"), loads=config.get("loads"),
        constraints=config.get("constraints"), gravity=config.get("gravity"),
        analysis=config.get("analysis"), validation=config.get("validation"),
        symmetry_plane=config.get("symmetry_plane"),
        tag_names=None if tags is None else list(tags), refused_curves=refused_curves,
        centrifugal=config.get("centrifugal")))
    return problems


def _plain(value: Any) -> Any:
    """`value` with every tuple made a list (as run_config.py is read back), dicts copied."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _normalised(config: dict[str, Any]) -> dict[str, Any]:
    """The values render_config writes and the read-back compares: the constraints and loads (each
    with its "curve" when it names one, G8.2.2.b), the curves as written (None when absent) and the
    history with its keys in HISTORY_KEYS order and the response place in upper case (None when
    absent). G7.2.2.a: a constraint entry keeps its "system" (the name in upper case), and
    "local_axes" is the parsed LOCAL_AXES (None when absent)."""
    constraints = []
    for e in config["constraints"]:
        entry = {"target": str(e["target"]).upper(), "dof": [int(d) for d in e["dof"]]}
        if "value" in e:            # prescribed displacement (L2.2): never dropped
            entry["value"] = float(e["value"])
        if history_options.CURVE_KEY in e:      # G8.2.2.b: never dropped
            entry[history_options.CURVE_KEY] = e[history_options.CURVE_KEY]
        if local_axes_options.SYSTEM_KEY in e:  # G7.2.2.a: never dropped
            entry[local_axes_options.SYSTEM_KEY] = local_axes_options.name_of(e[local_axes_options.SYSTEM_KEY])
        constraints.append(entry)
    loads = []
    for e in config.get("loads") or []:      # absent or [] only with gravity (validated)
        if e["type"] == "force":
            entry = {"target": str(e["target"]).upper(), "type": "force",
                     "vector": [float(v) for v in e["vector"]]}
            offset = e.get("offset")
            if offset is not None and any(float(v) != 0.0 for v in offset):
                entry["offset"] = [float(v) for v in offset]
        else:
            entry = {"target": str(e["target"]).upper(), "type": "pressure",
                     "magnitude": float(e["magnitude"])}
        if history_options.CURVE_KEY in e:      # G8.2.2.b: never dropped
            entry[history_options.CURVE_KEY] = e[history_options.CURVE_KEY]
        loads.append(entry)
    history = config.get("history")
    if history is not None:
        history = {key: history[key] for key in history_options.HISTORY_KEYS if key in history}
        if "response" in history:
            history["response"] = history["response"].strip().upper()
    curves = config.get("curves")
    centrifugal = config.get("centrifugal")
    return {"constraints": constraints, "loads": loads,
            "curves": None if curves is None else _plain(curves), "history": history,
            "centrifugal": None if centrifugal is None else centrifugal_options.parse_centrifugal(centrifugal),
            "local_axes": local_axes_options.parse_local_axes(config.get("local_axes"))}


def validation_block_source(validation: dict[str, Any]) -> str:
    """The VALIDATION assignment as run_config.py source text. The ONE place this text is made: the
    headless writer (render_from_config) and the guided setup's known-answer step both call it, so
    the two routes write the same bytes for the same block."""
    return "VALIDATION = " + pprint.pformat(validation, sort_dicts=False) + "\n"


def render_from_config(project_dir: Path, run_name: str, config: dict[str, Any],
                       csv_sources: dict | None = None) -> str:
    """The run_config.py text for a VALID configuration (call validate_config first). csv_sources
    (G8.2.2.b): curve name -> (absolute path, sha256) of a curve whose points were read from a CSV
    file (history_options.read_csv_curves); one comment line above CURVES names each."""
    from tagging.setup_run import render_config

    norm = _normalised(config)
    validation_source = None
    if config.get("validation"):
        validation_source = validation_block_source(config["validation"])
    symmetry = config.get("symmetry_plane")
    return render_config(
        material=config["material"], constraints=norm["constraints"], loads=norm["loads"],
        project=Path(project_dir).name, run_name=run_name,
        symmetry_plane=symmetry.upper() if symmetry else None,
        analysis=config.get("analysis"), validation_source=validation_source,
        gravity=config.get("gravity"), curves=norm["curves"], history=norm["history"],
        csv_sources=csv_sources, centrifugal=norm["centrifugal"], local_axes=norm["local_axes"],
    )


def write_run_from_config(project_dir: Path, run_name: str, config: Any,
                          physical_defaults: bool = True, notes: list | None = None, *,
                          config_dir: Path | None = None) -> Path:
    """Validate, then write projects/<p>/runs/<run>/run_config.py.

    physical_defaults  False = `--no-physical-defaults`: see validate_config.
    notes              None (the terminal without --json): the lines about a created project file
                       and a removed leftover folder are printed, as before. A list (`--json`):
                       NOTHING is printed to stdout here; each such line, and the removal of a
                       staging folder left by an interrupted attempt, is appended to the list as
                       one text.
    config_dir         G8.2.2.b: the folder of the configuration file, from which a relative
                       "csv" path of a curve is taken; None (standard input, or a configuration
                       handed in as an object) refuses a relative path. Each CSV file is read ONCE,
                       here, before the validator (history_options.read_csv_curves).

    Raises:
        ConfigRefused: with EVERY problem listed, and nothing written.
    """
    from tagging import copy_run

    def say(line: str) -> None:
        if notes is None:
            print(line)
        else:
            notes.append(line.strip())

    project_dir = Path(project_dir)
    csv_sources: dict = {}
    refused_curves: dict = {}
    if isinstance(config, dict) and "curves" in config:
        curves, csv_sources, refused_curves = history_options.read_csv_curves(config["curves"], config_dir)
        config = {**config, "curves": curves}
    problems = validate_config(project_dir, run_name, config, physical_defaults=physical_defaults,
                               refused_curves=refused_curves)
    if problems:
        raise ConfigRefused(problems)
    # The call of a configuration that read no CSV file is the call it has always been.
    text = (render_from_config(project_dir, run_name, config, csv_sources=csv_sources) if csv_sources
            else render_from_config(project_dir, run_name, config))

    # Read the rendered text back (parsed, never executed) and compare, so a
    # rendering fault can never reach a solve. G8.2.2.b: the curves, the history and the "curve"
    # of every entry and of GRAVITY are compared too, so a writer that drops one fails here.
    # G7.1.2.a: so is the CENTRIFUGAL block (parsed on both sides: speed, unit, point, direction).
    # G7.2.2.a: so are LOCAL_AXES (parsed on both sides) and the "system" of every entry.
    snapshot = copy_run.read_snapshot_from_text(text)
    norm = _normalised(config)
    if (snapshot.material != config["material"] or snapshot.constraints != norm["constraints"]
            or snapshot.loads != norm["loads"]
            or parse_gravity(snapshot.gravity) != parse_gravity(config.get("gravity"))
            or snapshot.curves != norm["curves"] or snapshot.history != norm["history"]
            or not _analysis_reads_back(snapshot.analysis, config.get("analysis"))
            or not _centrifugal_reads_back(snapshot.centrifugal, norm["centrifugal"])
            or not _local_axes_read_back(snapshot.local_axes, norm["local_axes"])):
        raise PipelineError("Internal check failed: the rendered run_config.py does not read back "
                            "as the given configuration. Nothing was written.")
    # The menu lists a project only if it has project_config.py (and needs runs/):
    # create what is missing, exactly as the menu's "Create a new project" would.
    from core import project_files
    for created in project_files.ensure_project_files(project_dir):
        log.info("Created %s in %s (the menu needs it to list the project)", created, project_dir.name)
        say(f"  Created {created} in {project_dir.name} (needed for ./fea list and the menu).")
    mode, new_tags = _check_tag_setting(config, [])
    entries = geometry_file = previous = None
    if mode == "new":
        from tagging import pick
        entries, geometry_file = pick.entries_for_project(project_dir, *_pick_arguments(new_tags))
    else:
        previous = run_record.previous_run(project_dir)
    return _create_run(project_dir, run_name, text, previous, entries, geometry_file,
                       say=say, notes=notes)


def _analysis_reads_back(written: Any, sent: Any) -> bool:
    """G5.1.2.a: the ANALYSIS read back from the rendered text gives the same PARSED settings as the
    sent one (analysis_options.read_back_settings: type, modes, frequency range, nlgeom, plasticity,
    strain, and max_increments only with nlgeom or plasticity on). Raw objects are not compared:
    the writer has always left out {}, {"nlgeom": false}, {"strain": false}, {"max_increments": N}
    and {"type": "static"}. A written block that does not parse does not read back."""
    try:
        return read_back_settings(parse_analysis(written)) == read_back_settings(parse_analysis(sent))
    except PipelineError:
        return False


def _centrifugal_reads_back(written: Any, sent: Any) -> bool:
    """G7.1.2.a: the CENTRIFUGAL read back from the rendered text (the raw value) parses to the sent
    one (`sent`: the parsed block, or None): the speed, the unit, the axis point and the axis
    direction equal. A written block that is absent, extra or does not parse does not read back."""
    try:
        return centrifugal_options.parse_centrifugal(written) == sent
    except PipelineError:
        return False


def _local_axes_read_back(written: Any, sent: Any) -> bool:
    """G7.2.2.a: the LOCAL_AXES read back from the rendered text (the raw value) parses to the sent one
    (`sent`: the parsed block, or None): every system's name, type and vectors equal, in the same
    order. A written block that is absent, extra or does not parse does not read back."""
    try:
        return local_axes_options.parse_local_axes(written) == sent
    except PipelineError:
        return False


def written_message(path: Path) -> str:
    """The message of a written run (the terminal line and the JSON "message" of `fea setup
    --config`): "Written: <path>", and for a buckling run (G5.2.2.a) a second line with
    analysis_options.BUCKLING_LOADS_SCALED. The ANALYSIS is read from the written file as text
    (parsed, never executed), as the read-back reads it. G8.2.2.b: for a run with a load history
    (CURVES or HISTORY) the lines of history_options.readback_lines follow, from the CURVES,
    HISTORY, LOADS, CONSTRAINTS and GRAVITY of the written file read the same way. G7.1.2.a: for a
    run with a centrifugal load the lines of centrifugal_options.readback_lines follow last, from
    the CENTRIFUGAL and MATERIAL of the written file read the same way (the density from the
    material's library file). G7.2.2.a: for a run with LOCAL_AXES the lines of
    local_axes_options.readback_lines follow last, from the LOCAL_AXES and CONSTRAINTS of the
    written file read the same way."""
    from tagging import copy_run

    message = f"Written: {path}"
    snapshot = copy_run.read_snapshot_from_text(Path(path).read_text(encoding="utf-8"))
    analysis = snapshot.analysis
    if is_buckling(analysis):
        message += "\n" + BUCKLING_LOADS_SCALED
    if history_options.has_history(snapshot.curves, snapshot.history):
        found = history_options.readback(curves=snapshot.curves, history=snapshot.history,
                                         loads=snapshot.loads, constraints=snapshot.constraints,
                                         gravity=snapshot.gravity)
        message += "\n" + "\n".join(history_options.readback_lines(found))
    if snapshot.centrifugal is not None:
        options = centrifugal_options.parse_centrifugal(snapshot.centrifugal)
        density = centrifugal_options.require_material_density(
            material_loader.load_material(snapshot.material))
        message += "\n" + "\n".join(centrifugal_options.readback_lines(options, snapshot.material, density))
    if snapshot.local_axes is not None:
        systems = local_axes_options.parse_local_axes(snapshot.local_axes)
        message += "\n" + "\n".join(local_axes_options.readback_lines(systems, snapshot.constraints))
    return message


_RENAME_ATTEMPTS = 5            # Windows only: one try plus four retries
_RENAME_PAUSE_SECONDS = 0.25    # Windows only: pause between tries


def _rename_into_place(staging: Path, run_dir: Path, sleep=None) -> None:
    """
    staging.rename(run_dir). Everywhere but Windows this is exactly one call, with any error
    unchanged. On Windows only a PermissionError is retried a few times with a short pause;
    when it still fails the original error text is kept and a plain hint line is added.
    """
    # WINDOWS-UNTESTED [W-043]: on Windows an antivirus scanner or the search indexer may hold a handle on the freshly written staging folder for a moment, making Path.rename raise PermissionError [WinError 5] that clears within a second or so (inferred, not run); a short retry is assumed to ride this out | RISK: MEDIUM | VERIFY: on a real Windows machine with antivirus active, create a run (new tags and replicated tags) and copy a run, and confirm the run folder appears, no .creating_* folder is left, and a run folder held open by another program gives the plain hint line after the retries
    if sys.platform != "win32":
        staging.rename(run_dir)
        return
    pause = sleep or time.sleep
    for attempt in range(1, _RENAME_ATTEMPTS + 1):
        try:
            staging.rename(run_dir)
            return
        except PermissionError as error:
            if attempt == _RENAME_ATTEMPTS:
                raise PermissionError(
                    f"{error}\n  Another program may hold the new folder {run_dir} "
                    f"(antivirus, indexer, a file window); close it and try again."
                ) from error
            pause(_RENAME_PAUSE_SECONDS)


def _create_run(project_dir: Path, run_name: str, text: str, previous: str | None,
                entries: dict | None, geometry_file: str | None, say=print,
                notes: list | None = None) -> Path:
    """Create a validated run in one step. The run is built complete (manifest, record,
    run_config.py) in a staging folder inside the project folder, outside runs/, and renamed into
    place as the last step: nothing is ever listed as a run before it is whole, and any failure
    removes the staging folder and leaves no run folder. A leftover folder of the same name (only
    a setup folder, or nothing) is removed immediately before the rename. `previous` is the run
    whose tags are replicated; `entries` (with the STEP file name) are new tags. `say` takes the
    line about a removed leftover folder (print at the terminal); with a `notes` list the removal
    of a stale staging folder is named there too (the terminal without --json prints no line for
    it, as before)."""
    from core.fs_safety import remove_tree
    from tagging import fingerprint

    runs_dir = run_layout.runs_dir(project_dir)
    staging = project_dir / f".creating_{run_name}"
    if staging.exists() or staging.is_symlink():
        remove_tree(staging, allowed_root=project_dir)      # left by an interrupted earlier attempt
        if notes is not None:
            notes.append(f"Removed the staging folder {staging.name} that an interrupted earlier "
                         f"attempt had left in the project folder.")
    staging.mkdir()
    try:
        if entries is None:
            run_record.replicate_manifest(run_layout.run_root(project_dir, previous), staging)
            source = previous
        else:
            fingerprint.save_manifest(run_layout.manifest_file(staging), entries,
                                      geometry_file=geometry_file)
            source = run_record.TAGS_NEW
        run_record.write_record(staging, run_record.KIND_NORMAL, tags_source=source,
                                runs_dir=runs_dir)
        # WINDOWS-UNTESTED [W-044]: writing the bytes of text.encode("utf-8") keeps every "\n" as "\n" (as setup_run.py does), where write_text() would translate it to "\r\n" on Windows (inferred from the documented text-mode behaviour, not run) | RISK: LOW | VERIFY: on a real Windows machine create a run from a config and copy a run (terminal and menu), then check run_config.py has no "\r" byte, and that `fea edit-run` on it removes the ANALYSIS trailer and leaves LF endings
        run_layout.config_file(staging).write_bytes(text.encode("utf-8"))
        run_record.remove_leftover_run_folder(project_dir, run_name, say=say)
        run_dir = run_layout.run_root(project_dir, run_name)
        if run_dir.exists() or run_dir.is_symlink():
            raise PipelineError(f"Run {run_name!r} already exists; a run is never overwritten.")
        # WINDOWS-UNTESTED [W-043]: on Windows an antivirus scanner or the search indexer may hold a handle on the freshly written staging folder for a moment, making Path.rename raise PermissionError [WinError 5] that clears within a second or so (inferred, not run); a short retry is assumed to ride this out | RISK: MEDIUM | VERIFY: on a real Windows machine with antivirus active, create a run (new tags and replicated tags) and copy a run, and confirm the run folder appears, no .creating_* folder is left, and a run folder held open by another program gives the plain hint line after the retries
        _rename_into_place(staging, run_dir)
    except BaseException:
        remove_tree(staging, allowed_root=project_dir, best_effort=True)
        raise
    return run_layout.config_file(run_dir)


STDIN_WORD = "-"       # `--config -`: the JSON text is read from standard input


# Status word -> exit code of `fea setup <project> <run> --config FILE|- --json`. The codes are
# the ones the command has without --json (0 written; 1 a PipelineError, ConfigRefused among
# them; 2 an argparse fault; 3 a resource stop).
SETUP_EXIT_CODES = {"written": 0, "refused": 1, "resource_stop": 3, "error": 1, "usage_error": 2}


def json_body(status: str, message, project=None, run=None, run_config=None, problems=None,
              notes=None) -> dict:
    """The ONE body of `fea setup ... --config FILE|- --json`, built in one place.

        command     "setup"
        status      "written"        the run was written (exit 0)
                    "refused"        the validator refused the configuration (ConfigRefused,
                                     exit 1): nothing was written; `problems` holds EVERY reason
                    "resource_stop"  a resource limit stopped the command (exit 3)
                    "error"          another PipelineError, or a failure nobody foresaw (exit 1)
                    "usage_error"    the command line was not accepted (exit 2)
        exit_code   the process's exit code: SETUP_EXIT_CODES[status]
        project     the name of the project folder (null when the command line was not read)
        run         the run name as given (null when none was read)
        run_config  the path of the written run_config.py; null unless status is "written"
        problems    every problem of a refused configuration, one text each; [] otherwise
        notes       one text for each thing the command did beside writing the run: a project
                    file it created, a leftover folder of the run name it removed, a staging
                    folder of an interrupted attempt it removed; [] when there was none
        message     one text for a person
    """
    return {"command": "setup", "status": status, "exit_code": SETUP_EXIT_CODES[status],
            "project": project, "run": run, "run_config": run_config,
            "problems": list(problems or []), "notes": list(notes or []),
            "message": str(message)}


def json_error_body(message) -> dict:
    """The status-error body (core.json_stdout.run_process asks for one)."""
    return json_body("error", message)


def json_text(body: dict) -> str:
    """The body as strict JSON text in ASCII, with a closing line break."""
    return json.dumps(body, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def read_config_text(text: str, source: str) -> Any:
    """The configuration read from a JSON text, or ConfigRefused naming `source`."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ConfigRefused([f"The configuration {source} is not valid JSON: {exc}"])


def write_run_from_config_file(project_dir: Path, run_name: str, config_path: Path,
                               physical_defaults: bool = True, notes: list | None = None,
                               stdin=None) -> Path:
    """As write_run_from_config, reading the JSON from a file, or from standard input when the
    path is the one word "-" (`stdin`: the text stream to read, default sys.stdin). Nothing is
    written before the validator has passed, on either route."""
    config_path = Path(config_path)
    if str(config_path) == STDIN_WORD:
        stream = sys.stdin if stdin is None else stdin
        try:
            text = stream.read()
        except (OSError, ValueError) as exc:
            raise ConfigRefused([f"The configuration could not be read from standard input: {exc}"])
        if not text.strip():
            raise ConfigRefused(["The configuration on standard input is empty: `--config -` reads "
                                 "the JSON text from standard input."])
        config = read_config_text(text, "on standard input")
        return write_run_from_config(project_dir, run_name, config,
                                     physical_defaults=physical_defaults, notes=notes)
    if not config_path.is_file():
        raise ConfigRefused([f"The configuration file {config_path} does not exist."])
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigRefused([f"The configuration file {config_path} is not valid JSON: {exc}"])
    return write_run_from_config(project_dir, run_name, config,
                                 physical_defaults=physical_defaults, notes=notes,
                                 config_dir=Path(os.path.abspath(config_path)).parent)
