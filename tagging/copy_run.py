"""
Copy an existing run's configuration (and, optionally, its mesh) into a new
run, with an on-the-spot edit loop - the menu-driven alternative to copying
a run folder by hand in Finder, which drags along results/ and any other
run's leftover jobname files (the stray-file problem viewing/vtu_export.py's
jobname-aware find_vtu() already has to work around).

WHITELIST, NOT A DIRECTORY COPY
--------------------------------
Exactly four possible source files are ever copied, named explicitly, never
discovered by globbing the source folder:
    run_config.py                           - always
    mesh/mesh.msh, mesh/mesh.mesh_inputs.json,
    mesh/mesh_state.json                    - only when keeping the mesh

Nothing else is ever copied, regardless of what sits in the source run's
folder - not results/ (raw/ included), not report/ (report_*.html, report_data_*.json, render_*.png),
not studies/, not pipeline_*.log, view_settings.json, run_log.txt, __pycache__/, or any file
this module has never heard of. The source run is never written to.
"""

from __future__ import annotations

import ast
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core import run_layout
from core.fs_safety import remove_tree
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from core.names import ask_valid_name, check_directory_name
from solving import analysis_options, centrifugal_options, gravity_options
from tagging import config_patch
from tagging import run_record

log = get_logger(__name__)

# The exact, complete whitelist of a run's own mesh files is run_layout.mesh_files() - see
# P3a of the task that introduced this module: neither file's own content
# names the run, the run folder path, or the jobname, so a byte-for-byte
# copy of all three is accepted by run.py's mesh precondition unconditionally.


def has_built_mesh(project_dir: Path, run_name: str) -> bool:
    run_dir = run_layout.run_root(project_dir, run_name)
    return all(path.is_file() for path in run_layout.mesh_files(run_dir))


@dataclass
class CopyResult:
    ok: bool
    new_run_dir: Path | None = None
    reason: str | None = None
    # True when the copy BROKE OFF after the new folder was made (the folder is then removed as
    # far as that works); False for a refusal made before anything was created.
    broke_off: bool = False


def copy_run_files(project_dir: Path, source_run: str, new_run: str,
                   keep_mesh: bool) -> CopyResult:
    """
    Create the new run folder and copy exactly the whitelisted files into
    it - run_config.py and the source run's tag manifest (byte-identical) always, the
    three mesh files only if keep_mesh and the source actually has a built mesh (all
    three files present). The new run gets a run record of kind "copy".

    The new run folder is created fresh (must not already exist - callers
    are expected to have validated the name first via ask_valid_name/
    check_directory_name). If anything fails partway through, the new
    folder (and only the new folder) is removed via fs_safety.remove_tree,
    and a CopyResult(ok=False, reason=...) is returned - the source run is
    never touched by this function in any way.
    """
    project_dir = Path(project_dir)
    src_dir = run_layout.run_root(project_dir, source_run)
    dst_dir = run_layout.run_root(project_dir, new_run)
    runs_dir = run_layout.runs_dir(project_dir)

    if run_layout.is_old_layout(src_dir):
        return CopyResult(False, reason=run_layout.old_layout_message(src_dir))
    if not run_layout.config_file(src_dir).is_file():
        return CopyResult(False, reason=f"Source run '{source_run}' has no run_config.py.")
    if dst_dir.exists():
        return CopyResult(False, reason=f"'{new_run}' already exists.")
    if not run_layout.manifest_exists(src_dir):
        return CopyResult(
            False,
            reason=f"Source run '{source_run}' has no tag manifest, so there are no tags to "
                   f"copy (tags live inside each run).",
        )
    if keep_mesh and not has_built_mesh(project_dir, source_run):
        return CopyResult(
            False,
            reason=f"Source run '{source_run}' has no built mesh (all of "
                   f"{', '.join(p.name for p in run_layout.mesh_files(src_dir))} must be present) - 'keep the same mesh' "
                   f"is unavailable.",
        )

    try:
        dst_dir.mkdir(parents=True, exist_ok=False)
        run_record.replicate_manifest(src_dir, dst_dir)
        shutil.copy2(run_layout.config_file(src_dir), run_layout.config_file(dst_dir))
        if keep_mesh:
            run_layout.mesh_dir(dst_dir).mkdir(parents=True, exist_ok=True)
            for src_file, dst_file in zip(run_layout.mesh_files(src_dir),
                                          run_layout.mesh_files(dst_dir)):
                shutil.copy2(src_file, dst_file)
        run_record.write_record(dst_dir, run_record.KIND_COPY, tags_source=source_run,
                                parent=source_run)
    except OSError as exc:
        # WINDOWS-UNTESTED [W-032]: cleanup after a failed partial copy uses
        # core.fs_safety.remove_tree exactly as the existing "delete a run"
        # menu action does - assumed, not confirmed, to behave the same on
        # Windows as the already-verified remove_tree itself (W-011/W-012)
        # when the failure happens mid-copy rather than mid-delete | RISK:
        # LOW | VERIFY: on a real Windows machine, interrupt a run copy
        # (e.g. remove write permission on the destination mid-copy) and
        # confirm only the new, half-made run folder is removed
        if dst_dir.exists():
            remove_tree(dst_dir, allowed_root=runs_dir, best_effort=True)
        return CopyResult(False, reason=f"Copy failed: {exc}", broke_off=True)

    return CopyResult(True, new_run_dir=dst_dir)


# --------------------------------------------------------------------------- #
# Reading a run's current values for the summary / edit loop
# --------------------------------------------------------------------------- #

@dataclass
class RunSnapshot:
    """A plain read of a run_config.py's current values - never written
    back directly; every change goes through tagging/config_patch.py's
    span-precise patch functions instead."""
    material: str
    loads: list[dict[str, Any]]
    analysis: dict[str, Any] | None
    validation: dict[str, Any] | None
    symmetry_plane: str | None
    constraints: list[dict[str, Any]] = field(default_factory=list)
    gravity: dict[str, Any] | None = None
    """The run's GRAVITY dict (L1.2), or None when the run has none. Read for DISPLAY only
    (the summary line); the edit loop never changes it - gravity_kept() guards that."""
    curves: Any = None
    """G8.2.2.b: the run's CURVES (its named load curves), or None when the run has none. Read by
    the set-up's read-back compare and its message, and by the edit routes' refusal of a run with a
    load history; a copy without edits keeps it byte for byte."""
    history: Any = None
    """G8.2.2.b: the run's HISTORY (duration, output count, response place), or None."""
    centrifugal: Any = None
    """G7.1.2.a: the run's CENTRIFUGAL block as written (speed, unit, axis point, axis direction), or
    None when the run has none. Read by the set-up's read-back compare and its message. G7.1.2.f: shown
    by summarize (describe_centrifugal); changed only by the words --centrifugal-speed, -unit, -point
    and -direction of `fea copy-run` / `fea edit-run` (centrifugal_change, config_patch.patch_centrifugal);
    every other edit and a plain copy keep it byte for byte (centrifugal_kept guards both)."""
    local_axes: Any = None
    """G7.2.2.a: the run's LOCAL_AXES block as written (its named systems), or None when the run has
    none. Read by the set-up's read-back compare and its message; a plain copy keeps it byte for byte."""


def read_snapshot(run_config_path: Path) -> RunSnapshot:
    """Parse (not exec) a run_config.py file for its current top-level
    values - see read_snapshot_from_text() for the actual parsing."""
    return read_snapshot_from_text(Path(run_config_path).read_text(encoding="utf-8"))


def read_snapshot_from_text(source: str) -> RunSnapshot:
    """Parse (not exec) run_config.py SOURCE TEXT for its current top-level
    values - ast.literal_eval on each assignment's own value, never
    importlib, since this is read for DISPLAY and for computing a patch's
    new values, not to execute the file. Used directly on in-memory
    patched text, between edit-loop steps, without writing to disk first."""
    tree = ast.parse(source)
    values: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            try:
                values[name] = ast.literal_eval(stmt.value)
            except (ValueError, TypeError):
                values[name] = _UNREADABLE

    return RunSnapshot(
        material=values.get("MATERIAL", _UNREADABLE),
        loads=values.get("LOADS", []),
        analysis=values.get("ANALYSIS"),
        validation=values.get("VALIDATION"),
        symmetry_plane=values.get("SYMMETRY_PLANE"),
        constraints=values.get("CONSTRAINTS", []),
        gravity=values.get("GRAVITY"),
        curves=values.get("CURVES"),
        history=values.get("HISTORY"),
        centrifugal=values.get("CENTRIFUGAL"),
        local_axes=values.get("LOCAL_AXES"),
    )


_UNREADABLE = object()
"""Sentinel for a top-level value this module's plain ast.literal_eval
read could not evaluate (a computed expression) - distinct from a
genuinely absent value (None/default), so a caller can tell "this run's
MATERIAL is some computed expression I cannot show" from "there is no
MATERIAL"."""


AXIS_NAMES = {0: "x", 1: "y", 2: "z"}


def describe_force(entry: dict[str, Any]) -> str:
    if entry.get("type") != "force":
        return f'{entry.get("target")}: {entry.get("type")} (not a force - not editable here)'
    vector = entry["vector"]
    axis_index = next((i for i, v in enumerate(vector) if v), None)
    if axis_index is None:
        return f'{entry.get("target")}: force, zero vector'
    value = vector[axis_index]
    offset_note = ""
    offset = entry.get("offset")
    if offset and any(float(v) != 0.0 for v in offset):
        offset_note = f", offset {offset}"
    return (
        f'{entry["target"]}: {abs(value):g} N along '
        f'{"-" if value < 0 else "+"}{AXIS_NAMES[axis_index]}{offset_note}'
    )


def describe_gravity(gravity: Any) -> str:
    """One display line for a GRAVITY dict (L1.2); a value that is not readable is said so."""
    if not isinstance(gravity, dict) or "direction" not in gravity:
        return "Gravity: set, but not readable here (edit run_config.py by hand)"
    direction = ", ".join(f"{v:g}" if isinstance(v, (int, float)) else str(v)
                          for v in gravity["direction"])
    g = gravity.get("g", 9810.0)
    return f"Gravity: direction ({direction}), g = {g:g} mm/s^2 (self-weight, whole body)"


def describe_centrifugal(centrifugal: Any) -> str:
    """G7.1.2.f: one display line for a CENTRIFUGAL block (the menu's copy summary): "Centrifugal
    load: 3000 rpm (omega 314.159 rad/s) about the axis through (0, 10, 10) mm along (0, 0, 1)
    (whole part)". Omega and the unit direction come from the block's one parser
    (centrifugal_options.parse_centrifugal, describe_line); a block it refuses is said so with the
    parser's own text, never shown as if it were read."""
    if centrifugal is _UNREADABLE:
        return "Centrifugal load: set, but not readable here (edit run_config.py by hand)"
    try:
        options = centrifugal_options.parse_centrifugal(centrifugal)
    except PipelineError as fault:
        return f"Centrifugal load: set, but not readable here ({fault}) - edit run_config.py by hand"
    return (f"Centrifugal load: {centrifugal_options.describe_line(options)} "
            f"({centrifugal_options.SCOPE})")


def _g(value: Any) -> str:
    """A number with :g; any other value as it stands (a hand-edited block is shown, never fixed)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g}"
    return repr(value)


def describe_analysis_type(analysis: Any) -> str:
    """G5.1.2.d2: the ONE summary line of a run whose ANALYSIS "type" is not static (it takes the
    place of the "Large deflection" line, which a modal run does not have): "Analysis: modal, N
    modes" and ", frequency range LOW to HIGH Hz" when a range is given; for any other type word
    "Analysis: type '<word>' (not shown here)". G5.2.2.e: a buckling block gives "Analysis:
    buckling, N buckling factors"."""
    if analysis_options.is_modal(analysis):
        line = f"Analysis: modal, {_g(analysis.get('modes'))} modes"
        if "frequency_range" in analysis:
            span = analysis["frequency_range"]
            if isinstance(span, (list, tuple)) and len(span) == 2:
                line += f", frequency range {_g(span[0])} to {_g(span[1])} Hz"
            else:
                line += f", frequency range {span!r}"
        return line
    if analysis_options.is_buckling(analysis):
        return f"Analysis: buckling, {_g(analysis.get('modes'))} buckling factors"
    return f"Analysis: type {analysis.get('type')!r} (not shown here)"


def summarize(snapshot: RunSnapshot) -> list[str]:
    """Plain lines describing a run's current configuration, for the
    "print a plain summary" step of the edit loop. A run whose ANALYSIS "type" is not static
    (config_patch.analysis_type_refusal: the raw "type" of the block) gets the line of
    describe_analysis_type instead of "Large deflection" (G5.1.2.d2)."""
    lines = [f"Material: {snapshot.material}"]
    force_entries = [e for e in snapshot.loads if e.get("type") == "force"]
    driven = [e for e in (snapshot.constraints if isinstance(snapshot.constraints, list) else [])
              if isinstance(e, dict) and "value" in e]
    # G7.1.2.f: a run with a centrifugal load never reads "Loads: none" (its line is below)
    if not force_entries and snapshot.gravity is None and snapshot.centrifugal is None:
        if driven and not snapshot.loads:
            lines.append("Loads: none (the run is driven by a prescribed displacement, below)")
        else:
            lines.append("Loads: none (or none editable here)")
    for entry in snapshot.loads:
        lines.append(f"Load - {describe_force(entry)}")
    if snapshot.gravity is not None:
        lines.append(describe_gravity(snapshot.gravity))
    if snapshot.centrifugal is not None:
        lines.append(describe_centrifugal(snapshot.centrifugal))
    for entry in snapshot.constraints if isinstance(snapshot.constraints, list) else []:
        if isinstance(entry, dict) and "value" in entry:     # L2.2: shown, never editable here
            from solving.displacement_options import describe_entry
            lines.append(f"Prescribed displacement - {entry.get('target')}: dof {entry.get('dof')}, "
                         f"{describe_entry(entry)} (kept unchanged in a copy)")
    if config_patch.analysis_type_refusal(snapshot.analysis) is not None:
        lines.append(describe_analysis_type(snapshot.analysis))
    elif snapshot.analysis and snapshot.analysis.get("nlgeom"):
        lines.append(
            f"Large deflection: ON (max_increments="
            f"{snapshot.analysis.get('max_increments', 100)})"
        )
    else:
        lines.append("Large deflection: off")
    if snapshot.analysis and snapshot.analysis.get("plasticity"):
        lines.append("Plasticity: ON (curve from the material)")
    if snapshot.analysis and snapshot.analysis.get("strain"):
        lines.append("Strain output: ON (kept unchanged in a copy)")
    if snapshot.validation:
        case = snapshot.validation.get("case", "?")
        force = snapshot.validation.get("force")
        direction = snapshot.validation.get("direction")
        if force is not None:
            lines.append(
                f"Validation: {case} (force={force}, "
                f"direction={direction} = {AXIS_NAMES.get(direction, '?')})"
            )
        else:
            lines.append(f"Validation: {case}")
    return lines


def editable_force_targets(snapshot: RunSnapshot) -> list[str]:
    """Targets of LOADS entries that are plain, editable force loads (not
    pressure, offset is allowed and carried over but not itself editable
    here - per the task's own "pressure loads, offsets... are NOT editable
    here" rule)."""
    return [e["target"] for e in snapshot.loads if e.get("type") == "force"]


MODAL_NO_LOAD_REFUSAL = (
    "This run is a modal analysis (ANALYSIS \"type\": \"modal\"): a modal run has no load, so it "
    "has no force, load direction or validation force to change.")
"""G5.1.2.d2 (CRITIC_PLAN A4): the ONE line of --force, --axis and --validation-force (fea copy-run,
fea edit-run, MCP edit_run) and of the menu entries Change a force and Change the load direction
(axis) of Copy a run, on a modal run. The terminal adds "Nothing was written." on its own line."""


def load_edit_refusal(analysis_type: str) -> str | None:
    """G5.1.2.d2: `analysis_type` is the run's type WORD as analysis_options.run_analysis_type reads
    it from the run folder (the ONE type reader; round 2: never the raw text of ANALYSIS, which
    reads an annotated, computed or later-line "type" as static). None for "static";
    MODAL_NO_LOAD_REFUSAL for "modal"; for any other word the line of
    config_patch.analysis_type_refusal for that word. Asked BEFORE any force lookup, so a modal run
    never gets "No editable force loads". G5.2.2.e: None for "buckling" too (a buckling run has
    loads; the edited text then passes buckling_edit_refusal)."""
    if analysis_type in (analysis_options.STATIC, analysis_options.BUCKLING):
        return None
    if analysis_type == analysis_options.MODAL:
        return MODAL_NO_LOAD_REFUSAL
    return config_patch.analysis_type_refusal({"type": analysis_type})


MODAL_MATERIAL_BRANCHES = ("modal_material_no_density", "modal_material_plastic")
"""The branches of analysis_options.modal_problems that refuse a material change (G5.1.2.d2 A3)."""

CENTRIFUGAL_EIGEN_BRANCHES = ("modal_with_centrifugal", "buckling_with_centrifugal")
"""G7.1.2.f (PLAN Amendment A3): the branches of modal_problems / buckling_problems that refuse a
centrifugal load on a modal or a buckling run (G7.1.2.b). modal_material_refusal keeps them beside its
material branches, so a material change on such a run is refused in G7.1.2.b's own words."""


def modal_material_refusal(snapshot: RunSnapshot, material_name: str,
                           analysis_type: str) -> str | None:
    """G5.1.2.d2 (CRITIC_PLAN A3): the ONE material check of a modal run at the copy and edit doors
    (cli._copy_run_edits and the material entry of cli._copy_run_menu), asked FIRST, before
    validate_new_material and validate_material_analysis. None unless `analysis_type` (the run's
    type word from analysis_options.run_analysis_type, the ONE type reader; round 2) is "modal".
    Calls G5.1.2.a's rule function analysis_options.modal_problems
    (no second copy of the density or plasticity rule) with material_name, has_density =
    DENSITY_KEY in the loaded material, is_plastic = has_plasticity(material), the other arguments
    from the snapshot; only the branches MODAL_MATERIAL_BRANCHES refuse here. The text is their
    messages joined by one space, in the order the function returns them, nothing added. A material
    that cannot be loaded gives None here: validate_new_material, asked next, names that fault.
    G5.2.2.e (CRITIC_PLAN C-2): for "buckling" the message of branch buckling_material_plastic of
    analysis_options.buckling_problems (is_plastic of the chosen material), else None; so a plastic
    material on a buckling run never gets the static advice to add "plasticity": True.
    G7.1.2.f (A3): on a run whose CENTRIFUGAL is not None, centrifugal_present=True is passed to both
    rule functions (_spin_keyword: a run without the block calls them exactly as before), and their
    branches CENTRIFUGAL_EIGEN_BRANCHES are kept too (after the material ones, in the order returned)."""
    spinning = _spin_keyword(snapshot)
    if analysis_type == analysis_options.BUCKLING:
        try:
            material = material_loader.load_material(material_name)
        except PipelineError:
            return None
        found = analysis_options.buckling_problems(
            constraints=snapshot.constraints, loads=snapshot.loads,
            symmetry_plane=snapshot.symmetry_plane, gravity_present=snapshot.gravity is not None,
            validation=snapshot.validation, material_name=material_name,
            is_plastic=material_loader.has_plasticity(material), **spinning)
        messages = [message for branch, message in found
                    if branch == "buckling_material_plastic" or branch in CENTRIFUGAL_EIGEN_BRANCHES]
        return " ".join(messages) or None
    if analysis_type != analysis_options.MODAL:
        return None
    try:
        material = material_loader.load_material(material_name)
    except PipelineError:
        return None
    found = analysis_options.modal_problems(
        constraints=snapshot.constraints, loads=snapshot.loads,
        symmetry_plane=snapshot.symmetry_plane, gravity_present=snapshot.gravity is not None,
        validation=snapshot.validation, material_name=material_name,
        has_density=material_loader.DENSITY_KEY in material,
        is_plastic=material_loader.has_plasticity(material), **spinning)
    messages = [message for branch, message in found
                if branch in MODAL_MATERIAL_BRANCHES or branch in CENTRIFUGAL_EIGEN_BRANCHES]
    return " ".join(messages) or None


def _spin_keyword(snapshot: RunSnapshot) -> dict[str, bool]:
    """G7.1.2.f (A3): {"centrifugal_present": True} for a run whose CENTRIFUGAL is not None, else {}
    (the keyword's default False: a run without the block calls the rule functions as before)."""
    return {"centrifugal_present": True} if snapshot.centrifugal is not None else {}


def buckling_edit_refusal(text: str, run_dir: Path | None = None) -> str | None:
    """G5.2.2.e (CRITIC_PLAN C-1): the ONE recheck of an edited buckling run's configuration TEXT
    (run_config.py source) against G5.2.2.a's rule function analysis_options.buckling_problems (no
    second copy of a rule), with the values of read_snapshot_from_text(text): constraints, loads,
    symmetry_plane, gravity_present = GRAVITY is not None, validation, material_name = MATERIAL,
    is_plastic = has_plasticity of the loaded material, or None when it cannot be loaded. The text
    is the messages of every branch found, joined by one space in the order returned, nothing
    added; None when none applies. The caller asks it only when the run's type (the ONE type reader,
    analysis_options.run_analysis_type) is "buckling": cli._copy_run_edits once after all edits,
    cli._copy_run_menu right after each force, axis or validation-force patch.
    G5.2.2.j (PLAN_AMENDMENT_A B1): when the text names the buckling case, the case's rule
    analysis_options.buckling_case_problems is held too, its face tests on the tags of the manifest
    of run_dir (the run the edit starts from: copy-run copies its tags, edit-run keeps them); with no
    run_dir, or a manifest that cannot be read, the case is refused (buckling_case_geometry)."""
    # G7.1.2.f (A3): centrifugal_present=True is passed for a run with CENTRIFUGAL (_spin_keyword)
    snapshot = read_snapshot_from_text(text)
    is_plastic: bool | None = None
    if isinstance(snapshot.material, str):
        try:
            is_plastic = material_loader.has_plasticity(material_loader.load_material(snapshot.material))
        except PipelineError:
            is_plastic = None
    found = analysis_options.buckling_problems(
        constraints=snapshot.constraints, loads=snapshot.loads,
        symmetry_plane=snapshot.symmetry_plane, gravity_present=snapshot.gravity is not None,
        validation=snapshot.validation, material_name=snapshot.material, is_plastic=is_plastic,
        **_spin_keyword(snapshot))
    if analysis_options.names_buckling_case(snapshot.validation):
        geometry = None
        if run_dir is not None:
            from tagging import fingerprint
            try:
                geometry = fingerprint.load_manifest(run_layout.manifest_file(run_dir))["tags"]
            except PipelineError:
                geometry = None
        found += analysis_options.buckling_case_problems(
            snapshot.validation, analysis_spec=snapshot.analysis, constraints=snapshot.constraints,
            loads=snapshot.loads, geometry=geometry)
    return " ".join(message for _, message in found) or None


def force_axis_and_value(snapshot: RunSnapshot, target: str) -> tuple[int, float]:
    for entry in snapshot.loads:
        if entry.get("target") == target and entry.get("type") == "force":
            vector = entry["vector"]
            axis = next((i for i, v in enumerate(vector) if v), 0)
            return axis, vector[axis]
    raise KeyError(target)


def validate_new_material(name: str, gravity: Any = None, centrifugal: Any = None) -> str | None:
    """None if `name` is a usable material (same unit-system check
    material_loader.load_material() already enforces); else the reason.

    GRAVITY (L1.2): when the copied run has a GRAVITY block (`gravity` is its raw value),
    the material must also carry a density, exactly as run.py, build_model, the headless
    setup and the guided setup require it (material_loader.require_density: an absent
    density and an out-of-range one such as the kg/m^3 figure 7850 are refused with the
    same messages as there). A GRAVITY block that cannot be read is refused too, so a
    change is never made on a run whose gravity is not understood.

    CENTRIFUGAL (G7.1.2.f, PLAN R3 and Amendment A4): the same for a run with a centrifugal load
    (`centrifugal` is its raw value): the block is read by its one parser
    (centrifugal_options.parse_centrifugal; a block it refuses refuses the change with its text) and
    the density by the one density check behind centrifugal_options.require_material_density, whose
    text names the centrifugal load ("The centrifugal load needs the material's density: ..."). No
    second density rule. With both blocks the gravity check is asked first."""
    try:
        material = material_loader.load_material(name)
        if gravity is not None:
            gravity_options.parse_gravity(gravity)
            material_loader.require_density(material)
        if centrifugal is not None:
            centrifugal_options.parse_centrifugal(centrifugal)
            centrifugal_options.require_material_density(material)
    except PipelineError as exc:
        return str(exc)
    return None


def validate_new_analysis(loads: list[dict[str, Any]], symmetry_plane: str | None,
                          candidate: dict[str, Any] | None,
                          gravity: Any = None,
                          constraints: Any = None, *,
                          centrifugal: Any = None) -> str | None:
    """None if `candidate` (an ANALYSIS dict or None) is acceptable for
    these loads/symmetry_plane (and the run's raw GRAVITY value, L1.2), applying the
    exact same solving.analysis_options checks run.py itself applies - so large
    deflection or plasticity on a gravity run is refused at copy time; else the
    PipelineError's own message, never silently downgraded. `constraints` (the run's
    CONSTRAINTS, optional) lets a prescribed displacement be refused with nlgeom,
    plasticity, gravity, a load or a symmetry plane (L2.2). `centrifugal` (G7.1.2.f, the run's
    raw CENTRIFUGAL, keyword only) is handed on as centrifugal_present = not None, so the
    combinations G7.1.2.b refuses (nlgeom first of all) are refused here in G7.1.2.b's own words."""
    try:
        options = analysis_options.parse_analysis(candidate)
        spin = {"centrifugal_present": True} if centrifugal is not None else {}   # none: as before
        analysis_options.refuse_unsupported(options, loads, symmetry_plane, gravity, constraints, **spin)
    except PipelineError as exc:
        return str(exc)
    return None


def gravity_kept(source_text: str, new_text: str) -> str | None:
    """None when the new run_config text carries exactly the source run's GRAVITY value
    (the copy loop never edits it), else a message. The final guard before a copy is
    written: a hand-edited or oblique gravity is copied as written, never normalised,
    re-defaulted or dropped (L1.2)."""
    before = read_snapshot_from_text(source_text).gravity
    after = read_snapshot_from_text(new_text).gravity
    if before == after:
        return None
    return ("The copy would not carry the source run's GRAVITY unchanged (source: "
            f"{before!r}, copy: {after!r}). Nothing was written.")


def constraints_kept(source_text: str, new_text: str) -> str | None:
    """None when the new run_config text carries exactly the source run's CONSTRAINTS (the copy
    loop never edits them), else a message. The L2.2 twin of gravity_kept(): a prescribed
    displacement (an entry with a "value") is copied as written, never dropped, re-defaulted
    or rewritten as a zero hold. The final guard before a copy is written."""
    before = read_snapshot_from_text(source_text).constraints
    after = read_snapshot_from_text(new_text).constraints
    if config_patch._same_value(before, after):
        return None
    return ("The copy would not carry the source run's CONSTRAINTS unchanged (source: "
            f"{before!r}, copy: {after!r}). Nothing was written.")


def centrifugal_kept(source_text: str, new_text: str,
                     changes: dict[str, Any] | None = None) -> str | None:
    """G7.1.2.f (PLAN R2): None when the new run_config text carries the source run's CENTRIFUGAL
    exactly, with nothing changed but the keys of `changes` (the values centrifugal_change gave and
    config_patch.patch_centrifugal wrote; None or {} = no change asked), else a message. The final
    guard before a copy or an edit is written, beside gravity_kept and constraints_kept: a block is
    copied as written (a hand-written one too), never normalised, re-defaulted or dropped, and an
    asked change touches its own key only. Values compared by config_patch._same_value."""
    before = read_snapshot_from_text(source_text).centrifugal
    after = read_snapshot_from_text(new_text).centrifugal
    expected = before
    if changes:
        expected = {**before, **changes} if isinstance(before, dict) else _UNREADABLE
    if config_patch._same_value(expected, after):
        return None
    asked = f"with exactly the asked change {changes!r}" if changes else "unchanged"
    return (f"The copy would not carry the source run's CENTRIFUGAL {asked} (source: {before!r}, "
            f"copy: {after!r}). Nothing was written.")


# --------------------------------------------------------------------------- #
# G7.1.2.f (PLAN Amendment A2): the edits of the centrifugal load
# --------------------------------------------------------------------------- #

CENTRIFUGAL_EDIT_KEYS = {"centrifugal_speed": "speed", "centrifugal_unit": "unit",
                         "centrifugal_point": "axis_point", "centrifugal_direction": "axis_direction"}
"""The option keys of cli._parse_copy_run_args for the words --centrifugal-speed, --centrifugal-unit,
--centrifugal-point and --centrifugal-direction, each with the CENTRIFUGAL key it changes."""

NO_CENTRIFUGAL_TO_EDIT = (
    "This run has no centrifugal load (no CENTRIFUGAL block), so its speed, unit and axis cannot be "
    "changed. A centrifugal load is added by setting up a run with one (fea setup --config, the key "
    "\"centrifugal\").")
"""The ONE line of a centrifugal edit word on a run without the block."""


def _typed_number(word: str) -> Any:
    """A typed number word as the number it reads (a whole number as int, else float); a word that
    is no number is returned as typed, so the block's own parser names it in its own words."""
    text = word.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return word


def centrifugal_typed_value(block_key: str, word: str) -> Any:
    """The value a typed word gives for the CENTRIFUGAL key `block_key`: "speed" a number
    (_typed_number), "unit" the word as typed (the parser matches it without regard to letter case),
    "axis_point" and "axis_direction" a list from "X,Y,Z" (one pair of [ ] around it is allowed, and
    spaces), each part a number. Nothing is judged here: centrifugal_change hands the value to the
    block's one parser."""
    if block_key == "speed":
        return _typed_number(word)
    if block_key == "unit":
        return word
    text = word.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [_typed_number(part) for part in text.split(",")]


def centrifugal_edit_refusal(snapshot: RunSnapshot, analysis_type: str) -> str | None:
    """None when the run's centrifugal load can be edited: the run holds a CENTRIFUGAL block that its
    parser accepts and its type (analysis_options.run_analysis_type, the ONE type reader) is static.
    Else one line: NO_CENTRIFUGAL_TO_EDIT; on a modal or a buckling run G7.1.2.b's own words
    (modal_with_centrifugal, buckling_with_centrifugal: the run is refused by `fea run` as it stands);
    for another type word the line of config_patch.analysis_type_refusal; a block the parser refuses:
    its first problem, with what to do."""
    if snapshot.centrifugal is None:
        return NO_CENTRIFUGAL_TO_EDIT
    if snapshot.centrifugal is _UNREADABLE:
        return ("This run's CENTRIFUGAL is not a plain literal (a computed value), so it is not edited "
                "here: edit it in run_config.py by hand.")
    if analysis_type in (analysis_options.MODAL, analysis_options.BUCKLING):
        rule = (analysis_options.modal_problems if analysis_type == analysis_options.MODAL
                else analysis_options.buckling_problems)
        found = rule(constraints=snapshot.constraints, loads=snapshot.loads,
                     symmetry_plane=snapshot.symmetry_plane,
                     gravity_present=snapshot.gravity is not None, validation=snapshot.validation,
                     centrifugal_present=True)
        return " ".join(message for branch, message in found if branch in CENTRIFUGAL_EIGEN_BRANCHES)
    if analysis_type != analysis_options.STATIC:
        return config_patch.analysis_type_refusal({"type": analysis_type})
    problems = centrifugal_options.centrifugal_problems(snapshot.centrifugal)
    if problems:
        return (f"This run's CENTRIFUGAL block is refused as it stands, so it is not edited here: "
                f"{problems[0][1]} Correct it in run_config.py by hand.")
    return None


def _vector_text(values: Any) -> str:
    return "(" + ", ".join(centrifugal_options.exact_text(float(v)) for v in values) + ")"


def centrifugal_change(block: dict[str, Any], asked: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The change of the run's accepted CENTRIFUGAL `block` that the typed values `asked` (block key
    -> centrifugal_typed_value) make: (changes, lines). `changes` holds each key whose value changes
    BY MEANING (the speed and each coordinate as numbers, the unit as its spelling in
    centrifugal_options.UNITS), with the value to write: the number as typed, the unit in that
    spelling, a list of numbers; a key asked with the value it has is left out, so the file stays as
    it is. `lines` are the change lines "what: old -> new" (each as entered), and, when the speed or
    the unit changes, "Centrifugal omega: old -> new rad/s" by omega_rad_s (12 significant digits).

    Raises:
        PipelineError: The block with the asked values put in is refused by
            centrifugal_options.centrifugal_problems (the same rule and messages as `fea setup
            --config` and the pre-solve checks): every problem's message, joined by one space.
    """
    candidate = {**block, **asked}
    problems = centrifugal_options.centrifugal_problems(candidate)
    if problems:
        raise PipelineError(" ".join(message for _, message in problems))
    old = centrifugal_options.parse_centrifugal(block)
    new = centrifugal_options.parse_centrifugal(candidate)
    changes: dict[str, Any] = {}
    lines: list[str] = []
    exact = centrifugal_options.exact_text
    if "speed" in asked and new.speed != old.speed:
        changes["speed"] = asked["speed"]
        lines.append(f"Centrifugal speed: {exact(old.speed)} -> {exact(new.speed)}")
    if "unit" in asked and new.unit != old.unit:
        changes["unit"] = new.unit
        lines.append(f"Centrifugal unit: {old.unit} -> {new.unit}")
    if "axis_point" in asked and new.axis_point != old.axis_point:
        changes["axis_point"] = list(asked["axis_point"])
        lines.append(f"Centrifugal axis point: {_vector_text(old.axis_point)} -> "
                     f"{_vector_text(new.axis_point)} mm")
    if "axis_direction" in asked and new.axis_direction != old.axis_direction:
        changes["axis_direction"] = list(asked["axis_direction"])
        lines.append(f"Centrifugal axis direction: {_vector_text(old.axis_direction)} -> "
                     f"{_vector_text(new.axis_direction)}")
    if "speed" in changes or "unit" in changes:
        digits = centrifugal_options.READBACK_DIGITS
        lines.append(f"Centrifugal omega: {old.omega:.{digits}g} -> {new.omega:.{digits}g} rad/s")
    return changes, lines


def validate_material_analysis(material_name: Any,
                               analysis: dict[str, Any] | None) -> str | None:
    """None if this material and this ANALYSIS (a dict or None) belong
    together - a material with a plasticity curve needs plasticity on, and
    plasticity needs a material with a curve - using the exact check run.py
    applies; else the reason."""
    if not isinstance(material_name, str):
        return "This run's MATERIAL cannot be read - edit it by hand."
    try:
        material = material_loader.load_material(material_name)
        options = analysis_options.parse_analysis(analysis)
        analysis_options.check_material_matches_analysis(
            options, material_name, material_loader.has_plasticity(material)
        )
    except PipelineError as exc:
        return str(exc)
    return None
