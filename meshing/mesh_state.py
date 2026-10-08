"""
Deciding whether an existing mesh is still valid.

THE PROBLEM WITH BOTH OBVIOUS ANSWERS
-------------------------------------
Re-meshing on every run wastes time, sometimes a lot of it. But reusing a mesh
unconditionally is worse than wasteful: change the element size, reuse the
mesh, and the run solves on the old one while reporting the new size from the
configuration. That is a wrong answer with nothing to indicate it.

Making meshing a separate mandatory step does not fix it either - the stale
mesh is still there, and remembering to rebuild it after every change is
exactly the kind of discipline that fails quietly.

WHAT THIS DOES INSTEAD
----------------------
A small fingerprint is written beside the mesh recording everything that
determines it: the geometry file and its contents, the tag manifest, the
element size, and the curvature setting. Before reusing a mesh the fingerprint
is recomputed and compared.

    unchanged   reuse it, and say so
    changed     re-mesh, and say exactly which input changed
    absent      build it

So a mesh is never built when it does not need to be, and never reused when it
should not be. The user is told which happened and why, because a tool that
silently skips work is as untrustworthy as one that silently does the wrong
work.

The geometry is hashed by content rather than by modification time. Re-exporting
an identical STEP from CAD changes the timestamp and nothing that matters;
editing the part changes the content. Only the second should force a re-mesh.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from core.logging_setup import get_logger
from tagging import paths as tag_paths

log = get_logger(__name__)

FINGERPRINT_VERSION = 1

DEFAULT_CURVATURE_ELEMENTS = 12
"""The curvature setting used when project_config.py does not define
CURVATURE_ELEMENTS. One value, shared by the mesh build
(tools/mesh_menu.py) and the stale-mesh check, so the two cannot disagree."""


def live_curvature_elements(project_dir: Path) -> int:
    """
    The project's CURVATURE_ELEMENTS as project_config.py states it NOW.

    The single reader of this setting: tools/mesh_menu.py calls it to decide
    what to build with, and check_mesh_current() calls it to decide whether a
    tet mesh was built with the same value. A project_config.py without the
    key gives DEFAULT_CURVATURE_ELEMENTS.

    Raises:
        PipelineError: if project_config.py cannot be read or run, or the
            value is not an integer. Never swallowed into "stale" - an
            unreadable configuration is a different problem from a changed
            one and the message says so.
    """
    from core.logging_setup import PipelineError

    config_path = Path(project_dir) / "project_config.py"
    try:
        # The file is read and executed as source text, not imported: an
        # import goes through Python's bytecode cache, which is keyed on the
        # file's modification time (whole seconds) and size, so an edit of
        # the same length made within the same second as an earlier import
        # (12 -> 30) could be served from the stale cache. Executing the text
        # also writes no __pycache__ into the project.
        # WINDOWS-UNTESTED [W-034]: project_config.py is located by a Path join and read as UTF-8 text, then executed as Python source, so the path (folder with a space, non-ASCII folder name) and the UTF-8 decoding must behave as on macOS | RISK: LOW | VERIFY: on a real Windows machine, with the project folder name containing a space and an accented letter, change CURVATURE_ELEMENTS and confirm the stale-mesh check reports the old and new values, and with it unchanged confirm the mesh is reported current
        source = config_path.read_text(encoding="utf-8")
        namespace: dict = {"__file__": str(config_path)}
        exec(compile(source, str(config_path), "exec"), namespace)
        return int(namespace.get("CURVATURE_ELEMENTS", DEFAULT_CURVATURE_ELEMENTS))
    except Exception as exc:
        raise PipelineError(
            f"Could not read CURVATURE_ELEMENTS from {config_path}: "
            f"{type(exc).__name__}: {exc}. This is a problem with the "
            f"project configuration file itself, not a stale mesh; fix or "
            f"restore it."
        ) from exc


def _hash_file(path: Path) -> str:
    """SHA-256 of a file's contents, so identical exports compare equal."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def compute_fingerprint(
    step_path: Path,
    manifest_path: Path,
    element_size: float,
    curvature_elements: int,
    required_tags: set[str],
) -> dict[str, Any]:
    """
    Capture everything that determines the mesh.

    Args:
        step_path: The geometry.
        manifest_path: The tag manifest, since tagged entities become physical
            groups and therefore change the mesh.
        element_size: Target element edge length.
        curvature_elements: Curvature refinement setting.
        required_tags: Which tags this run actually uses. A run using a subset
            of the manifest gets a different mesh to one using all of it.

    Returns:
        A dictionary suitable for writing as JSON.
    """
    return {
        "fingerprint_version": FINGERPRINT_VERSION,
        "geometry_file": Path(step_path).name,
        "geometry_hash": _hash_file(Path(step_path)),
        "manifest_hash": _hash_file(Path(manifest_path)) if Path(manifest_path).is_file() else None,
        "element_size": float(element_size),
        "curvature_elements": int(curvature_elements),
        "tags": sorted(required_tags),
    }


def current_fingerprint_for_run(project_dir: Path, run_name: str) -> dict[str, Any]:
    """
    Build the "current" fingerprint for a run from its live inputs: the
    project's geometry file, the run's own tag manifest, and the run's own
    required tags (constraints + loads + validation target, the same
    derivation run.py and tools/mesh_menu.py each use).

    Build-time element_size/curvature_elements are NOT known to this
    function - it only reads run_config.py and the project's own files,
    never mesh_state.json (which records what was actually built, not
    what the run currently asks for). Callers that need to COMPARE
    against a build pass the build's own element_size/curvature_elements
    separately; this function exists so every caller derives step_path,
    manifest_path and required_tags identically, never reimplementing
    that derivation.

    Raises:
        PipelineError: if the project's geometry file cannot be found
            (same condition tools/mesh_menu.py and run.py already raise
            on), via _find_step_file.
    """
    from core.logging_setup import PipelineError
    import importlib.util
    from types import ModuleType

    project_dir = Path(project_dir).resolve()
    run_dir = project_dir / "runs" / run_name
    run_config_path = run_dir / "run_config.py"

    def load_config_module(path: Path, name: str) -> ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    run_config = load_config_module(run_config_path, f"run_config_{project_dir.name}_{run_name}")

    geom_dir = project_dir / "geometry"
    step_candidates = sorted(
        p for p in geom_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_candidates:
        raise PipelineError(f"No STEP geometry file found in {geom_dir}")
    step_path = step_candidates[0]

    manifest_path = tag_paths.manifest_path(run_dir)

    constraints = list(getattr(run_config, "CONSTRAINTS", []))
    loads = list(getattr(run_config, "LOADS", []))
    required_tags = {str(e["target"]).upper() for e in constraints + loads}
    validation_spec = getattr(run_config, "VALIDATION", None)
    if validation_spec and validation_spec.get("target"):
        required_tags.add(str(validation_spec["target"]).upper())

    return {
        "step_path": step_path,
        "manifest_path": manifest_path,
        "required_tags": required_tags,
    }


def fingerprint_path(mesh_path: Path) -> Path:
    return Path(mesh_path).with_suffix(".mesh_inputs.json")


def save_fingerprint(mesh_path: Path, fingerprint: dict[str, Any]) -> None:
    path = fingerprint_path(mesh_path)
    path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")


def describe_change(stored: dict[str, Any], current: dict[str, Any]) -> str | None:
    """
    Say in plain words what changed, or None if nothing did.

    The wording matters. "Re-meshing" on its own leaves the user wondering
    whether something is wrong; "element size changed from 5 to 2 mm" tells
    them it is doing exactly what they asked.
    """
    if stored.get("fingerprint_version") != FINGERPRINT_VERSION:
        return "the mesh was built by an older version of the pipeline"

    if stored.get("geometry_file") != current["geometry_file"]:
        return (
            f"the geometry file changed from {stored.get('geometry_file')} "
            f"to {current['geometry_file']}"
        )

    if stored.get("geometry_hash") != current["geometry_hash"]:
        return "the geometry file's contents changed"

    if stored.get("manifest_hash") != current["manifest_hash"]:
        return "the tagged faces and edges changed"

    stored_size = stored.get("element_size")
    if stored_size != current["element_size"]:
        return (
            f"the element size changed from {stored_size:g} to "
            f"{current['element_size']:g} mm"
        )

    if stored.get("curvature_elements") != current["curvature_elements"]:
        return (
            f"curvature refinement changed from {stored.get('curvature_elements')} "
            f"to {current['curvature_elements']}"
        )

    if stored.get("tags") != current["tags"]:
        return (
            f"the tags this run uses changed from {stored.get('tags')} "
            f"to {current['tags']}"
        )

    return None


def mesh_needs_rebuilding(
    mesh_path: Path, current: dict[str, Any]
) -> tuple[bool, str]:
    """
    Decide whether the mesh must be rebuilt.

    Returns:
        Tuple of (needs rebuilding, reason). The reason is always worth
        printing, whether the answer is yes or no.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        return True, "no mesh exists yet"

    record = fingerprint_path(mesh_path)
    if not record.is_file():
        return True, "the mesh has no record of what it was built from"

    try:
        stored = json.loads(record.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True, "the mesh's input record is unreadable"

    change = describe_change(stored, current)
    if change is None:
        return False, "the mesh is current"
    return True, change


def check_mesh_current(project_dir: Path, run_name: str) -> tuple[bool, str]:
    """
    Read-only: is this run's mesh still valid for its current inputs?

    Reuses mesh_needs_rebuilding()/describe_change() for geometry,
    manifest, element_size and curvature_elements. Does NOT delegate the
    "tags" comparison to describe_change(), because that compares the
    tag list for equality - any load/constraint/validation edit that
    merely changes WHICH tags a run refers to (without needing a tag the
    mesh was never built with) would wrongly be flagged stale. The rule
    here instead: refused only if the run now requires a tag that is not
    among the tags the mesh was actually built with (mesh.mesh_inputs.json's
    own "tags" list, which is also what the mesh's own physical groups
    were restricted to at build time - see tools/mesh_menu.py and
    meshing/mesher.py). A manifest edit is still caught separately by the
    manifest_hash comparison above, since the manifest's own content
    changed regardless of which tags a given run names.

    Also cross-checks mesh_state.json's own "element_size" field against
    the fingerprint's stored "element_size" - these are written by two
    different call sites (mesh_run_state.save_state and
    mesh_state.save_fingerprint) from the same build, so if they ever
    disagree, mesh_state.json was hand-edited or corrupted independently
    of the mesh that was actually built.

    This function never writes or repairs anything. There is no override.

    Returns:
        (ok, message). message is a plain reason when ok is False,
        "the mesh is current" when ok is True.
    """
    from meshing import mesh_run_state

    run_dir = Path(project_dir) / "runs" / run_name
    mesh_path = run_dir / "mesh.msh"

    state = mesh_run_state.load_state(run_dir)
    if state is None:
        return False, "no mesh has been built yet"
    if not mesh_path.is_file():
        return False, "mesh state exists but mesh.msh is missing"

    record_path = fingerprint_path(mesh_path)
    if not record_path.is_file():
        return False, "rebuild once to record the mesh inputs"

    try:
        stored = json.loads(record_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, "the mesh's input record is unreadable - rebuild once to record it"

    if stored.get("fingerprint_version") != FINGERPRINT_VERSION:
        return False, "the mesh was built by an older version of the pipeline - rebuild once to record it"

    if not tag_paths.manifest_exists(run_dir):
        return False, tag_paths.NO_MANIFEST_REASON

    inputs = current_fingerprint_for_run(project_dir, run_name)
    current = compute_fingerprint(
        step_path=inputs["step_path"],
        manifest_path=inputs["manifest_path"],
        element_size=stored.get("element_size", 0.0),
        curvature_elements=stored.get("curvature_elements", 0),
        required_tags=set(stored.get("tags", [])),
    )

    if stored.get("geometry_file") != current["geometry_file"]:
        return False, (
            f"the geometry file changed from {stored.get('geometry_file')} "
            f"to {current['geometry_file']}"
        )
    if stored.get("geometry_hash") != current["geometry_hash"]:
        return False, "the geometry file's contents changed"
    if stored.get("manifest_hash") != current["manifest_hash"]:
        return False, "the tagged faces and edges changed"

    stored_fp_size = stored.get("element_size")
    state_size = state.get("element_size")
    if stored_fp_size is not None and state_size is not None:
        if abs(float(stored_fp_size) - float(state_size)) > 1e-9:
            return False, (
                f"mesh_state.json's element_size ({state_size:g}) disagrees with "
                f"the recorded mesh inputs ({float(stored_fp_size):g}) - rebuild "
                f"once to record it"
            )

    required_tags = inputs["required_tags"]
    stored_tags = set(stored.get("tags", []))
    missing = required_tags - stored_tags
    if missing:
        return False, (
            f"this run now needs tag(s) the mesh was not built with: "
            f"{sorted(missing)}"
        )

    # Curvature refinement: the stored value is what the tet mesh was built
    # with; the live value is what project_config.py asks for now. They were
    # once both seeded from the stored record above, which made this
    # comparison always equal. Skipped for a hex mesh (its stored value is the
    # sentinel 0, not a setting) and for a record without the field (an old
    # record: nothing to compare against).
    stored_curvature = stored.get("curvature_elements")
    if state.get("mesher_type") != mesh_run_state.MESHER_HEX and stored_curvature is not None:
        live_curvature = live_curvature_elements(project_dir)
        if int(stored_curvature) != live_curvature:
            return False, (
                f"curvature refinement changed from {stored_curvature} "
                f"(when this mesh was built) to {live_curvature} "
                f"(project_config.py now)"
            )

    return True, "the mesh is current"
