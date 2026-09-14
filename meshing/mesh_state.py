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

log = get_logger(__name__)

FINGERPRINT_VERSION = 1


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
