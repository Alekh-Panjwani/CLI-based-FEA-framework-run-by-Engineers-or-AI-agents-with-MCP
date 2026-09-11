"""
Geometric fingerprinting of topological faces.

THE PROBLEM
-----------
Boundary conditions have to be attached to specific faces of the geometry. A
STEP file has a human-countable number of faces (tens); once meshed, that
becomes thousands of elements. Identification must therefore happen at the
topology level, immediately after STEP import and before meshing.

But Gmsh's topological tags (1, 2, 3, ...) are not stable. Re-export the STEP
from CAD, modify the model, or import it with a different Gmsh version, and face
number 2 may no longer be the same face. Storing raw tags produces a pipeline
that silently applies a load to the wrong surface.

THE SOLUTION
------------
A face is identified once, by hand, and a *geometric fingerprint* is stored
against a human-readable name:

    centroid  (x, y, z)   - centre of mass of the face
    area                  - surface area
    normal    (nx, ny, nz)- unit normal at the parametric midpoint

On every subsequent run the fingerprint is re-matched against the current
topology. Matching is deliberately intolerant: if zero faces match, or if more
than one matches, the pipeline raises rather than picking a best guess.

WHY THE NORMAL IS COMPARED UNSIGNED
-----------------------------------
Gmsh's surface normal direction depends on the underlying parametrisation and
the orientation the OCC kernel assigned during import. Two imports of the same
solid can produce normals pointing in opposite directions for the same physical
face without anything being wrong. Comparing the axis rather than the direction
(i.e. treating n and -n as equal) removes that false-negative source. The
discriminating power comes from centroid and area, which are orientation-
independent.
"""

import json
import math
from pathlib import Path
from typing import Any

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MANIFEST_VERSION = 1


# --------------------------------------------------------------------------- #
# Fingerprint computation
# --------------------------------------------------------------------------- #

def compute_face_fingerprint(gmsh, face_tag: int) -> dict[str, Any]:
    """
    Compute the geometric fingerprint of a single OCC face.

    Args:
        gmsh: The initialised Gmsh module, with the target model current and
            `occ.synchronize()` already called.
        face_tag: Topological tag of the face (dimension 2 entity).

    Returns:
        Dictionary with `centroid`, `area` and `normal` keys.
    """
    centroid = list(gmsh.model.occ.getCenterOfMass(2, face_tag))
    area = float(gmsh.model.occ.getMass(2, face_tag))

    # Evaluate the normal at the midpoint of the parametric domain. For a planar
    # face this is exact everywhere; for a curved face it is representative.
    u_min, u_max = gmsh.model.getParametrizationBounds(2, face_tag)
    u_mid = (u_min[0] + u_max[0]) / 2.0
    v_mid = (u_min[1] + u_max[1]) / 2.0
    normal = list(gmsh.model.getNormal(face_tag, [u_mid, v_mid]))

    return {
        "centroid": [float(c) for c in centroid],
        "area": area,
        "normal": [float(n) for n in normal],
    }


def list_faces(gmsh) -> list[dict[str, Any]]:
    """
    Return the fingerprint of every face in the current model.

    This is the inspection step used when setting up a new project: run it, read
    the table, decide which face is which, and record the choice.
    """
    faces = []
    for _, tag in gmsh.model.getEntities(2):
        fingerprint = compute_face_fingerprint(gmsh, tag)
        fingerprint["tag"] = tag
        faces.append(fingerprint)
    return faces


def format_face_table(faces: list[dict[str, Any]]) -> str:
    """Render the output of `list_faces` as a fixed-width table for inspection."""
    header = (
        f"{'tag':>5}  {'centroid x':>12} {'y':>12} {'z':>12}  "
        f"{'area':>14}  {'normal x':>9} {'y':>9} {'z':>9}"
    )
    lines = [header, "-" * len(header)]
    for face in faces:
        cx, cy, cz = face["centroid"]
        nx, ny, nz = face["normal"]
        lines.append(
            f"{face['tag']:>5}  {cx:>12.4f} {cy:>12.4f} {cz:>12.4f}  "
            f"{face['area']:>14.4f}  {nx:>9.4f} {ny:>9.4f} {nz:>9.4f}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Manifest persistence
# --------------------------------------------------------------------------- #

def save_manifest(path: Path, entries: dict[str, dict[str, Any]], geometry_file: str) -> None:
    """
    Write a tag manifest to disk.

    Args:
        path: Destination path (conventionally `<project>/tagging/tag_manifest.json`).
        entries: Mapping of tag name to fingerprint dictionary.
        geometry_file: Filename of the STEP the fingerprints were taken from,
            recorded so a mismatch is visible.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "unit_system": cfg.UNIT_SYSTEM,
        "geometry_file": geometry_file,
        "tags": entries,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote tag manifest with %d tag(s) to %s", len(entries), path)


def load_manifest(path: Path) -> dict[str, Any]:
    """
    Read and validate a tag manifest.

    Raises:
        PipelineError: If the file is missing, malformed, or was recorded under a
            different unit system.
    """
    path = Path(path)
    if not path.is_file():
        raise PipelineError(
            f"No tag manifest at {path}. Run the tagging step for this project first "
            f"(see SETUP_HUMAN.md, 'Tagging a new geometry')."
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Tag manifest {path} is not valid JSON: {exc}") from exc

    if payload.get("manifest_version") != MANIFEST_VERSION:
        raise PipelineError(
            f"Tag manifest {path} has version {payload.get('manifest_version')}, "
            f"expected {MANIFEST_VERSION}."
        )

    if payload.get("unit_system") != cfg.UNIT_SYSTEM:
        raise PipelineError(
            f"Tag manifest {path} was recorded in unit system "
            f"'{payload.get('unit_system')}' but the pipeline is configured for "
            f"'{cfg.UNIT_SYSTEM}'. The stored centroids and areas are not comparable."
        )

    if not payload.get("tags"):
        raise PipelineError(f"Tag manifest {path} contains no tags.")

    return payload


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #

def _unsigned_normal_angle_deg(a: list[float], b: list[float]) -> float:
    """Angle in degrees between two vectors, treating n and -n as identical."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 180.0
    cos_theta = max(-1.0, min(1.0, abs(dot) / (mag_a * mag_b)))
    return math.degrees(math.acos(cos_theta))


def _distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _candidate_report(name: str, stored: dict[str, Any], faces: list[dict[str, Any]]) -> str:
    """Build a diagnostic table of the closest candidates for a failed match."""
    scored = sorted(faces, key=lambda f: _distance(stored["centroid"], f["centroid"]))[:5]
    lines = [
        f"Closest candidates for tag '{name}' "
        f"(stored centroid {stored['centroid']}, area {stored['area']:.4f}):",
        f"  {'tag':>5}  {'centroid dist':>14}  {'area rel diff':>14}  {'normal angle':>13}",
    ]
    for face in scored:
        dist = _distance(stored["centroid"], face["centroid"])
        area_diff = abs(face["area"] - stored["area"]) / max(stored["area"], 1e-12)
        angle = _unsigned_normal_angle_deg(stored["normal"], face["normal"])
        lines.append(
            f"  {face['tag']:>5}  {dist:>14.6f}  {area_diff:>14.6f}  {angle:>12.4f}d"
        )
    return "\n".join(lines)


def resolve_tags(gmsh, manifest: dict[str, Any], allow_ambiguous: bool = False) -> dict[str, int]:
    """
    Re-match every fingerprint in the manifest against the current model topology.

    Args:
        gmsh: Initialised Gmsh module with the geometry imported and synchronised.
        manifest: Manifest payload as returned by `load_manifest`.
        allow_ambiguous: Debugging escape hatch. If True, an ambiguous match
            (more than one candidate within tolerance) selects the closest
            candidate and logs a warning instead of raising. A zero-candidate
            match always raises regardless of this flag.

    Returns:
        Mapping of tag name to the resolved topological face tag.

    Raises:
        PipelineError: If any fingerprint cannot be resolved to exactly one face.
    """
    faces = list_faces(gmsh)
    if not faces:
        raise PipelineError("The imported geometry contains no faces.")

    resolved: dict[str, int] = {}

    for name, stored in manifest["tags"].items():
        candidates = []
        for face in faces:
            dist = _distance(stored["centroid"], face["centroid"])
            if dist > cfg.FP_CENTROID_TOL:
                continue
            area_diff = abs(face["area"] - stored["area"]) / max(stored["area"], 1e-12)
            if area_diff > cfg.FP_AREA_REL_TOL:
                continue
            angle = _unsigned_normal_angle_deg(stored["normal"], face["normal"])
            if angle > cfg.FP_NORMAL_ANGLE_TOL_DEG:
                continue
            candidates.append((dist, face))

        if not candidates:
            raise PipelineError(
                f"Fingerprint '{name}' matched no face in the current geometry.\n"
                f"Tolerances: centroid {cfg.FP_CENTROID_TOL} mm, "
                f"area {cfg.FP_AREA_REL_TOL:.1%}, normal {cfg.FP_NORMAL_ANGLE_TOL_DEG} deg.\n"
                + _candidate_report(name, stored, faces)
                + "\n\nThe geometry has changed, or the manifest belongs to a different "
                  "part. Re-run the tagging step rather than loosening tolerances."
            )

        if len(candidates) > 1:
            tags = [face["tag"] for _, face in candidates]
            if not allow_ambiguous:
                raise PipelineError(
                    f"Fingerprint '{name}' matched {len(candidates)} faces: {tags}.\n"
                    f"The pipeline will not guess which one carries the boundary "
                    f"condition. Tighten the tolerances in core/pipeline_config.py, or "
                    f"re-tag this geometry with a more distinctive face.\n"
                    + _candidate_report(name, stored, faces)
                )
            log.warning(
                "Fingerprint '%s' is ambiguous (%d candidates: %s). allow_ambiguous is "
                "set, so the closest candidate is being used. THIS RESULT IS NOT "
                "TRUSTWORTHY - use for debugging only.",
                name, len(candidates), tags,
            )

        candidates.sort(key=lambda item: item[0])
        chosen = candidates[0][1]
        resolved[name] = chosen["tag"]
        log.info(
            "Resolved tag '%s' -> face %d (centroid offset %.6f mm, area %.4f mm2)",
            name, chosen["tag"], candidates[0][0], chosen["area"],
        )

    return resolved
