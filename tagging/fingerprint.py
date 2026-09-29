"""
Geometric fingerprinting of topological entities.

THE PROBLEM
-----------
Boundary conditions have to be attached to specific faces and edges of the
geometry. A STEP file has a human-countable number of them; once meshed, that
becomes thousands of elements. Identification must therefore happen at the
topology level, immediately after STEP import and before meshing.

But Gmsh's topological tags (1, 2, 3, ...) are not stable. Re-export the STEP
from CAD, modify the model, or import it with a different Gmsh version, and
face number 2 may no longer be the same face. Storing raw tags produces a
pipeline that silently applies a load to the wrong surface.

THE SOLUTION
------------
An entity is identified once, by hand, and a *geometric fingerprint* is stored
against a human-readable name:

    faces (dim 2)   centroid, area,   normal at the parametric midpoint
    edges (dim 1)   centroid, length, tangent at the parametric midpoint

On every subsequent run the fingerprint is re-matched against the current
topology. Matching is deliberately intolerant: if zero entities match, or if
more than one matches, the pipeline raises rather than picking a best guess.

WHY EDGES ARE SUPPORTED
-----------------------
Not every boundary condition lands on a face. A line constraint applied to
remove a single rigid-body mode - common in benchmark problems and in
symmetric models generally - has no face to attach to. Constraining a whole
face instead would over-constrain the model and quietly change the answer.

WHY DIRECTIONS ARE COMPARED UNSIGNED
------------------------------------
Gmsh's surface normal and curve tangent directions depend on the underlying
parametrisation and the orientation the OCC kernel assigned during import. Two
imports of the same solid can produce opposite directions for the same
physical entity without anything being wrong. Comparing the axis rather than
the direction (treating n and -n as equal) removes that false-negative source.
The discriminating power comes from centroid and size, which are
orientation-independent.
"""

import json
import math
from pathlib import Path
from typing import Any

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MANIFEST_VERSION = 3


# WINDOWS-UNTESTED [W-014]: project names are reduced to letters, digits and underscore, but reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9) are not rejected | RISK: LOW | VERIFY: on Windows, create projects named con and nul; a clear error results rather than a failed mkdir
def normalise_name(raw: str) -> str:
    """
    Convert a name typed by a person into one safe to use everywhere.

    A tag name becomes a Gmsh physical group name, then a CalculiX node set
    name written into a keyword line. CalculiX set names cannot contain spaces
    or punctuation, so "BOTTOM FACE" would produce an input file the solver
    misreads - quietly, because it parses the line as something else rather
    than failing.

    Spaces and hyphens become underscores, anything else that is not
    alphanumeric is dropped, and the result is upper-cased. Names are also
    awkward to type at a shell prompt when they contain spaces, which is how
    this was noticed.

    Raises:
        PipelineError: If nothing usable survives.
    """
    cleaned = []
    for character in raw.strip():
        if character.isalnum():
            cleaned.append(character)
        elif character in " -_.":
            cleaned.append("_")
    name = "".join(cleaned).strip("_").upper()
    while "__" in name:
        name = name.replace("__", "_")

    if not name:
        raise PipelineError(
            f"The name '{raw}' contains no letters or digits, so it cannot be used "
            f"as a tag name."
        )
    if name[0].isdigit():
        name = f"T_{name}"
    return name

DIM_FACE = 2
DIM_EDGE = 1

_DIM_NAMES = {DIM_EDGE: "edge", DIM_FACE: "face"}


# --------------------------------------------------------------------------- #
# Fingerprint computation
# --------------------------------------------------------------------------- #

def compute_face_fingerprint(gmsh, face_tag: int) -> dict[str, Any]:
    """Compute the geometric fingerprint of a single OCC face."""
    centroid = list(gmsh.model.occ.getCenterOfMass(DIM_FACE, face_tag))
    area = float(gmsh.model.occ.getMass(DIM_FACE, face_tag))

    # Evaluate the normal at the midpoint of the parametric domain. For a
    # planar face this is exact everywhere; for a curved face it is
    # representative.
    lower, upper = gmsh.model.getParametrizationBounds(DIM_FACE, face_tag)
    u_mid = (lower[0] + upper[0]) / 2.0
    v_mid = (lower[1] + upper[1]) / 2.0
    normal = list(gmsh.model.getNormal(face_tag, [u_mid, v_mid]))

    return {
        "dim": DIM_FACE,
        "centroid": [float(c) for c in centroid],
        "size": area,
        "direction": [float(n) for n in normal],
    }


def compute_edge_fingerprint(gmsh, edge_tag: int) -> dict[str, Any]:
    """Compute the geometric fingerprint of a single OCC edge."""
    centroid = list(gmsh.model.occ.getCenterOfMass(DIM_EDGE, edge_tag))
    length = float(gmsh.model.occ.getMass(DIM_EDGE, edge_tag))

    lower, upper = gmsh.model.getParametrizationBounds(DIM_EDGE, edge_tag)
    u_mid = (lower[0] + upper[0]) / 2.0
    derivative = list(gmsh.model.getDerivative(DIM_EDGE, edge_tag, [u_mid]))

    magnitude = math.sqrt(sum(float(d) ** 2 for d in derivative))
    if magnitude == 0.0:
        tangent = [0.0, 0.0, 0.0]
    else:
        tangent = [float(d) / magnitude for d in derivative]

    return {
        "dim": DIM_EDGE,
        "centroid": [float(c) for c in centroid],
        "size": length,
        "direction": tangent,
    }


def compute_fingerprint(gmsh, dim: int, tag: int) -> dict[str, Any]:
    """Dispatch to the fingerprint routine for the given dimension."""
    if dim == DIM_FACE:
        return compute_face_fingerprint(gmsh, tag)
    if dim == DIM_EDGE:
        return compute_edge_fingerprint(gmsh, tag)
    raise PipelineError(
        f"Only faces (dim 2) and edges (dim 1) can be fingerprinted, got dim {dim}."
    )


def list_entities(gmsh, dim: int) -> list[dict[str, Any]]:
    """Return the fingerprint of every entity of the given dimension."""
    entities = []
    for _, tag in gmsh.model.getEntities(dim):
        fingerprint = compute_fingerprint(gmsh, dim, tag)
        fingerprint["tag"] = tag
        entities.append(fingerprint)
    return entities


def list_faces(gmsh) -> list[dict[str, Any]]:
    """Return the fingerprint of every face."""
    return list_entities(gmsh, DIM_FACE)


def list_edges(gmsh) -> list[dict[str, Any]]:
    """Return the fingerprint of every edge."""
    return list_entities(gmsh, DIM_EDGE)


def format_entity_table(entities: list[dict[str, Any]], dim: int) -> str:
    """Render fingerprints as a fixed-width table for visual inspection."""
    size_label = "area" if dim == DIM_FACE else "length"
    dir_label = "normal" if dim == DIM_FACE else "tangent"

    header = (
        f"{'tag':>5}  {'centroid x':>12} {'y':>12} {'z':>12}  "
        f"{size_label:>14}  {dir_label + ' x':>10} {'y':>9} {'z':>9}"
    )
    lines = [header, "-" * len(header)]
    for entity in entities:
        c_x, c_y, c_z = entity["centroid"]
        d_x, d_y, d_z = entity["direction"]
        lines.append(
            f"{entity['tag']:>5}  {c_x:>12.4f} {c_y:>12.4f} {c_z:>12.4f}  "
            f"{entity['size']:>14.4f}  {d_x:>10.4f} {d_y:>9.4f} {d_z:>9.4f}"
        )
    return "\n".join(lines)


def format_face_table(faces: list[dict[str, Any]]) -> str:
    """Render face fingerprints as a table."""
    return format_entity_table(faces, DIM_FACE)


def format_edge_table(edges: list[dict[str, Any]]) -> str:
    """Render edge fingerprints as a table."""
    return format_entity_table(edges, DIM_EDGE)


# --------------------------------------------------------------------------- #
# Manifest persistence
# --------------------------------------------------------------------------- #

def as_members(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Return a tag's members as a list, whatever schema it was written in.

    Version 3 stores a list, because real geometry splits surfaces constantly -
    a fillet turns one conceptual face into three, and a cylindrical face is
    often two halves. Requiring one name per topological entity forced the user
    to invent names for accidents of how the CAD kernel divided the model.

    Versions 1 and 2 stored a single entity inline. Both are still read.
    """
    if "members" in entry:
        return list(entry["members"])
    return [{
        "centroid": entry["centroid"],
        "size": entry["size"],
        "direction": entry["direction"],
    }]


def make_entry(dim: int, members: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a manifest entry from one or more fingerprinted entities."""
    return {
        "dim": int(dim),
        "members": [
            {
                "centroid": [float(v) for v in m["centroid"]],
                "size": float(m["size"]),
                "direction": [float(v) for v in m["direction"]],
            }
            for m in members
        ],
    }


def entry_centroid(entry: dict[str, Any]) -> list[float]:
    """
    Size-weighted centroid of a tag's members.

    A pilot node for a distributing coupling has to sit at the centroid of the
    whole tagged region, not of whichever member happened to be listed first.
    Weighting by area means two halves of a split face give the same answer the
    unsplit face would have.
    """
    members = as_members(entry)
    total = sum(float(m["size"]) for m in members)
    if total <= 0:
        return [float(v) for v in members[0]["centroid"]]
    return [
        sum(float(m["centroid"][axis]) * float(m["size"]) for m in members) / total
        for axis in range(3)
    ]


def entry_size(entry: dict[str, Any]) -> float:
    """Total area or length across a tag's members."""
    return sum(float(m["size"]) for m in as_members(entry))


def save_manifest(path: Path, entries: dict[str, dict[str, Any]], geometry_file: str) -> None:
    """
    Write a tag manifest to disk.

    Args:
        path: Destination, conventionally `<project>/tagging/tag_manifest.json`.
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

    counts: dict[str, int] = {}
    for entry in entries.values():
        name = _DIM_NAMES.get(entry.get("dim", DIM_FACE), "?")
        counts[name] = counts.get(name, 0) + len(as_members(entry))
    summary = ", ".join(f"{count} {name}(s)" for name, count in sorted(counts.items()))
    log.info("Wrote tag manifest (%s) to %s", summary, path)


def _migrate_v1_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a version 1 manifest entry to the current schema.

    Version 1 stored faces only, under the keys `area` and `normal`. Reading is
    migrated in memory; the file on disk is left untouched, because silently
    rewriting a user's manifest is a surprise nobody asked for.
    """
    migrated = dict(entry)
    migrated["dim"] = DIM_FACE
    if "size" not in migrated and "area" in migrated:
        migrated["size"] = migrated.pop("area")
    if "direction" not in migrated and "normal" in migrated:
        migrated["direction"] = migrated.pop("normal")
    return migrated


def load_manifest(path: Path) -> dict[str, Any]:
    """
    Read and validate a tag manifest.

    Raises:
        PipelineError: If the file is missing, malformed, of an unreadable
            version, or recorded under a different unit system.
    """
    path = Path(path)
    if not path.is_file():
        raise PipelineError(
            f"No tag manifest at {path}. Run the tagging step for this project first "
            f"(see docs/SETUP_HUMAN.md, 'Setting up a new part')."
        )

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Tag manifest {path} is not valid JSON: {exc}") from exc

    version = payload.get("manifest_version")
    if version not in (1, 2, MANIFEST_VERSION):
        raise PipelineError(
            f"Tag manifest {path} has version {version}; this pipeline reads "
            f"versions 1 to {MANIFEST_VERSION}."
        )

    if payload.get("unit_system") != cfg.UNIT_SYSTEM:
        raise PipelineError(
            f"Tag manifest {path} was recorded in unit system "
            f"'{payload.get('unit_system')}' but the pipeline is configured for "
            f"'{cfg.UNIT_SYSTEM}'. The stored centroids and sizes are not comparable."
        )

    if not payload.get("tags"):
        raise PipelineError(f"Tag manifest {path} contains no tags.")

    if version == 1:
        log.info(
            "Reading %s as a version 1 manifest: all entries treated as faces. "
            "The file on disk is unchanged.", path.name,
        )
        payload["tags"] = {
            name: _migrate_v1_entry(entry) for name, entry in payload["tags"].items()
        }

    for name, entry in payload["tags"].items():
        if "dim" not in entry:
            raise PipelineError(f"Tag '{name}' in {path} is missing its dimension.")
        if entry["dim"] not in (DIM_EDGE, DIM_FACE):
            raise PipelineError(
                f"Tag '{name}' in {path} has dim {entry['dim']}; only 1 and 2 are valid."
            )
        members = as_members(entry) if ("members" in entry or "centroid" in entry) else []
        if not members:
            raise PipelineError(f"Tag '{name}' in {path} identifies no entity.")
        for member in members:
            missing = [k for k in ("centroid", "size", "direction") if k not in member]
            if missing:
                raise PipelineError(
                    f"Tag '{name}' in {path} is missing field(s): {', '.join(missing)}"
                )

    return payload


# --------------------------------------------------------------------------- #
# Resolution
# --------------------------------------------------------------------------- #

def _unsigned_angle_deg(a: list[float], b: list[float]) -> float:
    """Angle in degrees between two vectors, treating v and -v as identical."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 180.0
    cos_theta = max(-1.0, min(1.0, abs(dot) / (mag_a * mag_b)))
    return math.degrees(math.acos(cos_theta))


def _distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _size_tolerance(dim: int) -> float:
    return cfg.FP_AREA_REL_TOL if dim == DIM_FACE else cfg.FP_LENGTH_REL_TOL


def _candidate_report(name: str, stored: dict[str, Any], candidates: list[dict[str, Any]]) -> str:
    """Build a diagnostic table of the closest candidates for a failed match."""
    dim = stored["dim"]
    size_label = "area" if dim == DIM_FACE else "length"
    closest = sorted(candidates, key=lambda e: _distance(stored["centroid"], e["centroid"]))[:5]

    lines = [
        f"Closest {_DIM_NAMES[dim]} candidates for tag '{name}' "
        f"(stored centroid {[round(v, 4) for v in stored['centroid']]}, "
        f"{size_label} {stored['size']:.4f}):",
        f"  {'tag':>5}  {'centroid dist':>14}  {size_label + ' rel diff':>16}  {'angle':>10}",
    ]
    for entity in closest:
        dist = _distance(stored["centroid"], entity["centroid"])
        size_diff = abs(entity["size"] - stored["size"]) / max(stored["size"], 1e-12)
        angle = _unsigned_angle_deg(stored["direction"], entity["direction"])
        lines.append(f"  {entity['tag']:>5}  {dist:>14.6f}  {size_diff:>16.6f}  {angle:>9.4f}d")
    return "\n".join(lines)


def resolve_tags(
    gmsh, manifest: dict[str, Any], allow_ambiguous: bool = False
) -> dict[str, tuple[int, list[int]]]:
    """
    Re-match every fingerprint in the manifest against the current topology.

    Args:
        gmsh: Initialised Gmsh module with the geometry imported and synchronised.
        manifest: Manifest payload as returned by `load_manifest`.
        allow_ambiguous: Debugging escape hatch. If True, an ambiguous match
            selects the closest candidate and logs a warning instead of
            raising. A zero-candidate match always raises regardless.

    Returns:
        Mapping of tag name to (dimension, list of topological tags). A tag may
        cover several entities, since real geometry splits surfaces and the
        divisions are an accident of the CAD kernel rather than anything the
        user chose.

    Raises:
        PipelineError: If any member fails to resolve to exactly one entity.
    """
    by_dim: dict[int, list[dict[str, Any]]] = {}
    resolved: dict[str, tuple[int, list[int]]] = {}

    for name, entry in manifest["tags"].items():
        dim = int(entry["dim"])
        if dim not in by_dim:
            by_dim[dim] = list_entities(gmsh, dim)
            if not by_dim[dim]:
                raise PipelineError(
                    f"The imported geometry contains no entities of dimension {dim}, "
                    f"but tag '{name}' requires one."
                )

        members = as_members(entry)
        chosen_tags: list[int] = []
        size_tol = _size_tolerance(dim)

        for member_index, stored in enumerate(members):
            label = name if len(members) == 1 else f"{name}[{member_index + 1}]"
            candidates = []
            for entity in by_dim[dim]:
                if entity["tag"] in chosen_tags:
                    continue
                dist = _distance(stored["centroid"], entity["centroid"])
                if dist > cfg.FP_CENTROID_TOL:
                    continue
                size_diff = abs(entity["size"] - stored["size"]) / max(stored["size"], 1e-12)
                if size_diff > size_tol:
                    continue
                angle = _unsigned_angle_deg(stored["direction"], entity["direction"])
                if angle > cfg.FP_NORMAL_ANGLE_TOL_DEG:
                    continue
                candidates.append((dist, entity))

            if not candidates:
                raise PipelineError(
                    f"Fingerprint '{label}' matched no {_DIM_NAMES[dim]} in the current "
                    f"geometry.\nTolerances: centroid {cfg.FP_CENTROID_TOL} mm, "
                    f"size {size_tol:.1%}, direction {cfg.FP_NORMAL_ANGLE_TOL_DEG} deg.\n"
                    + _candidate_report(label, stored, by_dim[dim])
                    + "\n\nThe geometry has changed, or the manifest belongs to a different "
                      "part. Re-run the tagging step rather than loosening tolerances."
                )

            if len(candidates) > 1:
                tags = [entity["tag"] for _, entity in candidates]
                if not allow_ambiguous:
                    raise PipelineError(
                        f"Fingerprint '{label}' matched {len(candidates)} "
                        f"{_DIM_NAMES[dim]}s: {tags}.\nThe pipeline will not guess which "
                        f"one carries the boundary condition. Tighten the tolerances in "
                        f"core/pipeline_config.py, or re-tag this geometry with a more "
                        f"distinctive entity.\n"
                        + _candidate_report(label, stored, by_dim[dim])
                    )
                log.warning(
                    "Fingerprint '%s' is ambiguous (%d candidates: %s). allow_ambiguous "
                    "is set, so the closest candidate is being used. THIS RESULT IS NOT "
                    "TRUSTWORTHY - use for debugging only.",
                    label, len(candidates), tags,
                )

            candidates.sort(key=lambda item: item[0])
            chosen_tags.append(candidates[0][1]["tag"])

        resolved[name] = (dim, chosen_tags)
        total = entry_size(entry)
        log.info(
            "Resolved tag '%s' -> %s %s (%d %s, total size %.4f)",
            name, _DIM_NAMES[dim], chosen_tags, len(chosen_tags),
            _DIM_NAMES[dim] + ("s" if len(chosen_tags) != 1 else ""), total,
        )

    return resolved
