"""
Geometric-criteria tagging: name an entity by what it looks like, not by
clicking it or looking up its topological ID.

HOW THIS FITS THE OTHER TWO TAGGING PATHS
------------------------------------------
tagging/interactive.py tags by clicking in the Gmsh GUI. tagging/pick.py
tags by topological entity number, read off a printed table. Both call
fingerprint.make_entry() to turn a chosen entity into a manifest entry, and
neither is touched by this module.

This module is a third, additive path: instead of a click or an integer ID,
the caller supplies a small set of geometric criteria (a normal or tangent
direction, a size range, proximity to a point) and this module finds the
live entity or entities that satisfy all of them, using the exact same
fingerprints fingerprint.list_faces()/list_edges() already compute. A single
match is tagged through fingerprint.make_entry(), exactly as pick.py would.

WHY AMBIGUITY IS NEVER AUTO-RESOLVED
-------------------------------------
This pipeline is a dumb, deterministic, git-trackable tool. When several
entities satisfy the same criteria (e.g. more than one +Z-facing face), a
choice of "which one is physically correct" is domain reasoning that belongs
to whoever is calling this module - a human or an agent - not a built-in
tiebreaker guessing "biggest wins" or "highest wins" on their behalf. A
tiebreaker like that would silently tag the wrong face exactly the way a
misclick already can, but without the visual confirmation a click-to-tag
session gives the person doing it. So an ambiguous match raises, with the
full fingerprint of every candidate, and the caller either tightens the
criteria or names a specific candidate directly.

WHY THIS MODULE RE-COMPUTES FINGERPRINTS RATHER THAN READING THE MANIFEST
---------------------------------------------------------------------------
The manifest records what was already tagged. Criteria-based resolution is
about finding something not yet tagged, so it must look at the live geometry
- the same reasoning that makes fingerprint.resolve_tags() re-match against
current topology rather than trust a stored tag number.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from core.logging_setup import PipelineError, get_logger, setup_logging
from meshing import gmsh_import
from tagging import fingerprint

log = get_logger(__name__)


def _find_step_file(project_dir: Path) -> Path:
    """Locate the project's one geometry file, same convention as pick.py."""
    geometry_dir = project_dir / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*")
        if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(f"No .step or .stp file found in {geometry_dir}")
    if len(step_files) > 1:
        raise PipelineError(
            f"Multiple STEP files found in {geometry_dir}: "
            f"{[p.name for p in step_files]}. A project holds exactly one geometry."
        )
    return step_files[0]


def _matches_direction(entity: dict[str, Any], criteria: dict[str, Any], key: str) -> bool:
    """Check a direction criterion (normal for faces, direction for edges)."""
    if key not in criteria:
        return True
    target = criteria[key]
    tolerance = criteria.get("tolerance_deg")
    if tolerance is None:
        raise PipelineError(
            f"Criteria key '{key}' requires 'tolerance_deg' alongside it."
        )
    angle = fingerprint._unsigned_angle_deg(target, entity["direction"])
    return angle <= float(tolerance)


def _matches_size(entity: dict[str, Any], criteria: dict[str, Any]) -> bool:
    """Check size_min / size_max, either or both optional."""
    size = entity["size"]
    size_min = criteria.get("size_min")
    size_max = criteria.get("size_max")
    if size_min is not None and size < float(size_min):
        return False
    if size_max is not None and size > float(size_max):
        return False
    return True


def _matches_centroid_near(entity: dict[str, Any], criteria: dict[str, Any]) -> bool:
    """Check centroid_near + radius, both required together."""
    if "centroid_near" not in criteria:
        return True
    point = criteria["centroid_near"]
    radius = criteria.get("radius")
    if radius is None:
        raise PipelineError(
            "Criteria key 'centroid_near' requires 'radius' alongside it."
        )
    distance = fingerprint._distance(point, entity["centroid"])
    return distance <= float(radius)


def _direction_key(dim: int) -> str:
    """The criteria key that names a direction, matching fingerprint.py's
    own terminology: a face's fingerprint direction is a normal, an edge's
    is a tangent - but the criteria dict for edges asks for 'direction'
    (matching the prompt's own wording and interactive.py's edge/curve
    naming) rather than 'tangent', since 'direction' is the field this
    module's criteria use uniformly and fingerprint.py's own stored field
    for both dims is already named "direction" internally."""
    return "normal" if dim == fingerprint.DIM_FACE else "direction"


def _entity_matches(entity: dict[str, Any], dim: int, criteria: dict[str, Any]) -> bool:
    return (
        _matches_direction(entity, criteria, _direction_key(dim))
        and _matches_size(entity, criteria)
        and _matches_centroid_near(entity, criteria)
    )


def _format_candidate(entity: dict[str, Any]) -> str:
    return (
        f"tag={entity['tag']}  centroid={[round(v, 4) for v in entity['centroid']]}  "
        f"size={entity['size']:.4f}  direction={[round(v, 4) for v in entity['direction']]}"
    )


def resolve_by_criteria(
    project_dir: Path, dim: int, criteria: dict[str, Any]
) -> dict[str, Any]:
    """
    Find the live entity matching a set of geometric criteria.

    Args:
        project_dir: Project root, same argument pick.py's CLI takes.
        dim: fingerprint.DIM_FACE (2) or fingerprint.DIM_EDGE (1).
        criteria: Plain dict, all keys optional but ANDed together when more
            than one is given:
                "normal" / "direction": a 3-component vector (use "normal"
                    for faces, "direction" for edges, matching
                    fingerprint.py's own per-dimension field naming), plus
                    required "tolerance_deg": max angular deviation, degrees,
                    treating the axis as unsigned (v and -v match equally),
                    the same comparison fingerprint.resolve_tags() already
                    uses.
                "size_min" / "size_max": inclusive bounds on area (faces) or
                    length (edges). Either may be omitted.
                "centroid_near" + "radius": a 3-component point and a
                    distance; matches entities whose centroid falls within
                    that radius.

    Returns:
        The single matching entity's fingerprint dict (as returned by
        fingerprint.list_faces()/list_edges(), including its "tag").

    Raises:
        PipelineError: If zero entities match, if more than one matches (the
            message lists full fingerprint data for every candidate), or if
            a criterion is given without its required companion.
    """
    if dim not in (fingerprint.DIM_FACE, fingerprint.DIM_EDGE):
        raise PipelineError(
            f"Only faces (dim {fingerprint.DIM_FACE}) and edges "
            f"(dim {fingerprint.DIM_EDGE}) can be resolved, got dim {dim}."
        )
    if not criteria:
        raise PipelineError(
            "No criteria given. At least one of 'normal'/'direction', "
            "'size_min'/'size_max', or 'centroid_near' is required."
        )

    project_dir = Path(project_dir)
    step_path = _find_step_file(project_dir)
    gmsh = gmsh_import.import_step(step_path)
    try:
        entities = (
            fingerprint.list_faces(gmsh) if dim == fingerprint.DIM_FACE
            else fingerprint.list_edges(gmsh)
        )
    finally:
        gmsh_import.finalize_gmsh()

    matches = [e for e in entities if _entity_matches(e, dim, criteria)]

    if not matches:
        raise PipelineError(
            f"No {fingerprint._DIM_NAMES[dim]} matched criteria {criteria}.\n"
            f"{len(entities)} {fingerprint._DIM_NAMES[dim]}(s) were checked "
            f"in {step_path.name} and none satisfied every given criterion."
        )

    if len(matches) > 1:
        lines = [
            f"{len(matches)} {fingerprint._DIM_NAMES[dim]}(s) matched criteria "
            f"{criteria} - refusing to guess which one is correct. Add tighter "
            f"criteria, or tag the specific entity directly by its topological "
            f"tag (see tagging/pick.py) using the tag number shown below.",
            "",
        ]
        lines.extend(f"  {_format_candidate(entity)}" for entity in matches)
        raise PipelineError("\n".join(lines))

    return matches[0]


def tag_by_criteria(project_dir: Path, name: str, dim: int, criteria: dict[str, Any]) -> None:
    """
    Resolve a single entity by criteria and record it under a name, updating
    the project's tag manifest exactly as tagging/pick.py would.

    Raises:
        PipelineError: Propagated from resolve_by_criteria() (zero or
            multiple matches), or if the manifest already has a tag by this
            name.
    """
    project_dir = Path(project_dir)
    name = fingerprint.normalise_name(name)

    manifest_path = project_dir / "tagging" / "tag_manifest.json"
    existing_entries: dict[str, Any] = {}
    if manifest_path.is_file():
        existing_entries = fingerprint.load_manifest(manifest_path)["tags"]
    if name in existing_entries:
        raise PipelineError(
            f"Tag name '{name}' already exists in {manifest_path}. Choose a "
            f"different name, or edit the manifest directly to remove it first."
        )

    entity = resolve_by_criteria(project_dir, dim, criteria)
    member = {k: entity[k] for k in ("centroid", "size", "direction")}
    entries = dict(existing_entries)
    entries[name] = fingerprint.make_entry(dim, [member])

    step_path = _find_step_file(project_dir)
    fingerprint.save_manifest(manifest_path, entries, geometry_file=step_path.name)
    log.info(
        "Tagged '%s' -> %s %s by criteria, centroid %s, size %.4f",
        name, fingerprint._DIM_NAMES[dim], entity["tag"],
        [round(v, 3) for v in entity["centroid"]], entity["size"],
    )


def main(argv: list[str] | None = None) -> int:
    import json

    parser = argparse.ArgumentParser(
        description="Tag a geometric entity by criteria instead of clicking or an ID."
    )
    parser.add_argument("project_dir", type=Path, help="Path to the project directory.")
    parser.add_argument(
        "--dim", required=True, choices=("face", "edge"),
        help="Kind of entity to search.",
    )
    parser.add_argument(
        "--criteria", required=True,
        help='Criteria as a JSON object, e.g. \'{"normal": [0,0,1], '
             '"tolerance_deg": 5}\'.',
    )
    parser.add_argument(
        "--tag", metavar="NAME",
        help="If given, record the single resolved match under this name, "
             "writing the manifest exactly as tagging.pick would. Without "
             "it, the match (or the ambiguity report) is only printed.",
    )
    args = parser.parse_args(argv)

    setup_logging()

    dim = fingerprint.DIM_FACE if args.dim == "face" else fingerprint.DIM_EDGE
    try:
        criteria = json.loads(args.criteria)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"--criteria is not valid JSON: {exc}") from exc

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    if args.tag:
        tag_by_criteria(project_dir, args.tag, dim, criteria)
        print(f"\nTagged '{fingerprint.normalise_name(args.tag)}'. "
              f"Manifest written: {project_dir / 'tagging' / 'tag_manifest.json'}\n")
    else:
        entity = resolve_by_criteria(project_dir, dim, criteria)
        print(f"\nMatched: {_format_candidate(entity)}\n")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\nPIPELINE ERROR\n{exc}\n", file=sys.stderr)
        sys.exit(1)
