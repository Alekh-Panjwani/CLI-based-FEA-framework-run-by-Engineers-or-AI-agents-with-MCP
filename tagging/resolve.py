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

WHY A FACE NORMAL IS COMPARED SIGNED HERE, WHEN FINGERPRINT.PY COMPARES UNSIGNED
----------------------------------------------------------------------------------
fingerprint.resolve_tags() re-matches ONE already-tagged face against a
re-imported copy of the same geometry, where the CAD kernel may have flipped
the parametrisation, so it compares the normal as an axis (n and -n equal) and
leans on centroid and size to discriminate. This module asks a different
question: "which face points +Z", where a +Z face and a -Z face of the same
part are two genuinely different faces and must not match each other. For a
FACE, the "normal" criterion is therefore compared against the face's OUTWARD
normal (pointing out of the solid), signed. Gmsh's raw normal is not
trusted to be outward: for each face that survives the other criteria, the
outward direction is established by probing just off the surface on both
sides and asking Gmsh which side is inside the solid, and the raw normal is
flipped if necessary. If that cannot be established (no solid volume, or the
probes disagree) the module raises rather than guessing. An EDGE tangent has
no physical sign, so edge "direction" criteria remain unsigned. The stored
manifest is unchanged: tag_by_criteria() still records the raw fingerprint
direction exactly as before, so every later fingerprint re-match behaves as it
always has.

WHY THIS MODULE RE-COMPUTES FINGERPRINTS RATHER THAN READING THE MANIFEST
---------------------------------------------------------------------------
The manifest records what was already tagged. Criteria-based resolution is
about finding something not yet tagged, so it must look at the live geometry
- the same reasoning that makes fingerprint.resolve_tags() re-match against
current topology rather than trust a stored tag number.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from core import json_stdout, run_layout, tagging_json
from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger, setup_logging
from meshing import gmsh_import
from tagging import fingerprint
from tagging import run_record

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


_OUTWARD_PROBE_FRACTIONS = (0.2, 0.35, 0.5, 0.65, 0.8)
_OUTWARD_PROBE_EPS_REL = 1e-4


def _signed_angle_deg(a: list[float], b: list[float]) -> float:
    """Angle in degrees between two vectors, keeping their sign: a vector and
    its exact opposite are 180 degrees apart (unlike
    fingerprint._unsigned_angle_deg, which reports 0)."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 180.0
    cos_theta = max(-1.0, min(1.0, dot / (mag_a * mag_b)))
    return math.degrees(math.acos(cos_theta))


def _outward_sign(gmsh, face_tag: int) -> int:
    """
    Return +1 if Gmsh's raw normal for this face points out of the solid, or
    -1 if it points into it.

    The raw normal is probed, not trusted. A grid of points on the face's
    parametric domain is sampled; at each one, a point a tiny distance along
    the raw normal and a point the same distance against it are tested with
    gmsh.model.isInside(). A sample where both points fall on the same side
    (the grid point landed outside a trimmed face, for example inside a
    hole's footprint) carries no information and is skipped. The answer is
    accepted only when every informative sample agrees.

    Raises:
        PipelineError: If the geometry has no solid volume, or no sample is
            informative, or the informative samples disagree.
    """
    volumes = [tag for _, tag in gmsh.model.getEntities(3)]
    if not volumes:
        raise PipelineError(
            f"Face {face_tag} cannot be given an outward direction: the imported "
            f"geometry contains no solid volume, so 'inside' is undefined. A "
            f"'normal' criterion needs a solid; tag this face by its "
            f"topological tag instead (see tagging/pick.py)."
        )

    x_min, y_min, z_min, x_max, y_max, z_max = gmsh.model.getBoundingBox(-1, -1)
    diagonal = math.sqrt(
        (x_max - x_min) ** 2 + (y_max - y_min) ** 2 + (z_max - z_min) ** 2
    )
    eps = _OUTWARD_PROBE_EPS_REL * diagonal

    lower, upper = gmsh.model.getParametrizationBounds(2, face_tag)
    outward = 0
    inward = 0
    for frac_u in _OUTWARD_PROBE_FRACTIONS:
        for frac_v in _OUTWARD_PROBE_FRACTIONS:
            uv = [
                lower[0] + frac_u * (upper[0] - lower[0]),
                lower[1] + frac_v * (upper[1] - lower[1]),
            ]
            point = [float(c) for c in gmsh.model.getValue(2, face_tag, uv)]
            normal = [float(c) for c in gmsh.model.getNormal(face_tag, uv)]
            plus = [p + eps * n for p, n in zip(point, normal)]
            minus = [p - eps * n for p, n in zip(point, normal)]
            inside_plus = any(gmsh.model.isInside(3, v, plus) == 1 for v in volumes)
            inside_minus = any(gmsh.model.isInside(3, v, minus) == 1 for v in volumes)
            if inside_plus == inside_minus:
                continue
            if inside_plus:
                inward += 1
            else:
                outward += 1

    if outward and not inward:
        return 1
    if inward and not outward:
        return -1
    raise PipelineError(
        f"Could not establish which way face {face_tag} points out of the solid "
        f"({outward} probe(s) said outward, {inward} said inward). Refusing to "
        f"guess a signed normal. Tag this face by its topological tag instead "
        f"(see tagging/pick.py)."
    )


def _add_outward_normals(gmsh, faces: list[dict[str, Any]]) -> None:
    """Attach an 'outward_normal' (raw direction, flipped if needed) to each
    face dict, in place."""
    for face in faces:
        sign = _outward_sign(gmsh, face["tag"])
        face["outward_normal"] = [sign * float(v) for v in face["direction"]]


def _matches_direction(
    entity: dict[str, Any], criteria: dict[str, Any], key: str, signed: bool = False
) -> bool:
    """
    Check a direction criterion (normal for faces, direction for edges).

    With signed=False the axis is compared (v and -v match equally), which is
    the cheap first-pass filter. With signed=True the entity's
    'outward_normal' is compared and a vector and its opposite do NOT match;
    this is used for faces only, once outward normals have been attached.
    """
    if key not in criteria:
        return True
    target = criteria[key]
    tolerance = criteria.get("tolerance_deg")
    if tolerance is None:
        raise PipelineError(
            f"Criteria key '{key}' requires 'tolerance_deg' alongside it."
        )
    if signed:
        if "outward_normal" not in entity:
            raise PipelineError(
                f"Internal error: face {entity.get('tag')} reached the signed "
                f"normal comparison without an outward normal."
            )
        angle = _signed_angle_deg(target, entity["outward_normal"])
    else:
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


_COMMON_CRITERIA_KEYS = ("tolerance_deg", "size_min", "size_max", "centroid_near", "radius")
_VECTOR_KEYS = ("normal", "direction", "centroid_near")


def criteria_keys(dim: int) -> tuple[str, ...]:
    """Every criteria key the matcher below reads for this dim (_matches_direction, _matches_size,
    _matches_centroid_near): the direction key of the dim and the five common ones. A key outside
    this set is dropped silently by the matcher; check_criteria() refuses it."""
    return (_direction_key(dim), *_COMMON_CRITERIA_KEYS)


def check_criteria(dim: int, criteria: dict[str, Any]) -> None:
    """The strict reading of a criteria object, used by the --json form (the human form is left as
    it was). Raises PipelineError for: a key that is not a criterion of this dim (the matcher would
    ignore it, and "direction" on a face would then be answered as if it had been met); a vector
    that is not a list of exactly 3 numbers (the matcher would shorten it silently); a value that is
    not a finite number; a key given without its companion, in either direction."""
    name = fingerprint._DIM_NAMES[dim]
    allowed = criteria_keys(dim)
    for key in criteria:
        if key not in allowed:
            raise PipelineError(
                f"'{key}' is not a criterion for a {name}; it would be ignored, so it is refused. "
                f"The criteria of a {name} are: {', '.join(allowed)}."
            )

    def is_number(value) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))

    for key, value in criteria.items():
        if key in _VECTOR_KEYS:
            if not isinstance(value, list) or len(value) != 3 or not all(map(is_number, value)):
                raise PipelineError(
                    f"Criteria key '{key}' must be a list of exactly 3 finite numbers [x, y, z], "
                    f"got {value!r}."
                )
        elif not is_number(value):
            raise PipelineError(f"Criteria key '{key}' must be a finite number, got {value!r}.")

    direction = _direction_key(dim)
    for key, companion in ((direction, "tolerance_deg"), ("centroid_near", "radius")):
        if key in criteria and companion not in criteria:
            raise PipelineError(f"Criteria key '{key}' requires '{companion}' alongside it.")
        if companion in criteria and key not in criteria:
            raise PipelineError(
                f"Criteria key '{companion}' has no effect without '{key}'; it is refused rather "
                f"than ignored."
            )


def _entity_matches(
    entity: dict[str, Any], dim: int, criteria: dict[str, Any], signed: bool = False
) -> bool:
    """signed applies to a face's normal only; an edge direction is always
    compared unsigned."""
    return (
        _matches_direction(
            entity, criteria, _direction_key(dim),
            signed=(signed and dim == fingerprint.DIM_FACE),
        )
        and _matches_size(entity, criteria)
        and _matches_centroid_near(entity, criteria)
    )


def _format_candidate(entity: dict[str, Any]) -> str:
    """For a face that has been given an outward normal, the OUTWARD normal is
    shown, since that is what a 'normal' criterion is compared against."""
    direction = entity.get("outward_normal", entity["direction"])
    return (
        f"tag={entity['tag']}  centroid={[round(v, 4) for v in entity['centroid']]}  "
        f"size={entity['size']:.4f}  direction={[round(v, 4) + 0.0 for v in direction]}"
    )


def find_candidates(project_dir: Path, dim: int, criteria: dict[str, Any]) -> dict[str, Any]:
    """The matching itself, as data: every live entity of this dim that meets ALL the criteria.
    Reads the geometry and writes nothing. Raises PipelineError only when the search cannot be
    made (wrong dim, no criteria, no geometry, a criterion without its companion, an outward
    direction that cannot be established): zero or several matches are NOT an error here.

    Returns {"geometry_file": the STEP file's name, "checked": how many entities were looked at,
    "matches": the entities that meet every criterion (faces carry "outward_normal" when the
    criteria hold "normal"), "signed_faces": whether the signed face normal was compared,
    "axis_matches": the entities that met everything with the normal compared as an axis only}."""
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
    signed_faces = dim == fingerprint.DIM_FACE and "normal" in criteria
    try:
        entities = (
            fingerprint.list_faces(gmsh) if dim == fingerprint.DIM_FACE
            else fingerprint.list_edges(gmsh)
        )
        # First pass: axis only (unsigned) plus every other criterion. This is
        # a superset of the final answer, so it can only shrink the set of
        # faces that need the more expensive outward-normal probe.
        axis_matches = [e for e in entities if _entity_matches(e, dim, criteria)]
        if signed_faces:
            _add_outward_normals(gmsh, axis_matches)
    finally:
        gmsh_import.finalize_gmsh()

    if signed_faces:
        matches = [
            e for e in axis_matches if _entity_matches(e, dim, criteria, signed=True)
        ]
    else:
        matches = axis_matches
    return {"geometry_file": step_path.name, "checked": len(entities), "matches": matches,
            "signed_faces": signed_faces, "axis_matches": axis_matches}


def _no_match_message(found: dict[str, Any], dim: int, criteria: dict[str, Any]) -> str:
    """The text for zero matches (the one wording, for the human error and the --json message)."""
    message = (
        f"No {fingerprint._DIM_NAMES[dim]} matched criteria {criteria}.\n"
        f"{found['checked']} {fingerprint._DIM_NAMES[dim]}(s) were checked "
        f"in {found['geometry_file']} and none satisfied every given criterion."
    )
    if found["signed_faces"] and found["axis_matches"]:
        lines = [
            f"  {_format_candidate(entity)}" for entity in found["axis_matches"]
        ]
        message += (
            f"\n{len(found['axis_matches'])} face(s) satisfy every other criterion and "
            f"lie along the requested axis, but their OUTWARD normal points "
            f"the opposite way (a 'normal' criterion is signed for faces). "
            f"If the opposite side was intended, negate the vector:\n"
            + "\n".join(lines)
        )
    return message


def _ambiguous_message(matches: list[dict[str, Any]], dim: int, criteria: dict[str, Any]) -> str:
    """The text for several matches (the one wording, for the human error and the --json message)."""
    lines = [
        f"{len(matches)} {fingerprint._DIM_NAMES[dim]}(s) matched criteria "
        f"{criteria} - refusing to guess which one is correct. Add tighter "
        f"criteria, or tag the specific entity directly by its topological "
        f"tag (see tagging/pick.py) using the tag number shown below.",
        "",
    ]
    lines.extend(f"  {_format_candidate(entity)}" for entity in matches)
    return "\n".join(lines)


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
                    required "tolerance_deg": max angular deviation, degrees.
                    For faces, "normal" is compared SIGNED against the face's
                    outward normal (out of the solid): [0,0,1] matches a
                    +Z-facing face and NOT a -Z-facing one. For edges,
                    "direction" is compared unsigned (a tangent has no
                    physical sign): v and -v match equally.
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
    found = find_candidates(project_dir, dim, criteria)
    matches = found["matches"]
    if not matches:
        raise PipelineError(_no_match_message(found, dim, criteria))
    if len(matches) > 1:
        raise PipelineError(_ambiguous_message(matches, dim, criteria))
    return matches[0]


def tag_by_criteria(project_dir: Path, run_dir: Path, name: str, dim: int,
                    criteria: dict[str, Any]) -> None:
    """
    Resolve a single entity by criteria and record it under a name, updating
    the run's tag manifest exactly as tagging/pick.py would. A run that has
    results is refused.

    Raises:
        PipelineError: Propagated from resolve_by_criteria() (zero or
            multiple matches), or if the manifest already has a tag by this
            name.
    """
    project_dir = Path(project_dir)
    run_dir = Path(run_dir)
    run_record.refuse_tag_edit_if_results(run_dir)
    name = fingerprint.normalise_name(name)

    manifest_path = run_layout.manifest_file(run_dir)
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


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument(
        "--run", default=None, metavar="NAME",
        help="The run whose manifest --tag adds to. Required with --tag; the run must exist "
             "(it has a run_config.py).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    setup_logging()

    dim = fingerprint.DIM_FACE if args.dim == "face" else fingerprint.DIM_EDGE
    # The ONE reader of a criteria text (core/tagging_json.py): its depth rule is the first test of
    # the value, here as under --json. A criteria nested too deep stops with the rule's own sentence.
    try:
        criteria = tagging_json.read_criteria_text(args.criteria)
    except tagging_json.CriteriaTooDeep as exc:
        raise PipelineError(str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise PipelineError(f"--criteria is not valid JSON: {exc}") from exc

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    if args.tag:
        run_dir = run_record.target_run_dir(project_dir, args.run)
        tag_by_criteria(project_dir, run_dir, args.tag, dim, criteria)
        print(f"\nTagged '{fingerprint.normalise_name(args.tag)}'. "
              f"Manifest written: {run_layout.manifest_file(run_dir)}\n")
    else:
        entity = resolve_by_criteria(project_dir, dim, criteria)
        print(f"\nMatched: {_format_candidate(entity)}\n")

    return 0


def json_body(argv: list[str]) -> dict:
    """The body of `python -m tagging.resolve <project_dir> --dim face|edge --criteria JSON --json`
    (the schema is the docstring of core/tagging_json.build_resolve_body). Read-only by
    construction: it calls find_candidates() and returns; no line of it reaches tag_by_criteria or a
    manifest writer. --tag is refused on the PARSED argument (args.tag), so every spelling argparse
    accepts is refused. ok / ambiguous / no_match come from the number of candidates. The criteria
    text is read by tagging_json.read_criteria_text(): a criteria nested too deep is status error
    with that rule's sentence and `criteria` null, so no body ever echoes such a value."""
    build = tagging_json.build_resolve_body
    args, refused = json_stdout.parse(build_parser(), json_stdout.without_flag(argv))
    if refused is not None:
        return build(tagging_json.USAGE_ERROR, 2, refused)
    if args.tag is not None:
        return build(tagging_json.USAGE_ERROR, 2,
                     "--json only searches the geometry (read-only): it is refused together with "
                     "--tag. Nothing was read and nothing was written. Record the tag without "
                     "--json.")
    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        return build(tagging_json.UNKNOWN_PROJECT, 1,
                     f"Project directory does not exist: {project_dir}", dim=args.dim)
    facts = {"project_dir": str(project_dir), "dim": args.dim}

    def error(message: str) -> dict:
        return build(tagging_json.ERROR, 1, message, **facts)

    if cfg.OCC_TARGET_UNIT.upper() != tagging_json.UNITS.upper():
        return error(f"The geometry is imported in {cfg.OCC_TARGET_UNIT} but the --json body states "
                     f"{tagging_json.UNITS}: the numbers are not written under a wrong unit.")
    try:
        criteria = tagging_json.read_criteria_text(args.criteria)
    except tagging_json.CriteriaTooDeep as exc:     # a ValueError too: it stands BEFORE the next clause
        return error(str(exc))
    except ValueError as exc:
        return error(f"--criteria is not valid JSON: {exc}")
    if not isinstance(criteria, dict):
        return error(f"--criteria must be a JSON object such as "
                     f"{{\"normal\": [0,0,1], \"tolerance_deg\": 5}}, got {criteria!r}.")
    dim = fingerprint.DIM_FACE if args.dim == "face" else fingerprint.DIM_EDGE
    facts["criteria"] = criteria
    setup_logging()
    try:
        check_criteria(dim, criteria)
        facts["geometry_file"] = _find_step_file(project_dir).name
        found = find_candidates(project_dir, dim, criteria)
    except PipelineError as exc:
        return error(str(exc))

    matches = found["matches"]
    facts.update(candidates=matches, checked=found["checked"])
    if len(matches) == 1:
        return build(tagging_json.OK, 0, "", match=matches[0], **facts)
    if not matches:
        return build(tagging_json.NO_MATCH, 1, _no_match_message(found, dim, criteria), **facts)
    return build(tagging_json.AMBIGUOUS, 1, _ambiguous_message(matches, dim, criteria), **facts)


def json_process(argv: list[str]) -> int:
    """The whole `python -m tagging.resolve ... --json` process (stdout is one JSON object)."""
    return json_stdout.run_process(
        lambda: json_body(argv),
        lambda message: tagging_json.build_resolve_body(tagging_json.ERROR, 1, message),
        tagging_json.dumps)


if __name__ == "__main__":
    if json_stdout.requested(sys.argv[1:]):
        sys.exit(json_process(sys.argv[1:]))
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\nPIPELINE ERROR\n{exc}\n", file=sys.stderr)
        sys.exit(1)
