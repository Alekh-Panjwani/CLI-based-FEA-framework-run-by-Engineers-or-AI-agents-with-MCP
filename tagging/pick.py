"""
First-time face identification for a new project.

This is the manual half of the tagging strategy. It is run once per geometry.
Afterwards, `meshing/tag_resolution.py` re-matches the stored fingerprints
automatically on every run.

Usage
-----
Step 1 - inspect the geometry and see every face:

    python -m tagging.pick projects/beam_cantilever --list

Step 2 - record the chosen faces against human-readable names:

    python -m tagging.pick projects/beam_cantilever \\
        --tag FIXED_END=1 --tag LOAD_FACE=2

Tag names are upper-cased automatically, because they become Gmsh physical
group names and are looked up by name inside CalculiX.
"""

import argparse
import sys
from pathlib import Path

from core import json_stdout, run_layout, tagging_json
from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger, setup_logging
from meshing import gmsh_import
from tagging import fingerprint
from tagging import run_record

log = get_logger(__name__)


def _find_step_file(project_dir: Path) -> Path:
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


def build_entries(faces: list[dict], edges: list[dict], tag_args: list[str],
                  tag_edge_args: list[str]) -> dict[str, dict]:
    """The manifest entries for tags given the way the coordinate route takes them: "NAME=3" or
    "NAME=3,7" (faces, option --tag) and the same for edges (option --tag-edge). faces and edges
    are the lists of fingerprint.list_faces / list_edges. Raises PipelineError for a malformed
    item, a repeated name or an entity number that does not exist. The one place that turns tag
    numbers into entries: tagging.pick, the headless run creation and the tests all use it."""
    faces_by_tag = {f["tag"]: f for f in faces}
    edges_by_tag = {e["tag"]: e for e in edges}
    entries: dict[str, dict] = {}

    def record(items: list[str], by_tag: dict, option: str, kind: str) -> None:
        for item in items:
            if "=" not in item:
                raise PipelineError(f"{option} expects NAME=TAG, got '{item}'")
            name, raw_tag = item.split("=", 1)
            name = fingerprint.normalise_name(name)
            if name in entries:
                raise PipelineError(
                    f"Tag name '{name}' was given more than once. To cover several "
                    f"entities with one name, list them together: {option} "
                    f"{name}=3,7"
                )

            members = []
            chosen: list[int] = []
            for piece in raw_tag.split(","):
                piece = piece.strip()
                try:
                    entity_tag = int(piece)
                except ValueError as exc:
                    raise PipelineError(
                        f"{option} values must be integers, got '{piece}'"
                    ) from exc
                if entity_tag not in by_tag:
                    raise PipelineError(
                        f"{kind.capitalize()} tag {entity_tag} does not exist. "
                        f"Available: {sorted(by_tag)}"
                    )
                member = dict(by_tag[entity_tag])
                member.pop("tag", None)
                members.append(member)
                chosen.append(entity_tag)

            dim = fingerprint.DIM_FACE if kind == "face" else fingerprint.DIM_EDGE
            entries[name] = fingerprint.make_entry(dim, members)
            log.info(
                "Tagged '%s' -> %s %s, centroid %s, total size %.4f",
                name, kind, chosen,
                [round(v, 3) for v in fingerprint.entry_centroid(entries[name])],
                fingerprint.entry_size(entries[name]),
            )

    record(tag_args, faces_by_tag, "--tag", "face")
    record(tag_edge_args, edges_by_tag, "--tag-edge", "edge")
    return entries


def entries_for_project(project_dir: Path, tag_args: list[str],
                        tag_edge_args: list[str]) -> tuple[dict[str, dict], str]:
    """Import the project's STEP file (no window), build the entries with build_entries and
    return (entries, the STEP file's name). Writes nothing."""
    step_path = _find_step_file(Path(project_dir))
    gmsh = gmsh_import.import_step(step_path)
    try:
        entries = build_entries(fingerprint.list_faces(gmsh), fingerprint.list_edges(gmsh),
                                tag_args, tag_edge_args)
    finally:
        gmsh_import.finalize_gmsh()
    return entries, step_path.name


def record_tags(project_dir: Path, run_dir: Path, tag_args: list[str],
                tag_edge_args: list[str]) -> Path:
    """Write the manifest of a run from tags given as the coordinate route takes them. The
    internal call behind the command (and behind stand-ins for the Gmsh pick): it does not check
    that the run exists and does not apply the edit block, so only code that has already made
    those decisions calls it. Returns the manifest path."""
    entries, geometry_file = entries_for_project(project_dir, tag_args, tag_edge_args)
    manifest_path = run_layout.manifest_file(run_dir)
    fingerprint.save_manifest(manifest_path, entries, geometry_file=geometry_file)
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Identify and fingerprint geometry faces.")
    parser.add_argument("project_dir", type=Path, help="Path to the project directory.")
    parser.add_argument("--list", action="store_true", help="List every face and exit.")
    parser.add_argument("--list-edges", action="store_true",
                        help="List every edge and exit.")
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="NAME=TAG",
        help="Record a FACE by topological tag, e.g. --tag FIXED_END=1. Several "
             "entities may share a name: --tag OUTER=3,7. Repeatable.",
    )
    parser.add_argument(
        "--tag-edge",
        action="append",
        default=[],
        metavar="NAME=TAG",
        help="Record an EDGE by topological tag, e.g. --tag-edge MIDPLANE=14. "
             "Repeatable. Use for line constraints that have no face to attach to.",
    )
    parser.add_argument(
        "--run", default=None, metavar="NAME",
        help="The run whose tags are recorded. Required with --tag and --tag-edge; the run "
             "must exist (it has a run_config.py). Not needed for --list.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    setup_logging()

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    step_path = _find_step_file(project_dir)
    log.info("Geometry: %s", step_path)

    run_dir = None
    if args.tag or args.tag_edge:
        run_dir = run_record.target_run_dir(project_dir, args.run)
        run_record.refuse_tag_edit_if_results(run_dir)

    gmsh = gmsh_import.import_step(step_path)
    try:
        faces = fingerprint.list_faces(gmsh)
        edges = fingerprint.list_edges(gmsh)
        recording = bool(args.tag or args.tag_edge)

        if args.list or not recording:
            print()
            print(f"{len(faces)} FACE(S) in {step_path.name}. Coordinates and areas in mm:")
            print()
            print(fingerprint.format_face_table(faces))
            print()

        if args.list_edges or not recording:
            print(f"{len(edges)} EDGE(S). Coordinates and lengths in mm:")
            print()
            print(fingerprint.format_edge_table(edges))
            print()

        if not recording:
            run_label = args.run or "NAME"
            print(
                "Record the entities you need into an existing run, for example:\n"
                f"  python -m tagging.pick {args.project_dir} --run {run_label} "
                "--tag FIXED_END=1 --tag LOAD_FACE=2\n"
                f"  python -m tagging.pick {args.project_dir} --run {run_label} "
                "--tag OUTER=5 --tag-edge MIDPLANE_LINE=14\n\n"
                "Every entity a run needs must be recorded in ONE invocation - each "
                "run of this command rewrites the manifest in full.\n"
            )
            return 0

        entries = build_entries(faces, edges, args.tag, args.tag_edge)

        manifest_path = run_layout.manifest_file(run_dir)
        fingerprint.save_manifest(manifest_path, entries, geometry_file=step_path.name)
        print(f"\nManifest written: {manifest_path}\n")
        return 0

    finally:
        gmsh_import.finalize_gmsh()


def json_body(argv: list[str]) -> dict:
    """The body of `python -m tagging.pick <project_dir> --list [--list-edges] --json` (the schema
    is the docstring of core/tagging_json.build_pick_body). Read-only by construction: this function
    lists and returns, and no line of it reaches a manifest writer. The writing forms are refused on
    the PARSED arguments (args.tag / args.tag_edge), so every spelling argparse accepts is refused."""
    build = tagging_json.build_pick_body
    args, refused = json_stdout.parse(build_parser(), json_stdout.without_flag(argv))
    if refused is not None:
        return build(tagging_json.USAGE_ERROR, 2, refused)
    if args.tag or args.tag_edge:
        return build(tagging_json.USAGE_ERROR, 2,
                     "--json only lists the geometry (read-only): it is refused together with --tag "
                     "or --tag-edge. Nothing was read and nothing was written. Record tags without "
                     "--json.")
    if not (args.list or args.list_edges):
        return build(tagging_json.USAGE_ERROR, 2,
                     "--json needs --list or --list-edges: it only lists the geometry. Nothing was "
                     "read and nothing was written.")
    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        return build(tagging_json.UNKNOWN_PROJECT, 1,
                     f"Project directory does not exist: {project_dir}")
    facts = {"project_dir": str(project_dir), "geometry_file": None}
    if cfg.OCC_TARGET_UNIT.upper() != tagging_json.UNITS.upper():
        return build(tagging_json.ERROR, 1,
                     f"The geometry is imported in {cfg.OCC_TARGET_UNIT} but the --json body states "
                     f"{tagging_json.UNITS}: the numbers are not written under a wrong unit.", **facts)
    setup_logging()
    try:
        step_path = _find_step_file(project_dir)
        facts["geometry_file"] = step_path.name
        gmsh = gmsh_import.import_step(step_path)
        try:
            faces = fingerprint.list_faces(gmsh) if args.list else None
            edges = fingerprint.list_edges(gmsh) if args.list_edges else None
        finally:
            gmsh_import.finalize_gmsh()
    except PipelineError as exc:
        return build(tagging_json.ERROR, 1, str(exc), **facts)
    return build(tagging_json.OK, 0, "", faces=faces, edges=edges, **facts)


def json_process(argv: list[str]) -> int:
    """The whole `python -m tagging.pick ... --json` process (stdout is one JSON object)."""
    return json_stdout.run_process(
        lambda: json_body(argv),
        lambda message: tagging_json.build_pick_body(tagging_json.ERROR, 1, message),
        tagging_json.dumps)


if __name__ == "__main__":
    if json_stdout.requested(sys.argv[1:]):
        sys.exit(json_process(sys.argv[1:]))
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\nPIPELINE ERROR\n{exc}\n", file=sys.stderr)
        sys.exit(1)
