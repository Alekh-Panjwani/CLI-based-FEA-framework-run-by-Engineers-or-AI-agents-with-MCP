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

from core.logging_setup import PipelineError, get_logger, setup_logging
from meshing import gmsh_import
from tagging import fingerprint
from tagging import paths as tag_paths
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


def main(argv: list[str] | None = None) -> int:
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
        help="The run whose tags are recorded (it is created if it does not exist yet). Defaults "
             "to the previous run. Not needed for --list.",
    )
    args = parser.parse_args(argv)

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
            print(
                "Record the entities you need, for example:\n"
                f"  python -m tagging.pick {args.project_dir} --run NAME "
                "--tag FIXED_END=1 --tag LOAD_FACE=2\n"
                f"  python -m tagging.pick {args.project_dir} --run NAME "
                "--tag OUTER=5 --tag-edge MIDPLANE_LINE=14\n\n"
                "Every entity a run needs must be recorded in ONE invocation - each "
                "run of this command rewrites the manifest in full.\n"
            )
            return 0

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

        record(args.tag, faces_by_tag, "--tag", "face")
        record(args.tag_edge, edges_by_tag, "--tag-edge", "edge")

        manifest_path = tag_paths.manifest_path(run_dir)
        fingerprint.save_manifest(manifest_path, entries, geometry_file=step_path.name)
        print(f"\nManifest written: {manifest_path}\n")
        return 0

    finally:
        gmsh_import.finalize_gmsh()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\nPIPELINE ERROR\n{exc}\n", file=sys.stderr)
        sys.exit(1)
