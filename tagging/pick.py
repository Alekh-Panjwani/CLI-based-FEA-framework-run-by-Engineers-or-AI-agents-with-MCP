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
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="NAME=TAG",
        help="Record a face by topological tag, e.g. --tag FIXED_END=1. Repeatable.",
    )
    args = parser.parse_args(argv)

    setup_logging()

    project_dir = args.project_dir.resolve()
    if not project_dir.is_dir():
        raise PipelineError(f"Project directory does not exist: {project_dir}")

    step_path = _find_step_file(project_dir)
    log.info("Geometry: %s", step_path)

    gmsh = gmsh_import.import_step(step_path)
    try:
        faces = fingerprint.list_faces(gmsh)

        if args.list or not args.tag:
            print()
            print(f"{len(faces)} face(s) in {step_path.name}. Coordinates and areas in mm:")
            print()
            print(fingerprint.format_face_table(faces))
            print()
            if not args.tag:
                print(
                    "Choose the faces you need and record them, for example:\n"
                    f"  python -m tagging.pick {args.project_dir} "
                    "--tag FIXED_END=1 --tag LOAD_FACE=2\n"
                )
                return 0

        by_tag = {face["tag"]: face for face in faces}
        entries: dict[str, dict] = {}
        for item in args.tag:
            if "=" not in item:
                raise PipelineError(f"--tag expects NAME=TAG, got '{item}'")
            name, raw_tag = item.split("=", 1)
            name = name.strip().upper()
            try:
                face_tag = int(raw_tag)
            except ValueError as exc:
                raise PipelineError(f"--tag value must be an integer, got '{raw_tag}'") from exc
            if face_tag not in by_tag:
                raise PipelineError(
                    f"Face tag {face_tag} does not exist. Available: {sorted(by_tag)}"
                )
            entry = dict(by_tag[face_tag])
            entry.pop("tag", None)
            entries[name] = entry
            log.info(
                "Tagged '%s' -> face %d, centroid %s, area %.4f",
                name, face_tag, entry["centroid"], entry["area"],
            )

        manifest_path = project_dir / "tagging" / "tag_manifest.json"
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
