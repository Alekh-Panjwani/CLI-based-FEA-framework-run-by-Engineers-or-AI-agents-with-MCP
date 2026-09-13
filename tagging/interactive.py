"""
Interactive tagging: click faces and edges in Gmsh, name them, done.

HOW IT WORKS
------------
Gmsh's GUI can create named physical groups by clicking, and when it does it
appends the declaration to the .geo file currently open:

    Physical Surface("FIXED_END") = {1};

So the workflow is a round trip through that file. This module writes a .geo
that loads the geometry, hands it to the native Gmsh application, waits for
the window to close, then reads back whatever physical groups were created and
converts them into geometric fingerprints.

WHY NOT SELECT DIRECTLY FROM PYTHON
-----------------------------------
Gmsh's API does offer `fltk.selectEntities`, which returns what the user
clicked. It requires the GUI to run inside the Python interpreter, and on macOS
that process gets no window - the same limitation that made the viewer hand
.geo files to the native application in the first place. The round trip works
with the native application instead of fighting it, and has the side benefit
that the .geo is a readable record of what was tagged.

ONE ENTITY PER NAME
-------------------
A physical group may contain several entities, but a tag maps to exactly one,
because a fingerprint identifies one entity. Selecting several faces into one
group is refused with an explanation rather than silently keeping the first.
Two faces needing the same treatment get two names, both listed in the run
configuration.
"""

import re
from pathlib import Path
from typing import Any

from core.logging_setup import PipelineError, get_logger
from meshing import gmsh_import
from tagging import fingerprint
from viewing import native_gmsh

log = get_logger(__name__)

PHYSICAL_GROUP_PATTERN = re.compile(
    # Gmsh's GUI writes the group's own id after the name -
    #     Physical Surface("BOTTOM_FACE", 13) = {6};
    # while a hand-written declaration usually omits it. The id is
    # optional here so both forms are read. Without this the parser
    # silently skips exactly the groups the user creates by clicking,
    # which is the entire point of the feature.
    r'Physical\s+(Surface|Curve)\s*\(\s*"([^"]+)"\s*(?:,\s*\d+\s*)?\)\s*=\s*\{([^}]*)\}',
    re.IGNORECASE,
)

_KEYWORD_DIMS = {"surface": fingerprint.DIM_FACE, "curve": fingerprint.DIM_EDGE}

INSTRUCTIONS = """
================================================================================
  TAGGING - click the faces and edges you need, and name them
================================================================================

  Gmsh is opening. In the tree on the left:

    1. Open  Geometry  >  Physical groups  >  Add  >  Surface
    2. Click a face in the model. It highlights.
    3. Type a name in the "Name" box, for example FIXED_END
    4. Press  e  to finish that group
    5. Repeat for each face you need

  For an edge, use  Add  >  Curve  instead of Surface.

  Useful keys:
    e       finish the current selection
    q       abort the current selection
    u       undo the last click

  NAMES ARE YOURS TO CHOOSE. They are what you will write in the run
  configuration, so make them descriptive - FIXED_END, LOAD_FACE, TOP.

  Select ONE entity per name. If two faces need the same treatment, give them
  two names and list both in the run configuration.

  Tags you already recorded are loaded and will be kept. Delete one from the
  tree to drop it.

  When you are finished, CLOSE THE GMSH WINDOW. Tagging continues here.

================================================================================
"""


def _existing_group_lines(project_dir: Path, step_path: Path) -> list[str]:
    """
    Re-express the current manifest as physical group declarations.

    Tagging is additive rather than destructive: the groups already recorded are
    written into the session file so they appear in Gmsh's tree, survive the
    round trip, and can be added to. Without this, correcting one face would
    mean re-selecting every other one.
    """
    manifest_path = project_dir / "tagging" / "tag_manifest.json"
    if not manifest_path.is_file():
        return []

    try:
        manifest = fingerprint.load_manifest(manifest_path)
    except PipelineError as exc:
        log.warning("Existing manifest could not be read, starting fresh: %s", exc)
        return []

    gmsh = gmsh_import.import_step(step_path)
    try:
        resolved = fingerprint.resolve_tags(gmsh, manifest)
    except PipelineError as exc:
        log.warning(
            "Existing tags no longer match this geometry, starting fresh: %s", exc
        )
        return []
    finally:
        gmsh_import.finalize_gmsh()

    lines = ["// Tags already recorded. Edit or add to them, or delete a line to",
             "// drop that tag."]
    for name, (dim, tag) in sorted(resolved.items()):
        keyword = "Surface" if dim == fingerprint.DIM_FACE else "Curve"
        lines.append(f'Physical {keyword}("{name}") = {{{tag}}};')
    lines.append("")
    log.info("Carried %d existing tag(s) into the session.", len(resolved))
    return lines


def _write_tagging_geo(step_path: Path, geo_path: Path,
                       existing: list[str] | None = None) -> Path:
    """Write the .geo the user will tag in."""
    step_path = Path(step_path).resolve()
    geo_path = Path(geo_path)
    geo_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "// Tagging session. Physical groups you create in the Gmsh GUI are",
        "// appended below, and read back when you close the window.",
        "",
        'SetFactory("OpenCASCADE");',
        'Geometry.OCCTargetUnit = "MM";',
        f'Merge "{step_path}";',
        "",
        "// Shaded faces, no labels: you are clicking, not reading numbers.",
        "Geometry.Surfaces = 1;",
        "Geometry.SurfaceType = 2;",
        "Geometry.SurfaceLabels = 0;",
        "Geometry.CurveLabels = 0;",
        "Geometry.Points = 0;",
        "Geometry.Curves = 1;",
        "Geometry.LineWidth = 2;",
        "General.Axes = 3;",
        "General.SmallAxes = 1;",
        "General.RotationCenterGravity = 1;",
        "",
    ]
    if existing:
        lines.extend(existing)
    geo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return geo_path


def parse_physical_groups(geo_path: Path) -> dict[str, tuple[int, list[int]]]:
    """
    Read physical group declarations out of a .geo file.

    Returns:
        Mapping of group name to (dimension, list of entity tags).
    """
    text = Path(geo_path).read_text(encoding="utf-8")
    groups: dict[str, tuple[int, list[int]]] = {}

    for keyword, name, body in PHYSICAL_GROUP_PATTERN.findall(text):
        dim = _KEYWORD_DIMS[keyword.lower()]
        tags = []
        for piece in body.split(","):
            piece = piece.strip()
            if not piece:
                continue
            try:
                tags.append(int(piece))
            except ValueError:
                raise PipelineError(
                    f"Physical group '{name}' in {geo_path.name} contains "
                    f"'{piece}', which is not an entity number. Tagging by "
                    f"expression is not supported - select entities by clicking."
                ) from None
        groups[name.strip().upper()] = (dim, tags)

    return groups


def tag_interactively(project_dir: Path) -> dict[str, Any]:
    """
    Run a click-to-tag session and write the resulting manifest.

    Args:
        project_dir: Project root.

    Returns:
        The manifest entries written.

    Raises:
        PipelineError: If no native Gmsh is available, if nothing was tagged,
            or if a group holds more than one entity.
    """
    project_dir = Path(project_dir)
    geometry_dir = project_dir / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(f"No STEP file in {geometry_dir}")
    step_path = step_files[0]

    native = native_gmsh.find_native_gmsh()
    if native is None:
        raise PipelineError(
            "Click-to-tag needs the native Gmsh application, which was not found.\n"
            + native_gmsh.INSTALL_HINT
            + "\nUntil then, tag from the command line instead:\n"
            f"    fea tag {project_dir.name} --list"
        )

    geo_path = project_dir / "tagging" / "_tagging.geo"
    existing = _existing_group_lines(project_dir, step_path)
    _write_tagging_geo(step_path, geo_path, existing=existing)
    if existing:
        print(f"\n  Carrying {len(existing) - 3} existing tag(s) into this session.")

    print(INSTRUCTIONS)
    native_gmsh.launch(native, geo_path)

    groups = parse_physical_groups(geo_path)
    if not groups:
        raise PipelineError(
            "No physical groups were created, so nothing was tagged.\n"
            "In Gmsh, the sequence is: Geometry > Physical groups > Add > Surface,\n"
            "then click a face, type a name, and press e to finish.\n"
            "The manifest has not been changed."
        )

    multiple = {name: tags for name, (_, tags) in groups.items() if len(tags) != 1}
    if multiple:
        detail = "\n".join(f"    {name}: {tags}" for name, tags in multiple.items())
        raise PipelineError(
            f"These groups hold more than one entity, and a tag names exactly one:\n"
            f"{detail}\n\n"
            f"Give each entity its own name and list them all in the run "
            f"configuration. Re-run tagging to try again - the manifest has not "
            f"been changed."
        )

    # Fingerprint each selected entity against the geometry.
    gmsh = gmsh_import.import_step(step_path)
    try:
        entries: dict[str, dict[str, Any]] = {}
        for name, (dim, tags) in sorted(groups.items()):
            entity_tag = tags[0]
            available = [t for _, t in gmsh.model.getEntities(dim)]
            if entity_tag not in available:
                raise PipelineError(
                    f"Group '{name}' refers to entity {entity_tag} of dimension "
                    f"{dim}, which is not in the geometry. Re-run tagging."
                )
            entries[name] = fingerprint.compute_fingerprint(gmsh, dim, entity_tag)
            kind = "face" if dim == fingerprint.DIM_FACE else "edge"
            log.info(
                "Tagged '%s' -> %s %d, centroid %s, size %.4f",
                name, kind, entity_tag,
                [round(v, 3) for v in entries[name]["centroid"]],
                entries[name]["size"],
            )

        manifest_path = project_dir / "tagging" / "tag_manifest.json"
        fingerprint.save_manifest(manifest_path, entries, geometry_file=step_path.name)
    finally:
        gmsh_import.finalize_gmsh()

    print()
    print("  TAGGED")
    print("  " + "-" * 60)
    for name, entry in sorted(entries.items()):
        kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
        centroid = ", ".join(f"{v:.1f}" for v in entry["centroid"])
        print(f"  {name:<20} {kind:<5} at ({centroid})")
    print("  " + "-" * 60)
    print(f"  Written to {manifest_path}")
    print()
    print("  Check them visually before solving:")
    print(f"      fea view {project_dir.name} --tags")
    print()

    return entries


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from core.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Click faces and edges to tag them.")
    parser.add_argument("project_dir", type=Path)
    args = parser.parse_args(argv)

    setup_logging()
    tag_interactively(args.project_dir)
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=__import__("sys").stderr)
        sys.exit(1)
