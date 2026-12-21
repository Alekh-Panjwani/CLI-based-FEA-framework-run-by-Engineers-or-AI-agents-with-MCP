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

SEVERAL ENTITIES PER NAME
-------------------------
A tag may cover any number of faces or edges. Real geometry splits surfaces
constantly - a fillet turns one conceptual face into three, a cylinder arrives
as two halves - and those divisions are an accident of how the CAD kernel
divided the model, not anything the user chose. Forcing one name per
topological entity would make them invent names for those accidents.

Every member is fingerprinted and every member must resolve on a later run, so
a tag covering three faces is exactly as strict as one covering a single face.
"""

import re
import sys
from pathlib import Path
from typing import Any

from core import prompts, run_layout
from core.logging_setup import PipelineError, get_logger
from meshing import gmsh_import
from tagging import fingerprint
from tagging import run_record
from viewing import native_gmsh

log = get_logger(__name__)

PHYSICAL_GROUP_PATTERN = re.compile(
    r'Physical\s+(Surface|Curve)\s*\(\s*"([^"]+)"\s*(?:,\s*\d+\s*)?\)\s*=\s*\{([^}]*)\}',
    re.IGNORECASE,
)
"""
The optional trailing `, <id>` accepts physical groups the Gmsh GUI itself
writes (e.g. `Physical Surface("NAME", 13) = {6};`), not only the bare form
this module writes when re-expressing the existing manifest.
"""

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

  Spaces become underscores and names are upper-cased, because a name with a
  space in it cannot be written into a CalculiX input file. "bottom face"
  becomes BOTTOM_FACE.

  Click as MANY faces as belong together before naming the group. A face split
  in two by a fillet is still one region - select both, name it once.

  Tags you already recorded are loaded and will be kept. Delete one from the
  tree to drop it.

  When you are finished, CLOSE THE GMSH WINDOW. Tagging continues here.

================================================================================
"""


def _existing_group_lines(run_dir: Path, step_path: Path) -> list[str]:
    """
    Re-express the current manifest as physical group declarations.

    Tagging is additive rather than destructive: the groups already recorded are
    written into the session file so they appear in Gmsh's tree, survive the
    round trip, and can be added to. Without this, correcting one face would
    mean re-selecting every other one.
    """
    manifest_path = run_layout.manifest_file(run_dir)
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
    for name, (dim, tags) in sorted(resolved.items()):
        keyword = "Surface" if dim == fingerprint.DIM_FACE else "Curve"
        listed = ", ".join(str(t) for t in tags)
        lines.append(f'Physical {keyword}("{name}") = {{{listed}}};')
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
        # WINDOWS-UNTESTED [W-006]: the Merge lines the pipeline writes with forward slashes (drive letter, folder with a space, long form after Path.resolve) make Gmsh load the STEP file and the mesh on Windows: verified headless with the Gmsh Python API on Windows Server 2025 and 2022, where a raw backslash path in a .geo also loaded, so as_posix() is harmless but was not required there; the official gmsh.exe 4.15.2 in batch mode (T08, runs 5 and 6, both Windows versions) also loaded the pipeline's CRLF .geo through its forward-slash Merge path and wrote a mesh | RISK: HIGH | VERIFY: on a real Windows desktop, tag and view a part in a project under a path with a space in the native Gmsh window; the part appears and the tagging round trip returns the named groups
        f'Merge "{step_path.as_posix()}";',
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
    # WINDOWS-UNTESTED [W-007]: write_text in text mode writes CRLF line endings on Windows (verified: every line CRLF in the files written by the viewer and tagging writers) and Gmsh reads CRLF and LF variants of the same .geo with identical results (Gmsh Python API, Windows Server 2025 and 2022); the official gmsh.exe 4.15.2 parsed such a CRLF-only file in batch mode (T08, runs 5 and 6, both Windows versions), and the .geo written by hex_edge_tagging.py is covered only by sharing the same write call | RISK: LOW | VERIFY: open a .geo written on Windows in the native Gmsh window and confirm it loads with no errors
    geo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return geo_path


def parse_physical_groups(geo_path: Path) -> dict[str, tuple[int, list[int]]]:
    """
    Read physical group declarations out of a .geo file.

    Two or more separate Physical Surface/Curve lines can legitimately share
    the same name - the user selecting and naming each hole face separately
    under one tag, for instance, rather than selecting both faces together
    in a single Gmsh operation before naming them once. Both are valid ways
    to build the same kind of multi-entity tag this project already
    supports, so their entity tags are merged rather than the later line
    silently overwriting the earlier one.

    A name reused across a Surface line and a Curve line is rejected rather
    than merged: a tag must be entirely faces or entirely edges, matching
    this project's DIM_FACE/DIM_EDGE distinction everywhere else in the
    tagging system.

    Returns:
        Mapping of group name to (dimension, list of entity tags).

    Raises:
        PipelineError: If a group body contains something other than an
            entity number, or if the same name is used for both a Surface
            and a Curve selection.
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

        key = fingerprint.normalise_name(name)
        if key in groups:
            existing_dim, existing_tags = groups[key]
            if existing_dim != dim:
                raise PipelineError(
                    f"'{name}' is used for both a Surface and a Curve selection "
                    f"in {geo_path.name}. A single tag must be entirely faces or "
                    f"entirely edges - use two different names."
                )
            # Merge, keeping order and dropping an entity tag accidentally
            # repeated under the same name rather than fingerprinting it twice.
            groups[key] = (dim, existing_tags + [t for t in tags if t not in existing_tags])
        else:
            groups[key] = (dim, tags)

    return groups


def _describe(name: str, entry: dict[str, Any]) -> str:
    """One line describing a tag, with enough detail to spot a misclick."""
    members = fingerprint.as_members(entry)
    kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
    if len(members) > 1:
        kind = f"{kind}s x{len(members)}"
    centroid = ", ".join(f"{v:.1f}" for v in fingerprint.entry_centroid(entry))
    measure = "area" if entry["dim"] == fingerprint.DIM_FACE else "length"
    return (
        f"{name:<20} {kind:<10} at ({centroid})   "
        f"{measure} {fingerprint.entry_size(entry):.1f}"
    )


def _review_reader(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        raise prompts.ChainCancelled() from None


def review(entries: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """
    Show what was captured and let the user drop any of it before saving.

    The centroid is the only thing that reveals a misclick, and it is worth
    putting in front of the user at the moment they can still do something
    about it - rather than after the manifest is written, when correcting it
    means another round trip.

    Returns:
        The entries to save, which may be fewer than were captured.
    """
    remaining = dict(entries)

    while True:
        print()
        print("  TAGGED IN THIS SESSION")
        print("  " + "-" * 66)
        ordered = sorted(remaining)
        for index, name in enumerate(ordered, start=1):
            print(f"  {index:>2}. {_describe(name, remaining[name])}")
        print("  " + "-" * 66)
        print("  Check the coordinates - they show which entity you actually")
        print("  selected, which is not always the one you meant.")
        print()

        # /b, /q, Ctrl-C and end of input all DISCARD what was captured and
        # write nothing: prompts.ChainCancelled / GoBack leave this function,
        # and tag_interactively saves only after review() returns. Saving
        # needs the explicit answer below (Enter, or dropping entries first).
        try:
            answer = prompts.read_answer(
                "  Enter to save all, or a number to drop that one > ",
                reader=_review_reader,
            )
        except prompts.GoBack:
            raise prompts.ChainCancelled() from None

        if not answer:
            return remaining
        if answer.isdigit() and 1 <= int(answer) <= len(ordered):
            dropped = ordered[int(answer) - 1]
            del remaining[dropped]
            print(f"  Dropped {dropped}.")
            if not remaining:
                return remaining
            continue
        print(f"  Enter a number from 1 to {len(ordered)}, or press Enter to save.")


def _stdin_is_terminal() -> bool:
    """True when standard input is a terminal. A closed, redirected or piped input is not one;
    the Gmsh pick is never launched then (an agent or a script has no one to click)."""
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, AttributeError, OSError):
        return False


def tag_interactively(project_dir: Path, run_dir: Path) -> dict[str, Any]:
    """
    Run a click-to-tag session and write the resulting manifest.

    Args:
        project_dir: Project root (the geometry lives there).
        run_dir: The run whose tag manifest is written. A run that has results is
            refused: its tags are never changed (create a new run instead).

    Returns:
        The manifest entries written.

    Raises:
        PipelineError: If no native Gmsh is available, if nothing was tagged,
            or if a group holds more than one entity.
    """
    project_dir = Path(project_dir)
    run_dir = Path(run_dir)
    run_record.refuse_tag_edit_if_results(run_dir)
    geometry_dir = project_dir / "geometry"
    step_files = sorted(
        p for p in geometry_dir.glob("*") if p.suffix.lower() in (".step", ".stp")
    )
    if not step_files:
        raise PipelineError(f"No STEP file in {geometry_dir}")
    step_path = step_files[0]

    if native_gmsh.gui_disabled():
        raise PipelineError(
            f"Click-to-tag needs the Gmsh window, but {native_gmsh.NO_GUI_ENV} is set, so "
            f"no window was opened and nothing was written. Unset {native_gmsh.NO_GUI_ENV} "
            f"to tag interactively, or tag from the command line: "
            f"fea tag {project_dir.name} --list"
        )

    native = native_gmsh.find_native_gmsh()
    if native is None:
        raise PipelineError(
            "Click-to-tag needs the native Gmsh application, which was not found.\n"
            + native_gmsh.INSTALL_HINT
            + "\nUntil then, tag from the command line instead:\n"
            f"    fea tag {project_dir.name} --list"
        )

    if not _stdin_is_terminal():
        raise PipelineError(
            "The Gmsh tag pick needs a terminal, and standard input is not one here (it is "
            "closed, a file or a pipe), so no Gmsh window was opened and nothing was written.\n"
            "Run it from a terminal. Without one, create the run headlessly: "
            f"{run_record.HEADLESS_ROUTE}."
        )

    geo_path = run_layout.tagging_geo_file(run_dir)
    existing = _existing_group_lines(run_dir, step_path)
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

    empty = [name for name, (_, tags) in groups.items() if not tags]
    if empty:
        raise PipelineError(
            f"Group(s) {', '.join(empty)} contain no entities. Re-run tagging - "
            f"the manifest has not been changed."
        )

    # Fingerprint every selected entity against the geometry.
    gmsh = gmsh_import.import_step(step_path)
    try:
        entries: dict[str, dict[str, Any]] = {}
        for name, (dim, tags) in sorted(groups.items()):
            available = {t for _, t in gmsh.model.getEntities(dim)}
            members = []
            for entity_tag in tags:
                if entity_tag not in available:
                    raise PipelineError(
                        f"Group '{name}' refers to entity {entity_tag} of dimension "
                        f"{dim}, which is not in the geometry. Re-run tagging."
                    )
                members.append(fingerprint.compute_fingerprint(gmsh, dim, entity_tag))
            entries[name] = fingerprint.make_entry(dim, members)
    finally:
        gmsh_import.finalize_gmsh()

    entries = review(entries)
    if not entries:
        raise PipelineError(
            "Every tag was dropped, so nothing was written. The manifest is "
            "unchanged."
        )

    manifest_path = run_layout.manifest_file(run_dir)
    fingerprint.save_manifest(manifest_path, entries, geometry_file=step_path.name)
    print(f"  Written to {manifest_path}")
    print()
    print("  Check them visually before solving:")
    print(f"      fea view {project_dir.name} {run_dir.name} --tags")
    print()

    return entries


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from core.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Click faces and edges to tag them.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("--run", default=None, metavar="NAME",
                        help="The run whose tags are edited (required; the run must exist, it has a "
                             "run_config.py).")
    args = parser.parse_args(argv)

    setup_logging()
    tag_interactively(args.project_dir, run_record.target_run_dir(args.project_dir, args.run))
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(main())
    except (prompts.GoBack, prompts.ChainCancelled):
        print("\n  Cancelled. Nothing was saved; the manifest is unchanged.\n")
        sys.exit(0)
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=__import__("sys").stderr)
        sys.exit(1)
