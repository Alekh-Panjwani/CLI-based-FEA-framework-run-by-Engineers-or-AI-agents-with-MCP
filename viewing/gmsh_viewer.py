"""
Pre-processing visualisation through the Gmsh GUI.

Gmsh is a preprocessor, not merely a mesh viewer. It draws the imported solid,
labels every face with its topological tag, lets faces be selected by clicking,
displays named physical groups as a toggleable tree, and shows the generated
mesh with clipping planes. That covers everything needed to set up an analysis
and to confirm afterwards that the boundary conditions landed where intended.

The Gmsh application ships inside the `gmsh` Python package, so no separate
installation is required.

FACE IDENTIFICATION WORKFLOW
----------------------------
    python view.py <project> --geometry --labels

Face tags are drawn directly on the model. Rotate to the face you want, read
its number, and record it:

    python -m tagging.pick <project> --tag FIXED_END=1 --tag LOAD_FACE=2

Then confirm the choice visually before solving anything:

    python view.py <project> --tags
"""

from pathlib import Path
from typing import Any

import gmsh as _gmsh

from core import run_layout
from core.logging_setup import PipelineError, get_logger
from meshing import gmsh_import
from tagging import fingerprint
from viewing import geo_writer, native_gmsh

log = get_logger(__name__)

VIEWER_MODEL_NAME = "fea_pipeline_viewer"

# Distinct, high-contrast colours assigned to tagged faces in order.
TAG_COLOURS: list[tuple[int, int, int]] = [
    (200, 40, 40),     # red
    (40, 90, 200),     # blue
    (40, 160, 70),     # green
    (220, 140, 30),    # orange
    (150, 60, 190),    # purple
    (30, 170, 180),    # teal
]
UNTAGGED_COLOUR = (190, 190, 190)

_ELEM_TYPE_HEX20 = 17
"""Same gmsh elementType constant meshing/hex_mesher.py already uses."""


def _has_hex_elements(gmsh_module) -> bool:
    """
    Whether the currently-merged mesh contains any HEX20 elements.

    Drives Mesh.VolumeEdges (see view_mesh() below): a tet mesh's every
    solid face carries a genuine 2D surface mesh (mesher.py's tet path
    always creates one per named face, plus the BODY volume), so
    Mesh.SurfaceEdges alone draws every element boundary cleanly and
    Mesh.VolumeEdges=0 avoids visual clutter from internal tetrahedra
    edges. A hex mesh built via the guided transfinite path
    (meshing/hex_mesher.py) is different: only the tagged BC/load faces
    (FIXED_END, LOAD_FACE, ...) get a real 2D physical group - the long
    side walls have no 2D surface mesh at all, only 3D volume elements.
    With Mesh.VolumeEdges=0, those side walls render as a solid, uniform-
    looking block with no visible element boundaries at all, even though
    the underlying mesh is genuinely, correctly subdivided - confirmed
    directly: a real 100x5x5 hex mesh (2500 elements, independently
    verified via element centroid positions) rendered as an apparently
    undivided green block on its long faces, while its two end caps
    (which DO carry a real 2D surface mesh, from their FIXED_END/
    LOAD_FACE physical groups) showed a correct, crisp 5x5 grid. This
    was a display-option bug, not a mesh-generation bug - the mesh data
    itself was already correct.
    """
    elem_types, _, _ = gmsh_module.model.mesh.getElements(dim=3)
    return _ELEM_TYPE_HEX20 in {int(t) for t in elem_types}


def _require_display() -> None:
    """Fail clearly rather than hanging if no window system is available."""
    import os
    import sys

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise PipelineError(
            "No display is available, so the Gmsh window cannot be opened. "
            "On a headless machine, use --screenshot with the results viewer instead."
        )


def view_geometry(
    step_path: Path,
    run_dir: Path | None = None,
    show_tags: bool = False,
    show_labels: bool = True,
    background: bool = False,
):
    """
    Open the geometry in the Gmsh GUI.

    Args:
        step_path: STEP file to display.
        run_dir: The run folder whose tag manifest is shown. Required when `show_tags`
            is True.
        show_tags: Colour and name the faces recorded in the tag manifest.
        show_labels: Draw the topological tag number on each face. This is what
            makes click-and-read face identification possible.
        background: Launch without waiting for the window to close, so the
            caller can carry on with something else - the guided run setup,
            for instance - while this stays open as a passive visual
            reference alongside it. Requires the native Gmsh application;
            there is no non-blocking fallback for the in-process GUI, so if
            no native install is found, this prints a note and returns
            without opening anything rather than blocking unexpectedly.

    Returns:
        With background=True, the subprocess.Popen handle of the Gmsh process
        this call started (pass it to native_gmsh.close_launched() to close
        the window), or None if nothing was opened. Always None otherwise.
    """
    if native_gmsh.find_native_gmsh() is None:
        if background:
            print(
                "\n  No native Gmsh application found, so the tagged-geometry "
                "view could not be\n  opened alongside setup. Continuing with "
                "text only. See:\n"
                f"{native_gmsh.INSTALL_HINT}"
            )
            return None
        _require_display()

    gmsh = gmsh_import.import_step(step_path)
    try:
        gmsh.option.setNumber("Geometry.Surfaces", 1)
        gmsh.option.setNumber("Geometry.SurfaceLabels", 1 if show_labels else 0)
        gmsh.option.setNumber("Geometry.Points", 0)
        gmsh.option.setNumber("Geometry.Curves", 1)
        gmsh.option.setNumber("General.Axes", 3)
        gmsh.option.setNumber("General.SmallAxes", 1)

        all_faces = [tag for _, tag in gmsh.model.getEntities(2)]
        gmsh.model.setColor([(2, t) for t in all_faces], *UNTAGGED_COLOUR)
        entity_colours: dict[str, tuple[int, int, tuple[int, int, int]]] = {}

        if show_tags:
            if run_dir is None:
                raise PipelineError("run_dir is required when show_tags is True.")
            manifest = fingerprint.load_manifest(run_layout.require_manifest(run_dir))
            resolved = fingerprint.resolve_tags(gmsh, manifest)

            print()
            print("TAGGED FACES")
            print("-" * 52)
            for index, (name, (dim, tags)) in enumerate(sorted(resolved.items())):
                colour = TAG_COLOURS[index % len(TAG_COLOURS)]
                gmsh.model.setColor([(dim, t) for t in tags], *colour)
                gmsh.model.addPhysicalGroup(dim, list(tags), name=name)
                entity_colours[name] = (dim, list(tags), colour)
                kind = "face" if dim == 2 else "edge"
                plural = f"{kind}s" if len(tags) > 1 else kind
                print(f"  {name:<20} {plural} {str(tags):<12} colour RGB{colour}")
            print("-" * 52)
            print("Untagged faces are grey. Confirm the colours sit on the faces you")
            print("intended before solving.")
            print()
        else:
            print()
            print(f"{len(all_faces)} face(s). Tag numbers are drawn on the model.")
            print("Rotate with left-drag, zoom with scroll, pan with middle-drag.")
            print("Clicking a face reports its entity number in the status bar.")
            print()

        native = native_gmsh.find_native_gmsh()
        if native is not None:
            geo_path = Path(step_path).parent / (
                "_view_tags.geo" if show_tags else "_view_geometry.geo"
            )
            geo_writer.write_geometry_geo(
                step_path=step_path,
                geo_path=geo_path,
                entity_colours=entity_colours or None,
                show_labels=show_labels,
            )
            if background:
                process = native_gmsh.launch_background(native, geo_path)
                print("  Opened alongside this session for reference. It is not")
                print("  wired to anything here - rotate and zoom freely. It")
                print("  closes by itself when the setup ends.")
                print()
                return process
            native_gmsh.launch(native, geo_path)
            return None

        if background:
            # No non-blocking path exists for the in-process GUI - it always
            # blocks on gmsh.fltk.run(). Rather than silently blocking a
            # caller that explicitly asked not to be blocked, skip the
            # visual and say so.
            print(
                "\n  Native Gmsh is required for the geometry view to open "
                "alongside setup;\n  the fallback in-process viewer cannot "
                "run without blocking. Continuing\n  with text only.\n"
            )
            return None

        print(native_gmsh.INSTALL_HINT)
        print("Close the Gmsh window to return to the terminal.")
        with native_gmsh.hide_graphics_noise():
            gmsh.fltk.run()
    finally:
        gmsh_import.finalize_gmsh()


def view_mesh(mesh_path: Path, show_quality: bool = False) -> None:
    """
    Open a generated mesh in the Gmsh GUI.

    Physical groups appear in the left-hand tree and can be toggled
    individually, which is the quickest way to confirm that a named face
    covers the region intended.

    Args:
        mesh_path: Path to the .msh file.
        show_quality: Add an element quality field (minSICN) as a colour map.
            Values near 1 are well-shaped; values approaching 0 are degenerate.
    """
    if native_gmsh.find_native_gmsh() is None:
        _require_display()

    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise PipelineError(
            f"No mesh at {mesh_path}. Run the analysis once to generate it."
        )

    if not _gmsh.isInitialized():
        _gmsh.initialize()
        # Gmsh's own "Info : Reading ..." lines would otherwise reach the terminal; real errors
        # still raise as exceptions (gmsh_import does the same).
        _gmsh.option.setNumber("General.Terminal", 0)

    if VIEWER_MODEL_NAME in _gmsh.model.list():
        _gmsh.model.setCurrent(VIEWER_MODEL_NAME)
        _gmsh.model.remove()
    _gmsh.model.add(VIEWER_MODEL_NAME)
    _gmsh.model.setCurrent(VIEWER_MODEL_NAME)

    try:
        # WINDOWS-UNTESTED [W-027]: gmsh.merge(str(path)) called with a Windows path (backslashes, folder with a space, short 8.3 temporary name) loads the mesh through the Gmsh Python API: verified headless on Windows Server 2025 and 2022 (T07: 350 nodes arrived; T10, run 6: the call as made inside the real solve, solving/pygccx_builder.py with a pygccx model, loaded a 13165-node tet mesh and a 13296-node hex mesh and both solves finished); a project folder whose name contains accented letters and two Japanese characters also worked end to end (T13, run 8, both Windows versions: STEP import, tet mesh, the solve and the results, with the children in UTF-8 mode, and the same run with output piped in the default Windows encoding finished without a Unicode error) | RISK: HIGH | VERIFY: no check is open for ordinary or non-ASCII folder names; try a path longer than 200 characters
        _gmsh.merge(str(mesh_path))
        is_hex = _has_hex_elements(_gmsh)

        geo_writer.apply_mesh_display_options(_gmsh, is_hex)

        # The mesh file and its physical groups go to the log file only; the terminal
        # shows nothing but the close line (printed by native_gmsh.launch or below).
        log.info("MESH: %s", mesh_path.name)
        for dim, tag in _gmsh.model.getPhysicalGroups():
            kind = {0: "point", 1: "curve", 2: "surface", 3: "volume"}.get(dim, str(dim))
            log.info("  group %s (%s)", _gmsh.model.getPhysicalName(dim, tag), kind)

        if show_quality:
            _add_quality_view(_gmsh)

        native = native_gmsh.find_native_gmsh()
        if native is not None:
            geo_path = run_layout.mesh_view_geo_for_mesh(mesh_path)
            geo_writer.write_mesh_geo(mesh_path, geo_path, show_volume_edges=is_hex)
            native_gmsh.launch(native, geo_path)
            return

        print(native_gmsh.INSTALL_HINT)
        print("Close the Gmsh window to return to the terminal.")
        print()
        with native_gmsh.hide_graphics_noise():
            _gmsh.fltk.run()
    finally:
        if _gmsh.isInitialized() and VIEWER_MODEL_NAME in _gmsh.model.list():
            _gmsh.model.setCurrent(VIEWER_MODEL_NAME)
            _gmsh.model.remove()


def _add_quality_view(gmsh) -> dict[str, Any]:
    """
    Attach an element quality colour map to the current mesh.

    minSICN is the signed inverse condition number: 1.0 is a perfectly shaped
    element, values near 0 are nearly degenerate, and negative values indicate
    an inverted element, which will produce nonsense results.
    """
    element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
    if not element_types:
        log.warning("No volume elements present; skipping quality view.")
        return {}

    all_tags: list[int] = []
    for tags in element_tags:
        all_tags.extend(int(t) for t in tags)

    qualities = gmsh.model.mesh.getElementQualities(all_tags, "minSICN")

    view = gmsh.view.add("Element quality (minSICN)")
    gmsh.view.addHomogeneousModelData(
        view, 0, gmsh.model.getCurrent(), "ElementData", all_tags, list(qualities)
    )
    gmsh.option.setNumber(f"View[{gmsh.view.getIndex(view)}].Visible", 1)

    worst = min(qualities)
    mean = sum(qualities) / len(qualities)
    poor = sum(1 for q in qualities if q < 0.1)

    print()
    print("ELEMENT QUALITY (minSICN, 1.0 is ideal)")
    print("-" * 52)
    print(f"  worst        : {worst:.4f}")
    print(f"  mean         : {mean:.4f}")
    print(f"  below 0.1    : {poor} element(s)")
    if worst <= 0.0:
        print("  WARNING: inverted or degenerate elements present. Results from this")
        print("           mesh are not trustworthy. Reduce the element size or check")
        print("           the geometry for slivers.")
    print("-" * 52)

    return {"worst": worst, "mean": mean, "below_0.1": poor}
