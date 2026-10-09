"""
Gmsh script generation.

Rather than hosting the Gmsh GUI inside the Python interpreter, the viewer
writes a small `.geo` script describing what to display - which file to load,
which faces to colour, what to name them - and hands that script to a native
Gmsh application.

This is more robust than driving FLTK in-process, and it has a side benefit:
the generated script is a plain text file that can be opened by hand, kept, or
sent to someone else. It is written into the run or project directory rather
than a temporary location for exactly that reason.
"""

from pathlib import Path

from core import pipeline_config as cfg
from core.logging_setup import get_logger

log = get_logger(__name__)

# Mesh display, shared by BOTH display paths: the native-Gmsh .geo hand-off
# (write_mesh_geo below) and the in-process viewer (gmsh_viewer.view_mesh calls
# apply_mesh_display_options). One table, so the two never disagree.
#
# Gmsh's own carousel colours the faces of each entity from Mesh.Color.One,
# Two, ... Nineteen Its first entry is a saturated neon green (0, 255, 132), on which
# thin black element edges are barely visible, and the entry for the orange
# (tagged) faces is a saturated orange. They are replaced by mid-tone, muted
# colours (none lighter than about 65 percent) so the dark edges stand out.
MESH_FACE_PALETTE: list[tuple[int, int, int]] = [
    (104, 146, 120),   # One   muted sage green (first entity: the body faces)
    (200, 132, 66),    # Two   muted orange
    (92, 128, 170),    # Three muted steel blue
    (168, 112, 144),   # Four  muted mauve
    (156, 150, 84),    # Five  muted olive
    (88, 146, 152),    # Six   muted teal
    (176, 100, 96),    # Seven muted brick
    (124, 110, 168),   # Eight muted violet
    (140, 140, 140),   # Nine  mid grey
    (120, 150, 90),    # Ten   muted moss
    (190, 150, 80),    # Eleven muted ochre
    (96, 120, 150),    # Twelve slate
    (160, 110, 90),    # Thirteen clay
    (110, 140, 140),   # Fourteen grey teal
    (150, 100, 130),   # Fifteen plum
    (130, 150, 100),   # Sixteen sage
    (180, 120, 100),   # Seventeen terracotta
    (100, 130, 130),   # Eighteen dusty teal
    (140, 120, 160),   # Nineteen lavender grey
]
_CAROUSEL_NAMES = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
                   "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen",
                   "Seventeen", "Eighteen", "Nineteen"]
MESH_EDGE_COLOUR = (20, 20, 20)
"""Element edges: near black, against the mid-tone faces."""
MESH_LINE_WIDTH = 2.0
"""Element edge width in pixels (Gmsh's default is 1)."""


def mesh_display_options(is_hex: bool) -> tuple[dict[str, float], dict[str, tuple[int, int, int]]]:
    """
    The Gmsh display options of the mesh viewer: (numeric options, colour options).

    The only option that depends on the element type is Mesh.VolumeEdges: a tet
    mesh carries a real 2D surface mesh on every face, so Mesh.SurfaceEdges draws
    every element boundary and VolumeEdges stays off to avoid clutter from the
    internal tetrahedra; a hex mesh built by the guided transfinite path has no
    2D mesh on the side walls, so those walls need VolumeEdges on (07 item 16,
    gmsh_viewer._has_hex_elements). Everything else is the same for both.
    """
    numbers = {
        "Mesh.SurfaceFaces": 1,
        "Mesh.SurfaceEdges": 1,
        "Mesh.VolumeEdges": 1 if is_hex else 0,
        # Without this only the tagged faces carry 2D elements and the rest of
        # the part renders as bare wireframe.
        "Mesh.VolumeFaces": 1,
        "Mesh.LineWidth": MESH_LINE_WIDTH,
        "General.Axes": 3,
    }
    colours = {"Mesh.Color.Lines": MESH_EDGE_COLOUR}
    for name, colour in zip(_CAROUSEL_NAMES, MESH_FACE_PALETTE):
        colours[f"Mesh.Color.{name}"] = colour
    return numbers, colours


def apply_mesh_display_options(gmsh_module, is_hex: bool) -> None:
    """Set mesh_display_options() on an initialised in-process gmsh module."""
    numbers, colours = mesh_display_options(is_hex)
    for name, value in numbers.items():
        gmsh_module.option.setNumber(name, value)
    for name, (red, green, blue) in colours.items():
        gmsh_module.option.setColor(name, red, green, blue)



def write_geometry_geo(
    step_path: Path,
    geo_path: Path,
    entity_colours: dict[str, tuple[int, int, tuple[int, int, int]]] | None = None,
    show_labels: bool = True,
) -> Path:
    """
    Write a .geo script that loads a STEP file for viewing.

    Args:
        step_path: STEP file to load.
        geo_path: Where to write the script.
        entity_colours: Optional mapping of tag name to
            (dim, list of entity tags, (r, g, b)). Named faces and edges are
            coloured and given a physical group so they appear by name in the
            Gmsh tree. A tag may cover several entities.
        show_labels: Draw the topological tag number on each face.

    Returns:
        The path written.
    """
    step_path = Path(step_path).resolve()
    geo_path = Path(geo_path)
    geo_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "// Generated by the FEA pipeline. Safe to delete; it is rewritten on demand.",
        f"// Source geometry: {step_path.name}",
        "",
        'SetFactory("OpenCASCADE");',
        "",
        "// Units must be set before the merge, or the STEP header is read",
        "// with the wrong target and every dimension is out by a factor of 1000.",
        f'Geometry.OCCTargetUnit = "{cfg.OCC_TARGET_UNIT}";',
        "",
        # WINDOWS-UNTESTED [W-006]: the Merge lines the pipeline writes with forward slashes (drive letter, folder with a space, long form after Path.resolve) make Gmsh load the STEP file and the mesh on Windows: verified headless with the Gmsh Python API on Windows Server 2025 and 2022, where a raw backslash path in a .geo also loaded, so as_posix() is harmless but was not required there; the official gmsh.exe 4.15.2 in batch mode (T08, runs 5 and 6, both Windows versions) also loaded the pipeline's CRLF .geo through its forward-slash Merge path and wrote a mesh | RISK: HIGH | VERIFY: on a real Windows desktop, tag and view a part in a project under a path with a space in the native Gmsh window; the part appears and the tagging round trip returns the named groups
        f'Merge "{step_path.as_posix()}";',
        "",
        "Geometry.Surfaces = 1;",
        "Geometry.SurfaceType = 2;",
        f"Geometry.SurfaceLabels = {1 if show_labels else 0};",
        # Curve labels are deliberately NOT enabled alongside surface labels.
        # Drawing both overprints them into unreadable clutter, and the face
        # numbers are what the tagging workflow needs.
        "Geometry.CurveLabels = 0;",
        "Geometry.Points = 0;",
        "Geometry.Curves = 1;",
        "Geometry.LineWidth = 2;",
        "General.Axes = 3;",
        "General.SmallAxes = 1;",
        "General.RotationCenterGravity = 1;",
    ]

    if entity_colours:
        lines += ["", "// Tagged entities"]
        for name, (dim, tags, (red, green, blue)) in sorted(entity_colours.items()):
            keyword = "Surface" if dim == 2 else "Curve"
            listed = ", ".join(str(t) for t in (tags if isinstance(tags, list) else [tags]))
            lines.append(
                f"Color {{{red}, {green}, {blue}}} {{ {keyword}{{{listed}}}; }}"
            )
            lines.append(f'Physical {keyword}("{name}") = {{{listed}}};')
        if any(dim == 1 for dim, _tags, _colour in entity_colours.values()):
            lines.append("")
            lines.append("// Tagged edges are drawn thicker so they stand out.")
            lines.append("Geometry.LineWidth = 4;")

    # WINDOWS-UNTESTED [W-007]: write_text in text mode writes CRLF line endings on Windows (verified: every line CRLF in the files written by the viewer and tagging writers) and Gmsh reads CRLF and LF variants of the same .geo with identical results (Gmsh Python API, Windows Server 2025 and 2022); the official gmsh.exe 4.15.2 parsed such a CRLF-only file in batch mode (T08, runs 5 and 6, both Windows versions), and the .geo written by hex_edge_tagging.py is covered only by sharing the same write call | RISK: LOW | VERIFY: open a .geo written on Windows in the native Gmsh window and confirm it loads with no errors
    geo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote viewer script: %s", geo_path)
    return geo_path


def _mesh_display_lines(is_hex: bool) -> list[str]:
    """mesh_display_options() as .geo statements."""
    numbers, colours = mesh_display_options(is_hex)
    lines = [f"{name} = {value:g};" for name, value in numbers.items()]
    lines += [f"{name} = {{{r}, {g}, {b}}};" for name, (r, g, b) in colours.items()]
    return lines


def write_mesh_geo(mesh_path: Path, geo_path: Path, show_volume_edges: bool = False) -> Path:
    """
    Write a .geo script that loads a generated mesh for viewing.

    Args:
        mesh_path: The .msh file.
        geo_path: Where to write the script.
        show_volume_edges: Whether to draw Mesh.VolumeEdges. False (the
            default) matches this project's original tet-only behaviour:
            every tet solid face carries a genuine 2D surface mesh, so
            Mesh.SurfaceEdges alone draws every element boundary cleanly,
            and suppressing VolumeEdges avoids visual clutter from
            internal tetrahedra edges. A hex mesh built via the guided
            transfinite path (meshing/hex_mesher.py) is different: only
            the tagged BC/load faces get a real 2D physical group - the
            long side walls have no 2D surface mesh at all, only 3D
            volume elements - so with VolumeEdges off, those walls render
            as an apparently undivided solid block even when genuinely,
            correctly subdivided (confirmed directly: a real, independently-
            verified 100x5x5 hex mesh rendered this way). Callers viewing a
            hex mesh must pass True. See viewing/gmsh_viewer.py's own
            _has_hex_elements() for how view_mesh() decides this
            automatically from the mesh's own element types.

    Returns:
        The path written.
    """
    mesh_path = Path(mesh_path).resolve()
    geo_path = Path(geo_path)
    geo_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "// Generated by the FEA pipeline. Safe to delete; it is rewritten on demand.",
        f"// Mesh: {mesh_path.name}",
        "",
        # WINDOWS-UNTESTED [W-006]: the Merge lines the pipeline writes with forward slashes (drive letter, folder with a space, long form after Path.resolve) make Gmsh load the STEP file and the mesh on Windows: verified headless with the Gmsh Python API on Windows Server 2025 and 2022, where a raw backslash path in a .geo also loaded, so as_posix() is harmless but was not required there; the official gmsh.exe 4.15.2 in batch mode (T08, runs 5 and 6, both Windows versions) also loaded the pipeline's CRLF .geo through its forward-slash Merge path and wrote a mesh | RISK: HIGH | VERIFY: on a real Windows desktop, tag and view a part in a project under a path with a space in the native Gmsh window; the part appears and the tagging round trip returns the named groups
        f'Merge "{mesh_path.as_posix()}";',
        "",
        *_mesh_display_lines(show_volume_edges),
        "",
        "// Named physical groups are listed under Tools > Visibility,",
        "// where each can be toggled to confirm which elements it covers.",
    ]

    # WINDOWS-UNTESTED [W-007]: write_text in text mode writes CRLF line endings on Windows (verified: every line CRLF in the files written by the viewer and tagging writers) and Gmsh reads CRLF and LF variants of the same .geo with identical results (Gmsh Python API, Windows Server 2025 and 2022); the official gmsh.exe 4.15.2 parsed such a CRLF-only file in batch mode (T08, runs 5 and 6, both Windows versions), and the .geo written by hex_edge_tagging.py is covered only by sharing the same write call | RISK: LOW | VERIFY: open a .geo written on Windows in the native Gmsh window and confirm it loads with no errors
    geo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote viewer script: %s", geo_path)
    return geo_path
