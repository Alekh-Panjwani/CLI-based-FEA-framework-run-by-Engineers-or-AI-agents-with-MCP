"""
Narrow click-to-tag adapter: identify which rectangle side is cross-A and
which is cross-B, for guided hex mesh setup (Part 3a).

This is NOT a new tagging system. It reuses tagging/interactive.py's own
.geo-round-trip mechanism (write a .geo, hand it to the native Gmsh
application, wait for the window to close, read back whichever
`Physical Curve(...)` declarations the user created) unchanged in
mechanism, adapted only to this feature's specific, narrow need: exactly
two edges, named CROSS_A and CROSS_B, out of the four rectangle-side
edges meshing.rectangular_cross_section.detect_rectangle() already found.
The general N-edges-from-a-shared-vertex tagging system discussed
separately is explicitly out of scope here.

The viewer highlights the axial direction and cap faces (already known
from the sweep classifier - nothing new to derive) so the user can
orient themselves, then asks them to click one edge from each of the two
distinct rectangle side-pairs and name them CROSS_A / CROSS_B.
"""

from __future__ import annotations

import re
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError, get_logger
from viewing import native_gmsh

log = get_logger(__name__)

_REQUIRED_NAMES = ("CROSS_A", "CROSS_B")

_PHYSICAL_CURVE_PATTERN = re.compile(
    r'Physical\s+Curve\s*\(\s*"([^"]+)"\s*(?:,\s*\d+\s*)?\)\s*=\s*\{([^}]*)\}',
    re.IGNORECASE,
)

INSTRUCTIONS = """
================================================================================
  HEX MESH SETUP - identify the two cross-section directions
================================================================================

  Gmsh is opening. The two cap faces and the sweep (axial) direction are
  already known and do not need to be selected.

  This part's cross-section is a rectangle with two distinct side
  directions. Click ONE edge from each direction and name them:

    1. Open  Geometry  >  Physical groups  >  Add  >  Curve
    2. Click one of the rectangle's sides. It highlights.
    3. Type the name  CROSS_A
    4. Press  e  to finish that group
    5. Repeat for the OTHER, distinct side direction, naming it  CROSS_B

  (Any one edge from a given direction is enough - its parallel opposite
  edge is found automatically.)

  Useful keys:
    e       finish the current selection
    q       abort the current selection
    u       undo the last click

  When you are finished, CLOSE THE GMSH WINDOW. Setup continues here.

================================================================================
"""


def _write_geo(step_path: Path, geo_path: Path, cap_faces: list[int], axis: list[float]) -> Path:
    step_path = Path(step_path).resolve()
    geo_path = Path(geo_path)
    geo_path.parent.mkdir(parents=True, exist_ok=True)

    listed_caps = ", ".join(str(t) for t in cap_faces)
    lines = [
        "// Hex mesh setup: identify cross-A / cross-B. Physical curves you",
        "// create are appended below, and read back when you close the window.",
        "",
        'SetFactory("OpenCASCADE");',
        'Geometry.OCCTargetUnit = "MM";',
        f'Merge "{step_path.as_posix()}";',
        "",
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
        f"// Cap faces (axis {tuple(round(c, 4) for c in axis)}), already known",
        "// from the sweep classifier - shown in a distinct colour for orientation.",
        f"Color {{40, 160, 70}} {{ Surface{{{listed_caps}}}; }}",
        "",
    ]
    # WINDOWS-UNTESTED [W-007]: write_text in text mode writes CRLF line endings on Windows (verified: every line CRLF in the files written by the viewer and tagging writers) and Gmsh reads CRLF and LF variants of the same .geo with identical results (Gmsh Python API, Windows Server 2025 and 2022); the official gmsh.exe 4.15.2 parsed such a CRLF-only file in batch mode (T08, runs 5 and 6, both Windows versions), and the .geo written by hex_edge_tagging.py is covered only by sharing the same write call | RISK: LOW | VERIFY: open a .geo written on Windows in the native Gmsh window and confirm it loads with no errors
    geo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return geo_path


def _parse(geo_path: Path) -> dict[str, list[int]]:
    text = Path(geo_path).read_text(encoding="utf-8")
    groups: dict[str, list[int]] = {}
    for name, body in _PHYSICAL_CURVE_PATTERN.findall(text):
        key = name.strip().upper()
        tags = [int(piece.strip()) for piece in body.split(",") if piece.strip()]
        groups.setdefault(key, [])
        groups[key].extend(t for t in tags if t not in groups[key])
    return groups


def tag_cross_sections(
    run_dir: Path, step_path: Path, cap_faces: list[int], axis: list[float],
) -> tuple[int, int]:
    """
    Run a click-to-tag session to identify one edge each for CROSS_A and
    CROSS_B.

    Returns:
        (cross_a_tag, cross_b_tag) - one representative curve tag for
        each of the two distinct rectangle side directions, as clicked.

    Raises:
        PipelineError: If no native Gmsh is available, or if the session
            did not produce exactly one CROSS_A and one CROSS_B curve.
    """
    if native_gmsh.gui_disabled():
        raise PipelineError(
            f"Hex mesh setup needs the Gmsh window to click-tag cross-A/cross-B, but "
            f"{native_gmsh.NO_GUI_ENV} is set, so no window was opened and nothing was "
            f"changed. Unset {native_gmsh.NO_GUI_ENV} to tag interactively."
        )

    native = native_gmsh.find_native_gmsh()
    if native is None:
        raise PipelineError(
            "Hex mesh setup needs the native Gmsh application to click-tag "
            "cross-A/cross-B, which was not found.\n" + native_gmsh.INSTALL_HINT
        )

    geo_path = run_layout.hex_geo_file(run_dir)
    _write_geo(step_path, geo_path, cap_faces, axis)

    print(INSTRUCTIONS)
    native_gmsh.launch(native, geo_path)

    groups = _parse(geo_path)
    missing = [name for name in _REQUIRED_NAMES if name not in groups]
    if missing:
        raise PipelineError(
            f"Missing {', '.join(missing)} - both CROSS_A and CROSS_B must be "
            f"named as Physical Curves before closing the Gmsh window. "
            f"Nothing was changed; re-run hex setup for this run."
        )

    for name in _REQUIRED_NAMES:
        if len(groups[name]) != 1:
            raise PipelineError(
                f"{name} has {len(groups[name])} edge(s) tagged; exactly one "
                f"edge is expected per direction (its parallel opposite is "
                f"found automatically). Re-run hex setup for this run."
            )

    cross_a_tag = groups["CROSS_A"][0]
    cross_b_tag = groups["CROSS_B"][0]
    log.info("Hex cross-section tagged: CROSS_A=%d, CROSS_B=%d", cross_a_tag, cross_b_tag)
    return cross_a_tag, cross_b_tag
