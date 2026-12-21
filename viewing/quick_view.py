"""
Instant results viewer.

Opens an interactive window showing the deformed shape, coloured by a chosen
field, in a couple of seconds. It is for the question you ask twenty times a
day - "did it deform the way I expected, and where is the peak?" - not for
interrogating a result properly. ParaView remains the tool for clipping,
slicing, probing and comparing.

DEFORMATION SCALING
-------------------
Four scale modes, named rather than left as a bare number so the on-screen
text and the report caption can say plainly what kind of scale is in play:

    "true"    factor 1.0 - the real, undistorted shape.
    "auto"    the original rule: the largest displacement is drawn at
              DEFAULT_TARGET_FRACTION of the model's diagonal. This can
              SHRINK a genuinely large deflection to look smaller on screen
              than it really is (a 263.7mm deflection on a 400mm beam was
              once drawn at x0.076) - legible at any size, but misleading
              about just how large a large deflection really is.
    "default" the sensible choice when no explicit preference is given: true
              scale (1.0) for a run whose ANALYSIS declares nlgeom=True
              (a large-deflection run's whole point is to see how much it
              really moves), otherwise max(1.0, the "auto" factor) - the
              auto rule still ENLARGES a genuinely tiny linear deflection to
              stay legible, but never shrinks one, unlike plain "auto".
    <number>  that literal factor, exactly as before this scale-mode system
              existed - a bare positive number keeps working unchanged.

The factor actually used, which of the above modes produced it, and (for
"auto") whether it shrinks or enlarges the real displacement, are all
printed and shown on screen, because a deformed-shape plot with an unstated
scale factor is a misleading picture.

Pass `--scale true` for true scale, `--scale auto` for the original
always-5%-of-diagonal rule, or a number for an explicit factor.
"""

import warnings
from pathlib import Path
from typing import Any

from core import run_layout
from core.logging_setup import PipelineError, get_logger
from viewing import fields as field_catalogue

log = get_logger(__name__)

FIELD_UNITS = {
    "S_Mises": "MPa",
    "S": "MPa",
    "S_Principal": "MPa",
    "U": "mm",
    "RF": "N",
    "ERROR": "%",
}

DEFAULT_TARGET_FRACTION = 0.05
"""Largest displacement is scaled to this fraction of the model diagonal."""

# MESH EDGES - drawn over the field colouring in the interactive window AND in the report renders,
# because both are built by _build_scene() below (one setup path, never two).
EDGE_COLOUR = (25, 25, 25)
EDGE_LINE_WIDTH = 1.0
"""Thin: one pixel, so a fine mesh does not turn solid black."""
EDGE_OPACITY_MAX = 0.6
EDGE_OPACITY_MIN = 0.12
EDGE_FULL_OPACITY_FACES = 4000
"""Up to this many surface faces the edges are drawn at EDGE_OPACITY_MAX; beyond it the opacity
falls as the square root of the face count (4x the faces, half the opacity) down to
EDGE_OPACITY_MIN, so a very dense mesh shows as a faint texture and not a black block."""
EDGE_TOGGLE_KEY = "k"
"""Key that toggles the edges in the interactive window. Not bound by PyVista (its own events
are b, v, C, q, Up, Down, plus, minus - read from the installed plotter.py and checked against a
live plotter) and not bound by VTK's default interactor style (which uses m, q, e, f, u, r, w, s,
p and 3); checked by sending the key to a plotter in tests/test_mesh_edges.py."""


CHECKBOX_POSITION = (20, 130)
CHECKBOX_SIZE = 28
"""Pixels: bottom-left corner of the "Mesh edges" checkbox and its side, above the axes widget."""


def edge_opacity(n_faces: int) -> float:
    """Opacity of the mesh edges for a surface of `n_faces` faces (see EDGE_FULL_OPACITY_FACES)."""
    if n_faces <= EDGE_FULL_OPACITY_FACES:
        return EDGE_OPACITY_MAX
    return max(EDGE_OPACITY_MIN, EDGE_OPACITY_MAX * (EDGE_FULL_OPACITY_FACES / n_faces) ** 0.5)


def build_edge_mesh(warped):
    """
    The element edges of the deformed surface, as line cells, using the CORNER nodes only
    (nonlinear_subdivision=0): a quadratic element's edge is one line, not the several
    sub-segments that colouring uses, so the lines show the real element size.
    Returns (edges polydata, number of surface faces).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surface = warped.extract_surface(nonlinear_subdivision=0)
    return surface.extract_all_edges(), int(surface.n_cells)


def run_is_nlgeom(run_dir: Path) -> bool:
    """
    Whether a run's own run_config.py declares ANALYSIS with nlgeom=True.

    Best-effort: a missing or unreadable configuration is treated as "not
    nlgeom" (the ordinary, far more common case) rather than raising -
    looking at a result must not be blockable by a configuration problem,
    matching view.py's own load_run_material() posture.
    """
    config_path = run_layout.config_file(run_dir)
    if not config_path.is_file():
        return False
    try:
        from solving.analysis_options import parse_analysis

        from core.config_loader import load_config_module

        module = load_config_module(config_path, "_view_run_config")
        return parse_analysis(getattr(module, "ANALYSIS", None)).nlgeom
    except Exception:  # noqa: BLE001 - never block a view over this
        return False


def resolve_scale(scale_mode: str | float, max_displacement: float,
                  diagonal: float, nlgeom: bool) -> tuple[float, str, bool | None]:
    """
    Resolve a scale argument (see this module's own docstring for the four
    modes) to a concrete factor.

    Returns:
        (factor, mode_label, shrinks) - mode_label is one of "true", "auto"
        or "default" (never the literal number for a numeric scale, so a
        caller can still show the actual mode by its own name); shrinks is
        True/False for "auto" (whether this factor is below 1.0), else
        None (a concept that only applies to "auto").
    """
    def auto_factor() -> float:
        if max_displacement <= 0.0:
            return 1.0
        return (DEFAULT_TARGET_FRACTION * diagonal) / max_displacement

    if isinstance(scale_mode, (int, float)) and not isinstance(scale_mode, bool):
        return float(scale_mode), "number", None

    mode = str(scale_mode).strip().lower()
    if mode == "true":
        return 1.0, "true", None
    if mode == "auto":
        factor = auto_factor()
        return factor, "auto", factor < 1.0
    if mode == "default":
        if nlgeom:
            return 1.0, "default (true scale: nlgeom run)", None
        factor = max(1.0, auto_factor())
        return factor, "default (auto, never below 1.0)", None

    try:
        return float(scale_mode), "number", None
    except (TypeError, ValueError):
        raise PipelineError(
            f"Unrecognised scale '{scale_mode}'. Use 'default', 'true', "
            f"'auto', or a positive number."
        ) from None


def _build_scene(pv, mesh, warped, scalar_name: str, field_label: str, unit: str,
                 title: str, max_displacement: float, peak_value: float,
                 scale: float, scale_mode: str, shrinks: bool | None,
                 increment_caption: str | None, show_undeformed: bool,
                 off_screen: bool, show_edges: bool = True):
    """
    Build the plotter scene (mesh, undeformed silhouette, colour map, text,
    camera) - factored out so the interactive window and the off-screen
    isometric render used by the results report are built from the exact
    same setup, rather than duplicating camera/lighting/colour logic in a
    second place.
    """
    plotter = pv.Plotter(off_screen=off_screen, window_size=(1280, 800))
    plotter.set_background("white")

    if show_undeformed:
        # Feature edges only, not the full surface wireframe: the undeformed
        # shape is a reference silhouette, and drawing every element edge over
        # the result obscures the thing being looked at.
        with warnings.catch_warnings():
            # pyvista is mid-way through changing a default here; the current
            # behaviour is the one wanted either way.
            warnings.simplefilter("ignore")
            surface = mesh.extract_surface()
        try:
            silhouette = surface.extract_feature_edges(
                feature_angle=30,
                boundary_edges=True,
                feature_edges=True,
                manifold_edges=False,
                non_manifold_edges=False,
            )
        except Exception:  # noqa: BLE001 - fall back on any pyvista API change
            silhouette = surface
        plotter.add_mesh(silhouette, color="dimgrey", line_width=2, opacity=0.55)

    plotter.add_mesh(
        warped,
        scalars=scalar_name,
        cmap="turbo",
        show_edges=False,
        scalar_bar_args={
            "title": f"{field_label} [{unit}]" if unit else field_label,
            "color": "black",
            "n_labels": 6,
            "fmt": "%.4g",
        },
    )

    scale_line = f"deformation scale  x{scale:.4g}  ({scale_mode})"
    if shrinks is True:
        scale_line += "  - SHRINKS the real deflection"
    elif shrinks is False:
        scale_line += "  - enlarges the real deflection"
    lines = [
        title,
        f"max displacement  {max_displacement:.4g} mm",
        f"peak {field_label}  {peak_value:.4g} {unit}",
        scale_line,
    ]
    if increment_caption:
        lines.append(increment_caption)
    plotter.add_text(
        "\n".join(lines),
        position="upper_left",
        font_size=10,
        color="black",
    )
    # Mesh edges over the field colouring: thin, dark, translucent on a dense mesh.
    edges, n_faces = build_edge_mesh(warped)
    edge_actor = plotter.add_mesh(
        edges, color=EDGE_COLOUR, line_width=EDGE_LINE_WIDTH,
        opacity=edge_opacity(n_faces), lighting=False, name="mesh_edges",
    )
    # Pull the lines slightly toward the camera so they are not broken up by the faces they lie on.
    edge_actor.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
    edge_actor.GetMapper().SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, -2.0)
    edge_actor.SetVisibility(bool(show_edges))
    if not off_screen:
        # A visible checkbox (bottom left, above the axes) with its label, and the key as a
        # shortcut. Both go through set_edges(), and the key also moves the checkbox.
        checkbox = None

        def set_edges(visible: bool) -> None:
            edge_actor.SetVisibility(bool(visible))
            if checkbox is not None:
                checkbox.GetRepresentation().SetState(1 if visible else 0)
            plotter.render()

        checkbox = plotter.add_checkbox_button_widget(
            set_edges, value=bool(show_edges), position=CHECKBOX_POSITION, size=CHECKBOX_SIZE,
            border_size=2, color_on="black", color_off="white", background_color="lightgrey",
        )
        plotter.add_text(
            f"Mesh edges  (key {EDGE_TOGGLE_KEY.upper()})",
            position=(CHECKBOX_POSITION[0] + CHECKBOX_SIZE + 10, CHECKBOX_POSITION[1] + 6),
            font_size=12, color="black", name="mesh_edges_label",
        )
        plotter.add_key_event(
            EDGE_TOGGLE_KEY, lambda: set_edges(not edge_actor.GetVisibility()))
    plotter.add_axes(color="black")
    plotter.view_isometric()
    return plotter


def _load_and_prepare(vtu_path: Path, field: str, scale: Any,
                      show_undeformed: bool, nlgeom: bool = False):
    """
    Shared setup: load the VTU, resolve the field via the shared catalogue
    (viewing.fields), compute the deformation scale and peak values, and
    warp by the displacement field. Used by both quick_view() (the
    interactive window) and render_isometric_png() (the report's
    standalone off-screen render), so the two never compute these numbers
    independently or risk drifting apart.

    `field` is a catalogue key (e.g. "U_y", "S_max") - see viewing/fields.py.
    `scale` is "default", "true", "auto", or a number - see this module's
    own docstring.
    """
    import numpy as np
    import pyvista as pv

    vtu_path = Path(vtu_path)
    if not vtu_path.is_file():
        raise PipelineError(f"VTU file not found: {vtu_path}")

    mesh = pv.read(str(vtu_path))

    if "U" not in mesh.point_data:
        raise PipelineError(
            f"{vtu_path.name} contains no displacement field 'U'. Available fields: "
            f"{list(mesh.point_data.keys())}"
        )

    spec = field_catalogue.get_field(field)
    if spec.source not in mesh.point_data:
        raise PipelineError(
            f"Field '{field}' (source '{spec.source}') is not in {vtu_path.name}. "
            f"Available fields: {list(mesh.point_data.keys())}"
        )

    displacement = np.asarray(mesh.point_data["U"])
    magnitude = np.linalg.norm(displacement, axis=1)
    max_displacement = float(magnitude.max())

    diagonal = float(np.linalg.norm(np.array(mesh.bounds[1::2]) - np.array(mesh.bounds[0::2])))
    resolved_scale, scale_mode, shrinks = resolve_scale(
        scale if scale is not None else "default", max_displacement, diagonal, nlgeom,
    )

    values, scalar_name = field_catalogue.extract_scalar(mesh, spec)
    unit = spec.unit
    peak_index = int(np.argmax(np.abs(values)))
    peak_value = float(values[peak_index])

    warped = mesh.warp_by_vector("U", factor=resolved_scale)

    return (pv, mesh, warped, scalar_name, spec.label, unit, max_displacement,
            peak_value, resolved_scale, scale_mode, shrinks)


def render_isometric_png(vtu_path: Path, png_path: Path, field: str = "S_Mises",
                         scale: Any = None,
                         show_undeformed: bool = True, nlgeom: bool = False,
                         increment_caption: str | None = None) -> Path:
    """
    Save a standalone, off-screen isometric render to png_path, using the
    exact same scene setup (_build_scene) the interactive window uses -
    for the results report, which needs the PNG to exist BEFORE the
    (blocking) interactive window is ever opened, so the report can open
    in the browser first. Independent of quick_view() entirely: calling
    this does not open, and is not affected by, the interactive window.
    """
    try:
        (pv, mesh, warped, scalar_name, field_label, unit, max_displacement,
         peak_value, resolved_scale, scale_mode, shrinks) = _load_and_prepare(
            vtu_path, field, scale, show_undeformed, nlgeom,
        )
    except ImportError as exc:
        raise PipelineError(
            "pyvista is not installed, so the report render is unavailable.\n"
            "Install it with:\n    pip install pyvista"
        ) from exc

    plotter = _build_scene(
        pv, mesh, warped, scalar_name, field_label, unit, Path(vtu_path).stem,
        max_displacement, peak_value, resolved_scale, scale_mode, shrinks,
        increment_caption, show_undeformed, off_screen=True,
    )
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(png_path))
    plotter.close()
    log.info("Report render written: %s", png_path)
    return {
        "png_path": png_path,
        "field": field,
        "field_label": field_label,
        "unit": unit,
        "peak_value": peak_value,
        "max_displacement_mm": max_displacement,
        "scale_factor": resolved_scale,
        "scale_mode": scale_mode,
        "shrinks": shrinks,
    }


def quick_view(
    vtu_path: Path,
    field: str = "S_Mises",
    scale: Any = None,
    show_undeformed: bool = True,
    screenshot: Path | None = None,
    material: dict[str, Any] | None = None,
    equilibrium_report: str | None = None,
    nlgeom: bool = False,
    increment_caption: str | None = None,
) -> dict[str, Any]:
    """
    Open an interactive window showing the deformed, contoured result.

    Args:
        vtu_path: Path to the converted VTU file.
        field: Catalogue key to colour by (viewing.fields). `S_Mises` by default.
        scale: "default", "true", "auto", a number, or None (same as "default").
        show_undeformed: Draw the undeformed outline as a wireframe for reference.
        screenshot: If given, render off-screen to this image instead of opening
            a window. Useful on headless machines.
        material: Material definition, so the peak stress can be reported against
            its yield strength. Looking at a result is exactly the moment that
            matters, so the check is repeated here rather than left in the run
            output alone.
        equilibrium_report: The equilibrium check saved when the run was solved.
            Replayed rather than recomputed, because it describes the run that
            produced these results - the configuration may have changed since.
        nlgeom: Whether this run's ANALYSIS declares nlgeom=True - decides what
            "default" scale resolves to (see resolve_scale()).
        increment_caption: Optional "increment N of M (load xx%)" string shown
            on screen alongside the scale/peak text.

    Returns:
        Dictionary of the values reported on screen.
    """
    from viewing import native_gmsh  # the one FEA_NO_GUI predicate (G2.38.2.a)
    if screenshot is None and native_gmsh.gui_disabled():
        raise PipelineError(
            native_gmsh.window_refusal("The results window")
            + f" Use --screenshot for an off-screen picture, or unset {native_gmsh.NO_GUI_ENV}."
        )
    try:
        (pv, mesh, warped, scalar_name, field_label, unit, max_displacement,
         peak_value, resolved_scale, scale_mode, shrinks) = _load_and_prepare(
            vtu_path, field, scale, show_undeformed, nlgeom,
        )
    except ImportError as exc:
        raise PipelineError(
            "pyvista is not installed, so the quick viewer is unavailable.\n"
            "Install it with:\n    pip install pyvista"
        ) from exc

    vtu_path = Path(vtu_path)
    summary = {
        "max_displacement_mm": max_displacement,
        "field": field,
        "field_label": field_label,
        "peak_value": peak_value,
        "peak_unit": unit,
        "scale_factor": resolved_scale,
        "scale_mode": scale_mode,
        "shrinks": shrinks,
        "nodes": int(mesh.n_points),
        "cells": int(mesh.n_cells),
    }

    # The full QUICK VIEW / equilibrium / yield banner text used to print
    # here in full. Now that the results report (viewing/report_writer.py)
    # is the actual, better-formatted home for this content, only a short
    # confirmation goes to the console - full detail still goes to the
    # run's own log file exactly like everything else post-cleanup.
    log.info(
        "Quick view: %s, %d nodes / %d cells, max displacement %.6g mm, "
        "peak %s %.6g %s, deformation scale x%.4g (%s)",
        vtu_path.name, mesh.n_points, mesh.n_cells, max_displacement,
        field_label, peak_value, unit, resolved_scale, scale_mode,
    )
    if equilibrium_report:
        log.info("Equilibrium report:\n%s", equilibrium_report.rstrip())
    if material is not None and "S_Mises" in mesh.point_data:
        import numpy as np
        from postprocessing import frd_parser
        banner_input = {"mises": np.asarray(mesh.point_data["S_Mises"])}
        peeq_source = field_catalogue.get_field("PEEQ").source
        if peeq_source in mesh.point_data:
            banner_input["peeq"] = np.asarray(mesh.point_data[peeq_source]).reshape(-1)
        banner = frd_parser.yield_banner(banner_input, material)
        if banner:
            log.info("Yield banner:\n%s", banner)

    plotter = _build_scene(
        pv, mesh, warped, scalar_name, field_label, unit, vtu_path.stem,
        max_displacement, peak_value, resolved_scale, scale_mode, shrinks,
        increment_caption, show_undeformed,
        off_screen=screenshot is not None,
    )

    if screenshot is not None:
        screenshot = Path(screenshot)
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(screenshot))
        plotter.close()
        log.info("Screenshot written: %s", screenshot)
        summary["screenshot"] = str(screenshot)
    else:
        print("  Opening results...")
        # WINDOWS-UNTESTED [W-022]: the in-process PyVista/VTK window and OpenGL driver behave as on macOS: on a headless Windows Server the offscreen render CRASHES the viewer process with an access violation (return code 3221225477, 'osmesa.dll not found', T18, run 10, both Windows versions), so a Windows machine without working OpenGL drivers cannot use the results window or the report render; the .vtu it reads is verified (W-023); a real desktop with a graphics card and its driver is untested | RISK: MEDIUM | VERIFY: on Windows with a real GPU and default drivers, the quick view opens, renders, saves its PNG and closes (checklist item D6)
        plotter.show()

    return summary
