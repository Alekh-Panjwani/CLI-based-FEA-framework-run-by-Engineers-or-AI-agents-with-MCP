"""
Instant results viewer.

Opens an interactive window showing the deformed shape, coloured by a chosen
field, in a couple of seconds. It is for the question you ask twenty times a
day - "did it deform the way I expected, and where is the peak?" - not for
interrogating a result properly. ParaView remains the tool for clipping,
slicing, probing and comparing.

DEFORMATION SCALING
-------------------
The deformation is exaggerated, because real elastic deflections are usually
invisible at true scale. By default the scale factor is chosen so the largest
displacement equals 5% of the model's diagonal, which makes the deformed shape
legible on any part regardless of size or load. The factor actually used is
printed and shown on screen, because a deformed-shape plot with an unstated
scale factor is a misleading picture.

Pass `--scale 1` for true scale.
"""

import warnings
from pathlib import Path
from typing import Any

from core.logging_setup import PipelineError, get_logger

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


def _build_scene(pv, mesh, warped, scalar_name: str, field: str, unit: str,
                 title: str, max_displacement: float, peak_value: float,
                 scale: float, show_undeformed: bool, off_screen: bool):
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
            "title": f"{field} [{unit}]" if unit else field,
            "color": "black",
            "n_labels": 6,
            "fmt": "%.4g",
        },
    )

    plotter.add_text(
        f"{title}\n"
        f"max displacement  {max_displacement:.4g} mm\n"
        f"peak {field}  {peak_value:.4g} {unit}\n"
        f"deformation scale  x{scale:.4g}",
        position="upper_left",
        font_size=10,
        color="black",
    )
    plotter.add_axes(color="black")
    plotter.view_isometric()
    return plotter


def _load_and_prepare(vtu_path: Path, field: str, scale: float | None,
                      show_undeformed: bool):
    """
    Shared setup: load the VTU, compute the deformation scale and peak
    values, and warp by the displacement field. Used by both quick_view()
    (the interactive window) and render_isometric_png() (the report's
    standalone off-screen render), so the two never compute these numbers
    independently or risk drifting apart.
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
    if field not in mesh.point_data:
        raise PipelineError(
            f"Field '{field}' is not in {vtu_path.name}. Available fields: "
            f"{list(mesh.point_data.keys())}"
        )

    displacement = np.asarray(mesh.point_data["U"])
    magnitude = np.linalg.norm(displacement, axis=1)
    max_displacement = float(magnitude.max())

    diagonal = float(np.linalg.norm(np.array(mesh.bounds[1::2]) - np.array(mesh.bounds[0::2])))
    if scale is None:
        if max_displacement <= 0.0:
            scale = 1.0
        else:
            scale = (DEFAULT_TARGET_FRACTION * diagonal) / max_displacement
    scale = float(scale)

    values = np.asarray(mesh.point_data[field])
    if values.ndim > 1:
        values = np.linalg.norm(values, axis=1)
        scalar_name = f"{field} (magnitude)"
        mesh.point_data[scalar_name] = values
    else:
        scalar_name = field

    unit = FIELD_UNITS.get(field, "")
    peak_index = int(np.argmax(np.abs(values)))
    peak_value = float(values[peak_index])

    warped = mesh.warp_by_vector("U", factor=scale)

    return pv, mesh, warped, scalar_name, unit, max_displacement, peak_value, scale


def render_isometric_png(vtu_path: Path, png_path: Path, field: str = "S_Mises",
                         scale: float | None = None,
                         show_undeformed: bool = True) -> Path:
    """
    Save a standalone, off-screen isometric render to png_path, using the
    exact same scene setup (_build_scene) the interactive window uses -
    for the results report, which needs the PNG to exist BEFORE the
    (blocking) interactive window is ever opened, so the report can open
    in the browser first. Independent of quick_view() entirely: calling
    this does not open, and is not affected by, the interactive window.
    """
    try:
        (pv, mesh, warped, scalar_name, unit, max_displacement, peak_value,
         scale) = _load_and_prepare(vtu_path, field, scale, show_undeformed)
    except ImportError as exc:
        raise PipelineError(
            "pyvista is not installed, so the report render is unavailable.\n"
            "Install it with:\n    pip install pyvista"
        ) from exc

    plotter = _build_scene(
        pv, mesh, warped, scalar_name, field, unit, Path(vtu_path).stem,
        max_displacement, peak_value, scale, show_undeformed, off_screen=True,
    )
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(png_path))
    plotter.close()
    log.info("Report render written: %s", png_path)
    return png_path


def quick_view(
    vtu_path: Path,
    field: str = "S_Mises",
    scale: float | None = None,
    show_undeformed: bool = True,
    screenshot: Path | None = None,
    material: dict[str, Any] | None = None,
    equilibrium_report: str | None = None,
) -> dict[str, Any]:
    """
    Open an interactive window showing the deformed, contoured result.

    Args:
        vtu_path: Path to the converted VTU file.
        field: Point-data array to colour by. `S_Mises` by default.
        scale: Deformation scale factor. None selects one automatically.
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

    Returns:
        Dictionary of the values reported on screen.
    """
    try:
        (pv, mesh, warped, scalar_name, unit, max_displacement, peak_value,
         scale) = _load_and_prepare(vtu_path, field, scale, show_undeformed)
    except ImportError as exc:
        raise PipelineError(
            "pyvista is not installed, so the quick viewer is unavailable.\n"
            "Install it with:\n    pip install pyvista"
        ) from exc

    vtu_path = Path(vtu_path)
    summary = {
        "max_displacement_mm": max_displacement,
        "field": field,
        "peak_value": peak_value,
        "peak_unit": unit,
        "scale_factor": scale,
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
        "peak %s %.6g %s, deformation scale x%.4g",
        vtu_path.name, mesh.n_points, mesh.n_cells, max_displacement,
        field, peak_value, unit, scale,
    )
    if equilibrium_report:
        log.info("Equilibrium report:\n%s", equilibrium_report.rstrip())
    if material is not None and "S_Mises" in mesh.point_data:
        import numpy as np
        from postprocessing import frd_parser
        banner = frd_parser.yield_banner(
            {"mises": np.asarray(mesh.point_data["S_Mises"])}, material
        )
        if banner:
            log.info("Yield banner:\n%s", banner)

    plotter = _build_scene(
        pv, mesh, warped, scalar_name, field, unit, vtu_path.stem,
        max_displacement, peak_value, scale, show_undeformed,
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
