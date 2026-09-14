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
        import numpy as np
        import pyvista as pv
    except ImportError as exc:
        raise PipelineError(
            "pyvista is not installed, so the quick viewer is unavailable.\n"
            "Install it with:\n    pip install pyvista"
        ) from exc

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

    summary = {
        "max_displacement_mm": max_displacement,
        "field": field,
        "peak_value": peak_value,
        "peak_unit": unit,
        "scale_factor": scale,
        "nodes": int(mesh.n_points),
        "cells": int(mesh.n_cells),
    }

    print()
    print(f"QUICK VIEW: {vtu_path.name}")
    print("-" * 52)
    print(f"  nodes / elements : {mesh.n_points} / {mesh.n_cells}")
    print(f"  max displacement : {max_displacement:.6g} mm")
    print(f"  peak {field:<12}: {peak_value:.6g} {unit}")
    print(f"  deformation scale: {scale:.4g}x  "
          f"({'true scale' if abs(scale - 1.0) < 1e-9 else 'exaggerated'})")
    print("-" * 52)

    if equilibrium_report:
        print()
        print(equilibrium_report.rstrip())

    if material is not None and "S_Mises" in mesh.point_data:
        from postprocessing import frd_parser
        banner = frd_parser.yield_banner(
            {"mises": np.asarray(mesh.point_data["S_Mises"])}, material
        )
        if banner:
            print()
            print(banner)

    if equilibrium_report and "DOES NOT BALANCE" in equilibrium_report:
        from postprocessing import equilibrium as equilibrium_module
        print()
        print(equilibrium_module.equilibrium_banner(equilibrium_report))
    print()

    warped = mesh.warp_by_vector("U", factor=scale)

    plotter = pv.Plotter(off_screen=screenshot is not None, window_size=(1280, 800))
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
        f"{vtu_path.stem}\n"
        f"max displacement  {max_displacement:.4g} mm\n"
        f"peak {field}  {peak_value:.4g} {unit}\n"
        f"deformation scale  x{scale:.4g}",
        position="upper_left",
        font_size=10,
        color="black",
    )
    plotter.add_axes(color="black")
    plotter.view_isometric()

    if screenshot is not None:
        screenshot = Path(screenshot)
        screenshot.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(str(screenshot))
        plotter.close()
        log.info("Screenshot written: %s", screenshot)
        summary["screenshot"] = str(screenshot)
    else:
        print("Close the window to return to the terminal.")
        plotter.show()

    return summary
