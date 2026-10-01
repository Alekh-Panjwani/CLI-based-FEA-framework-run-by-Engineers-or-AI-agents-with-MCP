"""
Gmsh session management and STEP import.

Two details here matter more than they look.

UNITS
-----
`Geometry.OCCTargetUnit` must be set *before* the shapes are imported, not
after. A STEP file declares its own units in its header; OCC reads that
declaration and converts to the target unit on import. Setting the option
afterwards does nothing at all, silently, and every dimension in the model is
then wrong by a factor of 1000.

SHARED GMSH SESSION
-------------------
pygccx calls `gmsh.initialize()` at import time and manages its own named Gmsh
models. This pipeline therefore never calls `initialize()` unconditionally - it
checks first, and works inside its own named model so the two cannot collide.
"""

from pathlib import Path

import gmsh as _gmsh

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MESHING_MODEL_NAME = "fea_pipeline_meshing"


def init_gmsh(verbose: bool = False):
    """
    Ensure a Gmsh session exists and switch to this pipeline's own model.

    Returns:
        The Gmsh module, with the meshing model current.
    """
    if not _gmsh.isInitialized():
        _gmsh.initialize()

    _gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)

    existing = _gmsh.model.list()
    if MESHING_MODEL_NAME in existing:
        _gmsh.model.setCurrent(MESHING_MODEL_NAME)
        _gmsh.model.remove()
    _gmsh.model.add(MESHING_MODEL_NAME)
    _gmsh.model.setCurrent(MESHING_MODEL_NAME)
    return _gmsh


def finalize_gmsh() -> None:
    """Remove this pipeline's Gmsh model. The session itself is left running,
    because pygccx owns it and may still need it."""
    if not _gmsh.isInitialized():
        return
    if MESHING_MODEL_NAME in _gmsh.model.list():
        _gmsh.model.setCurrent(MESHING_MODEL_NAME)
        _gmsh.model.remove()


def import_step(step_path: Path, verbose: bool = False):
    """
    Import a STEP file into a fresh Gmsh model, forcing millimetre units.

    Args:
        step_path: Path to the .step / .stp file.
        verbose: Whether to let Gmsh write to the terminal.

    Returns:
        The Gmsh module, with the geometry imported and synchronised.

    Raises:
        PipelineError: If the file is missing or contains no solid volume.
    """
    step_path = Path(step_path)
    if not step_path.is_file():
        raise PipelineError(f"STEP file not found: {step_path}")

    gmsh = init_gmsh(verbose=verbose)

    # MUST be set before importShapes. See module docstring.
    gmsh.option.setString("Geometry.OCCTargetUnit", cfg.OCC_TARGET_UNIT)

    # WINDOWS-UNTESTED [W-028]: Gmsh API calls that take a Windows path as a string (gmsh.model.occ.importShapes for the STEP file, gmsh.write for the mesh file) accept backslashes, folders with spaces and short 8.3 names exactly as on macOS, and the millimetre setting applied before the import holds: verified headless on Windows Server 2025 and 2022 (T08, T10 and T12, runs 5 to 7): the pipeline's own import_step gave the 20 x 20 x 400 mm bounding box, its own tet mesh writing (meshing/mesh_config.py) and its own hex mesh writing (meshing/hex_mesher.py) wrote meshes into a folder with a space, and the hex mesh equals the Mac's after CRLF is converted to LF (Gmsh writes CRLF on Windows); paths with non-ASCII characters are first tested by T13 in the next CI run, and very long paths are untested | RISK: HIGH | VERIFY: read the T13 rows of the next CI run (a project folder whose name contains non-ASCII characters); then try a path longer than 200 characters
    gmsh.model.occ.importShapes(str(step_path))
    gmsh.model.occ.synchronize()

    volumes = gmsh.model.getEntities(3)
    faces = gmsh.model.getEntities(2)

    if not volumes:
        raise PipelineError(
            f"{step_path.name} contains no 3D solid volume. This pipeline solves solid "
            f"elements only - surface and wireframe geometry cannot be meshed with "
            f"tetrahedra."
        )

    bbox = gmsh.model.getBoundingBox(-1, -1)
    log.info(
        "Imported %s: %d volume(s), %d face(s), units forced to %s",
        step_path.name, len(volumes), len(faces), cfg.OCC_TARGET_UNIT,
    )
    log.info(
        "Bounding box (mm): x [%.3f, %.3f], y [%.3f, %.3f], z [%.3f, %.3f]",
        bbox[0], bbox[3], bbox[1], bbox[4], bbox[2], bbox[5],
    )

    span = max(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2])
    if span < 1e-3:
        raise PipelineError(
            f"The imported geometry spans only {span:.3e} mm. This almost certainly "
            f"means the STEP unit declaration was misread. Check the file header."
        )
    if span > 1e6:
        raise PipelineError(
            f"The imported geometry spans {span:.3e} mm (over a kilometre). Check the "
            f"STEP unit declaration - this is very likely a unit conversion error."
        )

    return gmsh
