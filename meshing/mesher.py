"""
Meshing stage orchestrator.

Takes a project geometry and a run configuration, and produces a saved mesh file
with named physical groups ready for the solving stage.
"""

from pathlib import Path
from typing import Any

from core.logging_setup import get_logger
from meshing import gmsh_import, mesh_config, physical_groups, tag_resolution

log = get_logger(__name__)


def build_mesh(
    step_path: Path,
    project_dir: Path,
    mesh_path: Path,
    required_tags: set[str],
    element_size: float,
    curvature_elements: int = 12,
    allow_ambiguous_tags: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Run the complete meshing stage.

    Args:
        step_path: Input STEP file.
        project_dir: Project root, used to locate the tag manifest.
        mesh_path: Destination for the generated .msh file.
        required_tags: Tag names the run configuration refers to.
        element_size: Target global element size in millimetres.
        curvature_elements: Curvature-based refinement setting.
        allow_ambiguous_tags: Debugging flag for fingerprint resolution.
        verbose: Whether Gmsh writes progress to the terminal.

    Returns:
        Dictionary of mesh statistics.
    """
    log.info("--- Meshing stage ---")
    gmsh = gmsh_import.import_step(step_path, verbose=verbose)
    try:
        entity_tags = tag_resolution.resolve_project_tags(
            gmsh, project_dir, required_tags, allow_ambiguous=allow_ambiguous_tags
        )
        physical_groups.create_physical_groups(gmsh, entity_tags)

        mesh_config.configure_mesh(
            gmsh, element_size=element_size, curvature_elements=curvature_elements
        )
        stats = mesh_config.generate_mesh(gmsh)

        Path(mesh_path).parent.mkdir(parents=True, exist_ok=True)
        mesh_config.write_mesh(gmsh, mesh_path)

        stats["entity_tags"] = entity_tags
        return stats
    finally:
        gmsh_import.finalize_gmsh()
