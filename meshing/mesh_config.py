"""
Mesh generation settings.

ELEMENT ORDER IS NOT NEGOTIABLE
-------------------------------
This pipeline generates second-order tetrahedra (Gmsh element type 11, which
pygccx maps to CalculiX C3D10) and nothing else.

Linear tetrahedra (C3D4) exhibit severe shear locking in bending. A cantilever
meshed with C3D4 can under-predict tip deflection by tens of percent while
converging cleanly and reporting no error whatsoever - precisely the silent
wrong answer this project is built to prevent. The extra degrees of freedom
that C3D10 costs are not a trade-off worth having a conversation about.

`Mesh.ElementOrder = 2` is asserted after generation, not merely requested.
"""

from core import run_layout
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

TET10_GMSH_TYPE = 11
TET4_GMSH_TYPE = 4


def configure_mesh(
    gmsh,
    element_size: float,
    curvature_elements: int = 12,
    high_order_optimize: int = 1,
) -> None:
    """
    Apply the v1 meshing settings.

    Args:
        gmsh: Gmsh module with geometry imported and synchronised.
        element_size: Target global element edge length, in millimetres.
        curvature_elements: Number of elements Gmsh aims to place around 2*pi of
            curvature. Higher values resolve fillets and holes more finely. Set
            to 0 to disable curvature-based refinement.
        high_order_optimize: Gmsh high-order node optimisation mode. 1 relocates
            midside nodes to avoid inverted quadratic elements on curved faces.
    """
    if element_size <= 0:
        raise PipelineError(f"element_size must be positive, got {element_size}")

    gmsh.option.setNumber("Mesh.ElementOrder", 2)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", high_order_optimize)

    # Full 10-node tetrahedra. pygccx sets this to 1 globally at import time,
    # which is harmless for tets (there is no incomplete quadratic tet) but
    # would silently downgrade hexahedra later, so it is set explicitly here.
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)

    # The hex mesher turns recombination on globally; tets must never inherit it
    # (it would put pyramids into the mesh), so the tet path sets it off itself.
    gmsh.option.setNumber("Mesh.RecombineAll", 0)

    gmsh.option.setNumber("Mesh.MeshSizeMax", element_size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)

    if curvature_elements > 0:
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature_elements)
    else:
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # Delaunay 3D: robust general-purpose algorithm for arbitrary imported solids.
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)

    log.info(
        "Mesh settings: order 2 (C3D10), target size %.4g mm, curvature refinement %s",
        element_size,
        f"{curvature_elements} elements per 2*pi" if curvature_elements > 0 else "off",
    )


def generate_mesh(gmsh) -> dict[str, int]:
    """
    Generate the 3D mesh and verify that it consists of quadratic tetrahedra.

    Returns:
        Dictionary of mesh statistics.

    Raises:
        PipelineError: If meshing produced no volume elements, or produced
            linear tetrahedra.
    """
    gmsh.model.mesh.generate(3)

    element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
    counts = {int(t): len(tags) for t, tags in zip(element_types, element_tags)}

    if not counts:
        raise PipelineError(
            "Meshing produced no volume elements. The geometry may contain "
            "non-manifold or unhealed faces."
        )

    if TET4_GMSH_TYPE in counts:
        raise PipelineError(
            f"The mesh contains {counts[TET4_GMSH_TYPE]} linear tetrahedra (C3D4). "
            f"Linear tets lock badly in bending and will produce a confidently wrong "
            f"deflection. Element order 2 was requested but not honoured - "
            f"investigate before solving."
        )

    if TET10_GMSH_TYPE not in counts:
        raise PipelineError(
            f"The mesh contains no quadratic tetrahedra. Volume element types found: "
            f"{sorted(counts)}. This pipeline supports C3D10 only in v1."
        )

    node_tags, _, _ = gmsh.model.mesh.getNodes()
    stats = {
        "nodes": len(node_tags),
        "tet10_elements": counts[TET10_GMSH_TYPE],
    }
    log.info(
        "Mesh generated: %d nodes, %d C3D10 elements",
        stats["nodes"], stats["tet10_elements"],
    )
    return stats


def write_mesh(gmsh, mesh_path) -> None:
    """
    Write the mesh to disk.

    The mesh is persisted rather than held in memory so that a second run can
    reuse the identical mesh with different loads. Re-meshing between runs
    changes node numbering, which makes two results not directly comparable.
    """
    mesh_path = str(run_layout.ensure_parent(mesh_path))
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.SaveAll", 0)  # physical groups only
    # WINDOWS-UNTESTED [W-028]: Gmsh API calls that take a Windows path as a string (gmsh.model.occ.importShapes for the STEP file, gmsh.write for the mesh file) accept backslashes, folders with spaces and short 8.3 names exactly as on macOS, and the millimetre setting applied before the import holds: verified headless on Windows Server 2025 and 2022 (T08, T10 and T12, runs 5 to 7): the pipeline's own import_step gave the 20 x 20 x 400 mm bounding box, its own tet mesh writing (meshing/mesh_config.py) and its own hex mesh writing (meshing/hex_mesher.py) wrote meshes into a folder with a space, and the hex mesh equals the Mac's after CRLF is converted to LF (Gmsh writes CRLF on Windows); a project folder whose name contains accented letters and two Japanese characters also worked (T13, run 8: STEP import, tet mesh writing, the run and the results), and very long paths are untested | RISK: HIGH | VERIFY: try a path longer than 200 characters
    gmsh.write(mesh_path)
    log.info("Mesh written to %s", mesh_path)
