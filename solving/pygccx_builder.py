"""
CalculiX model assembly via pygccx.

Constructs the model from three inputs that are kept strictly separate: the
saved mesh, the named material, and the run configuration's loads and
constraints.

HOW LOADS ARE APPLIED
---------------------
A concentrated force cannot simply be divided equally between the nodes of a
face. For quadratic tetrahedra the consistent nodal load vector weights corner
and midside nodes differently, and equal division introduces a spurious local
stress pattern.

Instead each loaded face gets a *distributing coupling*: a single pilot node is
created at the face centroid, tied to the face by a `*COUPLING, DISTRIBUTING`
constraint, and the force is applied to that pilot node. CalculiX then
distributes the load across the face in a way that is statically equivalent and
does not over-constrain it. This is the same mechanism a commercial
preprocessor uses for a remote force.

Stresses within roughly one characteristic dimension of the loaded face remain
local artefacts of the coupling and should not be trusted. Displacement and
stress away from the load are unaffected - St. Venant's principle.

PRESSURE IS NOT AN OPTION FOR TRANSVERSE LOADS
----------------------------------------------
CalculiX `*DLOAD` applies pressure, which acts normal to the loaded face. A
transverse tip load on a cantilever is in-plane with the end face, so pressure
cannot express it. Hence the coupling approach above.
"""

from pathlib import Path
from typing import Any

from pygccx import enums
from pygccx import model as ccx_model
from pygccx import model_keywords as mk
from pygccx import step_keywords as sk

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger
from meshing.physical_groups import BODY_GROUP_NAME

log = get_logger(__name__)

_DOF_LABELS = {1: "x", 2: "y", 3: "z"}


def load_mesh_into_model(model, mesh_path: Path, expected_face_names: set[str]) -> None:
    """
    Load a saved Gmsh mesh into a pygccx model and verify its physical groups.

    Args:
        model: An instantiated `pygccx.model.Model`.
        mesh_path: Path to the .msh file produced by the meshing stage.
        expected_face_names: Face tag names the run configuration requires.

    Raises:
        PipelineError: If the mesh file is missing, or if physical groups did
            not survive the write/read round trip.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise PipelineError(f"Mesh file not found: {mesh_path}")

    gmsh = model.get_gmsh()
    gmsh.merge(str(mesh_path))

    # Prove the group names came back before anything depends on them.
    from meshing import physical_groups
    physical_groups.verify_physical_groups(gmsh, expected_face_names)

    model.update_mesh_from_gmsh()

    n_nodes = len(model.mesh.nodes)
    n_elements = len(model.mesh.elements)
    if n_elements == 0:
        raise PipelineError(
            "pygccx converted zero elements from the mesh. This normally means the "
            "solid volume was not in a physical group when the mesh was written."
        )
    log.info("pygccx mesh: %d nodes, %d elements", n_nodes, n_elements)


def build_model(
    model,
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    face_centroids: dict[str, list[float]],
) -> dict[str, Any]:
    """
    Populate a pygccx model with material, constraints, loads and a static step.

    Args:
        model: A `pygccx.model.Model` with its mesh already loaded.
        material: Material definition from the material loader.
        constraints: List of `{"target": TAG, "dof": [1, 2, 3]}` dictionaries.
        loads: List of `{"target": TAG, "type": "force", "vector": [fx, fy, fz]}`
            dictionaries. Vector components are in newtons.
        face_centroids: Mapping of tag name to centroid, used to place pilot nodes.

    Returns:
        Metadata about what was applied, for logging and post-processing.
    """
    mesh = model.mesh
    metadata: dict[str, Any] = {"constraints": [], "loads": [], "pilot_nodes": {}}

    model.add_model_keywords(mk.Heading("FEA_pipeline_linear_static"))

    # ---------------------------------------------------------------- material
    ccx_material = mk.Material(material["name"].upper())
    elastic = mk.Elastic((float(material["youngs_modulus"]), float(material["poissons_ratio"])))
    solid_section = mk.SolidSection(
        elset=mesh.get_el_set_by_name(BODY_GROUP_NAME),
        material=ccx_material,
    )
    model.add_model_keywords(ccx_material, elastic, solid_section)

    # ------------------------------------------------------------- constraints
    if not constraints:
        raise PipelineError(
            "The run configuration defines no constraints. An unconstrained model has "
            "rigid body modes and the solver will report a singular stiffness matrix."
        )

    for entry in constraints:
        name = str(entry["target"]).upper()
        dofs = sorted(int(d) for d in entry["dof"])
        if not dofs or min(dofs) < 1 or max(dofs) > 3:
            raise PipelineError(
                f"Constraint on '{name}' has invalid degrees of freedom {dofs}. "
                f"Only 1, 2 and 3 (x, y, z translation) are valid for solid elements."
            )
        if dofs != list(range(dofs[0], dofs[0] + len(dofs))):
            raise PipelineError(
                f"Constraint on '{name}' specifies non-contiguous DOFs {dofs}. "
                f"Split it into separate constraint entries."
            )

        node_set = mesh.get_node_set_by_name(name)
        model.add_model_keywords(
            mk.Boundary(node_set, first_dof=dofs[0], last_dof=dofs[-1])
        )
        label = "".join(_DOF_LABELS[d] for d in dofs)
        metadata["constraints"].append({"target": name, "dof": dofs})
        log.info("Constraint: '%s' fixed in %s (%d nodes)", name, label, len(node_set.ids))

    # ------------------------------------------------------------------- loads
    if not loads:
        raise PipelineError("The run configuration defines no loads.")

    step = sk.Step(nlgeom=False)  # linear static: geometric nonlinearity off
    model.add_steps(step)
    step_keywords: list[Any] = [sk.Static()]

    for entry in loads:
        name = str(entry["target"]).upper()
        load_type = str(entry.get("type", "force")).lower()
        if load_type != "force":
            raise PipelineError(
                f"Load type '{load_type}' on '{name}' is not supported in v1. "
                f"Only 'force' (a resultant force vector on a face) is implemented."
            )

        vector = [float(v) for v in entry["vector"]]
        if len(vector) != 3:
            raise PipelineError(f"Load on '{name}' must have a 3-component vector.")
        if all(abs(v) == 0.0 for v in vector):
            raise PipelineError(f"Load on '{name}' is a zero vector.")

        if name not in face_centroids:
            raise PipelineError(
                f"No centroid recorded for load face '{name}'. The pilot node cannot "
                f"be placed."
            )

        pilot_id = mesh.add_node(tuple(face_centroids[name]))
        load_set = mesh.get_node_set_by_name(name)
        surface = mesh.add_surface_from_node_set(
            f"{name}_SURF", load_set, enums.ESurfTypes.EL_FACE
        )
        model.add_model_keywords(
            mk.Coupling(
                enums.ECouplingTypes.DISTRIBUTING,
                pilot_id,
                surface,
                f"COUP_{name}",
                1,
                3,
            )
        )

        for dof, magnitude in enumerate(vector, start=1):
            if magnitude != 0.0:
                step_keywords.append(sk.Cload(pilot_id, dof, magnitude))

        metadata["pilot_nodes"][name] = pilot_id
        metadata["loads"].append({"target": name, "vector": vector, "pilot_node": pilot_id})
        log.info(
            "Load: resultant %s N on '%s' via distributing coupling to pilot node %d",
            vector, name, pilot_id,
        )

    # ------------------------------------------------------------ result output
    step_keywords.extend([
        sk.NodeFile([enums.ENodeFileResults.U, enums.ENodeFileResults.RF]),
        sk.ElFile([enums.EElFileResults.S]),
    ])
    step.add_step_keywords(*step_keywords)

    log.info("Model assembled: linear static, nlgeom off, unit system %s", cfg.UNIT_SYSTEM)
    return metadata


def create_model(ccx_path: str, cgx_path: str, jobname: str, working_dir: Path):
    """Instantiate a pygccx model. Returned as a context manager."""
    return ccx_model.Model(
        ccx_path=ccx_path,
        cgx_path=cgx_path,
        jobname=jobname,
        working_dir=str(working_dir),
    )
