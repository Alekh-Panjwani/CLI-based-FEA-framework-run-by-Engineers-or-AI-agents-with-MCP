"""
Physical group creation.

CRITICAL BEHAVIOUR OF pygccx
----------------------------
When pygccx converts a Gmsh mesh into a CalculiX model, it processes only those
nodes and elements that belong to at least one physical group. Physical groups
become CalculiX node sets and element sets.

The practical consequence: tagging only the boundary-condition faces is not
enough. If the solid volume itself is not in a physical group, the body is
discarded during conversion and there is nothing to solve. A whole-body volume
group is therefore always created, regardless of what the run configuration
asks for.
"""

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

BODY_GROUP_NAME = "BODY"


_DIM_NAMES = {1: "curve", 2: "surface"}


def create_physical_groups(gmsh, entity_tags: dict[str, tuple[int, list[int]]]) -> None:
    """
    Create a physical group per named entity, plus a volume group for the whole
    body.

    Named entities may be faces (dim 2) or edges (dim 1). pygccx turns every
    physical group into a node set regardless of dimension, so an edge group
    yields exactly the node set needed for a line constraint.

    Args:
        gmsh: Gmsh module with geometry imported and synchronised.
        entity_tags: Mapping of tag name to (dimension, list of topological
            tags), as returned by `tag_resolution.resolve_project_tags`. A tag
            covering several entities becomes one physical group containing
            them all, so a face split by the CAD kernel behaves as the single
            region the user meant.

    Raises:
        PipelineError: If the model contains no volumes, or a name collides with
            the reserved body group name.
    """
    volumes = [tag for _, tag in gmsh.model.getEntities(3)]
    if not volumes:
        raise PipelineError("No 3D volume present when creating physical groups.")

    for name, (dim, tags) in entity_tags.items():
        upper = name.upper()
        if upper == BODY_GROUP_NAME:
            raise PipelineError(
                f"'{BODY_GROUP_NAME}' is reserved for the whole-body element set and "
                f"cannot be used as an entity tag name."
            )
        group = gmsh.model.addPhysicalGroup(dim, list(tags), name=upper)
        log.info(
            "Physical group '%s' -> %s %s (group id %d)",
            upper, _DIM_NAMES.get(dim, f"dim{dim}"), list(tags), group,
        )

    body_group = gmsh.model.addPhysicalGroup(3, volumes, name=BODY_GROUP_NAME)
    log.info(
        "Physical group '%s' -> %d volume(s) %s (group id %d)",
        BODY_GROUP_NAME, len(volumes), volumes, body_group,
    )


def verify_physical_groups(gmsh, expected_names: set[str]) -> None:
    """
    Confirm that the expected physical groups exist in the current Gmsh model.

    Used after re-loading a saved mesh file, to prove that the group names
    survived the write/read round trip before anything is handed to the solver.

    Raises:
        PipelineError: If any expected group name is absent.
    """
    present = set()
    for dim, tag in gmsh.model.getPhysicalGroups():
        present.add(gmsh.model.getPhysicalName(dim, tag))

    expected = {name.upper() for name in expected_names} | {BODY_GROUP_NAME}
    missing = expected - present

    if missing:
        raise PipelineError(
            f"Physical group(s) {sorted(missing)} are absent from the loaded mesh. "
            f"Present groups: {sorted(present)}. The mesh file is not usable - "
            f"re-mesh this run."
        )

    log.info("Verified physical groups present in mesh: %s", sorted(present))
