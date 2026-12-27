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

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pygccx import enums
from pygccx import model as ccx_model
from pygccx import model_keywords as mk
from pygccx import step_keywords as sk
from pygccx.model_keywords.density import Density
from pygccx.step_keywords.dload import Dload

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from meshing.physical_groups import BODY_GROUP_NAME
from solving.analysis_options import (
    BUCKLING,
    DEFAULT_MAX_INCREMENTS,
    MODAL,
    STATIC,
    AnalysisOptions,
    analysis_problems,
    buckling_problems,
    check_material_matches_analysis,
    modal_problems,
    refuse_unsupported,
)
from solving import body_force, displacement_options
from solving.gravity_options import NO_LOADS_TEXT, GravityOptions, has_any_load

log = get_logger(__name__)

_DOF_LABELS = {1: "x", 2: "y", 3: "z"}

MODAL_FREQUENCY_STORAGE = False
"""G5.1.2.b, the ONE seam for the later dynamics feature: when True, the *FREQUENCY card of a modal
run would carry STORAGE=YES (CalculiX then stores the eigenmodes and the mass and stiffness
matrices in jobname.eig for a following modal dynamic step). Nothing in this version sets it."""

DECK_NOT_BUILT_TEXT = ("The analysis type {word!r} (ANALYSIS \"type\") has no solver input in this "
                       "version, so nothing was written; it is never written as a static, a modal or a "
                       "buckling step.")
"""G5.2.2.a: the refusal of build_model for every analysis type other than static, modal and (since
G5.2.2.c) buckling, made before any rule and before the first keyword: a type word with no deck of its
own must never fall through to another step. Formatted with word=the type word."""

BUCKLING_HEADING = "FEA_pipeline_linear_buckling"
"""G5.2.2.c: the *HEADING of the solver input of a buckling run."""


def _settings_block(options: AnalysisOptions) -> dict[str, Any]:
    """The ANALYSIS block that `options` stands for (only the keys it sets), so that a modal or other
    non-static AnalysisOptions handed straight to build_model is judged by G5.1.2.a's own rules
    (analysis_options.analysis_problems), with their words: none are written here."""
    block: dict[str, Any] = {"type": options.type}
    if options.modes is not None:
        block["modes"] = options.modes
    if options.frequency_range is not None:
        block["frequency_range"] = list(options.frequency_range)
    for key in ("nlgeom", "plasticity", "strain"):
        if getattr(options, key):
            block[key] = True
    if options.max_increments != DEFAULT_MAX_INCREMENTS:
        block["max_increments"] = options.max_increments
    return block


def _refuse_non_static(options: AnalysisOptions, material: dict[str, Any],
                       constraints: list[dict[str, Any]], loads: list[dict[str, Any]],
                       gravity: GravityOptions | None) -> None:
    """G5.1.2.b: a run whose type is not static is judged, before anything is added to the model,
    by G5.1.2.a's rules: the block (analysis_problems) and, for a modal run, the ONE rule function
    of a modal run against its loads, gravity, constraints and material (modal_problems); for a
    buckling run (G5.2.2.c) the ONE rule function of G5.2.2.a (buckling_problems: no load, a
    prescribed displacement, gravity, no support, a plastic material). All problems are raised in
    ONE PipelineError, in the words of those functions: the builder writes no refusal words of its
    own here."""
    problems = [message for _, message in analysis_problems(_settings_block(options))]
    if options.type == MODAL:
        problems += [message for _, message in modal_problems(
            constraints=constraints, loads=loads, symmetry_plane=None,
            gravity_present=gravity is not None, validation=None,
            material_name=material.get("name"),
            has_density=material_loader.DENSITY_KEY in material,
            is_plastic=material_loader.has_plasticity(material))]
    elif options.type == BUCKLING:
        problems += [message for _, message in buckling_problems(
            constraints=constraints, loads=loads, symmetry_plane=None,
            gravity_present=gravity is not None, validation=None,
            material_name=material.get("name"),
            is_plastic=material_loader.has_plasticity(material))]
    if problems:
        raise PipelineError(" ".join(problems))


@dataclass
class SurfacePressure:
    """
    A `*DLOAD` pressure applied to a named element-face surface.

    pygccx's own Dload keyword requires per-element face labels (P1 to P6),
    which means knowing which local face of each tetrahedron the pressure lands
    on. CalculiX also accepts a surface name directly, which is what pygccx's
    `add_surface_from_node_set` already builds - so this small keyword emits
    that form instead of resolving face labels by hand.

    pygccx writes step keywords with `str(keyword)` and needs only `name` and
    `desc` attributes alongside, so this is a complete keyword implementation.

    SIGN CONVENTION
    ---------------
    CalculiX pressure is positive INTO the face: a positive magnitude pushes
    along the inward normal, which is compressive. This is stated here because
    published input decks for the same benchmark problem disagree on the sign,
    so it is verified by the analytical UDL validation case rather than assumed.
    """

    surface_name: str
    magnitude: float
    name: str = ""
    desc: str = ""

    def __str__(self) -> str:
        return f"*DLOAD\n{self.surface_name},P,{self.magnitude:.7e}"


def load_mesh_into_model(model, mesh_path: Path, expected_face_names: set[str],
                         verbose: bool = False) -> None:
    """
    Load a saved Gmsh mesh into a pygccx model and verify its physical groups.

    Args:
        model: An instantiated `pygccx.model.Model`.
        mesh_path: Path to the .msh file produced by the meshing stage.
        expected_face_names: Face tag names the run configuration requires.
        verbose: Whether to let Gmsh write its own "Info : Reading..."
            progress to the terminal. Pure output routing - the same
            General.Terminal option meshing/gmsh_import.py already sets
            for its own Gmsh session; this model's Gmsh instance is a
            separate one (from model.get_gmsh()) that never went through
            that setup, so it needs the same option set here.

    Raises:
        PipelineError: If the mesh file is missing, or if physical groups did
            not survive the write/read round trip.
    """
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise PipelineError(f"Mesh file not found: {mesh_path}")

    gmsh = model.get_gmsh()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    # WINDOWS-UNTESTED [W-027]: gmsh.merge(str(path)) called with a Windows path (backslashes, folder with a space, short 8.3 temporary name) loads the mesh through the Gmsh Python API: verified headless on Windows Server 2025 and 2022 (T07: 350 nodes arrived; T10, run 6: the call as made inside the real solve, solving/pygccx_builder.py with a pygccx model, loaded a 13165-node tet mesh and a 13296-node hex mesh and both solves finished); a project folder whose name contains accented letters and two Japanese characters also worked end to end (T13, run 8, both Windows versions: STEP import, tet mesh, the solve and the results, with the children in UTF-8 mode, and the same run with output piped in the default Windows encoding finished without a Unicode error) | RISK: HIGH | VERIFY: no check is open for ordinary or non-ASCII folder names; try a path longer than 200 characters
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


def _body_elements(mesh, body_set) -> list[tuple[str, tuple[int, ...]]]:
    """(type name, node ids) of every element in the BODY element set."""
    out = []
    for eid in body_set.ids:
        element = mesh.elements[eid]
        out.append((element.type.name, tuple(element.node_ids)))
    return out


def _load_surface(mesh, surface_name: str, load_set, target: str, load_type: str):
    """
    The element-face surface of one load. pygccx builds an EMPTY surface without
    a word for element types it has no face table for (C3D8, C3D8R, C3D20), and
    the load would then act on nothing: refused here, before the solver.

    Limit: a mesh that mixes a type with faces and one without gives a non-empty
    but incomplete surface, which this check does not see.
    """
    surface = mesh.add_surface_from_node_set(surface_name, load_set, enums.ESurfTypes.EL_FACE)
    if not surface.element_faces:     # never len(): the question is only "any face?"
        body_set = mesh.get_el_set_by_name(BODY_GROUP_NAME)
        types = ", ".join(sorted({t for t, _ in _body_elements(mesh, body_set)}))
        raise PipelineError(
            f"The {load_type} load on '{target}' cannot be applied: the tagged surface gives no "
            f"element faces in the solid mesh (element type {types}), so the load would be lost. "
            f"The solver was not started."
        )
    return surface


def _check_gravity_element_types(mesh) -> None:
    """Refuse loudly, before any solve, if the body has an element type whose
    gravity load is not computed independently (solving.body_force)."""
    body_set = mesh.get_el_set_by_name(BODY_GROUP_NAME)
    for type_name in sorted({t for t, _ in _body_elements(mesh, body_set)}):
        body_force.check_supported(type_name)


def _gravity_metadata(mesh, body_set, density: float, gravity: GravityOptions,
                      constrained_nodes: set[int]) -> dict[str, Any]:
    """
    The JSON-friendly gravity record the equilibrium check consumes.

    The body force is computed here from the element shape functions
    (solving.body_force), NOT read back from the solver. `constrained_node_loads`
    holds the consistent gravity load (3-vector, newtons, keyed by node id as a
    string) of every node that lies in a constraint node set. It carries all
    three components: the equilibrium check applies its own boolean node-DOF
    mask to it (the same mask as its reaction sum), so each node-DOF is counted
    once however many constraint entries name the node.
    """
    elements = _body_elements(mesh, body_set)
    result = body_force.body_force(elements, mesh.nodes, density, gravity.vector)
    return {
        "direction": list(gravity.unit_direction),
        "g": gravity.g,
        "rho": density,
        "volume": result.volume,
        "centroid": list(result.centroid),
        "weight": list(result.weight),
        "element_types": sorted({t for t, _ in elements}),
        "n_elements": len(elements),
        "constrained_node_loads": {
            str(n): list(result.nodal_loads[n])
            for n in sorted(constrained_nodes) if n in result.nodal_loads
        },
    }


def build_model(
    model,
    material: dict[str, Any],
    constraints: list[dict[str, Any]],
    loads: list[dict[str, Any]],
    face_centroids: dict[str, list[float]],
    entity_dims: dict[str, int] | None = None,
    analysis: AnalysisOptions | None = None,
    gravity: GravityOptions | None = None,
) -> dict[str, Any]:
    """
    Populate a pygccx model with material, constraints, loads and a static step.

    Args:
        model: A `pygccx.model.Model` with its mesh already loaded.
        material: Material definition from the material loader.
        constraints: List of `{"target": TAG, "dof": [1, 2, 3]}` dictionaries.
        loads: List of load dictionaries. Two types are supported:
            `{"target": TAG, "type": "force", "vector": [fx, fy, fz]}` applies a
            resultant force in newtons through a distributing coupling, and
            `{"target": TAG, "type": "pressure", "magnitude": p}` applies a
            uniform pressure in MPa, positive into the face.
        face_centroids: Mapping of tag name to centroid, used to place pilot nodes.
        entity_dims: Mapping of tag name to topological dimension. Used to reject
            pressure on an edge, and a resultant force on an edge, both of which
            are not supported - see the force-load branch below for why.
        analysis: Optional ANALYSIS options (solving.analysis_options). None or
            an instance with nlgeom=False is the existing linear-static path,
            UNCHANGED - the generated .inp is byte-identical to before this
            parameter existed. nlgeom=True switches the step to geometric
            nonlinearity (see the step/keyword assembly below). plasticity=True
            adds the material's *PLASTIC card, uses the incremental step even
            with nlgeom off, and requests PEEQ; it is refused here for a
            material with no plasticity curve, and for a material that has one
            when plasticity is off.
        gravity: Optional parsed GRAVITY (solving.gravity_options). None is the
            existing path, UNCHANGED. When given, the material must have a
            density, and gravity with nlgeom, plasticity or a pressure load is
            refused here (a second entry point besides run.py). A run may have
            gravity and no face load.

    A MODAL run (analysis.type "modal", G5.1.2.b) gets one plain *STEP (no NLGEOM parameter) with
    *FREQUENCY (the mode count, and the range in Hz when given), the material's *DENSITY, the
    supports as model-level *BOUNDARY and *NODE FILE U only: no load card, no *EL FILE. A modal run
    with a load, gravity, a prescribed displacement, no support, a material without density or
    with a plasticity curve, or nlgeom, plasticity or strain on, is refused BEFORE the first
    keyword is added to the model (G5.1.2.a's rules and words). The static deck is unchanged.

    A BUCKLING run (analysis.type "buckling", G5.2.2.c) gets one plain *STEP (no NLGEOM parameter)
    with *BUCKLE carrying only the number of buckling factors (`modes`; the accuracy, the Lanczos
    vectors, the iteration limit and the equation solver are left to CalculiX's defaults), the
    loads written by the same load loop as a static run (so *SURFACE, *COUPLING/*DISTRIBUTING,
    *CLOAD and *DLOAD are those of the static deck), the supports as model-level *BOUNDARY without
    values and *NODE FILE U only: no *STATIC, no *DENSITY, no *EL FILE. A buckling run with no
    force or pressure, a prescribed displacement, gravity, no support, a plastic material, or
    nlgeom, plasticity or strain on, is refused BEFORE the first keyword (G5.2.2.a's rules and
    words, analysis_options.buckling_problems).

    Returns:
        Metadata about what was applied, for logging and post-processing.
    """
    mesh = model.mesh
    metadata: dict[str, Any] = {"constraints": [], "loads": [], "pilot_nodes": {}}

    options = analysis if analysis is not None else AnalysisOptions()
    if options.type not in (STATIC, MODAL, BUCKLING):
        # G5.2.2.a: a WHITELIST, before any rule and before the first model.add_model_keywords: a
        # type with no deck of its own is never built as another step (buckling has one: G5.2.2.c).
        raise PipelineError(DECK_NOT_BUILT_TEXT.format(word=options.type))
    if options.type != STATIC:
        # G5.1.2.b: refused here, before the first model.add_model_keywords (defence in depth:
        # set-up and the pre-solve checks refuse the same first).
        _refuse_non_static(options, material, constraints, loads, gravity)
    modal = options.type == MODAL
    buckling = options.type == BUCKLING

    # Plasticity: the pairing of material and ANALYSIS is re-checked here, not
    # only in run.py, because this is a second entry point. A material with a
    # plasticity curve must never be built without its *PLASTIC card, and
    # plasticity must never be requested for a material that has no curve.
    plastic = options.plasticity
    check_material_matches_analysis(
        options, material["name"], material_loader.has_plasticity(material)
    )
    valued = displacement_options.has_valued_entry(constraints)
    if plastic or gravity is not None or valued:
        # With gravity this also refuses nlgeom alone (not only plasticity), and
        # a pressure load; without gravity it is exactly the old plastic-only call.
        # A prescribed displacement (a constraint with a "value") ALWAYS reaches this check
        # (L2.2-C2a2): refused with nlgeom, plasticity, gravity, any load.
        refuse_unsupported(options, loads, None, gravity, constraints)
    density = None
    if gravity is not None:
        density = material_loader.require_density(material)
        # Every element type of the body must be one whose gravity load is
        # computed here independently of the solver; refuse BEFORE solving
        # (pygccx's default 8-node brick is C3D8I, which is refused).
        _check_gravity_element_types(mesh)
    elif modal:
        # The natural frequencies come from the mass: the density is read through the same reader
        # gravity uses (its presence was checked above, in modal_problems' words).
        density = material_loader.require_density(material)

    model.add_model_keywords(
        mk.Heading("FEA_pipeline_modal_frequency" if modal
                   else BUCKLING_HEADING if buckling
                   else "FEA_pipeline_plastic_static" if plastic
                   else "FEA_pipeline_linear_static")
    )

    # ---------------------------------------------------------------- material
    ccx_material = mk.Material(material["name"].upper())
    elastic = mk.Elastic((float(material["youngs_modulus"]), float(material["poissons_ratio"])))
    solid_section = mk.SolidSection(
        elset=mesh.get_el_set_by_name(BODY_GROUP_NAME),
        material=ccx_material,
    )
    material_keywords: list[Any] = [ccx_material, elastic]
    if gravity is not None or modal:
        # pygccx's own Density (tonne/mm^3); its default temperature row (294)
        # matches Elastic's, and CalculiX accepts it (MEASURED, MEASURE_0 item 1).
        material_keywords.append(Density(density))
    if plastic:
        # Von Mises isotropic hardening: true stress against equivalent plastic
        # strain, stress first (the order CalculiX and pygccx expect). A
        # one-point curve is perfect plasticity. The curve was validated by
        # material_loader.load_material().
        curve = material[material_loader.PLASTICITY_KEY]["hardening_curve"]
        material_keywords.append(
            mk.Plastic(
                stress=[float(point["true_stress"]) for point in curve],
                strain=[float(point["plastic_strain"]) for point in curve],
            )
        )
    material_keywords.append(solid_section)
    model.add_model_keywords(*material_keywords)

    # ------------------------------------------------------------- constraints
    if not constraints:
        raise PipelineError(
            "The run configuration defines no constraints. An unconstrained model has "
            "rigid body modes and the solver will report a singular stiffness matrix."
        )

    # L2.2-C2a2 (R3): a node-DOF in a valued entry AND in any other entry (valued or plain, the
    # same tag or another one, shared nodes included) is refused BEFORE anything is written or
    # solved; CalculiX gives no warning for it and the last condition wins (MEASURED at C1).
    # A valued entry whose tag has no node set is refused too. Runs without a "value" skip this
    # block entirely (their path, and the .inp, are unchanged).
    if valued:
        nodes_by_tag: dict[str, Any] = {}
        for entry in constraints:
            tag = str(entry["target"]).upper()
            if displacement_options.has_value(entry):
                reason = displacement_options.value_problem(entry["value"])
                if reason:
                    raise PipelineError(f"Constraint on '{tag}': {reason} Nothing was built.")
            try:
                nodes_by_tag[tag] = mesh.get_node_set_by_name(tag).ids
            except ValueError as exc:
                if displacement_options.has_value(entry):
                    raise PipelineError(
                        f"The prescribed displacement on '{tag}' needs a node set of that name, "
                        f"and the mesh has none ({exc}). Nothing was built.") from exc
        conflicts = displacement_options.node_dof_conflicts(constraints, nodes_by_tag)
        if conflicts:
            raise PipelineError(" ".join(conflicts) + " Nothing was built.")

    constrained_nodes: set[int] = set()
    driven_boundary: Any = None   # the ONE step-level *BOUNDARY of all valued entries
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
        if displacement_options.has_value(entry):
            # Prescribed displacement (L2.2): a STEP-level *BOUNDARY with a magnitude (the
            # model-level class has none). Several (set, dof, value) lines share one keyword
            # via add_condition; it is placed in the step below. A single dof omits last_dof.
            value = float(entry["value"])
            last = dofs[-1] if len(dofs) > 1 else None
            if driven_boundary is None:
                driven_boundary = sk.Boundary(node_set, dofs[0], value, last)
            else:
                driven_boundary.add_condition(node_set, dofs[0], value, last)
        else:
            # pygccx rejects last_dof == first_dof; a single degree of freedom is
            # expressed by omitting last_dof entirely. Both forms are valid
            # CalculiX, and single-DOF constraints are how symmetry planes and
            # line supports are written.
            model.add_model_keywords(
                mk.Boundary(
                    node_set,
                    first_dof=dofs[0],
                    last_dof=dofs[-1] if len(dofs) > 1 else None,
                )
            )
        label = "".join(_DOF_LABELS[d] for d in dofs)
        metadata["constraints"].append(constraint_metadata(entry, name, dofs))
        constrained_nodes.update(int(n) for n in node_set.ids)
        if displacement_options.has_value(entry):
            log.info("Constraint: '%s' driven in %s by %.6g mm (%d nodes)",
                     name, label, float(entry["value"]), len(node_set.ids))
        else:
            log.info("Constraint: '%s' fixed in %s (%d nodes)", name, label, len(node_set.ids))

    # ------------------------------------------------------------------- loads
    # A modal run has no load (refused above if it had one): the no-loads refusal is for a static run.
    if not modal and not has_any_load(loads, gravity, constraints):
        raise PipelineError(NO_LOADS_TEXT)

    if modal:
        # G5.1.2.b: one plain *STEP (nlgeom=None writes no NLGEOM parameter; the linear static
        # branch's nlgeom=False writes NLGEOM=NO) with the installed pygccx's *FREQUENCY: the mode
        # count, and the range in Hz when given. Output: the mode shapes (U) only; a mass-
        # normalised mode has no physical size, so no stress is asked for (D-4).
        span = options.frequency_range
        step = sk.Step(nlgeom=None)
        step.add_step_keywords(
            sk.Frequency(storage=MODAL_FREQUENCY_STORAGE, no_frequencies=options.modes,
                         lower_frequency_value=None if span is None else span[0],
                         upper_frequency_value=None if span is None else span[1]),
            sk.NodeFile([enums.ENodeFileResults.U]),
        )
        model.add_steps(step)
        log.info(
            "Model assembled: modal (frequency step), %d modes%s, nlgeom not written, unit system %s",
            options.modes,
            "" if span is None else f", range {span[0]:g} to {span[1]:g} Hz",
            cfg.UNIT_SYSTEM,
        )
        return metadata

    # A plastic run always uses the incremental step, even with nlgeom off:
    # plasticity is path dependent, so the load is applied in increments the
    # solver may cut back. nlgeom stays exactly as the ANALYSIS says.
    #
    # D12 (2026-10-05): nlgeom and plasticity BOTH on uses a dedicated,
    # tighter increment schedule (NL_PLASTIC_INITIAL_INCREMENT /
    # NL_PLASTIC_MAX_INCREMENT, core/pipeline_config.py) - measured to leave
    # a materially smaller strain deficit against the increment-converged
    # limit than the nlgeom-only/plasticity-only schedule leaves for this
    # combination. The nlgeom-only, plasticity-only and linear schedules
    # below are UNCHANGED - this branch is taken only when both flags are on.
    if analysis is not None and analysis.nlgeom and analysis.plasticity:
        step = sk.Step(nlgeom=analysis.nlgeom, inc=analysis.max_increments)
        step_keywords: list[Any] = [sk.Static(
            init_time_inc=cfg.NL_PLASTIC_INITIAL_INCREMENT,
            time_period=cfg.STEP_TIME_PERIOD,
            min_time_inc=cfg.NL_MIN_INCREMENT,
            max_time_inc=cfg.NL_PLASTIC_MAX_INCREMENT,
        )]
    elif analysis is not None and (analysis.nlgeom or analysis.plasticity):
        step = sk.Step(nlgeom=analysis.nlgeom, inc=analysis.max_increments)
        step_keywords = [sk.Static(
            init_time_inc=cfg.NL_INITIAL_INCREMENT,
            time_period=cfg.STEP_TIME_PERIOD,
            min_time_inc=cfg.NL_MIN_INCREMENT,
            max_time_inc=cfg.NL_MAX_INCREMENT,
        )]
    elif buckling:
        # G5.2.2.c: one plain *STEP (nlgeom=None writes no NLGEOM parameter, as the modal step) with
        # the installed pygccx's *BUCKLE first, carrying the number of buckling factors only; the
        # loads below follow it inside the same step, written exactly as a static run writes them.
        step = sk.Step(nlgeom=None)
        step_keywords = [sk.Buckle(no_buckling_factors=options.modes)]
    else:
        step = sk.Step(nlgeom=False)  # linear static: geometric nonlinearity off
        step_keywords = [sk.Static()]
    model.add_steps(step)

    entity_dims = {k.upper(): v for k, v in (entity_dims or {}).items()}

    if gravity is not None:
        body_set = mesh.get_el_set_by_name(BODY_GROUP_NAME)
        unit = gravity.unit_direction
        step_keywords.append(
            Dload(body_set, enums.EDloadType.GRAV, (gravity.g, unit[0], unit[1], unit[2]))
        )
        metadata["gravity"] = _gravity_metadata(
            mesh, body_set, density, gravity, constrained_nodes
        )
        log.info(
            "Load: gravity g=%.6g mm/s^2 along %s on the whole body (rho %.6g t/mm^3), "
            "weight %s N",
            gravity.g, list(unit), density, metadata["gravity"]["weight"],
        )

    for entry in loads:
        name = str(entry["target"]).upper()
        load_type = str(entry.get("type", "force")).lower()
        if load_type not in ("force", "pressure"):
            raise PipelineError(
                f"Load type '{load_type}' on '{name}' is not supported. "
                f"Valid types are 'force' and 'pressure'."
            )

        if load_type == "pressure":
            if entity_dims.get(name) == 1:
                raise PipelineError(
                    f"Load on '{name}' is a pressure, but '{name}' is an edge. "
                    f"Pressure acts over an area, so it cannot be applied to a line. "
                    f"Use a face, or apply a resultant force instead."
                )
            magnitude = float(entry["magnitude"])
            if magnitude == 0.0:
                raise PipelineError(f"Pressure on '{name}' is zero.")

            load_set = mesh.get_node_set_by_name(name)
            surface = _load_surface(mesh, f"{name}_PSURF", load_set, name, "pressure")
            step_keywords.append(SurfacePressure(surface.name, magnitude))

            metadata["loads"].append(
                {"target": name, "type": "pressure", "magnitude": magnitude}
            )
            log.info(
                "Load: uniform pressure %.6g MPa on '%s' (positive acts into the face)",
                magnitude, name,
            )
            continue

        vector = [float(v) for v in entry["vector"]]
        if len(vector) != 3:
            raise PipelineError(f"Load on '{name}' must have a 3-component vector.")
        if all(abs(v) == 0.0 for v in vector):
            raise PipelineError(f"Load on '{name}' is a zero vector.")

        if entity_dims.get(name) == 1:
            raise PipelineError(
                f"Load on '{name}' is a resultant force, but '{name}' is an edge. "
                f"This is not supported: a distributing coupling needs an element-face "
                f"surface to distribute the load across, and an edge's nodes do not "
                f"bound any element face - pygccx silently builds an empty surface in "
                f"this case, which crashes CalculiX rather than solving or erroring.\n"
                f"\n"
                f"A genuine concentrated line load is also rare in solid FEA in "
                f"practice: real forces come from something with physical contact "
                f"area (a bolt head, a bracket foot, a bearing surface), and a true "
                f"line load on solid elements creates a stress singularity - "
                f"theoretically infinite stress at a zero-width load area - which is "
                f"a modelling artefact, not a physical result.\n"
                f"\n"
                f"Apply the force to a small face instead, sized to the real contact "
                f"area if one is known, or a reasonable estimate of it otherwise."
            )

        if name not in face_centroids:
            raise PipelineError(
                f"No centroid recorded for load face '{name}'. The pilot node cannot "
                f"be placed."
            )

        offset = entry.get("offset")
        if offset is not None:
            offset = [float(v) for v in offset]
            if len(offset) != 3:
                raise PipelineError(
                    f"Load on '{name}' has an offset that is not a 3-component vector."
                )
        pilot_position = (
            [c + o for c, o in zip(face_centroids[name], offset)]
            if offset is not None else list(face_centroids[name])
        )

        load_set = mesh.get_node_set_by_name(name)
        surface = _load_surface(mesh, f"{name}_SURF", load_set, name, "force")
        pilot_id = mesh.add_node(tuple(pilot_position))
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
        load_metadata = {
            "target": name, "vector": vector, "pilot_node": pilot_id,
            "pilot_position": pilot_position,
        }
        if offset is not None and any(v != 0.0 for v in offset):
            import numpy as _np
            applied_moment = [float(v) for v in _np.cross(offset, vector)]
            load_metadata["offset"] = offset
            load_metadata["applied_moment"] = applied_moment
            log.info(
                "Load: resultant %s N on '%s' via distributing coupling to pilot node "
                "%d, OFFSET %s mm from centroid - applied moment %s N*mm",
                vector, name, pilot_id, offset, applied_moment,
            )
            # A short notice always reaches the console via plain print(),
            # not through logging - the rest of this project's console
            # output is kept to just the progress ticker and final
            # banners/summary by default, but a genuine eccentric load is
            # worth a one-line heads-up even so, same as a solver warning.
            print(
                f"  NOTE: eccentric load on {name} (offset {offset} mm) - see "
                f"the run's log file for the applied-moment detail, or the "
                f"EQUILIBRIUM section after solving."
            )
            log.info(
                "Eccentric load on %s: pilot node offset %s mm from centroid.\n"
                "This introduces an applied moment of %s N*mm about the pilot "
                "node's own location - see the EQUILIBRIUM section after "
                "solving for whether it is fully reacted.",
                name, offset, applied_moment,
            )
        else:
            log.info(
                "Load: resultant %s N on '%s' via distributing coupling to pilot node %d",
                vector, name, pilot_id,
            )
        metadata["loads"].append(load_metadata)

    # The driven displacements (L2.2), after the step's other keywords, before the output requests
    # (the order of the MEASURED solved run: *STATIC, *BOUNDARY, *NODE FILE, *EL FILE).
    if buckling and driven_boundary is not None:
        # G5.2.2.c (defence): buckling_problems refuses a prescribed displacement first; should one
        # ever reach this point, no displacement value is written into a buckling step.
        raise PipelineError(
            "A prescribed displacement reached the solver input of a buckling run: a buckling step "
            "scales loads, not displacements, so nothing was written.")
    if driven_boundary is not None:
        step_keywords.append(driven_boundary)

    # ------------------------------------------------------------ result output
    if buckling:
        # G5.2.2.c: the buckling mode shapes (U) only; element output (stress, PEEQ, strain) is not
        # asked for in a buckling step in this version (the stress of the applied load: G5.2.2.i).
        if plastic or options.strain:
            raise PipelineError(
                "Element output (plasticity or strain) reached the solver input of a buckling run; "
                "a buckling step in this version asks for the mode shapes only, so nothing was "
                "written.")
        step_keywords.append(sk.NodeFile([enums.ENodeFileResults.U]))
        step.add_step_keywords(*step_keywords)
        log.info(
            "Model assembled: linear buckling (buckle step), %d buckling factors, loads scaled "
            "together, nlgeom not written, unit system %s",
            options.modes, cfg.UNIT_SYSTEM,
        )
        return metadata

    element_results = [enums.EElFileResults.S]
    if plastic:
        # Equivalent plastic strain. CalculiX aliases a request for PE to PEEQ
        # (Phase 0, confirmed by a real solver warning), so this is a scalar;
        # no plastic-strain tensor is available through *EL FILE.
        element_results.append(enums.EElFileResults.PEEQ)
    if analysis is not None and analysis.strain:
        # O1.1, opt-in only (ANALYSIS "strain"): total (Lagrange) strain, written to the .frd under
        # the name TOSTRAIN. Never requested otherwise, so the .inp of every other run is unchanged.
        element_results.append(enums.EElFileResults.E)
    step_keywords.extend([
        sk.NodeFile([enums.ENodeFileResults.U, enums.ENodeFileResults.RF]),
        sk.ElFile(element_results),
    ])
    step.add_step_keywords(*step_keywords)

    nlgeom_on = analysis is not None and analysis.nlgeom
    log.info(
        "Model assembled: %s, unit system %s",
        "plastic static (incremental step, PEEQ requested), nlgeom off" if plastic
        else "geometrically nonlinear static, nlgeom on" if nlgeom_on
        else "linear static, nlgeom off",
        cfg.UNIT_SYSTEM,
    )
    return metadata


def constraint_metadata(entry: dict, name: str, dofs: list[int]) -> dict[str, Any]:
    """The build-metadata record of one constraint entry: {"target", "dof"} for a plain support
    (unchanged), plus "value" (mm, as given) for a prescribed displacement, so a later reader
    of metadata["constraints"] never mistakes a driven entry for a zero hold (L2.2)."""
    record: dict[str, Any] = {"target": name, "dof": dofs}
    if displacement_options.has_value(entry):
        record["value"] = entry["value"]
    return record


def create_model(ccx_path: str, cgx_path: str, jobname: str, working_dir: Path):
    """Instantiate a pygccx model. Returned as a context manager."""
    return ccx_model.Model(
        ccx_path=ccx_path,
        cgx_path=cgx_path,
        jobname=jobname,
        working_dir=str(working_dir),
    )
