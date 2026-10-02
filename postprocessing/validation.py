"""
Validation against closed-form analytical solutions.

This is the v1 trust gate. A pipeline that produces numbers is worthless until
at least one of those numbers has been checked against a result derived
independently of the pipeline.

The regression bed starts with the end-loaded cantilever. Every further case
added here should follow the same shape: a geometry and load for which a
textbook closed-form solution exists, solved through the full pipeline, with
the comparison recorded.

WHY THE TOLERANCE IS NOT TIGHTER
--------------------------------
Euler-Bernoulli beam theory neglects transverse shear deformation. A 3D solid
model does not, so the simulated deflection is legitimately slightly larger
than the Euler-Bernoulli prediction. The gap scales with (h/L)^2, so for a
slender beam (L/h >= 20) it is well under one percent, but it is real and it is
not an error. The Timoshenko value, which includes shear, is computed alongside
and is the more honest comparison for a stubby beam.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

TIMOSHENKO_SHEAR_COEFF_RECTANGLE = 5.0 / 6.0


@dataclass
class ValidationResult:
    """Outcome of comparing a simulated value against an analytical prediction."""

    case: str
    quantity: str
    simulated: float
    analytical_euler: float
    analytical_timoshenko: float
    relative_error_euler: float
    relative_error_timoshenko: float
    tolerance: float
    passed: bool

    def report(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return "\n".join([
            "ANALYTICAL VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Quantity           : {self.quantity}",
            "",
            f"Simulated          : {self.simulated:.6g} mm",
            f"Euler-Bernoulli    : {self.analytical_euler:.6g} mm   "
            f"(error {self.relative_error_euler:+.3%})",
            f"Timoshenko (shear) : {self.analytical_timoshenko:.6g} mm   "
            f"(error {self.relative_error_timoshenko:+.3%})",
            "",
            f"Tolerance          : {self.tolerance:.1%} against Euler-Bernoulli",
            f"Result             : {status}",
        ]) + "\n"


@dataclass
class BenchmarkValidationResult:
    """
    Outcome of comparing a simulated value against a published benchmark.

    Distinct from `ValidationResult`, which compares against a closed-form
    expression this pipeline evaluates itself. A published benchmark has a
    citation and a fixed reference number, and carries no analytical variants
    to report alongside it.
    """

    case: str
    quantity: str
    simulated: float
    reference: float
    source: str
    relative_error: float
    tolerance: float
    passed: bool
    location: tuple[float, float, float]
    node_id: int
    node_distance: float
    notes: str = ""

    def report(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            "BENCHMARK VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Quantity           : {self.quantity}",
            f"Location           : ({self.location[0]:.4g}, {self.location[1]:.4g}, "
            f"{self.location[2]:.4g}) mm",
            f"Nearest node       : {self.node_id}, {self.node_distance:.4g} mm away",
            "",
            f"Simulated          : {self.simulated:.6g} MPa",
            f"Reference          : {self.reference:.6g} MPa   "
            f"(error {self.relative_error:+.3%})",
            f"Source             : {self.source}",
            "",
            f"Tolerance          : {self.tolerance:.1%}",
            f"Result             : {status}",
        ]
        if self.notes:
            lines += ["", self.notes]
        return "\n".join(lines) + "\n"


STRESS_COMPONENTS = {"xx": 0, "yy": 1, "zz": 2, "xy": 3, "yz": 4, "zx": 5}
"""CalculiX writes the stress tensor in this component order."""


def measure_point_stress(
    parsed: dict[str, Any],
    point: tuple[float, float, float],
    component: str,
) -> tuple[float, int, float]:
    """
    Read one stress component at the node nearest a given coordinate.

    Args:
        parsed: Output of `frd_parser.parse_frd`, including node coordinates.
        point: Target coordinate in mm.
        component: One of xx, yy, zz, xy, yz, zx.

    Returns:
        Tuple of (stress value in MPa, node id, distance from the point in mm).
    """
    if component not in STRESS_COMPONENTS:
        raise PipelineError(
            f"Unknown stress component '{component}'. Valid: "
            f"{', '.join(sorted(STRESS_COMPONENTS))}"
        )
    if "stress" not in parsed:
        raise PipelineError(
            "The result file contains no stress data, so a stress benchmark cannot "
            "be evaluated."
        )
    if "coordinates" not in parsed:
        raise PipelineError(
            "The parsed results carry no node coordinates, which are needed to "
            "locate a point. Re-run the analysis."
        )

    coordinates = parsed["coordinates"]
    distances = np.linalg.norm(coordinates - np.asarray(point, dtype=float), axis=1)
    index = int(np.argmin(distances))

    return (
        float(parsed["stress"][index, STRESS_COMPONENTS[component]]),
        int(parsed["node_ids"][index]),
        float(distances[index]),
    )


def cantilever_tip_deflection(
    force: float,
    length: float,
    width: float,
    height: float,
    youngs_modulus: float,
    poissons_ratio: float,
) -> tuple[float, float]:
    """
    Closed-form tip deflection of an end-loaded cantilever, rectangular section.

    Args:
        force: Transverse tip load, N.
        length: Beam length, mm.
        width: Section dimension perpendicular to the load, mm.
        height: Section dimension parallel to the load, mm.
        youngs_modulus: E, MPa.
        poissons_ratio: nu.

    Returns:
        Tuple of (Euler-Bernoulli deflection, Timoshenko deflection), both mm.
    """
    if min(force, length, width, height, youngs_modulus) <= 0:
        raise PipelineError("Cantilever analytical inputs must all be positive.")

    second_moment = width * height**3 / 12.0
    euler = abs(force) * length**3 / (3.0 * youngs_modulus * second_moment)

    shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
    area = width * height
    shear_term = abs(force) * length / (
        TIMOSHENKO_SHEAR_COEFF_RECTANGLE * area * shear_modulus
    )
    timoshenko = euler + shear_term

    return euler, timoshenko


def cantilever_udl_tip_deflection(
    pressure: float,
    length: float,
    width: float,
    height: float,
    youngs_modulus: float,
    poissons_ratio: float,
) -> tuple[float, float]:
    """
    Closed-form tip deflection of a cantilever under uniformly distributed load.

    The UDL arrives as a pressure on the beam's upper face, so the load per unit
    length is w = p * b, where b is the face width perpendicular to the beam
    axis.

        Euler-Bernoulli   delta = w L^4 / (8 E I)
        shear correction  delta = w L^2 / (2 k A G)

    Args:
        pressure: Uniform pressure on the loaded face, MPa.
        length: Beam length, mm.
        width: Section dimension perpendicular to the load, mm. Also the width
            of the loaded face.
        height: Section dimension parallel to the load, mm.
        youngs_modulus: E, MPa.
        poissons_ratio: nu.

    Returns:
        Tuple of (Euler-Bernoulli deflection, Timoshenko deflection), both mm.
    """
    if min(abs(pressure), length, width, height, youngs_modulus) <= 0:
        raise PipelineError("Cantilever UDL analytical inputs must all be non-zero.")

    load_per_length = abs(pressure) * width
    second_moment = width * height**3 / 12.0
    euler = load_per_length * length**4 / (8.0 * youngs_modulus * second_moment)

    shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
    area = width * height
    shear_term = load_per_length * length**2 / (
        2.0 * TIMOSHENKO_SHEAR_COEFF_RECTANGLE * area * shear_modulus
    )

    return euler, euler + shear_term


def measure_face_deflection(
    parsed: dict[str, Any],
    face_node_ids: list[int],
    direction: int,
) -> float:
    """
    Mean nodal displacement of a face along one axis.

    The mean over the face is used rather than the single largest nodal value.
    A distributing coupling produces a small amount of local variation across
    the loaded face; averaging removes it and gives the rigid-body-equivalent
    deflection that beam theory predicts.

    Args:
        parsed: Output of `frd_parser.parse_frd`.
        face_node_ids: Node ids belonging to the face.
        direction: 0, 1 or 2 for x, y or z.

    Returns:
        Mean signed displacement along the axis, mm.
    """
    if direction not in (0, 1, 2):
        raise PipelineError(f"direction must be 0, 1 or 2, got {direction}")

    node_ids = parsed["node_ids"]
    lookup = {int(nid): i for i, nid in enumerate(node_ids)}

    indices = [lookup[int(nid)] for nid in face_node_ids if int(nid) in lookup]
    if not indices:
        raise PipelineError(
            "None of the requested face nodes appear in the result file. The node set "
            "and the results do not correspond to the same model."
        )
    if len(indices) < len(face_node_ids):
        log.warning(
            "%d of %d face nodes were absent from the results.",
            len(face_node_ids) - len(indices), len(face_node_ids),
        )

    return float(np.mean(parsed["displacement"][indices, direction]))


LE10_SOURCE = (
    "Test LE10, NAFEMS Publication TNSB Rev. 3, 'The Standard NAFEMS "
    "Benchmarks', October 1990"
)

LE10_MESH_NOTE = (
    "Note on mesh density. A point stress is an extrapolated nodal value, not a\n"
    "converged field value, so it is sensitive to how elements happen to meet at\n"
    "the point. Abaqus's own verification manual reports C3D10 giving +1.15% on\n"
    "their coarse mesh and +7.24% on their fine one - worse with refinement -\n"
    "because several elements meet at point D on the coarse mesh and only one\n"
    "does on the fine one.\n"
    "\n"
    "That does NOT reproduce on this pipeline's Gmsh meshes, which converge\n"
    "monotonically:\n"
    "\n"
    "    300 mm elements      987 elements    -5.543 MPa   -3.03%\n"
    "    200 mm elements    2 646 elements    -5.442 MPa   -1.15%\n"
    "    150 mm elements    5 150 elements    -5.433 MPa   -0.99%\n"
    "    100 mm elements   17 208 elements    -5.367 MPa   +0.24%\n"
    "\n"
    "The element size is pinned in the run configuration for reproducibility,\n"
    "not because refining it would hurt. The general caution stands: a point\n"
    "stress depends on local mesh topology in a way a field quantity does not,\n"
    "so it is not evidence of convergence on its own."
)

def validate_nafems_le10(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float | None = None,
) -> BenchmarkValidationResult:
    """
    Compare a point stress against the NAFEMS LE10 published reference.

    LE10 is a thick elliptic plate with an elliptic hole under uniform
    pressure. The target is the direct stress in the y direction at point D on
    the upper surface, for which NAFEMS publishes -5.38 MPa.

    This is the first case in the regression bed that validates STRESS rather
    than displacement. The cantilever cases prove the pipeline computes
    deflection correctly; they say nothing about whether the stress field is
    right, because a displacement check is insensitive to errors that a stress
    check is not.

    Args:
        parsed: Output of `frd_parser.parse_frd`, including coordinates.
        node_sets: Unused; present so every validator shares one signature.
        analytical_spec: Dictionary with `point`, `component`, `reference` and
            optionally `tolerance`.
        material: Material definition, used only to report what was solved.
        tolerance: Overrides the spec's tolerance if given.

    Returns:
        A `BenchmarkValidationResult`.
    """
    point = tuple(float(v) for v in analytical_spec["point"])
    component = str(analytical_spec.get("component", "yy")).lower()
    reference = float(analytical_spec["reference"])
    if tolerance is None:
        tolerance = float(analytical_spec.get("tolerance", 0.10))

    simulated, node_id, distance = measure_point_stress(parsed, point, component)

    if distance > 1.0:
        raise PipelineError(
            f"The nearest node to {point} is {distance:.4g} mm away. The benchmark "
            f"point must coincide with a node, or the stress read there is not the "
            f"benchmark's quantity. Check the geometry and the mesh."
        )

    if reference != 0.0 and simulated != 0.0 and (simulated > 0) != (reference > 0):
        raise PipelineError(
            f"Stress at the benchmark point came out {simulated:+.6g} MPa, but the "
            f"reference is {reference:+.6g} MPa - opposite in sign. The pressure is "
            f"most likely acting the wrong way, or a constraint is on the wrong "
            f"face. A magnitude comparison would have hidden this."
        )

    relative_error = (simulated - reference) / abs(reference)
    passed = abs(relative_error) <= tolerance

    result = BenchmarkValidationResult(
        case="nafems_le10",
        quantity=f"direct stress sigma_{component} at point D",
        simulated=simulated,
        reference=reference,
        source=LE10_SOURCE,
        relative_error=relative_error,
        tolerance=tolerance,
        passed=passed,
        location=point,
        node_id=node_id,
        node_distance=distance,
        notes=LE10_MESH_NOTE,
    )

    log.info(
        "Validation: sigma_%s at D = %.6g MPa vs reference %.6g MPa (%+.3f%%) -> %s",
        component, simulated, reference, relative_error * 100.0,
        "PASS" if passed else "FAIL",
    )
    return result


def validate_cantilever_udl(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float = cfg.VALIDATION_REL_TOL,
) -> ValidationResult:
    """
    Compare simulated tip deflection against the cantilever UDL closed-form
    solution.

    This case exists primarily to verify the pressure load path. A concentrated
    force and a distributed pressure travel through completely different
    CalculiX keywords, so proving one says nothing about the other. It also
    catches a sign error immediately: if the pressure convention were inverted,
    the beam would deflect the wrong way and the comparison would be nowhere
    near.

    Args:
        parsed: Output of `frd_parser.parse_frd`.
        node_sets: Mapping of tag name to node ids, keyed by the spec's `target`.
        analytical_spec: Dictionary with `pressure`, `length`, `width`, `height`
            and `direction` (0/1/2).
        material: Material definition dictionary.
        tolerance: Relative tolerance against the Euler-Bernoulli prediction.

    Returns:
        A `ValidationResult`.
    """
    direction = int(analytical_spec["direction"])
    target = str(analytical_spec["target"]).upper()
    signed = measure_face_deflection(parsed, node_sets[target], direction)
    simulated = abs(signed)

    euler, timoshenko = cantilever_udl_tip_deflection(
        pressure=float(analytical_spec["pressure"]),
        length=float(analytical_spec["length"]),
        width=float(analytical_spec["width"]),
        height=float(analytical_spec["height"]),
        youngs_modulus=float(material["youngs_modulus"]),
        poissons_ratio=float(material["poissons_ratio"]),
    )

    expected_sign = analytical_spec.get("expected_sign")
    if expected_sign is not None and signed != 0.0:
        if (signed > 0) != (float(expected_sign) > 0):
            raise PipelineError(
                f"The beam deflected in the wrong direction: measured "
                f"{signed:+.6g} mm along axis {direction}, expected the opposite "
                f"sign. A pressure load acting the wrong way is the usual cause - "
                f"CalculiX pressure is positive INTO the face."
            )

    error_euler = (simulated - euler) / euler
    error_timoshenko = (simulated - timoshenko) / timoshenko

    result = ValidationResult(
        case="cantilever_udl",
        quantity="tip deflection (mean over free end face)",
        simulated=simulated,
        analytical_euler=euler,
        analytical_timoshenko=timoshenko,
        relative_error_euler=error_euler,
        relative_error_timoshenko=error_timoshenko,
        tolerance=tolerance,
        passed=abs(error_euler) <= tolerance,
    )

    log.info(
        "Validation: simulated %.6g mm (%+.6g signed) vs Euler-Bernoulli %.6g mm "
        "(%+.3f%%) -> %s",
        simulated, signed, euler, error_euler * 100.0,
        "PASS" if result.passed else "FAIL",
    )
    return result


def validate_cantilever(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float = cfg.VALIDATION_REL_TOL,
) -> ValidationResult:
    """
    Compare simulated tip deflection against the cantilever closed-form solution.

    Args:
        parsed: Output of `frd_parser.parse_frd`.
        node_sets: Mapping of tag name to node ids, keyed by the spec's `target`.
        analytical_spec: Dictionary with `force`, `length`, `width`, `height`
            and `direction` (0/1/2).
        material: Material definition dictionary.
        tolerance: Relative tolerance against the Euler-Bernoulli prediction.

    Returns:
        A `ValidationResult`.
    """
    direction = int(analytical_spec["direction"])
    target = str(analytical_spec["target"]).upper()
    simulated = abs(measure_face_deflection(parsed, node_sets[target], direction))

    euler, timoshenko = cantilever_tip_deflection(
        force=float(analytical_spec["force"]),
        length=float(analytical_spec["length"]),
        width=float(analytical_spec["width"]),
        height=float(analytical_spec["height"]),
        youngs_modulus=float(material["youngs_modulus"]),
        poissons_ratio=float(material["poissons_ratio"]),
    )

    error_euler = (simulated - euler) / euler
    error_timoshenko = (simulated - timoshenko) / timoshenko

    slenderness = float(analytical_spec["length"]) / float(analytical_spec["height"])
    if slenderness < 10.0:
        log.warning(
            "Beam slenderness L/h = %.1f is low. Euler-Bernoulli omits shear "
            "deflection and will under-predict noticeably; treat the Timoshenko "
            "comparison as the meaningful one.",
            slenderness,
        )

    result = ValidationResult(
        case="cantilever_end_load",
        quantity="tip deflection (mean over loaded face)",
        simulated=simulated,
        analytical_euler=euler,
        analytical_timoshenko=timoshenko,
        relative_error_euler=error_euler,
        relative_error_timoshenko=error_timoshenko,
        tolerance=tolerance,
        passed=abs(error_euler) <= tolerance,
    )

    log.info(
        "Validation: simulated %.6g mm vs Euler-Bernoulli %.6g mm (%+.3f%%) -> %s",
        simulated, euler, error_euler * 100.0, "PASS" if result.passed else "FAIL",
    )
    return result


# --------------------------------------------------------------------------- #
# Large deflection (geometric nonlinearity) - closed-form elastica
# --------------------------------------------------------------------------- #

def elastica_tip(alpha: float, steps: int = 4000) -> tuple[float, float, float]:
    """
    Closed-form large-deflection solution for a cantilever under a transverse
    tip load that keeps a FIXED GLOBAL DIRECTION as the beam deforms (not a
    follower load) - the elastica.

    Non-dimensionalised by beam length L: alpha = P*L^2/(E*I) is the loading
    parameter. The beam's own curvature equation (theta' = w, w' = -alpha*cos
    theta, in arc-length coordinates s/L in [0, 1]) is integrated by RK4 from
    the tip (s=1, known moment/curvature w=0 there... actually from the free
    end inward is not how this is set up - see below) using a shooting method
    on the unknown base curvature c = theta'(0), adjusting c until the
    integrated curvature reaches zero at the free end (w(1) = 0, the free-end
    boundary condition: zero bending moment at the tip).

    Args:
        alpha: Dimensionless load parameter, P*L^2/(E*I). Must be positive.
        steps: RK4 integration steps along the beam's arc length.

    Returns:
        Tuple of (v/L, u/L, tip_rotation_rad): transverse tip deflection
        fraction, axial shortening fraction, and tip rotation in radians.

    Raises:
        ValueError: If alpha is not positive.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    def integrate(c):
        h = 1.0 / steps
        th, w, x, y = 0.0, c, 0.0, 0.0

        def f(th, w):
            return w, -alpha * math.cos(th), math.cos(th), math.sin(th)

        for _ in range(steps):
            k1 = f(th, w)
            k2 = f(th + 0.5 * h * k1[0], w + 0.5 * h * k1[1])
            k3 = f(th + 0.5 * h * k2[0], w + 0.5 * h * k2[1])
            k4 = f(th + h * k3[0], w + h * k3[1])
            th += h * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
            w += h * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
            x += h * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6
            y += h * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6
        return th, w, x, y

    lo, hi = 0.0, alpha
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if integrate(mid)[1] > 0.0:
            hi = mid
        else:
            lo = mid
    th, w, x, y = integrate(0.5 * (lo + hi))
    return y, 1.0 - x, th


@dataclass
class LargeDeflectionValidationResult:
    """Outcome of comparing a geometrically nonlinear FE result against the
    closed-form elastica solution."""

    case: str
    alpha: float
    simulated_deflection: float
    reference_deflection: float
    relative_error_deflection: float
    simulated_shortening: float
    reference_shortening: float
    relative_error_shortening: float
    tolerance: float
    linear_prediction: float
    linear_relative_error: float
    passed: bool

    def report(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return "\n".join([
            "LARGE-DEFLECTION VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Loading parameter  : alpha = P*L^2/(E*I) = {self.alpha:.6g}",
            "",
            f"Tip deflection (v) : FE {self.simulated_deflection:.6g} mm vs "
            f"closed-form {self.reference_deflection:.6g} mm   "
            f"(error {self.relative_error_deflection:+.3%})",
            f"Shortening (u)     : FE {self.simulated_shortening:.6g} mm vs "
            f"closed-form {self.reference_shortening:.6g} mm   "
            f"(error {self.relative_error_shortening:+.3%})",
            "",
            f"For context, the SMALL-deflection (linear) prediction P*L^3/(3*E*I) "
            f"is {self.linear_prediction:.6g} mm,",
            f"which differs from the closed-form large-deflection value by "
            f"{self.linear_relative_error:+.3%} - this is exactly the effect",
            "geometric nonlinearity is meant to capture; it is not an error in",
            "either calculation.",
            "",
            f"Tolerance          : {self.tolerance:.1%}, applied to both deflection "
            f"and shortening",
            f"Result             : {status}",
        ]) + "\n"


def validate_cantilever_large_deflection(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float | None = None,
) -> LargeDeflectionValidationResult:
    """
    Compare a geometrically nonlinear FE result against the closed-form
    elastica solution for a cantilever under a fixed-direction transverse tip
    load.

    Reuses validate_cantilever's own conventions exactly (see its docstring
    and this module's recon notes): E from material["youngs_modulus"], the
    target face's nodes from node_sets[target], a direction index (0/1/2) for
    the load/deflection axis, and height as the section dimension PARALLEL to
    the load (width perpendicular). validate_cantilever itself has no notion
    of which global axis is the beam's own length axis - it only consumes
    magnitudes - so this adds an optional "axis" spec key (0/1/2, default 0,
    matching fixtures/make_test_beam.py's own length-along-x convention) to
    know which axis to measure shortening along.

    Args:
        parsed: Output of frd_parser.parse_frd.
        node_sets: Mapping of tag name to node ids, keyed by the spec's "target".
        analytical_spec: Dictionary with "target", "direction" (0/1/2), "force",
            "length", "width", "height", and optionally "axis" (0/1/2, default 0)
            and "tolerance".
        material: Material definition dictionary.
        tolerance: Overrides the spec's tolerance if given.

    Returns:
        A LargeDeflectionValidationResult.
    """
    direction = int(analytical_spec["direction"])
    axis = int(analytical_spec.get("axis", 0))
    target = str(analytical_spec["target"]).upper()
    force = float(analytical_spec["force"])
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    youngs_modulus = float(material["youngs_modulus"])
    if tolerance is None:
        tolerance = float(
            analytical_spec.get("tolerance", cfg.VALIDATION_LARGE_DEFLECTION_REL_TOL)
        )

    second_moment = width * height ** 3 / 12.0
    alpha = abs(force) * length ** 2 / (youngs_modulus * second_moment)

    v_over_l, u_over_l, _tip_rotation = elastica_tip(alpha)
    reference_deflection = length * v_over_l
    reference_shortening = length * u_over_l

    face_nodes = node_sets[target]
    simulated_deflection = abs(measure_face_deflection(parsed, face_nodes, direction))
    # Shortening is the beam getting SHORTER along its own axis as it bends -
    # the mean axial displacement is negative (moves back toward the fixed
    # end), so shortening is minus that mean, per the task's own convention.
    simulated_shortening = -measure_face_deflection(parsed, face_nodes, axis)

    error_deflection = (
        (simulated_deflection - reference_deflection) / reference_deflection
        if reference_deflection else 0.0
    )
    shortening_floor = max(abs(reference_shortening), 1e-3 * length)
    error_shortening = (simulated_shortening - reference_shortening) / shortening_floor

    linear_prediction = abs(force) * length ** 3 / (3.0 * youngs_modulus * second_moment)
    linear_relative_error = (
        (linear_prediction - reference_deflection) / reference_deflection
        if reference_deflection else 0.0
    )

    passed = abs(error_deflection) <= tolerance and abs(error_shortening) <= tolerance

    result = LargeDeflectionValidationResult(
        case="cantilever_large_deflection",
        alpha=alpha,
        simulated_deflection=simulated_deflection,
        reference_deflection=reference_deflection,
        relative_error_deflection=error_deflection,
        simulated_shortening=simulated_shortening,
        reference_shortening=reference_shortening,
        relative_error_shortening=error_shortening,
        tolerance=tolerance,
        linear_prediction=linear_prediction,
        linear_relative_error=linear_relative_error,
        passed=passed,
    )

    log.info(
        "Validation: alpha=%.6g, deflection FE %.6g mm vs elastica %.6g mm (%+.3f%%), "
        "shortening FE %.6g mm vs elastica %.6g mm (%+.3f%%) -> %s",
        alpha, simulated_deflection, reference_deflection, error_deflection * 100.0,
        simulated_shortening, reference_shortening, error_shortening * 100.0,
        "PASS" if passed else "FAIL",
    )
    return result
