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

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader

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
    # The force carries the sign of the applied load (run.py's pre-solve check
    # requires it to), so only its magnitude must be non-zero, as for the UDL.
    if min(abs(force), length, width, height, youngs_modulus) <= 0:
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
    project_dir: Path | None = None,
    run_dir: Path | None = None,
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
    project_dir: Path | None = None,
    run_dir: Path | None = None,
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
    project_dir: Path | None = None,
    run_dir: Path | None = None,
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
    project_dir: Path | None = None,
    run_dir: Path | None = None,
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


# --------------------------------------------------------------------------- #
# Plastic bar: force-driven uniaxial bar, multilinear isotropic hardening
# --------------------------------------------------------------------------- #

def plastic_strain_at_stress(curve: list[dict[str, Any]], stress: float) -> float:
    """
    Equivalent plastic strain a force-driven bar reaches at a given uniaxial
    stress: the piecewise-linear INVERSE of a material's hardening curve
    (true stress against plastic strain, as validated by
    material_loader.load_material).

    Returns 0.0 at or below the initial yield (the first stress on the curve).

    Raises:
        PipelineError: if the stress is above what the curve can carry (above
            its largest stress, or above the yield of a perfectly plastic
            one-point curve) - a force-driven bar has no equilibrium there, so
            there is no answer to compare with - or if it equals a stress level
            on a flat segment, where the strain is indeterminate.
    """
    stresses = [float(point["true_stress"]) for point in curve]
    strains = [float(point["plastic_strain"]) for point in curve]
    if stress < 0.0:
        raise PipelineError("plastic_strain_at_stress needs a stress magnitude, not a negative value.")

    for index in range(len(curve) - 1):
        if stresses[index] == stresses[index + 1] and stress == stresses[index]:
            raise PipelineError(
                f"The applied stress {stress:.6g} MPa equals a flat stretch of the "
                f"material's hardening curve (perfectly plastic over a range of "
                f"strain), where the plastic strain of a force-driven bar is "
                f"indeterminate. Choose a different load."
            )
    if stress <= stresses[0]:
        return 0.0
    if len(curve) == 1 or stress > stresses[-1]:
        raise PipelineError(
            f"The applied stress {stress:.6g} MPa is above what the material's "
            f"hardening curve can carry ({stresses[-1]:.6g} MPa). A force-driven bar "
            f"has no equilibrium there, so there is no closed-form answer to "
            f"compare with. Choose a smaller load."
        )
    for index in range(len(curve) - 1):
        lower, upper = stresses[index], stresses[index + 1]
        if upper > lower and lower <= stress <= upper:
            fraction = (stress - lower) / (upper - lower)
            return strains[index] + fraction * (strains[index + 1] - strains[index])
    raise PipelineError("Internal error: the hardening curve could not be inverted.")


def plastic_bar_reference(material: dict[str, Any], stress: float,
                          length: float) -> tuple[float, float]:
    """
    Closed-form (small strain, linear geometry) elongation of a force-driven
    uniaxial bar at a given stress, from the material's own curve.

    Returns:
        (elongation in mm, equivalent plastic strain).
    """
    curve = material[material_loader.PLASTICITY_KEY]["hardening_curve"]
    plastic_strain = plastic_strain_at_stress(curve, stress)
    total_strain = stress / float(material["youngs_modulus"]) + plastic_strain
    return total_strain * length, plastic_strain


@dataclass
class PlasticBarValidationResult:
    """Outcome of comparing a plastic uniaxial-bar solve against the closed form
    derived from the material's own hardening curve.

    D12 (2026-10-05): this validator's reference (plastic_bar_reference) is a
    SMALL-STRAIN, LINEAR-GEOMETRY closed form. A run with nlgeom on makes that
    reference inapplicable - state is "inconclusive" (never "pass") in that
    case; see validate_bar_plastic_finite_strain for the large-deflection
    counterpart this benchmark gets instead."""

    case: str
    regime: str
    applied_stress: float
    expected_plastic_strain: float
    simulated_elongation: float
    reference_elongation: float
    relative_error: float
    tolerance: float
    passed: bool
    state: str = "pass"
    reason: str = ""
    max_peeq: float | None = None
    central_region_nodes: int = 0
    central_mean_peeq: float | None = None
    central_peeq_difference: float | None = None
    central_mean_axial_stress: float | None = None
    central_stress_relative_error: float | None = None

    def report(self) -> str:
        if self.state == "inconclusive":
            return "\n".join([
                "PLASTIC BAR VALIDATION",
                "=" * 60,
                f"Case               : {self.case}",
                "",
                "Result             : INCONCLUSIVE",
                f"Reason             : {self.reason}",
            ]) + "\n"
        status = "PASS" if self.passed else "FAIL"
        regime_text = (
            "elastic control (applied stress at or below the initial yield)"
            if self.regime == "elastic_control"
            else "plastic (applied stress above the initial yield)"
        )
        lines = [
            "PLASTIC BAR VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Regime             : {regime_text}",
            f"Applied stress     : {self.applied_stress:.6g} MPa (force / cross-section area)",
            f"Expected plastic strain : {self.expected_plastic_strain:.6g}   "
            f"(from the material's own curve)",
            "",
            f"Loaded face mean displacement : FE {self.simulated_elongation:.6g} mm vs "
            f"closed-form {self.reference_elongation:.6g} mm   "
            f"(error {self.relative_error:+.3%})",
            "",
            f"Tolerance          : {self.tolerance:.2%} (provisional placeholder, "
            f"fixed before the runs)",
            f"Result             : {status}",
            "",
            "Secondary evidence (reported, not part of the pass/fail):",
        ]
        if self.max_peeq is None and self.central_mean_peeq is None \
                and self.central_mean_axial_stress is None:
            lines.append("  not available (the results carry no plastic strain, "
                         "node coordinates or stress)")
        if self.max_peeq is not None:
            lines.append(f"  Max plastic strain (whole model)   : {self.max_peeq:.6g}")
        if self.central_mean_peeq is not None:
            lines.append(
                f"  Mean plastic strain, central half  : {self.central_mean_peeq:.6g} "
                f"vs expected {self.expected_plastic_strain:.6g}   "
                f"(difference {self.central_peeq_difference:+.3g}, "
                f"{self.central_region_nodes} nodes)"
            )
        if self.central_mean_axial_stress is not None:
            lines.append(
                f"  Mean axial stress, central half    : "
                f"{self.central_mean_axial_stress:.6g} MPa vs applied "
                f"{self.applied_stress:.6g} MPa   "
                f"(error {self.central_stress_relative_error:+.3%})"
            )
        lines += [
            "",
            "The closed form is derived from this material's own hardening curve, so",
            "this checks the pipeline's solve (the plasticity card, the incremental",
            "step and the output), not the curve data.",
        ]
        return "\n".join(lines) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json."""
        return {
            "case": self.case,
            "state": self.state,
            "passed": bool(self.passed),
            "reason": self.reason,
            "regime": self.regime,
            "tolerance": float(self.tolerance),
            "applied_stress_mpa": float(self.applied_stress),
            "expected_plastic_strain": float(self.expected_plastic_strain),
            "simulated_displacement_mm": float(self.simulated_elongation),
            "reference_displacement_mm": float(self.reference_elongation),
            "relative_error": float(self.relative_error),
            "max_peeq": self.max_peeq,
            "central_region_nodes": int(self.central_region_nodes),
            "central_mean_peeq": self.central_mean_peeq,
            "central_peeq_difference": self.central_peeq_difference,
            "central_mean_axial_stress_mpa": self.central_mean_axial_stress,
            "central_stress_relative_error": self.central_stress_relative_error,
        }


def validate_bar_bilinear_plastic(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float | None = None,
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> PlasticBarValidationResult:
    """
    Compare a plastic uniaxial-bar solve against the closed form derived from
    the material's own hardening curve (see plastic_bar_reference).

    Args:
        parsed: Output of frd_parser.parse_frd.
        node_sets: Mapping of tag name to node ids, keyed by the spec's "target".
        analytical_spec: Dictionary with "target" (the loaded end face),
            "direction" (0/1/2, the bar's axis and the load direction), "force"
            (N, signed), "length", "width", "height" (mm), optionally
            "tolerance" (overrides the regime default), and optionally
            "nlgeom" (bool, injected by run.py from this run's own ANALYSIS -
            see below).
        material: Material definition; it must carry a plasticity block.
        tolerance: Overrides the spec's tolerance if given.

    Returns:
        A PlasticBarValidationResult. state is "inconclusive" (never "pass")
        when analytical_spec["nlgeom"] is True (D12, 2026-10-05): this
        validator's closed form (plastic_bar_reference) is small-strain and
        linear-geometry, so it is not a fair comparison for a run solved with
        large deflection on. Use validate_bar_plastic_finite_strain instead
        for an nlgeom+plasticity run.

    Raises:
        PipelineError: for a material with no plasticity curve, non-positive
            dimensions, or a stress the curve cannot carry.
    """
    if not material_loader.has_plasticity(material):
        raise PipelineError(
            "Validation case 'bar_bilinear_plastic' needs a material with a "
            "plasticity curve."
        )
    if analytical_spec.get("nlgeom"):
        return PlasticBarValidationResult(
            case="bar_bilinear_plastic", regime="", applied_stress=0.0,
            expected_plastic_strain=0.0, simulated_elongation=0.0,
            reference_elongation=0.0, relative_error=0.0, tolerance=float("nan"),
            passed=False, state="inconclusive",
            reason=(
                "This run has large deflection (nlgeom) switched on. "
                "bar_bilinear_plastic's closed form (plastic_bar_reference) is "
                "small-strain and linear-geometry, so it is not a fair "
                "comparison here - use validation case "
                "'bar_plastic_finite_strain' instead, which compares against "
                "the Hencky finite-strain closed form H1."
            ),
        )
    direction = int(analytical_spec["direction"])
    target = str(analytical_spec["target"]).upper()
    force = float(analytical_spec["force"])
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        raise PipelineError(
            "Validation case 'bar_bilinear_plastic' needs a positive length, "
            "width and height."
        )

    applied_stress = abs(force) / (width * height)
    reference, expected_plastic_strain = plastic_bar_reference(
        material, applied_stress, length
    )
    regime = "plastic" if expected_plastic_strain > 0.0 else "elastic_control"
    if tolerance is None:
        tolerance = float(analytical_spec.get(
            "tolerance",
            cfg.VALIDATION_PLASTIC_REL_TOL if regime == "plastic"
            else cfg.VALIDATION_PLASTIC_CONTROL_REL_TOL,
        ))

    simulated = abs(measure_face_deflection(parsed, node_sets[target], direction))
    relative_error = (simulated - reference) / reference if reference else 0.0
    passed = abs(relative_error) <= tolerance

    max_peeq = None
    central_nodes = 0
    central_mean_peeq = None
    central_peeq_difference = None
    central_mean_stress = None
    central_stress_error = None

    peeq = parsed.get("peeq")
    if peeq is not None and np.size(peeq) > 0:
        max_peeq = float(np.max(peeq))
    coordinates = parsed.get("coordinates")
    if coordinates is not None:
        positions = np.asarray(coordinates, dtype=float)[:, direction]
        finite = np.isfinite(positions)
        if finite.any():
            relative = positions - np.min(positions[finite])
            mask = finite & (relative >= 0.25 * length) & (relative <= 0.75 * length)
            central_nodes = int(np.count_nonzero(mask))
            if central_nodes:
                if peeq is not None and np.size(peeq) == mask.size:
                    central_mean_peeq = float(np.mean(np.asarray(peeq)[mask]))
                    central_peeq_difference = central_mean_peeq - expected_plastic_strain
                stress = parsed.get("stress")
                if stress is not None:
                    central_mean_stress = abs(float(np.mean(np.asarray(stress)[mask, direction])))
                    central_stress_error = (central_mean_stress - applied_stress) / applied_stress

    result = PlasticBarValidationResult(
        case="bar_bilinear_plastic",
        regime=regime,
        applied_stress=applied_stress,
        expected_plastic_strain=expected_plastic_strain,
        simulated_elongation=simulated,
        reference_elongation=reference,
        relative_error=relative_error,
        tolerance=tolerance,
        passed=passed,
        max_peeq=max_peeq,
        central_region_nodes=central_nodes,
        central_mean_peeq=central_mean_peeq,
        central_peeq_difference=central_peeq_difference,
        central_mean_axial_stress=central_mean_stress,
        central_stress_relative_error=central_stress_error,
    )
    log.info(
        "Validation: plastic bar (%s), sigma=%.6g MPa, ep=%.6g, displacement FE %.6g mm "
        "vs closed-form %.6g mm (%+.3f%%), tolerance %.2f%% -> %s",
        regime, applied_stress, expected_plastic_strain, simulated, reference,
        relative_error * 100.0, tolerance * 100.0, "PASS" if passed else "FAIL",
    )
    return result


# --------------------------------------------------------------------------- #
# Cantilever perfect plasticity, beyond-clamp increment (decision D11)
# --------------------------------------------------------------------------- #
#
# A cantilever under a transverse tip load develops a plastic zone that grows
# from the fixed end, where curvature (and so stress) is largest. The clamp
# itself constrains a boundary layer of material near the root - roughly one
# element wide - whose kinematics a rigid-clamp beam-theory idealisation does
# not capture, so the WHOLE-TIP plastic increment is not a fair comparison
# (it is 17 to 43 percent below beam theory on every mesh tried; see the
# project's own measurement notes). The quantity validated here instead
# excludes that layer: it measures the plastic increment of tip deflection
# BEYOND a station x1, using the mesh's own node positions and a station-based
# slab average (not a single node) to read the local displacement and
# rotation there, so the comparison never depends on which exact node sits
# closest to x1.


def cantilever_plastic_curvature(
    moment: float,
    youngs_modulus: float,
    yield_strength: float,
    width: float,
    height: float,
) -> float:
    """
    Curvature of a rectangular beam section under bending moment `moment`,
    for a PERFECTLY PLASTIC material (one-point hardening curve, no further
    hardening past first yield).

        I  = width * height**3 / 12          second moment of area
        c  = height / 2                       extreme fibre distance
        My = yield_strength * I / c           moment at first yield
        Mp = 1.5 * My                         fully plastic moment (rectangle)

    For |moment| <= My the section is elastic: kappa = moment / (E I).
    For My < |moment| < Mp, the section has an elastic core of half-depth
    ye = c * sqrt(3 * (1 - moment/Mp)) and

        kappa = kappa_y / sqrt(3 * (1 - moment/Mp)),   kappa_y = yield/(E c)

    (standard elastic-perfectly-plastic rectangular section result). At or
    above Mp the section is a fully plastic hinge, where curvature is
    unbounded under this idealisation - raises PipelineError rather than
    returning an infinite or meaningless number.
    """
    second_moment = width * height ** 3 / 12.0
    half_depth = height / 2.0
    my = yield_strength * second_moment / half_depth
    mp = 1.5 * my
    m = abs(moment)
    if m <= my:
        return moment / (youngs_modulus * second_moment)
    if m >= mp:
        raise PipelineError(
            f"Bending moment {moment:.6g} has reached or passed the fully "
            f"plastic moment Mp={mp:.6g} for this section; curvature is "
            f"unbounded under the perfectly-plastic rectangular-section "
            f"idealisation. Choose a smaller load."
        )
    kappa_y = yield_strength / (youngs_modulus * half_depth)
    sign = 1.0 if moment >= 0.0 else -1.0
    return sign * kappa_y / math.sqrt(3.0 * (1.0 - m / mp))


def cantilever_plastic_increment_beyond_station(
    x1: float,
    force: float,
    length: float,
    width: float,
    height: float,
    youngs_modulus: float,
    yield_strength: float,
    n_steps: int = 4000,
) -> float:
    """
    Closed-form plastic increment of tip deflection beyond a station x1, for
    a cantilever of length `length` under a transverse tip load `force`
    (magnitude; measured from the fixed end at x=0), perfectly plastic
    rectangular section, following the D11 benchmark design.

    The bending moment at a section x (0 <= x <= length) from the fixed end
    is M(x) = force * (length - x). Curvature kappa(x) follows
    cantilever_plastic_curvature(M(x), ...). The theory deflection beyond x1
    (i.e. ignoring the span from 0 to x1 and the material inside it) is

        D_theory(x1) = integral_{x1}^{length} kappa(x) * (length - x) dx

    (a standard double-integration-of-curvature result, rewritten as the
    moment-area theorem applied from the tip). The purely elastic part of
    the same quantity is

        D_elastic(x1) = force * (length - x1)**3 / (3 E I)

    and the PLASTIC increment reported here is D_theory(x1) - D_elastic(x1):
    the excess deflection beyond x1 attributable to plasticity, with the
    elastic (always-present) part subtracted out. Integrated by Simpson's
    rule with n_steps even subdivisions (n_steps=4000 gives better than
    1e-6 relative accuracy against a step doubling, for every case this
    benchmark uses).

    Returns:
        D_theory(x1) - D_elastic(x1), mm. Zero if x1 >= length.
    """
    if x1 >= length:
        return 0.0
    if n_steps % 2 != 0:
        n_steps += 1
    second_moment = width * height ** 3 / 12.0

    def curvature_times_lever(x: float) -> float:
        moment = force * (length - x)
        kappa = cantilever_plastic_curvature(
            moment, youngs_modulus, yield_strength, width, height
        )
        return kappa * (length - x)

    xs = np.linspace(x1, length, n_steps + 1)
    ys = np.array([curvature_times_lever(x) for x in xs])
    h = (length - x1) / n_steps
    d_theory = (h / 3.0) * (
        ys[0] + ys[-1] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-1:2])
    )
    d_elastic = force * (length - x1) ** 3 / (3.0 * youngs_modulus * second_moment)
    return float(d_theory - d_elastic)


def cantilever_elastic_deflection_beyond_station(
    x1: float,
    force: float,
    length: float,
    width: float,
    height: float,
    youngs_modulus: float,
    poissons_ratio: float,
) -> float:
    """
    Closed-form ELASTIC tip deflection beyond a station x1 (bending plus the
    Timoshenko shear term), for the control run's own comparison.

        bending  delta = force * (length - x1)**3 / (3 E I)
        shear    delta = force * (length - x1) / (k G A),  k = 5/6

    Returns mm.
    """
    second_moment = width * height ** 3 / 12.0
    bending = force * (length - x1) ** 3 / (3.0 * youngs_modulus * second_moment)
    shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio))
    area = width * height
    shear = force * (length - x1) / (
        TIMOSHENKO_SHEAR_COEFF_RECTANGLE * area * shear_modulus
    )
    return bending + shear


def slab_station_kinematics(
    parsed: dict[str, Any],
    x1: float,
    half_width: float,
    yc: float,
    zc: float,
) -> dict[str, float]:
    """
    Station-based kinematics at x1, averaged over the slab of mesh nodes
    |x - x1| <= half_width, following the D11 benchmark's reference
    implementation (reproduced exactly from the measurement scripts used in
    Phase 1b/1c of this benchmark's design).

    Sign convention: the load is along -y, so a raw mean u_y is negative;
    every quantity returned here is sign-flipped so that POSITIVE means
    "in the direction the tip actually moves" - the same convention
    measure_face_deflection's callers already use via abs(), made explicit
    here because this function returns a signed rotation as well as a
    displacement.

        w(x1)     = -mean(u_y) over the slab
        theta(x1) = -a1, where u_x = a0 + a1*(y - yc) + a2*(z - zc) is a
                    least-squares fit over the slab (plane-section bending
                    rotation; theta grows toward the tip for a tip-loaded
                    cantilever deflecting in -y)

    Raises:
        PipelineError: fewer than 4 nodes fall in the slab (the plane fit is
            under-determined).
    """
    x = parsed["coordinates"][:, 0]
    y = parsed["coordinates"][:, 1]
    z = parsed["coordinates"][:, 2]
    ux = parsed["displacement"][:, 0]
    uy = parsed["displacement"][:, 1]

    mask = np.abs(x - x1) <= half_width
    n = int(np.count_nonzero(mask))
    if n < 4:
        raise PipelineError(
            f"Only {n} mesh nodes fall in the slab |x-{x1:.6g}|<={half_width:.6g}; "
            f"at least 4 are needed for the plane-section fit. Use a wider slab "
            f"or a finer mesh."
        )

    xs, ys, zs = x[mask], y[mask], z[mask]
    uxs, uys = ux[mask], uy[mask]

    w = -float(np.mean(uys))

    design = np.column_stack([np.ones(n), ys - yc, zs - zc])
    coeffs, *_ = np.linalg.lstsq(design, uxs, rcond=None)
    _, a1, _ = coeffs
    theta = -(-a1)

    return {"w": w, "theta": theta, "n_nodes": n}


def station_plastic_increment(
    parsed: dict[str, Any],
    load_face_node_ids: list[int],
    x1: float,
    half_width: float,
    yc: float,
    zc: float,
    direction: int = 1,
) -> tuple[float, float]:
    """
    FE measurement of the tip deflection beyond station x1:

        D_FE(x1) = delta_tip - w(x1) - theta(x1) * (length - x1)

    where delta_tip is the loaded face's own mean displacement (the same
    quantity measure_face_deflection reads elsewhere, but computed directly
    here with the sign convention slab_station_kinematics uses, so the two
    stay consistent) and w(x1), theta(x1) come from slab_station_kinematics.
    `length` is read as the maximum x-coordinate over the model (the tip).

    Returns:
        (D_FE(x1) in mm, delta_tip in mm).
    """
    node_ids = parsed["node_ids"]
    lookup = {int(nid): i for i, nid in enumerate(node_ids)}
    indices = [lookup[int(n)] for n in load_face_node_ids if int(n) in lookup]
    delta_tip = -float(np.mean(parsed["displacement"][indices, direction]))

    kin = slab_station_kinematics(parsed, x1, half_width, yc, zc)
    length = float(np.max(parsed["coordinates"][:, 0]))
    d_fe = delta_tip - kin["w"] - kin["theta"] * (length - x1)
    return d_fe, delta_tip


def _load_control_run_results(
    project_dir: Path, control_run_name: str
) -> dict[str, Any] | None:
    """
    Read a sibling run's own saved parsed_results.npz, for the cross-run
    comparison a plastic run's increment needs against its elastic control.

    This is the first cross-run read in this module - every other validator
    here takes a single run's in-memory `parsed` dict only (confirmed by
    inspection: none of validate_nafems_le10, validate_cantilever_udl,
    validate_cantilever, validate_cantilever_large_deflection or
    validate_bar_bilinear_plastic reads another run's files). It is kept to
    the smallest possible mechanism: read-only, by run name within the same
    project, returning None (never raising) if anything about the control
    run is missing or unreadable, so the caller can report INCONCLUSIVE
    rather than crash.

    Returns:
        The control run's parsed results dict (same shape as
        frd_parser.parse_frd's return value, restricted to array entries -
        see frd_parser.save_results), or None if project_dir/control_run_name
        is not given or the file does not exist or fails to load, or the marker of a
        run not completed stands in the control run (run_layout.solve_failed_file: no
        solve of it has completed since its last start, so a file left there is not
        its result), or (G8.2.2.c) the control run has a load history
        (solving.analysis_options.run_has_history: its saved file holds one final state
        with no time, so it is never read as the control).
    """
    if project_dir is None or not control_run_name:
        return None
    from solving import analysis_options
    control_dir = run_layout.run_root(project_dir, control_run_name)
    if analysis_options.run_has_history(control_dir):
        return None
    control_results = run_layout.results_dir(control_dir)
    if run_layout.solve_failed_file(control_results).is_file():
        return None
    npz_path = run_layout.parsed_results_file(control_results)
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path) as data:
            return {k: data[k] for k in data.files}
    except Exception:
        return None


def _load_control_run_element_size(
    project_dir: Path, control_run_name: str
) -> float | None:
    """Element size the control run was actually built with, or None if
    unreadable (mirrors run.py's own mesh_run_state.load_state read)."""
    if project_dir is None or not control_run_name:
        return None
    try:
        from meshing import mesh_run_state
        control_run_dir = run_layout.run_root(project_dir, control_run_name)
        state = mesh_run_state.load_built_state(control_run_dir)
        if state is None:
            return None
        return float(state["element_size"])
    except Exception:
        return None


@dataclass
class CantileverPlasticIncrementResult:
    """
    Outcome of comparing a cantilever's plastic increment of tip deflection,
    measured BEYOND a station x1 (excluding the clamp's boundary layer),
    against beam theory (decision D11).

    `passed` reflects Gate A (the elastic control, if this run IS the
    control) or Gate B (the plastic increment, if this run is a plastic
    case) alone - never both at once, since a single run is either the
    control or a plastic case, not both. `state` is "pass", "fail" or
    "inconclusive"; INCONCLUSIVE never counts as passed.

    The comparison is against the POINT reference (beam theory evaluated
    exactly at x1), which itself carries a small, measured slab-averaging
    bias at the pinned 1x slab half-width - see
    validate_cantilever_plastic_increment's own docstring for the measured
    values and why the slab width is pinned rather than widened.
    """

    case: str
    role: str
    state: str
    passed: bool
    tolerance: float
    reason: str = ""

    station: float = 0.0
    slab_half_width: float = 0.0
    mesh_element_size: float | None = None
    slab_width_matches_mesh: bool | None = None

    control_force: float | None = None
    control_d_fe: float | None = None
    control_d_elastic_with_shear: float | None = None
    control_relative_error: float | None = None

    plastic_force: float | None = None
    fe_increment: float | None = None
    beam_increment: float | None = None
    increment_relative_error: float | None = None

    whole_tip_fe_increment: float | None = None
    whole_tip_beam_increment: float | None = None
    whole_tip_relative_error: float | None = None

    control_tip_deflection: float | None = None
    control_tip_vs_timoshenko_error: float | None = None
    max_peeq: float | None = None
    top_bottom_peeq_ratio: float | None = None
    max_mises: float | None = None
    mesh_element_size_mm: float | None = None

    def report(self) -> str:
        if self.state == "inconclusive":
            return "\n".join([
                "CANTILEVER PLASTIC INCREMENT VALIDATION",
                "=" * 60,
                f"Case               : {self.case}",
                f"Role               : {self.role}",
                "",
                f"Result             : INCONCLUSIVE",
                f"Reason             : {self.reason}",
            ]) + "\n"

        status = "PASS" if self.passed else "FAIL"
        lines = [
            "CANTILEVER PLASTIC INCREMENT VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Role               : {self.role}",
            f"Station x1         : {self.station:.6g} mm   "
            f"(slab half-width {self.slab_half_width:.6g} mm)",
        ]
        if self.mesh_element_size is not None:
            lines.append(
                f"Mesh element size  : {self.mesh_element_size:.6g} mm   "
                f"(slab half-width matches: {self.slab_width_matches_mesh})"
            )
        lines.append(
            "Slab half-width is pinned to the mesh element size (1x); the "
            "point reference it is compared against carries a measured "
            "slab-averaging bias of about 0.14 to 0.87 percent of the "
            "increment at this width (larger at 2x - see the docstring)."
        )
        lines.append("")

        if self.role == "control":
            lines += [
                f"Control force      : {self.control_force:.6g} N",
                f"D_FE(x1)           : {self.control_d_fe:.6g} mm   vs   "
                f"beam+shear {self.control_d_elastic_with_shear:.6g} mm   "
                f"(error {self.control_relative_error:+.3%})",
                "",
                f"Tolerance (Gate A) : {self.tolerance:.2%} (PROVISIONAL)",
                f"Result             : {status}",
            ]
        else:
            lines += [
                f"Plastic force      : {self.plastic_force:.6g} N",
                f"FE increment beyond x1   : {self.fe_increment:.6g} mm",
                f"Beam-theory increment    : {self.beam_increment:.6g} mm",
                f"Relative error           : {self.increment_relative_error:+.3%}",
                "",
                f"Tolerance (Gate B) : {self.tolerance:.2%} (PROVISIONAL)",
                f"Result             : {status}",
            ]

        lines += [
            "",
            "Reported, not gated:",
        ]
        if self.whole_tip_relative_error is not None:
            lines.append(
                f"  Whole-tip plastic increment error (vs beam theory) : "
                f"{self.whole_tip_relative_error:+.3%}   (expected strongly "
                f"negative - the clamp's boundary layer is excluded from the "
                f"gated quantity, not from this one)"
            )
        if self.control_tip_vs_timoshenko_error is not None:
            lines.append(
                f"  Control tip deflection vs Timoshenko                : "
                f"{self.control_tip_deflection:.6g} mm "
                f"(error {self.control_tip_vs_timoshenko_error:+.3%})"
            )
        if self.max_peeq is not None:
            lines.append(f"  Maximum nodal PEEQ                                  : {self.max_peeq:.6g}")
        if self.top_bottom_peeq_ratio is not None:
            lines.append(
                f"  Top/bottom PEEQ symmetry ratio (within 30mm of root) : "
                f"{self.top_bottom_peeq_ratio:.4g}"
            )
        if self.max_mises is not None:
            lines.append(
                f"  Maximum nodal von Mises                             : "
                f"{self.max_mises:.6g} MPa (nodal values are extrapolated "
                f"from integration points and may exceed yield for a "
                f"perfectly plastic material - this is not itself a fault)"
            )
        if self.mesh_element_size_mm is not None:
            lines.append(f"  Mesh element size                                   : {self.mesh_element_size_mm:.6g} mm")

        return "\n".join(lines) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json."""
        return {
            "case": self.case,
            "role": self.role,
            "state": self.state,
            "passed": bool(self.passed),
            "tolerance": float(self.tolerance),
            "reason": self.reason,
            "station_mm": float(self.station),
            "slab_half_width_mm": float(self.slab_half_width),
            "mesh_element_size_mm": self.mesh_element_size,
            "slab_width_matches_mesh": self.slab_width_matches_mesh,
            "control_force_n": self.control_force,
            "control_d_fe_mm": self.control_d_fe,
            "control_d_elastic_with_shear_mm": self.control_d_elastic_with_shear,
            "control_relative_error": self.control_relative_error,
            "plastic_force_n": self.plastic_force,
            "fe_increment_mm": self.fe_increment,
            "beam_increment_mm": self.beam_increment,
            "increment_relative_error": self.increment_relative_error,
            "whole_tip_fe_increment_mm": self.whole_tip_fe_increment,
            "whole_tip_beam_increment_mm": self.whole_tip_beam_increment,
            "whole_tip_relative_error": self.whole_tip_relative_error,
            "control_tip_deflection_mm": self.control_tip_deflection,
            "control_tip_vs_timoshenko_error": self.control_tip_vs_timoshenko_error,
            "max_peeq": self.max_peeq,
            "top_bottom_peeq_ratio": self.top_bottom_peeq_ratio,
            "max_mises_mpa": self.max_mises,
        }


def validate_cantilever_plastic_increment(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float | None = None,
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> CantileverPlasticIncrementResult:
    """
    Validate a cantilever perfect-plasticity run (decision D11) against beam
    theory, gated on the plastic increment of tip deflection BEYOND a
    station x1 - never on the whole-tip increment, which the clamp's own
    boundary layer (about one element wide) pulls 17 to 43 percent below
    beam theory on every mesh tried.

    SLAB-AVERAGING BIAS (measured during this benchmark's own design, before
    any committed code - see the D11 task's step0b measurements)
    Averaging a curved field (w, theta) over a slab of half-width s, rather
    than reading it at the exact point x1, is itself a biased estimator: the
    measured rotation theta is multiplied by (L - x1) in D_FE, so any bias in
    the slab-averaged theta is amplified by that lever arm. This is why the
    "point reference" (beam theory evaluated at the exact station) and a
    "like-for-like reference" (beam theory passed through the SAME slab
    averaging the FE measurement uses) do not coincide. Measured bias
    (like-for-like minus point reference), at the slab half-width this
    benchmark actually uses (1x the mesh element size), x1=20mm: about 0.14
    to 0.17 percent of the increment on the 4.0mm mesh, 0.76 to 0.87 percent
    on 3.5mm, 0.35 to 0.40 percent on 2.5mm. At 2x the element size the bias
    was measured larger on every mesh tried (by a factor that varied between
    about 2 and 9 across these unstructured meshes - NOT a clean s-squared
    scaling in practice, even though that is the bias's continuum-limit
    origin), which is why the slab half-width is PINNED to the mesh element
    size (1x) rather than left free or widened for a smoother average: a
    wider slab does not reduce this bias here, it measurably increases it.

    Args:
        parsed: Output of frd_parser.parse_frd for THIS run.
        node_sets: Mapping of tag name to node ids; must carry
            analytical_spec["target"] (the loaded/measured face).
        analytical_spec: Dictionary with "target" (the tip face), "length",
            "width", "height" (mm, section b x h), "station" (x1, mm),
            "slab_half_width" (mm), "role" ("control" or "plastic"), and
            "control_run" (the control run's folder name within this same
            project - required when role is "plastic").
        material: This run's own loaded material; E, nu and yield are read
            from it (never from analytical_spec).
        tolerance: Overrides the role default
            (cfg.VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL for the
            control, cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL for
            a plastic case) if given.
        project_dir: This run's project directory, needed to locate the
            control run's own saved results for a plastic-role run.
        run_dir: This run's own run directory, needed to read its actual
            built mesh element size for the slab-width consistency check.

    Returns:
        A CantileverPlasticIncrementResult. state is "inconclusive" (never
        "pass") when the control run's results are missing, the control and
        this run differ in mesh (element size) or material, the slab
        half-width does not match the mesh's actual element size and that
        element size is readable, OR when analytical_spec["nlgeom"] is True
        (D12, 2026-10-05): this validator's beam-theory reference is
        linear-geometry, so it is not a fair comparison for a run solved
        with large deflection on - the nlgeom shift of the increment beyond
        x1 was measured (N1/N2) at about -3.22/-3.27 micrometres (104N) and
        -5.70/-5.79 (112N) on the 3.5/2.5mm meshes, roughly 1.5 to 2.7
        percent of the increment; nlgeom cantilever runs stay report-only.
    """
    role = str(analytical_spec.get("role", "")).lower()
    if role not in ("control", "plastic"):
        raise PipelineError(
            "Validation case 'cantilever_plastic_increment' needs "
            "analytical_spec['role'] to be 'control' or 'plastic'."
        )
    if not material_loader.has_plasticity(material):
        raise PipelineError(
            "Validation case 'cantilever_plastic_increment' needs a material "
            "with a plasticity curve."
        )
    if analytical_spec.get("nlgeom"):
        return CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role,
            state="inconclusive", passed=False, tolerance=float("nan"),
            reason=(
                "This run has large deflection (nlgeom) switched on. "
                "cantilever_plastic_increment's reference (beam theory, "
                "linear geometry) is not a fair comparison here - the nlgeom "
                "shift of the increment beyond x1 was measured at about "
                "1.5 to 2.7 percent of the increment (N1/N2). This run's "
                "result is report-only; see validate_bar_plastic_finite_"
                "strain for the gated nlgeom+plasticity comparison (bar "
                "benchmark only, no cantilever equivalent in v1 - D12.3)."
            ),
        )

    target = str(analytical_spec["target"]).upper()
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    x1 = float(analytical_spec["station"])
    slab_half_width = float(analytical_spec["slab_half_width"])
    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        raise PipelineError(
            "Validation case 'cantilever_plastic_increment' needs a positive "
            "length, width and height."
        )

    youngs_modulus = float(material["youngs_modulus"])
    poissons_ratio = float(material["poissons_ratio"])
    yield_strength = float(material["yield_strength"])
    yc, zc = height / 2.0, width / 2.0

    # the slab half-width should equal the mesh's own element size; checked
    # when that size is readable, never assumed.
    this_element_size = None
    if run_dir is not None:
        try:
            from meshing import mesh_run_state
            state = mesh_run_state.load_built_state(Path(run_dir))
            if state is not None:
                this_element_size = float(state["element_size"])
        except Exception:
            this_element_size = None
    slab_matches_mesh = None
    if this_element_size is not None:
        slab_matches_mesh = math.isclose(
            slab_half_width, this_element_size, rel_tol=1e-6, abs_tol=1e-9
        )
        if not slab_matches_mesh:
            return CantileverPlasticIncrementResult(
                case="cantilever_plastic_increment", role=role,
                state="inconclusive", passed=False, tolerance=float("nan"),
                reason=(
                    f"The slab half-width ({slab_half_width:.6g} mm) does not "
                    f"match this run's actual built mesh element size "
                    f"({this_element_size:.6g} mm). A result here would "
                    f"compare apples to oranges with the benchmark's own "
                    f"design (slab half-width = mesh element size); fix the "
                    f"mismatch rather than trust a PASS."
                ),
                station=x1, slab_half_width=slab_half_width,
                mesh_element_size=this_element_size,
                slab_width_matches_mesh=slab_matches_mesh,
            )

    load_face_ids = node_sets[target]
    d_fe, delta_tip = station_plastic_increment(
        parsed, load_face_ids, x1, slab_half_width, yc, zc, direction=1
    )

    # reported-only quantities common to both roles
    peeq = parsed.get("peeq")
    max_peeq = float(np.max(peeq)) if peeq is not None and np.size(peeq) > 0 else None
    mises = parsed.get("mises")
    max_mises = float(np.max(mises)) if mises is not None and np.size(mises) > 0 else None

    top_bottom_ratio = None
    if peeq is not None and np.size(peeq) > 0:
        coords = parsed.get("coordinates")
        if coords is not None:
            near_root = coords[:, 0] <= 30.0
            top_mask = near_root & (coords[:, 1] >= yc)
            bottom_mask = near_root & (coords[:, 1] < yc)
            top_peeq = np.asarray(peeq)[top_mask]
            bottom_peeq = np.asarray(peeq)[bottom_mask]
            if top_peeq.size and bottom_peeq.size:
                top_max, bottom_max = float(np.max(top_peeq)), float(np.max(bottom_peeq))
                if bottom_max > 0.0:
                    top_bottom_ratio = top_max / bottom_max

    if role == "control":
        # the control force is read from this run's own LOADS, not hard-coded
        # (see run.py's dispatch, which resolves analytical_spec
        # ["control_force_n"] from the run's own LOADS before calling here).
        # Magnitude only: the beam-theory functions below assume a force
        # magnitude, matching D_FE's own sign convention (positive = the
        # direction the tip actually moves), not the raw signed LOADS vector
        # component (which is negative here, since the load is along -y).
        force = abs(float(analytical_spec["control_force_n"]))

        d_elastic_with_shear = cantilever_elastic_deflection_beyond_station(
            x1, force, length, width, height, youngs_modulus, poissons_ratio
        )
        relative_error = (d_fe - d_elastic_with_shear) / d_elastic_with_shear
        if tolerance is None:
            tolerance = float(analytical_spec.get(
                "tolerance", cfg.VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL
            ))
        passed = abs(relative_error) <= tolerance

        tip_timoshenko = cantilever_elastic_deflection_beyond_station(
            0.0, force, length, width, height, youngs_modulus, poissons_ratio
        )
        tip_error = (delta_tip - tip_timoshenko) / tip_timoshenko

        result = CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role, state="pass" if passed else "fail",
            passed=passed, tolerance=tolerance,
            station=x1, slab_half_width=slab_half_width,
            mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
            control_force=force, control_d_fe=d_fe,
            control_d_elastic_with_shear=d_elastic_with_shear,
            control_relative_error=relative_error,
            control_tip_deflection=delta_tip,
            control_tip_vs_timoshenko_error=tip_error,
            max_peeq=max_peeq, top_bottom_peeq_ratio=top_bottom_ratio,
            max_mises=max_mises, mesh_element_size_mm=this_element_size,
        )
        log.info(
            "Validation: cantilever plastic increment (control), D_FE(x1)=%.6g mm vs "
            "beam+shear %.6g mm (%+.3f%%), tolerance %.2f%% -> %s",
            d_fe, d_elastic_with_shear, relative_error * 100.0, tolerance * 100.0,
            "PASS" if passed else "FAIL",
        )
        return result

    # role == "plastic"
    control_run_name = analytical_spec.get("control_run")
    if not control_run_name:
        raise PipelineError(
            "Validation case 'cantilever_plastic_increment' with role='plastic' "
            "needs analytical_spec['control_run'] naming the control run folder."
        )
    # G8.2.2.c: a control run with a load history (the pre-solve check
    # VALIDATION_CONTROL_RUN_HAS_HISTORY refuses it before the solve; this is the
    # defence): INCONCLUSIVE with the same one line, nothing of the control read.
    from solving import analysis_options
    history = analysis_options.sibling_history_line(
        project_dir, "cantilever_plastic_increment", "control_run", control_run_name)
    if history is not None:
        return CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role,
            state="inconclusive", passed=False, tolerance=float("nan"),
            reason=history,
            station=x1, slab_half_width=slab_half_width,
            mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
        )
    control_parsed = _load_control_run_results(project_dir, control_run_name)
    if control_parsed is None:
        return CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role,
            state="inconclusive", passed=False, tolerance=float("nan"),
            reason=(
                f"The control run '{control_run_name}' has no readable saved "
                f"results (results/raw/parsed_results.npz missing or unreadable). "
                f"Solve the control run first."
            ),
            station=x1, slab_half_width=slab_half_width,
            mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
        )

    control_element_size = _load_control_run_element_size(project_dir, control_run_name)
    if (this_element_size is not None and control_element_size is not None
            and not math.isclose(this_element_size, control_element_size,
                                  rel_tol=1e-6, abs_tol=1e-9)):
        return CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role,
            state="inconclusive", passed=False, tolerance=float("nan"),
            reason=(
                f"This run's mesh element size ({this_element_size:.6g} mm) "
                f"differs from the control run's ({control_element_size:.6g} "
                f"mm). The increment compares this run against "
                f"(force ratio) * the control's own D_FE(x1); a different "
                f"mesh makes that comparison meaningless."
            ),
            station=x1, slab_half_width=slab_half_width,
            mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
        )

    control_force = float(analytical_spec["control_force_n"])
    plastic_force = float(analytical_spec["plastic_force_n"])
    if (plastic_force > 0) != (control_force > 0):
        return CantileverPlasticIncrementResult(
            case="cantilever_plastic_increment", role=role,
            state="inconclusive", passed=False, tolerance=float("nan"),
            reason=(
                f"The plastic run's force ({plastic_force:.6g} N) and the "
                f"control's force ({control_force:.6g} N) do not share a "
                f"sign - the scaled-control comparison assumes the same load "
                f"direction."
            ),
            station=x1, slab_half_width=slab_half_width,
            mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
        )

    control_load_face_ids = node_sets[target]
    d_fe_control, delta_tip_control = station_plastic_increment(
        control_parsed, control_load_face_ids, x1, slab_half_width, yc, zc, direction=1
    )
    # The scaling ratio (plastic_force / control_force) is positive for any
    # two same-signed forces (confirmed above), so it is correct whether
    # computed from signed or magnitude values; the beam-theory functions
    # below assume a force MAGNITUDE (matching D_FE's own sign convention),
    # so plastic_force is converted to abs() only where passed into them.
    plastic_force_magnitude = abs(plastic_force)
    fe_increment = d_fe - (plastic_force / control_force) * d_fe_control
    beam_increment = cantilever_plastic_increment_beyond_station(
        x1, plastic_force_magnitude, length, width, height, youngs_modulus, yield_strength
    )
    relative_error = fe_increment / beam_increment if beam_increment else float("nan")
    if tolerance is None:
        tolerance = float(analytical_spec.get(
            "tolerance", cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL
        ))
    passed = abs(relative_error - 1.0) <= tolerance if beam_increment else False
    # relative_error above is fe_increment / beam_increment; the pass/fail
    # test is on (fe_increment - beam_increment)/beam_increment, equivalent
    # to relative_error - 1.
    relative_error_vs_beam = relative_error - 1.0 if beam_increment else float("nan")

    whole_tip_fe = delta_tip - (plastic_force / control_force) * delta_tip_control
    whole_tip_beam = cantilever_plastic_increment_beyond_station(
        0.0, plastic_force_magnitude, length, width, height, youngs_modulus, yield_strength
    )
    whole_tip_error = whole_tip_fe / whole_tip_beam - 1.0 if whole_tip_beam else None

    result = CantileverPlasticIncrementResult(
        case="cantilever_plastic_increment", role=role,
        state="pass" if passed else "fail", passed=passed, tolerance=tolerance,
        station=x1, slab_half_width=slab_half_width,
        mesh_element_size=this_element_size, slab_width_matches_mesh=slab_matches_mesh,
        plastic_force=plastic_force, fe_increment=fe_increment,
        beam_increment=beam_increment, increment_relative_error=relative_error_vs_beam,
        whole_tip_fe_increment=whole_tip_fe, whole_tip_beam_increment=whole_tip_beam,
        whole_tip_relative_error=whole_tip_error,
        max_peeq=max_peeq, top_bottom_peeq_ratio=top_bottom_ratio,
        max_mises=max_mises, mesh_element_size_mm=this_element_size,
    )
    log.info(
        "Validation: cantilever plastic increment (plastic, F=%.6g N), FE_inc=%.6g mm "
        "vs beam_inc=%.6g mm (%+.3f%%), tolerance %.2f%% -> %s",
        plastic_force, fe_increment, beam_increment, relative_error_vs_beam * 100.0,
        tolerance * 100.0, "PASS" if passed else "FAIL",
    )
    return result


# --------------------------------------------------------------------------- #
# Finite-strain bar: plasticity together with geometric nonlinearity (D12)
# --------------------------------------------------------------------------- #
#
# H1 is a closed form of the HENCKY finite-strain law for a uniform uniaxial
# bar (true stress, logarithmic strain, isotropic hardening, incompressible
# plastic flow with elastic volume change only):
#
#     ln(lambda)           = sigma/E + ep              (axial log strain)
#     lateral log strain   = -nu*sigma/E - ep/2         (transverse log strain)
#     sigma                = table(ep)                  (the material's own
#                                                         true-stress/log-
#                                                         plastic-strain curve)
#     F                    = sigma * A_current
#     A_current            = A0 * exp(2 * lateral log strain)
#
# Given a force F, this is solved for sigma (hence ep, lambda) by a fixed-
# point iteration sigma <- F / A_current(sigma), which converges quickly
# because A_current varies slowly with sigma at the strains this benchmark
# uses (confirmed to 1e-12 relative residual within a few iterations during
# this task's own re-derivation - see the acceptance report).
#
# CalculiX's own finite-strain plasticity formulation does NOT exactly follow
# H1: N1/N2 measured a stable (increment-converged, not noise) stress
# deviation of about +0.16/+0.72/+1.37 percent at e=0.02/0.10/0.20 (single
# element). This is a real, measured model difference - not a bug in H1 or
# in CalculiX - and the strain-deviation gate below (identity v) is
# deliberately loose enough to pass it, while still catching a gross error.

def hencky_h1_strain_for_force(
    force: float, length: float, width: float, height: float,
    youngs_modulus: float, poissons_ratio: float,
    hardening_curve: list[dict[str, Any]] | None,
    max_iterations: int = 200, tol: float = 1e-14,
) -> dict[str, float]:
    """
    Solve H1 (the closed-form Hencky finite-strain law) for the engineering
    strain reached under a given applied force, by fixed-point iteration on
    the true stress sigma.

    Args:
        force: Applied force magnitude, N.
        length, width, height: Undeformed bar dimensions, mm (length along
            the load axis; width, height the cross-section).
        youngs_modulus, poissons_ratio: From the run's own material.
        hardening_curve: The material's plasticity hardening curve (list of
            {"plastic_strain", "true_stress"} points), or None/empty for the
            ELASTIC form (ep fixed at 0.0 throughout - used for an unyielded
            control run, where there is no plastic strain to invert a table
            for).

    Returns:
        Dict with sigma (true stress, MPa), ep (equivalent plastic strain),
        lam (axial stretch, 1+e), e (engineering strain, lam - 1),
        area_ratio (A_current / A0).

    Raises:
        PipelineError: if the applied force is at or above what the material
            can carry (sigma would run off the end of the curve) or the
            fixed-point iteration fails to converge.
    """
    area0 = width * height
    if area0 <= 0.0:
        raise PipelineError("hencky_h1_strain_for_force needs a positive cross-section.")
    if force <= 0.0:
        raise PipelineError("hencky_h1_strain_for_force needs a positive force magnitude.")

    def table_ep_at_stress(sigma: float) -> float:
        if not hardening_curve:
            return 0.0
        return plastic_strain_at_stress(hardening_curve, sigma)

    sigma = force / area0  # nominal stress, a reasonable starting guess
    for _ in range(max_iterations):
        ep = table_ep_at_stress(sigma)
        lateral_log_strain = -poissons_ratio * sigma / youngs_modulus - ep / 2.0
        area_current = area0 * math.exp(2.0 * lateral_log_strain)
        sigma_next = force / area_current
        if abs(sigma_next - sigma) <= tol * max(1.0, abs(sigma)):
            sigma = sigma_next
            break
        sigma = sigma_next
    else:
        raise PipelineError(
            f"H1's fixed-point iteration for sigma did not converge within "
            f"{max_iterations} iterations at force={force:.6g} N."
        )

    ep = table_ep_at_stress(sigma)
    lam = math.exp(sigma / youngs_modulus + ep)
    lateral_log_strain = -poissons_ratio * sigma / youngs_modulus - ep / 2.0
    area_ratio = math.exp(2.0 * lateral_log_strain)
    return {
        "sigma": sigma, "ep": ep, "lam": lam, "e": lam - 1.0,
        "area_ratio": area_ratio,
    }


def bar_section_area_ratio(
    coordinates: np.ndarray, displacement: np.ndarray,
    length: float, width: float, height: float,
    load_axis: int = 0,
) -> float:
    """
    Current/undeformed cross-section area ratio from the extreme displaced
    node coordinates of the bar's lateral faces (the N1 step4 method, reused
    exactly): area_ratio = (1 + mean(u_lateral_1)/width) *
    (1 + mean(u_lateral_2)/height), using nodes on the mid-span, outermost
    (lateral_1=+width and lateral_2=+height) faces - this benchmark's own
    geometry spans [0, width] x [0, height] in cross-section, not
    [-width/2, +width/2], matching plasticity_bar's own tag_manifest.json
    (FIXED_END/LOAD_FACE centroids at y=10, z=10 for a 20x20 section).

    Args:
        coordinates: parsed["coordinates"], undeformed nodal positions.
        displacement: parsed["displacement"], same node ordering.
        length, width, height: Undeformed bar dimensions, mm.
        load_axis: 0/1/2 - the bar's long axis (load direction).

    Returns:
        area_ratio, A_current / A0.

    Raises:
        PipelineError: if no nodes are found on either lateral face at
            mid-span (a tolerance band around the span is used, 2.6mm,
            matching the N1 script, scaled to this bar's own element size
            assumption - callers with a markedly different mesh density
            should widen the mask themselves before calling this).
    """
    lateral_axes = [a for a in (0, 1, 2) if a != load_axis]
    a1, a2 = lateral_axes
    mid = length / 2.0
    x = coordinates[:, load_axis]
    near_mid = np.abs(x - mid) < max(2.6, 0.05 * length)

    face1_mask = near_mid & (np.abs(coordinates[:, a1] - width) < 1e-6)
    face2_mask = near_mid & (np.abs(coordinates[:, a2] - height) < 1e-6)
    if not np.any(face1_mask) or not np.any(face2_mask):
        raise PipelineError(
            "bar_section_area_ratio found no mid-span nodes on one or both "
            "lateral faces - check load_axis and the bar's cross-section "
            "dimensions against this run's actual geometry."
        )
    u1_mean = float(np.mean(displacement[face1_mask, a1]))
    u2_mean = float(np.mean(displacement[face2_mask, a2]))
    return (1.0 + u1_mean / width) * (1.0 + u2_mean / height)


@dataclass
class BarFiniteStrainValidationResult:
    """
    Outcome of validating a finite-strain plastic bar run (nlgeom AND
    plasticity both on, D12) against the five identities/deviation described
    in validate_bar_plastic_finite_strain's own docstring.

    `passed` is True only when EVERY gated identity (i, ii except for the
    elastic control, iii, iv, v) is within its tolerance. state is "pass",
    "fail" or "inconclusive" (never "pass" unless both nlgeom and plasticity
    are on and the run actually solved)."""

    case: str
    state: str
    passed: bool
    reason: str = ""
    regime: str = ""

    applied_force: float = 0.0
    force_identity_rel: float | None = None
    force_identity_tol: float = 0.0

    mean_s11: float | None = None
    mean_peeq: float | None = None
    table_sigma_at_mean_peeq: float | None = None
    table_identity_rel: float | None = None
    table_identity_tol: float = 0.0

    area_ratio: float | None = None
    j_kinematic: float | None = None
    j_elastic_check: float | None = None
    volume_identity_rel: float | None = None
    volume_identity_tol: float = 0.0

    s11_spread_rel: float | None = None
    peeq_spread_rel: float | None = None
    uniformity_tol: float = 0.0

    e_fe: float | None = None
    e_h1: float | None = None
    strain_deviation_rel: float | None = None
    strain_deviation_tol: float = 0.0

    # Reported, NOT gated
    increments_used: int | None = None
    used_nl_plastic_schedule: bool | None = None
    plastic_state: str | None = None
    equilibrium_residual_rel: float | None = None
    h1_stress_deviation_pct: float | None = None
    svk_vs_hencky_note: str = (
        "Elastic-only nlgeom follows St. Venant-Kirchhoff (within about "
        "2.3e-4 percent, N1); nlgeom WITH a *PLASTIC card present (even "
        "inactive/unyielded) follows Hencky instead (within about 0.03 "
        "percent, N1) - a model-selection effect of the *PLASTIC card, not "
        "of whether the material actually yields."
    )

    def report(self) -> str:
        if self.state == "inconclusive":
            return "\n".join([
                "FINITE-STRAIN BAR VALIDATION",
                "=" * 60,
                f"Case               : {self.case}",
                "",
                "Result             : INCONCLUSIVE",
                f"Reason             : {self.reason}",
            ]) + "\n"

        status = "PASS" if self.passed else "FAIL"
        lines = [
            "FINITE-STRAIN BAR VALIDATION",
            "=" * 60,
            f"Case               : {self.case}",
            f"Regime             : {self.regime}",
            f"Applied force      : {self.applied_force:.6g} N",
            "",
            "Gated identities:",
            f"  (i)   force vs mean(S11)*A_current : "
            f"{self.force_identity_rel:+.3e}   (tol {self.force_identity_tol:.1e})",
        ]
        if self.table_identity_rel is not None:
            lines.append(
                f"  (ii)  mean S11 vs table(mean PEEQ)  : "
                f"{self.table_identity_rel:+.3e}   (tol {self.table_identity_tol:.1e})"
            )
        else:
            lines.append("  (ii)  mean S11 vs table(mean PEEQ)  : skipped (elastic control)")
        lines += [
            f"  (iii) volume: J vs exp((1-2nu)S11/E) : "
            f"{self.volume_identity_rel:+.3e}   (tol {self.volume_identity_tol:.1e})",
            f"  (iv)  uniformity S11 spread/mean      : "
            f"{self.s11_spread_rel:+.3e}   (tol {self.uniformity_tol:.1e})",
            f"        uniformity PEEQ spread/mean      : "
            f"{(self.peeq_spread_rel if self.peeq_spread_rel is not None else 0.0):+.3e}",
            f"  (v)   strain deviation e_FE/e_H1 - 1 : "
            f"{self.strain_deviation_rel:+.3%}   (tol {self.strain_deviation_tol:.1%})",
            "",
            f"Result             : {status}",
            "",
            "Reported, not gated:",
            f"  Mean S11 / mean PEEQ                : "
            f"{self.mean_s11:.6g} MPa / {self.mean_peeq:.6g}" if self.mean_s11 is not None
            else "  Mean S11 / mean PEEQ                : n/a",
            f"  Area ratio (current/undeformed)      : {self.area_ratio:.6g}"
            if self.area_ratio is not None else "  Area ratio                           : n/a",
            f"  Increments used                      : {self.increments_used}"
            f"   (NL_PLASTIC schedule: {self.used_nl_plastic_schedule})",
            f"  Plastic status                       : {self.plastic_state}",
        ]
        if self.equilibrium_residual_rel is not None:
            lines.append(
                f"  Equilibrium residual (relative)      : "
                f"{self.equilibrium_residual_rel:.3e}"
            )
        if self.h1_stress_deviation_pct is not None:
            lines.append(
                f"  CalculiX vs H1 stress deviation       : "
                f"{self.h1_stress_deviation_pct:+.3f}% at this run's strain"
            )
        lines.append(f"  {self.svk_vs_hencky_note}")
        return "\n".join(lines) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json."""
        return {
            "case": self.case, "state": self.state, "passed": bool(self.passed),
            "reason": self.reason, "regime": self.regime,
            "applied_force_n": float(self.applied_force),
            "force_identity_rel": self.force_identity_rel,
            "force_identity_tol": float(self.force_identity_tol),
            "mean_s11_mpa": self.mean_s11, "mean_peeq": self.mean_peeq,
            "table_sigma_at_mean_peeq_mpa": self.table_sigma_at_mean_peeq,
            "table_identity_rel": self.table_identity_rel,
            "table_identity_tol": float(self.table_identity_tol),
            "area_ratio": self.area_ratio,
            "j_kinematic": self.j_kinematic, "j_elastic_check": self.j_elastic_check,
            "volume_identity_rel": self.volume_identity_rel,
            "volume_identity_tol": float(self.volume_identity_tol),
            "s11_spread_rel": self.s11_spread_rel, "peeq_spread_rel": self.peeq_spread_rel,
            "uniformity_tol": float(self.uniformity_tol),
            "e_fe": self.e_fe, "e_h1": self.e_h1,
            "strain_deviation_rel": self.strain_deviation_rel,
            "strain_deviation_tol": float(self.strain_deviation_tol),
            "increments_used": self.increments_used,
            "used_nl_plastic_schedule": self.used_nl_plastic_schedule,
            "plastic_state": self.plastic_state,
            "equilibrium_residual_rel": self.equilibrium_residual_rel,
            "h1_stress_deviation_pct": self.h1_stress_deviation_pct,
        }


def validate_bar_plastic_finite_strain(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float | None = None,
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> BarFiniteStrainValidationResult:
    """
    Validate a finite-strain plastic bar run (D12: nlgeom AND plasticity both
    on) against five identities, computed from this run's own saved results:

      (i)   force identity: |F_applied - mean(S11) * A_current| / F_applied,
            A_current from the extreme displaced node coordinates of the
            section (bar_section_area_ratio - the N1 step4 method, reused
            exactly).
      (ii)  table identity: |mean S11 - table(mean PEEQ)| / table(mean PEEQ).
            Skipped (not gated, reported as n/a) for an UNYIELDED (elastic
            control) run - there is no meaningful table value below yield.
      (iii) volume identity: |J - exp((1 - 2*nu) * mean S11 / E)| / J,
            J = (1 + e) * area_ratio (e the loaded-face engineering strain).
      (iv)  uniformity: (max - min) of S11, and separately of PEEQ, over the
            body's nodes, relative to their own means. See
            cfg.VALIDATION_FINITE_STRAIN_UNIFORMITY_REL_TOL's own docstring
            for why this tolerance is NOT simply "ten times the observed
            worst value" - the observed worst value was exactly 0.0 in every
            N1/N2 bar run, a genuine finding (uniform uniaxial stress state),
            not an oversight.
      (v)   strain deviation: |e_FE / e_H1 - 1|, e_H1 from H1
            (hencky_h1_strain_for_force) solved for the APPLIED FORCE using
            E, nu and the hardening curve read from THIS RUN's own material
            and A0/L0 from analytical_spec's geometry - NEVER from the
            VALIDATION block's own numbers, which would make this a
            circular check of whatever was typed there rather than an
            independent one.

    An UNYIELDED (elastic) control run is checked on (i), (iii), (iv) and (v)
    only - (ii) is skipped (no table value exists below yield) - with H1
    reduced to its ELASTIC form (hardening_curve=None: ep fixed at 0.0,
    lambda = exp(sigma/E) exactly, the classical finite-strain uniaxial
    elastic law).

    Reported, NOT gated: mean S11, mean PEEQ, area ratio, the number of
    increments actually used and whether they came from the NL_PLASTIC
    schedule (read from this run's own results/solve_report.json and
    run_config.py - never assumed), plastic status (from the run's own
    plasticity report), the equilibrium residual (from this run's own
    equilibrium.txt/equilibrium check, if available), the stress deviation
    of this run's own mean S11 from H1's sigma at the same force (the known,
    measured CalculiX-vs-Hencky model difference - see
    cfg.VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL's docstring), and a
    one-line statement of the St. Venant-Kirchhoff-vs-Hencky elastic-law
    difference (see BarFiniteStrainValidationResult.svk_vs_hencky_note).

    Args:
        parsed: Output of frd_parser.parse_frd for THIS run.
        node_sets: Mapping of tag name to node ids; must carry
            analytical_spec["target"] (the loaded/measured face) and a body
            set (analytical_spec.get("body_target", "BODY")).
        analytical_spec: Dictionary with "target" (loaded face), "direction"
            (0/1/2, the bar's load/length axis), "force" (N, the applied
            load magnitude - used only as a fallback if this run's own LOADS
            cannot be resummed by the caller; run.py always resolves and
            injects the true value), "length", "width", "height" (mm), and
            "nlgeom"/"plasticity" (bool, injected by run.py from this run's
            own ANALYSIS - never read from a hand-written VALIDATION block).
        material: This run's own loaded material; E, nu, and the hardening
            curve are read from it (never from analytical_spec).
        tolerance: Unused directly (this validator has five independent
            tolerances, each read from core/pipeline_config.py - a single
            override tolerance would not say which one it replaces).

    Returns:
        A BarFiniteStrainValidationResult. state is "inconclusive" (never
        "pass"/"fail") unless BOTH analytical_spec["nlgeom"] and
        analytical_spec["plasticity"] are True.

    Raises:
        PipelineError: for a material with no plasticity curve, non-positive
            dimensions, or a force the material's curve cannot carry at all
            (H1 has no equilibrium).
    """
    if not (analytical_spec.get("nlgeom") and analytical_spec.get("plasticity")):
        return BarFiniteStrainValidationResult(
            case="bar_plastic_finite_strain", state="inconclusive", passed=False,
            reason=(
                "This validation case applies only to a run with BOTH "
                "large deflection (nlgeom) and plasticity switched on. Add "
                'ANALYSIS = {"plasticity": True, "nlgeom": True} to this '
                "run's configuration, or choose a different validation case."
            ),
        )
    if not material_loader.has_plasticity(material):
        raise PipelineError(
            "Validation case 'bar_plastic_finite_strain' needs a material "
            "with a plasticity curve."
        )

    direction = int(analytical_spec["direction"])
    target = str(analytical_spec["target"]).upper()
    body_target = str(analytical_spec.get("body_target", "BODY")).upper()
    length = float(analytical_spec["length"])
    width = float(analytical_spec["width"])
    height = float(analytical_spec["height"])
    if length <= 0.0 or width <= 0.0 or height <= 0.0:
        raise PipelineError(
            "Validation case 'bar_plastic_finite_strain' needs a positive "
            "length, width and height."
        )
    area0 = width * height
    youngs_modulus = float(material["youngs_modulus"])
    poissons_ratio = float(material["poissons_ratio"])
    curve = material[material_loader.PLASTICITY_KEY]["hardening_curve"]

    force = abs(float(analytical_spec["force"]))

    # --------------------------------------------------------- FE measurement
    coordinates = np.asarray(parsed["coordinates"], dtype=float)
    displacement = np.asarray(parsed["displacement"], dtype=float)
    node_ids = parsed["node_ids"]
    lookup = {int(nid): i for i, nid in enumerate(node_ids)}

    load_face_ids = node_sets[target]
    face_idx = [lookup[int(n)] for n in load_face_ids if int(n) in lookup]
    if not face_idx:
        raise PipelineError(
            f"None of the requested load-face nodes ('{target}') appear in "
            f"the results."
        )
    mean_ux = float(np.mean(displacement[face_idx, direction]))
    e_fe = mean_ux / length

    area_ratio = bar_section_area_ratio(
        coordinates, displacement, length, width, height, load_axis=direction
    )

    body_ids = node_sets.get(body_target)
    if body_ids:
        body_idx = [lookup[int(n)] for n in body_ids if int(n) in lookup]
    else:
        # run.py only populates node_sets for tags that LOADS/CONSTRAINTS/
        # VALIDATION["target"] actually reference, which never includes the
        # whole-body set by name (it is not a constraint or load target) -
        # fall back to every node in this run's own results, which for a
        # uniaxial bar IS the body (including the loaded and fixed faces,
        # whose S11/PEEQ are no different from the interior for a uniform
        # uniaxial stress state - this is the same field the uniformity
        # identity (iv) is checking).
        body_idx = list(range(len(node_ids)))
    if not body_idx:
        raise PipelineError(
            f"No body nodes found (node_sets['{body_target}'] was empty and "
            f"the results carry no nodes at all) - needed for the "
            f"uniformity and table identities."
        )
    stress = np.asarray(parsed["stress"], dtype=float)
    s11 = stress[body_idx, direction]
    peeq_full = parsed.get("peeq")
    peeq = np.asarray(peeq_full, dtype=float)[body_idx] if peeq_full is not None else None

    mean_s11 = float(np.mean(s11))
    mean_peeq = float(np.mean(peeq)) if peeq is not None else None
    regime = "plastic" if (mean_peeq is not None and mean_peeq > 0.0) else "elastic_control"

    # ------------------------------------------------------------- identities
    area_current = area0 * area_ratio
    force_from_stress_area = mean_s11 * area_current
    force_identity_rel = (force_from_stress_area - force) / force if force else 0.0
    force_tol = cfg.VALIDATION_FINITE_STRAIN_FORCE_REL_TOL
    force_ok = abs(force_identity_rel) <= force_tol

    table_identity_rel = None
    table_tol = cfg.VALIDATION_FINITE_STRAIN_TABLE_REL_TOL
    table_ok = True  # vacuously true when skipped (elastic control)
    table_sigma = None
    if regime == "plastic":
        # plastic_strain_at_stress inverts stress->strain; here the table is
        # read FORWARD (strain->stress), by linear interpolation on the same
        # piecewise points - a small local helper rather than re-using the
        # inverse function under a confusing name.
        table_sigma = _table_stress_at_plastic_strain(curve, mean_peeq)
        table_identity_rel = (mean_s11 - table_sigma) / table_sigma if table_sigma else 0.0
        table_ok = abs(table_identity_rel) <= table_tol

    lam = 1.0 + e_fe
    j_kinematic = lam * area_ratio
    j_elastic_check = math.exp((1.0 - 2.0 * poissons_ratio) * mean_s11 / youngs_modulus)
    volume_identity_rel = (
        (j_kinematic - j_elastic_check) / j_elastic_check if j_elastic_check else 0.0
    )
    volume_tol = cfg.VALIDATION_FINITE_STRAIN_VOLUME_REL_TOL
    volume_ok = abs(volume_identity_rel) <= volume_tol

    s11_mean_abs = abs(mean_s11) if mean_s11 else 1.0
    s11_spread_rel = float(np.max(s11) - np.min(s11)) / s11_mean_abs
    peeq_spread_rel = None
    if peeq is not None and mean_peeq:
        peeq_spread_rel = float(np.max(peeq) - np.min(peeq)) / abs(mean_peeq)
    uniformity_tol = cfg.VALIDATION_FINITE_STRAIN_UNIFORMITY_REL_TOL
    uniformity_ok = (s11_spread_rel <= uniformity_tol) and (
        peeq_spread_rel is None or peeq_spread_rel <= uniformity_tol
    )

    h1 = hencky_h1_strain_for_force(
        force, length, width, height, youngs_modulus, poissons_ratio,
        hardening_curve=curve if regime == "plastic" else None,
    )
    e_h1 = h1["e"]
    strain_deviation_rel = e_fe / e_h1 - 1.0 if e_h1 else 0.0
    strain_tol = (
        cfg.VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL if regime == "plastic"
        else cfg.VALIDATION_FINITE_STRAIN_UNYIELDED_DEVIATION_REL_TOL
    )
    strain_ok = abs(strain_deviation_rel) <= strain_tol

    passed = force_ok and table_ok and volume_ok and uniformity_ok and strain_ok

    # ------------------------------------------------------- reported-only
    increments_used = None
    used_nl_plastic_schedule = None
    if run_dir is not None:
        try:
            solve_report_path = run_layout.solve_report_file(run_layout.results_dir(run_dir))
            if solve_report_path.is_file():
                solve_report = json.loads(solve_report_path.read_text(encoding="utf-8"))
                increments_used = solve_report.get("increments")
                if increments_used is not None:
                    used_nl_plastic_schedule = bool(
                        increments_used == round(
                            cfg.STEP_TIME_PERIOD / cfg.NL_PLASTIC_MAX_INCREMENT
                        )
                    )
        except Exception:  # noqa: BLE001 - reported-only, never load-bearing
            pass

    plastic_state = None
    try:
        plastic_report_path = (
            run_layout.plasticity_report_file(run_layout.results_dir(run_dir)) if run_dir else None
        )
        if plastic_report_path is not None and plastic_report_path.is_file():
            plastic_state = json.loads(
                plastic_report_path.read_text(encoding="utf-8")
            ).get("state")
    except Exception:  # noqa: BLE001 - reported-only
        pass

    equilibrium_residual_rel = None
    try:
        # KNOWN DEFECT (manual D12, an open item of the layout step): this reads the run folder,
        # but equilibrium.txt is written to results/. It stays as it is, so that no validator
        # number changes; tests/test_validation_equilibrium_read.py pins it.
        equilibrium_path = (run_layout.misplaced_equilibrium_file(run_dir) if run_dir else None)
        if equilibrium_path is not None and equilibrium_path.is_file():
            match = re.search(
                r"residual is ([0-9.eE+-]+)%",
                equilibrium_path.read_text(encoding="utf-8"),
            )
            if match:
                equilibrium_residual_rel = float(match.group(1)) / 100.0
    except Exception:  # noqa: BLE001 - reported-only
        pass

    h1_stress_deviation_pct = None
    if h1["sigma"]:
        h1_stress_deviation_pct = (mean_s11 - h1["sigma"]) / h1["sigma"] * 100.0

    result = BarFiniteStrainValidationResult(
        case="bar_plastic_finite_strain", state="pass" if passed else "fail",
        passed=passed, regime=regime,
        applied_force=force,
        force_identity_rel=force_identity_rel, force_identity_tol=force_tol,
        mean_s11=mean_s11, mean_peeq=mean_peeq,
        table_sigma_at_mean_peeq=table_sigma,
        table_identity_rel=table_identity_rel, table_identity_tol=table_tol,
        area_ratio=area_ratio, j_kinematic=j_kinematic, j_elastic_check=j_elastic_check,
        volume_identity_rel=volume_identity_rel, volume_identity_tol=volume_tol,
        s11_spread_rel=s11_spread_rel, peeq_spread_rel=peeq_spread_rel,
        uniformity_tol=uniformity_tol,
        e_fe=e_fe, e_h1=e_h1, strain_deviation_rel=strain_deviation_rel,
        strain_deviation_tol=strain_tol,
        increments_used=increments_used,
        used_nl_plastic_schedule=used_nl_plastic_schedule,
        plastic_state=plastic_state,
        equilibrium_residual_rel=equilibrium_residual_rel,
        h1_stress_deviation_pct=h1_stress_deviation_pct,
    )
    log.info(
        "Validation: bar plastic finite strain (%s), F=%.6g N, e_FE=%.6g vs e_H1=%.6g "
        "(%+.3f%%), identities i/iii/iv/v tol %s -> %s",
        regime, force, e_fe, e_h1, strain_deviation_rel * 100.0,
        [force_tol, volume_tol, uniformity_tol, strain_tol],
        "PASS" if passed else "FAIL",
    )
    return result


def _table_stress_at_plastic_strain(
    curve: list[dict[str, Any]], plastic_strain: float
) -> float:
    """
    Forward lookup of a material's hardening curve: true stress at a given
    equivalent plastic strain, by piecewise-linear interpolation (the
    opposite direction of plastic_strain_at_stress's own inversion).

    Clamped at the curve's own endpoints (constant stress beyond the last
    point, matching CalculiX's own observed behaviour past the end of a
    multilinear curve - see benchmark_plastic's sources.md entry).
    """
    strains = [float(point["plastic_strain"]) for point in curve]
    stresses = [float(point["true_stress"]) for point in curve]
    if plastic_strain <= strains[0]:
        return stresses[0]
    if plastic_strain >= strains[-1]:
        return stresses[-1]
    for index in range(len(curve) - 1):
        lower, upper = strains[index], strains[index + 1]
        if lower <= plastic_strain <= upper:
            if upper == lower:
                return stresses[index]
            fraction = (plastic_strain - lower) / (upper - lower)
            return stresses[index] + fraction * (stresses[index + 1] - stresses[index])
    raise PipelineError("Internal error: the hardening curve could not be read forward.")


# --------------------------------------------------------------------------- #
# SELF-WEIGHT (GRAVITY) VALIDATION CASES (L1.2 Session B)
# --------------------------------------------------------------------------- #
#
# Two cases compare a gravity-only run against a closed form of its own weight.
# Both read EVERYTHING from the run itself (the geometry from the result
# coordinates, rho from the material, g and the direction from GRAVITY): the
# VALIDATION block carries only "case" (and, for the cantilever, "target", the
# tip tag). They assume a prismatic bar of RECTANGULAR section, with the section
# extents measured from the result coordinates; a part that is not a straight
# rectangular bar gets a wrong comparison, not a refusal, and that is a stated
# limit of the cases.
#
#   hanging_bar_self_weight  gravity along the long axis, pointing away from the
#       clamp. Gates: (1) the corrected end reaction against -rho*g*A*L along
#       gravity, sign included; (2) the slab-mean axial stress against
#       rho*g*(distance from the free end), tension positive.
#   cantilever_self_weight   gravity along a coordinate axis perpendicular to the
#       long axis. Gates: the signed mean tip deflection along gravity against
#       Euler-Bernoulli rho*g*A*L^4/(8*E*I). The shear-corrected closed form
#       (cantilever_udl_tip_deflection with pressure = rho*g*h) is reported only.
#
# POST-HOC (owner decision 2026-11-02): the stress criterion "slab means, the
# first slab one section width from the clamp, within 1%" was written AFTER the
# per-node and the one-element readings were measured to fail on the clamp end
# effect. It is not a pre-registered criterion and is never reused to validate
# anything else. A passing check is evidence only about what it checked: the
# corrected reaction uses the same correction as the equilibrium check
# (equilibrium.constrained_reaction), so its PASS is not independent evidence of
# that correction.

SELF_WEIGHT_REFUSAL_PREFIX = ("Self-weight validation refused after the solve "
                              "(checked from the result geometry): ")
_AXIS_NAMES = "xyz"


def _refuse_self_weight(reason: str) -> PipelineError:
    return PipelineError(SELF_WEIGHT_REFUSAL_PREFIX + reason)


@dataclass
class SelfWeightCheck:
    """One gating (or reported-only) quantity of a self-weight validation."""

    quantity: str
    simulated: float
    expected: float
    unit: str
    relative_error: float
    tolerance: float
    gates: bool = True
    note: str = ""

    @property
    def passed(self) -> bool:
        return abs(self.relative_error) <= self.tolerance


@dataclass
class SelfWeightValidationResult:
    """
    Outcome of a self-weight validation (case hanging_bar_self_weight or
    cantilever_self_weight). `status` is "PASS" or "FAIL", explicit and separate
    from the narrative; `passed` is True only when every gating check passed.
    Refusals are not results: they raise PipelineError.
    """

    case: str
    checks: list[SelfWeightCheck]
    geometry: dict[str, Any]
    notes: list[str]
    slabs: list[dict[str, float]]

    @property
    def gating(self) -> list[SelfWeightCheck]:
        return [c for c in self.checks if c.gates]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.gating)

    @property
    def status(self) -> str:
        return "PASS" if self.passed else "FAIL"

    state = property(lambda self: "pass" if self.passed else "fail")

    def _block(self, c: SelfWeightCheck) -> list[str]:
        sign_line = f"{c.relative_error:+.3%}"
        lines = [
            f"Case               : {self.case}",
            f"Quantity           : {c.quantity}",
            f"Simulated          : {c.simulated:.6g} {c.unit}",
            f"Expected           : {c.expected:.6g} {c.unit}   (error {sign_line})",
            f"Tolerance          : {c.tolerance:.1%}",
        ]
        if c.note:
            lines.append(f"Basis              : {c.note}")
        lines.append(f"Result             : {'PASS' if c.passed else 'FAIL'}")
        return lines

    def report(self) -> str:
        # One Case/Quantity/Simulated/Tolerance/Result block per GATING quantity.
        # viewing/report_writer._parse_validation reads the FIRST block only, so
        # a failing block is written first: the report banner can then never show
        # PASS while a gating quantity failed. Reported-only quantities follow
        # as notes, with no Result line.
        gating = sorted(self.gating, key=lambda c: c.passed)   # stable: failures first
        lines = ["ANALYTICAL VALIDATION (self-weight)", "=" * 60]
        for index, check in enumerate(gating):
            if index:
                lines.append("")
            lines += self._block(check)
        lines += ["", f"Overall status     : {self.status} "
                      f"({sum(c.passed for c in gating)} of {len(gating)} gating quantities pass)"]
        reported = [c for c in self.checks if not c.gates]
        for c in reported:
            lines.append(f"Reported only      : {c.quantity}: simulated {c.simulated:.6g} {c.unit} vs "
                         f"{c.expected:.6g} {c.unit} (error {c.relative_error:+.3%}; "
                         f"{'within' if c.passed else 'outside'} {c.tolerance:.1%}; does not gate)")
        geo = self.geometry
        lines += ["", "Geometry read from the result coordinates (rectangular section assumed): "
                      f"long axis {geo['long_axis']}, length {geo['length_mm']:.6g} mm, "
                      f"section {geo['width_mm']:.6g} x {geo['height_mm']:.6g} mm "
                      f"(height along gravity for the cantilever), rho {geo['rho']:.6g} tonne/mm^3, "
                      f"g {geo['g']:.6g} mm/s^2."]
        if self.slabs:
            lines += ["", "Stress slabs, measured from the clamp plane at "
                          f"{geo['clamp_plane_mm']:.6g} mm (tension positive; POST-HOC criterion):",
                      f"  {'from (mm)':>10} {'to (mm)':>9} {'nodes':>6} {'mean S (MPa)':>13} "
                      f"{'expected':>10} {'error':>9}"]
            for s in self.slabs:
                lines.append(f"  {s['from_mm']:>10.5g} {s['to_mm']:>9.5g} {int(s['nodes']):>6d} "
                             f"{s['mean_mpa']:>13.6g} {s['expected_mpa']:>10.6g} {s['error']:>+9.3%}")
        lines += [""] + self.notes
        return "\n".join(lines) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings and booleans for results/validation_report.json.
        'status' is the explicit verdict ("PASS" or "FAIL")."""
        return {
            "case": self.case,
            "status": self.status,
            "state": self.state,
            "passed": bool(self.passed),
            "geometry": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                         for k, v in self.geometry.items()},
            "checks": [{
                "quantity": c.quantity, "simulated": float(c.simulated),
                "expected": float(c.expected), "unit": c.unit,
                "relative_error": float(c.relative_error), "tolerance": float(c.tolerance),
                "gates": bool(c.gates), "within_tolerance": bool(c.passed), "basis": c.note,
            } for c in self.checks],
            "stress_slabs": [{k: float(v) for k, v in s.items()} for s in self.slabs],
            "post_hoc_stress_criterion": bool(self.slabs),
            "notes": list(self.notes),
        }


def _self_weight_geometry(parsed: dict[str, Any], gravity_meta: dict[str, Any]) -> dict[str, Any]:
    """Long axis, gravity axis and extents, from the result coordinates and the gravity
    metadata. Refuses (loudly, labelled as post-solve) what cannot be established."""
    if "coordinates" not in parsed:
        raise _refuse_self_weight("the parsed results carry no node coordinates.")
    coordinates = np.asarray(parsed["coordinates"], dtype=float)
    lows, highs = coordinates.min(axis=0), coordinates.max(axis=0)
    extents = highs - lows
    order = np.argsort(extents)[::-1]
    long_axis = int(order[0])
    if extents[order[0]] <= 0:
        raise _refuse_self_weight("the part has no extent.")
    if (extents[order[0]] - extents[order[1]]) <= cfg.VALIDATION_SELF_WEIGHT_AXIS_AMBIGUITY_REL * extents[order[0]]:
        raise _refuse_self_weight(
            f"the long axis is ambiguous: the two largest extents are "
            f"{extents[order[0]]:.6g} mm and {extents[order[1]]:.6g} mm, within "
            f"{cfg.VALIDATION_SELF_WEIGHT_AXIS_AMBIGUITY_REL:.0%} of each other.")
    try:
        direction = np.asarray(gravity_meta["direction"], dtype=float)
        g = float(gravity_meta["g"])
    except (KeyError, TypeError, ValueError) as exc:
        raise _refuse_self_weight("the gravity metadata carries no direction and g.") from exc
    norm = float(np.linalg.norm(direction))
    if direction.shape != (3,) or not np.isfinite(norm) or norm <= 0 or not np.isfinite(g) or g <= 0:
        raise _refuse_self_weight("the gravity metadata is malformed.")
    direction = direction / norm
    gravity_axis = int(np.argmax(np.abs(direction)))
    if abs(direction[gravity_axis]) < math.cos(math.radians(cfg.VALIDATION_SELF_WEIGHT_ALIGN_DEGREES)):
        raise _refuse_self_weight(
            f"the gravity direction {np.round(direction, 4).tolist()} is not within "
            f"{cfg.VALIDATION_SELF_WEIGHT_ALIGN_DEGREES:g} degree of a coordinate axis; "
            f"the closed forms need an axis-aligned load.")
    return {
        "long_axis_index": long_axis, "long_axis": _AXIS_NAMES[long_axis],
        "gravity_axis_index": gravity_axis,
        "gravity_sign": 1.0 if direction[gravity_axis] > 0 else -1.0,
        "extents": extents, "lows": lows, "highs": highs,
        "length_mm": float(extents[long_axis]), "g": g,
        "direction": direction,
        "coordinates": coordinates,
    }


def _held_axial_plane(held, parsed: dict[str, Any], geo: dict[str, Any]) -> float:
    """Mean long-axis coordinate of the nodes held along the long axis. Refuses when
    there are none, or when they do not sit at one end of the part. A run held in local axes has
    no mask of global dofs (G7.2.2.e): refused in one line, never read as unheld."""
    axis = geo["long_axis_index"]
    if held.mask is None:
        raise _refuse_self_weight("a support is held in local axes, and this case reads the held "
                                  "dofs in global axes only.")
    rows = np.nonzero(held.mask[:, axis])[0]
    if rows.size == 0:
        raise _refuse_self_weight(
            f"no node is held along the long axis ({geo['long_axis']}); the part is not clamped "
            f"against its own weight in that direction.")
    plane = float(geo["coordinates"][rows, axis].mean())
    low, high = float(geo["lows"][axis]), float(geo["highs"][axis])
    tolerance = cfg.VALIDATION_SELF_WEIGHT_END_FRACTION * geo["length_mm"]
    if min(abs(plane - low), abs(plane - high)) > tolerance:
        raise _refuse_self_weight(
            f"the nodes held along {geo['long_axis']} have mean coordinate {plane:.6g} mm, which is not "
            f"at an end of the part ({low:.6g} to {high:.6g} mm, tolerance {tolerance:.3g} mm).")
    return plane


def _self_weight_common(
    parsed: dict[str, Any], node_sets: dict[str, list[int]], spec: dict[str, Any],
    material: dict[str, Any],
):
    """Inputs shared by both cases: gravity metadata, density, geometry, the shared
    corrected reaction. Refuses a spec that was not built by run.py."""
    from postprocessing import equilibrium

    if spec.get("loads"):
        raise PipelineError(
            "Self-weight validation needs a run with no LOADS (gravity is the only load); "
            "run.py refuses this before meshing, so this call did not come from run.py.")
    for key in ("gravity", "constraints"):
        if key not in spec or not spec[key]:
            raise PipelineError(f"Self-weight validation needs '{key}' in its spec (run.py builds it "
                                f"from the run's own GRAVITY and CONSTRAINTS); got none.")
    from solving.local_axes_options import RUN_TEXTS
    equilibrium.refuse_local_entries(spec["constraints"], RUN_TEXTS["with_validation"])   # G7.2.2.e
    for needed in ("nodal_force", "node_ids", "displacement"):
        if needed not in parsed:
            raise PipelineError(f"Self-weight validation needs '{needed}' in the parsed results.")
    gravity_meta = spec["gravity"]
    material_loader.require_density(material)
    rho = float(material["density"])
    if "rho" in gravity_meta and not math.isclose(float(gravity_meta["rho"]), rho, rel_tol=1e-9):
        raise PipelineError(
            f"The density in the gravity metadata ({gravity_meta['rho']!r}) differs from the "
            f"material's density ({rho!r}); the run is inconsistent.")
    geo = _self_weight_geometry(parsed, gravity_meta)
    geo["rho"] = rho
    held = equilibrium.constrained_reaction(parsed, node_sets, list(spec["constraints"]), gravity_meta)
    if not held.per_constraint:
        raise _refuse_self_weight("no constrained node was found in the result.")
    return gravity_meta, geo, held


def validate_hanging_bar_self_weight(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> SelfWeightValidationResult:
    """
    Hanging bar: gravity along the long axis, pointing away from the clamp.

    Gating quantities (both signed): the corrected end reaction against
    -rho*g*A*L along gravity (the vector residual, as a fraction of rho*g*A*L,
    within VALIDATION_SELF_WEIGHT_REACTION_REL_TOL), and every slab-mean axial
    stress against rho*g*(distance of the slab's mean position from the free end),
    tension positive, within VALIDATION_SELF_WEIGHT_STRESS_REL_TOL (POST-HOC).
    The slab width is the measured larger transverse extent; slabs run from one
    width past the clamp plane to the end fraction of the length; slab members are
    the nodes whose coordinate lies in [from, to) (half-open, 1e-6 of a width of
    slack, so a node on a boundary plane lands in one slab only).

    analytical_spec is built by run.py: {"case", "gravity": build_metadata gravity,
    "constraints": the run's CONSTRAINTS, "loads": the run's LOADS (must be empty)}.
    """
    gravity_meta, geo, held = _self_weight_common(parsed, node_sets, analytical_spec, material)
    axis = geo["long_axis_index"]
    if geo["gravity_axis_index"] != axis:
        raise _refuse_self_weight(
            f"the hanging bar needs gravity along the long axis ({geo['long_axis']}); gravity "
            f"points along {_AXIS_NAMES[geo['gravity_axis_index']]}. Use cantilever_self_weight "
            f"for a transverse load.")
    clamp = _held_axial_plane(held, parsed, geo)
    low, high = float(geo["lows"][axis]), float(geo["highs"][axis])
    clamp_at_low = abs(clamp - low) <= abs(clamp - high)
    away = 1.0 if clamp_at_low else -1.0                    # axial direction pointing away from the clamp
    if geo["gravity_sign"] != away:
        raise _refuse_self_weight(
            f"gravity points toward the clamp (the bar would be in compression); the hanging bar "
            f"case needs gravity pointing away from the clamp end ({geo['long_axis']} "
            f"{'+' if away > 0 else '-'}).")

    transverse = [i for i in range(3) if i != axis]
    section = [float(geo["extents"][i]) for i in transverse]
    area = section[0] * section[1]
    length = geo["length_mm"]
    rho, g = geo["rho"], geo["g"]
    weight = rho * g * area * length
    gvec = geo["direction"]

    # (1) corrected end reaction against -W along gravity: signed, the whole vector
    expected_vec = -weight * gvec
    residual = held.reaction_for_balance - expected_vec
    reaction_error = float(np.linalg.norm(residual)) / weight
    along = float(np.dot(held.reaction_for_balance, gvec))
    reaction_check = SelfWeightCheck(
        quantity="corrected end reaction along gravity (signed; whole-vector residual gates)",
        simulated=along, expected=-weight, unit="N",
        relative_error=reaction_error if abs(reaction_error) > 0 else 0.0,
        tolerance=cfg.VALIDATION_SELF_WEIGHT_REACTION_REL_TOL,
        note="reaction minus the gravity load on the held node-DOFs, from equilibrium.constrained_reaction "
             "(the same correction as the equilibrium check, so not independent evidence of it); "
             "expected -rho*g*A*L along gravity",
    )
    # signed along-gravity error is reported in the basis note; the gate is the vector residual
    reaction_check.note += f"; along-gravity error {(along + weight) / weight:+.3%}"

    # (2) slab-mean axial stress (POST-HOC)
    if "stress" not in parsed:
        raise PipelineError("Self-weight validation of the hanging bar needs stress in the results.")
    stress = np.asarray(parsed["stress"], dtype=float)[:, axis]
    coords = geo["coordinates"][:, axis]
    slab_width = max(section)
    away_distance = (coords - clamp) * away                  # distance from the clamp plane, along the bar
    slack = 1e-6 * slab_width
    count = int(math.floor(cfg.VALIDATION_SELF_WEIGHT_SLAB_END_FRACTION * length / slab_width + 1e-9)) - int(
        cfg.VALIDATION_SELF_WEIGHT_SLAB_START_WIDTHS)
    if count < 1:
        raise _refuse_self_weight(
            f"the bar is too short for the stress slabs: slab width {slab_width:.6g} mm, length "
            f"{length:.6g} mm leaves no slab between {cfg.VALIDATION_SELF_WEIGHT_SLAB_START_WIDTHS:g} "
            f"widths and {cfg.VALIDATION_SELF_WEIGHT_SLAB_END_FRACTION:.0%} of the length.")
    far_end = high if away > 0 else low
    slabs: list[dict[str, float]] = []
    for j in range(count):
        start = (cfg.VALIDATION_SELF_WEIGHT_SLAB_START_WIDTHS + j) * slab_width
        stop = start + slab_width
        members = np.nonzero((away_distance >= start - slack) & (away_distance < stop - slack))[0]
        if members.size == 0:
            raise _refuse_self_weight(
                f"stress slab {start:.6g} to {stop:.6g} mm from the clamp holds no node.")
        x_mean = float(coords[members].mean())
        expected = rho * g * (far_end - x_mean) * away
        mean = float(stress[members].mean())
        slabs.append({"from_mm": start, "to_mm": stop, "nodes": float(members.size),
                      "mean_mpa": mean, "expected_mpa": expected,
                      "error": (mean - expected) / expected})
    worst = max(slabs, key=lambda s: abs(s["error"]))
    stress_check = SelfWeightCheck(
        quantity="slab-mean axial stress, every slab (POST-HOC criterion: slabs one section width "
                 "from the clamp, tension positive)",
        simulated=worst["mean_mpa"], expected=worst["expected_mpa"], unit="MPa",
        relative_error=worst["error"],
        tolerance=cfg.VALIDATION_SELF_WEIGHT_STRESS_REL_TOL,
        note=f"worst of {len(slabs)} slabs of width {slab_width:.6g} mm "
             f"({worst['from_mm']:.6g} to {worst['to_mm']:.6g} mm from the clamp); expected "
             f"rho*g*(distance of the slab's mean node position from the free end); POST-HOC, "
             f"not pre-registered",
    )

    geometry = {"long_axis": geo["long_axis"], "length_mm": length, "width_mm": section[0],
                "height_mm": section[1], "rho": rho, "g": g, "clamp_plane_mm": clamp,
                "slab_width_mm": slab_width, "weight_n": weight}
    result = SelfWeightValidationResult(
        case="hanging_bar_self_weight", checks=[reaction_check, stress_check],
        geometry=geometry, slabs=slabs,
        notes=["The stress criterion (slab means from one section width past the clamp, within 1%) is "
               "POST-HOC: written after the per-node and one-element-station readings failed on the clamp "
               "end effect. It is not reused for any other validation and does not make this result "
               "'validated'; on a coarse mesh the result is DIRECTION ONLY.",
               "A passing check is evidence only about what it checked. The corrected reaction uses the "
               "same correction as the equilibrium check, so this PASS is not independent evidence of it."],
    )
    log.info("Validation: hanging bar self-weight, reaction error %.3e, worst stress slab %+.3f%% -> %s",
             reaction_error, worst["error"] * 100.0, result.status)
    return result


def validate_cantilever_self_weight(
    parsed: dict[str, Any],
    node_sets: dict[str, list[int]],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    project_dir: Path | None = None,
    run_dir: Path | None = None,
) -> SelfWeightValidationResult:
    """
    Cantilever self-weight: gravity along a coordinate axis perpendicular to the
    long axis.

    Gating: the SIGNED unweighted node mean of the tip tag's displacement along
    gravity against Euler-Bernoulli rho*g*A*L^4/(8*E*I), within
    VALIDATION_SELF_WEIGHT_TIP_REL_TOL; a deflection against gravity gives an error
    near -200% and FAILS. Reported only: the shear-corrected closed form from
    cantilever_udl_tip_deflection (pressure = rho*g*h, width = the other transverse
    extent). The section height is the extent along the gravity axis, the width the
    remaining transverse extent, both measured from the result coordinates.

    analytical_spec is built by run.py: {"case", "target": the tip tag, "gravity",
    "constraints", "loads" (must be empty)}.
    """
    gravity_meta, geo, held = _self_weight_common(parsed, node_sets, analytical_spec, material)
    axis = geo["long_axis_index"]
    gaxis = geo["gravity_axis_index"]
    if gaxis == axis:
        raise _refuse_self_weight(
            f"the cantilever needs gravity perpendicular to the long axis ({geo['long_axis']}); gravity "
            f"points along it. Use hanging_bar_self_weight for an axial load.")
    clamp = _held_axial_plane(held, parsed, geo)
    low, high = float(geo["lows"][axis]), float(geo["highs"][axis])
    tip_end = high if abs(clamp - low) <= abs(clamp - high) else low

    target = str(analytical_spec.get("target", "")).upper()
    if not target or target not in node_sets:
        raise PipelineError(
            f"Validation case 'cantilever_self_weight' needs a tip tag in \"target\"; "
            f"'{analytical_spec.get('target')}' has no node set in this run.")
    node_index = {int(n): i for i, n in enumerate(parsed["node_ids"])}
    rows = [node_index[int(n)] for n in node_sets[target] if int(n) in node_index]
    if not rows:
        raise PipelineError(f"None of the nodes of tip tag '{target}' appear in the result file.")
    tip_axial = float(geo["coordinates"][rows, axis].mean())
    if abs(tip_axial - tip_end) > cfg.VALIDATION_SELF_WEIGHT_END_FRACTION * geo["length_mm"]:
        raise _refuse_self_weight(
            f"the tip tag '{target}' has mean {geo['long_axis']} coordinate {tip_axial:.6g} mm, which is "
            f"not at the end opposite the clamp ({tip_end:.6g} mm).")

    height = float(geo["extents"][gaxis])
    width = float(geo["extents"][3 - axis - gaxis])
    length = geo["length_mm"]
    rho, g = geo["rho"], geo["g"]
    euler, timoshenko = cantilever_udl_tip_deflection(
        pressure=rho * g * height, length=length, width=width, height=height,
        youngs_modulus=float(material["youngs_modulus"]),
        poissons_ratio=float(material["poissons_ratio"]),
    )
    along = float(np.mean(np.asarray(parsed["displacement"], dtype=float)[rows] @ geo["direction"]))
    tip_check = SelfWeightCheck(
        quantity="tip deflection along gravity (signed; unweighted mean over the tip tag nodes), "
                 "against Euler-Bernoulli",
        simulated=along, expected=euler, unit="mm",
        relative_error=(along - euler) / euler,
        tolerance=cfg.VALIDATION_SELF_WEIGHT_TIP_REL_TOL,
        note=f"rho*g*A*L^4/(8*E*I) with the section measured as {width:.6g} x {height:.6g} mm "
             f"(height along gravity); node mean, not area weighted",
    )
    shear_check = SelfWeightCheck(
        quantity="tip deflection against the shear-corrected closed form",
        simulated=along, expected=timoshenko, unit="mm",
        relative_error=(along - timoshenko) / timoshenko,
        tolerance=cfg.VALIDATION_SELF_WEIGHT_TIP_REL_TOL, gates=False,
    )
    geometry = {"long_axis": geo["long_axis"], "length_mm": length, "width_mm": width,
                "height_mm": height, "rho": rho, "g": g, "clamp_plane_mm": clamp,
                "tip_target": target}
    result = SelfWeightValidationResult(
        case="cantilever_self_weight", checks=[tip_check, shear_check],
        geometry=geometry, slabs=[],
        notes=["Euler-Bernoulli gates; the shear-corrected value is reported only. On a coarse mesh the "
               "result is DIRECTION ONLY and never 'validated'. The tolerance is PROVISIONAL.",
               "A passing check is evidence only about what it checked: the tip deflection of this part "
               "under its own weight, for a straight rectangular bar."],
    )
    log.info("Validation: cantilever self-weight, tip %.6g mm vs Euler-Bernoulli %.6g mm (%+.3f%%) -> %s",
             along, euler, tip_check.relative_error * 100.0, result.status)
    return result


# --------------------------------------------------------------------------- #
# Known-answer case "spinning_rod" (centrifugal load): the judging core (G7.1.2.h)
# --------------------------------------------------------------------------- #
# A straight prismatic rod of length L and cross-section area A is clamped on its end face and
# spins at omega about an axis through the centre p of that face, perpendicular to the rod. With
# K = rho*omega^2 and s the distance of a section from p along the rod, the body force along the
# rod is K*s per unit volume, and the equilibrium of the part beyond s (slender-rod theory) gives
#     axial stress         sigma(s) = K*(L^2 - s^2)/2           mid-length (s = L/2): 3*K*L^2/8
#     axial displacement   u(s) = K*(L^2*s - s^3/3)/(2*E)        tip (s = L): K*L^3/(3*E)
#     root reaction on the body, along the rod (outward positive): -K*A*L^2/2 (toward the axis)
#     lateral reaction 0, and moment of the reaction about p 0.
# The last two hold when the centroid of the section lies on the rod axis through p and the spin
# axis lies along a symmetry axis of the section (the 400 x 20 x 20 beam spinning about z: yes).
# Units: mm, N, MPa, tonne/mm^3, s; omega^2 in (rad/s)^2. omega^2 is an INPUT: the caller takes it
# from the one conversion of a speed (solving/centrifugal_options.omega_squared); this code imports
# nothing from solving. The reaction force and its moment about p are INPUTS too (the caller's
# held-node corrected reaction of the run); p is the centre of the clamped face, taken from the
# geometry, never the run's CENTRIFUGAL axis_point.
#
# EVERY quantity gates and every comparison is SIGNED: (measured - expected) / expected for the
# root axial reaction, the tip displacement and the mid-length stress (a value of the wrong sign
# is about -200 % off); each lateral reaction component and each moment component about p against
# a bound scaled by the EXPECTED |root reaction| (times L for a moment), never by the measured one.
# A quantity that cannot be measured (too few nodes in its band, a value that is not a finite
# number) is NOT ESTABLISHED, and so is the whole result: never a pass.
#
# Not wired yet: no run names this case (its set-up pairing and its judging in run.py are a later
# step); spinning_rod_expected, measure_spinning_rod and judge_spinning_rod are its core. Limits:
# a straight prismatic rod; the bands are taken from the node coordinates; node means are not area
# weighted.

SPINNING_ROD_CASE = "spinning_rod"
SPINNING_ROD_REFUSAL_PREFIX = "Spinning-rod validation refused: "

SPINNING_ROD_REACTION_REL_TOL = 0.0025
"""PROVISIONAL (set before any solve; no measured error yet). Root axial reaction: the signed
(measured - expected) / expected within +-0.25 %. Source: PLAN.md E4 of leaf G7.1.2.h (run
designer-20261230-0025), taken from BENCHMARK.md T1-T4 of that leaf, whose basis was written there
before any centrifugal solve."""

SPINNING_ROD_TIP_REL_TOL = 0.03
"""PROVISIONAL, same source as SPINNING_ROD_REACTION_REL_TOL. Tip axial displacement: the signed
(measured - expected) / expected within +-3 %."""

SPINNING_ROD_STRESS_REL_TOL = 0.03
"""PROVISIONAL, same source as SPINNING_ROD_REACTION_REL_TOL. Mid-length axial stress: the signed
(measured - expected) / expected within +-3 %."""

SPINNING_ROD_LATERAL_REL_TOL = 1e-3
"""PROVISIONAL, same source as SPINNING_ROD_REACTION_REL_TOL. Each lateral reaction component (frame
y, frame z): |measured| at most 1e-3 x |EXPECTED root axial reaction|."""

SPINNING_ROD_MOMENT_REL_TOL = 1e-4
"""PROVISIONAL, same source as SPINNING_ROD_REACTION_REL_TOL. Each component of the moment of the
reaction about p (frame x, y, z): |measured| at most 1e-4 x |EXPECTED root axial reaction| x L."""

SPINNING_ROD_TIP_BAND_MM = 1e-3
"""PROVISIONAL. The tip face is the nodes within this distance (mm) of s = L along the rod; it is also
the slack of the refusal of a node outside 0 <= s <= L. Source: PLAN.md E3 of leaf G7.1.2.h."""

SPINNING_ROD_TIP_MIN_NODES = 3
"""PROVISIONAL. Fewer tip-face nodes than this: the tip displacement is NOT ESTABLISHED. Source:
PLAN.md E3 of leaf G7.1.2.h."""

SPINNING_ROD_MID_BAND_MM = 2.5
"""PROVISIONAL. The mid-length band is the nodes within this distance (mm) of s = L/2. Source: PLAN.md
E3 of leaf G7.1.2.h."""

SPINNING_ROD_MID_MIN_NODES = 4
"""PROVISIONAL. Fewer mid-length band nodes than this: the mid-length stress is NOT ESTABLISHED.
Source: PLAN.md E3 of leaf G7.1.2.h."""

SPINNING_ROD_FRAME_ORTHOGONALITY_TOL = 1e-9
"""PROVISIONAL, a check of the caller's arithmetic and no physical tolerance: the cosine of the angle
between the rod direction and the lateral direction of a SpinningRodFrame may not exceed this. The
frame is given by the caller, never fitted or corrected here."""

_SPINNING_ROD_SHOWN_MAX = 80     # characters of a refused value shown in a message
_SPINNING_ROD_STATES = ("FAIL", "NOT ESTABLISHED", "PASS")   # the order of the blocks of the report


def _spinning_rod_refuse(reason: str) -> PipelineError:
    return PipelineError(SPINNING_ROD_REFUSAL_PREFIX + reason)


def _spinning_rod_shown(value: Any) -> str:
    """repr(value), cut to _SPINNING_ROD_SHOWN_MAX characters."""
    text = repr(value)
    if len(text) <= _SPINNING_ROD_SHOWN_MAX:
        return text
    return f"{text[:_SPINNING_ROD_SHOWN_MAX - 20]}... ({len(text)} characters)"


def _spinning_rod_positive(value: Any, label: str) -> float:
    """`value` as a float when it is a finite real number greater than zero (a bool is refused);
    else a refusal that names `label`."""
    number = None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        try:
            number = float(value)
        except OverflowError:
            number = None
    if number is None or not math.isfinite(number) or not number > 0:
        raise _spinning_rod_refuse(
            f"{label} must be a finite number greater than zero, got {_spinning_rod_shown(value)}.")
    return number


def _spinning_rod_triple(value: Any, label: str, finite: bool) -> np.ndarray:
    """`value` as three floats; refused when it is not three numbers, or (finite=True) when one of
    them is not a finite number. With finite=False a value that is not finite is kept: it is a
    result, judged NOT ESTABLISHED by the measure, never refused."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        array = None
    if array is None or array.shape != (3,) or (finite and not np.all(np.isfinite(array))):
        kind = "three finite numbers" if finite else "three numbers"
        raise _spinning_rod_refuse(f"{label} must be {kind} [x, y, z], got {_spinning_rod_shown(value)}.")
    return array


def _spinning_rod_rows(value: Any, columns: int, label: str, rows: int | None = None) -> np.ndarray:
    """`value` as a float array of shape (n, columns) with n >= 1 (n == rows when given); else a
    refusal that names `label`."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        array = None
    if (array is None or array.ndim != 2 or array.shape[1] != columns or array.shape[0] < 1
            or (rows is not None and array.shape[0] != rows)):
        found = "a value that is not an array of numbers" if array is None else f"shape {array.shape}"
        wanted = f"({rows if rows is not None else 'n >= 1'}, {columns})"
        raise _spinning_rod_refuse(f"{label} must be an array of numbers of shape {wanted}, got {found}.")
    return array


def _spinning_rod_unit(vector: tuple[float, float, float], label: str) -> np.ndarray:
    """The unit vector along `vector` (three finite floats), sign kept: divided first by its largest
    absolute component, then by its length. The zero vector is refused."""
    array = np.asarray(vector, dtype=float)
    largest = float(np.max(np.abs(array)))
    if largest == 0.0:
        raise _spinning_rod_refuse(f"{label} is the zero vector; it needs a direction.")
    scaled = array / largest
    return scaled / float(np.linalg.norm(scaled))


@dataclass(frozen=True)
class SpinningRodFrame:
    """
    The rod frame of a spinning-rod check, given by the caller from the geometry. `origin` is p, the
    centre of the clamped end face (mm): the moment point, never the run's CENTRIFUGAL axis_point.
    Frame x is `rod_direction` (along the rod, from the clamped end toward the free end), frame y is
    `lateral_direction` (across the rod), frame z = x cross y. The directions are used as unit
    vectors, their sign kept. The 400 x 20 x 20 beam on x 0..400: origin (0, 10, 10) with the default
    directions (global x and y), so that the frame components are the global ones.

    Refused (PipelineError): a value that is not three finite numbers, a zero direction, and two
    directions that are not perpendicular (cosine above SPINNING_ROD_FRAME_ORTHOGONALITY_TOL).
    """

    origin: tuple[float, float, float]
    rod_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    lateral_direction: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def __post_init__(self) -> None:
        for name, label in (("origin", "the frame origin p (mm)"), ("rod_direction", "the rod direction"),
                            ("lateral_direction", "the lateral direction")):
            array = _spinning_rod_triple(getattr(self, name), label, finite=True)
            object.__setattr__(self, name, tuple(float(c) for c in array))
        x = _spinning_rod_unit(self.rod_direction, "the rod direction")
        y = _spinning_rod_unit(self.lateral_direction, "the lateral direction")
        cosine = float(np.dot(x, y))
        if abs(cosine) > SPINNING_ROD_FRAME_ORTHOGONALITY_TOL:
            raise _spinning_rod_refuse(
                f"the rod direction {list(self.rod_direction)} and the lateral direction "
                f"{list(self.lateral_direction)} are not perpendicular (cosine {cosine:.3g}, at most "
                f"{SPINNING_ROD_FRAME_ORTHOGONALITY_TOL:g} is accepted); the frame is given, never corrected.")

    @property
    def axes(self) -> np.ndarray:
        """3 x 3 array whose rows are the unit vectors of frame x, y and z in global components."""
        x = _spinning_rod_unit(self.rod_direction, "the rod direction")
        y = _spinning_rod_unit(self.lateral_direction, "the lateral direction")
        return np.array([x, y, np.cross(x, y)])


@dataclass(frozen=True)
class SpinningRodExpected:
    """The known answer of the spinning rod, made by spinning_rod_expected: its inputs, and the
    expected values in the rod frame, signed (frame x along the rod, outward positive; tension
    positive). Each lateral reaction component and each moment component about p is expected 0."""

    rho: float
    youngs_modulus: float
    omega_squared: float
    length: float
    area: float
    root_axial_reaction: float
    tip_axial_displacement: float
    mid_axial_stress: float
    lateral_reaction: float = 0.0
    moment_about_p: float = 0.0

    def as_data(self) -> dict[str, float]:
        """Plain numbers, each key with its unit."""
        return {
            "rho_tonne_per_mm3": float(self.rho), "youngs_modulus_mpa": float(self.youngs_modulus),
            "omega_squared_rad2_per_s2": float(self.omega_squared), "length_mm": float(self.length),
            "area_mm2": float(self.area), "root_axial_reaction_n": float(self.root_axial_reaction),
            "tip_axial_displacement_mm": float(self.tip_axial_displacement),
            "mid_axial_stress_mpa": float(self.mid_axial_stress),
            "lateral_reaction_n": float(self.lateral_reaction),
            "moment_about_p_nmm": float(self.moment_about_p),
        }


def spinning_rod_expected(rho: Any, youngs_modulus: Any, omega_squared: Any, length: Any,
                          area: Any) -> SpinningRodExpected:
    """
    The known answer of the spinning rod (the head of this section derives it). With K = rho*omega^2:
        root axial reaction on the body   -K*A*L^2/2    N    (toward the axis)
        tip axial displacement            K*L^3/(3*E)   mm   (outward)
        mid-length axial stress           3*K*L^2/8     MPa  (tension)
        each lateral reaction component 0 N; each moment component about p 0 N mm.

    Args:
        rho: The material's density, tonne/mm^3.
        youngs_modulus: E, MPa.
        omega_squared: omega^2 in (rad/s)^2, from the one conversion of a speed
            (solving/centrifugal_options.omega_squared). No speed is converted here.
        length: L, mm, from the clamped face to the free end.
        area: A, mm^2, the cross-section.

    Raises:
        PipelineError: For an input that is not a finite number greater than zero (one message per
            input, naming it), and for expected values that are not finite numbers, or are zero.
    """
    rho = _spinning_rod_positive(rho, "the density rho (tonne/mm^3)")
    youngs_modulus = _spinning_rod_positive(youngs_modulus, "Young's modulus E (MPa)")
    omega_squared = _spinning_rod_positive(omega_squared, "omega^2 ((rad/s)^2)")
    length = _spinning_rod_positive(length, "the rod length L (mm)")
    area = _spinning_rod_positive(area, "the cross-section area A (mm^2)")
    k = rho * omega_squared
    root = -k * area * length * length / 2.0
    tip = k * length ** 3 / (3.0 * youngs_modulus)
    mid = 3.0 * k * length * length / 8.0
    if not all(math.isfinite(v) and v != 0.0 for v in (root, tip, mid)):
        raise _spinning_rod_refuse(
            f"the expected values are not finite numbers other than zero (root reaction {root!r} N, tip "
            f"displacement {tip!r} mm, mid-length stress {mid!r} MPa): the inputs are out of range.")
    return SpinningRodExpected(rho=rho, youngs_modulus=youngs_modulus, omega_squared=omega_squared,
                               length=length, area=area, root_axial_reaction=root,
                               tip_axial_displacement=tip, mid_axial_stress=mid)


@dataclass(frozen=True)
class SpinningRodMeasured:
    """What measure_spinning_rod read from a result, in the rod frame. A value is None when it was
    not established; `not_established` then holds the reason (one sentence per quantity)."""

    root_axial_reaction: float | None
    lateral_reaction: tuple[float | None, float | None]
    moment_about_p: tuple[float | None, float | None, float | None]
    tip_axial_displacement: float | None
    mid_axial_stress: float | None
    tip_nodes: int
    mid_nodes: int
    length: float
    not_established: tuple[str, ...] = ()

    @property
    def established(self) -> bool:
        return not self.not_established


def measure_spinning_rod(coordinates: Any, displacement: Any, stress: Any, length: Any,
                         frame: SpinningRodFrame, reaction_force: Any,
                         reaction_moment: Any) -> SpinningRodMeasured:
    """
    Measure a spinning-rod result in the rod frame. s is the frame-x coordinate of a node,
    (X - p) . x, with p and x from `frame`.
        tip axial displacement   the node mean of u . x over the nodes with |s - L| at most
                                 SPINNING_ROD_TIP_BAND_MM; fewer than SPINNING_ROD_TIP_MIN_NODES such
                                 nodes: NOT ESTABLISHED.
        mid-length axial stress  the node mean of the stress along the rod (x . sigma . x) over the
                                 nodes with |s - L/2| at most SPINNING_ROD_MID_BAND_MM; fewer than
                                 SPINNING_ROD_MID_MIN_NODES such nodes: NOT ESTABLISHED.
        root axial reaction, lateral reaction (frame y, z), moment about p (frame x, y, z):
                                 `reaction_force` (N, the reaction on the body) and `reaction_moment`
                                 (N mm, about p), both given in global components by the caller,
                                 resolved into the frame. This function computes no reaction.
    A value that is not a finite number is NOT ESTABLISHED. Means are unweighted node means.

    Args:
        coordinates: (n, 3) node coordinates, mm.
        displacement: (n, 3) node displacements, mm.
        stress: (n, 6) node stresses, MPa, ordered xx yy zz xy yz zx (as postprocessing/frd_parser).
        length: L, mm (the same number the expected values are made with).
        frame: The SpinningRodFrame (p and the rod directions).
        reaction_force: The reaction force on the body, three numbers, N.
        reaction_moment: Its moment about p, three numbers, N mm.

    Raises:
        PipelineError: For inputs of the wrong form (shapes, a length or a frame that is not one),
            node coordinates that are not finite numbers, and a node outside 0 <= s <= L by more than
            SPINNING_ROD_TIP_BAND_MM (the frame or the length does not fit the part).
    """
    length = _spinning_rod_positive(length, "the rod length L (mm)")
    if not isinstance(frame, SpinningRodFrame):
        raise _spinning_rod_refuse(f"the frame must be a SpinningRodFrame, got {_spinning_rod_shown(frame)}.")
    coords = _spinning_rod_rows(coordinates, 3, "the node coordinates (mm)")
    count = coords.shape[0]
    disp = _spinning_rod_rows(displacement, 3, "the node displacements (mm)", rows=count)
    sigma = _spinning_rod_rows(stress, 6, "the node stresses (MPa, xx yy zz xy yz zx)", rows=count)
    force = _spinning_rod_triple(reaction_force, "the reaction force (N)", finite=False)
    moment = _spinning_rod_triple(reaction_moment, "the reaction moment about p (N mm)", finite=False)
    if not np.all(np.isfinite(coords)):
        raise _spinning_rod_refuse("the node coordinates hold a value that is not a finite number.")

    axes = frame.axes
    rod = axes[0]
    s = (coords - np.asarray(frame.origin)) @ rod
    slack = SPINNING_ROD_TIP_BAND_MM
    if float(s.min()) < -slack or float(s.max()) > length + slack:
        raise _spinning_rod_refuse(
            f"the nodes lie from s = {float(s.min()):.6g} to {float(s.max()):.6g} mm along the rod, outside "
            f"0 to L = {length:.6g} mm (slack {slack:g} mm): the frame or the length does not fit the part.")

    reasons: list[str] = []

    def finite_or_none(value: float, name: str) -> float | None:
        if math.isfinite(value):
            return float(value)
        reasons.append(f"the {name} is not a finite number ({value!r}).")
        return None

    tip_rows = np.nonzero(np.abs(s - length) <= SPINNING_ROD_TIP_BAND_MM)[0]
    tip = None
    if tip_rows.size < SPINNING_ROD_TIP_MIN_NODES:
        reasons.append(
            f"the tip face (nodes within {SPINNING_ROD_TIP_BAND_MM:g} mm of s = L = {length:.6g} mm) holds "
            f"{tip_rows.size} node(s); at least {SPINNING_ROD_TIP_MIN_NODES} are needed for the tip "
            f"displacement.")
    else:
        tip = finite_or_none(float(np.mean(disp[tip_rows] @ rod)), "tip axial displacement")

    mid_rows = np.nonzero(np.abs(s - length / 2.0) <= SPINNING_ROD_MID_BAND_MM)[0]
    mid = None
    if mid_rows.size < SPINNING_ROD_MID_MIN_NODES:
        reasons.append(
            f"the mid-length band (nodes within {SPINNING_ROD_MID_BAND_MM:g} mm of s = L/2 = "
            f"{length / 2.0:.6g} mm) holds {mid_rows.size} node(s); at least {SPINNING_ROD_MID_MIN_NODES} "
            f"are needed for the mid-length stress.")
    else:
        rx, ry, rz = (float(c) for c in rod)
        rows = sigma[mid_rows]
        axial = (rx * rx * rows[:, 0] + ry * ry * rows[:, 1] + rz * rz * rows[:, 2]
                 + 2.0 * (rx * ry * rows[:, 3] + ry * rz * rows[:, 4] + rz * rx * rows[:, 5]))
        mid = finite_or_none(float(np.mean(axial)), "mid-length axial stress")

    # A component that is not finite would spread through the product with the axes (0 x nan is
    # nan), so a force or a moment that holds one is not established as a whole, and said so once.
    root, lateral = None, (None, None)
    if np.all(np.isfinite(force)):
        force_frame = axes @ force
        root = finite_or_none(float(force_frame[0]), "root axial reaction")
        lateral = (finite_or_none(float(force_frame[1]), "lateral reaction, frame y"),
                   finite_or_none(float(force_frame[2]), "lateral reaction, frame z"))
    else:
        reasons.append(f"the reaction force {force.tolist()!r} N holds a value that is not a finite number, so "
                       f"neither the root axial reaction nor the lateral reaction is established.")
    turning: tuple[float | None, ...] = (None, None, None)
    if np.all(np.isfinite(moment)):
        moment_frame = axes @ moment
        turning = tuple(finite_or_none(float(moment_frame[i]), f"moment about p, frame {'xyz'[i]}")
                        for i in range(3))
    else:
        reasons.append(f"the reaction moment about p {moment.tolist()!r} N mm holds a value that is not a "
                       f"finite number, so no moment component is established.")
    return SpinningRodMeasured(root_axial_reaction=root, lateral_reaction=lateral, moment_about_p=turning,
                               tip_axial_displacement=tip, mid_axial_stress=mid,
                               tip_nodes=int(tip_rows.size), mid_nodes=int(mid_rows.size),
                               length=length, not_established=tuple(reasons))


@dataclass(frozen=True)
class SpinningRodCheck:
    """
    One gating quantity of a spinning-rod check. `difference` is SIGNED, (measured - expected) /
    scale: the scale is the expected value itself for a quantity expected nonzero, and the expected
    |root axial reaction| (times L for a moment) for one expected 0. PASS when |difference| is at most
    `tolerance`; NOT ESTABLISHED when there is no finite measured value.
    """

    quantity: str
    measured: float | None
    expected: float
    unit: str
    scale: float
    scale_label: str
    tolerance: float
    basis: str = ""

    @property
    def established(self) -> bool:
        return self.measured is not None and math.isfinite(self.measured)

    @property
    def difference(self) -> float | None:
        if not self.established:
            return None
        return (self.measured - self.expected) / self.scale

    @property
    def bound(self) -> float:
        """The largest |measured - expected| that passes, in `unit`."""
        return abs(self.scale) * self.tolerance

    @property
    def state(self) -> str:
        if not self.established:
            return "NOT ESTABLISHED"
        difference = self.difference
        return "PASS" if math.isfinite(difference) and abs(difference) <= self.tolerance else "FAIL"

    @property
    def passed(self) -> bool:
        return self.state == "PASS"

    def as_data(self) -> dict[str, Any]:
        difference = self.difference
        return {
            "quantity": self.quantity,
            "measured": float(self.measured) if self.established else None,
            "expected": float(self.expected), "unit": self.unit,
            "relative_difference": float(difference) if difference is not None and math.isfinite(difference)
            else None,
            "scale": float(self.scale), "scale_label": self.scale_label,
            "tolerance": float(self.tolerance), "bound": float(self.bound),
            "gates": True, "state": self.state, "within_tolerance": bool(self.passed), "basis": self.basis,
        }


@dataclass
class SpinningRodValidationResult:
    """
    Outcome of a spinning-rod check (judge_spinning_rod). `status` is "PASS", "FAIL" or
    "NOT ESTABLISHED", explicit and separate from the narrative: NOT ESTABLISHED when any quantity
    could not be measured (a failure among the others is then named in failed_checks and in the
    report, never hidden), else PASS only when every check passes (every check gates). Refusals are
    not results: they raise PipelineError.
    """

    checks: list[SpinningRodCheck]
    expected: SpinningRodExpected
    measured: SpinningRodMeasured
    notes: list[str]
    case: str = SPINNING_ROD_CASE

    @property
    def gating(self) -> list[SpinningRodCheck]:
        return list(self.checks)

    @property
    def status(self) -> str:
        if self.measured.not_established or any(not c.established for c in self.checks):
            return "NOT ESTABLISHED"
        return "PASS" if all(c.passed for c in self.checks) else "FAIL"

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    @property
    def state(self) -> str:
        return {"PASS": "pass", "FAIL": "fail", "NOT ESTABLISHED": "not_established"}[self.status]

    @property
    def failed_checks(self) -> list[str]:
        return [c.quantity for c in self.checks if c.state == "FAIL"]

    @property
    def not_established(self) -> list[str]:
        reasons = list(self.measured.not_established)
        reasons += [f"no measured value for the {c.quantity}." for c in self.checks
                    if not c.established and not self.measured.not_established]
        return reasons

    def report(self) -> str:
        # The overall verdict is the FIRST "Result" line, and the only one: each check's own verdict
        # stands on a "Check" line, so a reader of the first "Result" line (viewing/report_writer
        # ._parse_validation) never reads a PASS while a check failed or was not established. The
        # failing blocks come first, then those not established, then the passing ones.
        total = len(self.checks)
        if self.status == "NOT ESTABLISHED":
            missing = sum(not c.established for c in self.checks)
            summary = (f"{missing} of {total} could not be measured; {len(self.failed_checks)} of the "
                       f"others FAIL; every check gates")
        else:
            summary = f"{sum(c.passed for c in self.checks)} of {total} pass; every check gates"
        lines = ["ANALYTICAL VALIDATION (spinning rod)", "=" * 60,
                 f"Case               : {self.case}",
                 f"Result             : {self.status}",
                 f"Checks             : {summary}"]
        for check in sorted(self.checks, key=lambda c: _SPINNING_ROD_STATES.index(c.state)):
            lines += ["", f"Quantity           : {check.quantity}"]
            if check.established:
                lines += [f"Simulated          : {check.measured:.6g} {check.unit}",
                          f"Expected           : {check.expected:.6g} {check.unit}   (difference "
                          f"{check.difference:+.3%} of {check.scale_label})"]
            else:
                lines += ["Simulated          : not established",
                          f"Expected           : {check.expected:.6g} {check.unit}"]
            lines.append(f"Tolerance          : {check.tolerance * 100:.3g}% of {check.scale_label} "
                         f"(|measured - expected| at most {check.bound:.6g} {check.unit})")
            if check.basis:
                lines.append(f"Basis              : {check.basis}")
            lines.append(f"Check              : {check.state}")
        if self.not_established:
            lines.append("")
            lines += [f"Not established    : {reason}" for reason in self.not_established]
        e = self.expected
        lines += ["", f"Rod: L {e.length:.6g} mm, A {e.area:.6g} mm^2, rho {e.rho:.6g} tonne/mm^3, "
                      f"E {e.youngs_modulus:.6g} MPa, omega^2 {e.omega_squared:.6g} (rad/s)^2; tip face "
                      f"{self.measured.tip_nodes} nodes, mid-length band {self.measured.mid_nodes} nodes.",
                  ""]
        return "\n".join(lines + self.notes) + "\n"

    def as_data(self) -> dict[str, Any]:
        """Plain numbers, strings, booleans and None for results/validation_report.json. 'status' is
        the explicit verdict ("PASS", "FAIL" or "NOT ESTABLISHED"); a value not established is null."""
        return {
            "case": self.case,
            "status": self.status,
            "state": self.state,
            "passed": bool(self.passed),
            "checks": [c.as_data() for c in self.checks],
            "failed_checks": self.failed_checks,
            "not_established": self.not_established,
            "expected": self.expected.as_data(),
            "bands": {"tip_nodes": int(self.measured.tip_nodes), "tip_band_mm": SPINNING_ROD_TIP_BAND_MM,
                      "tip_min_nodes": SPINNING_ROD_TIP_MIN_NODES, "mid_nodes": int(self.measured.mid_nodes),
                      "mid_band_mm": SPINNING_ROD_MID_BAND_MM, "mid_min_nodes": SPINNING_ROD_MID_MIN_NODES},
            "notes": list(self.notes),
        }


def judge_spinning_rod(measured: SpinningRodMeasured, expected: SpinningRodExpected) -> SpinningRodValidationResult:
    """
    Judge a measured spinning rod against its known answer: one check per quantity, EVERY one gating:
    the root axial reaction, the tip axial displacement and the mid-length axial stress (each signed,
    (measured - expected) / expected, within SPINNING_ROD_REACTION_REL_TOL, SPINNING_ROD_TIP_REL_TOL,
    SPINNING_ROD_STRESS_REL_TOL), each lateral reaction component (frame y, z: |measured| at most
    SPINNING_ROD_LATERAL_REL_TOL x |expected root reaction|) and each moment component about p
    (frame x, y, z: at most SPINNING_ROD_MOMENT_REL_TOL x |expected root reaction| x L). The bounds
    scale with the EXPECTED root reaction, never the measured one.

    Raises:
        PipelineError: For arguments that are not a SpinningRodMeasured and a SpinningRodExpected,
            expected values that are not finite numbers other than zero, and a measure taken for
            another length than the expected values (one L for both, compared exactly).
    """
    if not isinstance(measured, SpinningRodMeasured) or not isinstance(expected, SpinningRodExpected):
        raise _spinning_rod_refuse(
            "judge_spinning_rod needs the SpinningRodMeasured of measure_spinning_rod and the "
            f"SpinningRodExpected of spinning_rod_expected, got {type(measured).__name__} and "
            f"{type(expected).__name__}.")
    def finite_nonzero(value: Any) -> bool:
        return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
                and math.isfinite(value) and value != 0)

    values = (expected.root_axial_reaction, expected.tip_axial_displacement, expected.mid_axial_stress)
    if not all(finite_nonzero(v) for v in values) or not (finite_nonzero(expected.length) and expected.length > 0):
        raise _spinning_rod_refuse(
            f"the expected values are not finite numbers other than zero ({list(values)!r}, L "
            f"{expected.length!r} mm); make them with spinning_rod_expected.")
    if measured.length != expected.length:
        raise _spinning_rod_refuse(
            f"the result was measured for L = {measured.length!r} mm and the expected values are for L = "
            f"{expected.length!r} mm: one length is used for both.")

    root = expected.root_axial_reaction
    length = expected.length
    reaction_scale = abs(root)
    moment_scale = abs(root) * length
    reaction_source = ("the caller's reaction force on the body (the held-node corrected reaction of the "
                       "run), resolved into the rod frame")
    checks = [
        SpinningRodCheck(
            quantity="root axial reaction on the body, along the rod (signed, outward positive)",
            measured=measured.root_axial_reaction, expected=root, unit="N",
            scale=root, scale_label="the expected value", tolerance=SPINNING_ROD_REACTION_REL_TOL,
            basis=f"-rho*omega^2*A*L^2/2 by equilibrium of the whole rod (toward the axis); measured: "
                  f"{reaction_source}"),
        SpinningRodCheck(
            quantity="tip axial displacement (signed, outward positive; node mean over the tip face)",
            measured=measured.tip_axial_displacement, expected=expected.tip_axial_displacement, unit="mm",
            scale=expected.tip_axial_displacement, scale_label="the expected value",
            tolerance=SPINNING_ROD_TIP_REL_TOL,
            basis=f"rho*omega^2*L^3/(3*E), slender-rod theory; node mean over the {measured.tip_nodes} "
                  f"nodes within {SPINNING_ROD_TIP_BAND_MM:g} mm of s = L"),
        SpinningRodCheck(
            quantity="mid-length axial stress (signed, tension positive; node mean over the mid-length band)",
            measured=measured.mid_axial_stress, expected=expected.mid_axial_stress, unit="MPa",
            scale=expected.mid_axial_stress, scale_label="the expected value",
            tolerance=SPINNING_ROD_STRESS_REL_TOL,
            basis=f"3*rho*omega^2*L^2/8, slender-rod theory away from the root; node mean over the "
                  f"{measured.mid_nodes} nodes within {SPINNING_ROD_MID_BAND_MM:g} mm of s = L/2"),
    ]
    for index, name in enumerate("yz"):
        checks.append(SpinningRodCheck(
            quantity=f"lateral reaction, frame {name}",
            measured=measured.lateral_reaction[index], expected=expected.lateral_reaction, unit="N",
            scale=reaction_scale, scale_label="|expected root reaction|",
            tolerance=SPINNING_ROD_LATERAL_REL_TOL,
            basis=f"0 for a section centred on the rod axis; measured: {reaction_source}"))
    for index, name in enumerate("xyz"):
        checks.append(SpinningRodCheck(
            quantity=f"moment of the reaction about p, frame {name}",
            measured=measured.moment_about_p[index], expected=expected.moment_about_p, unit="N mm",
            scale=moment_scale, scale_label="|expected root reaction| x L",
            tolerance=SPINNING_ROD_MOMENT_REL_TOL,
            basis="0 about p, the centre of the clamped face (from the geometry, never the run's axis "
                  "point); measured: the caller's moment of the reaction about p, resolved into the rod "
                  "frame"))
    result = SpinningRodValidationResult(
        checks=checks, expected=expected, measured=measured,
        notes=["Every check gates, each signed: the root axial reaction, the tip displacement and the "
               "mid-length stress against (measured - expected) / expected; each lateral reaction "
               "component and each moment component about p against a bound scaled by the expected root "
               "reaction. The tolerances are PROVISIONAL: set before any solve, not yet from a measured "
               "error.",
               "A passing check is evidence only about what it checked: a straight prismatic rod clamped "
               "on its end face and spinning about an axis through the centre p of that face, "
               "perpendicular to the rod. The reaction and its moment about p are the caller's; this check "
               "does not compute them. Node means are not area weighted."],
    )
    log.info("Validation: spinning rod, root reaction %s vs %.6g N, tip %s vs %.6g mm, mid stress %s vs %.6g "
             "MPa -> %s", measured.root_axial_reaction, root, measured.tip_axial_displacement,
             expected.tip_axial_displacement, measured.mid_axial_stress, expected.mid_axial_stress,
             result.status)
    return result
