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


def validate_cantilever_udl(
    parsed: dict[str, Any],
    face_node_ids: list[int],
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
        face_node_ids: Node ids of the free end face, where deflection is measured.
        analytical_spec: Dictionary with `pressure`, `length`, `width`, `height`
            and `direction` (0/1/2).
        material: Material definition dictionary.
        tolerance: Relative tolerance against the Euler-Bernoulli prediction.

    Returns:
        A `ValidationResult`.
    """
    direction = int(analytical_spec["direction"])
    signed = measure_face_deflection(parsed, face_node_ids, direction)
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
    face_node_ids: list[int],
    analytical_spec: dict[str, Any],
    material: dict[str, Any],
    tolerance: float = cfg.VALIDATION_REL_TOL,
) -> ValidationResult:
    """
    Compare simulated tip deflection against the cantilever closed-form solution.

    Args:
        parsed: Output of `frd_parser.parse_frd`.
        face_node_ids: Node ids of the loaded end face.
        analytical_spec: Dictionary with `force`, `length`, `width`, `height`
            and `direction` (0/1/2).
        material: Material definition dictionary.
        tolerance: Relative tolerance against the Euler-Bernoulli prediction.

    Returns:
        A `ValidationResult`.
    """
    direction = int(analytical_spec["direction"])
    simulated = abs(measure_face_deflection(parsed, face_node_ids, direction))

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
