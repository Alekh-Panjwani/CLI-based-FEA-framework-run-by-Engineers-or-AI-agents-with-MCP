"""
Material library loader.

Materials are referenced by name from a run configuration and resolved against
the local JSON library. Property values are never written inline in a run
config: that would make two runs silently incomparable and would leave no
traceable record of where a number came from.

See `sources.md` for the provenance of every value in the library.
"""

import json
import math
from pathlib import Path
from typing import Any

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

LIBRARY_DIR = Path(__file__).parent / "library"

REQUIRED_FIELDS = (
    "name",
    "unit_system",
    "youngs_modulus",
    "poissons_ratio",
)

# Optional plasticity block. A material that carries this key declares a
# von Mises isotropic hardening curve. The block is validated strictly: a
# malformed curve would otherwise reach the solver and produce a confident,
# incorrect result.
PLASTICITY_KEY = "plasticity"
PLASTICITY_BLOCK_KEYS = ("model", "stress_measure", "strain_measure", "hardening_curve")
PLASTICITY_MODEL = "von_mises_isotropic"
PLASTICITY_STRESS_MEASURE = "true"
PLASTICITY_STRAIN_MEASURE = "equivalent_plastic_logarithmic"
CURVE_POINT_KEYS = ("plastic_strain", "true_stress")


# Optional density, in tonne/mm^3 (the pipeline's mm-N-MPa-tonne unit system).
# Validated whenever present; REQUIRED only for runs with gravity
# (require_density). PROVISIONAL range: steel is 7.85e-9, water 1e-9, and the
# lightest and heaviest engineering solids sit well inside 1e-12 .. 1e-7. The
# usual mistake is the kg/m^3 number (7850), which is ~1e12 times too large.
DENSITY_KEY = "density"
DENSITY_MIN = 1e-12  # PROVISIONAL (tonne/mm^3), exclusive
DENSITY_MAX = 1e-7   # PROVISIONAL (tonne/mm^3), exclusive


def has_plasticity(material: dict[str, Any]) -> bool:
    """Return True when a loaded material declares a plasticity block."""
    return PLASTICITY_KEY in material


def _is_real_number(value: Any) -> bool:
    """True for a finite int or float. A bool is rejected explicitly, since
    bool is a subclass of int in Python."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_plasticity(name: str, data: dict[str, Any]) -> None:
    """
    Validate the plasticity block of material `name`. Called only when the
    block is present. Raises PipelineError on the first problem found.

    The curve is the von Mises TRUE stress against EQUIVALENT PLASTIC
    LOGARITHMIC strain, first point at exactly zero plastic strain (first
    yielding). A single-point curve is legal and means perfect plasticity.
    """
    block = data[PLASTICITY_KEY]
    if not isinstance(block, dict):
        raise PipelineError(
            f"Material '{name}': the '{PLASTICITY_KEY}' block must be a JSON object."
        )

    unknown = sorted(set(block) - set(PLASTICITY_BLOCK_KEYS))
    if unknown:
        raise PipelineError(
            f"Material '{name}': the '{PLASTICITY_KEY}' block has unknown key(s): "
            f"{', '.join(unknown)}. Allowed keys: {', '.join(PLASTICITY_BLOCK_KEYS)}."
        )
    missing = [key for key in PLASTICITY_BLOCK_KEYS if key not in block]
    if missing:
        raise PipelineError(
            f"Material '{name}': the '{PLASTICITY_KEY}' block is missing key(s): "
            f"{', '.join(missing)}."
        )

    for key, expected in (
        ("model", PLASTICITY_MODEL),
        ("stress_measure", PLASTICITY_STRESS_MEASURE),
        ("strain_measure", PLASTICITY_STRAIN_MEASURE),
    ):
        if block[key] != expected:
            raise PipelineError(
                f"Material '{name}': '{key}' must be '{expected}' (the only "
                f"supported value), got {block[key]!r}."
            )

    curve = block["hardening_curve"]
    if not isinstance(curve, list) or not curve:
        raise PipelineError(
            f"Material '{name}': 'hardening_curve' must be a non-empty list of points."
        )

    strains: list[float] = []
    stresses: list[float] = []
    for index, point in enumerate(curve, start=1):
        label = f"Material '{name}': hardening_curve point {index}"
        if not isinstance(point, dict):
            raise PipelineError(f"{label} must be an object.")
        if set(point) != set(CURVE_POINT_KEYS):
            raise PipelineError(
                f"{label} must have exactly the keys "
                f"{', '.join(CURVE_POINT_KEYS)}, got {', '.join(sorted(point)) or 'none'}."
            )
        for key in CURVE_POINT_KEYS:
            if not _is_real_number(point[key]):
                raise PipelineError(
                    f"{label}: '{key}' must be a finite number, got {point[key]!r}."
                )
        strains.append(float(point["plastic_strain"]))
        stresses.append(float(point["true_stress"]))

    if strains[0] != 0.0:
        raise PipelineError(
            f"Material '{name}': the hardening curve must start at a plastic_strain "
            f"of exactly 0.0 (first yielding), got {strains[0]!r}. If the strain and "
            f"stress columns are swapped, swap them back."
        )
    for index in range(1, len(strains)):
        if not strains[index] > strains[index - 1]:
            raise PipelineError(
                f"Material '{name}': plastic_strain must be strictly increasing, but "
                f"point {index + 1} ({strains[index]!r}) does not exceed point {index} "
                f"({strains[index - 1]!r})."
            )
        if stresses[index] < stresses[index - 1]:
            raise PipelineError(
                f"Material '{name}': true_stress must not decrease along the curve "
                f"(softening is not supported), but point {index + 1} "
                f"({stresses[index]!r}) is below point {index} ({stresses[index - 1]!r})."
            )
    if not all(stress > 0.0 for stress in stresses):
        raise PipelineError(
            f"Material '{name}': every true_stress must be positive."
        )

    yield_strength = data.get("yield_strength")
    if yield_strength is not None:
        if not _is_real_number(yield_strength) or not math.isclose(
            float(yield_strength), stresses[0], rel_tol=1e-9, abs_tol=0.0
        ):
            raise PipelineError(
                f"Material '{name}': yield_strength ({yield_strength!r}) does not "
                f"equal the first hardening_curve point's true_stress ({stresses[0]!r}). "
                f"The two must agree, or remove yield_strength."
            )


def _validate_density(name: str, data: dict[str, Any]) -> None:
    """Validate the optional density of material `name` (called only when the
    key is present). The range is PROVISIONAL."""
    rho = data[DENSITY_KEY]
    if not _is_real_number(rho) or not DENSITY_MIN < float(rho) < DENSITY_MAX:
        raise PipelineError(
            f"Material '{name}': density must be a finite number in tonne/mm^3 "
            f"between {DENSITY_MIN:g} and {DENSITY_MAX:g} (PROVISIONAL range; "
            f"steel is 7.85e-9), got {rho!r}. A value such as 7850 is the "
            f"kg/m^3 figure: divide by 1e12 to get tonne/mm^3."
        )


def require_density(material: dict[str, Any]) -> float:
    """
    Return the density (tonne/mm^3) of a loaded material, refusing a material
    without one. Density is required for runs with a body load (gravity, and
    since G7.1.2.a a centrifugal load) and for modal runs (whose set-up and
    pre-solve rule checks it first, in modal words); materials stay valid
    without it for every other run.

    The value is checked by the SAME function load_material uses
    (_validate_density: finite, and inside the PROVISIONAL range), so a
    hand-built material dict (build_model, a spec) is refused exactly like a
    material file, e.g. 7850 (kg/m^3) is refused.

    Raises:
        PipelineError: If the material has no density, or an invalid one.
    """
    if DENSITY_KEY not in material:
        raise PipelineError(
            f"Material '{material.get('name', '?')}' has no density, and density "
            f"is required for a run with gravity or a centrifugal load. Add "
            f"\"density\" (tonne/mm^3, e.g. 7.85e-9 for steel) to the material "
            f"file, or choose a material that has one."
        )
    _validate_density(material.get("name", "?"), material)
    return float(material[DENSITY_KEY])


def available_materials() -> list[str]:
    """Return the names of every material JSON file in the library."""
    return sorted(p.stem for p in LIBRARY_DIR.glob("*.json"))


def load_material(name: str) -> dict[str, Any]:
    """
    Load a material by name and validate it.

    Validation is deliberately strict. A material with a missing modulus or a
    declared unit system that disagrees with the pipeline will solve happily and
    return a wrong answer, so both are treated as hard failures.

    Args:
        name: Material name, matching a filename in the library (e.g. "ss304").

    Returns:
        The material definition as a dictionary.

    Raises:
        PipelineError: If the material is missing, malformed, or declares a
            different unit system to the pipeline.
    """
    path = LIBRARY_DIR / f"{name}.json"
    if not path.is_file():
        raise PipelineError(
            f"Material '{name}' not found in {LIBRARY_DIR}. "
            f"Available materials: {', '.join(available_materials()) or 'none'}"
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Material file {path} is not valid JSON: {exc}") from exc

    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise PipelineError(
            f"Material file {path} is missing required field(s): {', '.join(missing)}"
        )

    if data["unit_system"] != cfg.UNIT_SYSTEM:
        raise PipelineError(
            f"Material '{name}' declares unit system '{data['unit_system']}' but the "
            f"pipeline is configured for '{cfg.UNIT_SYSTEM}'. Refusing to solve: a unit "
            f"mismatch produces a plausible-looking but incorrect result."
        )

    if data["name"] != name:
        raise PipelineError(
            f"Material file {path} declares name '{data['name']}' which does not match "
            f"its filename '{name}'."
        )

    if not (0.0 < float(data["youngs_modulus"])):
        raise PipelineError(f"Material '{name}' has a non-positive Young's modulus.")

    poisson = float(data["poissons_ratio"])
    if not (-1.0 < poisson < 0.5):
        raise PipelineError(
            f"Material '{name}' has Poisson's ratio {poisson}, outside the physically "
            f"admissible range for an isotropic solid (-1.0 < nu < 0.5)."
        )

    if DENSITY_KEY in data:
        _validate_density(name, data)

    if PLASTICITY_KEY in data:
        _validate_plasticity(name, data)

    log.info(
        "Loaded material '%s' (%s): E = %.4g MPa, nu = %.4g",
        name,
        data.get("display_name", name),
        data["youngs_modulus"],
        poisson,
    )
    if PLASTICITY_KEY in data:
        curve = data[PLASTICITY_KEY]["hardening_curve"]
        log.info(
            "Material '%s' declares plasticity: %d hardening point(s)%s",
            name,
            len(curve),
            " (perfectly plastic)" if len(curve) == 1 else "",
        )
    return data
