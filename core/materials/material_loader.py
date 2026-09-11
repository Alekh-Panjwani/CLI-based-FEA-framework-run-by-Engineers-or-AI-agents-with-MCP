"""
Material library loader.

Materials are referenced by name from a run configuration and resolved against
the local JSON library. Property values are never written inline in a run
config: that would make two runs silently incomparable and would leave no
traceable record of where a number came from.

See `sources.md` for the provenance of every value in the library.
"""

import json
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

    log.info(
        "Loaded material '%s' (%s): E = %.4g MPa, nu = %.4g",
        name,
        data.get("display_name", name),
        data["youngs_modulus"],
        poisson,
    )
    return data
