"""
Result extraction.

CalculiX writes nodal results to a `.frd` file in a fixed-column text format.
Rather than parse that format by hand, this module uses pygccx's own reader and
converts the output into plain numpy arrays, which is the form the rest of the
pipeline works in.

No visualisation is produced. The v1 trust gate is the analytical comparison in
`validation.py`, not a picture.
"""

from pathlib import Path
from typing import Any

import numpy as np
from pygccx import enums
from pygccx.result_reader import FrdResult
from pygccx.tools import stress_tools

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)


def parse_frd(frd_path: Path) -> dict[str, Any]:
    """
    Read a CalculiX .frd file into numpy arrays.

    Args:
        frd_path: Path to the result file.

    Returns:
        Dictionary with:
            node_ids       (n,)   int array
            displacement   (n, 3) float array, mm
            disp_magnitude (n,)   float array, mm
            stress         (n, 6) float array, MPa, ordered xx yy zz xy yz zx
            mises          (n,)   float array, MPa
        Stress keys are absent if stress output was not requested.

    Raises:
        PipelineError: If the file has no displacement result set.
    """
    frd_path = Path(frd_path)
    if not frd_path.is_file():
        raise PipelineError(f"Result file not found: {frd_path}")

    result = FrdResult.from_file(str(frd_path))

    disp_sets = result.get_result_sets_by(entity=enums.EFrdEntities.DISP)
    if not disp_sets:
        raise PipelineError(
            f"{frd_path} contains no displacement results. The solver ran but wrote "
            f"nothing usable - check the solver log."
        )

    disp_set = disp_sets[-1]  # final increment
    node_ids = np.array(sorted(disp_set.values.keys()), dtype=np.int64)
    displacement = disp_set.get_values_by_ids(node_ids.tolist()).astype(np.float64)
    disp_magnitude = np.linalg.norm(displacement, axis=1)

    parsed: dict[str, Any] = {
        "node_ids": node_ids,
        "displacement": displacement,
        "disp_magnitude": disp_magnitude,
        "step_time": float(disp_set.step_time),
    }

    stress_sets = result.get_result_sets_by(entity=enums.EFrdEntities.STRESS)
    if stress_sets:
        stress_set = stress_sets[-1]
        stress = stress_set.get_values_by_ids(node_ids.tolist()).astype(np.float64)
        parsed["stress"] = stress
        parsed["mises"] = np.asarray(stress_tools.get_mises_stress(stress), dtype=np.float64)
    else:
        log.warning("No stress results in %s - displacement only.", frd_path.name)

    log.info(
        "Parsed %d nodes. Max displacement magnitude %.6g mm%s",
        len(node_ids),
        float(disp_magnitude.max()),
        f", max von Mises {float(parsed['mises'].max()):.6g} MPa" if "mises" in parsed else "",
    )
    return parsed


def save_results(parsed: dict[str, Any], results_dir: Path) -> tuple[Path, Path]:
    """
    Persist parsed results as a compressed numpy archive and a text summary.

    Returns:
        Tuple of (npz path, summary path).
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    npz_path = results_dir / "parsed_results.npz"
    arrays = {k: v for k, v in parsed.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(npz_path, **arrays)

    summary_path = results_dir / "summary.txt"
    summary_path.write_text(build_summary(parsed), encoding="utf-8")

    log.info("Results saved: %s, %s", npz_path.name, summary_path.name)
    return npz_path, summary_path


def build_summary(parsed: dict[str, Any]) -> str:
    """Produce a plain-text summary of maxima and their locations."""
    node_ids = parsed["node_ids"]
    displacement = parsed["displacement"]
    magnitude = parsed["disp_magnitude"]

    idx_max = int(np.argmax(magnitude))
    lines = [
        "RESULT SUMMARY",
        "=" * 60,
        "Unit system: mm-N-MPa-t",
        f"Nodes: {len(node_ids)}",
        "",
        "DISPLACEMENT",
        "-" * 60,
        f"Max magnitude      : {magnitude[idx_max]:.6g} mm at node {node_ids[idx_max]}",
        f"  components (x,y,z): "
        f"{displacement[idx_max, 0]:.6g}, "
        f"{displacement[idx_max, 1]:.6g}, "
        f"{displacement[idx_max, 2]:.6g}",
        f"Max |ux|           : {np.abs(displacement[:, 0]).max():.6g} mm",
        f"Max |uy|           : {np.abs(displacement[:, 1]).max():.6g} mm",
        f"Max |uz|           : {np.abs(displacement[:, 2]).max():.6g} mm",
    ]

    if "mises" in parsed:
        mises = parsed["mises"]
        idx_stress = int(np.argmax(mises))
        lines += [
            "",
            "STRESS",
            "-" * 60,
            f"Max von Mises      : {mises[idx_stress]:.6g} MPa at node {node_ids[idx_stress]}",
            "",
            "Note: stress within roughly one characteristic dimension of a loaded or",
            "constrained face is a local artefact of how the boundary condition is",
            "applied, not a physical result. v1 uses a uniform mesh with no local",
            "refinement, so peak stress at those locations is mesh-dependent.",
        ]

    return "\n".join(lines) + "\n"
