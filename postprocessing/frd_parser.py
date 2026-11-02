"""
Result extraction.

CalculiX writes nodal results to a `.frd` file in a fixed-column text format.
Rather than parse that format by hand, this module uses pygccx's own reader and
converts the output into plain numpy arrays, which is the form the rest of the
pipeline works in.

No visualisation is produced. The v1 trust gate is the analytical comparison in
`validation.py`, not a picture.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from pygccx import enums
from pygccx.result_reader import FrdResult
from pygccx.tools import stress_tools

from core import run_layout
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader

log = get_logger(__name__)


def parse_node_coordinates(inp_path: Path) -> dict[int, tuple[float, float, float]]:
    """
    Read node coordinates from a CalculiX input file.

    The .frd result format carries results but not, in a form pygccx exposes,
    the node coordinates. They are taken from the .inp instead, which is the
    same numbering the solver used - reading them back from the mesh file
    would risk a different node ordering.

    Args:
        inp_path: Path to the CalculiX input file.

    Returns:
        Mapping of node id to (x, y, z).
    """
    inp_path = Path(inp_path)
    if not inp_path.is_file():
        raise PipelineError(f"CalculiX input file not found: {inp_path}")

    coordinates: dict[int, tuple[float, float, float]] = {}
    in_node_block = False

    for line in inp_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("**"):
            continue
        if stripped.startswith("*"):
            in_node_block = stripped.upper().startswith("*NODE") and \
                not stripped.upper().startswith("*NODE FILE") and \
                not stripped.upper().startswith("*NODE PRINT") and \
                not stripped.upper().startswith("*NODE OUTPUT")
            continue
        if not in_node_block:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 4:
            continue
        try:
            coordinates[int(parts[0])] = (
                float(parts[1]), float(parts[2]), float(parts[3])
            )
        except ValueError:
            continue

    if not coordinates:
        raise PipelineError(f"No node coordinates found in {inp_path}")

    log.info("Read %d node coordinates from %s", len(coordinates), inp_path.name)
    return coordinates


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
            nodal_force    (n, 3) float array, N - internal nodal forces. At a
                                  constrained node this is the reaction; at a
                                  free node it is an internal force that cancels
                                  against its neighbours, so summing over the
                                  whole model gives zero and means nothing.
            stress         (n, 6) float array, MPa, ordered xx yy zz xy yz zx
            mises          (n,)   float array, MPa
        Stress keys are absent if stress output was not requested.
        peeq           (n,)   float array, equivalent plastic strain - present
                              only when the run requested it (plastic runs).
        strain         (n, 6) float array, total strain XX YY ZZ XY YZ ZX (tensor shear) -
                              present only when the run requested it (ANALYSIS "strain").
        strain_eq      (n,)   float array, equivalent strain sqrt(2/3 dev:dev) - same condition.

    Raises:
        PipelineError: If the file has no displacement result set.
    """
    frd_path = Path(frd_path)
    if not frd_path.is_file():
        raise PipelineError(f"Result file not found: {frd_path}")

    # WINDOWS-UNTESTED [W-029]: pygccx (third-party) writes the .inp with open(filename, 'w') and reads the .frd with open(filename), both without encoding=, so on Windows they use the platform default text encoding and text-mode newline translation: verified headless on Windows Server 2025 and 2022 (T10, run 6): every line of the .inp is written CRLF and the content is ASCII, the Windows CalculiX build solves it, this pipeline parses the .frd, the .inp of the Mac's mesh has exactly the Mac's size (985327 bytes) after CRLF is converted to LF, and the results equal the Mac's; a non-ASCII folder name worked too (T13, run 8); non-ASCII text inside a material display name is untested (project and run names are limited to ASCII by the name rules) | RISK: MEDIUM | VERIFY: put a non-ASCII character in a material display name (core/materials/library) and see whether the run still finishes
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

    # Node coordinates come from the input file, so that a point-located result
    # can be found. Absent only if the .inp is missing, which is not fatal for
    # displacement-only post-processing.
    inp_path = run_layout.inp_for_frd(frd_path)
    if inp_path.is_file():
        lookup = parse_node_coordinates(inp_path)
        missing = [int(n) for n in node_ids if int(n) not in lookup]
        if missing:
            log.warning(
                "%d result node(s) have no coordinate in %s; point lookups may fail.",
                len(missing), inp_path.name,
            )
        parsed["coordinates"] = np.array(
            [lookup.get(int(n), (np.nan, np.nan, np.nan)) for n in node_ids],
            dtype=np.float64,
        )
    else:
        log.warning(
            "No %s alongside the results, so node coordinates are unavailable and "
            "point-located validation cannot run.", inp_path.name,
        )

    force_sets = result.get_result_sets_by(entity=enums.EFrdEntities.FORC)
    if force_sets:
        parsed["nodal_force"] = force_sets[-1].get_values_by_ids(
            node_ids.tolist()
        ).astype(np.float64)

    stress_sets = result.get_result_sets_by(entity=enums.EFrdEntities.STRESS)
    if stress_sets:
        stress_set = stress_sets[-1]
        stress = stress_set.get_values_by_ids(node_ids.tolist()).astype(np.float64)
        parsed["stress"] = stress
        parsed["mises"] = np.asarray(stress_tools.get_mises_stress(stress), dtype=np.float64)
    else:
        log.warning("No stress results in %s - displacement only.", frd_path.name)

    # Equivalent plastic strain: present only when the run requested PEEQ on
    # its element file (plastic runs). CalculiX writes that block under the
    # name "PE" and aliases a request for PE to PEEQ, so it is a scalar, never
    # a tensor. Absent for every elastic run, which keeps their parsed results
    # exactly as they were.
    pe_sets = result.get_result_sets_by(entity=enums.EFrdEntities.PE)
    if pe_sets:
        parsed["peeq"] = (
            pe_sets[-1].get_values_by_ids(node_ids.tolist())
            .astype(np.float64).reshape(-1)
        )

    # O1.1: total strain, present only when the run asked for it (ANALYSIS "strain" puts E on the
    # element file; CalculiX writes the block as TOSTRAIN with components EXX EYY EZZ EXY EYZ EZX,
    # the order of the STRESS block, MEASURED on a real solve). Absent for every other run, whose
    # parsed results stay exactly as they were.
    strain_sets = result.get_result_sets_by(entity=enums.EFrdEntities.TOSTRAIN)
    if strain_sets:
        strain = strain_sets[-1].get_values_by_ids(node_ids.tolist()).astype(np.float64)
        parsed["strain"] = strain
        parsed["strain_eq"] = equivalent_strain(strain)

    log.info(
        "Parsed %d nodes. Max displacement magnitude %.6g mm%s",
        len(node_ids),
        float(disp_magnitude.max()),
        f", max von Mises {float(parsed['mises'].max()):.6g} MPa" if "mises" in parsed else "",
    )
    return parsed


def equivalent_strain(strain: np.ndarray) -> np.ndarray:
    """
    Equivalent (von Mises) total strain per node from the (n, 6) tensor components
    [XX, YY, ZZ, XY, YZ, ZX] (tensor shear components, as CalculiX writes them):

        eps_eq = sqrt(2/3 * e_dev : e_dev),   e_dev = e - tr(e)/3 * I

    This is the von Mises equivalent strain with an effective Poisson ratio of 0.5 (the
    incompressible, plastic-flow convention): it needs no material constant, it equals the axial
    strain for a uniaxial incompressible state, and for an elastic uniaxial bar it is
    2/3 * (1 + nu) * eps_xx. It is NOT ccx2paraview's E_Mises, which applies the STRESS formula to
    the strain (no 2/3, i.e. (1 + nu) * eps_xx for the same bar).
    """
    e = np.asarray(strain, dtype=np.float64)
    mean = (e[:, 0] + e[:, 1] + e[:, 2]) / 3.0
    dev_sq = ((e[:, 0] - mean) ** 2 + (e[:, 1] - mean) ** 2 + (e[:, 2] - mean) ** 2
              + 2.0 * (e[:, 3] ** 2 + e[:, 4] ** 2 + e[:, 5] ** 2))
    return np.sqrt(2.0 / 3.0 * dev_sq)


def save_results(parsed: dict[str, Any], results_dir: Path,
                 material: dict[str, Any] | None = None,
                 clean_stress_text: str = "",
                 clean_result: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """
    Persist parsed results as a compressed numpy archive and a text summary.

    Returns:
        Tuple of (npz path, summary path).
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    npz_path = run_layout.parsed_results_file(results_dir)
    arrays = {k: v for k, v in parsed.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(npz_path, **arrays)

    summary_path = run_layout.results_summary_file(results_dir)
    summary_path.write_text(
        build_summary(parsed, material, clean_stress_text=clean_stress_text,
                      clean_result=clean_result),
        encoding="utf-8",
    )

    log.info("Results saved: %s, %s", npz_path.name, summary_path.name)
    return npz_path, summary_path


def _wrap(text: str, width: int = 72, indent: str = "  ") -> str:
    """Wrap a warning to the summary's width, preserving blank lines."""
    import textwrap

    blocks = []
    for paragraph in text.split("\n\n"):
        wrapped = []
        for line in paragraph.split("\n"):
            wrapped.extend(
                textwrap.wrap(line, width=width - len(indent)) or [""]
            )
        blocks.append("\n".join(indent + line for line in wrapped))
    return "\n" + "\n\n".join(blocks) + "\n"


YIELD_WARNING_FRACTION = 0.8
"""Peak stress above this fraction of yield is flagged as approaching it.

A part at 87% of yield is fine today and not fine if the load estimate was 15%
light, so the margin is worth stating rather than leaving the reader to divide
two numbers themselves."""


PEEQ_YIELDED_THRESHOLD = 1e-6
"""PROVISIONAL. A maximum equivalent plastic strain at or below this means the
part did not yield. The solver writes exactly zero for an elastic point, so this
only absorbs file rounding. Recorded as a placeholder, not derived."""

PEEQ_CURVE_LIMIT_REL_TOL = 1e-3
"""PROVISIONAL. Plastic strain is extrapolated from integration points to nodes,
so a nodal value can overshoot slightly. A maximum within this fraction above
the last strain on the material's curve is not flagged as beyond the curve.
Recorded as a placeholder, not derived."""


def plastic_status(parsed: dict[str, Any],
                   material: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Structured status of a plastic result, or None when the material has no
    plasticity curve. PURE DATA: no prose, every value a plain number, bool,
    string or None, so an automated caller never has to parse a sentence.

    "state" is one of "elastic", "yielded", "beyond_curve", "peeq_unavailable"
    (see plastic_narrative() for what each means in words). "passed" is True
    for "elastic" and "yielded" and False otherwise.
    """
    if material is None or not material_loader.has_plasticity(material):
        return None

    curve = material[material_loader.PLASTICITY_KEY]["hardening_curve"]
    perfectly_plastic = len(curve) == 1
    initial_yield = float(curve[0]["true_stress"])
    curve_limit = None if perfectly_plastic else float(curve[-1]["plastic_strain"])
    peak_mises = float(np.max(parsed["mises"])) if "mises" in parsed else None

    max_peeq = None
    nodes_yielded = None
    nodes_total = None
    peeq = parsed.get("peeq")
    if peeq is None or np.size(peeq) == 0 or not np.all(np.isfinite(peeq)):
        state = "peeq_unavailable"
    else:
        peeq = np.asarray(peeq, dtype=np.float64)
        max_peeq = float(np.max(peeq))
        nodes_total = int(peeq.size)
        nodes_yielded = int(np.count_nonzero(peeq > PEEQ_YIELDED_THRESHOLD))
        if max_peeq <= PEEQ_YIELDED_THRESHOLD:
            state = "elastic"
        elif (curve_limit is not None
              and max_peeq > curve_limit * (1.0 + PEEQ_CURVE_LIMIT_REL_TOL)):
            state = "beyond_curve"
        else:
            state = "yielded"

    return {
        "state": state,
        "passed": state in ("elastic", "yielded"),
        "max_peeq": max_peeq,
        "curve_limit_peeq": curve_limit,
        "perfectly_plastic": perfectly_plastic,
        "initial_yield_mpa": initial_yield,
        "peak_mises_mpa": peak_mises,
        "nodes_yielded": nodes_yielded,
        "nodes_total": nodes_total,
    }


def plastic_narrative(status: dict[str, Any]) -> tuple[str, str]:
    """(headline, detail) in plain English for a plastic_status() dict. Prose
    assembled FROM the data; never a source of it."""
    state = status["state"]
    initial_yield = status["initial_yield_mpa"]
    peak = status["peak_mises_mpa"]
    peak_text = f"{peak:.6g} MPa" if peak is not None else "not available"

    if state == "peeq_unavailable":
        return (
            "PLASTIC MATERIAL - PLASTIC STRAIN NOT AVAILABLE",
            "This material has a plasticity curve, but no plastic-strain result "
            "was found in these results, so it cannot be established whether or "
            "how far the part has yielded. Treat the result as unverified.",
        )

    max_peeq = status["max_peeq"]
    if state == "elastic":
        return (
            "No yielding: the part stayed elastic.",
            f"Peak von Mises stress is {peak_text} against an initial yield of "
            f"{initial_yield:g} MPa, and the equivalent plastic strain is zero "
            f"everywhere. The plastic material behaved elastically in this run.",
        )

    if state == "beyond_curve":
        return (
            "*** PAST THE END OF THE HARDENING CURVE ***   RESULT NOT VALID",
            f"Peak equivalent plastic strain is {max_peeq:.4g}, beyond the last "
            f"strain the material's curve defines ({status['curve_limit_peeq']:g}). "
            f"Past that point the solver holds the stress constant instead of "
            f"following any material data, so stresses and displacements where "
            f"this happens are not valid. Extend the curve with data, reduce the "
            f"load, or choose a different material.",
        )

    coverage = (
        "The material is perfectly plastic, so stress is capped at the yield and "
        "plastic strain is not bounded by any curve."
        if status["perfectly_plastic"]
        else f"The curve covers plastic strain up to {status['curve_limit_peeq']:g}."
    )
    return (
        "PLASTIC RESULT: the part has yielded.",
        f"Peak equivalent plastic strain is {max_peeq:.4g} "
        f"({status['nodes_yielded']} of {status['nodes_total']} nodes yielded); "
        f"peak von Mises stress is {peak_text} against an initial yield of "
        f"{initial_yield:g} MPa. {coverage}",
    )


def plastic_banner(status: dict[str, Any]) -> str:
    """The last-thing-on-screen banner for a plastic result. Empty for the
    "elastic" state, for the same reason the elastic banner stays quiet when
    all is well: a banner on every run trains the reader to ignore it."""
    if status["state"] == "elastic":
        return ""
    import textwrap

    headline, detail = plastic_narrative(status)
    rule = "=" * 70
    body = "\n".join(
        textwrap.wrap(detail, width=66, initial_indent="  ", subsequent_indent="  ")
    )
    return f"{rule}\n  {headline}\n{body}\n{rule}"


def write_plasticity_report(parsed: dict[str, Any], material: dict[str, Any],
                            results_dir: Path) -> dict[str, Any]:
    """
    Write results/plasticity_report.json (structured, machine-readable, the
    plasticity counterpart of solve_report.json) and return the status dict.
    Raises PipelineError for a material with no plasticity curve - it is only
    ever called for a plastic run.
    """
    status = plastic_status(parsed, material)
    if status is None:
        raise PipelineError(
            "write_plasticity_report was called for a material with no plasticity curve."
        )
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    run_layout.plasticity_report_file(results_dir).write_text(
        json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return status


def check_yield(parsed: dict[str, Any], material: dict[str, Any],
                clean_result: dict[str, Any] | None = None) -> str:
    """
    Compare peak von Mises stress against the material's yield strength.

    WHY THIS MATTERS
    ----------------
    Linear-elastic analysis assumes the material never yields. Past the yield
    point that assumption is false, the stiffness the solver used is wrong, and
    every displacement and stress in the result is wrong with it.

    Nothing about the solve fails when this happens. CalculiX has no idea what
    the material's yield strength is - it was given a modulus and a Poisson's
    ratio and nothing else - so it computes a perfectly self-consistent answer
    to a question that does not describe reality.

    The result is REPORTED rather than refused. Seeing how far past yield a
    design is can be exactly what you wanted to know before changing it.

    Args:
        parsed: Output of `parse_frd`, containing von Mises stress.
        material: Material definition, which may or may not record a yield
            strength.

    Returns:
        A block of text for the summary. Empty if there is nothing to say.
    """
    # A material with a plasticity curve is judged on its plastic strain, not
    # by comparing stress with yield: exceeding the INITIAL yield is the whole
    # point of a plastic analysis, not a reason to call the result invalid.
    plastic = plastic_status(parsed, material)
    if plastic is not None:
        headline, detail = plastic_narrative(plastic)
        return _wrap(f"{headline}\n{detail}")

    if "mises" not in parsed:
        return ""

    peak = float(np.max(parsed["mises"]))
    yield_strength = material.get("yield_strength")
    name = material.get("display_name", material.get("name", "the material"))

    if yield_strength is None:
        return _wrap(
            "Yield strength is not recorded for this material, so no check was made "
            "on whether the part has yielded. Linear-elastic analysis is only valid "
            "below yield."
        )

    yield_strength = float(yield_strength)
    ratio = peak / yield_strength

    if ratio >= 1.0:
        verdict = yield_verdict(parsed, material, clean_result)
        if verdict["kind"] == "artefact":
            return _wrap(
                f"*** YIELD EXCEEDED AT A BOUNDARY CONDITION ONLY - LIKELY AN "
                f"ARTEFACT ***\n"
                f"{name} yields at {yield_strength:g} MPa. The whole-model peak is "
                f"{ratio:.2f}x that ({verdict['peak']:.6g} MPa at node "
                f"{verdict['peak_node']}), but the peak away from constraints is "
                f"only {verdict['clean_peak']:.6g} MPa at node "
                f"{verdict['clean_node']}, below yield.\n"
                f"\n"
                f"The exceedance is likely a boundary-condition artefact (a stress "
                f"concentration at a constraint, mesh-dependent). The result is NOT "
                f"rejected and the exit code stays 0, but check the location of the "
                f"whole-model peak before relying on it."
            )
        basis = ("the peak away from constraints is "
                 f"{verdict['clean_peak']:.6g} MPa ({verdict['clean_peak'] / yield_strength:.2f}x)"
                 if verdict["clean_peak"] is not None else
                 "no peak away from constraints is available to say otherwise")
        return _wrap(
            f"*** EXCEEDS YIELD ***\n"
            f"{name} yields at {yield_strength:g} MPa. Peak stress is {ratio:.2f}x "
            f"that, and {basis}.\n"
            f"\n"
            f"Linear-elastic analysis assumes the material never yields. Past that "
            f"point the assumption is false and THIS RESULT IS NOT VALID - not the "
            f"stresses, and not the displacements either, since the part is no longer "
            f"as stiff as the solver assumed.\n"
            f"\n"
            f"Reduce the load, change the material or the section, or use an analysis "
            f"that models plasticity."
        )

    if ratio >= YIELD_WARNING_FRACTION:
        return _wrap(
            f"APPROACHING YIELD\n"
            f"{name} yields at {yield_strength:g} MPa. Peak stress is {ratio:.2f}x "
            f"that, leaving {(1 - ratio) * 100:.0f}% margin. The result is valid, but "
            f"a load estimate low by more than that margin would put the part past "
            f"yield."
        )

    return _wrap(
        f"Peak stress is {ratio:.2f}x the {yield_strength:g} MPa yield strength of "
        f"{name}, so the part is comfortably elastic and the linear assumption holds."
    )


def yield_verdict(parsed: dict[str, Any], material: dict[str, Any] | None,
                  clean_result: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """
    Classify an ELASTIC run's yield exceedance. None when there is none (plastic
    material, no yield strength, whole-model peak below yield).

    Otherwise a dict with "kind":
        "invalid"   the clean peak (away from constraints) is at or above yield,
                    or no clean peak is available: THE RESULT IS NOT VALID.
        "artefact"  only the whole-model peak is at or above yield; the clean
                    peak is below it: likely a boundary-condition artefact.
    plus peak, peak_node, yield_strength, clean_peak and clean_node (None when
    no clean peak exists). A clean peak "exists" when clean_result is not None
    and not all_excluded. Banner, summary and exit code all use this one function.
    """
    if material is None or "mises" not in parsed:
        return None
    if plastic_status(parsed, material) is not None:
        return None
    yield_strength = material.get("yield_strength")
    if yield_strength is None:
        return None
    yield_strength = float(yield_strength)
    mises = parsed["mises"]
    idx = int(np.argmax(mises))
    peak = float(mises[idx])
    if peak / yield_strength < 1.0:
        return None
    clean_peak = clean_node = None
    if clean_result is not None and not clean_result.get("all_excluded"):
        value = clean_result.get("peak_clean")
        if value is not None and not np.isnan(value):
            clean_peak = float(value)
            clean_node = clean_result.get("peak_clean_node")
    kind = "artefact" if (clean_peak is not None and clean_peak < yield_strength) else "invalid"
    node_ids = parsed.get("node_ids")
    return {"kind": kind, "peak": peak,
            "peak_node": int(node_ids[idx]) if node_ids is not None else None,
            "yield_strength": yield_strength,
            "clean_peak": clean_peak, "clean_node": clean_node}


def yield_exceeded(parsed: dict[str, Any], material: dict[str, Any] | None,
                   clean_result: dict[str, Any] | None = None) -> bool:
    """True (exit code 2) for an elastic run whose yield exceedance is NOT a
    likely boundary-condition artefact: the clean peak is at or above yield, or
    no clean peak is available. See yield_verdict."""
    verdict = yield_verdict(parsed, material, clean_result)
    return verdict is not None and verdict["kind"] == "invalid"


def yield_artefact(parsed: dict[str, Any], material: dict[str, Any] | None,
                   clean_result: dict[str, Any] | None = None) -> bool:
    """True for the informational case: only the whole-model peak exceeds yield."""
    verdict = yield_verdict(parsed, material, clean_result)
    return verdict is not None and verdict["kind"] == "artefact"


def yield_banner(parsed: dict[str, Any], material: dict[str, Any] | None,
                 clean_result: dict[str, Any] | None = None) -> str:
    """
    A short, unmissable headline about yield, for printing LAST.

    The full explanation belongs beside the stress figure in the summary. But a
    summary is followed by validation output, log lines and next-step hints, and
    a warning that matters is no use several screens up. This is the one-line
    version, printed as the final thing on screen.

    Returns an empty string when the part is comfortably elastic - a banner
    every single run would train the reader to ignore it, which is exactly what
    a warning must not do.
    """
    if material is None:
        return ""
    plastic = plastic_status(parsed, material)
    if plastic is not None:
        return plastic_banner(plastic)
    if "mises" not in parsed:
        return ""

    yield_strength = material.get("yield_strength")
    if yield_strength is None:
        return ""

    peak = float(np.max(parsed["mises"]))
    ratio = peak / float(yield_strength)
    if ratio < YIELD_WARNING_FRACTION:
        return ""

    name = material.get("display_name", material.get("name", "the material"))
    rule = "=" * 70

    if ratio >= 1.0:
        verdict = yield_verdict(parsed, material, clean_result)
        if verdict["kind"] == "artefact":
            return (
                f"{rule}\n"
                f"  *** YIELD EXCEEDED AT A BOUNDARY CONDITION ONLY ***\n"
                f"  LIKELY A BOUNDARY-CONDITION ARTEFACT - exit code stays 0\n"
                f"  Whole-model peak {peak:.6g} MPa ({ratio:.2f}x yield) at node "
                f"{verdict['peak_node']}.\n"
                f"  Peak away from constraints {verdict['clean_peak']:.6g} MPa at node "
                f"{verdict['clean_node']},\n"
                f"  below the {float(yield_strength):g} MPa yield of {name}.\n"
                f"{rule}"
            )
        return (
            f"{rule}\n"
            f"  *** EXCEEDS YIELD ***   THIS RESULT IS NOT VALID\n"
            f"  Peak {peak:.6g} MPa is {ratio:.2f}x the {float(yield_strength):g} MPa "
            f"yield of\n  {name}.\n"
            f"{rule}"
        )

    return (
        f"{rule}\n"
        f"  APPROACHING YIELD\n"
        f"  Peak {peak:.6g} MPa is {ratio:.2f}x the {float(yield_strength):g} MPa "
        f"yield of\n  {name}. {(1 - ratio) * 100:.0f}% margin remains.\n"
        f"{rule}"
    )


def build_summary(parsed: dict[str, Any], material: dict[str, Any] | None = None,
                   clean_stress_text: str = "",
                   clean_result: dict[str, Any] | None = None) -> str:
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
        ]
        if clean_stress_text:
            lines.append(clean_stress_text)
        if material is not None:
            lines.append(check_yield(parsed, material, clean_result).rstrip("\n"))
        lines += [
            "",
            "Note: stress within roughly one characteristic dimension of a loaded or",
            "constrained face is a local artefact of how the boundary condition is",
            "applied, not a physical result. v1 uses a uniform mesh with no local",
            "refinement, so peak stress at those locations is mesh-dependent.",
        ]

    return "\n".join(lines) + "\n"
