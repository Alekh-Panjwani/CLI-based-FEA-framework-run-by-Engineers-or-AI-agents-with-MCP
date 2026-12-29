"""
Results report generation.

Builds a standalone HTML report and a mirrored JSON data file from a run's
already-computed results - triggered by the existing "View results" action
(the same point the interactive PyVista window already opens from), not by
`fea run` itself.

Nothing here computes a new result. Every number comes from files the
pipeline already wrote when the run was solved (summary.txt, equilibrium.txt,
validation.txt, run_config.py) or from re-reading the same .frd file
frd_parser.parse_frd() already knows how to read - the same deterministic
function `run.py` itself calls, so the numbers are guaranteed to match.

DATA / NARRATIVE SEPARATION
----------------------------
Every section that carries explanatory text splits its section data into two
sub-objects, never merged:

    "data":      pure numbers/booleans, directly read or computed - ground
                 truth, trustworthy regardless of the prose next to it.
    "narrative": a headline sentence plus a longer detail paragraph -
                 human-readable text ASSEMBLED from that data by this
                 module. If this module's prose-generation logic ever has a
                 bug, that must never contaminate or be indistinguishable
                 from "data".

SECTION STRUCTURE
------------------
The report is built as an ordered list of section objects, each responsible
for its own title and its own HTML fragment. A future prompt adds a new
section by writing one more pair of (data_fn, html_fn) functions and
appending an entry to SECTION_BUILDERS below - no existing section's code
needs to change. The JSON file mirrors the same underlying data (not the
rendered HTML) under one key per section, built by the same functions the
HTML sections use.
"""

import html
import json
import re
import webbrowser
from pathlib import Path
from typing import Any

from core import run_layout
from core.logging_setup import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Reading back what the run already produced
# --------------------------------------------------------------------------- #

def _load_run_config(run_dir: Path) -> Any:
    """Load run_config.py as a module, the same way run.py itself does."""
    from core.config_loader import load_config_module

    config_path = run_layout.config_file(run_dir)
    if not config_path.is_file():
        return None
    return load_config_module(config_path, "_report_run_config")


def _current_mesh_element_size(run_dir: Path) -> float | None:
    """
    Read a run's element size from its tracked mesh state
    (meshing.mesh_run_state), not from run_config.py - that file no longer
    carries ELEMENT_SIZE at all (Part 2 of the mesh-menu restructure: a
    run's mesh, including its size, is owned exclusively by the "Mesh
    (Create/Edit)" menu).
    """
    from meshing import mesh_run_state

    state = mesh_run_state.load_built_state(run_dir)
    return float(state["element_size"]) if state else None


def _read_text(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


_NUMBER = r"[-+]?\d[\d.eE+-]*"


def _find_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def _find_vector(label: str, text: str) -> list[float] | None:
    """Parse a '<label>    (   1.23,   -4.5,   6.7e-02) UNIT' line."""
    match = re.search(
        rf"{re.escape(label)}\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)",
        text,
    )
    if not match:
        return None
    return [float(match.group(i)) for i in (1, 2, 3)]


AXES = {1: "x", 2: "y", 3: "z"}


def _describe_constraint(entry: dict) -> str:
    if "value" in entry:     # L2.2: a prescribed displacement is never described as a support
        from solving.displacement_options import describe_entry
        return describe_entry(entry)
    dof = entry["dof"]
    if len(dof) == 3:
        return "fully fixed"
    labels = "".join(AXES[d] for d in dof)
    return f"held in {labels} only"


def _describe_load(entry: dict) -> str:
    if entry["type"] == "force":
        vector = entry["vector"]
        axis = next((AXES[i + 1] for i, v in enumerate(vector) if v), "?")
        magnitude = next((v for v in vector if v), 0.0)
        return f"{abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}"
    return f"{entry['magnitude']:g} MPa pressure"


def _describe_gravity(raw: Any) -> str | None:
    """One line for the run's GRAVITY block (L1.2), or None when the run has none."""
    if raw is None:
        return None
    from solving.gravity_options import parse_gravity
    gravity = parse_gravity(raw)
    direction = ", ".join(f"{v:.6g}" for v in gravity.unit_direction)
    return f"direction ({direction}), g = {gravity.g:g} mm/s^2 (self-weight on the whole body)"


def _describe_centrifugal(raw: Any) -> dict[str, Any] | None:
    """G7.1.2.f (PLAN R10, Amendment A1): the run's CENTRIFUGAL block for the run summary, or None
    when the run has none: the keys of solving.centrifugal_options.summary_record (speed and unit as
    entered, omega in rad/s, axis_point in mm, unit_direction) and `description`, one line by
    centrifugal_options.describe_line with READBACK_DIGITS significant digits and the scope. Omega and
    the unit direction are the block's own parser's (parse_centrifugal); nothing is converted here. A
    block the parser refuses raises its PipelineError, as a GRAVITY block does in _describe_gravity."""
    if raw is None:
        return None
    from solving import centrifugal_options
    options = centrifugal_options.parse_centrifugal(raw)
    line = centrifugal_options.describe_line(options, centrifugal_options.READBACK_DIGITS)
    return {**centrifugal_options.summary_record(options),
            "description": f"{line} ({centrifugal_options.SCOPE})"}


# --------------------------------------------------------------------------- #
# RUN SUMMARY
# --------------------------------------------------------------------------- #

def _data_run_summary(project: str, run_name: str, run_dir: Path,
                      material: dict[str, Any] | None) -> dict[str, Any]:
    import datetime

    run_config = _load_run_config(run_dir)
    constraints = list(getattr(run_config, "CONSTRAINTS", [])) if run_config else []
    loads = list(getattr(run_config, "LOADS", [])) if run_config else []

    load_entries = []
    eccentric_entries = []
    for entry in loads:
        load_entries.append({
            "target": entry["target"],
            "type": entry["type"],
            "description": _describe_load(entry),
        })
        offset = entry.get("offset")
        if offset and any(float(v) != 0.0 for v in offset):
            import numpy as np
            vector = entry.get("vector", [0.0, 0.0, 0.0])
            moment = [float(v) for v in np.cross(offset, vector)]
            eccentric_entries.append({
                "target": entry["target"],
                "offset_mm": [float(v) for v in offset],
                "applied_moment_Nmm": moment,
            })

    gravity_text = _describe_gravity(getattr(run_config, "GRAVITY", None)) if run_config else None
    centrifugal = _describe_centrifugal(getattr(run_config, "CENTRIFUGAL", None)) if run_config else None
    driven_count = sum(1 for e in constraints if "value" in e)
    if centrifugal is not None:
        # G7.1.2.f: the spin counts as a load and is named as what it is (never "gravity", never
        # "0 load(s)"); a run without the block keeps every branch below unchanged
        load_count_text = " + ".join([*([f"{len(loads)} load(s)"] if loads else []),
                                      *(["gravity"] if gravity_text is not None else []),
                                      "centrifugal load"])
    elif gravity_text is None and not loads and driven_count:
        # L2.2: a run driven by a prescribed displacement alone has no loads, and says so
        load_count_text = "no applied load (prescribed displacement)"
    elif gravity_text is None:
        load_count_text = f"{len(loads)} load(s)"
    elif loads:
        load_count_text = f"{len(loads)} load(s) + gravity"
    else:
        load_count_text = "gravity (self-weight)"      # never "0 load(s)" for a gravity-only run

    return {
        "data": {
            "project": project,
            "run_name": run_name,
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "material": material.get("display_name", material.get("name")) if material else None,
            "element_size_mm": _current_mesh_element_size(run_dir),
            "constraints": [
                {"target": e["target"], "dof": e["dof"], "description": _describe_constraint(e),
                 **({"value_mm": e["value"]} if "value" in e else {})}
                for e in constraints
            ],
            "loads": load_entries,
            "eccentric_loads": eccentric_entries,
            **({"gravity": gravity_text} if gravity_text is not None else {}),
            **({"centrifugal": centrifugal} if centrifugal is not None else {}),
        },
        "narrative": {
            "headline": f"{run_name} - {len(constraints)} constraint(s), {load_count_text}"
                       + (f", {len(eccentric_entries)} eccentric" if eccentric_entries else ""),
            "detail": "The configuration actually used for this run, read back from its own "
                     "run_config.py rather than re-typed, so it always matches what was solved.",
        },
    }


def _html_run_summary(section: dict[str, Any]) -> str:
    data = section["data"]
    rows = [
        f"<tr><th>Project</th><td>{html.escape(str(data['project']))}</td></tr>",
        f"<tr><th>Run</th><td>{html.escape(str(data['run_name']))}</td></tr>",
        f"<tr><th>Generated</th><td>{html.escape(data['generated_at'])}</td></tr>",
    ]
    if data.get("material"):
        rows.append(f"<tr><th>Material</th><td>{html.escape(str(data['material']))}</td></tr>")
    if data.get("element_size_mm") is not None:
        rows.append(f"<tr><th>Element size</th><td>{data['element_size_mm']:g} mm</td></tr>")
    if data.get("gravity"):
        rows.append(f"<tr><th>Gravity</th><td>{html.escape(data['gravity'])}</td></tr>")
    if data.get("centrifugal"):
        rows.append(f"<tr><th>Centrifugal</th>"
                    f"<td>{html.escape(data['centrifugal']['description'])}</td></tr>")

    parts = [f'<p class="narrative">{html.escape(section["narrative"]["detail"])}</p>']
    parts += ['<table class="kv">', *rows, "</table>"]

    if data["constraints"]:
        parts.append("<h3>Constraints</h3>")
        parts.append('<table class="data"><thead><tr><th>Target</th><th>Behaviour</th></tr></thead><tbody>')
        for c in data["constraints"]:
            parts.append(
                f"<tr><td><code>{html.escape(c['target'])}</code></td>"
                f"<td>{html.escape(c['description'])}</td></tr>"
            )
        parts.append("</tbody></table>")

    if data["loads"]:
        parts.append("<h3>Loads</h3>")
        parts.append('<table class="data"><thead><tr><th>Target</th><th>Description</th></tr></thead><tbody>')
        for l in data["loads"]:
            parts.append(
                f"<tr><td><code>{html.escape(l['target'])}</code></td>"
                f"<td>{html.escape(l['description'])}</td></tr>"
            )
        parts.append("</tbody></table>")

    if data["eccentric_loads"]:
        parts.append("<h3>Eccentric loads</h3>")
        parts.append(
            '<table class="data"><thead><tr><th>Target</th><th>Offset (mm)</th>'
            "<th>Applied moment (N&middot;mm)</th></tr></thead><tbody>"
        )
        for e in data["eccentric_loads"]:
            offset = ", ".join(f"{v:g}" for v in e["offset_mm"])
            moment = ", ".join(f"{v:g}" for v in e["applied_moment_Nmm"])
            parts.append(
                f"<tr><td><code>{html.escape(e['target'])}</code></td>"
                f"<td>[{offset}]</td><td>[{moment}]</td></tr>"
            )
        parts.append("</tbody></table>")

    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# CHECK BANNERS - force equilibrium, moment equilibrium, validation
# --------------------------------------------------------------------------- #

_EQUILIBRIUM_INTRO = (
    "Whatever load goes in must come back out through the constraints. This "
    "check needs no reference answer, so it works on a part that has none."
)
_EQUILIBRIUM_CAVEAT = (
    "This is a necessary check, not a sufficient one: a balanced model can "
    "still have too coarse a mesh or the wrong material."
)
_MOMENT_INTRO = (
    "At least one load has an off-centroid pilot node, which introduces a "
    "moment as well as a force. Checked the same way as force above, about "
    "the global origin."
)


def _moment_detail(text: str) -> str:
    """The moment section's explanatory sentence. The static _MOMENT_INTRO talks about an
    off-centroid pilot node only, which is wrong for a gravity-only run and incomplete for
    gravity plus an eccentric force; when the equilibrium text says gravity is present
    ("Gravity is present, so the moment is checked too ..." or "... Gravity is present too,
    so the moment of ..."), the text's own paragraph is used instead. Non-gravity text:
    unchanged."""
    for paragraph in re.split(r"\n\s*\n", text):
        if "Gravity is present" in paragraph:
            return " ".join(paragraph.split())
    return _MOMENT_INTRO


# The headline of a run driven by a prescribed displacement (L2.2): the residual is a
# percentage of the REACTION SCALE, since there is no applied load to compare with. A second,
# deliberate pattern; the "applied load" patterns below are unchanged.
_REACTION_SCALE_RESIDUAL = r"residual is ([\d.]+)% of the reaction scale"
_REACTION_SCALE_HEADLINE = r"BALANCED - residual is [\d.]+% of the reaction scale\."
_DISPLACEMENT_DETAIL = (
    "This run is driven by a prescribed displacement and has no applied load, so the "
    "reactions at all held node-DOFs must add up to zero; the residual is a percentage of the "
    "reaction scale (the largest reaction of one entry). The check cannot see a wrong "
    "prescribed value, because the driven reaction and the support reactions cancel whatever "
    "the value is; only an independent hand calculation catches that."
)


def _parse_equilibrium_force(text: str) -> dict[str, Any]:
    residual_percent = _find_float(r"residual is ([\d.]+)% of the applied load", text)
    on_reaction_scale = residual_percent is None and "of the reaction scale" in text
    if on_reaction_scale:
        residual_percent = _find_float(_REACTION_SCALE_RESIDUAL, text)
    passed = "*** DOES NOT BALANCE ***" not in text if (
        "BALANCED" in text or "DOES NOT BALANCE" in text
    ) else None

    data: dict[str, Any] = {
        "reaction": _find_vector("Reaction at constraints", text),
        "applied_load": _find_vector("Applied load", text),
        "residual": _find_vector("Residual", text),
        "residual_percent": residual_percent,
        "passed": passed,
        "compared_by_magnitude_only": "magnitude only" in text,
    }
    if data["compared_by_magnitude_only"]:
        data["magnitude_difference_N"] = _find_float(
            r"Magnitude difference\s+([\d.eE+-]+)", text
        )
    if on_reaction_scale:
        # additional keys for the displacement form only: other runs' data is unchanged
        data["basis"] = "reaction_scale"
        data["reaction_scale_N"] = _find_float(r"Reaction scale\s+([\d.eE+-]+) N", text)
        data["net_force_N"] = _find_vector("Net force, all held DOFs", text)

    headline_match = re.search(
        r"^\s*(BALANCED - residual is [\d.]+% of the applied load\.|"
        + _REACTION_SCALE_HEADLINE + r"|\*\*\* DOES NOT BALANCE \*\*\*.*)$",
        text, re.MULTILINE,
    )
    headline = headline_match.group(1).strip() if headline_match else (
        "BALANCED" if passed else ("DOES NOT BALANCE" if passed is False else "No verdict recorded")
    )

    return {
        "data": data,
        "narrative": {
            "headline": headline,
            "detail": (_DISPLACEMENT_DETAIL if on_reaction_scale
                       else f"{_EQUILIBRIUM_INTRO} {_EQUILIBRIUM_CAVEAT}"),
        },
    }


def _parse_equilibrium_moment(text: str) -> dict[str, Any] | None:
    if "MOMENT BALANCED" not in text and "MOMENT DOES NOT BALANCE" not in text:
        return None

    residual_percent = _find_float(
        r"residual is ([\d.]+)% of the applied moment", text
    )
    passed = "*** MOMENT DOES NOT BALANCE ***" not in text

    data = {
        "applied_moment_Nmm": _find_vector("Applied moment (about origin)", text),
        "reaction_moment_Nmm": _find_vector("Reaction moment", text),
        "moment_residual_Nmm": _find_vector("Moment residual", text),
        "residual_percent": residual_percent,
        "passed": passed,
    }

    headline_match = re.search(
        r"^\s*(MOMENT BALANCED - residual is [\d.]+% of the applied moment\.|\*\*\* MOMENT DOES NOT BALANCE \*\*\*.*)$",
        text, re.MULTILINE,
    )
    headline = headline_match.group(1).strip() if headline_match else (
        "MOMENT BALANCED" if passed else "MOMENT DOES NOT BALANCE"
    )

    return {
        "data": data,
        "narrative": {
            "headline": headline,
            "detail": _moment_detail(text),
        },
    }


def _parse_validation(text: str) -> dict[str, Any]:
    passed_match = re.search(r"Result\s*:\s*(PASS|FAIL)", text)
    passed = passed_match.group(1) == "PASS" if passed_match else None

    def field(label: str) -> str | None:
        match = re.search(rf"{re.escape(label)}\s*:\s*(.+)", text)
        return match.group(1).strip() if match else None

    simulated = _find_float(r"Simulated\s*:\s*([\d.eE+-]+)", text)
    tolerance = _find_float(r"Tolerance\s*:\s*([\d.]+)%", text)

    # Explanatory prose is everything after the Result: line - the caveat
    # paragraphs (e.g. the NAFEMS mesh-density note) vary case by case and
    # are kept in full rather than re-derived, since they are already
    # exactly the text this project has validated as correct.
    detail = ""
    result_line = re.search(r"Result\s*:\s*(?:PASS|FAIL)\s*\n", text)
    if result_line:
        detail = text[result_line.end():].strip()

    return {
        "data": {
            "case": field("Case"),
            "quantity": field("Quantity"),
            "simulated": simulated,
            "tolerance_percent": tolerance,
            "passed": passed,
        },
        "narrative": {
            "headline": f"{field('Case') or 'Validation'}: "
                       + ("PASS" if passed else "FAIL" if passed is False else "no verdict"),
            "detail": detail or "No further detail recorded.",
        },
    }


def _data_checks(results_dir: Path) -> dict[str, Any]:
    equilibrium_text = _read_text(run_layout.equilibrium_file(results_dir))
    validation_text = _read_text(run_layout.validation_file(results_dir))

    sections: dict[str, Any] = {}
    if equilibrium_text:
        sections["equilibrium_force"] = _parse_equilibrium_force(equilibrium_text)
        moment = _parse_equilibrium_moment(equilibrium_text)
        if moment:
            sections["equilibrium_moment"] = moment
    if validation_text:
        sections["validation"] = _parse_validation(validation_text)

    return sections


def _banner_html(section: dict[str, Any], title: str) -> str:
    passed = section["data"].get("passed")
    cls = "pass" if passed else ("fail" if passed is False else "warn")
    data = section["data"]

    rows = []
    for key, value in data.items():
        if key == "passed" or value is None:
            continue
        label = key.replace("_", " ").replace(" N ", " (N) ").strip().capitalize()
        if isinstance(value, list):
            shown = "(" + ", ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in value) + ")"
        elif isinstance(value, float):
            shown = f"{value:.6g}"
        else:
            shown = str(value)
        rows.append(f"<tr><th>{html.escape(label)}</th><td>{html.escape(shown)}</td></tr>")

    return (
        f'<div class="check {cls}">'
        f'<div class="check-headline"><span class="badge {cls}">{cls.upper()}</span> '
        f'{html.escape(section["narrative"]["headline"])}</div>'
        f'<table class="data">{"".join(rows)}</table>'
        f'<p class="narrative">{html.escape(section["narrative"]["detail"])}</p>'
        f"</div>"
    )


def _html_checks(sections: dict[str, Any]) -> str:
    titles = {
        "equilibrium_force": "Force Equilibrium",
        "equilibrium_moment": "Moment Equilibrium",
        "validation": "Analytical / Benchmark Validation",
    }
    cards = []
    for key, title in titles.items():
        if key in sections:
            cards.append(
                f'<div class="check-card"><h3>{title}</h3>{_banner_html(sections[key], title)}</div>'
            )
    if not cards:
        return "<p><em>No check output was recorded for this run.</em></p>"
    return f'<div class="check-grid">{"".join(cards)}</div>'


# --------------------------------------------------------------------------- #
# SYMMETRY - only present for a run that declared a symmetry_plane
# --------------------------------------------------------------------------- #

_SYMMETRY_DETAIL = (
    "Mirror-pair coverage is the fraction of mesh nodes that had an actual "
    "neighbour at their geometric mirror point - low coverage means the mesh "
    "itself is not symmetric enough for the residual to mean much, a finding "
    "about the mesh rather than the physics. The residual is the median "
    "difference between mirrored pairs (displacement correctly mirrored for "
    "this plane, stress compared directly), as a percentage of the typical "
    "magnitude present. This is a warning, not a block: a symmetric run that "
    "does not produce a symmetric result usually means a tagging error, an "
    "off-plane load, or an asymmetric constraint, but the result itself is "
    "never invalidated outright."
)


def _parse_symmetry(text: str) -> dict[str, Any] | None:
    plane_match = re.search(r"Declared symmetric about the (\w+) plane", text)
    if not plane_match:
        return None
    plane = plane_match.group(1)

    coverage_match = re.search(
        r"Mirror-pair coverage\s+([\d.]+)%\s*\((\d+) of (\d+) nodes\)", text
    )
    coverage_percent = float(coverage_match.group(1)) if coverage_match else None
    paired_count = int(coverage_match.group(2)) if coverage_match else None
    total_count = int(coverage_match.group(3)) if coverage_match else None

    displacement_residual_percent = _find_float(
        r"Displacement residual\s+([\d.]+)%", text
    )
    mises_residual_percent = _find_float(r"Von Mises residual\s+([\d.]+)%", text)

    passed = "WITHIN TOLERANCE" in text if (
        "WITHIN TOLERANCE" in text or "WARNING: ASYMMETRY EXCEEDS THRESHOLD" in text
    ) else None

    status = "within_tolerance" if passed else ("warning" if passed is False else "no_pairs")

    headline_match = re.search(
        r"^\s*(WITHIN TOLERANCE.*|\*\*\* WARNING: ASYMMETRY EXCEEDS THRESHOLD \*\*\*)$",
        text, re.MULTILINE,
    )
    headline = headline_match.group(1).strip() if headline_match else (
        f"Mirror coverage {coverage_percent:.1f}%, no mirrored pairs to compare."
        if coverage_percent is not None else "No verdict recorded."
    )

    return {
        "data": {
            "plane": plane,
            "mirror_pair_coverage_percent": coverage_percent,
            "paired_count": paired_count,
            "total_count": total_count,
            "displacement_residual_percent": displacement_residual_percent,
            "mises_residual_percent": mises_residual_percent,
            "status": status,
            "passed": passed,
        },
        "narrative": {
            "headline": headline,
            "detail": _SYMMETRY_DETAIL,
        },
    }


def _data_symmetry(results_dir: Path) -> dict[str, Any] | None:
    text = _read_text(run_layout.symmetry_file(results_dir))
    if not text:
        return None
    return _parse_symmetry(text)


def _html_symmetry(section: dict[str, Any] | None) -> str:
    if section is None:
        return "<p><em>No symmetry check was declared for this run.</em></p>"
    return _banner_html(section, "Symmetry")


# --------------------------------------------------------------------------- #
# KEY NUMBERS
# --------------------------------------------------------------------------- #

def _data_key_numbers(results_dir: Path, material: dict[str, Any] | None,
                      run_dir: Path | None = None) -> dict[str, Any]:
    from postprocessing import frd_parser

    data: dict[str, Any] = {}
    frd_candidates = run_layout.frd_files(results_dir)
    parsed = None
    if frd_candidates:
        parsed = frd_parser.parse_frd(frd_candidates[-1])
        data["max_displacement_mm"] = float(parsed["disp_magnitude"].max())
        if "mises" in parsed:
            data["max_von_mises_mpa"] = float(parsed["mises"].max())
        if "strain_eq" in parsed:
            # O1.1: only when the run asked for strain (ANALYSIS "strain"); a run without it has no
            # such keys, so its report data are exactly as before.
            from viewing import fields as field_catalogue
            from viewing.quick_view import run_is_nlgeom
            nlgeom = run_is_nlgeom(Path(run_dir)) if run_dir is not None else False
            data["max_equivalent_strain"] = float(parsed["strain_eq"].max())
            data["max_abs_strain_xx"] = float(abs(parsed["strain"][:, 0]).max())
            data["strain_kind"] = field_catalogue.strain_kind_label(nlgeom)

    summary_text = _read_text(run_layout.results_summary_file(results_dir))
    if summary_text:
        data["max_von_mises_clean_mpa"] = _find_float(
            r"Peak away from constraints\s*:\s*([\d.eE+-]+)\s*MPa", summary_text
        )

    yield_headline = None
    yield_detail = None
    yield_status = None
    plastic = None
    if parsed is not None and material is not None:
        plastic = frd_parser.plastic_status(parsed, material)
    if plastic is not None:
        # Plastic material: the structured state is the source of truth, not
        # the banner text. yield_status is the constant "plastic" so a reader
        # of an elastic run's vocabulary ("exceeds", "approaching") is never
        # handed a plastic run's.
        yield_headline, yield_detail = frd_parser.plastic_narrative(plastic)
        yield_status = "plastic"
        data["plasticity"] = plastic
    elif parsed is not None and material is not None:
        clean_value = data.get("max_von_mises_clean_mpa")
        clean_result = None if clean_value is None else {
            "peak_clean": clean_value, "peak_clean_node": "(see summary.txt)",
            "all_excluded": False}
        banner = frd_parser.yield_banner(parsed, material, clean_result)
        if banner:
            if "EXCEEDS YIELD" in banner:
                yield_status = "exceeds"
            elif "BOUNDARY CONDITION ONLY" in banner:
                yield_status = "artefact"
            else:
                yield_status = "approaching"
            lines = [l.strip("= \n") for l in banner.splitlines() if l.strip("= ")]
            yield_headline = lines[0] if lines else None
            yield_detail = " ".join(lines[1:])

    data["yield_status"] = yield_status

    return {
        "data": data,
        "narrative": {
            "headline": yield_headline or "Peak stress is comfortably within yield.",
            "detail": yield_detail or "The linear-elastic assumption holds for this run.",
        },
    }


def _html_key_numbers(section: dict[str, Any]) -> str:
    data = section["data"]
    rows = []
    if "max_displacement_mm" in data:
        rows.append(f"<tr><th>Max displacement</th><td>{data['max_displacement_mm']:.6g} mm</td></tr>")
    if "max_von_mises_mpa" in data:
        rows.append(f"<tr><th>Max von Mises (whole model)</th><td>{data['max_von_mises_mpa']:.6g} MPa</td></tr>")
    if data.get("max_von_mises_clean_mpa") is not None:
        rows.append(f"<tr><th>Max von Mises (clean, away from constraints)</th>"
                    f"<td>{data['max_von_mises_clean_mpa']:.6g} MPa</td></tr>")
    if "max_equivalent_strain" in data:
        rows.append(f"<tr><th>Max equivalent strain (von Mises, nu_eff 0.5; {html.escape(data['strain_kind'])})</th>"
                    f"<td>{data['max_equivalent_strain']:.6g}</td></tr>")
    plasticity = data.get("plasticity")
    if plasticity is not None and plasticity.get("max_peeq") is not None:
        rows.append(
            f"<tr><th>Max equivalent plastic strain</th>"
            f"<td>{plasticity['max_peeq']:.6g}</td></tr>"
        )
    if not rows:
        return "<p><em>No key numbers were available for this run.</em></p>"

    if plasticity is not None:
        cls = {"beyond_curve": "fail", "peeq_unavailable": "warn"}.get(
            plasticity["state"], "pass"
        )
    else:
        cls = {"exceeds": "fail", "approaching": "warn", "artefact": "warn"}.get(data.get("yield_status"), "pass")
    parts = ['<table class="data">', *rows, "</table>"]
    parts.append(
        f'<div class="check {cls}">'
        f'<div class="check-headline"><span class="badge {cls}">{cls.upper()}</span> '
        f'{html.escape(section["narrative"]["headline"])}</div>'
        f'<p class="narrative">{html.escape(section["narrative"]["detail"])}</p>'
        f"</div>"
    )
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# RENDER
#
# Two shapes this section can take:
#   - field_renders given (view.py's --report path): one image per selected
#     field, each with its own caption (field, peak value and unit, scale
#     factor and source, increment and load percentage), plus one plain
#     warning line if the selected fields do not all share one scale factor.
#   - field_renders absent (the legacy single-field path: --results without
#     --report-only, or --report-only itself before field_renders existed):
#     falls back to the single render_<run_name>.png file-existence check
#     this section always did, with no per-field caption/scale information -
#     kept for exact backward compatibility with any caller that has not
#     been updated to pass field_renders (none remain in this codebase, but
#     report_data_<run_name>.json's shape for this key is kept recognisable
#     either way: a single-render caller gets the old "render_path" key
#     alone, a multi-field caller gets the new "renders" list instead).
# --------------------------------------------------------------------------- #

def _data_render(run_dir: Path, run_name: str,
                 field_renders: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if field_renders:
        renders = []
        for info in field_renders:
            renders.append({
                "field": info["field"],
                "field_label": info["field_label"],
                "png_path": info["png_name"],
                "peak_value": info["peak_value"],
                "unit": info["unit"],
                "max_displacement_mm": info["max_displacement_mm"],
                "scale_factor": info["scale_factor"],
                "scale_mode": info["scale_mode"],
                "scale_source": info["scale_source"],
                "increment_caption": info.get("increment_caption"),
            })
        distinct_factors = {round(r["scale_factor"], 10) for r in renders}
        scale_warning = None
        if len(distinct_factors) > 1:
            parts = ", ".join(
                f"{r['field']} x{r['scale_factor']:.4g}" for r in renders
            )
            scale_warning = (
                f"These images do not all share one deformation scale factor: "
                f"{parts}. Comparing their deflections by eye across fields "
                f"would be misleading."
            )
        return {
            "data": {"renders": renders, "scale_warning": scale_warning},
            "narrative": {
                "headline": "Isometric renders" if len(renders) > 1 else "Isometric render",
                "detail": "A static off-screen render per selected field, using the "
                         "same camera and colour setup as the interactive viewer.",
            },
        }

    png_path = run_layout.render_whole_file(run_dir, run_name)
    return {
        "data": {"render_path": run_layout.link_from_report(run_dir, png_path)
                 if png_path.is_file() else None},
        "narrative": {
            "headline": "Isometric render",
            "detail": "A static off-screen render using the same camera and colour "
                     "setup as the interactive viewer.",
        },
    }


def _html_render(section: dict[str, Any]) -> str:
    data = section["data"]
    if "renders" in data:
        renders = data["renders"]
        if not renders:
            return "<p><em>No render was available for this run.</em></p>"
        parts = []
        if data.get("scale_warning"):
            parts.append(f'<p class="narrative"><strong>{html.escape(data["scale_warning"])}</strong></p>')
        for r in renders:
            caption_bits = [
                f"field: {r['field_label']}",
                f"peak {r['field_label']}: {r['peak_value']:.4g} {r['unit']}",
                f"scale: x{r['scale_factor']:.4g} ({html.escape(r['scale_source'])})",
            ]
            if r.get("increment_caption"):
                caption_bits.append(r["increment_caption"])
            parts.append(
                f'<figure>'
                f'<img src="{html.escape(r["png_path"])}" alt="{html.escape(r["field_label"])} render" class="render">'
                f'<figcaption>{html.escape(" | ".join(caption_bits))}</figcaption>'
                f'</figure>'
            )
        return "\n".join(parts)

    render_path = data.get("render_path")
    if not render_path:
        return "<p><em>No render was available for this run.</em></p>"
    return (
        f'<img src="{html.escape(render_path)}" alt="Isometric render" class="render">'
    )


# --------------------------------------------------------------------------- #
# MESH CONVERGENCE - only present when a convergence_study.json exists for
# this run (tools/convergence.py's own output)
# --------------------------------------------------------------------------- #

_CONVERGENCE_DETAIL = (
    "Solving the same problem at a set of user-chosen mesh sizes and comparing "
    "the answer. Displacement is expected to settle to a stable value; peak "
    "stress often does not, because a stress singularity at a sharp corner "
    "under a load or constraint has no true finite value for any mesh to "
    "converge toward."
)

FLAT_SPREAD_THRESHOLD = 0.02
"""A metric's total spread (max - min across every tested size, as a
fraction of the mean - see _percent_spread()'s own docstring for exactly
why the mean and not e.g. the finest value) at or below this counts as
"already flat" for narrative purposes. Deliberately the same 2% used for
DISPLACEMENT_TOLERANCE in tools/convergence.py - both answer the same
underlying question ("has this number stopped moving"), just applied to
the whole record instead of only the last refinement step."""

# Nominal order of convergence for this pipeline's ONLY element type
# (meshing/mesh_config.py: second-order/quadratic tetrahedra, C3D10 - no
# other element type exists to branch on). A complete quadratic
# displacement interpolation gives a theoretical order of ~2 for
# displacement; stress is obtained by differentiating that field once,
# which drops the theoretical order to ~1 (standard FEM interpolation-
# theory result, e.g. Zienkiewicz & Taylor). The OBSERVED/fitted order from
# a real, non-idealised 3-point mesh sequence routinely departs from this
# theoretical value without indicating a bad study - Celik et al. (2008)
# and Roache's own GCI literature both note this explicitly, since Gmsh's
# unstructured tetrahedral refinement does not hold a constant refinement
# ratio or reproduce geometrically similar meshes between levels, and a
# reported PEAK/max value (rather than an integrated norm) is sensitive to
# exactly which node attains it, which can shift between refinement
# levels. The ranges below are accordingly a plausibility band, not a pass/
# fail threshold - roughly 0.5x-1.5x the theoretical order for each
# quantity, matching that literature's own guidance.
DISPLACEMENT_APPARENT_ORDER_RANGE = (1.0, 3.0)
STRESS_APPARENT_ORDER_RANGE = (0.7, 1.5)


def _percent_spread(values: list[float]) -> float | None:
    """
    Total variation across a full set of tested values, as a fraction of
    their mean: (max - min) / mean.

    The mean, not the finest value, is used as the reference - it is a
    single stable number representative of the whole record rather than
    one that shifts depending on which size happens to be finest, and is
    the natural reference when the record may be non-monotonic (as
    already-converged/flat stress typically is) rather than cleanly
    approaching a limit.

    Returns None if fewer than 2 values, or the mean is zero (a spread
    percentage is meaningless against a zero reference).
    """
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    if not mean:
        return None
    return (max(values) - min(values)) / abs(mean)


def _apparent_order_note(order: float, expected_range: tuple[float, float],
                          quantity: str) -> str:
    """Plain-language sentence placing a fitted apparent order against this
    pipeline's own expected range for `quantity` (see the module-level
    range constants' own docstring for the reasoning behind the numbers)."""
    low, high = expected_range
    if low <= order <= high:
        return (
            f"The apparent order of convergence ({order:.2g}) is consistent "
            f"with what is expected for this pipeline's second-order "
            f"(C3D10) tetrahedral mesh."
        )
    return (
        f"The apparent order of convergence ({order:.2g}) falls outside the "
        f"{low:.1f}-{high:.1f} range typically expected for this pipeline's "
        f"second-order (C3D10) tetrahedral mesh for {quantity} - worth a "
        f"second look, though this can also happen from an unstructured "
        f"tetrahedral refinement sequence without indicating a genuine "
        f"problem."
    )


def resolve_manifest_plot(raw: str, run_dir: Path) -> str | None:
    """
    A convergence-manifest plot entry as a path relative to the run folder
    (forward slashes), or None if it does not lie inside that folder.

    Entries written since Prompt 20 are already relative to the run folder;
    older entries are absolute and still work while they lie inside it.
    """
    run_dir = Path(run_dir).resolve()
    # WINDOWS-UNTESTED [W-018]: the convergence manifest stores each plot path relative to the run folder with forward slashes (it stored an absolute, machine-specific path before Prompt 20), and viewing/report_writer.py resolves a relative entry against the run folder (an old absolute entry inside the run folder still works; one outside it is omitted with a warning, as before): verified headless on Windows Server 2025 and 2022 (T16, run 10: entries relative with forward slashes and no drive letter; after the folder was copied elsewhere the entry still resolved with the real resolver; an old absolute entry pointing at the first location was refused) | RISK: MEDIUM | VERIFY: copy a project containing a real convergence study between macOS and Windows and open its report
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = run_dir / candidate
    try:
        return candidate.resolve().relative_to(run_dir).as_posix()
    except ValueError:
        # A plot path outside run_dir would be a genuine data problem,
        # not something to paper over with a guessed relative path.
        log.warning(
            "Convergence plot path %s is not inside the run directory %s; "
            "omitting it from the report.", raw, run_dir,
        )
        return None


def _watched_report_entry(entry: Any, link_of) -> dict[str, Any]:
    """The object of one watched quantity in the report data (G6.5.5.a), from its stored entry:
    quantity, kind, tag, unit, limit, description, rows (copied: element_size, nodes, value,
    change, and components for a reaction), verdict, reason, verdict_line (the menu's
    watch_verdict_line), condition and condition_line (only where the entry touches a boundary
    condition), extrapolation (the stored object, or null), extrapolation_reason, estimate_line,
    band_line (band_line of the menu and the terminal) and plot_path (the link to its plot, or
    null). MUST FAIL gate (tools.convergence.touches_condition, read from the entry, not trusting
    the stored extrapolation): an entry that touches a boundary condition has extrapolation,
    estimate_line and band_line null and extrapolation_reason touches_condition."""
    from tools.convergence import (
        TOUCHES_CONDITION, band_line, shown_extrapolation, touches_condition,
        watch_quantity_text, watch_verdict_line, watched_plot_key)

    if not isinstance(entry, dict):
        entry = {}
    quantity = entry.get("quantity") if isinstance(entry.get("quantity"), str) else None
    try:
        verdict_line = watch_verdict_line(entry)
    except (KeyError, TypeError, IndexError, ValueError):
        verdict_line = f"{quantity or 'A watched quantity'}: no verdict: its stored entry is incomplete."
    try:
        description = watch_quantity_text(entry)
    except (KeyError, TypeError):
        description = None
    unit = entry.get("unit") if isinstance(entry.get("unit"), str) else ""
    touches = touches_condition(entry)
    shown = shown_extrapolation(entry)
    condition = entry.get("condition") if isinstance(entry.get("condition"), dict) else None
    condition_line = None
    if touches:
        held = (condition or {}).get("tag") or "a boundary condition"
        condition_line = (f"No extrapolated value and no band are given: the tag {entry.get('tag')} "
                          f"shares a node with {held}, which carries a boundary condition, so a "
                          f"stress there depends on the mesh.")
    estimate_line = None
    if shown is not None:
        distance = shown.get("percent_from_estimate")
        estimate_line = (f"Extrapolated value (Richardson extrapolation of the finest three sizes): "
                         f"{shown['extrapolated_value']:.6g} {unit}"
                         + (f"; the finest size is {distance:.2%} from it."
                            if isinstance(distance, (int, float)) else "."))
    return {
        "quantity": quantity,
        "kind": entry.get("kind"),
        "tag": entry.get("tag"),
        "unit": entry.get("unit"),
        "limit": entry.get("limit"),
        "description": description,
        "rows": [dict(row) for row in entry.get("rows") or [] if isinstance(row, dict)],
        "verdict": entry.get("verdict"),
        "reason": entry.get("reason"),
        "verdict_line": verdict_line,
        "condition": dict(condition) if touches and condition else None,
        "condition_line": condition_line,
        "extrapolation": dict(shown) if shown is not None else None,
        "extrapolation_reason": TOUCHES_CONDITION if touches else entry.get("extrapolation_reason"),
        "estimate_line": estimate_line,
        "band_line": band_line(quantity, shown, unit) if shown is not None else None,
        "plot_path": link_of(watched_plot_key(quantity)) if quantity else None,
    }


def _auto_stop_lines(auto: Any, records: list[dict[str, Any]],
                     watched: list[dict[str, Any]] | None) -> tuple[str | None, str | None]:
    """(auto_stop, auto_held) of a study made by --auto (G6.5.5.a): the stored stop as the menu's
    ended line of a background --auto study gives it, tools.convergence.auto_stop_head of the
    stored record (for node_ceiling and memory_budget the clause made from its stop_detail) and,
    at a stop other than settled, auto_held_text on the records and watched entries shown, under
    the stored displacement limit; null where the stored record cannot give it."""
    from tools.convergence import STOP_RULE_DISPLACEMENT, auto_held_text, auto_stop_head

    try:
        head = auto_stop_head(auto)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None, None
    held = None
    if auto.get("stop") != "settled":
        try:
            held = auto_held_text(auto, records, watched, auto["limits"][STOP_RULE_DISPLACEMENT])
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            held = None
    return head, held


def _data_convergence(run_dir: Path) -> dict[str, Any] | None:
    """
    Read back a completed convergence study's own manifest, if one exists
    for this run.

    Returns None (omit the section entirely) when no study is on record -
    matching the same convention _data_symmetry() already uses for a run
    with no declared symmetry_plane.

    The record is taken from the ONE read side, tools.convergence.read_study_record
    (GM.20.2.b4): a recorded point whose size run does not hold the solve the record describes
    is not shown; its size stands under `replaced_not_completed` (a key present only then) and
    the narrative holds the one line that names it. With no point left the section still stands,
    with that line. Where the reader itself dropped a point, the stored extrapolated values and
    plots are not shown; the verdict words are given from the points left.

    G6.5.5.a: the headline is the menu's own verdict block (tools.convergence.study_verdict_texts,
    unwrapped, the head left out): narrative["headline"] the lines joined by one space, data
    `verdict_lines` the list, data `verdicts` the word, reason and limit of the largest
    displacement and of the peak stress by study_verdict (the decision of `fea converge --json`),
    and `displacement_converged` True only for converged, False for not_settled, else null. With
    watched quantities, data `watched` holds one object per entry (its table, verdict line,
    condition line, extrapolation, band line and plot); a study made by --auto holds `auto_stop`
    and `auto_held`. The extrapolated value and band of a watched entry that touches a boundary
    condition, and the peak stress estimate unless the finest peak_on_boundaries is [], are never
    shown, whatever the manifest holds.
    """
    from tools.convergence import (
        CONVERGED, FIELD_DISPLACEMENT, FIELD_STRESS, HEX_ELEMENT_WORDS, HEX_NOT_ALL_DIRECTIONS,
        HEX_NULL_REASON, NOT_SETTLED, REPLACED_NOT_COMPLETED, derived_withheld,
        hex_estimate_reason, hex_reason_lines, hex_refinement, is_hex_study, manifest_limits,
        read_study_record, refined_all_directions, replaced_line, stress_verdict, study_verdict,
        study_verdict_texts)

    manifest = read_study_record(run_dir)
    if manifest is None:
        return None

    records = manifest.get("records", [])
    replaced = manifest.get(REPLACED_NOT_COMPLETED) or []
    if not records and not replaced:
        return None
    withheld = derived_withheld(manifest)

    final_record = records[-1] if records else {}
    peak_on_boundaries = final_record.get("peak_on_boundaries")
    # None/absent means "not determined" (only the finest record carries
    # this field at all, per tools/convergence.py's own run_convergence_
    # study()); [] means genuinely confirmed away from every boundary - the
    # two are never conflated here, matching the exact distinction Prompt
    # B's own hard guard depends on.
    is_singularity = bool(peak_on_boundaries)

    displacement_extrapolation = manifest.get("displacement_extrapolation")
    # HARD RULE, carried through exactly as it exists in the underlying
    # data: stress_extrapolation is null in the manifest whenever Prompt
    # B's guard decided not to compute it (peak not confirmed away from
    # every boundary) - never recomputed or second-guessed here, and never
    # displayed under any framing when it is null.
    stress_extrapolation = manifest.get("stress_extrapolation")
    if peak_on_boundaries != []:
        # G6.5.5.a (MUST FAIL gate of this writer, not trusting the manifest): no peak stress
        # estimate unless the finest record's peak is confirmed away from every boundary
        # condition ([]); a list of names (the peak on a boundary condition) or null never shows
        # one, whatever the manifest holds. The plots keep the same gate.
        stress_extrapolation = None
    # G6.5.2.j: a hex study's estimates are shown as the manifest holds them (the study writes a
    # value only when its hex rule holds, tools.convergence.hex_estimate_reason). The reason word
    # of each series is the manifest's; a manifest written before the reason keys existed
    # (G6.5.2.e) gets the word of the hex rule on its records (hex_study for records with no
    # cell_size).
    hex_study = is_hex_study(records)
    stress_points = [record for record in records if record.get("peak_mises") is not None]

    def _hex_word(key: str, points: list[dict[str, Any]]) -> str | None:
        if not hex_study:
            return None
        return manifest[key] if key in manifest else hex_estimate_reason(points)

    displacement_hex_word = _hex_word("displacement_extrapolation_reason", records)
    stress_hex_word = _hex_word("stress_extrapolation_reason", stress_points)
    # The line of each hex reason (HEX_NO_ESTIMATE_LINE only for hex_study, the direction line for
    # hex_not_all_directions), as the terminal prints them, each once.
    hex_lines = (hex_reason_lines([(displacement_hex_word, records),
                                   (stress_hex_word, stress_points)])
                 if hex_study and not withheld else [])

    plots = manifest.get("plots") or {}
    run_dir_resolved = Path(run_dir).resolve()

    def _relative_plot_path(key: str) -> str | None:
        raw = plots.get(key)
        if not raw:
            return None
        relative = resolve_manifest_plot(raw, run_dir_resolved)
        # the report lives in report/, so the link is made from there (through the layout helper)
        return None if relative is None else run_layout.link_from_report(run_dir, Path(run_dir) / relative)

    max_displacement_values = [record["max_displacement"] for record in records]
    peak_mises_values = [record.get("peak_mises") for record in records]
    stress_values_present = [v for v in peak_mises_values if v is not None]

    displacement_percent_spread = _percent_spread(max_displacement_values)
    stress_percent_spread = _percent_spread(stress_values_present)

    displacement_apparent_order = (
        displacement_extrapolation["apparent_order"] if displacement_extrapolation else None
    )
    # On hex (G6.5.2.j) the order is not judged against the tet ranges below (they are those of
    # a C3D10 mesh; no source for the 20-node hexahedra is cited): null.
    displacement_apparent_order_reasonable = (
        DISPLACEMENT_APPARENT_ORDER_RANGE[0] <= displacement_apparent_order
        <= DISPLACEMENT_APPARENT_ORDER_RANGE[1]
        if displacement_apparent_order is not None and not hex_study else None
    )
    stress_apparent_order = (
        stress_extrapolation["apparent_order"] if stress_extrapolation else None
    )
    stress_apparent_order_reasonable = (
        STRESS_APPARENT_ORDER_RANGE[0] <= stress_apparent_order <= STRESS_APPARENT_ORDER_RANGE[1]
        if stress_apparent_order is not None and not hex_study else None
    )

    # WHY stress_extrapolation is null, when it is - distinguishing a
    # genuine boundary singularity (case a) from the peak already being
    # essentially flat/converged (case b, a GOOD outcome, not a gap) from
    # a third, rarer case: away from every boundary, not flat, but still
    # guard-rejected by richardson_extrapolate() itself for some other
    # reason (e.g. fewer than 3 sizes tested, or a non-monotonic ratio that
    # is not simply noise-level flat). Computed here, once, as a real,
    # named field - never left for a reader to infer from a bare null.
    # G6.5.2.c round 2: "already_flat" (and its "already converged" sentence) is never given when
    # the study's own stress verdict under the manifest's stress limit (stress_limit, written only
    # by --allow stress, else STRESS_TOLERANCE) is not_settled: such a study reads
    # "insufficient_trend" like any study that is not flat. With the default 5 % a spread of 2 % or
    # less can never be not_settled (last change <= 0.02 / 0.98), so a study without stress_limit
    # reads exactly as before.
    _, stress_limit = manifest_limits(manifest)
    stress_extrapolation_null_reason: str | None = None
    if withheld or not records:
        # The estimate on record was made with a point that is not shown (or no point is left):
        # none of the reasons below is the reason, so none is given; the line says why.
        stress_extrapolation_null_reason = None
    elif stress_extrapolation is None:
        if is_singularity:
            stress_extrapolation_null_reason = "boundary_singularity"
        elif hex_study and peak_on_boundaries == []:
            # G6.5.2.j (A3): on a hex study the manifest's own word, BEFORE the flat/trend chain
            # below (hex_study and hex_not_all_directions get their line, as the terminal); the
            # chain's sentences speak of a trend that the hex rule did not judge, so a hex study
            # never reads "already converged", "a good outcome" or "one or two more mesh sizes".
            stress_extrapolation_null_reason = stress_hex_word or HEX_NULL_REASON
        elif peak_on_boundaries == []:
            if (stress_percent_spread is not None and stress_percent_spread <= FLAT_SPREAD_THRESHOLD
                    and stress_verdict(records, stress_limit) != NOT_SETTLED):
                stress_extrapolation_null_reason = "already_flat"
            else:
                stress_extrapolation_null_reason = "insufficient_trend"
        else:
            # peak_on_boundaries is None - never actually determined for
            # this run (e.g. a run with no CONSTRAINTS, so
            # _clean_peak_stress() had nothing to check) - genuinely
            # unknown, not one of the two named cases.
            stress_extrapolation_null_reason = "boundary_status_unknown"

    data: dict[str, Any] = {
        "base_element_size_mm": manifest.get("base_element_size"),
        "sizes_mm": [record["element_size"] for record in records],
        "nodes": [record["nodes"] for record in records],
        "max_displacement_mm": max_displacement_values,
        "peak_mises_mpa": peak_mises_values,
        "peak_on_boundary": is_singularity,
        "peak_boundary_names": peak_on_boundaries if peak_on_boundaries else [],
        "displacement_extrapolated_mm": (
            displacement_extrapolation["extrapolated_value"]
            if displacement_extrapolation else None
        ),
        "displacement_percent_from_estimate": (
            displacement_extrapolation["percent_from_estimate"]
            if displacement_extrapolation else None
        ),
        "displacement_apparent_order": displacement_apparent_order,
        "displacement_apparent_order_reasonable": displacement_apparent_order_reasonable,
        "displacement_percent_spread": displacement_percent_spread,
        "stress_extrapolated_mpa": (
            stress_extrapolation["extrapolated_value"] if stress_extrapolation else None
        ),
        "stress_percent_from_estimate": (
            stress_extrapolation["percent_from_estimate"] if stress_extrapolation else None
        ),
        "stress_apparent_order": stress_apparent_order,
        "stress_apparent_order_reasonable": stress_apparent_order_reasonable,
        "stress_percent_spread": stress_percent_spread,
        "stress_extrapolation_null_reason": stress_extrapolation_null_reason,
        "displacement_plot_path": _relative_plot_path("displacement"),
        "stress_plot_path": _relative_plot_path("stress"),
        "created_at": manifest.get("created_at"),
    }
    if replaced:
        # Present only when a size is named (a study that ended well keeps exactly its keys).
        data[REPLACED_NOT_COMPLETED] = list(replaced)
    refinement = hex_refinement(records) if hex_study else None
    if hex_study:
        # Hex studies only; a tet study's data keep exactly their earlier keys.
        data["mesher_type"] = "hex"
        data["element_type"] = HEX_ELEMENT_WORDS
        data["divisions"] = [record.get("divisions") for record in records]
        data["refinement_note"] = manifest.get("refinement_note") or (
            refinement["note"] if refinement else None)
        # G6.5.2.j: the line of the hex reason (HEX_NO_ESTIMATE_LINE only for hex_study), or null
        # when the study gives its values.
        data["extrapolation_note"] = " ".join(hex_lines) or None
        # True only when all three counts rose on the last refinement; null with fewer than
        # two records. `displacement_converged` below is never true while this is false.
        data["refined_all_directions"] = refined_all_directions(records)

    # Plastic studies only (records carry "max_peeq"): the plastic-strain series, copied
    # from the manifest as it is. An elastic study's data and HTML gain nothing.
    peeq_sentence = None
    if any("max_peeq" in record for record in records):
        from tools.convergence import (
            PEEQ_PROVISIONAL_NOTE, PEEQ_TOLERANCE, peeq_clean_assessment)

        # One verdict for the estimate and for the narrative below (same rule as the
        # study code, tools.convergence.peeq_extrapolation): a saved manifest written by
        # earlier code may hold an estimate next to a verdict that is not "converged".
        verdict = peeq_clean_assessment(records)
        peeq_estimate = manifest.get("peeq_extrapolation")
        peeq_null_reason = manifest.get("peeq_extrapolation_null_reason")
        if peeq_estimate and (verdict is None or verdict["state"] != "converged"):
            peeq_estimate = None
            peeq_null_reason = peeq_null_reason or "convergence_not_established"
        data.update({
            "peeq_all_node": [record.get("max_peeq") for record in records],
            "peeq_away_from_constraints": [
                record.get("peeq_clean") if record.get("peeq_clean_status") == "ok" else None
                for record in records],
            "peeq_away_status": [record.get("peeq_clean_status", "not_recorded")
                                 for record in records],
            "plastic_state": [record.get("plastic_state") for record in records],
            "peeq_extrapolated": peeq_estimate["extrapolated_value"] if peeq_estimate else None,
            "peeq_percent_from_estimate": (
                peeq_estimate["percent_from_estimate"] if peeq_estimate else None),
            "peeq_extrapolation_null_reason": peeq_null_reason,
            "peeq_plot_path": _relative_plot_path("peeq"),
            "peeq_provisional_note": PEEQ_PROVISIONAL_NOTE,
        })
        clean_values = [v for v in data["peeq_away_from_constraints"] if v is not None]
        # The all-node maximum: say what was measured, never assert that it fails to
        # converge (it may not, at a clamp; the data of this study decide the wording).
        all_pairs = [(r["element_size"], r["max_peeq"]) for r in records
                     if r.get("max_peeq") is not None]
        if len(all_pairs) >= 2 and all_pairs[-2][1] and all_pairs[0][1]:
            last_all = (all_pairs[-1][1] - all_pairs[-2][1]) / abs(all_pairs[-2][1])
            total_all = (all_pairs[-1][1] - all_pairs[0][1]) / abs(all_pairs[0][1])
            all_text = (
                f"the all-node maximum changed {last_all:+.2%} between "
                f"{all_pairs[-2][0]:g} and {all_pairs[-1][0]:g} mm and {total_all:+.2%} from "
                f"{all_pairs[0][0]:g} to {all_pairs[-1][0]:g} mm; at a clamp it may not "
                f"converge, so it is not quoted as converged unless the series shows it. ")
        else:
            all_text = ("the all-node maximum may not converge at a clamp and is not quoted "
                        "as converged. ")
        if verdict is None or verdict["state"] == "not_assessed":
            why = (f" ({verdict['reason']})" if verdict is not None else "")
            clean_text = ("The maximum away from constraints was NOT ASSESSED for the last "
                          f"two sizes{why}, so no convergence can be stated. ")
        else:
            spread = (f"varied by {_percent_spread(clean_values):.2%} in total across the sizes "
                      f"where it was established; " if len(clean_values) >= 2 else "")
            span = f"between {verdict['size_from']:g} and {verdict['size_to']:g} mm"
            if verdict["state"] == "converged":
                clean_text = (f"The maximum away from constraints {spread}it HAS CONVERGED by "
                              f"the provisional test: it moved {verdict['last_change']:.2%} "
                              f"{span} (threshold {PEEQ_TOLERANCE:.0%}) and the series is monotone "
                              f"with shrinking changes. ")
            elif verdict["state"] == "provisional":
                clean_text = (f"The maximum away from constraints {spread}it moved "
                              f"{verdict['last_change']:.2%} {span}, within the threshold of "
                              f"{PEEQ_TOLERANCE:.0%}, but convergence is NOT established "
                              f"(PROVISIONAL): {' and '.join(verdict['why'])} "
                              f"(successive changes: "
                              f"{', '.join(f'{c:+.3%}' for c in verdict['changes'])}). ")
            else:
                clean_text = (f"The maximum away from constraints {spread}it HAS NOT SETTLED: it "
                              f"moved {verdict['last_change']:.2%} {span} "
                              f"(threshold {PEEQ_TOLERANCE:.0%}). ")
        peeq_sentence = (
            "Plastic strain: " + all_text + "The all-node maximum is still the value the "
            "plastic state and the exit code use. " + clean_text + PEEQ_PROVISIONAL_NOTE
        )

    # G6.5.5.a: ONE decision. The headline is the menu's own verdict block (study_verdict_texts,
    # the head left out: largest displacement, peak stress, one line per watched entry), and the
    # two words are study_verdict's under the limits the manifest holds (manifest_limits), as
    # `fea converge --json` gives them; the writer's own rule of before is gone.
    displacement_limit, _ = manifest_limits(manifest)
    verdict_lines = study_verdict_texts(manifest)[1:]
    verdicts = {}
    for key, field, limit in (("displacement", FIELD_DISPLACEMENT, displacement_limit),
                              ("stress", FIELD_STRESS, stress_limit)):
        word, reason = study_verdict(records, field, limit)
        verdicts[key] = {"verdict": word, "reason": reason, "limit": limit}
    data["verdict_lines"] = verdict_lines
    data["verdicts"] = verdicts
    data["displacement_converged"] = {CONVERGED: True, NOT_SETTLED: False}.get(
        verdicts["displacement"]["verdict"])
    headline = " ".join(verdict_lines) or "Mesh convergence study on record"

    watched_raw = manifest.get("watched")
    if "watched" in manifest:
        # Only a study with watched quantities has the key (null where the reading of the record
        # withheld them); a study without keeps exactly its keys.
        data["watched"] = (None if not isinstance(watched_raw, list) else
                           [_watched_report_entry(entry, _relative_plot_path)
                            for entry in watched_raw])
    if "auto" in manifest:
        data["auto_stop"], data["auto_held"] = _auto_stop_lines(
            manifest["auto"], records, watched_raw if isinstance(watched_raw, list) else None)

    detail_parts = [_CONVERGENCE_DETAIL]

    if replaced:
        detail_parts.append(replaced_line(replaced, withheld=withheld))

    if hex_study:
        detail_parts.append(f"The size runs of this study are meshes of {HEX_ELEMENT_WORDS}.")
        if data["refinement_note"]:
            detail_parts.append(data["refinement_note"])

    if displacement_percent_spread is not None:
        detail_parts.append(
            f"Displacement varied by {displacement_percent_spread:.2%} in total "
            f"across every mesh size tested."
        )

    if displacement_extrapolation:
        detail_parts.append(
            f"The finest mesh tested ({records[-1]['element_size']:g}mm) is "
            f"estimated to be within "
            f"{displacement_extrapolation['percent_from_estimate']:.2%} of the "
            f"true converged displacement "
            f"({displacement_extrapolation['extrapolated_value']:.6g} mm)."
        )
        if not hex_study:
            # The ranges are those of the tet (C3D10) mesh; a hex study gets no range sentence.
            detail_parts.append(
                _apparent_order_note(
                    displacement_apparent_order, DISPLACEMENT_APPARENT_ORDER_RANGE,
                    "displacement",
                )
            )

    if stress_percent_spread is not None:
        detail_parts.append(
            f"Peak stress (away from constraints) varied by "
            f"{stress_percent_spread:.2%} in total across every mesh size "
            f"tested."
        )

    if is_singularity:
        names = ", ".join(peak_on_boundaries)
        detail_parts.append(
            f"The peak stress sits on {names}, which carries a boundary "
            f"condition - it will never settle, and that is not a fault of "
            f"the mesh. Quote a stress from away from the boundary "
            f"conditions instead."
        )
    elif stress_extrapolation:
        detail_parts.append(
            f"The finest mesh tested is estimated to be within "
            f"{stress_extrapolation['percent_from_estimate']:.2%} of the true "
            f"converged peak stress "
            f"({stress_extrapolation['extrapolated_value']:.6g} MPa)."
        )
        if not hex_study:
            detail_parts.append(
                _apparent_order_note(
                    stress_apparent_order, STRESS_APPARENT_ORDER_RANGE, "stress",
                )
            )
    elif stress_extrapolation_null_reason == "already_flat":
        detail_parts.append(
            f"Peak stress has not been extrapolated: it is already "
            f"essentially flat across the study "
            f"({stress_percent_spread:.2%} total spread), so there is no "
            f"real trend to fit toward a finer-mesh estimate. This is not a "
            f"boundary artefact - it means the stress has already "
            f"converged, and that is a good outcome, not missing "
            f"information."
        )
    elif stress_extrapolation_null_reason == "insufficient_trend":
        detail_parts.append(
            "Peak stress has not been extrapolated: it is away from every "
            "boundary condition but does not show a clean, monotonically "
            "closing-in trend across the sizes tested, so no reliable "
            "estimate could be fit. This is different from a boundary "
            "singularity - it may simply need one or two more mesh sizes "
            "before a trend is clear."
        )
    elif (hex_study and stress_extrapolation_null_reason is not None
          and stress_extrapolation_null_reason not in ("boundary_singularity",
                                                       "boundary_status_unknown",
                                                       HEX_NULL_REASON, HEX_NOT_ALL_DIRECTIONS)):
        # G6.5.2.j: a hex study's own word; hex_study and hex_not_all_directions have their line
        # below (the lines of the terminal).
        detail_parts.append(
            f"Peak stress has not been extrapolated "
            f"({stress_extrapolation_null_reason})."
        )

    detail_parts.extend(hex_lines)

    if peeq_sentence is not None:
        detail_parts.append(peeq_sentence)

    return {
        "data": data,
        "narrative": {
            "headline": headline,
            "detail": " ".join(detail_parts),
        },
    }


def _verdict_class(word: str | None) -> str:
    """The banner colour of a verdict line on the page (G6.5.5.a): converged pass (green),
    not_settled fail (red), every other word and no verdict warn (amber)."""
    return {"converged": "pass", "not_settled": "fail"}.get(word, "warn")


def _html_verdict_block(data: dict[str, Any]) -> str:
    """The headline of the section on the page (G6.5.5.a): one banner per line of
    data["verdict_lines"] (the menu's verdict block), coloured by its verdict word (the largest
    displacement, the peak stress, then each watched entry in order), inside <div class="verdicts">."""
    verdicts = data.get("verdicts") or {}
    words = [(verdicts.get("displacement") or {}).get("verdict"),
             (verdicts.get("stress") or {}).get("verdict")]
    words += [entry.get("verdict") for entry in data.get("watched") or []]
    parts = ['<div class="verdicts">']
    for index, line in enumerate(data["verdict_lines"]):
        word = words[index] if index < len(words) else None
        parts.append(f'<div class="check {_verdict_class(word)}">{html.escape(line)}</div>')
    parts.append("</div>")
    return "".join(parts)


def _html_watched_entry(entry: dict[str, Any]) -> str:
    """One watched quantity on the page (G6.5.5.a): its heading, its table (element size, nodes,
    value, change; the force components of a reaction), its verdict line, the boundary-condition
    line where it touches one, the extrapolated value and the band line where they are given, and
    its plot. Every text is the data's own (_watched_report_entry)."""
    unit = entry.get("unit") or ""
    title = entry.get("description") or entry.get("quantity") or "A watched quantity"
    reaction = any("components" in row for row in entry["rows"])
    parts = [f'<p class="check-headline">{html.escape(title)}</p>',
             '<table class="data"><thead><tr><th>Element size (mm)</th><th>Nodes</th>'
             f"<th>Value ({html.escape(unit)})</th><th>Change</th>"
             + ("<th>Fx, Fy, Fz (N)</th>" if reaction else "") + "</tr></thead><tbody>"]
    for row in entry["rows"]:
        value, change = row.get("value"), row.get("change")
        cells = [f"{row.get('element_size'):g}" if isinstance(row.get("element_size"), (int, float))
                 else "-", html.escape(str(row.get("nodes"))),
                 f"{value:.6g}" if isinstance(value, (int, float)) else "n/a",
                 f"{change:.2%}" if isinstance(change, (int, float)) else "-"]
        if reaction:
            components = row.get("components")
            cells.append(", ".join(f"{c:.6g}" for c in components)
                         if isinstance(components, list) else "-")
        parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    parts.append("</tbody></table>")
    parts.append(f'<div class="check {_verdict_class(entry.get("verdict"))}">'
                 f'{html.escape(entry["verdict_line"])}</div>')
    for key in ("condition_line", "estimate_line", "band_line"):
        if entry.get(key):
            parts.append(f'<p class="narrative">{html.escape(entry[key])}</p>')
    if entry.get("plot_path"):
        parts.append(
            f'<img src="{html.escape(entry["plot_path"])}" '
            f'alt="{html.escape(str(entry.get("quantity")))} vs node count" class="render">'
        )
    return "\n".join(parts)


def _html_convergence(section: dict[str, Any] | None) -> str:
    if section is None:
        return "<p><em>No mesh convergence study was run for this run.</em></p>"

    data = section["data"]
    parts = []
    if data.get("verdict_lines"):
        # G6.5.5.a: the headline (the menu's verdict block) above the detail.
        parts.append(_html_verdict_block(data))
    if "auto_stop" in data:
        # G6.5.5.a: the stored stop of a study made by --auto (the menu's ended line).
        if data["auto_stop"] is None:
            auto_text = ("Refine until settled (--auto): the stored record of this study cannot "
                         "give its stop.")
        else:
            auto_text = (f"Refine until settled (--auto). Stopped: {data['auto_stop']}"
                         + (f" {data['auto_held']}" if data.get("auto_held") else ""))
        parts.append(f'<p class="narrative"><strong>{html.escape(auto_text)}</strong></p>')
    parts.append(f'<p class="narrative">{html.escape(section["narrative"]["detail"])}</p>')

    if data.get("divisions"):
        # Hex studies only: the divisions of each mesh as built (a tet section is unchanged).
        parts.append(
            '<table class="data"><thead><tr><th>Element size (mm)</th>'
            "<th>Divisions (along the length x across x across)</th></tr></thead><tbody>"
        )
        for size, divisions in zip(data["sizes_mm"], data["divisions"]):
            cell = " x ".join(str(count) for count in divisions) if divisions else "-"
            parts.append(f"<tr><td>{size:g}</td><td>{cell}</td></tr>")
        parts.append("</tbody></table>")

    parts.append(
        '<table class="data"><thead><tr><th>Element size (mm)</th><th>Nodes</th>'
        "<th>Max displacement (mm)</th><th>Peak stress (MPa)</th></tr></thead><tbody>"
    )
    for size, nodes, disp, stress in zip(
        data["sizes_mm"], data["nodes"], data["max_displacement_mm"], data["peak_mises_mpa"]
    ):
        stress_cell = f"{stress:.6g}" if stress is not None else "-"
        parts.append(
            f"<tr><td>{size:g}</td><td>{nodes}</td><td>{disp:.6g}</td>"
            f"<td>{stress_cell}</td></tr>"
        )
    parts.append("</tbody></table>")

    if "peeq_all_node" in data:
        parts.append(
            '<table class="data"><thead><tr><th>Element size (mm)</th>'
            "<th>Max PEEQ, all nodes</th><th>Max PEEQ, away from constraints</th>"
            "<th>Plastic state</th></tr></thead><tbody>"
        )
        for size, a, b, status, state in zip(
            data["sizes_mm"], data["peeq_all_node"], data["peeq_away_from_constraints"],
            data["peeq_away_status"], data["plastic_state"],
        ):
            a_cell = f"{a:.5g}" if a is not None else "-"
            b_cell = f"{b:.5g}" if b is not None else f"n/a ({html.escape(str(status))})"
            parts.append(
                f"<tr><td>{size:g}</td><td>{a_cell}</td><td>{b_cell}</td>"
                f"<td>{html.escape(str(state))}</td></tr>"
            )
        parts.append("</tbody></table>")
        parts.append(f"<p><em>{html.escape(data['peeq_provisional_note'])}</em></p>")

    if data.get("displacement_plot_path"):
        parts.append(
            f'<img src="{html.escape(data["displacement_plot_path"])}" '
            f'alt="Displacement vs mesh size" class="render">'
        )
    if data.get("stress_plot_path"):
        parts.append(
            f'<img src="{html.escape(data["stress_plot_path"])}" '
            f'alt="Peak stress vs mesh size" class="render">'
        )
    if data.get("peeq_plot_path"):
        parts.append(
            f'<img src="{html.escape(data["peeq_plot_path"])}" '
            f'alt="Plastic strain vs mesh size" class="render">'
        )

    if data.get("watched"):
        # G6.5.5.a: one part per watched quantity, after the study's own plots.
        parts.append("<h3>Watched quantities</h3>")
        for entry in data["watched"]:
            parts.append(_html_watched_entry(entry))

    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Section registry - ordered, independent, extensible
# --------------------------------------------------------------------------- #

SECTION_BUILDERS = [
    ("run_summary", "Run Summary", _data_run_summary, _html_run_summary),
    ("checks", "Check Banners", _data_checks, _html_checks),
    ("key_numbers", "Key Numbers", _data_key_numbers, _html_key_numbers),
    ("symmetry", "Symmetry", _data_symmetry, _html_symmetry),
    ("convergence", "Mesh Convergence", _data_convergence, _html_convergence),
    ("render", "Render", _data_render, _html_render),
]
"""
Each entry is (json_key, display_title, data_fn, html_fn). A future prompt
adds a new section by writing its own data_fn/html_fn pair and appending a
tuple here - build_report() below stays unchanged.
"""


_STYLE = """
* { box-sizing: border-box; }
body {
    font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    margin: 0; padding: 2rem 3rem 3.5rem; color: #1a1a1a; background: #f5f6f8;
    font-size: 17px;
}
h1 { margin: 0 0 1.75rem; font-size: 2rem; }
h2 { font-size: 1.3rem; text-transform: uppercase; letter-spacing: 0.04em;
     color: #444; margin: 0 0 1.1rem; }
h3 { font-size: 1.15rem; margin: 1.3rem 0 0.6rem; color: #333; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
        gap: 1.5rem; align-items: start; }
.panel { background: #fff; border: 1px solid #e0e2e6; border-radius: 10px;
         padding: 1.75rem 2rem; }
.panel.wide { grid-column: 1 / -1; }
.check-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 510px));
              gap: 1.25rem; align-items: start; justify-content: start; }
.check-card h3 { margin-top: 0; }
table.kv, table.data { border-collapse: collapse; width: 100%; margin: 0.7rem 0; }
table.kv th, table.data th { text-align: left; padding: 0.45rem 1.2rem 0.45rem 0;
    color: #666; font-weight: 600; font-size: 0.95rem; white-space: nowrap; }
table.data th { border-bottom: 1px solid #eee; }
table.kv td, table.data td { padding: 0.45rem 0; font-family: ui-monospace, "SF Mono",
    Consolas, monospace; font-size: 1rem; }
code { font-family: ui-monospace, "SF Mono", Consolas, monospace; background: #f0f1f3;
       padding: 0.15rem 0.4rem; border-radius: 4px; font-size: 0.9em; }
p.narrative { color: #444; line-height: 1.55; margin: 0.6rem 0; font-size: 0.98rem; }
.check { border-radius: 8px; padding: 1rem 1.2rem; margin: 0.6rem 0; }
.check.pass { background: #eef8f0; }
.check.fail { background: #fdeeee; }
.check.warn { background: #fff8e8; }
.check-headline { font-weight: 600; margin-bottom: 0.5rem; font-size: 1.05rem; }
.badge { display: inline-block; padding: 0.15rem 0.6rem; border-radius: 4px;
         font-size: 0.78rem; font-weight: 700; letter-spacing: 0.03em; margin-right: 0.5rem; }
.badge.pass { background: #2e7d32; color: #fff; }
.badge.fail { background: #c62828; color: #fff; }
.badge.warn { background: #f9a825; color: #1a1a1a; }
.render { max-width: 100%; width: 100%; border: 1px solid #e0e2e6; border-radius: 8px;
          display: block; }
figure { margin: 0 0 1.25rem; }
figcaption { font-size: 0.85rem; color: #555; margin-top: 0.4rem; }
"""


def build_report(project: str, run_name: str, run_dir: Path, results_dir: Path,
                 material: dict[str, Any] | None = None,
                 field_renders: list[dict[str, Any]] | None = None,
                 ) -> tuple[str, dict[str, Any]]:
    """
    Build the HTML report text and the mirrored JSON-serialisable data dict.

    Args:
        field_renders: Optional list of per-field render info dicts, as
            produced by viewing.quick_view.render_isometric_png() plus the
            scale_source/increment_caption/png_name keys view.py adds - one
            entry per field selected for a multi-field report. None (the
            default) keeps the single-render behaviour this function always
            had.

    Returns:
        (html_text, data) - data has one key per section (see
        SECTION_BUILDERS), each holding "data" and (where applicable)
        "narrative" sub-objects, ready for json.dumps.
    """
    run_dir = Path(run_dir)
    results_dir = Path(results_dir)

    data: dict[str, Any] = {}
    panels = []

    for key, title, data_fn, html_fn in SECTION_BUILDERS:
        if key == "run_summary":
            section = data_fn(project, run_name, run_dir, material)
        elif key == "checks":
            section = data_fn(results_dir)
        elif key == "key_numbers":
            section = data_fn(results_dir, material, run_dir)
        elif key == "symmetry":
            section = data_fn(results_dir)
        elif key == "convergence":
            section = data_fn(run_dir)
        elif key == "render":
            section = data_fn(run_dir, run_name, field_renders)
        else:
            section = data_fn()

        if key in ("symmetry", "convergence") and section is None:
            # Omit entirely for a run with no declared symmetry_plane, or no
            # convergence study on record - matching how the moment-
            # equilibrium sub-section only appears for an eccentric run,
            # not as a null/empty placeholder.
            continue

        data[key] = section
        wide = key in ("checks", "render")
        panel_class = "panel wide" if wide else "panel"
        panels.append(
            f'<div class="{panel_class}"><h2>{html.escape(title)}</h2>{html_fn(section)}</div>'
        )

    body = f'<div class="grid">{"".join(panels)}</div>'
    page = (
        f"<!doctype html>\n<html><head><meta charset='utf-8'>"
        f"<title>{html.escape(project)} / {html.escape(run_name)} - FEA Report</title>"
        f"<style>{_STYLE}</style></head><body>"
        f"<h1>{html.escape(project)} / {html.escape(run_name)}</h1>\n"
        f"{body}\n</body></html>\n"
    )
    return page, data


def write_report(project: str, run_name: str, run_dir: Path, results_dir: Path,
                 material: dict[str, Any] | None = None,
                 auto_open: bool = True,
                 field_renders: list[dict[str, Any]] | None = None,
                 ) -> tuple[Path, Path]:
    """
    Build and save both the HTML report and its mirrored JSON data file,
    named to match this project's pipeline_<run_name>.log convention:

        run_dir/report/report_<run_name>.html
        run_dir/report/report_data_<run_name>.json

    Detailed progress goes through the existing logging channel (log.info -
    file-only unless --verbose); a single clean confirmation line is
    printed directly, the same short-notice style the rest of this
    project's console output already uses.

    Returns:
        (html_path, json_path)
    """
    run_dir = Path(run_dir)
    html_text, data = build_report(
        project, run_name, run_dir, results_dir, material, field_renders,
    )

    html_path = run_layout.ensure_parent(run_layout.report_file(run_dir, run_name))
    json_path = run_layout.ensure_parent(run_layout.report_data_file(run_dir, run_name))

    html_path.write_text(html_text, encoding="utf-8")
    json_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    log.info("Report HTML written: %s", html_path)
    log.info("Report JSON written: %s", json_path)
    print(f"  Report saved: {html_path.name}")

    if auto_open:
        from viewing import native_gmsh  # the one FEA_NO_GUI predicate (G2.38.2.a)
        if native_gmsh.gui_disabled():
            print("  " + native_gmsh.window_refusal("The report"))
            return html_path, json_path
        try:
            # WINDOWS-UNTESTED [W-046]: webbrowser.open(path.resolve().as_uri()) hands a file:///C:/... URI to the default Windows handler (os.startfile), percent-encoding spaces and non-ASCII letters, and returns False when there is no handler (open-report turns that into an error; the report auto-open ignores it) | RISK: LOW | VERIFY: on a real Windows machine run `fea open-report` and the report auto-open on a project path with a space and with a non-ASCII letter and confirm the HTML report opens in the default browser
            webbrowser.open(html_path.resolve().as_uri())
        except Exception as exc:  # noqa: BLE001 - opening a browser is never load-bearing
            log.info("Could not auto-open the report in a browser: %s", exc)

    return html_path, json_path
