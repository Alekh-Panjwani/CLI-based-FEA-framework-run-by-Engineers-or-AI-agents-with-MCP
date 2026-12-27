"""
run_summary.txt: one plain-text record of a run, written into the run folder at
the end of EVERY run (a pass, an untrusted result, a resource stop or an error),
so that what happened is readable later from the project itself and through the
./fea menu ("Run Summary"), not only from the console.

run.py collects the facts into a plain dictionary while it works and hands it to
write_run_summary() from a wrapper that always runs, so a failure in any later
step (VTU export, report generation) can never prevent the file from being
written. Nothing here computes a result; it only restates what the run produced.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from core import run_json, run_layout


STATUS_TRUSTED = "COMPLETED - result trusted"
STATUS_UNTRUSTED = "COMPLETED - RESULT NOT TRUSTED"
STATUS_STOP = "RESOURCE STOP - run NOT completed"
STATUS_ERROR = "ERROR - run NOT completed"
STATUS_MODAL = "COMPLETED - modal result (no check of a modal result is built yet)"
"""G5.1.2.e: a modal run whose frequency step completed and whose mode table and mode shapes were saved.
No check judges a modal result in this version, so the phrase never says "trusted"."""

MODAL_NOT_APPLICABLE = "not applicable: modal run"
"""The EQUILIBRIUM and VALIDATION lines of a modal run (run.py sets them; no static check runs)."""

STATUS_BUCKLING = "COMPLETED - buckling factors not checked yet"
"""G5.2.2.f: a buckling run whose buckling step completed and whose factor table, buckled shapes and
static answer were saved and read back. No check judges a buckling result in this version (G5.2.2.g),
so the phrase never says "trusted". PROVISIONAL wording until that check exists."""

BUCKLING_NOT_APPLICABLE = "not applicable: buckling run"
"""The EQUILIBRIUM and VALIDATION lines of a buckling run (run.py sets them; no static check runs)."""

STATUS_WORD = {
    STATUS_TRUSTED: run_json.OK,
    STATUS_MODAL: run_json.OK,
    STATUS_BUCKLING: run_json.OK,
    STATUS_UNTRUSTED: run_json.UNTRUSTED,
    STATUS_STOP: run_json.RESOURCE_STOP,
    STATUS_ERROR: run_json.ERROR,
}
"""The machine status word of `fea run --json` (core/run_json.py) for each human phrase above: the ONE
table, phrase <-> word. run.py sets the phrase where the outcome is decided and reads the word from
here, so the word of a run is never worked out from an exit number (exit 2 is also a usage error)."""


def buckling_result_line(found: int, asked: int, table_path: str) -> str:
    """G5.2.2.f: the ONE line of a buckling result, in the RESULT block of run_summary.txt and on the
    screen of `fea run`: how many factors were found of how many asked and where the table is (its path
    inside the run folder). No range, no first and no lowest factor in this version (G5.2.2.g)."""
    return f"Buckling factors: {found} found of {asked} asked ({table_path})"


NO_SOLVE_SENTENCE = "No solve ran to its end in this run."
"""The whole SOLVER block of a summary when the run holds no solver log (G-H.14.2.b2)."""

# --------------------------------------------------------------------------- the modal table (G5.1.2.f)
MODAL_SHARE_LINES = (
    "Share = effective mass of the mode / total effective mass of the direction (the .dat's TOTAL",
    "EFFECTIVE MASS); Total = the running total of the shares, in the order of the table.",
    "The total effective mass counts only the mass on DOFs that are not held, so summed over every",
    "mode of the model the running total reaches 1; what it lacks of 1 is carried by the modes not",
    "computed. No pass or fail is given on the running total.")
"""The lines under the mode table of a modal run (SCOUT G5.1.1.a:27, :31): what a share is divided by."""

RIGID_ROW_MARK = "rigid-body mode"
"""The mark at the end of a row of a rigid-body mode (run.is_rigid_body): never shown as an elastic mode."""


def _number_or_null(value) -> float | None:
    """A share or running total as stored: a number, or null. Anything else is refused (TypeError)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"a share or running total must be a number or null, not {value!r}")
    return float(value)


def modes_of_table(table_path) -> dict:
    """The ONE reader of a stored results/mode_table.json (G5.1.2.f, CRITIC_PLAN C-5): the object
    `modes` of `fea run --json` and of `fea summary --json`, and what the summary's mode table shows.
    Nothing is computed here: the shares, running totals, rigid-body marks and notes are the run's
    (run.mode_table); X, Y and Z are the first three of its six columns.
        {mode_table_path, asked, range_hz (null or [low, high]), found, notes [{id, text}],
         rows [{mode, frequency_hz, share [X, Y, Z], running_total [X, Y, Z], rigid_body}]}
    A file that cannot be read or lacks a key raises (OSError, ValueError, KeyError, TypeError,
    IndexError); the callers say so, never a guess."""
    path = Path(table_path)
    table = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for entry in table["modes"]:
        if type(entry["rigid_body"]) is not bool:
            raise TypeError(f"rigid_body of mode {entry['mode']!r} is not true or false")
        rows.append({"mode": int(entry["mode"]), "frequency_hz": float(entry["frequency_hz"]),
                     "share": [_number_or_null(entry["share_of_total"][d]) for d in range(3)],
                     "running_total": [_number_or_null(entry["running_total"][d]) for d in range(3)],
                     "rigid_body": entry["rigid_body"]})
    span = table["range_hz"]
    return {"mode_table_path": str(path),
            "asked": int(table["asked"]),
            "range_hz": None if span is None else [float(span[0]), float(span[1])],
            "found": len(rows),
            "notes": [{"id": str(note["id"]), "text": str(note["text"])} for note in table["notes"]],
            "rows": rows}


def modal_table_lines(modes: dict) -> list[str]:
    """The mode table of a modal run as text (run_summary.txt and the screen of `fea run`): one row per
    mode (number, frequency in Hz, share and running total in X, Y and Z, rounded for display only;
    `-` where the total is 0; a rigid-body mode marked RIGID_ROW_MARK), MODAL_SHARE_LINES, then one
    `Note        :` line per note of the run."""
    def cell(value) -> str:
        return f"{'-':>8}" if value is None else f"{value:8.3f}"

    lines = [f"{'Mode':>4}  {'Frequency (Hz)':>14}  {'Share X':>8}{'Share Y':>9}{'Share Z':>9}  "
             f"{'Total X':>8}{'Total Y':>9}{'Total Z':>9}"]
    for row in modes["rows"]:
        text = (f"{row['mode']:>4}  {row['frequency_hz']:>14.6g}  "
                f"{cell(row['share'][0])} {cell(row['share'][1])} {cell(row['share'][2])}  "
                f"{cell(row['running_total'][0])} {cell(row['running_total'][1])} {cell(row['running_total'][2])}")
        if row["rigid_body"]:
            text += f"  {RIGID_ROW_MARK}"
        lines.append(text)
    lines += list(MODAL_SHARE_LINES)
    lines += [f"Note        : {note['text']}" for note in modes["notes"]]
    return lines


def _solver_facts(results_dir: Path) -> dict[str, str]:
    """Elapsed time, peak memory, the memory figure, the counted guard passes and the exit
    status from the solver log header (the keys solving/solve_runner.py writes; a log of an
    older run that holds only `peak resident MB` shows no peak here: clean break)."""
    facts: dict[str, str] = {}
    logs = run_layout.solver_log_files(results_dir)
    if not logs:
        return facts
    try:
        head = logs[-1].read_text(encoding="utf-8", errors="replace")[:4000]
    except OSError:
        return facts
    for key, label in (("elapsed seconds", "elapsed"), ("peak memory MB", "peak_mb"),
                       ("memory figure", "memory_figure"), ("memory passes", "memory_passes"),
                       ("exit status", "exit_status"), ("solver", "solver")):
        match = re.search(rf"^{key}\s*:\s*(.+)$", head, re.MULTILINE | re.IGNORECASE)
        if match:
            facts[label] = match.group(1).strip()
    return facts


def _lines_for(title: str, rows: list[str]) -> list[str]:
    return ["", title, "-" * 70, *rows]


def _describe_load(load: dict[str, Any]) -> str:
    kind = str(load.get("type", "force")).lower()
    if kind == "pressure":
        text = f"{load.get('target')}: pressure {load.get('magnitude')} MPa"
    else:
        text = f"{load.get('target')}: force {list(load.get('vector', []))} N"
    if load.get("offset"):
        text += f", offset {list(load['offset'])} mm"
    return text


def _describe_gravity(gravity: dict[str, Any]) -> str:
    direction = ", ".join(f"{float(v):.6g}" for v in gravity.get("direction", []))
    return f"direction ({direction}), g = {float(gravity.get('g', 0.0)):g} mm/s^2 (self-weight, whole body)"


def _describe_constraint(c: dict[str, Any]) -> str:
    """One Constraints line. A plain entry reads exactly as it always did; an entry with a
    "value" is a prescribed displacement and is described WITH its value and direction (L2.2),
    never as a bare "dof [1]" that reads like a zero support."""
    line = f"  {c.get('target')}: dof {list(c.get('dof', []))}"
    if isinstance(c, dict) and "value" in c:
        from solving.displacement_options import describe_entry
        line += f" - {describe_entry(c)}"
    return line


def _describe_mesh_settings(rec: dict) -> str:
    """Plain words for the mesh attempt that was kept. The fallback flag decides;
    the ladder gives only the optimisation mode number (it also carries a
    curvature multiplier, not named here)."""
    if not rec.get("mesh_fallback_used"):
        return "as requested"
    from meshing import mesher
    for index, (name, hoo, _mult) in enumerate(mesher.FALLBACK_LADDER):
        if name == rec.get("mesh_rung") and index > 0:
            return (f"fallback, curved-element optimisation mode {hoo} "
                    "(the requested settings failed, see mesh_state.json)")
    return "fallback (the requested settings failed, see mesh_state.json)"


def build_text(rec: dict[str, Any], run_dir: Path) -> str:
    """The text of run_summary.txt from the collected record."""
    run_dir = Path(run_dir)
    status = rec.get("status", STATUS_ERROR)
    code = rec.get("exit_code")
    out = [
        "RUN SUMMARY",
        "=" * 70,
        f"Written     : {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Project     : {rec.get('project', run_layout.project_dir_of(run_dir).name)}",
        f"Run         : {rec.get('run', run_layout.ref_of(run_dir))}",
        f"Run folder  : {run_dir}",
        f"Exit code   : {code}",
        f"Status      : {status}",
    ]
    if rec.get("reason"):
        out.append(f"Reason      : {rec['reason']}")
    for reason in rec.get("untrusted", []):
        out.append(f"Not trusted : {reason}")

    out += _lines_for("RESOURCE CHECK", [rec.get("resource_check", "not reached")])

    setup = []
    setup.append(f"Analysis type : {rec.get('analysis', 'not reached')}")
    setup.append(f"Material      : {rec.get('material', 'not reached')}")
    setup.append("Loads (as applied):")
    gravity = rec.get("gravity")
    driven = [c for c in rec.get("constraints", []) if isinstance(c, dict) and "value" in c]
    setup += [f"  {_describe_load(l)}" for l in rec.get("loads", [])] or [
        "  none (the only load is gravity, below)" if gravity else
        "  none (the run is driven by a prescribed displacement, below)" if driven else
        "  none read"]
    if gravity:
        setup.append(f"Gravity        : {_describe_gravity(gravity)}")
    setup.append("Constraints (as applied):")
    setup += [_describe_constraint(c) for c in rec.get("constraints", [])] or ["  none read"]
    if rec.get("symmetry_plane"):
        setup.append(f"Symmetry plane : {rec['symmetry_plane']}")
    out += _lines_for("SETUP", setup)

    mesh = [f"Mesh type     : {rec.get('mesher', 'not reached')}",
            f"Element size  : {rec.get('element_size', 'not reached')} mm",
            f"Node count    : {rec.get('nodes', 'not reached')}"]
    if rec.get("mesh_rung"):
        mesh.append(f"Mesh settings : {_describe_mesh_settings(rec)}")
        mesh.append(f"Smallest elem : {rec.get('mesh_min_element_size')} mm; min scaled Jacobian "
                    f"{rec.get('mesh_min_scaled_jacobian')}; curvature elements "
                    f"{rec.get('mesh_effective_curvature')}")
    out += _lines_for("MESH", mesh)

    # G-H.14.2.b2: a run start removes the solver log of the earlier solve (run.py, G-H.14.2.b1), so
    # a solver log in the run is the log of THIS run. With none (the start was refused before the
    # solve, or the solve was interrupted before its log was written) the whole block is ONE
    # sentence: no line of it can then carry a figure of an earlier solve. A solve that ran to its
    # end, also one that failed, prints its own time, memory and status.
    results_dir = run_layout.results_dir(run_dir)
    if not run_layout.solver_log_files(results_dir):
        solver = [NO_SOLVE_SENTENCE]
    else:
        facts = _solver_facts(results_dir)
        solver = [f"Solver time   : {facts.get('elapsed', 'not available')} s",
                  f"Peak memory   : {facts.get('peak_mb', 'not available')} MB (solver process)",
                  f"Memory figure : {facts.get('memory_figure', 'not available')}",
                  f"Memory passes : {facts.get('memory_passes', 'not available')}",
                  f"Solver status : {facts.get('exit_status', 'not available')}"]
    out += _lines_for("SOLVER", solver)

    res = rec.get("results")
    modal = rec.get("modal_result")
    buckling = rec.get("buckling_result")
    if buckling:
        # G5.2.2.f: a buckling run says how many factors were found of how many asked and where the
        # table is; nothing more until a check of a buckling result exists (G5.2.2.g).
        out += _lines_for("RESULT", [buckling_result_line(buckling["found"], buckling["asked"],
                                                          buckling["table_in_run"])])
    elif modal:
        # G5.1.2.e: a modal run names how many modes were found and where the mode table is;
        # G5.1.2.f: then the table itself (modal_table_lines) with the notes of the run.
        rows = [
            f"Modes found : {modal['modes']} ({modal['first_hz']:.6g} to {modal['last_hz']:.6g} Hz)",
            f"Mode table  : {modal['mode_table']}"]
        if modal.get("table") is not None:
            rows += ["", *modal_table_lines(modal["table"])]
        out += _lines_for("RESULT", rows)
    elif res:
        rows = [f"Peak displacement          : {res['peak_displacement']:.6g} mm at node {res['peak_displacement_node']}",
                f"Peak von Mises (whole model): {res['peak_mises']:.6g} MPa at node {res['peak_mises_node']}"]
        if res.get("clean_peak") is not None:
            rows.append(f"Peak away from constraints : {res['clean_peak']:.6g} MPa at node {res['clean_node']}")
        else:
            rows.append("Peak away from constraints : not available")
        if res.get("yield_ratio") is not None:
            rows.append(f"Yield ratio (whole model)  : {res['yield_ratio']:.2f} of {res['yield_strength']:g} MPa")
        if res.get("clean_yield_ratio") is not None:
            rows.append(f"Yield ratio (clean peak)   : {res['clean_yield_ratio']:.2f}")
        if res.get("plastic_state"):
            rows.append(f"Plastic state              : {res['plastic_state']}")
        out += _lines_for("RESULT", rows)
    else:
        out += _lines_for("RESULT", ["no result was produced"])

    out += _lines_for("EQUILIBRIUM", [rec.get("equilibrium", "not reached")])
    out += _lines_for("VALIDATION", [rec.get("validation", "not requested")])

    banners = list(rec.get("banners", []))
    warnings = list(rec.get("warnings", []))
    if banners:
        out += ["", "BANNERS", "-" * 70]
        for banner in banners:
            out += [line for line in banner.splitlines() if line.strip("= ")]
            out.append("")
    out += _lines_for("WARNINGS", warnings or ["none recorded"])

    files = [path.name for path in (run_layout.setup_dir(run_dir), run_layout.mesh_dir(run_dir),
                                    run_layout.results_dir(run_dir),
                                    run_layout.report_dir(run_dir)) if path.exists()]
    out += _lines_for("FILES IN THE RUN FOLDER", [", ".join(files) or "none"])
    if rec.get("report_note"):
        out.append(rec["report_note"])
    return "\n".join(out).rstrip() + "\n"


def write_run_summary(rec: dict[str, Any], run_dir: Path) -> Path:
    """Write run_summary.txt (UTF-8) into the run folder and return its path."""
    path = run_layout.summary_file(run_dir)
    path.write_text(build_text(rec, run_dir), encoding="utf-8")
    return path
