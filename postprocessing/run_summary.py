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
import math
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
static answer were saved and read back, and that no validation case checked: its phrase never says
"trusted". G5.2.2.g (F5 a) keeps it for a run with a first positive factor (the table, the critical
loads and the notes stand in the RESULT block); a run with NO positive factor ends STATUS_UNTRUSTED
instead (exit 2, NO_POSITIVE_TEXT its one reason). G5.2.2.j: a buckling run whose validation case
buckling_euler_column ended PASS (exit 0) is STATUS_TRUSTED; one whose case ended FAIL or INCONCLUSIVE
is STATUS_UNTRUSTED (exit 2). PROVISIONAL wording."""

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
    inside the run folder). Since G5.2.2.g the first line of buckling_block_lines (the table, the first
    positive factor and the notes follow it)."""
    return f"Buckling factors: {found} found of {asked} asked ({table_path})"


def buckling_status_phrase(results_dir: Path) -> str:
    """G5.2.2.j: the Status phrase run.py gives a buckling run that ended with exit 0, read back from its
    files: STATUS_TRUSTED when results/validation_report.json (core.run_layout) is the report of the
    buckling case with the state "pass", else STATUS_BUCKLING (no such file: the run asked no case;
    every run start removes the files of the earlier solve). A report that cannot be read raises."""
    from solving.analysis_options import BUCKLING_CASE
    path = run_layout.validation_report_file(results_dir)
    if not path.is_file():
        return STATUS_BUCKLING
    report = json.loads(path.read_text(encoding="utf-8"))
    passed = isinstance(report, dict) and report.get("case") == BUCKLING_CASE and report.get("state") == "pass"
    return STATUS_TRUSTED if passed else STATUS_BUCKLING


# --------------------------------------------------------------------------- the buckling block (G5.2.2.g)
EQUAL_FIRST_REL = 0.01
"""F3 of plan G5.2.2.g: the two smallest positive factors f1 <= f2 are an EQUAL FIRST PAIR when
(f2 - f1) <= EQUAL_FIRST_REL x f1. 0.01 is the default accuracy of CalculiX's *BUCKLE step (SCOUT
G5.2.1.a:17): the convergence tolerance of its eigen-iteration, not a measure of physical equality.
PROVISIONAL: the gap between the near-equal factors of a real square section is measured in G5.2.2.k."""

NOTE_UPPER_BOUND = "upper_bound"
NOTE_LOWEST_NOT_PROVEN = "lowest_not_proven"
NOTE_SCALED_TOGETHER = "loads_scaled_together"
NOTE_AT_OR_BELOW_ONE = "at_or_below_one"
NOTE_REVERSED = "reversed_load"
NOTE_NO_POSITIVE = "no_positive"
NOTE_FEWER = "fewer_found"
NOTE_EQUAL_FIRST = "equal_first"
NOTE_PRESSURE = "pressure_fixed_direction"
BUCKLING_NOTE_IDS = (NOTE_UPPER_BOUND, NOTE_LOWEST_NOT_PROVEN, NOTE_SCALED_TOGETHER, NOTE_AT_OR_BELOW_ONE,
                     NOTE_REVERSED, NOTE_NO_POSITIVE, NOTE_FEWER, NOTE_EQUAL_FIRST, NOTE_PRESSURE)
"""The ids of the notes of a buckling block, in the order they are listed. The first three stand on
every block; each other one only when the stored table shows it (a note present = its flag set)."""

UPPER_BOUND_TEXT = ("a linear buckling factor is an upper bound: imperfections, and material that stops "
                    "behaving elastically, make a real part buckle at a lower load")
LOWEST_NOT_PROVEN_TEXT = ("it is not proven that the lowest buckling factor of the part is among the factors "
                          "found: the solver can miss a factor, so a lower one may exist")
SCALED_TOGETHER_TEXT = ("every factor multiplies all applied loads together: the critical loads of one row "
                        "are reached at the same time, never one load alone")
NO_POSITIVE_TEXT = ("no positive buckling factor was found, so no critical load of the loads as applied is "
                    "known: ask for more factors, or check the direction of the loads")
"""The note no_positive and the ONE untrusted reason of a buckling run with no positive factor (F5 b)."""
PRESSURE_TEXT = ("a pressure keeps its direction in this analysis: it does not turn with the surface as "
                 "the part buckles")


class BucklingTableError(ValueError):
    """A stored buckling factor table that the block builder cannot show (plan G5.2.2.g F4, amendment
    A4): its message is ONE line that names what is wrong. run.py turns it into a PipelineError inside
    the marker of a run not completed (exit 1); `fea summary --json` answers status error (1)."""


def _one_line(text: str) -> str:
    """The text on one line: each line end becomes one blank (nothing else is changed)."""
    return " ".join(str(text).splitlines())


def buckling_table_in_run() -> str:
    """The path of the factor table inside a run folder, POSIX form ("results/buckling_factors.json"),
    from core/run_layout.py: the `table_path` of every block."""
    return run_layout.buckling_factors_file(run_layout.results_dir(".")).as_posix()


def _whole(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BucklingTableError(f"{what} is not a whole number ({value!r})")
    return value


def _applied_load(entry, index: int) -> dict:
    """One load of applied_loads as the solver-input builder reads it (solving/pygccx_builder.py:
    type = str(entry.get("type", "force")).lower(); float() of the magnitude or of each value of the
    vector): a force is the resultant |F| in N, a pressure its magnitude as written, sign kept, in MPa."""
    where = f"applied load {index}"
    if not isinstance(entry, dict):
        raise BucklingTableError(f"{where} is not an object ({entry!r})")
    kind = str(entry.get("type", "force")).lower()
    if "target" not in entry:
        raise BucklingTableError(f"{where} has no target")
    if kind == "force":
        vector = [float(v) for v in entry["vector"]]
        if len(vector) != 3:
            raise BucklingTableError(f"the vector of {where} does not hold three numbers ({entry['vector']!r})")
        value, unit = math.hypot(*vector), "N"
    elif kind == "pressure":
        value, unit = float(entry["magnitude"]), "MPa"
    else:
        raise BucklingTableError(f"the type of {where} is {kind!r}, neither 'force' nor 'pressure': no "
                                 f"applied value can be given for it")
    if not math.isfinite(value):
        raise BucklingTableError(f"the value of {where} is not a finite number ({value!r})")
    return {"target": str(entry["target"]), "type": kind, "value": value, "unit": unit}


def _notes(asked: int, found: int, rows: list, positive: list, loads: list) -> list:
    """The notes of a block in the order of BUCKLING_NOTE_IDS (F2 as amendment A2, F3, F5)."""
    def text_of(number, factor) -> str:
        return f"no. {number} ({factor:.7g})"

    notes = [{"id": NOTE_UPPER_BOUND, "text": UPPER_BOUND_TEXT},
             {"id": NOTE_LOWEST_NOT_PROVEN, "text": LOWEST_NOT_PROVEN_TEXT},
             {"id": NOTE_SCALED_TOGETHER, "text": SCALED_TOGETHER_TEXT}]
    if positive and positive[0]["factor"] <= 1.0:
        first = positive[0]
        notes.append({"id": NOTE_AT_OR_BELOW_ONE, "text": (
            f"the first positive factor, {text_of(first['number'], first['factor'])}, is at or below 1: the "
            f"part is predicted to buckle at or below the applied loads")})
    negative = [row for row in rows if row["factor"] < 0.0]
    if negative:
        named = ", ".join(text_of(row["number"], row["factor"]) for row in negative)
        notes.append({"id": NOTE_REVERSED, "text": (
            f"negative factor{'s' if len(negative) != 1 else ''} {named}: buckling under the loads reversed in "
            f"direction; a negative factor is never the first positive factor, and its critical loads are "
            f"loads of the reversed direction")})
    if not positive:
        notes.append({"id": NOTE_NO_POSITIVE, "text": NO_POSITIVE_TEXT})
    if found < asked:
        notes.append({"id": NOTE_FEWER, "text": f"fewer factors were found than asked: {found} of {asked}"})
    if len(positive) >= 2 and positive[1]["factor"] - positive[0]["factor"] <= EQUAL_FIRST_REL * positive[0]["factor"]:
        one, two = positive[0], positive[1]
        notes.append({"id": NOTE_EQUAL_FIRST, "text": (
            f"the two lowest positive factors, {text_of(one['number'], one['factor'])} and "
            f"{text_of(two['number'], two['factor'])}, are equal within {EQUAL_FIRST_REL * 100:g} %: the "
            f"buckled shape may lie in any direction between their two shapes")})
    if any(load["type"] == "pressure" for load in loads):
        notes.append({"id": NOTE_PRESSURE, "text": PRESSURE_TEXT})
    return notes


def buckling_block(table: dict) -> dict:
    """The ONE builder of what a buckling run tells the analyst (plan G5.2.2.g F1 to F6): it takes the
    content of results/buckling_factors.json and returns the object `buckling` of `fea run --json` and
    of `fea summary --json`, which run_summary.txt and the screen of `fea run` show as text
    (buckling_block_lines). No door computes a product of its own.
        {factors_asked, factors_found, table_path ("results/buckling_factors.json"),
         applied_loads [{target, type "force"|"pressure", value, unit "N"|"MPa"}] in the order of LOADS,
         factors [{number, factor, critical_loads [one per applied load, same order]}] in FILE order,
             sign kept, never sorted,
         first_positive {number, factor, critical_loads} or null,
         notes [{id, text}] (ids BUCKLING_NOTE_IDS)}
    critical load = factor x the applied value of the load (every load scaled together). FIRST
    POSITIVE = the smallest factor > 0 (never the first in file order); on equal values the lower
    number. A note at_or_below_one when that factor is <= 1.0; equal_first by EQUAL_FIRST_REL.
    Anything it cannot show (a key missing, a count that does not match its rows, a factor that is not
    a finite number, a load type that is neither force nor pressure, a value or product that is not
    finite) raises BucklingTableError with ONE line; never a guess."""
    try:
        if not isinstance(table, dict):
            raise BucklingTableError(f"the table is not an object ({type(table).__name__})")
        asked = _whole(table["factors_asked"], "factors_asked")
        found = _whole(table["factors_found"], "factors_found")
        entries = table["factors"]
        if not isinstance(entries, list):
            raise BucklingTableError(f"factors is not a list ({type(entries).__name__})")
        if found != len(entries):
            raise BucklingTableError(f"factors_found is {found} but the table holds {len(entries)} factors")
        loads_in = table["applied_loads"]
        if not isinstance(loads_in, list):
            raise BucklingTableError(f"applied_loads is not a list ({type(loads_in).__name__})")
        loads = [_applied_load(entry, index) for index, entry in enumerate(loads_in, start=1)]
        rows = []
        for index, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                raise BucklingTableError(f"factor entry {index} is not an object ({entry!r})")
            number = _whole(entry["number"], f"the number of factor entry {index}")
            factor = entry["factor"]
            if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor):
                raise BucklingTableError(f"factor no. {number} is not a finite number ({factor!r})")
            factor = float(factor)
            critical = [factor * load["value"] for load in loads]
            for load_index, value in enumerate(critical, start=1):
                if not math.isfinite(value):
                    raise BucklingTableError(f"the critical load of factor no. {number} on applied load "
                                             f"{load_index} is not a finite number ({value!r})")
            rows.append({"number": number, "factor": factor, "critical_loads": critical})
        order = sorted(range(len(rows)), key=lambda i: (rows[i]["factor"], rows[i]["number"], i))
        positive = [rows[i] for i in order if rows[i]["factor"] > 0.0]
        first = positive[0] if positive else None
        return {"factors_asked": asked,
                "factors_found": found,
                "table_path": buckling_table_in_run(),
                "applied_loads": loads,
                "factors": rows,
                "first_positive": None if first is None else {
                    "number": first["number"], "factor": first["factor"],
                    "critical_loads": list(first["critical_loads"])},
                "notes": _notes(asked, found, rows, positive, loads)}
    except BucklingTableError as exc:
        raise BucklingTableError(_one_line(f"The buckling factor table cannot be shown: {exc}")) from None
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError) as exc:
        what = f"the key {exc} is missing" if isinstance(exc, KeyError) else f"{type(exc).__name__}: {exc}"
        raise BucklingTableError(_one_line(f"The buckling factor table cannot be shown: {what}")) from exc


def buckling_block_of_file(table_path) -> dict:
    """buckling_block of a stored results/buckling_factors.json; a file that cannot be read as JSON
    raises BucklingTableError too. The message names the file, on ONE line."""
    path = Path(table_path)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BucklingTableError(_one_line(f"{path} could not be read as a buckling factor table "
                                           f"({type(exc).__name__}: {exc})")) from exc
    try:
        return buckling_block(table)
    except BucklingTableError as exc:
        raise BucklingTableError(_one_line(f"{path}: {exc}")) from None


def buckling_block_lines(block: dict) -> list[str]:
    """The block of a buckling run as text (the RESULT block of run_summary.txt and the screen of
    `fea run`): the line of buckling_result_line, the applied loads, the table (No., factor .7g, one
    critical-load column per load .6g with its unit; rows in file order), the first positive factor,
    then one `Note        :` line per note. Display rounding only: the numbers are the block's."""
    loads = block["applied_loads"]
    lines = [buckling_result_line(block["factors_found"], block["factors_asked"], block["table_path"])]
    lines += [f"Applied load {index}: {load['target']}, {load['type']}, {load['value']:.6g} {load['unit']}"
              for index, load in enumerate(loads, start=1)]
    heads = [f"Critical load {index} ({load['unit']})" for index, load in enumerate(loads, start=1)]
    widths = [max(len(head), 14) for head in heads]
    lines.append(f"{'No.':>4}  {'Factor':>14}" + "".join(f"  {head:>{width}}" for head, width in zip(heads, widths)))
    for row in block["factors"]:
        lines.append(f"{row['number']:>4}  {row['factor']:>14.7g}"
                     + "".join(f"  {value:>{width}.6g}" for value, width in zip(row["critical_loads"], widths)))
    first = block["first_positive"]
    if first is None:
        lines.append("First positive factor: none")
    else:
        said = ", ".join(f"{value:.6g} {load['unit']}" for value, load in zip(first["critical_loads"], loads))
        lines.append(f"First positive factor: no. {first['number']}, {first['factor']:.7g} "
                     f"(critical loads: {said})")
    lines += [f"Note        : {note['text']}" for note in block["notes"]]
    return lines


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


def _describe_centrifugal(centrifugal: dict[str, Any]) -> str:
    """G7.1.2.a: one line for the centrifugal load run.py recorded (centrifugal_options.summary_record):
    the speed as entered with its unit, omega, the axis point and its unit direction."""
    from solving.centrifugal_options import SCOPE, exact_text
    point = ", ".join(exact_text(v) for v in centrifugal.get("axis_point", []))
    direction = ", ".join(f"{float(v):.6g}" for v in centrifugal.get("unit_direction", []))
    return (f"{exact_text(centrifugal.get('speed', 0.0))} {centrifugal.get('unit')} (omega "
            f"{float(centrifugal.get('omega', 0.0)):.6g} rad/s) about the axis through ({point}) mm along "
            f"({direction}) ({SCOPE}; not solved in this version)")


def _describe_constraint(c: dict[str, Any], local_axes: Any = None) -> str:
    """One Constraints line. A plain entry reads exactly as it always did; an entry with a
    "value" is a prescribed displacement and is described WITH its value and direction (L2.2),
    never as a bare "dof [1]" that reads like a zero support. G7.2.2.a: an entry that names a
    system of local axes is described in that system's own letters (local_axes_options.describe_entry;
    `local_axes`: what run.py recorded, local_axes_options.summary_record), never in global x, y, z."""
    line = f"  {c.get('target')}: dof {list(c.get('dof', []))}"
    if isinstance(c, dict) and "system" in c:
        from solving import local_axes_options
        return f"{line} - {local_axes_options.describe_entry(c, local_axes_options.options_of_record(local_axes))}"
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
    centrifugal = rec.get("centrifugal")        # G7.1.2.a: recorded only on a run with the block
    driven = [c for c in rec.get("constraints", []) if isinstance(c, dict) and "value" in c]
    setup += [f"  {_describe_load(l)}" for l in rec.get("loads", [])] or [
        "  none (the only loads are gravity and the centrifugal load, below)" if gravity and centrifugal else
        "  none (the only load is gravity, below)" if gravity else
        "  none (the only load is the centrifugal load, below)" if centrifugal else
        "  none (the run is driven by a prescribed displacement, below)" if driven else
        "  none read"]
    if gravity:
        setup.append(f"Gravity        : {_describe_gravity(gravity)}")
    if centrifugal:
        setup.append(f"Centrifugal    : {_describe_centrifugal(centrifugal)}")
    local_axes = rec.get("local_axes")          # G7.2.2.a: recorded only on a run with the block
    if local_axes:
        setup += [f"Local axes     : {line} (not solved in this version)" for line in local_axes.get("lines", [])]
    setup.append("Constraints (as applied):")
    setup += [_describe_constraint(c, local_axes) for c in rec.get("constraints", [])] or ["  none read"]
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
        # table is; G5.2.2.g: then the block of the ONE builder (buckling_block, called by run.py on the
        # table read back): the applied loads, the factor table with its critical loads, the first
        # positive factor and the notes.
        out += _lines_for("RESULT", buckling_block_lines(buckling["block"]))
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
