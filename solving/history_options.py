"""
Load history settings (G8.2.2.b): the named load curves of a run, its history (duration, output
count, response place) and the curve each load names.

THE ONE RULE MODULE of these settings: tagging/setup_config.py (`fea setup --config`) and
solving/presolve_checks.py (`fea run`, `fea presolve-check`) call history_problems; no second copy
of a rule stands elsewhere. The shapes, their parameters, the CSV reader and the rule of the output
times are those of core/load_curves.py, imported and never copied. Nothing here meshes, solves or
writes; read_csv_curves (called at set-up only) reads CSV files.

IN run_config.py (every name is optional; a run without them is written as before, byte for byte):

    CURVES = {"<name>": {"shape": <one of core.load_curves.SHAPES>, <its parameters>}, ...}
        A table curve holds its points ("points": [[time, factor], ...]). A "csv" path is read ONCE
        at set-up and only its points are stored, with one comment line above CURVES that names the
        file and its sha256; a "csv" key in run_config.py itself is refused (branch csv_not_stored).
    HISTORY = {"duration": D, "output_count": n, "response": "<TAG>"}
        duration and output_count are required (the rules of core.load_curves.output_times);
        response is optional: the tag where a later leaf reads the response against time (absent:
        no response place, never a guessed tag).
    "curve": "<name>"
        in a force or a pressure entry of LOADS, in GRAVITY, and in a CONSTRAINTS entry that
        carries a "value" (a driven displacement). A load without a curve is held at its full value
        for the whole history.

In the JSON configuration of `fea setup --config` the same, in lower case: "curves", "history", and
"curve" inside an entry and inside "gravity". A relative "csv" path there is taken from the folder
of the configuration file; a configuration read from standard input has no folder, so a relative
path is refused there (branch csv_relative).

A CURVE NAME is case-sensitive: 1 to NAME_MAX_CHARS characters, each an ASCII letter, a digit, "_"
or "-".

THIS VERSION judges a load history for a linear static run only: it is refused with a modal or a
buckling analysis, with any validation case, with plasticity, with large deflection (nlgeom) and
with a symmetry plane, and (G7.1.2.b) with a centrifugal load (spin-up on a curve is not
validated). `fea run` refuses a run that holds HISTORY or CURVES with NOT_BUILT_TEXT,
after its pre-solve checks and before the mesh is looked at; solving a load history is a later
leaf. The curve parameters shape a factor of the load the analyst gives, so they are not physical
values: a default of a curve parameter is filled in also under --no-physical-defaults.

PUBLIC NAMES
    history_problems(...) -> [(branch, message), ...]   every problem, [] when there is none
    uses_history(curves, history, loads, constraints, gravity)   any of the new names present
    has_history(curves, history)                                 CURVES or HISTORY present
    read_csv_curves(curves, base_dir) -> (curves, sources, refused)   set-up only
    readback(...) -> dict, readback_lines(readback) -> [str]      what `fea setup` reads back
    cut_curves(built, times) -> [dict]      G8.2.2.b1: each curve whose largest factor is never solved
    curve_statements(readback) -> [str]     G8.2.2.b1: the read-back's lines on curves not solved whole
                                            (the one source of the set-up read-back and of the note
                                            of `fea presolve-check`)
    NAME_MAX_CHARS, CURVE_KEY, HISTORY_KEYS, REQUIRED_HISTORY_KEYS, BRANCHES, NOT_BUILT_TEXT,
    EDIT_REFUSAL, EDIT_REFUSAL_MENU, CUT_REL_MARGIN, WHERE_AFTER, WHERE_ZERO, WHERE_MERGED
"""

from __future__ import annotations

import hashlib
import os
import re
import reprlib
from pathlib import Path
from typing import Any

from core import load_curves
from core.load_curves import LoadCurveError
from solving import analysis_options

NAME_MAX_CHARS = 40
"""The longest curve name, in characters (the run-name limit of the pipeline)."""
_NAME = re.compile(r"[A-Za-z0-9_-]{1,%d}" % NAME_MAX_CHARS)
NAME_RULE = (f"a curve name is a text of 1 to {NAME_MAX_CHARS} characters, each an ASCII letter, a "
             f"digit, '_' or '-' (case counts).")

CURVE_KEY = "curve"
CSV_KEY = "csv"
HISTORY_KEYS = ("duration", "output_count", "response")
REQUIRED_HISTORY_KEYS = ("duration", "output_count")

BRANCHES = (
    "curves_not_dict", "history_not_dict", "history_unknown_key", "history_key_missing",
    "curve_name_invalid", "csv_relative", "csv_not_stored", "curve_refused", "curve_without_history",
    "curve_on_support", "unknown_curve", "unused_curve", "history_without_curve", "duration_invalid",
    "output_count_invalid", "output_times_refused", "response_invalid", "response_unchecked",
    "with_analysis_type", "with_validation", "with_plasticity", "with_nlgeom", "with_symmetry_plane",
    "with_centrifugal",
)
"""Every branch history_problems can give, in the order it gives them (curve_refused also after the
duration: a corner merge of the output times). csv_relative is given at set-up only, through
read_csv_curves. G7.1.2.b: with_centrifugal, last."""

NOT_BUILT_TEXT = ("This run has a load history (HISTORY/CURVES): solving a load history is not built "
                  "in this version yet. Nothing was meshed or solved.")
"""The ONE line `fea run` ends with (exit 1, --json status error) on a run that holds HISTORY or
CURVES and passed its pre-solve checks; given before the mesh is looked at."""

EDIT_REFUSAL = ("This run has a load history; copy-run and edit-run cannot change its values, so "
                "nothing was changed. Change them with fea setup <project> <run> --edit in a "
                "terminal, or write a new run with fea setup <project> <new run> --config "
                "FILE.json (MCP: setup_run).")
"""The ONE line of copy-run and edit-run with --force, --axis, --material or --nlgeom (and of the
MCP tool edit_run, which passes these words) on a run that holds HISTORY or CURVES: given before
anything is written. G8.2.3.b1 (PLAN.md A6): the guided edit (`fea setup <project> <run> --edit`,
the menu's "Edit this run's values") changes such a run since that leaf; this line names it.
Round 2 (R2-3, CRITIC_WORK C-5): --config writes a NEW run (setup_run refuses a name in use)."""

EDIT_REFUSAL_MENU = ("This run has a load history; its values are changed by Edit this run's "
                     "values. Choose Done to copy it as it is, then on the copy: Edit setup > Edit "
                     "this run's values.")
"""G8.2.3.b1 (PLAN.md A6): the line of the menu's "Copy a run" at its entries force, axis, material
and large deflection on a source run that holds HISTORY or CURVES (printed before that entry's own
question; the same list is offered again and nothing is written)."""

# PROVISIONAL (G8.2.2.b1, PLAN.md D-2): a curve is named as cut when its largest factor exceeds the
# largest solved factor by more than this fraction of the largest factor. Basis: the read-back
# prints six significant digits, so a smaller gap would print two equal numbers; not measured.
CUT_REL_MARGIN = 1e-6

WHERE_AFTER = "after the duration"
"""cut_curves "where": the largest factor is first reached after the duration."""
WHERE_ZERO = "time 0"
"""cut_curves "where": the largest factor stands at time 0 (a table whose first factor is the
largest), and 0 is never an output time."""
WHERE_MERGED = "not an output time"
"""cut_curves "where": the largest factor is first reached at a time 0 < t <= duration that the
merge of the output times joined with a nearby time (core.load_curves.output_times)."""

_SHOWN = reprlib.Repr(maxstring=60, maxother=60, maxlist=6, maxdict=6, maxlevel=3)

# "Curve <n> of the history, the <shape> load curve, has ..." (core.load_curves.output_times)
_CURVE_NUMBER = re.compile(r"Curve (\d+) of the history, the (\w+) load curve, has ")


def _shown(value: Any) -> str:
    """The value as a short text for a message (a large value is cut, never copied whole)."""
    return _SHOWN.repr(value)


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def is_curve_name(value: Any) -> bool:
    """True when `value` is a text that NAME_RULE accepts."""
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _tag(entry: dict) -> str:
    target = entry.get("target")
    return target.strip().upper() if isinstance(target, str) else _shown(target)


def _items(loads: Any, constraints: Any, gravity: Any) -> list[tuple[str, str | None, dict, str]]:
    """(kind, tag, entry, label) of every entry that can name a curve, in the order of the
    read-back: the LOADS entries ("force", "pressure", or "load" for another type), then GRAVITY
    ("gravity", no tag), then the CONSTRAINTS entries ("driven displacement" for one with a "value",
    "support" for one without). An entry that is not a dictionary is left out (other rules say so)."""
    items = []
    for number, entry in enumerate(loads if isinstance(loads, (list, tuple)) else (), 1):
        if isinstance(entry, dict):
            kind = entry.get("type") if entry.get("type") in ("force", "pressure") else "load"
            items.append((kind, _tag(entry), entry, f"the {kind} on {_tag(entry)} (load {number})"))
    if isinstance(gravity, dict):
        items.append(("gravity", None, gravity, "gravity"))
    for number, entry in enumerate(constraints if isinstance(constraints, (list, tuple)) else (), 1):
        if isinstance(entry, dict):
            kind = "driven displacement" if "value" in entry else "support"
            items.append((kind, _tag(entry), entry, f"the {kind} on {_tag(entry)} (constraint {number})"))
    return items


def has_history(curves: Any, history: Any) -> bool:
    """True when the run holds CURVES or HISTORY (the test of `fea run`'s refusal and of the edit
    routes' refusal; G8.2.3.b1: of the guided edit's load-history questions)."""
    return curves is not None or history is not None


def uses_history(curves: Any, history: Any, loads: Any, constraints: Any, gravity: Any) -> bool:
    """True when the run holds CURVES, HISTORY or a "curve" key in any entry: then history_problems
    has something to judge; otherwise it gives [] and the run is judged as before."""
    return has_history(curves, history) or any(
        CURVE_KEY in entry for _, _, entry, _ in _items(loads, constraints, gravity))


def _curve_text(name: Any, error: LoadCurveError, sentence: str | None = None) -> str:
    """The text of a load-curve refusal: the curve's name, the module's own sentence (or
    `sentence`, the same sentence with the curve's number replaced by its shape) and the branch."""
    shown = f"'{name}'" if isinstance(name, str) else _shown(name)
    return f"curve {shown}: {sentence or str(error)} (load-curve refusal {error.branch})"


def _history_text(error: LoadCurveError) -> str:
    """The text of a refusal of the history's duration, output count or output times: the
    module's own sentence and the branch."""
    return f"history: {error} (load-curve refusal {error.branch})"


def history_problems(*, curves: Any, history: Any, loads: Any, constraints: Any, gravity: Any,
                     analysis: Any = None, validation: Any = None, symmetry_plane: Any = None,
                     tag_names: Any = None, refused_curves: dict | None = None,
                     centrifugal: Any = None) -> list[tuple[str, str]]:
    """
    Every problem of the load history of one run, as (branch, message) with the branch one of
    BRANCHES; [] when the run holds none of CURVES, HISTORY and a "curve" key (it is then judged as
    before), and [] for a history that passes.

    The arguments are RAW values: of the JSON configuration at set-up ("curves", "history",
    "loads", "constraints", "gravity", "analysis", "validation", "symmetry_plane"), or of
    run_config.py at the pre-solve checks (CURVES, HISTORY, LOADS, CONSTRAINTS, GRAVITY, ANALYSIS,
    VALIDATION, SYMMETRY_PLANE). tag_names: the names of the run's tags (any case), read only for
    the response place; None when they could not be had (a response place is then refused as
    unchecked, never taken unchecked). refused_curves (set-up only, read_csv_curves): name ->
    (branch, message) of a CSV curve that could not be read; such a curve is defined (a load may
    name it) and its own problem is listed here.

    In this order: the CURVES and HISTORY blocks (not an object; an unknown or missing key of
    HISTORY); each curve of CURVES in its order (a bad name; a csv path in run_config.py; a
    refusal of core.load_curves.curve_from_spec); curves without a history; each entry that names a
    curve (a support, a bad name, an unknown curve); each curve no entry names; a history whose
    loads name no curve; the duration and the output count (the module's own rules); each curve's
    corners and peaks against the duration and the output times of the history (only when the
    duration, the count and every curve passed); the response place; then a history with a modal
    or buckling analysis, a validation case, plasticity, large deflection and a symmetry plane;
    G7.1.2.b: last, a history beside a centrifugal load (`centrifugal`: the raw CENTRIFUGAL /
    "centrifugal", any value but None; default None, every caller that does not pass it is unchanged).
    """
    items = _items(loads, constraints, gravity)
    keyed = [item for item in items if CURVE_KEY in item[2]]
    if curves is None and history is None and not keyed:
        return []
    found: list[tuple[str, str]] = []

    def add(branch: str, message: str) -> None:
        found.append((branch, message))

    refused = dict(refused_curves or {})
    specs: dict = {}
    curves_ok = True
    if curves is not None and not isinstance(curves, dict):
        add("curves_not_dict",
            f"The curves (\"curves\" in the configuration, CURVES in run_config.py) must be an object of "
            f"named curves {{\"<name>\": {{\"shape\": ..., <its parameters>}}}}, but they are {_shown(curves)}.")
        curves_ok = False
    elif isinstance(curves, dict):
        specs = curves
    block = history if isinstance(history, dict) else None
    if history is not None and block is None:
        add("history_not_dict",
            f"The load history (\"history\" in the configuration, HISTORY in run_config.py) must be an "
            f"object {{\"duration\": D, \"output_count\": n, \"response\": \"<TAG>\"}}, but it is {_shown(history)}.")
    if block is not None:
        unknown = [key for key in block if key not in HISTORY_KEYS]
        if unknown:
            add("history_unknown_key",
                f"The load history has the unknown key(s) {', '.join(_shown(key) for key in unknown)}; it "
                f"takes: {', '.join(HISTORY_KEYS)} (response is optional).")
        missing = [key for key in REQUIRED_HISTORY_KEYS if key not in block]
        if missing:
            add("history_key_missing",
                f"The load history needs {' and '.join(repr(key) for key in missing)}: the duration (in "
                f"the time unit of its curves) and the number of evenly spaced output times are never "
                f"defaulted.")

    built: dict = {}
    defined: list = []
    for name, spec in specs.items():
        if not is_curve_name(name):
            add("curve_name_invalid", f"The curve name {_shown(name)} in the curves is refused: {NAME_RULE}")
            curves_ok = False
            continue
        defined.append(name)
        if name in refused:
            add(*refused[name])
            curves_ok = False
            continue
        if isinstance(spec, dict) and CSV_KEY in spec:
            add("csv_not_stored",
                f"curve '{name}': run_config.py holds the csv path {_shown(spec[CSV_KEY])}, not the points. "
                f"Set-up reads a CSV file once and stores its points, so a run never needs the file: "
                f"write the points as \"points\": [[time, factor], ...], or set the run up again with "
                f"fea setup --config.")
            curves_ok = False
            continue
        try:
            built[name] = load_curves.curve_from_spec(spec)
        except LoadCurveError as error:
            add("curve_refused", _curve_text(name, error))
            curves_ok = False

    if history is None and (curves is not None or keyed):
        add("curve_without_history",
            "A curve is given (\"curves\", or \"curve\" on a load) but the run has no load history "
            "(\"history\" in the configuration, HISTORY in run_config.py): a curve needs a history "
            "with its duration and output_count.")

    used: set = set()
    for kind, _, entry, label in keyed:
        name = entry[CURVE_KEY]
        if kind == "support":
            add("curve_on_support",
                f"{_upper_first(label)} names the curve {_shown(name)} but carries no \"value\": a support "
                f"holds its faces at zero and takes no curve (a curve drives a force, a pressure, gravity "
                f"or a driven displacement).")
        elif not is_curve_name(name):
            add("curve_name_invalid", f"{_upper_first(label)} names the curve {_shown(name)}, which is refused: {NAME_RULE}")
        elif name in defined:
            used.add(name)
        else:
            add("unknown_curve",
                f"{_upper_first(label)} names the curve '{name}', which is not defined; the defined curves: "
                f"{', '.join(defined) or 'none'}.")
    for name in defined:
        if name not in used:
            add("unused_curve",
                f"curve '{name}' is defined, but no load names it: remove it, or name it on a load with "
                f"\"curve\": \"{name}\".")
    if block is not None and not used:
        add("history_without_curve",
            "The load history has no curve: no load names a curve of the curves (\"curves\", CURVES). A "
            "history needs at least one curve; a load without a curve is held at its full value.")

    duration = count = None
    if block is not None:
        if "duration" in block:
            try:
                load_curves.output_times(block["duration"], 1, [])
                duration = block["duration"]
            except LoadCurveError as error:
                add("duration_invalid", _history_text(error))
        if "output_count" in block:
            try:
                load_curves.output_times(1.0, block["output_count"], [])
                count = block["output_count"]
            except LoadCurveError as error:
                add("output_count_invalid", _history_text(error))
        if duration is not None and count is not None and curves_ok:
            merged = True
            for name, curve in built.items():
                try:
                    curve.corners_and_peaks(duration)
                except LoadCurveError as error:
                    add("curve_refused", _curve_text(name, error))
                    merged = False
            if merged:
                names = list(built)
                try:
                    load_curves.output_times(duration, count, list(built.values()))
                except LoadCurveError as error:
                    match = _CURVE_NUMBER.match(str(error))
                    if match and 1 <= int(match.group(1)) <= len(names):
                        sentence = f"The {match.group(2)} load curve has " + str(error)[match.end():]
                        add("curve_refused", _curve_text(names[int(match.group(1)) - 1], error, sentence))
                    else:
                        add("output_times_refused", _history_text(error))
        if "response" in block:
            response = block["response"]
            if not isinstance(response, str) or not response.strip():
                add("response_invalid",
                    f"history: the response place must be the name of a tag of the run, but it is "
                    f"{_shown(response)}.")
            elif tag_names is None:
                add("response_unchecked",
                    f"history: the response place '{response.strip().upper()}' could not be checked, "
                    f"because the tags of the run could not be read; it is never taken unchecked.")
            else:
                names = sorted({str(name).upper() for name in tag_names})
                if response.strip().upper() not in names:
                    add("response_invalid",
                        f"history: the response place '{response.strip().upper()}' is not a tag of this run "
                        f"(tags: {', '.join(names) or 'none'}).")

    if analysis_options.is_modal(analysis) or analysis_options.is_buckling(analysis):
        add("with_analysis_type",
            f"A load history is for a static analysis only, and this run's analysis type is "
            f"'{analysis['type']}': remove the history, or set the run up as a static analysis.")
    if validation is not None:
        case = validation.get("case") if isinstance(validation, dict) else validation
        add("with_validation",
            f"A load history takes no validation case, and this run names the case {_shown(case)}: no "
            f"known-answer check of this version judges a load history. Remove the validation block or "
            f"the history.")
    if isinstance(analysis, dict) and analysis.get("plasticity") is True:
        add("with_plasticity",
            "This version has not validated plasticity on a load history, so the two are refused "
            "together: remove the history, or switch plasticity off with a material without a "
            "plasticity curve.")
    if isinstance(analysis, dict) and analysis.get("nlgeom") is True:
        add("with_nlgeom",
            "This version has not validated large deflection (nlgeom) on a load history, so the two "
            "are refused together: remove the history, or switch nlgeom off.")
    if symmetry_plane is not None and symmetry_plane != "":
        add("with_symmetry_plane",
            f"This version has not validated a symmetry plane ({_shown(symmetry_plane)}) on a load "
            f"history, so the two are refused together: remove the symmetry plane or the history.")
    if centrifugal is not None:
        add("with_centrifugal",
            "This version has not validated a load history beside a centrifugal load (spin-up on a "
            "curve, or the other loads on a curve beside a steady spin), so the two are refused "
            "together rather than drop either in silence: remove the history, or remove the "
            "centrifugal load.")
    return found


# WINDOWS-UNTESTED [W-G822B-1]: a relative csv path is joined to the folder of the configuration file with os.path.join and tested with os.path.isabs; a drive-relative path ("C:tab.csv") or a rooted path without a drive ("\tab.csv") is assumed to be read as os.path reads it on Windows | RISK: LOW | VERIFY: on Windows set up a run whose curve names "tab.csv", ".\data\tab.csv" and "C:\...\tab.csv" beside the configuration file: each must store the points of that file and name its absolute path in the comment line
def read_csv_curves(curves: Any, base_dir: Any) -> tuple[Any, dict, dict]:
    """
    At set-up only: each curve of `curves` (the raw "curves" of the configuration) whose spec holds
    "csv" is built ONCE by core.load_curves.curve_from_spec, which reads the file
    (read_csv_points), and replaced by {"shape": "table", "points": [[time, factor], ...]}.
    A relative path is taken from `base_dir` (the folder of the configuration file); with
    base_dir None (the configuration came on standard input) it is refused (csv_relative).

    Returns (curves, sources, refused): curves as given with each CSV curve read replaced (a value
    that is not an object is returned as it is); sources = name -> (absolute path, sha256 of the
    file); refused = name -> (branch, message) for history_problems' refused_curves. Nothing is
    written.
    """
    if not isinstance(curves, dict):
        return curves, {}, {}
    out: dict = {}
    sources: dict = {}
    refused: dict = {}
    for name, spec in curves.items():
        out[name] = spec
        if not (isinstance(spec, dict) and CSV_KEY in spec):
            continue
        given = dict(spec)
        path = given[CSV_KEY]
        if isinstance(path, str) and path and not os.path.isabs(path):
            if base_dir is None:
                refused[name] = ("csv_relative",
                                 f"curve {_shown(name)}: the csv path {path!r} is relative, and a "
                                 f"configuration read from standard input has no folder to read it from: "
                                 f"give the absolute path of the CSV file.")
                continue
            path = os.path.join(os.fspath(base_dir), path)
            given[CSV_KEY] = path
        try:
            curve = load_curves.curve_from_spec(given)
        except LoadCurveError as error:
            refused[name] = ("curve_refused", _curve_text(name, error))
            continue
        try:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError as error:
            reason = error.strerror or type(error).__name__
            refused[name] = ("curve_refused",
                             f"curve {_shown(name)}: the load-curve file {path!r} was read, but it cannot be "
                             f"read again for its sha256: {reason}.")
            continue
        out[name] = {"shape": "table", "points": [[time, factor] for time, factor in curve.parameters["points"]]}
        sources[name] = (os.path.abspath(path), digest)
    return out, sources, refused


def readback(*, curves: Any, history: dict, loads: Any, constraints: Any, gravity: Any) -> dict:
    """
    The read-back of a load history that history_problems passed (a run as it was written), as
    plain values, unrounded:

        duration, output_count   as written
        steps                    the number of output times (one step is solved per output time)
        output_times             core.load_curves.output_times of the history and its curves, in
                                 the order of CURVES
        loads                    per entry in _items order (the supports left out): kind, target
                                 (None for gravity), curve (None: held at its full value), shape,
                                 peak (the factor of largest absolute value at the output times,
                                 sign kept; [a, -a] when both reach it), max and min (at the output
                                 times), end (the factor at the duration)
        points_after_duration    per table curve with points after the duration: curve, count,
                                 largest_after (the largest |factor| of those points),
                                 largest_inside (the largest |factor| at the output times)
        cut_curves               G8.2.2.b1: cut_curves() of the same curves and output times
        response                 the response place, upper case, or None

    Raises LoadCurveError for a history that history_problems refuses: never call it on one.
    """
    built = {name: load_curves.curve_from_spec(spec) for name, spec in (curves or {}).items()}
    duration, count = history["duration"], history["output_count"]
    times = load_curves.output_times(duration, count, list(built.values()))
    end_time = times[-1]
    rows = []
    for kind, tag, entry, _ in _items(loads, constraints, gravity):
        if kind == "support":
            continue
        name = entry.get(CURVE_KEY)
        curve = built.get(name) if name is not None else None
        # + 0.0: a factor of -0.0 (a pulse at its start with a negative value) is read back as 0.0
        factors = ([curve.factor(time) + 0.0 for time in times] if curve is not None
                   else [1.0] * len(times))
        largest = max(abs(factor) for factor in factors)
        rows.append({"kind": kind, "target": tag, "curve": name,
                     "shape": curve.shape if curve is not None else None,
                     "peak": sorted({factor for factor in factors if abs(factor) == largest}, reverse=True),
                     "max": max(factors), "min": min(factors),
                     "end": curve.factor(end_time) + 0.0 if curve is not None else 1.0})
    after = []
    for name, curve in built.items():
        if curve.shape != "table":
            continue
        late = [factor for time, factor in curve.parameters["points"] if time > end_time]
        if late:
            after.append({"curve": name, "count": len(late),
                          "largest_after": max(abs(factor) for factor in late),
                          "largest_inside": max(abs(curve.factor(time)) for time in times)})
    response = history.get("response")
    return {"duration": duration, "output_count": count, "steps": len(times), "output_times": times,
            "loads": rows, "points_after_duration": after, "cut_curves": cut_curves(built, times),
            "response": response.strip().upper() if isinstance(response, str) else None}


def _largest(curve: load_curves.Curve) -> tuple[float, list, float]:
    """(OWN, its signed factors, the first time it is reached) of one curve, from its public shape
    and parameters only: OWN is the largest |factor| the curve reaches at any time >= 0; the signed
    factors of that size are listed largest first ([a, -a] when both are reached). A table holds
    its first factor from time 0 on, so its first point gives the time 0."""
    shape, given = curve.shape, curve.parameters
    if shape == "table":
        points = given["points"]
        own = max(abs(factor) for _, factor in points)
        first = next(index for index, (_, factor) in enumerate(points) if abs(factor) == own)
        values = sorted({factor + 0.0 for _, factor in points if abs(factor) == own}, reverse=True)
        return own, values, 0.0 if first == 0 else points[first][0]
    if shape == "sine":
        amplitude, frequency, start, mean = (given["amplitude"], given["frequency"], given["start"],
                                             given["mean"])
        if amplitude == 0:      # the mean at every time
            return abs(mean), [mean + 0.0], 0.0
        quarter = 4.0 * frequency
        # sin = 1 first at start + 1 / (4 f), sin = -1 first at start + 3 / (4 f): the peak and
        # trough times of core.load_curves, start + (2k + 1) / (4 f), for k = 0 and k = 1
        extremes = ((mean + amplitude, start + 1 / quarter), (mean - amplitude, start + 3 / quarter))
        own = max(abs(value) for value, _ in extremes)
        reached = [(value, time) for value, time in extremes if abs(value) == own]
        return (own, sorted({value + 0.0 for value, _ in reached}, reverse=True),
                min(time for _, time in reached))
    value = given.get("value")
    if shape == "ramp":
        reached_at = given["end"]
    elif shape == "step":
        reached_at = given["at"]
    elif shape == "rectangular":
        reached_at = given["start"]
    elif shape == "half_sine":
        reached_at = given["start"] + given["duration"] / 2
    elif shape == "triangular":
        reached_at = given["start"] + given["peak_at"] * given["duration"]
    else:
        raise LoadCurveError("unknown_shape",
                             f"The largest factor of the {shape} load curve has no rule in "
                             f"solving.history_options (a shape added to core.load_curves needs one).")
    return abs(value), [value + 0.0], reached_at + 0.0


def cut_curves(built: dict, times: list) -> list[dict]:
    """
    G8.2.2.b1: every curve whose largest factor is never solved, in the order of `built`.

    built: name -> core.load_curves.Curve (curve_from_spec of each CURVES entry); times: the
    output times of the history (core.load_curves.output_times; the last is the duration). Call
    it only on a history that history_problems passed (readback does).

    OWN = the largest |factor| the curve reaches at any time >= 0 (a table: over EVERY point; a
    sine: max(|mean + amplitude|, |mean - amplitude|); another shape: |value|). SOLVED = the
    largest |factor| at the output times (0 is never one). A curve is listed when
    OWN - SOLVED > CUT_REL_MARGIN x OWN (a curve with OWN 0 never is), with "where" from the first
    time OWN is reached: WHERE_ZERO at 0, WHERE_AFTER after the duration, else WHERE_MERGED.
    EXCEPT a table whose OWN is first reached after the duration: its line of
    points_after_duration is its one statement, and it is not listed here.

    Each item: curve (its name), shape, own (OWN), own_values (the signed factors of that size,
    largest first), where, reached_at (the first time OWN is reached; 0.0 for WHERE_ZERO), solved
    (SOLVED), solved_values (the signed factors of that size at the output times, largest first).
    """
    end_time = times[-1]
    found = []
    for name, curve in built.items():
        own, own_values, reached_at = _largest(curve)
        # + 0.0: a factor of -0.0 is read as 0.0 (as readback does)
        factors = [curve.factor(time) + 0.0 for time in times]
        solved = max(abs(factor) for factor in factors)
        if not own - solved > CUT_REL_MARGIN * own:
            continue
        if reached_at == 0:
            where = WHERE_ZERO
        elif reached_at > end_time:
            where = WHERE_AFTER
        else:
            where = WHERE_MERGED
        if curve.shape == "table" and where == WHERE_AFTER:
            continue    # its points line is its one statement (never two lines for one cause)
        found.append({"curve": name, "shape": curve.shape, "own": own, "own_values": own_values,
                      "where": where, "reached_at": reached_at, "solved": solved,
                      "solved_values": sorted({factor for factor in factors if abs(factor) == solved},
                                              reverse=True)})
    return found


def _g(number: float) -> str:
    return format(number + 0.0, ".6g")


def _t(number: float) -> str:
    """A time of a cut line, with ten significant digits (G8.2.2.b1 PLAN.md A4)."""
    return format(number + 0.0, ".10g")


def _cut_line(item: dict, duration: Any) -> str:
    own = " and ".join(_g(value) for value in item["own_values"])
    solved = " and ".join(_g(value) for value in item["solved_values"])
    head = f"Curve {item['curve']}: its largest factor {own}"
    tail = f"so it is never solved; the largest solved factor is {solved}."
    if item["where"] == WHERE_ZERO:
        return f"{head} stands at time 0, which is never an output time, {tail}"
    if item["where"] == WHERE_AFTER:
        return f"{head} is reached at time {_t(item['reached_at'])}, after the duration {_g(duration)}, {tail}"
    return (f"{head} is reached at time {_t(item['reached_at'])}, which is not an output time (it was "
            f"merged with a nearby time), {tail}")


def curve_statements(found: dict) -> list[str]:
    """G8.2.2.b1: the lines of a readback() on curves that are not solved whole, in the order of
    the read-back: one line per table curve with points after the duration (points_after_duration),
    then one line per curve of cut_curves (its largest factor is never solved). [] when there is
    none. The ONE source of these lines for the set-up read-back (readback_lines) and for the note
    of `fea presolve-check` (tools/presolve_check.py)."""
    lines = []
    for item in found["points_after_duration"]:
        many = item["count"] != 1
        lines.append(f"Curve {item['curve']}: {item['count']} point{'s' if many else ''} after the duration "
                     f"{_g(found['duration'])} {'are' if many else 'is'} not solved (largest |factor| among "
                     f"them {_g(item['largest_after'])}); largest |factor| inside the duration "
                     f"{_g(item['largest_inside'])}.")
    for item in found["cut_curves"]:
        lines.append(_cut_line(item, found["duration"]))
    return lines


def readback_lines(found: dict) -> list[str]:
    """The lines of a readback() for a person (the extra lines of the message of a written run;
    numbers with six significant digits): the step count, one line per load, one line per table
    curve with points after the duration, one line per curve whose largest factor is never solved
    (G8.2.2.b1; these two kinds are curve_statements), and the response place."""
    count, steps = found["output_count"], found["steps"]
    lines = [f"Load history: duration {_g(found['duration'])}, {count} output time{'' if count == 1 else 's'} "
             f"asked -> {steps} step{'' if steps == 1 else 's'} to be solved (one per output time; corners "
             f"and peaks of the curves added)."]
    for row in found["loads"]:
        head = row["kind"] if row["target"] is None else f"{row['kind']} {row['target']}"
        if row["curve"] is None:
            lines.append(f"{head}: no curve, held at full value for the whole history")
        else:
            lines.append(f"{head}: curve {row['curve']} ({row['shape']}), peak "
                         f"{' and '.join(_g(peak) for peak in row['peak'])}, end {_g(row['end'])}")
    lines.extend(curve_statements(found))
    lines.append(f"Response place: {found['response'] or 'none'}")
    return lines
