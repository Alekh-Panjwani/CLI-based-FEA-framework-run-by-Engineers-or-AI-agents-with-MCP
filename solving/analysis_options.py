"""
ANALYSIS configuration: geometric nonlinearity (v1) and its version-1 scope limits.

A run's optional ANALYSIS block in run_config.py chooses between the
pipeline's existing linear-static path (the default, unchanged) and a
geometrically nonlinear one. This module is deliberately small and pure:
parse_analysis() turns the raw config dict into a validated, typed
AnalysisOptions, and refuse_unsupported() states plainly what v1 does not
yet support rather than silently producing a result that was never
validated for that combination - see 01_PROJECT_AND_PHILOSOPHY.txt's
guiding principle.

G5.1.2.a: the analysis TYPE. "type" is "static" (also when the key is absent: every existing
configuration reads exactly as before) or "modal"; any other value is refused. A modal block
carries "modes" (required, a whole number from 1 to MODES_LIMIT) and an optional
"frequency_range" [low, high] in Hz. The rules of the block stand in analysis_problems; the
rules of a modal run against the rest of its configuration (material, loads, gravity, a
prescribed displacement, a symmetry plane, no support, a validation block) stand in
modal_problems. Setup, the pre-solve check list and run.py all read these two functions.

G5.1.2.d: run_analysis_type(run_dir) is THE reader of a run's analysis type, and
refuse_unless_static(run_dir, door) the guard every door that shows a static result calls before it
reads any result file (NotStaticRun; status word "not_static" at the JSON doors).
G5.1.2.e: the guard also refuses a run whose results folder holds the files of a modal result
(modal_result_file), whatever its run_config.py says now.
G5.1.2.g: the ONE modal validation case, MODAL_CASE ("modal_cantilever"), and its set-up rule
modal_case_problems (one branch per refusal), used by setup (tagging.setup_config.validate_config) and
the pre-solve check list (solving.presolve_checks); modal_problems refuses a validation block on a modal
run unless its case is that one.

G5.2.2.a: a third type word, "buckling" (a linear buckling analysis). Its block carries "modes" (the
SAME key as a modal run: the number of buckling factors, required, a whole number from 1 to
MODES_LIMIT) and nothing else of the modal keys; its rules against the rest of the configuration stand
in buckling_problems (at least one force or pressure; no prescribed displacement, gravity, symmetry
plane, validation block, free part or material with a plasticity curve). The plasticity-curve rule is
ONE helper for both eigen types (_plastic_material_problem). Its solver input is built by
solving.pygccx_builder (G5.2.2.c) and `fea run` solves it (G5.2.2.f, run._run_buckling).
G5.2.2.f: the guard refuse_unless_static also refuses a run whose results folder holds the files of a
buckling result (buckling_result_file), whatever its run_config.py says now.
G5.2.2.b2: buckling_problems also refuses a force with an offset that is not zero (an eccentric force):
a linear buckling step scales the moment of the offset with the load but does not give the strength
lost by an eccentric column. Refused, not validated (branch buckling_with_offset_force).
G5.2.2.j: the ONE buckling validation case, BUCKLING_CASE ("buckling_euler_column", the Euler column of
postprocessing.buckling_validation), and its set-up rule buckling_case_problems (one branch per refusal),
used by setup (tagging.setup_config.validate_config), the pre-solve check list (solving.presolve_checks)
and the recheck of an edited buckling run (tagging.copy_run.buckling_edit_refusal); buckling_problems
refuses a validation block on a buckling run unless its case is that one. The rule reads the faces of
the run's tags as DATA handed in by its caller (the entries of a tag manifest: centroid, normal, area
of every member), never by importing the tagging package.

G8.2.2.c: a run with a LOAD HISTORY (its run_config.py holds HISTORY or CURVES:
solving.history_options.has_history, read as `fea run` reads it, run_has_history) is refused by
every door that reads ONE final state of a run, with the one line history_line (HistoryRun; status
word "load_history" at the JSON doors of view, view-picture and check). refuse_unless_static makes
that test after its two result-file tests and before the type word; a door whose own "no results"
or "no input" test stands before that guard asks run_has_history first (refuse_history_run). The
cross-run readers of the validation cases ask validation_sibling_history (pre-solve check
VALIDATION_CONTROL_RUN_HAS_HISTORY) and sibling_history_line.

G7.1.2.b: what a CENTRIFUGAL load (solving.centrifugal_options) may stand with. Allowed: supports,
forces (with or without an offset, as a static run takes them) and GRAVITY (both body loads act; their
validation is queued). Refused, each by its OWN branch and message, never by dropping the load in
silence: on a static run a prescribed displacement, large deflection (nlgeom), plasticity, a pressure
load and a symmetry plane (_centrifugal_combination_problems, reached through unsupported_problems
with centrifugal_present=True), and any validation block (centrifugal_validation_problem); on a modal
run modal_with_centrifugal (prestressed modal is not validated) and on a buckling run
buckling_with_centrifugal (buckling under spin is not validated), each behind the keyword
centrifugal_present (default False: every caller that does not pass it is unchanged). The load
history refusal stands in solving.history_options (branch with_centrifugal). "Present" means the
run's CENTRIFUGAL (raw) is not None, also when the block itself is refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.logging_setup import PipelineError
from solving import displacement_options

ALLOWED_KEYS = {"nlgeom", "max_increments", "plasticity", "strain", "type", "modes", "frequency_range"}
DEFAULT_MAX_INCREMENTS = 100
MAX_INCREMENTS_LIMIT = 10000

STATIC = "static"
MODAL = "modal"
BUCKLING = "buckling"
ANALYSIS_TYPES = (STATIC, MODAL, BUCKLING)
"""The analysis types a run can ask for, compared exactly (lower case). Absent = STATIC."""
MODES_LIMIT = 200
"""PROVISIONAL (no measured basis): the largest mode count a modal run, and the largest number of
buckling factors a buckling run (G5.2.2.a), may ask for. It stops a typing slip; it is not a memory
guard (G5.1.2.a PLAN D-a)."""

BUCKLING_LOADS_SCALED = ("All loads of a buckling run are scaled together: each buckling factor "
                         "multiplies every force and pressure of the run.")
"""G5.2.2.a: the sentence `fea setup --config` adds to the message of a written buckling run."""

MODAL_CASE = "modal_cantilever"
"""G5.1.2.g: the one validation case that checks a modal run (postprocessing.modal_validation)."""
MODAL_CASE_MIN_MODES = 10
"""G5.1.2.g: the modes the case needs at least (the first axial mode of its beam is the 8th)."""

BUCKLING_CASE = "buckling_euler_column"
"""G5.2.2.j: the one validation case that checks a buckling run (postprocessing.buckling_validation):
the beam 400 x 20 x 20 mm held at one end face, pressed along its axis by one force of 1000 N on the
other end face (Euler's fixed-free column)."""
BUCKLING_CASE_MIN_FACTORS = 4
"""G5.2.2.j: the factors the case needs at least: bending pairs 1 and 2 (each order of a square section
comes as a pair) are its gated rows."""
BUCKLING_CASE_MAX_FACTORS = 8
"""G5.2.2.j (PLAN_AMENDMENT_A B3): the factors the case takes at most. The case names bending orders
1 to 4 only, 8 modes; a 9th factor would be bending pair 5, which it cannot name, so a correct solve
would end inconclusive."""
BUCKLING_CASE_FORCE_N = 1000.0
"""G5.2.2.j: the one force of the case, in N (its factors then read as critical loads in kN)."""
BUCKLING_CASE_LENGTH_MM = 400.0
"""G5.2.2.j: the length of the case's beam, mm (STEP files/beam_400x20x20.step)."""
BUCKLING_CASE_SECTION_SIDE_MM = 20.0
"""G5.2.2.j: the side of the case's square section, mm; an end face is 20 x 20 = 400 mm^2."""
BUCKLING_CASE_LENGTH_TOL_MM = 0.01
"""G5.2.2.j (PLAN_AMENDMENT_A B2): the distance between the centroids of the held face and the loaded
face must be the beam's length within this many mm (the benchmark's bounding-box tolerance)."""
BUCKLING_CASE_AREA_REL_TOL = 0.005
"""G5.2.2.j (PLAN_AMENDMENT_A B2): the total area of each of the two tags must be 400 mm^2 within this
fraction. PROVISIONAL (no measured basis; it refuses a part of an end face)."""
BUCKLING_CASE_NORMAL_COS = 0.999
"""G5.2.2.j (PLAN J4): every member face of the two tags must have |cos| of its normal with the beam
axis at least this. PROVISIONAL (no measured basis; a plane end face gives 1)."""
BUCKLING_CASE_FORCE_REL_TOL = 1e-9
"""G5.2.2.j (PLAN J4): the force's size must be BUCKLING_CASE_FORCE_N, and its part across the beam
axis at most this fraction of its size (a written number, not a measured tolerance)."""


@dataclass(frozen=True)
class AnalysisOptions:
    """Parsed, validated ANALYSIS configuration for one run."""

    nlgeom: bool = False
    max_increments: int = DEFAULT_MAX_INCREMENTS
    plasticity: bool = False
    strain: bool = False
    """O1.1: also request the total strain (E) from the solver. OPT-IN, default off, so
    the .inp of every run that does not ask for it stays byte-identical."""
    type: str = STATIC
    """G5.1.2.a: "static" (the default) or "modal"; G5.2.2.a: or "buckling"."""
    modes: int | None = None
    """G5.1.2.a: the number of natural frequencies a modal run asks for (G5.2.2.a: the number of
    buckling factors a buckling run asks for); None for a static run."""
    frequency_range: tuple[float, float] | None = None
    """G5.1.2.a: the optional [low, high] of a modal run in Hz, as floats; None when not given."""


def is_modal(spec: Any) -> bool:
    """True when the RAW ANALYSIS value is a dictionary whose "type" is exactly "modal". Read from the
    raw value, so the modal rules apply also when another key of the block is refused."""
    return isinstance(spec, dict) and isinstance(spec.get("type"), str) and spec["type"] == MODAL


def is_buckling(spec: Any) -> bool:
    """G5.2.2.a: True when the RAW ANALYSIS value is a dictionary whose "type" is exactly "buckling".
    Read from the raw value, so the buckling rules apply also when another key of the block is
    refused."""
    return isinstance(spec, dict) and isinstance(spec.get("type"), str) and spec["type"] == BUCKLING


def _type_is_known(spec: dict) -> bool:
    return "type" not in spec or (isinstance(spec["type"], str) and spec["type"] in ANALYSIS_TYPES)


def _legacy_problem(spec: dict) -> tuple[str, str] | None:
    """The rules the block had before G5.1.2.a, first problem only (their text is unchanged)."""
    if not isinstance(spec.get("nlgeom", False), bool):
        return ("nlgeom_not_bool", "ANALYSIS 'nlgeom' must be True or False.")
    if not isinstance(spec.get("plasticity", False), bool):
        return ("plasticity_not_bool", "ANALYSIS 'plasticity' must be True or False.")
    if not isinstance(spec.get("strain", False), bool):
        return ("strain_not_bool", "ANALYSIS 'strain' must be True or False.")
    if spec.get("strain", False) and spec.get("plasticity", False):
        return ("strain_with_plasticity",
                "ANALYSIS 'strain' is not supported together with plasticity in this slice: the "
                "strain output (O1.1) has only been checked on elastic runs, so the run is refused "
                "rather than risk a wrong answer. Turn 'strain' off, or turn plasticity off.")
    inc = spec.get("max_increments", DEFAULT_MAX_INCREMENTS)
    if isinstance(inc, bool) or not isinstance(inc, int) \
            or not 1 <= inc <= MAX_INCREMENTS_LIMIT:
        return ("max_increments_invalid",
                f"ANALYSIS 'max_increments' must be a whole number from 1 to "
                f"{MAX_INCREMENTS_LIMIT}.")
    return None


def _modes_valid(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)
            and 1 <= value <= MODES_LIMIT)


def _range_valid(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in value):
        return False
    return 0 <= value[0] < value[1]


def analysis_problems(spec: Any) -> list[tuple[str, str]]:
    """
    The one place the ANALYSIS block rules live, in list form: every problem of `spec` (the raw value
    of run_config.ANALYSIS, not None) as (branch, message), [] when the block is acceptable. The
    branch is a stable short name (the presolve check list builds its ids from it). A block that is
    not a dictionary, or that holds a key outside ALLOWED_KEYS, gives that one problem only. The rules
    that existed before G5.1.2.a give their first problem only, with the text parse_analysis has
    always raised, so a block without the new keys gives exactly the one problem it gave before.
    """
    if not isinstance(spec, dict):
        return [("not_dict", "ANALYSIS in run_config.py must be a dictionary.")]
    unknown = sorted(set(spec) - ALLOWED_KEYS)
    if unknown:
        return [("unknown_key",
                 f"ANALYSIS has unrecognised key(s): {', '.join(map(str, unknown))}. "
                 f"Allowed keys: {', '.join(sorted(ALLOWED_KEYS))}.")]
    found: list[tuple[str, str]] = []
    if not _type_is_known(spec):
        found.append((
            "type_unknown",
            f"ANALYSIS 'type' {spec['type']!r} is not a known analysis type. Use \"static\" (the "
            f"default when 'type' is left out), \"modal\" or \"buckling\", written exactly so, in "
            f"lower case."))
    legacy = _legacy_problem(spec)
    if legacy is not None:
        found.append(legacy)
    if "type" not in spec or spec["type"] == STATIC:
        if "modes" in spec:
            found.append((
                "modes_without_modal",
                "ANALYSIS 'modes' belongs to a modal analysis (the number of natural frequencies) "
                "or to a buckling analysis (the number of buckling factors), but this ANALYSIS asks "
                "for neither, so the key would be ignored and the run is refused. Add \"type\": "
                "\"modal\" or \"type\": \"buckling\" to ANALYSIS, or remove 'modes'."))
        if "frequency_range" in spec:
            found.append((
                "frequency_range_without_modal",
                "ANALYSIS 'frequency_range' belongs to a modal analysis, but this ANALYSIS does not "
                "ask for one, so the key would be ignored and the run is refused. Add \"type\": "
                "\"modal\" to ANALYSIS, or remove 'frequency_range'."))
    if is_modal(spec):
        if "max_increments" in spec:
            found.append((
                "max_increments_with_modal",
                "ANALYSIS 'max_increments' belongs to a nonlinear static analysis; a modal analysis "
                "has no load increments, so the key would be ignored and the run is refused. Remove "
                "'max_increments' from this modal ANALYSIS."))
        if "modes" not in spec:
            found.append((
                "modes_missing",
                f"ANALYSIS of type \"modal\" needs 'modes': the number of natural frequencies to "
                f"find, a whole number from 1 to {MODES_LIMIT}. It is never defaulted."))
        elif not _modes_valid(spec["modes"]):
            found.append((
                "modes_invalid",
                f"ANALYSIS 'modes' must be a whole number from 1 to {MODES_LIMIT} (the number of "
                f"natural frequencies to find); {spec['modes']!r} was given."))
        if "frequency_range" in spec and not _range_valid(spec["frequency_range"]):
            found.append((
                "frequency_range_invalid",
                f"ANALYSIS 'frequency_range' must be two finite numbers [low, high] in Hz with "
                f"0 <= low < high; {spec['frequency_range']!r} was given. Leave the key out for "
                f"no range."))
        for key, words in (("nlgeom", "large deflection (nlgeom)"),
                           ("plasticity", "plasticity"),
                           ("strain", "the strain output (strain)")):
            if spec.get(key) is True:
                found.append((
                    f"modal_with_{key}",
                    f"ANALYSIS asks for a modal analysis together with {words}: a modal analysis "
                    f"in this version is linear and elastic and has no {key} setting, so the run "
                    f"is refused. Remove '{key}' from this modal ANALYSIS."))
    if is_buckling(spec):
        found.extend(_buckling_block_problems(spec))
    return found


def _buckling_block_problems(spec: dict) -> list[tuple[str, str]]:
    """G5.2.2.a: the rules of a buckling block, in the order of their ids (presolve_checks)."""
    found: list[tuple[str, str]] = []
    if "max_increments" in spec:
        found.append((
            "max_increments_with_buckling",
            "ANALYSIS 'max_increments' belongs to a nonlinear static analysis; a buckling analysis "
            "in this version is a linear eigenvalue step and has no load increments, so the key "
            "would be ignored and the run is refused. Remove 'max_increments' from this buckling "
            "ANALYSIS."))
    if "modes" not in spec:
        found.append((
            "buckling_modes_missing",
            f"ANALYSIS of type \"buckling\" needs 'modes': the number of buckling factors to find, "
            f"a whole number from 1 to {MODES_LIMIT}. It is never defaulted."))
    elif not _modes_valid(spec["modes"]):
        found.append((
            "buckling_modes_invalid",
            f"ANALYSIS 'modes' must be a whole number from 1 to {MODES_LIMIT} (the number of "
            f"buckling factors to find); {spec['modes']!r} was given."))
    if "frequency_range" in spec:
        found.append((
            "frequency_range_with_buckling",
            "ANALYSIS 'frequency_range' belongs to a modal analysis; a buckling analysis finds its "
            "buckling factors from the lowest up and takes no frequency range, so the key would be "
            "ignored and the run is refused. Remove 'frequency_range' from this buckling ANALYSIS."))
    for key, words in (("nlgeom", "large deflection (nlgeom)"),
                       ("plasticity", "plasticity"),
                       ("strain", "the strain output (strain)")):
        if spec.get(key) is True:
            found.append((
                f"buckling_with_{key}",
                f"ANALYSIS asks for a buckling analysis together with {words}: a buckling analysis "
                f"in this version is a linear, elastic eigenvalue step and has no {key} setting, so "
                f"the run is refused. Remove '{key}' from this buckling ANALYSIS."))
    return found


def analysis_problem(spec: Any) -> tuple[str, str] | None:
    """
    The first problem of analysis_problems(spec), or None when `spec` (the raw value of
    run_config.ANALYSIS, not None) is acceptable. For a block without the keys of G5.1.2.a this is,
    byte for byte, what parse_analysis has always raised.
    """
    found = analysis_problems(spec)
    return found[0] if found else None


def parse_analysis(spec: Any) -> AnalysisOptions:
    """
    Parse and validate a run configuration's optional ANALYSIS block.

    Args:
        spec: The value of run_config.ANALYSIS, or None if absent.

    Returns:
        AnalysisOptions(nlgeom=False, max_increments=DEFAULT_MAX_INCREMENTS)
        when spec is None - absent ANALYSIS is completely unchanged, linear
        behaviour.

    Raises:
        PipelineError: If spec is present but malformed (the text of analysis_problem).
    """
    if spec is None:
        return AnalysisOptions()
    problem = analysis_problem(spec)
    if problem is not None:
        raise PipelineError(problem[1])
    if is_modal(spec):
        span = spec.get("frequency_range")
        return AnalysisOptions(type=MODAL, modes=spec["modes"],
                               frequency_range=(None if span is None
                                                else (float(span[0]), float(span[1]))))
    if is_buckling(spec):
        return AnalysisOptions(type=BUCKLING, modes=spec["modes"])
    return AnalysisOptions(nlgeom=spec.get("nlgeom", False),
                           max_increments=spec.get("max_increments", DEFAULT_MAX_INCREMENTS),
                           plasticity=spec.get("plasticity", False),
                           strain=spec.get("strain", False))


def read_back_settings(options: AnalysisOptions) -> tuple:
    """What a written run_config.py must give back of a sent ANALYSIS (G5.1.2.a, the read-back of
    `fea setup --config`): the type, modes, frequency range, nlgeom, plasticity and strain, and
    max_increments only when nlgeom or plasticity is on (without them the writer has always left
    max_increments out)."""
    increments = options.max_increments if (options.nlgeom or options.plasticity) else None
    return (options.type, options.modes, options.frequency_range, options.nlgeom,
            options.plasticity, options.strain, increments)


class NotStaticRun(PipelineError):
    """G5.1.2.d: a door that shows the result of a STATIC analysis was asked for a run whose
    run_config.py asks for another analysis type (refuse_unless_static). Its text is the one line of
    not_static_line. At a JSON door it is the status word "not_static" (exit code 1).

    G5.2.1.b2: `type_word` is the type word of the run's run_config.py that the guard read and
    refused (never "static"), or None when the guard refused on modal result files before it read
    the type; `run_dir` is the run folder the guard was asked about. refused_type_word gives the
    word in both cases."""

    def __init__(self, line: str, *, type_word: str | None = None, run_dir=None):
        super().__init__(line)
        self.type_word = type_word
        self.run_dir = run_dir


def run_analysis_type(run_dir) -> str:
    """G5.1.2.d: THE analysis type of a run, read from its run_config.py (the ONE reader every door
    asks). No ANALYSIS, ANALYSIS = None, or an ANALYSIS without "type" gives "static", as
    parse_analysis reads it; otherwise the type WORD the file holds, as it stands ("modal", or a
    word no door knows yet: never mapped to "static"). The file is imported only through
    core.config_loader.load_config_module (the one importer of a run_config.py). A file that is
    missing, cannot be imported or executed, an ANALYSIS that is not a dictionary, or a "type"
    that is not a text gives a PipelineError naming the file: never "static" in silence.

    This reads the run_config.py of NOW, not the type the results on disk were made with: a
    solved modal run whose file is edited by hand back to static is read as static here. The
    guard refuse_unless_static closes that case (G5.1.2.e; for a buckling run G5.2.2.f): it looks
    first at the result files themselves (modal_result_file, buckling_result_file)."""
    from core import run_layout
    from core.config_loader import load_config_module

    path = run_layout.config_file(run_dir)
    try:
        module = load_config_module(path, "_run_config_analysis_type")
    except PipelineError as fault:
        raise PipelineError(
            f"The analysis type of this run could not be read: {fault} Nothing was shown.") from fault
    except Exception as fault:  # noqa: BLE001 - any fault of the import names the file
        raise PipelineError(
            f"The analysis type of this run could not be read: {path} could not be imported "
            f"({type(fault).__name__}: {fault}). Nothing was shown.") from fault
    spec = getattr(module, "ANALYSIS", None)
    if spec is None:
        return STATIC
    if not isinstance(spec, dict):
        raise PipelineError(
            f"The analysis type of this run could not be read: ANALYSIS in {path} is not a "
            f"dictionary. Nothing was shown.")
    if "type" not in spec:
        return STATIC
    word = spec["type"]
    if not isinstance(word, str):
        raise PipelineError(
            f"The analysis type of this run could not be read: ANALYSIS \"type\" in {path} is not "
            f"a text. Nothing was shown.")
    return word


BUCKLING_TABLE_WHERE = (
    "is shown in its run summary (fea summary) and under the key 'buckling' of fea summary --json "
    "and fea run --json; no door of this version shows its buckled shapes yet")
"""G5.2.2.g: where the factor table of a solved buckling run is shown (the block of
postprocessing.run_summary.buckling_block in run_summary.txt, and the key `buckling` of the
--json bodies of `fea summary` and `fea run`); the part of the two buckling refusal lines below
that says so."""


def not_static_line(run_label: str, word: str, door: str) -> str:
    """G5.1.2.d: the ONE line of a result door that refuses a run whose analysis type `word` is not
    "static". It names the run, its type word and the door, and what to use instead. G5.2.2.e: a
    buckling run gets a line of its own (a known type, so never "does not know"); G5.2.2.g: it
    names where the factor table of a solved buckling run is shown (BUCKLING_TABLE_WHERE)."""
    if word == MODAL:
        return (f"Run {run_label} is a modal analysis (ANALYSIS \"type\": \"modal\"), and {door} "
                f"shows the result of a static analysis only: a modal run has no static result to "
                f"show. Its mode table and mode shapes come with the modal result screens, which "
                f"are not built yet in this version. Nothing was read, opened or written.")
    if word == BUCKLING:
        # G5.2.2.e (CRITIC_PLAN C-3): the ONE buckling line of every door of a static result
        return (f"Run {run_label} has the analysis type 'buckling' (a buckling analysis), and "
                f"{door} shows the result of a static analysis only: a buckling run has no static "
                f"result to show. The buckling factor table of a solved buckling run "
                f"{BUCKLING_TABLE_WHERE}. Nothing was read, opened or written.")
    return (f"Run {run_label} has the analysis type {word!r} (ANALYSIS \"type\" in its "
            f"run_config.py), which {door} does not know: it shows the result of a static "
            f"analysis only, and a run of another type is never shown as one. Use \"static\" or "
            f"\"modal\", or a door built for that type. Nothing was read, opened or written.")


def modal_result_file(run_dir):
    """G5.1.2.e: the first of results/mode_table.json and results/mode_shapes.npz
    (core.run_layout.mode_table_file, mode_shapes_file) that stands in the run's results folder,
    or None. Only looked for, never opened: a run that holds one has results that are modal."""
    from core import run_layout

    results = run_layout.results_dir(run_dir)
    for path in (run_layout.mode_table_file(results), run_layout.mode_shapes_file(results)):
        if path.exists() or path.is_symlink():
            return path
    return None


def modal_results_line(run_label: str, path, door: str) -> str:
    """G5.1.2.e: the ONE line of a door of a static result that refuses a run whose results are
    modal (modal_result_file found `path`), whatever its run_config.py says now."""
    return (f"Run {run_label}: its results are modal ({path} stands), and {door} shows the result "
            f"of a static analysis only, whatever the run's run_config.py says now: a modal result "
            f"is never shown as a static one, and no door of this version shows a modal result yet. "
            f"For a static result, solve the run again with a static ANALYSIS (fea run). Nothing "
            f"was read, opened or written.")


def buckling_result_file(run_dir):
    """G5.2.2.f: the first of results/buckling_factors.json, results/buckled_shapes.npz and
    results/buckling_static.npz (core.run_layout.buckling_factors_file, buckled_shapes_file,
    buckling_static_file) that stands in the run's results folder, or None. Only looked for, never
    opened: a run that holds one has results that are a buckling result."""
    from core import run_layout

    results = run_layout.results_dir(run_dir)
    for path in (run_layout.buckling_factors_file(results), run_layout.buckled_shapes_file(results),
                 run_layout.buckling_static_file(results)):
        if path.exists() or path.is_symlink():
            return path
    return None


def buckling_results_line(run_label: str, path, door: str) -> str:
    """G5.2.2.f: the ONE line of a door of a static result that refuses a run whose results are a
    buckling result (buckling_result_file found `path`), whatever its run_config.py says now.
    G5.2.2.g: it names where the factor table is shown (BUCKLING_TABLE_WHERE)."""
    return (f"Run {run_label}: its results are a buckling result ({path} stands), and {door} shows the "
            f"result of a static analysis only, whatever the run's run_config.py says now: a buckling "
            f"result is never shown as a static one. Its buckling factor table {BUCKLING_TABLE_WHERE}. "
            f"For a static result, solve the run again with a static ANALYSIS (fea run). Nothing was "
            f"read, opened or written.")


def refuse_unless_static(run_dir, door: str, run_label: str | None = None) -> None:
    """G5.1.2.d: THE guard of every door that shows a static result. Called BEFORE any result file
    is read. FIRST (G5.1.2.e): a run whose results folder holds results/mode_table.json or
    results/mode_shapes.npz (modal_result_file) is refused as a modal result, whatever its
    run_config.py says now (a solved modal run whose ANALYSIS was edited back to static, removed,
    or made unreadable): NotStaticRun with the line of modal_results_line. SECOND (G5.2.2.f): a run
    whose results folder holds a file of a buckling result (buckling_result_file) is refused the
    same way, with the line of buckling_results_line and the type word "buckling" on the refusal
    (refused_type_word then gives "buckling", whatever run_config.py says now). Then the type word
    of run_config.py: NotStaticRun (the line of not_static_line) for every word other than "static"
    (so a buckling run is never shown as static or as modal), and the PipelineError of
    run_analysis_type when the type cannot be read. `door` names the door in plain words;
    `run_label` names the run (default: the run folder's path).
    G8.2.2.c: THIRD, after the two result-file tests and before the type word: a run with a load
    history (history_refusal) is refused with HistoryRun and the line of history_line. A
    run_config.py that cannot be read gives no history verdict there, so the type reader's error
    stands as before."""
    modal_file = modal_result_file(run_dir)
    if modal_file is not None:
        raise NotStaticRun(modal_results_line(run_label or str(run_dir), modal_file, door),
                           run_dir=run_dir)
    buckling_file = buckling_result_file(run_dir)
    if buckling_file is not None:
        raise NotStaticRun(buckling_results_line(run_label or str(run_dir), buckling_file, door),
                           type_word=BUCKLING, run_dir=run_dir)
    history = history_refusal(run_dir, door, run_label)
    if history is not None:
        raise HistoryRun(history, run_dir=run_dir)
    word = run_analysis_type(run_dir)
    if word != STATIC:
        raise NotStaticRun(not_static_line(run_label or str(run_dir), word, door), type_word=word,
                           run_dir=run_dir)


def refused_type_word(fault: NotStaticRun) -> str | None:
    """G5.2.1.b2: the type word of the run that `fault` (a refusal of refuse_unless_static)
    refused: the word the guard read; when the guard refused on modal result files before it read
    the type, the word run_analysis_type reads now from the run folder. None when that word cannot
    be read (the reader's PipelineError) or no run folder was handed over: never guessed. Only the
    JSON doors of view.py ask it, after the refusal, to shape their not_static body."""
    if fault.type_word is not None:
        return fault.type_word
    if fault.run_dir is None:
        return None
    try:
        return run_analysis_type(fault.run_dir)
    except PipelineError:
        return None


def is_buckling_run(run_dir) -> bool:
    """G5.2.2.e round 2 (R2-2): True when the run's type word, read by THE one reader
    run_analysis_type, is "buckling". A door whose own checks of the results folder, the result
    files or the solver input stand BEFORE its guard asks this first and, on True, calls
    refuse_unless_static there: no door of this version shows a buckling result, so a buckling run,
    solved or not (`fea run` solves it since G5.2.2.f), never meets "Run the analysis first" or
    "solve it first (fea run)" (advice that would not lead to a shown result). False for
    every other word and when the type cannot be read: the door then keeps its own order, and the
    guard names the reader's error at its usual place (static, modal and other words unchanged)."""
    try:
        return run_analysis_type(run_dir) == BUCKLING
    except PipelineError:
        return False


# --------------------------------------------------------------------------- #
# G8.2.2.c: a run with a load history at the doors that read ONE final state
# --------------------------------------------------------------------------- #

class HistoryRun(PipelineError):
    """G8.2.2.c: a door that reads ONE final state of a run was asked for a run with a load history
    (run_has_history). Its text is the one line of history_line. NOT a NotStaticRun: the run's type
    is static, and a door that maps NotStaticRun to a word maps this class to its own (status word
    "load_history" at the JSON doors of view, view-picture and check; reason "load_history" of the
    reaction probe; "refused" of the convergence study). `run_dir`: the run folder refused."""

    def __init__(self, line: str, *, run_dir=None):
        super().__init__(line)
        self.run_dir = run_dir


def run_has_history(run_dir) -> bool:
    """G8.2.2.c: True when the run's run_config.py holds HISTORY or CURVES, read as `fea run` reads
    them (K-6 of G8.2.2.b): the file imported by core.config_loader.load_config_module (the one
    importer), CURVES and HISTORY by getattr, solving.history_options.has_history (so an annotated
    `CURVES: dict = {...}` counts). False when the run holds neither, and also when the file is
    missing or cannot be imported or executed: no history verdict is given then, and the door goes
    on as it is built (the type reader names the file's fault at its own place)."""
    from core import run_layout
    from core.config_loader import load_config_module
    from solving import history_options

    try:
        module = load_config_module(run_layout.config_file(run_dir), "_run_config_load_history")
    except Exception:  # noqa: BLE001 - no verdict on a file that cannot be read; never a guess
        return False
    return history_options.has_history(getattr(module, "CURVES", None), getattr(module, "HISTORY", None))


def history_line(run_label: str, door: str) -> str:
    """G8.2.2.c: the ONE line of a door that reads one final state, on a run with a load history.
    It names the run and the door, says the door does not read a load history in this version and
    that nothing was changed; it gives no advice to run or solve the run (`fea run` refuses a load
    history in this version) and calls the run neither "not static" nor any other type."""
    return (f"{run_label} has a load history: {door} reads one final state and does not read a "
            f"load history in this version. Nothing was changed.")


def history_refusal(run_dir, door: str, run_label: str | None = None) -> str | None:
    """G8.2.2.c: THE check of the doors of one final state: the line of history_line when the run
    has a load history (run_has_history), else None. `run_label` names the run (default: the run
    folder's path)."""
    if not run_has_history(run_dir):
        return None
    return history_line(run_label or str(run_dir), door)


def refuse_history_run(run_dir, door: str, run_label: str | None = None) -> None:
    """G8.2.2.c: for a door whose own "no results" / "no input" test stands BEFORE
    refuse_unless_static: a run with a load history goes through refuse_unless_static there, so its
    two result-file tests keep their place and the run is then refused with HistoryRun. Nothing for
    a run without a load history (the door keeps its own order)."""
    if run_has_history(run_dir):
        refuse_unless_static(run_dir, door, run_label)


VALIDATION_SIBLINGS = {"cantilever_plastic_increment": {"plastic": ("control_run",)},
                       "cantilever_plastic_large_deflection": {"plastic_nlgeom": ("twin_run", "control_run")}}
"""G8.2.2.c: the validation cases that read another run of the project (case -> role -> the VALIDATION
keys that name it), as their validators read them: postprocessing.validation (control_run of the role
plastic) and postprocessing.plastic_ld_validation (twin_run and control_run of the role plastic_nlgeom).
Case and role compared in lower case."""

_SIBLING_WORDS = {"control_run": "control run", "twin_run": "linear twin run"}


def sibling_door(case: str, key: str) -> str:
    """G8.2.2.c: the door words of a validation case that reads the run its VALIDATION `key` names."""
    return (f"the validation case '{case}', which names it as its {_SIBLING_WORDS.get(key, key)} "
            f"(VALIDATION \"{key}\"),")


def sibling_history_line(project_dir, case: str, key: str, run_name: Any) -> str | None:
    """G8.2.2.c: the line of history_line for the run `run_name` of the project that a validation
    case reads (its VALIDATION `key`), when that run has a load history; else None (also with no
    project folder or no run name: the validator then answers as it is built)."""
    from pathlib import Path
    from core import run_layout

    if project_dir is None or not isinstance(run_name, str) or not run_name.strip():
        return None
    return history_refusal(run_layout.run_root(Path(project_dir), run_name), sibling_door(case, key),
                           f"{Path(project_dir).name}/{run_name}")


def validation_sibling_history(project_dir, validation_spec: Any) -> list[str]:
    """G8.2.2.c: one line (sibling_history_line) for each run of the project that the run's
    VALIDATION names for its validator to read (VALIDATION_SIBLINGS) and that has a load history, in
    the order of VALIDATION_SIBLINGS; [] for every other VALIDATION. What run.py and `fea
    presolve-check` hand the pre-solve checks (VALIDATION_CONTROL_RUN_HAS_HISTORY)."""
    if not isinstance(validation_spec, dict):
        return []
    case = str(validation_spec.get("case", "")).lower()
    role = str(validation_spec.get("role", "")).lower()
    lines = []
    for key in VALIDATION_SIBLINGS.get(case, {}).get(role, ()):
        line = sibling_history_line(project_dir, case, key, validation_spec.get(key))
        if line is not None:
            lines.append(line)
    return lines


def _names(entries: Any, key: str = "target") -> str:
    """'A', 'B' for the readable targets of a list of entries; '' when none can be read."""
    names = []
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get(key), str) and entry[key].strip():
            name = entry[key].upper()
            if name not in names:
                names.append(name)
    return ", ".join(f"'{name}'" for name in names)


def modal_problems(*, constraints: Any, loads: Any, symmetry_plane: Any, gravity_present: bool,
                   validation: Any, material_name: Any = None, has_density: bool | None = None,
                   is_plastic: bool | None = None,
                   centrifugal_present: bool = False) -> list[tuple[str, str]]:
    """
    G5.1.2.a: the rules of a MODAL run against the rest of its configuration, every one that applies,
    as (branch, message). The caller applies them only when is_modal(raw ANALYSIS) holds, also when
    'modes' or 'frequency_range' is refused. An input a frequency step would ignore is refused, never
    dropped in silence. `has_density` and `is_plastic` are facts of the loaded material, None when the
    material could not be loaded (then the two material rules are not evaluated).
    G5.1.2.g: a validation block whose case, lower-cased, is MODAL_CASE is not refused here (its own
    rules stand in modal_case_problems); every other case, and a block with no readable case, is.
    G7.1.2.b: `centrifugal_present` (the run's CENTRIFUGAL is not None) gives modal_with_centrifugal,
    right after modal_with_gravity: prestressed modal is not validated. Default False: a caller that
    does not pass it is unchanged (the guided setup and copy-run until their own leaves).
    """
    found: list[tuple[str, str]] = []
    name = material_name if isinstance(material_name, str) else "?"
    if has_density is False:
        found.append((
            "modal_material_no_density",
            f"Material '{name}' has no density, and a modal analysis needs one: the natural "
            f"frequencies come from the part's mass as well as its stiffness. Add \"density\" "
            f"(tonne/mm^3, e.g. 7.85e-9 for steel) to the material file, or choose a material "
            f"that has one."))
    if is_plastic is True:
        found.append(_plastic_material_problem(MODAL, name))
    if isinstance(loads, list) and loads:
        targets = _names(loads)
        what = (f"the load(s) on {targets}" if targets else "the entries of loads")
        found.append((
            "modal_with_loads",
            f"A modal analysis (a frequency step) ignores loads: {what} would have no effect on "
            f"the natural frequencies or the mode shapes, so the run is refused rather than drop "
            f"them in silence. Remove the loads for a modal run (an empty list is accepted)."))
    if gravity_present:
        found.append((
            "modal_with_gravity",
            "A modal analysis (a frequency step) ignores GRAVITY: the self-weight would have no "
            "effect on the natural frequencies or the mode shapes, so the run is refused rather "
            "than drop it in silence. Remove the gravity for a modal run."))
    if centrifugal_present:
        found.append((
            "modal_with_centrifugal",
            "A modal analysis with a centrifugal load would be a prestressed modal analysis (the "
            "stress of the spinning part changes its natural frequencies), and prestressed modal is "
            "not validated in this version, so the run is refused rather than drop the load in "
            "silence. Remove the centrifugal load for a modal run (the natural frequencies of the part "
            "at rest), or run the centrifugal load as a linear static analysis."))
    valued = [e for e in constraints if isinstance(e, dict) and "value" in e] \
        if isinstance(constraints, list) else []
    if valued:
        targets = _names(valued)
        found.append((
            "modal_with_prescribed_displacement",
            f"A modal analysis (a frequency step) ignores a prescribed displacement: the "
            f"constraint \"value\" on {targets or 'a constraint'} would be dropped, so the run is "
            f"refused rather than drop it in silence. Remove the \"value\" (a constraint without a "
            f"value is a support) for a modal run."))
    if symmetry_plane:
        found.append((
            "modal_with_symmetry_plane",
            f"SYMMETRY_PLANE {symmetry_plane!r} declares a check that is made after a static solve "
            f"only; a modal analysis has no such check, so the run is refused. Remove the symmetry "
            f"plane for a modal run."))
    supports = [e for e in constraints if isinstance(e, dict) and "value" not in e] \
        if isinstance(constraints, list) else []
    if isinstance(constraints, list) and not supports:
        found.append((
            "modal_without_support",
            "A modal analysis needs at least one support (a constraint without a \"value\"). A "
            "free part has rigid-body modes at zero frequency, and rigid-body modes are not "
            "validated in this version, so a free part is refused."))
    if validation is not None and not _names_modal_case(validation):
        case = validation.get("case") if isinstance(validation, dict) else None
        named = f"Validation case {case!r}" if case is not None else "The validation block"
        # G5.2.2.j: the buckling case is named as what it is (it checks a buckling result)
        checks = "a buckling result" if names_buckling_case(validation) else "a static result"
        found.append((
            "modal_with_validation",
            f"{named} checks {checks}; the one validation case of this version that checks "
            f"a modal analysis is '{MODAL_CASE}', so the run is refused. Remove the validation "
            f"block, or use {{\"case\": \"{MODAL_CASE}\"}}, for a modal run."))
    return found


def _plastic_material_problem(type_word: str, name: str) -> tuple[str, str]:
    """THE rule of a material with a plasticity curve on an eigen run (G5.1.2.a for a modal run,
    G5.2.2.a for a buckling run: one rule for both types), as (branch, message). The modal text is
    the one G5.1.2.a shipped, byte for byte."""
    return (f"{type_word}_material_plastic",
            f"Material '{name}' has a plasticity curve. A {type_word} analysis in this version is "
            f"linear and elastic, and a material with a plasticity curve is not validated for it, so "
            f"the run is refused. Choose a material without a plasticity curve for a {type_word} run.")


def _has_force_or_pressure(loads: Any) -> bool:
    """Whether a LOADS value holds at least one entry of type "force" or "pressure" (G5.2.2.a: the
    only loads a buckling step scales). Gravity and a prescribed displacement are not loads here,
    so gravity_options.has_any_load (which counts them) is not used. G5.2.2.e (CRITIC_PLAN C-1): a
    force counts only when its "vector" holds a finite number other than 0, a pressure only when its
    "magnitude" is a finite number other than 0 (a zero load leaves the buckling factors nothing to
    scale)."""
    def _nonzero(value: Any) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value != 0)

    def _counts(entry: Any) -> bool:
        if not isinstance(entry, dict):
            return False
        if entry.get("type") == "force":
            vector = entry.get("vector")
            return isinstance(vector, (list, tuple)) and any(_nonzero(v) for v in vector)
        if entry.get("type") == "pressure":
            return _nonzero(entry.get("magnitude"))
        return False

    return isinstance(loads, list) and any(_counts(entry) for entry in loads)


def _offset_forces(loads: Any) -> list[dict[str, Any]]:
    """G5.2.2.b2: the entries of a LOADS value that are forces with an offset that is not zero.
    A force is judged as the solver-input builder reads it (solving.pygccx_builder.build_model: a
    "type" left out, or a text that reads "force" in any case: "force", "Force", "FORCE"; CRITIC_PLAN
    C-1 of the leaf). The offset is read as that builder reads it too (round 2 of the leaf, CRITIC_WORK
    C-1): float() of each of its values, so a text "10" is 10, True is 1, the text "123" is 1, 2 and
    3, and NaN and an infinity are numbers that are not 0. It counts when that reading gives exactly
    three numbers and one of them is not 0, whatever the set-up's shape check
    (tagging.setup_config._check_loads) says of it: the builder would write such a force with that
    offset. Never raises, for any value of loads, of an entry or of an offset (PLAN_AMENDMENT_A A1):
    an offset the builder cannot read as three numbers ("x", 5, None, [1, 2], [None, 0, 0]) is not
    judged here and is left to that shape check, as before this leaf."""
    def _builder_offset(offset: Any) -> list[float] | None:
        """The offset as pygccx_builder.build_model reads it ([float(v) for v in offset], an offset
        None being no offset), or None when that reading fails or does not give three values."""
        if offset is None:
            return None
        try:
            values = [float(v) for v in offset]
        except Exception:  # noqa: BLE001 - any failure of the builder's own reading: not judged here
            return None
        return values if len(values) == 3 else None

    def _is_offset_force(entry: Any) -> bool:
        if not isinstance(entry, dict):
            return False
        kind = entry.get("type", "force")
        if not (isinstance(kind, str) and kind.lower() == "force"):
            return False
        values = _builder_offset(entry.get("offset"))
        return values is not None and any(v != 0.0 for v in values)

    if not isinstance(loads, (list, tuple)):
        return []
    return [entry for entry in loads if _is_offset_force(entry)]


def buckling_problems(*, constraints: Any, loads: Any, symmetry_plane: Any, gravity_present: bool,
                      validation: Any, material_name: Any = None,
                      is_plastic: bool | None = None,
                      centrifugal_present: bool = False) -> list[tuple[str, str]]:
    """
    G5.2.2.a: the rules of a BUCKLING run against the rest of its configuration, every one that
    applies, as (branch, message), in the order of their pre-solve ids. The caller applies them only
    when is_buckling(raw ANALYSIS) holds, also when another key of the block is refused. `is_plastic`
    is a fact of the loaded material, None when the material could not be loaded (then the material
    rule is not evaluated). A material without density is accepted (a buckling step needs none).
    Branches: buckling_material_plastic (the rule of a modal run, one helper);
    buckling_without_load (no force and no pressure: gravity and a constraint "value" do not count);
    buckling_with_prescribed_displacement; buckling_with_gravity; buckling_with_symmetry_plane;
    buckling_without_support; buckling_with_validation (any validation block, whatever it holds);
    G5.2.2.b2: buckling_with_offset_force (a force with an offset that is not zero, _offset_forces;
    ONE problem that names every such force; beside a pressure the rule of an eccentric force with a
    pressure, ECCENTRIC_FORCE_WITH_PRESSURE_LOAD, is given as well).
    G5.2.2.j: buckling_with_validation no longer refuses a block whose case, lower-cased, is
    BUCKLING_CASE (its own rules stand in buckling_case_problems); every other block still is.
    G7.1.2.b: `centrifugal_present` (the run's CENTRIFUGAL is not None) gives buckling_with_centrifugal,
    right after buckling_with_gravity: buckling under spin is not validated. Default False: a caller
    that does not pass it is unchanged (the guided setup and edit, copy-run and the solver-input
    builder until their own leaves). buckling_with_offset_force stays the last branch.
    """
    found: list[tuple[str, str]] = []
    name = material_name if isinstance(material_name, str) else "?"
    if is_plastic is True:
        found.append(_plastic_material_problem(BUCKLING, name))
    if not _has_force_or_pressure(loads):
        found.append((
            "buckling_without_load",
            "A buckling analysis needs at least one load, a force or a pressure: the buckling "
            "factors are multiples of the loads of the run, so without a load there is nothing to "
            "scale and no answer. Gravity and a prescribed displacement do not count as a load "
            "here. Add a force or a pressure to loads."))
    valued = [e for e in constraints if isinstance(e, dict) and "value" in e] \
        if isinstance(constraints, list) else []
    if valued:
        targets = _names(valued)
        found.append((
            "buckling_with_prescribed_displacement",
            f"A prescribed displacement (the constraint \"value\" on {targets or 'a constraint'}) "
            f"cannot be part of a buckling run: a buckling step scales loads, not displacements, so "
            f"the buckling factors would have no clear meaning, and the run is refused. Remove the "
            f"\"value\" (a constraint without a value is a support) and drive the part with a force "
            f"or a pressure."))
    if gravity_present:
        found.append((
            "buckling_with_gravity",
            "GRAVITY (the self-weight) is not validated for buckling in this version: no buckling "
            "case with a self-weight has been checked, so the run is refused. Remove the gravity "
            "for a buckling run and apply the loads as forces or pressures."))
    if centrifugal_present:
        found.append((
            "buckling_with_centrifugal",
            "A centrifugal load cannot be part of a buckling run in this version: buckling under spin "
            "(the spinning load scaled with the buckling factors, or held as a preload beside them) is "
            "not validated, so the run is refused rather than drop the load in silence. Remove the "
            "centrifugal load for a buckling run, or run it as a linear static analysis."))
    if symmetry_plane:
        found.append((
            "buckling_with_symmetry_plane",
            f"SYMMETRY_PLANE {symmetry_plane!r} declares the part, its supports and its loads "
            f"symmetric about that plane. A buckling analysis must not rest on symmetry: the "
            f"buckling modes that are not symmetric about the plane would be lost, and the lowest "
            f"buckling factor can be one of them, so the run is refused. Remove the symmetry plane "
            f"and model the whole part for a buckling run."))
    supports = [e for e in constraints if isinstance(e, dict) and "value" not in e] \
        if isinstance(constraints, list) else []
    if isinstance(constraints, list) and not supports:
        found.append((
            "buckling_without_support",
            "A buckling analysis needs at least one support (a constraint without a \"value\"). A "
            "free part (no support) can move as a rigid body and has no buckling answer, so a free "
            "part is refused."))
    if validation is not None and not names_buckling_case(validation):
        case = validation.get("case") if isinstance(validation, dict) else None
        named = f"Validation case {case!r}" if case is not None else "The validation block"
        found.append((
            "buckling_with_validation",
            f"{named} checks a static or a modal result; the one validation case of this version "
            f"that checks a buckling analysis is '{BUCKLING_CASE}', so the run is refused. Remove the "
            f"validation block, or use {{\"case\": \"{BUCKLING_CASE}\"}}, for a buckling run."))
    eccentric = _offset_forces(loads)
    if eccentric:
        targets = _names(list(eccentric))
        several = len(eccentric) > 1
        subject = (f"The force{'s' if several else ''} on {targets} {'have' if several else 'has'}"
                   if targets else ("Forces of this run have" if several else "A force of this run has"))
        found.append((
            "buckling_with_offset_force",
            f"{subject} an offset (an eccentric force, whose moment "
            f"bends the part), and an offset force cannot be part of a buckling run: a linear "
            f"buckling step scales the moment of the offset with the load but does not give the "
            f"strength lost by an eccentric column, so the buckling factors would seem to allow for "
            f"the eccentricity when they do not, and the run is refused. Remove the offset for the "
            f"buckling run (the force then acts at the centroid of the loaded face); to read the "
            f"moment the offset adds, run a linear static analysis with the offset force."))
    return found


def _names_modal_case(validation: Any) -> bool:
    """Whether a raw VALIDATION value names MODAL_CASE (its "case", lower-cased; a text only)."""
    return (isinstance(validation, dict) and isinstance(validation.get("case"), str)
            and validation["case"].lower() == MODAL_CASE)


def modal_case_problems(validation: Any, *, analysis_spec: Any, constraints: Any,
                        tag_dims: dict[str, int] | None = None) -> list[tuple[str, str]]:
    """
    G5.1.2.g: THE set-up rule of the modal validation case MODAL_CASE, as (branch, message), every one
    that applies; [] when `validation` (the raw VALIDATION value) does not name the case. Used by
    tagging.setup_config.validate_config and solving.presolve_checks (one id per branch there); no
    second copy. Branches, in this order:
      modal_case_on_static_run  the case on a run whose raw ANALYSIS is not modal (is_modal);
      modal_case_modes          'modes' (a valid whole number) below MODAL_CASE_MIN_MODES;
      modal_case_range          a 'frequency_range' is given (the case needs the lowest modes, and a
                                range can leave some out: CRITIC_PLAN N-5 of G5.1.2.g);
      modal_case_support        not exactly one constraint entry, or that entry is not a face tag
                                held in dof 1, 2 and 3 without a "value" (the face test is made where
                                the caller knows the tag dimensions, `tag_dims` NAME -> 2 face, 1 edge;
                                with tag_dims None it is not made);
      modal_case_keys           a key other than "case" in the block.
    A 'modes' that is itself invalid is left to the ANALYSIS rules.
    """
    if not _names_modal_case(validation):
        return []
    found: list[tuple[str, str]] = []
    if not is_modal(analysis_spec):
        found.append((
            "modal_case_on_static_run",
            f"Validation case '{MODAL_CASE}' checks a modal analysis (natural frequencies named by "
            f"their mode shapes); this run is not modal, so the run is refused. Set ANALYSIS to "
            f"{{\"type\": \"modal\", \"modes\": {MODAL_CASE_MIN_MODES}}} (or more modes), or choose a "
            f"static validation case."))
    else:
        modes = analysis_spec.get("modes")
        if _modes_valid(modes) and modes < MODAL_CASE_MIN_MODES:
            found.append((
                "modal_case_modes",
                f"Validation case '{MODAL_CASE}' needs at least {MODAL_CASE_MIN_MODES} modes (the first "
                f"axial mode of its beam is the 8th, and every bending order comes as a pair); ANALYSIS "
                f"asks 'modes' {modes}. Ask for {MODAL_CASE_MIN_MODES} or more."))
        if "frequency_range" in analysis_spec:
            found.append((
                "modal_case_range",
                f"Validation case '{MODAL_CASE}' compares the lowest modes of its beam, and a "
                f"'frequency_range' can leave some of them out, so the case could only end "
                f"inconclusive. Remove 'frequency_range' from ANALYSIS for this case."))
    entries = constraints if isinstance(constraints, list) else []
    held = entries[0] if len(entries) == 1 and isinstance(entries[0], dict) else None
    target = held.get("target") if held is not None else None
    dof = held.get("dof") if held is not None else None
    fully_held = bool(held is not None and "value" not in held and isinstance(target, str) and target.strip()
                      and isinstance(dof, list)
                      and all(isinstance(d, int) and not isinstance(d, bool) for d in dof)
                      and sorted(dof) == [1, 2, 3])
    is_face = fully_held and (tag_dims is None or tag_dims.get(target.upper()) == 2)
    if not is_face:
        what = (f"this run has {len(entries)} constraint entries" if len(entries) != 1 else
                f"the one constraint entry of this run (on {_names(entries) or 'no readable tag'}) is not that")
        found.append((
            "modal_case_support",
            f"Validation case '{MODAL_CASE}' is the beam clamped at ONE end face: it needs exactly one "
            f"constraint entry, a FACE tag held in dof [1, 2, 3] without a \"value\"; {what}. The "
            f"case's closed forms hold for that support only."))
    extra = sorted(str(key) for key in validation if key != "case")
    if extra:
        found.append((
            "modal_case_keys",
            f"Validation case '{MODAL_CASE}' takes the key \"case\" only (its reference values are "
            f"its own constants, never read from the block); unknown key(s): "
            f"{', '.join(repr(k) for k in extra)}. Remove them."))
    return found


# --------------------------------------------------------------------------- the buckling case (G5.2.2.j)
def names_buckling_case(validation: Any) -> bool:
    """Whether a raw VALIDATION value names BUCKLING_CASE (its "case", lower-cased; a text only)."""
    return (isinstance(validation, dict) and isinstance(validation.get("case"), str)
            and validation["case"].lower() == BUCKLING_CASE)


def _finite_triple(value: Any) -> list[float] | None:
    """Three finite numbers (not booleans) as floats, or None."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
        return None
    return [float(v) for v in value]


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def _case_face(geometry: dict[str, Any], name: str, role: str) -> tuple[tuple[str, str] | None, Any]:
    """One tag of the case as the geometry holds it: (None, (centroid, total area, [normals])) or
    (problem, None). The entry is read in the two forms a tag manifest holds (tagging.fingerprint:
    version 3 a list "members", versions 1 and 2 one entity inline), each member with "centroid" (three
    numbers), "direction" (the face normal, three numbers, not zero) and "size" (the area, above 0)."""
    entry = geometry.get(name)
    if not isinstance(entry, dict):
        return ("buckling_case_geometry",
                f"Validation case '{BUCKLING_CASE}' tests the {role} face {name!r} on its geometry, and the "
                f"tag geometry this check was given holds no entry for that tag, so the case cannot be "
                f"established and the run is refused."), None
    if entry.get("dim") != 2:
        return ("buckling_case_not_face",
                f"Validation case '{BUCKLING_CASE}' needs the {role} tag {name!r} to be a FACE tag; its "
                f"entry has dim {entry.get('dim')!r} (2 is a face, 1 an edge). The case's closed form "
                f"holds for an end face held or loaded whole."), None
    members = entry["members"] if "members" in entry else [entry]
    centroids, areas, normals, lacking = [], [], [], []
    for index, member in enumerate(members if isinstance(members, list) and members else [None]):
        member = member if isinstance(member, dict) else {}
        centroid = _finite_triple(member.get("centroid"))
        normal = _finite_triple(member.get("direction"))
        area = member.get("size")
        area_ok = (isinstance(area, (int, float)) and not isinstance(area, bool) and math.isfinite(area)
                   and area > 0)
        missing = [word for word, ok in (("centroid", centroid is not None),
                                         ("normal", normal is not None and _norm(normal) > 0),
                                         ("area", area_ok)) if not ok]
        if missing:
            lacking.append(f"member {index + 1}: {', '.join(missing)}")
            continue
        centroids.append(centroid)
        areas.append(float(area))
        normals.append(normal)
    if lacking:
        return ("buckling_case_geometry",
                f"Validation case '{BUCKLING_CASE}' tests the {role} face {name!r} on its geometry, and "
                f"its tag entry lacks a usable {'; '.join(lacking)} (each member needs a centroid, a "
                f"normal that is not zero and an area above 0), so the case cannot be established and "
                f"the run is refused."), None
    total = sum(areas)
    centroid = [sum(c[axis] * a for c, a in zip(centroids, areas)) / total for axis in range(3)]
    return None, (centroid, total, normals)


def buckling_case_problems(validation: Any, *, analysis_spec: Any, constraints: Any, loads: Any,
                           geometry: dict[str, Any] | None) -> list[tuple[str, str]]:
    """
    G5.2.2.j: THE set-up rule of the buckling validation case BUCKLING_CASE, as (branch, message), every
    one that applies; [] when `validation` (the raw VALIDATION value) does not name the case. Used by
    tagging.setup_config.validate_config, solving.presolve_checks (one id per branch there) and
    tagging.copy_run.buckling_edit_refusal; no second copy. The callers do not apply it on a modal run
    (modal_with_validation refuses the block there). `geometry` is the tags of the run as a tag
    manifest holds them (NAME -> entry with "dim" and its members' centroid, normal "direction" and
    area "size"): at `fea setup --config` the entries set-up builds for new tags, or the previous run's
    manifest for "replicate"; at the run, `fea presolve-check`, copy-run and edit-run the run's own
    manifest. With geometry None, or an entry that lacks a value, the case is REFUSED, never passed
    unchecked. Branches, in this order:
      buckling_case_on_static_run  the case on a run whose raw ANALYSIS is not buckling (that one alone);
      buckling_case_few_factors    'modes' (a valid whole number) below BUCKLING_CASE_MIN_FACTORS;
      buckling_case_many_factors   'modes' above BUCKLING_CASE_MAX_FACTORS;
      buckling_case_keys           a key other than "case" in the block;
      buckling_case_support        not exactly one constraint entry held in dof 1, 2 and 3 without a
                                   "value";
      buckling_case_load_count     not exactly one load entry;
      buckling_case_load_type      the one load is not a force (a pressure, for one);
      buckling_case_force_size     the force's target or vector cannot be read, or its size is not
                                   1000 N;
      buckling_case_geometry       no geometry given, no entry for a tag, or an entry that lacks a
                                   centroid, a normal or an area;
      buckling_case_not_face       a tag of the two is not a face tag;
      buckling_case_axis_length    the centroids of the two faces are not the beam's length apart;
      buckling_case_face_size      a tag's total area is not 400 mm^2;
      buckling_case_face_normal    a member face's normal is not along the axis between the centroids;
      buckling_case_force_axis     the force has a part across that axis;
      buckling_case_tensile        the force does not press the loaded face toward the held face.
    The geometry branches are tested only when the support and the load are each one readable entry;
    the axis branches only when the two faces' geometry was read. A 'modes' that is itself invalid is
    left to the ANALYSIS rules; gravity, a prescribed displacement and an offset are refused by
    buckling_problems (BUCKLING_WITH_GRAVITY, BUCKLING_WITH_PRESCRIBED_DISPLACEMENT,
    BUCKLING_WITH_OFFSET_FORCE).
    """
    if not names_buckling_case(validation):
        return []
    case = BUCKLING_CASE
    if not is_buckling(analysis_spec):
        return [(
            "buckling_case_on_static_run",
            f"Validation case '{case}' checks a buckling analysis (buckling factors named by their buckled "
            f"shapes); this run is not a buckling run, so the run is refused. Set ANALYSIS to "
            f"{{\"type\": \"buckling\", \"modes\": {BUCKLING_CASE_MIN_FACTORS}}} ({BUCKLING_CASE_MIN_FACTORS} "
            f"to {BUCKLING_CASE_MAX_FACTORS} factors), or choose a static validation case.")]
    found: list[tuple[str, str]] = []
    modes = analysis_spec.get("modes")
    if _modes_valid(modes) and modes < BUCKLING_CASE_MIN_FACTORS:
        found.append((
            "buckling_case_few_factors",
            f"Validation case '{case}' needs {BUCKLING_CASE_MIN_FACTORS} to {BUCKLING_CASE_MAX_FACTORS} "
            f"buckling factors: its gated rows are bending pairs 1 and 2, and every bending order of its "
            f"square beam comes as a pair; ANALYSIS asks 'modes' {modes}. Ask for "
            f"{BUCKLING_CASE_MIN_FACTORS} to {BUCKLING_CASE_MAX_FACTORS}."))
    if _modes_valid(modes) and modes > BUCKLING_CASE_MAX_FACTORS:
        found.append((
            "buckling_case_many_factors",
            f"Validation case '{case}' takes {BUCKLING_CASE_MIN_FACTORS} to {BUCKLING_CASE_MAX_FACTORS} "
            f"buckling factors: it names bending orders 1 to 4 (8 modes), and a further factor would be "
            f"a mode it cannot name, so a correct solve could only end inconclusive; ANALYSIS asks "
            f"'modes' {modes}. Ask for {BUCKLING_CASE_MIN_FACTORS} to {BUCKLING_CASE_MAX_FACTORS}."))
    extra = sorted(str(key) for key in validation if key != "case")
    if extra:
        found.append((
            "buckling_case_keys",
            f"Validation case '{case}' takes the key \"case\" only (its reference values are its own "
            f"constants, never read from the block); unknown key(s): "
            f"{', '.join(repr(k) for k in extra)}. Remove them."))

    entries = constraints if isinstance(constraints, list) else []
    held = entries[0] if len(entries) == 1 and isinstance(entries[0], dict) else None
    target = held.get("target") if held is not None else None
    dof = held.get("dof") if held is not None else None
    held_name = None
    if (held is not None and "value" not in held and isinstance(target, str) and target.strip()
            and isinstance(dof, list) and all(isinstance(d, int) and not isinstance(d, bool) for d in dof)
            and sorted(dof) == [1, 2, 3]):
        held_name = target.upper()
    else:
        what = (f"this run has {len(entries)} constraint entries" if len(entries) != 1 else
                f"the one constraint entry of this run (on {_names(entries) or 'no readable tag'}) is not that")
        found.append((
            "buckling_case_support",
            f"Validation case '{case}' is the beam held at ONE end face: it needs exactly one constraint "
            f"entry, a face tag held in dof [1, 2, 3] without a \"value\"; {what}. The case's closed form "
            f"holds for that support only."))

    load_entries = loads if isinstance(loads, list) else []
    force_name, force = None, None
    if len(load_entries) != 1:
        found.append((
            "buckling_case_load_count",
            f"Validation case '{case}' is pressed by ONE force: it needs exactly one load entry; this run "
            f"has {len(load_entries)}. Nothing else may be loaded."))
    else:
        entry = load_entries[0] if isinstance(load_entries[0], dict) else {}
        kind = entry.get("type", "force")
        if not (isinstance(kind, str) and kind.lower() == "force"):
            found.append((
                "buckling_case_load_type",
                f"Validation case '{case}' is pressed by one FORCE; the one load of this run is of type "
                f"{kind!r}. A pressure is not this case (the case is set up with a force only). Use "
                f"{{\"type\": \"force\", \"vector\": [...]}} of {BUCKLING_CASE_FORCE_N:g} N."))
        else:
            vector = _finite_triple(entry.get("vector"))
            name = entry.get("target")
            if vector is None or not (isinstance(name, str) and name.strip()):
                found.append((
                    "buckling_case_force_size",
                    f"Validation case '{case}' needs one force of {BUCKLING_CASE_FORCE_N:g} N on a named "
                    f"face; the target or the vector of the one force of this run cannot be read (a "
                    f"vector is three finite numbers)."))
            else:
                size = _norm(vector)
                if abs(size - BUCKLING_CASE_FORCE_N) > BUCKLING_CASE_FORCE_REL_TOL * BUCKLING_CASE_FORCE_N:
                    found.append((
                        "buckling_case_force_size",
                        f"Validation case '{case}' is pressed by one force of {BUCKLING_CASE_FORCE_N:g} N; "
                        f"the force of this run has the size {size:.6g} N. Give the force the size "
                        f"{BUCKLING_CASE_FORCE_N:g} N."))
                force_name, force = name.upper(), vector

    if held_name is None or force_name is None:
        return found
    if geometry is None:
        found.append((
            "buckling_case_geometry",
            f"Validation case '{case}' tests the held face and the loaded face on their geometry (centroid, "
            f"normal and area of every member of the two tags), and no tag geometry was given to this "
            f"check, so the case cannot be established and the run is refused."))
        return found
    by_name = {str(key).upper(): value for key, value in geometry.items()} if isinstance(geometry, dict) else {}
    faces = {}
    for role, name in (("held", held_name), ("loaded", force_name)):
        problem, face = _case_face(by_name, name, role)
        if problem is not None:
            found.append(problem)
        else:
            faces[role] = face
    if len(faces) != 2:
        return found

    held_centroid, held_area, held_normals = faces["held"]
    load_centroid, load_area, load_normals = faces["loaded"]
    axis = [lc - hc for lc, hc in zip(load_centroid, held_centroid)]
    length = _norm(axis)
    if abs(length - BUCKLING_CASE_LENGTH_MM) > BUCKLING_CASE_LENGTH_TOL_MM:
        found.append((
            "buckling_case_axis_length",
            f"Validation case '{case}' is held at one END face and loaded on the other: the centroids of "
            f"{held_name!r} and {force_name!r} must lie the beam's length, {BUCKLING_CASE_LENGTH_MM:g} mm "
            f"(within {BUCKLING_CASE_LENGTH_TOL_MM:g} mm), apart; they lie {length:.6g} mm apart."))
    area = BUCKLING_CASE_SECTION_SIDE_MM ** 2
    wrong = [f"{name!r} {size:.6g} mm^2" for name, size in ((held_name, held_area), (force_name, load_area))
             if abs(size - area) > BUCKLING_CASE_AREA_REL_TOL * area]
    if wrong:
        found.append((
            "buckling_case_face_size",
            f"Validation case '{case}' holds and loads WHOLE end faces of {area:g} mm^2 (within "
            f"{BUCKLING_CASE_AREA_REL_TOL:.1%}, PROVISIONAL); the total area of {', '.join(wrong)} is not "
            f"that (a side face, or a part of an end face)."))
    if length > 0:
        unit = [v / length for v in axis]
        tilted = []
        for name, normals in ((held_name, held_normals), (force_name, load_normals)):
            worst = min(abs(sum(n * u for n, u in zip(normal, unit))) / _norm(normal) for normal in normals)
            if worst < BUCKLING_CASE_NORMAL_COS:
                tilted.append(f"{name!r} (|cos| {worst:.6f})")
        if tilted:
            found.append((
                "buckling_case_face_normal",
                f"Validation case '{case}' needs every face of the held and the loaded tag to face along the "
                f"axis between their centroids (|cos| of the normal with that axis at least "
                f"{BUCKLING_CASE_NORMAL_COS}, PROVISIONAL); not so for {', '.join(tilted)}."))
        size = _norm(force)
        along = sum(f * u for f, u in zip(force, unit))
        across = _norm([f - along * u for f, u in zip(force, unit)])
        if across > BUCKLING_CASE_FORCE_REL_TOL * size:
            found.append((
                "buckling_case_force_axis",
                f"Validation case '{case}' presses its beam ALONG its axis (from the centroid of "
                f"{held_name!r} to that of {force_name!r}); the force of this run has a part of "
                f"{across:.6g} N across that axis. Give the force along the axis only."))
        if along >= 0:
            found.append((
                "buckling_case_tensile",
                f"Validation case '{case}' presses its beam: the force on {force_name!r} must point toward "
                f"the held face {held_name!r} (compression); the force of this run does not (its part "
                f"along the axis from {held_name!r} to {force_name!r} is {along:.6g} N). Reverse the "
                f"force."))
    return found


def _unsupported_combinations(loads: list[dict[str, Any]],
                              symmetry_plane: str | None) -> list[str]:
    """Plain descriptions of the load and symmetry features that neither
    large deflection nor plasticity has been validated with."""
    problems = []
    for entry in loads:
        name = str(entry.get("target", "?"))
        kind = str(entry.get("type", "force")).lower()
        if kind == "pressure":
            problems.append(f"the pressure load on '{name}'")
        else:
            offset = entry.get("offset")
            if offset and any(float(v) != 0.0 for v in offset):
                problems.append(f"the offset (eccentric) force on '{name}'")
    if symmetry_plane:
        problems.append("the symmetry plane")
    return problems


def _gravity_combination_problems(options: AnalysisOptions,
                                  loads: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """L1.2: GRAVITY (a body load) is validated for linear-static, elastic
    runs with force loads only. (branch, message) for each combination that is not."""
    found: list[tuple[str, str]] = []
    if options.nlgeom or options.plasticity:
        which = " and ".join(
            name for name, on in (("large deflection (nlgeom)", options.nlgeom),
                                  ("plasticity", options.plasticity)) if on)
        found.append((
            "gravity_with_nlgeom_or_plasticity",
            f"GRAVITY is not supported together with {which}: the self-weight "
            f"load has only been validated for linear-static elastic analysis, "
            f"so the run is refused rather than risk a wrong answer. Remove "
            f"GRAVITY, or turn {which} off."
        ))
    try:
        has_pressure = any(str(e.get("type", "force")).lower() == "pressure" for e in loads)
    except Exception:
        # O3.1 round 4, F14: the legacy code raised the nlgeom/plasticity refusal BEFORE it looked at
        # the loads, so a malformed load entry must not replace a refusal already found here.
        # Nothing found yet: the crash propagates exactly as in the legacy code.
        if not found:
            raise
        return found
    if has_pressure:
        found.append((
            "gravity_with_pressure_load",
            "GRAVITY together with a pressure load is not supported yet: the "
            "equilibrium check can compare a pressure load by magnitude only "
            "(its direction comes from the CAD face normal and is not "
            "reliable), so it cannot be combined with a signed body force. "
            "Use a force load instead of the pressure, or remove GRAVITY."
        ))
    return found


CENTRIFUGAL_COMBINATION_BRANCHES = (
    "centrifugal_with_prescribed_displacement", "centrifugal_with_nlgeom", "centrifugal_with_plasticity",
    "centrifugal_with_pressure_load", "centrifugal_with_symmetry_plane")
"""G7.1.2.b: every branch _centrifugal_combination_problems can give (a static run with a centrifugal
load), in the order it gives them; each is one pre-solve id (solving.presolve_checks)."""


def _centrifugal_combination_problems(options: AnalysisOptions, loads: Any, symmetry_plane: Any,
                                      constraints: Any) -> list[tuple[str, str]]:
    """G7.1.2.b: a CENTRIFUGAL load on a static run is validated with supports, forces and GRAVITY only.
    (branch, message) for each other combination, every one that applies, in the order of
    CENTRIFUGAL_COMBINATION_BRANCHES, each in its own words (one id each, never one shared message).
    Never raises: an entry that is not a dictionary is not read here (other rules say what it is)."""
    found: list[tuple[str, str]] = []
    valued = displacement_options.valued_entries(constraints)
    if valued:
        targets = _names(valued)
        found.append((
            "centrifugal_with_prescribed_displacement",
            f"A prescribed displacement (the constraint \"value\" on {targets or 'a constraint'}) is not "
            f"validated together with a centrifugal load in this version: a prescribed displacement has "
            f"been checked only on a run driven by the displacement alone, so the run is refused rather "
            f"than risk a wrong answer. Remove the \"value\" (a constraint without a value is a "
            f"support), or remove the centrifugal load."))
    if getattr(options, "nlgeom", False):
        found.append((
            "centrifugal_with_nlgeom",
            "A centrifugal load is not validated with large deflection (nlgeom) in this version: under "
            "large deflection the spinning load follows the deforming part (spin softening and load "
            "stiffness), and no such run has been checked, so the run is refused rather than risk a "
            "wrong answer. Turn large deflection off, or remove the centrifugal load."))
    if getattr(options, "plasticity", False):
        found.append((
            "centrifugal_with_plasticity",
            "A centrifugal load is not validated with plasticity in this version: no spinning part that "
            "yields has been checked, so the run is refused rather than risk a wrong answer. Use a "
            "material without a plasticity curve with plasticity off, or remove the centrifugal load."))
    entries = loads if isinstance(loads, (list, tuple)) else ()
    if any(isinstance(e, dict) and str(e.get("type", "force")).lower() == "pressure" for e in entries):
        found.append((
            "centrifugal_with_pressure_load",
            "A centrifugal load together with a pressure load is not supported yet: the equilibrium "
            "check can compare a pressure load by magnitude only (its direction comes from the CAD "
            "face normal and is not reliable), so it cannot be balanced against the spinning body "
            "load. Use a force load instead of the pressure, or remove the centrifugal load."))
    if symmetry_plane:
        found.append((
            "centrifugal_with_symmetry_plane",
            f"SYMMETRY_PLANE {symmetry_plane!r} is not validated with a centrifugal load in this "
            f"version: the spinning load is symmetric about a plane only when the plane contains the "
            f"rotation axis or is normal to it, nothing checks that yet, and no half model with a "
            f"centrifugal load has been checked, so the run is refused. Remove the symmetry plane and "
            f"model the whole part, or remove the centrifugal load."))
    return found


def centrifugal_validation_problem(validation: Any) -> tuple[str, str] | None:
    """G7.1.2.b: THE rule of a validation block on a run with a centrifugal load, as (branch, message),
    or None when `validation` (the raw VALIDATION / "validation") is None. Every case is refused, the
    gravity cases too: no validation case of this version judges a spinning body (each closed form
    knows nothing of the centrifugal load). Used by solving.presolve_checks (id
    CENTRIFUGAL_WITH_VALIDATION_CASE) and tagging.setup_config, so both give the same text; the caller
    applies it only on a run that holds the load and is neither modal nor buckling (there
    modal_with_centrifugal and buckling_with_centrifugal refuse the load in their own words)."""
    if validation is None:
        return None
    case = validation.get("case") if isinstance(validation, dict) else None
    named = f"Validation case {case!r}" if case is not None else "The validation block"
    return ("centrifugal_with_validation_case",
            f"{named} cannot be used on a run with a centrifugal load: no validation case of this "
            f"version judges a spinning body (its closed form knows nothing of the centrifugal load), so "
            f"its verdict would be meaningless and the run is refused. Remove the validation block, or "
            f"remove the centrifugal load.")


def _eccentric_force_pressure_problems(loads: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """G2.13.2.a: an eccentric (offset) force load together with a pressure load is refused. The
    moment check cannot compute the moment of a pressure load (its resultant depends on the CAD
    face orientation), so such a run could not be judged for moment balance."""
    has_pressure = False
    eccentric = False
    for entry in loads:
        kind = str(entry.get("type", "force")).lower()
        if kind == "pressure":
            has_pressure = True
            continue
        offset = entry.get("offset")
        if not offset:
            continue
        try:
            if any(float(v) != 0.0 for v in offset):
                eccentric = True
        except (TypeError, ValueError):
            # Not decided here: the legacy branches below (pinned by test_presolve_checks) and the
            # equilibrium check (a PipelineError, equilibrium._is_eccentric) own a malformed offset.
            continue
    if has_pressure and eccentric:
        return [(
            "eccentric_force_with_pressure_load",
            "An offset (eccentric) force load together with a pressure load is not supported "
            "yet: the moment check cannot compute the moment of a pressure load, so the run "
            "could not be judged for moment balance and is refused rather than risk a wrong "
            "answer. Remove the offset, or use a force load instead of the pressure."
        )]
    return []


def _refuse_gravity_combinations(options: AnalysisOptions,
                                 loads: list[dict[str, Any]]) -> None:
    """L1.2: GRAVITY (a body load) is validated for linear-static, elastic
    runs with force loads only. Refused loudly, never silently wrong."""
    found = _gravity_combination_problems(options, loads)
    if found:
        raise PipelineError(found[0][1])


def unsupported_problems(options: AnalysisOptions, loads: list[dict[str, Any]],
                         symmetry_plane: str | None, gravity: Any = None,
                         constraints: Any = None, *,
                         centrifugal_present: bool = False) -> list[tuple[str, str]]:
    """The rules of refuse_unsupported in (branch, message) form, ALL that apply, in the order the
    legacy code raised them (the first entry is the one refuse_unsupported raises). The displacement
    combination sentences stay ONE entry, joined with " " as before (one legacy message).
    G7.1.2.b: centrifugal_present (the run's CENTRIFUGAL is not None; default False, every caller
    that does not pass it is unchanged) adds the branches of _centrifugal_combination_problems right
    after the gravity ones, each in its own words."""
    found: list[tuple[str, str]] = []
    displacement_problems = displacement_options.combination_problems(
        constraints, options, loads, symmetry_plane, gravity)
    if displacement_problems:
        found.append(("displacement_combination", " ".join(displacement_problems)))
    # Each later branch runs behind its own guard (O3.1 round 3, F9/F9b): the legacy code raised
    # the FIRST problem and never evaluated the branches after it, so malformed input that only a
    # later branch trips over (for example a non-numeric load "offset") must not replace a problem
    # already found. A crash with nothing found yet propagates exactly as in the legacy code.
    if gravity is not None:
        try:
            found.extend(_gravity_combination_problems(options, loads))
        except Exception:
            if not found:
                raise
            return found
    if centrifugal_present:
        # never raises (it reads dictionaries only); the guard keeps the rule of the branches above
        try:
            found.extend(_centrifugal_combination_problems(options, loads, symmetry_plane, constraints))
        except Exception:
            if not found:
                raise
            return found
    try:
        found.extend(_eccentric_force_pressure_problems(loads))
    except Exception:
        if not found:
            raise
        return found
    if not (options.nlgeom or options.plasticity):
        return found
    try:
        problems = _unsupported_combinations(loads, symmetry_plane)
    except Exception:
        if not found:
            raise
        return found
    if not problems:
        return found
    if options.nlgeom:
        found.append((
            "nlgeom_unsupported_features",
            "Large-deflection analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for geometric nonlinearity, so "
            "the run is refused rather than risk a wrong answer. Remove them, "
            "or turn large deflection off."
        ))
    else:
        found.append((
            "plasticity_unsupported_features",
            "Plasticity analysis does not yet support: "
            + "; ".join(problems)
            + ". These have not been validated for plasticity, so the run is "
            "refused rather than risk a wrong answer. Remove them, or choose a "
            "material without a plasticity curve."
        ))
    return found


CASE_ANALYSIS_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "cantilever_large_deflection": ("nlgeom",),
    "bar_bilinear_plastic": ("plasticity",),
    "bar_plastic_finite_strain": ("plasticity", "nlgeom"),
    "cantilever_plastic_increment": ("plasticity",),
}
"""The VALIDATION cases that are only meaningful with an ANALYSIS setting on, and which settings.
These are exactly the requirements run.py has always enforced, after the solve (its inline raises
in the validation stage, now defence only). A case not listed here has no requirement: in particular
bar_bilinear_plastic with nlgeom on is NOT refused here (its validator reports INCONCLUSIVE), and
cantilever_large_deflection needs nlgeom only (plasticity on or off is accepted)."""

_SETTING_WORDS = {
    "nlgeom": "large deflection",
    "plasticity": "plasticity",
}


def case_analysis_problem(case: Any, options: AnalysisOptions) -> str | None:
    """The ONE rule and text of "this validation case needs <ANALYSIS setting>". Returns the refusal
    message, or None when the case has no requirement or every required setting is on in `options`.
    Used by solving.presolve_checks (id VALIDATION_CASE_NEEDS_ANALYSIS) and tagging.setup_config
    (validate_config), so both entry points give the same text. `case` is lower-cased here; an
    absent ANALYSIS is the caller's AnalysisOptions() (every setting off = missing)."""
    name = str(case).lower()
    needs = CASE_ANALYSIS_REQUIREMENTS.get(name)
    if needs is None or all(getattr(options, key) for key in needs):
        return None
    words = " and ".join(_SETTING_WORDS[k] for k in needs)
    switched = f"BOTH {words} switched on" if len(needs) > 1 else f"{words} switched on"
    python_form = "{" + ", ".join(f'"{k}": True' for k in needs) + "}"
    json_form = "{" + ", ".join(f'"{k}": true' for k in needs) + "}"
    curve = ("with a material that has a plasticity curve, " if "plasticity" in needs else "")
    return (
        f"Validation case '{name}' is only meaningful with {switched}. Add ANALYSIS = "
        f"{python_form} to this run's configuration (run_config.py), or \"analysis\": "
        f"{json_form} to a headless JSON configuration, {curve}or choose a different "
        f"validation case."
    )


def refuse_unsupported(options: AnalysisOptions, loads: list[dict[str, Any]],
                       symmetry_plane: str | None, gravity: Any = None,
                       constraints: Any = None, *, centrifugal_present: bool = False) -> None:
    """Version 1 scope limits: validated or refused, never silently wrong.

    Large deflection and plasticity are each validated on their own, narrow
    scope only. D12 (2026-10-05) lifts the refusal of their COMBINATION: N1/N2
    measured, on CalculiX 2.23, that nlgeom + plasticity converges cleanly on
    the finite-strain bar (uniform strain up to e=0.20, identities within
    1.4e-5 to 5e-6) and on the plasticity_cantilever (0 cutbacks); see
    validate_bar_plastic_finite_strain for the gated comparison and D12.3 for
    why the two EXISTING plastic validators (whose own reference is
    linear-geometry) return INCONCLUSIVE, never PASS/FAIL, under nlgeom.
    Each of nlgeom and plasticity, alone or combined, with an offset force, a
    pressure load or a symmetry plane remains refused (D12.4): none of those
    three has been checked at all, under either flag.

    gravity: the parsed GRAVITY (solving.gravity_options.GravityOptions) or
    None (default: every existing 3-argument caller is unchanged). When given,
    gravity with nlgeom, with plasticity, or with a pressure load is refused.

    constraints: the CONSTRAINTS list or None (default: every existing caller is
    unchanged). When an entry carries a "value" (a prescribed displacement, L2.2) the run
    is refused with nlgeom, plasticity, GRAVITY, any load or a symmetry plane, each with
    its own message.

    centrifugal_present (G7.1.2.b, keyword only): True when the run holds a CENTRIFUGAL
    load; then a prescribed displacement, nlgeom, plasticity, a pressure load and a symmetry
    plane are each refused with the centrifugal load in its own words. Default False: every
    caller that does not pass it is unchanged (the solver-input builder, copy-run and the
    guided setup pass it in their own leaves).

    The rules and their text are in unsupported_problems; this raises the first one.
    """
    found = unsupported_problems(options, loads, symmetry_plane, gravity, constraints,
                                 centrifugal_present=centrifugal_present)
    if found:
        raise PipelineError(found[0][1])


def material_analysis_problem(options: AnalysisOptions, material_name: str,
                              material_is_plastic: bool) -> tuple[str, str] | None:
    """The rules of check_material_matches_analysis in (branch, message) form (the presolve check
    list builds its ids from the branch); None when the material and the ANALYSIS fit."""
    if material_is_plastic and not options.plasticity:
        return ("plastic_material_elastic_analysis",
                f"Material '{material_name}' has a plasticity curve, but this run's "
                f"ANALYSIS does not switch plasticity on. Solving it would treat the "
                f"material as purely elastic and report stresses beyond yield as if "
                f"they were valid, so the run is refused. Add \"plasticity\": True to "
                f"ANALYSIS, or choose a material without a plasticity curve.")
    if options.plasticity and not material_is_plastic:
        return ("plasticity_without_curve",
                f"ANALYSIS switches plasticity on, but material '{material_name}' has "
                f"no plasticity curve, so there is nothing to apply. Choose a material "
                f"with a plasticity curve, or remove \"plasticity\" from ANALYSIS.")
    return None


def check_material_matches_analysis(options: AnalysisOptions, material_name: str,
                                    material_is_plastic: bool) -> None:
    """A material with a plasticity curve must never be solved as if elastic,
    and plasticity must never be switched on for a material that has no curve."""
    problem = material_analysis_problem(options, material_name, material_is_plastic)
    if problem is not None:
        raise PipelineError(problem[1])
