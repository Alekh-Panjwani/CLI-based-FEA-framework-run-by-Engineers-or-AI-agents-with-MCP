"""
Guided run configuration builder.

Tagging names the faces and edges of a part. It says nothing about what they
are FOR - which is clamped, which carries load, how much. That meaning lives in
a run configuration, and until now writing one meant editing Python by hand.

This asks instead. It reads the tags already recorded, asks what each one does,
asks for the material and mesh density, shows a summary, and writes the file.

The output is still an ordinary run_config.py, readable and editable and under
version control. Answering questions is an easier way to produce one than
typing it, but it is not a different kind of thing - which matters, because a
run has to stay reproducible from its configuration alone.
"""

import os
import re
from pathlib import Path
from typing import Any

from core import pipeline_config as cfg, run_layout, run_lock
from core import load_curves
from core.config_loader import load_config_module
from core import prompts
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from core.names import ask_valid_name, check_directory_name
from solving import analysis_options, displacement_options, history_options
from solving.gravity_options import (
    NO_LOADS_TEXT, gravity_validation_refusal, has_any_load, parse_gravity)
from tagging import fingerprint
from tagging import run_record

log = get_logger(__name__)

AXES = {1: ("x", 0), 2: ("y", 1), 3: ("z", 2)}

AXES_NOT_IN = {"YZ": "x", "XZ": "y", "XY": "z"}
"""The one coordinate NOT spanned by a named symmetry plane - the axis that
flips sign when mirroring across it, and the one held at 0 on the plane
itself. Matches postprocessing.symmetry.PLANES."""

ANALYSIS_TYPE_QUESTION = "Analysis type"
"""G5.1.3.a: the question a NEW run is asked right after its name (static, the default, or modal)."""

MODAL_ROLES = ("fixed", "symmetry", "none")
"""G5.1.3.a: the roles a tag is offered on a modal run, in this order: the two whose entry is a
constraint without a "value" (a support: _entity_role_from_state), and none. A modal run takes no
load and no prescribed displacement (solving.analysis_options.modal_problems)."""

MODAL_MODES_OFFERED = 10
"""G5.1.3.a: the number of modes the guided set-up shows and Enter takes (the figure of the leaf's
contract). It is the menu's offer only: run_config.py always holds the number, and the configuration
itself has no default (analysis_options: 'modes' is never defaulted)."""

MODAL_MATERIAL_BRANCHES = ("modal_material_no_density", "modal_material_plastic")
"""G5.1.3.a: the branches of analysis_options.modal_problems that decide which materials the
material question of a modal run lists (modal_materials)."""

MODAL_SUPPORT_RULE = ("A modal run needs at least one face or edge that is fully fixed or held "
                      "in one direction.")
"""G5.1.3.a (E-4 of the Owner's Eye): printed above the tag questions of a modal set-up. "face or
edge": a support on a tagged edge counts too (modal_problems counts every constraint without a
value)."""

MODAL_MATERIAL_NOTE = ("A modal run needs the material's elastic constants and density; materials",
                       "without a density, or with a plasticity curve, are not listed.")
"""G5.1.3.a (E-1): the two lines above the material list of a modal set-up."""

MODAL_SYMMETRY_NOTE = ("Note: with a symmetry plane, the run finds only the modes that are",
                       "symmetric about it. Modes that are not symmetric are left out.")
"""G5.1.3.a (E-3): printed when "Held in one direction only" is chosen on a modal run."""

MODAL_RANGE_NOTE = ("Optional: search only between two frequencies, in Hz. The run finds up to the",
                    "number of modes above, inside this range; it may find fewer. Press Enter to",
                    "search without a range.")
"""G5.1.3.a (E-2): the lines above the frequency-range questions of a modal set-up."""

MODAL_RANGE_NOTE_KEEP = (MODAL_RANGE_NOTE[0], MODAL_RANGE_NOTE[1],
                         "keep the current range, or type none to search without a range.")
"""G5.1.3.c (CRITIC_PLAN C-2): the same lines when the run already has a range (an edit, or a range
answered before stepping back): Enter keeps it, none removes it."""

# ------------------------------------------------------------------ buckling (G5.2.3.a)
# The words below are those fixed before the build (AGENTS/runs/designer-20261227-1217/G5.2.3.a/
# PLAN_AMENDMENT_A.md A1, A2, A5 to A7, PLAN_R2.md R-1 to R-6); every refusal is a rule of
# solving.analysis_options, the rules `fea setup --config` applies.

BUCKLING_TYPE_LABEL = ("buckling  -  supports and loads: the load at which the part buckles "
                       "(critical load) and its buckled shapes")
"""G5.2.3.a (A1): the third answer of ANALYSIS_TYPE_QUESTION."""

BUCKLING_ROLES = ("fixed", "symmetry", "force", "pressure", "none")
"""G5.2.3.a (K-b): the roles a tag is offered on a buckling run, in the static order (so the numbers
1 to 5 of a face keep their static meaning): the two supports, a force and a pressure (a face only:
`fea setup --config` refuses a load on an edge, so an edge is offered 1 to 3, the supports and
none) and none. Never a prescribed displacement (buckling_problems refuses it); no gravity,
symmetry-plane, large-deflection, plasticity or strain question is asked."""

BUCKLING_SUPPORT_LABEL = "Held in one direction only - a support, not a symmetry plane"
"""G5.2.3.a (A2): role 2 on a buckling run (buckling_problems refuses a symmetry plane)."""

BUCKLING_NONE_LABEL = "Nothing - not used in this run"
"""G5.2.3.a (A2, E-9): role 5 on a buckling run (ask_choice adds " (default)")."""

BUCKLING_SYMMETRY_NOTE = (
    "Note: use this for a real support only. A buckled shape that is not symmetric",
    "about this face can have the lowest critical load, and it would be missed.")
"""G5.2.3.a (A2): printed when role 2 is chosen on a buckling run (A2's words, on two lines)."""

BUCKLING_RULE = (
    "A buckling run needs at least one face or edge that is fully fixed or held in one direction, "
    "and at least one force or pressure.",
    "Every force and pressure is multiplied by the same buckling factor: critical load = factor x "
    "applied load. Give each load at its working size.")
"""G5.2.3.a (A5): the two lines under "N tagged entities ..." of a buckling set-up."""

BUCKLING_NO_LOAD_LINE = "No tag carries a force or a pressure; a buckling run needs at least one."
BUCKLING_NO_SUPPORT_LINE = ("No tag is fully fixed or held in one direction; a buckling run needs "
                            "at least one support.")
"""G5.2.3.a (A4 words, R-2 b): printed right after the last role question when buckling_problems
finds buckling_without_load / buckling_without_support; the roles are then asked again in place."""

BUCKLING_REASK_BRANCHES = ("buckling_without_load", "buckling_without_support")
"""G5.2.3.a (R-2 b): the branches of buckling_problems that ask the roles again; any other branch
found after the roles is a fault of the questions: refused, nothing written."""

BUCKLING_MATERIAL_BRANCHES = ("buckling_material_plastic",)
"""G5.2.3.a (R-5): the branch of buckling_problems that decides which materials the material
question of a buckling run lists (buckling_materials). A buckling run needs no density."""

BUCKLING_MATERIAL_NOTE = ("A buckling run needs the material's elastic constants; materials with a",
                          "plasticity curve are not listed.")
"""G5.2.3.a (A7): the lines above the material list of a buckling set-up (A7's words, two lines)."""

BUCKLING_FACTORS_OFFERED = 5
"""G5.2.3.a (K-e, A6): the number of buckling factors the guided set-up shows and Enter takes.
PROVISIONAL, a menu offer with no measured basis: CalculiX can list negative factors among the
lowest, so asking a few makes it likely that a positive one is found (INFERRED; the cost grows
little, INFERRED). The configuration itself has no default ('modes' is never defaulted)."""

BUCKLING_FACTORS_NOTE = (
    "The run finds the lowest factors; a negative one means the part buckles only",
    "under the reversed loads, so ask for a few.")
"""G5.2.3.a (A6): the sentence above the factor-count question (A6's words, two lines)."""

BUCKLING_FACTORS_QUESTION = (f"Number of buckling factors to find, 1 to "
                             f"{analysis_options.MODES_LIMIT}")
"""G5.2.3.a (A6): the factor-count prompt; ask_number adds " [5] >"."""

BUCKLING_ZERO_LOAD = "A buckling load must not be 0: each buckling factor multiplies it."
BUCKLING_NOT_FINITE = "That is not a finite number."
"""G5.2.3.a (R-2 a): the in-place refusals of the force size and the pressure on a buckling run
(buckling_problems counts a force or a pressure only when it is finite and not 0)."""

# ------------------------------------------------------------- buckling edit (G5.2.3.a2)
EDIT_WOULD_LOSE = ("Edit values would lose part of it, so nothing was changed. Edit run_config.py "
                   "by hand. Nothing was written.")
"""The end of the guided edit's refusal of a run that holds something its questions cannot keep
(a static run's prescribed displacement they cannot express; G5.2.3.a2: the shapes of a buckling
run they would rewrite). The run itself may be valid: only the edit is refused."""

BUCKLING_EDIT_FIX_FIRST = "Edit run_config.py by hand, then edit again. Nothing was written."
"""G5.2.3.a2 (E3): the end of the refusal of a buckling run that breaks a rule no question of the
guided edit can change (BUCKLING_EDIT_FIXED_BRANCHES, BUCKLING_CASE_FIXED_BRANCHES)."""

BUCKLING_EDIT_FIXED_BRANCHES = ("buckling_with_prescribed_displacement", "buckling_with_gravity",
                                "buckling_with_symmetry_plane", "buckling_with_validation",
                                "buckling_with_offset_force")
"""G5.2.3.a2 (E3; the Owner's Eye E-3): the branches of analysis_options.buckling_problems that no
question of the guided edit can change (no displacement, gravity, symmetry-plane, validation or
offset question is asked on a buckling run). An edited buckling run that meets one is refused
before the first question, in the rule's own words, nothing written."""

BUCKLING_CASE_FACTOR_BRANCHES = ("buckling_case_few_factors", "buckling_case_many_factors")
"""G5.2.3.a2 (A2): the branches of analysis_options.buckling_case_problems checked in place at the
factor-count question of an edit whose VALIDATION names the case; every other branch but
BUCKLING_CASE_FIXED_BRANCHES is checked right after the last role question."""

BUCKLING_CASE_FIXED_BRANCHES = ("buckling_case_on_static_run", "buckling_case_keys")
"""G5.2.3.a2: the branches of buckling_case_problems no question can change (a key beside "case"
in the block; the first cannot occur on a buckling run): refused before the first question."""

BUCKLING_CASE_LINE = (
    f"This run carries the known-answer check {analysis_options.BUCKLING_CASE}: one end face",
    f"fully fixed, one force of {analysis_options.BUCKLING_CASE_FORCE_N:g} N pressing the other "
    f"end face along the beam,",
    f"{analysis_options.BUCKLING_CASE_MIN_FACTORS} to {analysis_options.BUCKLING_CASE_MAX_FACTORS} "
    f"factors.")
"""G5.2.3.a2 (the Owner's Eye E-6): printed under the rule lines of the edit of a buckling run whose
VALIDATION names the case (the words of the case's entry in setup_config.available_cases_text)."""

# ------------------------------------------------------------- load history (G8.2.3.a)
# The words below are those fixed before the build (AGENTS/runs/designer-20261228-0017/G8.2.3.a/
# PLAN.md M-1 to M-4 and Amendment A1 to A6, EYE.md). Every refusal is the curve module's own
# sentence (core.load_curves) or a rule of solving.history_options, the rules `fea setup --config`
# applies; the one check of the menu's own is that a CSV path is a full path (PLAN M-3: the menu's
# child runs in fea_pipeline/, so a relative path would be read from there).

HISTORY_TYPE = "static_history"
"""G8.2.3.a: the key of the fourth answer of ANALYSIS_TYPE_QUESTION. A menu key only: the run is a
linear static run that holds CURVES and HISTORY (solving.history_options); no ANALYSIS type word is
written for it."""

HISTORY_TYPE_LABEL = ("load history  -  a static run whose loads change over time (set up and "
                      "checked now; solving it is not built in this version yet)")
"""G8.2.3.a (A1): the fourth answer of ANALYSIS_TYPE_QUESTION. It does not start with "s": ask_choice
takes a typed prefix of a label, and the answers "s" and "static" must keep picking static (the
existing answer lists, tests/test_new_run_type_g513a.py)."""

HISTORY_SUMMARY_WORDS = "static with a load history"
"""G8.2.3.a (E-10): the analysis line of the summary of a run with a load history."""

HISTORY_NOT_SOLVED = "This version sets up and checks a load history; fea run does not solve it yet."
"""G8.2.3.a (A1, the Owner's Eye E-1): the last line of the summary and of the closing lines."""

HISTORY_TIME_NOTE = ("Times have no fixed unit: use one unit (for example seconds) for the duration",
                     "and every curve time; a frequency is in cycles per that unit.")
HISTORY_DURATION_QUESTION = "Duration of the load history (in the history's time unit)"
HISTORY_COUNT_QUESTION = (f"Number of evenly spaced output times, 1 to {load_curves.MAX_OUTPUT_TIMES} "
                          f"(the curves' corners and peaks are added)")
HISTORY_FACTOR_LINE = ("A curve gives a FACTOR with no unit: the load you entered is multiplied by it "
                       "at each time (1 = the full load).")
HISTORY_HELD = "Held at full value (no curve)"
HISTORY_NEW = "A new curve"
HISTORY_NO_CURVE_LINE = "A load history needs at least one load on a curve."
HISTORY_CHOOSE_AGAIN = "Not written yet: choose again."
HISTORY_CURVE_AGAIN = "Change that curve's times, or the number of output times."
HISTORY_RESPONSE_QUESTION = "Place where the response is read"
HISTORY_RESPONSE_NOTE = ("Optional: a tag of this run where the response is to be read against time.",
                         "This version stores the response place and checks it; reading the response "
                         "over time comes later.")
HISTORY_MATERIAL_NOTE = ("A load history needs an elastic material; materials with a plasticity",
                         "curve are not listed.")
HISTORY_TIMES_LINE = "Times are in the history's time unit; factors have no unit."
HISTORY_CSV_QUESTION = "Full path of the CSV file (you may drag the file into this window)"
HISTORY_CSV_NOTE = ("The file holds one time,factor pair per line (a first line of two words is a "
                    "header);", "it is read once, now, and its points are stored in run_config.py.")
HISTORY_CSV_FULL_PATH = "Give the full path of the file."
HISTORY_POINTS_NOTE = (
    'Type the points of the table, one "t, f" pair per answer: a time in the history\'s time unit',
    "and its factor. Before the first point the first factor holds; after the last point, the last.",
    "An empty answer ends the table.")
HISTORY_POINTS_KEEP = ("A point shown in brackets is the earlier one: Enter keeps it, and the word "
                       "end ends the table there.")
HISTORY_POINT_WORDS = "Type a time and a factor, as 0.5, 1."

HISTORY_SHAPES = (
    ("points", "table", "table, typed as points  -  straight lines between the points you type"),
    ("csv", "table", "table from a CSV file  -  the points of a file, read once now"),
    ("ramp", "ramp", "ramp  -  rises from 0 to its end factor (straight or S-shaped), then holds it"),
    ("step", "step", "step  -  0, then its factor from one time on"),
    ("sine", "sine", "sine  -  swings about a mean factor from its start time on"),
    ("half_sine", "half_sine", "half-sine pulse  -  one smooth hump, 0 before and after"),
    ("rectangular", "rectangular", "rectangular pulse  -  its factor for a set time, 0 before and after"),
    ("triangular", "triangular", "triangular pulse  -  straight up to its peak and back to 0"),
)
"""G8.2.3.a (M-2, E-8): the shape question of a new curve: (menu key, core.load_curves shape, words).
A table is typed as points or read from a CSV file."""

HISTORY_SHAPE_WORDS = {"table": "table", "ramp": "ramp", "step": "step", "sine": "sine",
                       "half_sine": "half-sine pulse", "rectangular": "rectangular pulse",
                       "triangular": "triangular pulse"}
"""G8.2.3.a (E-7): a shape as the curve questions and the summary name it."""

HISTORY_PARAMETERS = {
    "ramp": (("start", "start (the time the ramp leaves 0)"),
             ("end", "end (the time the ramp reaches its end factor)"),
             ("value", "value (the factor at the end of the ramp)"),
             ("smooth", "smooth (the shape between start and end)")),
    "step": (("at", "at (the time of the step)"),
             ("value", "value (the factor from that time on)")),
    "sine": (("amplitude", "amplitude (the factor the sine swings by)"),
             ("frequency", "frequency (cycles per time unit)"),
             ("start", "start (the time the sine begins; the mean factor holds before it)"),
             ("mean", "mean (the factor the sine swings about)")),
    "half_sine": (("start", "start (the time the pulse begins)"),
                  ("duration", "duration (the length of the pulse, in time)"),
                  ("value", "value (the factor at the peak)")),
    "rectangular": (("start", "start (the time the pulse begins)"),
                    ("duration", "duration (the length of the pulse, in time)"),
                    ("value", "value (the factor during the pulse)")),
    "triangular": (("start", "start (the time the pulse begins)"),
                   ("duration", "duration (the length of the pulse, in time)"),
                   ("value", "value (the factor at the peak)"),
                   ("peak_at", "peak_at (where the peak is, as a fraction of the pulse length, "
                               "between 0 and 1)")),
}
"""G8.2.3.a (A2): the parameters of each shape but the table, in the order of core.load_curves (so
a curve is written with its keys in that order), each named as the module names it, with its
meaning."""

HISTORY_REQUIRED = {"ramp": ("end",), "sine": ("frequency",), "half_sine": ("duration",),
                    "rectangular": ("duration",), "triangular": ("duration",), "step": ()}
"""G8.2.3.a: the parameters core.load_curves gives no default (asked with no default). The defaults
of the others are read from the module itself (history_defaults), never copied."""

# ------------------------------------------------------- load-history edit (G8.2.3.b1)
# The words below are those fixed before the build (AGENTS/runs/designer-20261228-1534/G8.2.3.b1/
# PLAN.md E1-E7 and Amendment A1-A9, EYE.md E-1 to E-10).

HISTORY_EDIT_LINE = ("This run has a load history: after the material come its duration, output "
                     "times, each load's curve and the response place.")
"""G8.2.3.b1 (A7, the Owner's Eye E-6): printed under "Current values are shown as defaults" on the
edit of a run with a load history."""

HISTORY_EDIT_CONSTANT = "For constant loads, set up a new run (analysis type 1)."
"""G8.2.3.b1 (A7, E-7): printed after HISTORY_NO_CURVE_LINE on an edit."""

HISTORY_EDIT_ASKED_BRANCHES = ("duration_invalid", "output_count_invalid", "output_times_refused",
                               "curve_refused", "unused_curve", "unknown_curve",
                               "history_without_curve")
"""G8.2.3.b1 (A5): the branches of history_options.history_problems, found in an edited run's own
file, that the questions of the edit ask again (the duration, the output times, a curve's shape
and parameters, the curve of each load; a curve no load names is removed, A1). Every other branch
refuses the edit before the first question, in one line, nothing written."""

_CSV_LINE = re.compile(r"# curve ([A-Za-z0-9_-]+): points read at setup from (.*) "
                       r"\(sha256 ([0-9a-f]+)\)")


def csv_comment_line(name: str, path: str, digest: str) -> str:
    """G8.2.2.b: the comment line above CURVES of a curve whose points were read from a CSV file
    (history_block_lines; G8.2.3.b1: the edit writes it for a CSV file read again)."""
    shown = path if path.isprintable() else ascii(path)
    return f"# curve {name}: points read at setup from {shown} (sha256 {digest})"


def _curve_shown(spec: Any) -> bool:
    """G8.2.3.b1 (A5): True when the questions can show a CURVES entry as their default answers:
    a table of [time, factor] points, or a shape of HISTORY_PARAMETERS with no key but its own
    parameters (numbers; smooth true or false). Its values are judged by the rules, not here."""
    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    if not isinstance(spec, dict):
        return False
    shape = spec.get("shape")
    if shape == "table":
        points = spec.get("points")
        return (set(spec) == {"shape", "points"} and isinstance(points, (list, tuple))
                and all(isinstance(point, (list, tuple)) and len(point) == 2
                        and all(number(value) for value in point) for point in points))
    if shape not in HISTORY_PARAMETERS:
        return False
    names = {name for name, _ in HISTORY_PARAMETERS[shape]}
    return set(spec) - {"shape"} <= names and all(
        isinstance(value, bool) if key == "smooth" else number(value)
        for key, value in spec.items() if key != "shape")


def _history_edit_problem(config: Any, tag_names: list[str] | None) -> str | None:
    """
    G8.2.3.b1 (A5): the check, made before the first question of the guided edit of a run that
    holds CURVES or HISTORY, of what its questions cannot change: every problem of
    history_options.history_problems on the run's own file whose branch is not one of
    HISTORY_EDIT_ASKED_BRANCHES (a validation block, plasticity on, nlgeom, a symmetry plane, a
    modal or buckling type, a csv key, an unknown or missing HISTORY key, a curve on a support, a
    response place that is not a tag, ...), a type word other than "static", a run that holds
    HISTORY but no CURVES (the edit never adds the block), and a curve the questions cannot show
    (_curve_shown). None when there is none, else the messages in one text.
    """
    from tagging import config_patch
    curves = getattr(config, "CURVES", None)
    history = getattr(config, "HISTORY", None)
    analysis = getattr(config, "ANALYSIS", None)
    found = history_options.history_problems(
        curves=curves, history=history, loads=getattr(config, "LOADS", None),
        constraints=getattr(config, "CONSTRAINTS", None), gravity=getattr(config, "GRAVITY", None),
        analysis=analysis, validation=getattr(config, "VALIDATION", None),
        symmetry_plane=getattr(config, "SYMMETRY_PLANE", None), tag_names=tag_names)
    messages = [message for branch, message in found if branch not in HISTORY_EDIT_ASKED_BRANCHES]
    if not (analysis_options.is_modal(analysis) or analysis_options.is_buckling(analysis)):
        refusal = config_patch.analysis_type_refusal(analysis)
        if refusal:
            messages.append(refusal)
    if curves is None and isinstance(history, dict):
        messages.append("The run holds HISTORY but no CURVES; the questions change the curves of a "
                        "load history, they never add the CURVES block.")
    for name, spec in (curves.items() if isinstance(curves, dict) else ()):
        if history_options.is_curve_name(name) and not _curve_shown(spec):
            messages.append(f"curve {name!r} holds {spec!r}, which the questions cannot show (a "
                            f"shape of core/load_curves.py with only its own parameters, or a "
                            f"table of [time, factor] points).")
    return " ".join(messages) or None


def history_defaults(shape: str) -> dict:
    """G8.2.3.a: the defaults core.load_curves fills in for the parameters of `shape` (not a table)
    that have one: the parameters of a curve built from its required parameters alone (each set to
    1.0, a value every shape accepts), the required ones left out."""
    probe = {name: 1.0 for name in HISTORY_REQUIRED[shape]}
    built = load_curves.curve_from_spec({"shape": shape, **probe})
    return {name: value for name, value in built.parameters.items() if name not in probe}


def history_materials() -> tuple[list[str], list[str]]:
    """G8.2.3.a: the library materials a load history can take, in library order: those without a
    plasticity curve (a plastic material is always solved as plastic, and history_options refuses
    plasticity with a load history: with_plasticity). Returns (accepted, unreadable) as
    modal_materials does."""
    accepted: list[str] = []
    unreadable: list[str] = []
    for name in material_loader.available_materials():
        try:
            is_plastic = material_loader.has_plasticity(material_loader.load_material(name))
        except PipelineError as exc:
            unreadable.append(str(exc))
            continue
        if not is_plastic:
            accepted.append(name)
    return accepted, unreadable


# WINDOWS-UNTESTED [W-G823A-1]: a backslash is read as a shell escape only where os.sep is "/" (a path dragged into the macOS or Linux terminal arrives as /a\ b/c.csv); on Windows a backslash is the path separator and is kept, and only surrounding quotes are removed | RISK: LOW | VERIFY: on Windows drag a CSV file whose folder name holds a space into the terminal at "Full path of the CSV file" (cmd and PowerShell): the points of that file must be read
def csv_path_from_answer(answer: str) -> str:
    """G8.2.3.a (A5): a path pasted or dragged into a terminal, as the file system names it: one pair
    of surrounding quotes (' or ") removed; otherwise, where os.sep is "/", each backslash-escaped
    character unescaped ("\\ " is a space); then a leading "~" expanded. Nothing is checked here."""
    text = answer.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    elif os.sep == "/":
        text = re.sub(r"\\(.)", r"\1", text)
    return os.path.expanduser(text)


def parse_point(answer: str) -> list[float] | None:
    """G8.2.3.a: a typed table point "t, f" (a comma or spaces between the two numbers) as [t, f],
    or None when the answer is not two numbers. A number that is not finite is returned as it is
    (core.load_curves refuses it in its own words)."""
    parts = [part for part in re.split(r"[,\s]+", answer.strip()) if part]
    if len(parts) != 2:
        return None
    try:
        return [float(parts[0]), float(parts[1])]
    except ValueError:
        return None

# ------------------------------------------------- buckling known-answer offer (G5.2.3.c)
_CASE_BEAM = (f"{analysis_options.BUCKLING_CASE_LENGTH_MM:g} x "
              f"{analysis_options.BUCKLING_CASE_SECTION_SIDE_MM:g} x "
              f"{analysis_options.BUCKLING_CASE_SECTION_SIDE_MM:g} mm")
_CASE_FORCE = f"{analysis_options.BUCKLING_CASE_FORCE_N:g} N"
_CASE_FACTORS = (f"{analysis_options.BUCKLING_CASE_MIN_FACTORS} to "
                 f"{analysis_options.BUCKLING_CASE_MAX_FACTORS} factors")
BUCKLING_CASE_OFFER_LINE = (
    f"Euler column on the {_CASE_BEAM} beam: one end face fully fixed, one {_CASE_FORCE} force along "
    f"the beam pushing toward the fixed end, no other load, {_CASE_FACTORS}.")
"""G5.2.3.c (PLAN C1, PLAN_AMENDMENT_A A2): what the case needs, printed above the offer of the case on
a new buckling run (wrapped at NOTE_WIDTH); the numbers are those of its set-up rule."""

BUCKLING_CASE_LABEL = (f"{analysis_options.BUCKLING_CASE}  -  Euler column on the {_CASE_BEAM} beam "
                       f"(needs the set-up above)")
"""G5.2.3.c: the one entry of "Which known-answer check?" on a new buckling run, kept short (the Owner's
Eye E-6: the conditions and the material stand in the note above it)."""

BUCKLING_CASE_NOT_YET = "Not written yet: choose again."
"""G5.2.3.c (A3): the last line of a refusal of the case on a new buckling run, in place of "Nothing was
written.": the set-up goes on, back at "Write this configuration?"."""

KNOWN_ANSWER_REFUSED = "The known-answer check was REFUSED"
"""The first words of the refusal of a known-answer block in the guided set-up (_check_known_answer)."""

NOTE_WIDTH = 74
"""G5.2.3.c: the width a note is wrapped to (80 columns with its 6-space indent)."""


def _thousands(value: float) -> str:
    """A modulus as the notes write it: 210 000 (a space between thousands), else as :g."""
    number = float(value)
    return f"{number:,.0f}".replace(",", " ") if number.is_integer() else f"{number:g}"


def _wrap_note(text: str, together: list[str]) -> list[str]:
    """`text` wrapped at NOTE_WIDTH, never inside one of the phrases `together` (a number and its
    unit, "4 to 8 factors", a quoted status phrase)."""
    import textwrap
    keep = "\u00a0"         # a space textwrap does not break at; printed as a plain space
    for phrase in together:
        text = text.replace(phrase, phrase.replace(" ", keep))
    return [line.replace(keep, " ")
            for line in textwrap.wrap(text, NOTE_WIDTH, break_on_hyphens=False)]


def buckling_case_offer_lines(material: str) -> list[str]:
    """
    G5.2.3.c: the lines printed (after the two shared lines of the known-answer note) above the offer
    of buckling_euler_column on a new buckling run, unindented:
      * the case's own material constants (postprocessing.buckling_validation: YOUNGS_MODULUS_MPA,
        POISSON_RATIO; A1: the numbers, since the code names no library material for them) and that
        another material ends FAIL;
      * A2's line (BUCKLING_CASE_OFFER_LINE);
      * the end words of the run with and without the check (postprocessing.run_summary STATUS_TRUSTED
        and STATUS_BUCKLING; the Owner's Eye E-5);
      * A1's warning, ONE line, when the run's material has another E or nu than the case's (the offer
        stays selectable: a deliberate FAIL run is a use).
    """
    from postprocessing import buckling_validation, run_summary

    case_e = buckling_validation.YOUNGS_MODULUS_MPA
    case_nu = buckling_validation.POISSON_RATIO
    modulus, ratio = f"E {_thousands(case_e)} MPa", f"nu {case_nu:g}"
    reference = f"{modulus}, {ratio}"
    trusted, unchecked = f"\"{run_summary.STATUS_TRUSTED}\"", f"\"{run_summary.STATUS_BUCKLING}\""
    paragraphs = [
        f"its own. This case asks for no numbers. It assumes its own material, {reference} (never "
        f"read from the run's); with another material the check ends FAIL.",
        BUCKLING_CASE_OFFER_LINE,
        f"Passed, it ends the run {trusted}; a buckling run without a check ends {unchecked}.",
    ]
    together = [modulus, ratio, _CASE_BEAM, _CASE_FORCE, _CASE_FACTORS, trusted, unchecked]
    lines = [line for text in paragraphs for line in _wrap_note(text, together)]
    data = material_loader.load_material(material)
    run_e, run_nu = data["youngs_modulus"], data["poissons_ratio"]
    if float(run_e) != float(case_e) or float(run_nu) != float(case_nu):
        lines.append(f"This run's material is {material} (E {_thousands(run_e)} MPa, nu {float(run_nu):g}); "
                     f"the check compares with {reference}, so it would end FAIL.")
    return lines


def buckling_materials() -> tuple[list[str], list[str]]:
    """
    G5.2.3.a (R-5): the library materials a buckling run accepts, in library order: those in which
    analysis_options.buckling_problems finds no BUCKLING_MATERIAL_BRANCHES problem (no plasticity
    curve; a density is not needed). Returns (accepted, unreadable) as modal_materials does: the
    load_material message of each material that could not be read (not listed either; the caller
    prints each one).
    """
    accepted: list[str] = []
    unreadable: list[str] = []
    for name in material_loader.available_materials():
        try:
            is_plastic = material_loader.has_plasticity(material_loader.load_material(name))
        except PipelineError as exc:
            unreadable.append(str(exc))
            continue
        problems = analysis_options.buckling_problems(
            constraints=[], loads=[], symmetry_plane=None, gravity_present=False, validation=None,
            material_name=name, is_plastic=is_plastic)
        if not any(branch in BUCKLING_MATERIAL_BRANCHES for branch, _ in problems):
            accepted.append(name)
    return accepted, unreadable


def _buckling_role_problems(constraints: list[dict], loads: list[dict]) -> list[tuple[str, str]]:
    """G5.2.3.a (R-2 b): the check made right after the last role question of a buckling run:
    analysis_options.buckling_problems(constraints, loads, symmetry_plane=None,
    gravity_present=False, validation=None)."""
    return analysis_options.buckling_problems(
        constraints=constraints, loads=loads, symmetry_plane=None, gravity_present=False,
        validation=None)


def buckling_write_problems(analysis: Any, constraints: list[dict], loads: list[dict],
                            symmetry_plane: str | None, gravity_present: bool,
                            material: str, *, validation: Any = None,
                            geometry: dict[str, Any] | None = None) -> list[str]:
    """G5.2.3.a (R-2 c, R-6): the guard of a buckling configuration about to be written (the modal
    guard's pattern): every problem of analysis_options.analysis_problems and of buckling_problems
    (with the material's plasticity fact), as messages; [] when it may be written. A load or a
    support missing here (never reached through the questions) is refused in buckling_problems' own
    words. `validation`: None on a new buckling run without the known-answer check; G5.2.3.c: on a new
    run the check's block {"case": "buckling_euler_column"} when it was chosen (judged first by
    setup_config.validate_config at the offer); G5.2.3.a2: on an edit the run's own VALIDATION, kept
    as it stands. Judged by buckling_problems and, when it names the case, by buckling_case_problems
    on `geometry` (the tags of the run's manifest): the second guard of the case's rule, which the
    edit applies in place first (A2)."""
    problems = [message for _, message in analysis_options.analysis_problems(analysis)]
    problems += [message for _, message in analysis_options.buckling_problems(
        constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
        gravity_present=gravity_present, validation=validation, material_name=material,
        is_plastic=material_loader.has_plasticity(material_loader.load_material(material)))]
    problems += [message for _, message in analysis_options.buckling_case_problems(
        validation, analysis_spec=analysis, constraints=constraints, loads=loads, geometry=geometry)]
    return problems


def _buckling_edit_problem(config: Any, validation: Any) -> str | None:
    """
    G5.2.3.a2's name for the check of an edited buckling run, kept for its tests and the manual's
    source cells: _guided_edit_problem on a buckling run with no manifest (every tag read as a
    face, the tag list not checked). Since G5.2.2.b3 the check itself is _guided_edit_problem, ONE
    function for the static, modal and buckling edits (B1); the guided edit calls that one.
    """
    return _guided_edit_problem(config, analysis_options.BUCKLING, validation, tags=None)


_ASKED_IN_PLACE = object()
"""G5.2.2.b3: in _default_written_entries, a value whose default the questions refuse and ask again
in place (the person types it; it is never written in silence), so the round trip does not compare
it: a buckling force or pressure of 0 or not finite, a buckling force with no direction, a
prescribed displacement that displacement_options.value_problem refuses."""


def _axis_number(value: Any) -> int:
    """A direction 1, 2 or 3 as the direction questions take their default (int(str(dof))); any
    other value raises ValueError (those questions could not offer it as their default)."""
    number = int(str(value))
    if number not in (1, 2, 3):
        raise ValueError(f"no direction {value!r}")
    return number


def _default_written_entries(config: Any, tag: str, is_face: bool,
                             analysis_type: str) -> list[dict]:
    """
    G5.2.2.b3 (PLAN_AMENDMENT_A A3): the entries, "target" left out, that the questions of a guided
    edit of `analysis_type` write for `tag` when every question takes its default: the role that
    _existing_defaults_for_tag reads, if _role_options offers it for this face or edge, else
    "Nothing" (no entry); then each value as the role's steps in _entity_steps take it as their
    default and _entity_role_from_state writes it (a support all three directions or one, a force
    along one axis, an offset along one axis on a static run only, numbers as floats). A value
    asked again in place is _ASKED_IN_PLACE. Raises TypeError, ValueError, KeyError, IndexError or
    AttributeError where the questions could not read the run's entries of the tag.
    """
    import math
    buckling = analysis_type == analysis_options.BUCKLING
    existing = _existing_defaults_for_tag(config, tag)
    options, default_index = _role_options(is_face, analysis_type == analysis_options.MODAL,
                                           buckling)
    keys = [k for k, _ in options]
    role = existing.get("role") if existing else None
    if role not in keys:
        role = keys[default_index - 1]
    if role == "fixed":
        return [{"dof": [1, 2, 3]}]
    if role == "symmetry":
        return [{"dof": [_axis_number(existing["dof"][0])]}]
    if role == "displacement":
        axis = _axis_number(existing["dof"][0]) if existing.get("dof") else 1
        value = existing["value"]
        kept = _ASKED_IN_PLACE if displacement_options.value_problem(value) else float(value)
        return [{"dof": [axis], "value": kept}]
    if role == "force":
        axis_index, magnitude = existing["axis_index"], float(existing["magnitude"])
        if buckling and (axis_index is None or not math.isfinite(magnitude) or magnitude == 0):
            return [{"type": "force", "vector": _ASKED_IN_PLACE}]
        vector = [0.0, 0.0, 0.0]
        vector[axis_index if axis_index is not None else 1] = magnitude
        written: dict[str, Any] = {"type": "force", "vector": vector}
        if not buckling and "offset_axis_index" in existing:
            offset = [0.0, 0.0, 0.0]
            offset[existing["offset_axis_index"]] = float(existing["offset_distance"])
            written["offset"] = offset
        return [written]
    if role == "pressure":
        magnitude = float(existing["magnitude"])
        if buckling and (not math.isfinite(magnitude) or magnitude == 0):
            return [{"type": "pressure", "magnitude": _ASKED_IN_PLACE}]
        return [{"type": "pressure", "magnitude": magnitude}]
    return []


def _entries_text(entries: list[dict]) -> str:
    """Entries of one tag ("target" left out) as one line: "[{'dof': [2, 3]}]"."""
    return "[" + ", ".join("{" + ", ".join(f"{k!r}: {v!r}" for k, v in entry.items()) + "}"
                           for entry in entries) + "]"


def _guided_edit_problem(config: Any, analysis_type: str, validation: Any = None,
                         tags: dict[str, Any] | None = None, history: bool = False) -> str | None:
    """
    G5.2.2.b3 (B1, PLAN_AMENDMENT_A A1-A3): THE one check, made before the first question of every
    guided edit (`fea setup <project> <run> --edit`, the menu's "Edit this run's values") of a
    static, a modal or a buckling run, of whether the questions can keep the run. None when they
    can, else the sentences that name each tag and what it holds, ended by EDIT_WOULD_LOSE (the
    static edit's words; the run itself may be valid, only the edit would lose part of it) or, for a
    buckling rule no question can change, by BUCKLING_EDIT_FIX_FIRST. So nothing is answered in vain
    and nothing is rewritten in silence.

    `config`: the loaded run_config module; `analysis_type`: analysis_options.STATIC, MODAL or
    BUCKLING; `validation`: the raw VALIDATION or None (read on a buckling run only); `tags`: the
    run's manifest tags, name -> entry (None: every tag read as a face, the tag list not checked).
    A list of CONSTRAINTS or LOADS may be a list or a tuple. In this order:
      1. an entry that is not a dict with a "target";
      2. a prescribed displacement the questions cannot express (_valued_edit_problem's words);
      3. on a BUCKLING run only (A1): the rules no question of a buckling run can change, in their
         own words: BUCKLING_EDIT_FIXED_BRANCHES of analysis_options.buckling_problems (an offset
         force, gravity, a symmetry plane, a prescribed displacement, a validation block) and, on a
         run naming the case, BUCKLING_CASE_FIXED_BRANCHES of buckling_case_problems;
      4. the ROUND TRIP per tag (A3): the entries the questions write from their default answers for
         the tag (_default_written_entries) must equal the run's own entries for it
         (config_patch.same_entry: a dof compared as a set, numbers as written, tuples read as
         lists); any difference is refused. Named first in the words of G5.2.3.a2's list (its D1):
         a tag with more than one entry, a support whose dof is neither one direction nor all three
         (two directions, a repeat), and on a static or buckling run a load whose type is not
         exactly "force" or "pressure" and a force with a part along more than one axis, and on a
         buckling run only a force with an "offset" entry; then every other tag whose round trip
         differs (a tag that is not one of the run's tags; a role the questions of this analysis
         type do not offer, such as a load or a prescribed displacement on a modal run; any value
         they would write back otherwise).
    G8.2.3.b1 (C2): `history` True on a static run with a load history: the "curve" of an entry is
    left out of the round trip (the curve questions of the edit ask it, with the run's own curve as
    the default), so a tag whose load names a curve is not refused for it.
    """
    from tagging import config_patch
    if analysis_type not in (analysis_options.STATIC, analysis_options.MODAL,
                             analysis_options.BUCKLING):
        raise PipelineError(f"Internal error: no guided edit of the analysis type "
                            f"{analysis_type!r}. Nothing was written.")
    modal = analysis_type == analysis_options.MODAL
    buckling = analysis_type == analysis_options.BUCKLING
    lists: dict[str, list] = {}
    for name in ("CONSTRAINTS", "LOADS"):
        value = getattr(config, name, None)
        lists[name] = list(value) if isinstance(value, (list, tuple)) else []
    constraints, loads = lists["CONSTRAINTS"], lists["LOADS"]
    for name, entries in lists.items():
        for entry in entries:
            if not isinstance(entry, dict) or "target" not in entry:
                return (f"{name} holds the entry {entry!r} with no \"target\", and the questions "
                        f"write each entry for one tag. {EDIT_WOULD_LOSE}")
    problem = _valued_edit_problem(constraints)
    if problem:
        return f"{problem} {EDIT_WOULD_LOSE}"
    if buckling:
        found = analysis_options.buckling_problems(
            constraints=constraints, loads=loads,
            symmetry_plane=getattr(config, "SYMMETRY_PLANE", None),
            gravity_present=getattr(config, "GRAVITY", None) is not None, validation=validation)
        messages = [message for branch, message in found if branch in BUCKLING_EDIT_FIXED_BRANCHES]
        messages += [message for branch, message in analysis_options.buckling_case_problems(
            validation, analysis_spec=getattr(config, "ANALYSIS", None), constraints=constraints,
            loads=loads, geometry=None) if branch in BUCKLING_CASE_FIXED_BRANCHES]
        if messages:
            return " ".join(messages + [BUCKLING_EDIT_FIX_FIRST])

    per_tag: dict[str, list[str]] = {}
    own: dict[str, list[dict]] = {}
    for is_load, entries in ((False, constraints), (True, loads)):
        for entry in entries:
            tag = str(entry["target"]).upper()
            if is_load:
                kind = entry.get("type")
                kind = f"a {kind}" if kind in ("force", "pressure") else "a load"
            else:
                kind = "a prescribed displacement" if "value" in entry else "a support"
            per_tag.setdefault(tag, []).append(kind)
            own.setdefault(tag, []).append({k: v for k, v in entry.items()
                                            if k != "target" and not (history and k == "curve")})
    shapes: list[str] = []
    named: set[str] = set()

    def say(tag: Any, sentence: str) -> None:
        shapes.append(sentence)
        named.add(str(tag).upper())

    for tag, kinds in per_tag.items():
        if len(kinds) < 2:
            continue
        listed = ", ".join(kinds[:-1]) + " and " + kinds[-1]
        if all(kind == "a support" for kind in kinds):
            carried = f"{len(kinds)} supports"
        elif "a support" in kinds or "a prescribed displacement" in kinds:
            carried = listed
        else:
            carried = f"{len(kinds)} loads ({listed})"
        say(tag, f"{tag} carries {carried}, and the questions give each tag one role.")
    for entry in constraints:
        dof = entry.get("dof")
        if (isinstance(dof, (list, tuple)) and len(dof) != 1
                and config_patch.dof_multiset(dof) != [1, 2, 3]):
            say(entry["target"], f"the support on {entry['target']} holds dof {list(dof)}, and the "
                                 f"questions hold a tag in all three directions or in one.")
    for entry in loads if not modal else []:
        kind = entry.get("type")
        if kind not in ("force", "pressure"):
            say(entry["target"], f"the load on {entry['target']} has the type {kind!r}, and the "
                                 f"questions write \"force\" or \"pressure\".")
            continue
        if kind != "force":
            continue
        vector = entry.get("vector")
        if isinstance(vector, (list, tuple)) and sum(1 for v in vector if v) > 1:
            say(entry["target"], f"the force on {entry['target']} has the vector {list(vector)}, "
                                 f"with a part along more than one axis, and the questions give a "
                                 f"force one direction.")
        if buckling and "offset" in entry:
            say(entry["target"], f"the force on {entry['target']} carries an \"offset\" entry, and "
                                 f"the questions write a force through the centroid without one.")

    dims = None if tags is None else {str(name).upper(): entry for name, entry in tags.items()}
    for tag, entries in own.items():
        if tag in named:
            continue
        what = per_tag[tag][0]
        if dims is not None and tag not in dims:
            shapes.append(f"{tag} carries {what}, and {tag} is not one of this run's tags, so no "
                          f"question asks it.")
            continue
        is_face = dims is None or dims[tag]["dim"] == fingerprint.DIM_FACE
        try:
            written = _default_written_entries(config, tag, is_face, analysis_type)
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            shapes.append(f"{tag} holds {_entries_text(entries)}, which the questions cannot read.")
            continue
        if not written:
            shapes.append(f"{tag} carries {what}, and the questions of a {analysis_type} run do not "
                          f"offer that for {'a face' if is_face else 'an edge'}.")
            continue
        shown = [{k: (mine.get(k) if v is _ASKED_IN_PLACE else v) for k, v in theirs.items()}
                 for mine, theirs in zip(entries, written)]
        if len(entries) == len(written) and all(
                config_patch.same_entry(mine, theirs) for mine, theirs in zip(entries, shown)):
            continue
        shapes.append(f"{tag} holds {_entries_text(entries)}, and the questions would write it "
                      f"back as {_entries_text(shown)}.")
    return " ".join(shapes + [EDIT_WOULD_LOSE]) if shapes else None


def modal_material_facts(name: str) -> dict[str, Any]:
    """G5.1.3.a: the material keyword arguments of analysis_options.modal_problems for one library
    material, read as tagging.setup_config reads them (the density key present; a plasticity
    curve). A material that cannot be loaded raises the PipelineError of load_material."""
    data = material_loader.load_material(name)
    return {"material_name": name, "has_density": material_loader.DENSITY_KEY in data,
            "is_plastic": material_loader.has_plasticity(data)}


def modal_materials() -> tuple[list[str], list[str]]:
    """
    G5.1.3.a (E-1 of the Owner's Eye): the library materials a modal run accepts, in library
    order: those in which analysis_options.modal_problems finds no material problem
    (MODAL_MATERIAL_BRANCHES: a density, no plasticity curve). Returns (accepted, unreadable):
    `unreadable` holds the load_material message of each material that could not be read (not
    listed either; the caller prints each one, so none is left out in silence).
    """
    accepted: list[str] = []
    unreadable: list[str] = []
    for name in material_loader.available_materials():
        try:
            facts = modal_material_facts(name)
        except PipelineError as exc:
            unreadable.append(str(exc))
            continue
        problems = analysis_options.modal_problems(
            constraints=[], loads=[], symmetry_plane=None, gravity_present=False, validation=None,
            **facts)
        if not any(branch in MODAL_MATERIAL_BRANCHES for branch, _ in problems):
            accepted.append(name)
    return accepted, unreadable


# --------------------------------------------------------------------------- #
# Prompting helpers
# --------------------------------------------------------------------------- #

_chain_geometry = None
"""The function that opens the geometry viewer for the setup chain that is running (its /g
command), or None when no chain is running. setup_run() sets it for the length of the chain
and clears it again; every prompt of this module offers /g while it is set."""


def _geometry_opener(project_dir: Path):
    def open_geometry() -> None:
        import view
        view.show_geometry(Path(project_dir))
    return open_geometry


def ask_choice(question: str, options: list[tuple[str, str]], default: int | None = 1) -> str:
    """
    Ask a numbered multiple-choice question and return the chosen key.

    The label is accepted as well as the number. Asked which axis a force acts
    along, typing "x" is the obvious thing to do, and being told to use a number
    instead is a small insult from a tool that clearly understood.

    default=None offers no default: Enter is refused and the question is asked again
    (used where a guessed answer would be a confident wrong result, e.g. which way
    gravity points).
    """
    def show() -> None:
        print()
        print(f"  {question}")
        for index, (_, label) in enumerate(options, start=1):
            marker = " (default)" if index == default else ""
            print(f"      {index}. {label}{marker}")

    show()
    while True:
        answer = prompts.read_answer(
            f"  > [{default}] " if default is not None else "  > ", reader=_reader,
            geometry=_chain_geometry, redraw=show)
        if not answer:
            if default is None:
                print(f"      Enter 1 to {len(options)}, or the name of an option "
                      f"(there is no default).")
                continue
            return options[default - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]

        lowered = answer.lower()
        matches = [
            key for key, label in options
            if label.lower() == lowered or label.lower().startswith(lowered)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"      '{answer}' matches more than one option - use its number.")
            continue

        print(f"      Enter 1 to {len(options)}, or the name of an option.")


def ask_axis(question: str, options: list[tuple[str, str]], default: int | None = 1) -> str:
    """
    Ask which axis a direction is along, accepting an optional leading sign.

    Identical to ask_choice(), except a leading "-" or "+" on a typed axis
    letter ("-x", "+y") is accepted and discarded before matching. Typing the
    signed form a person naturally reaches for - the same one used elsewhere
    in engineering notation - should not be rejected just because the axis
    itself has no sign.

    default=None (G5.2.3.a, R-4: the force direction of a buckling run) offers no
    default, with ask_choice's words: Enter is refused and the question is asked again.

    The sign carries no meaning here deliberately: which way the axis points
    is decided by the magnitude entered afterwards (for a force) or has no
    meaning at all (for a symmetry direction, which has no magnitude to
    flip). Acting on the sign in two different places risks them disagreeing
    about which way "the other way" points, so it is accepted only to avoid
    a needless rejection, then dropped.

    This wrapper is deliberately separate from ask_choice() rather than a
    change to it: ask_choice() also serves role selection, material choice
    and yes/no confirms, none of which should treat a leading "-" as
    anything but wrong input.
    """
    def show() -> None:
        print()
        print(f"  {question}")
        for index, (_, label) in enumerate(options, start=1):
            marker = " (default)" if index == default else ""
            print(f"      {index}. {label}{marker}")

    show()
    while True:
        answer = prompts.read_answer(
            f"  > [{default}] " if default is not None else "  > ", reader=_reader,
            geometry=_chain_geometry, redraw=show)
        if not answer:
            if default is None:
                print(f"      Enter 1 to {len(options)}, or the name of an option "
                      f"(there is no default).")
                continue
            return options[default - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]

        body = answer[1:] if answer[0] in "+-" else answer
        lowered = body.lower()
        matches = [
            key for key, label in options
            if lowered and (label.lower() == lowered or label.lower().startswith(lowered))
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"      '{answer}' matches more than one option - use its number.")
            continue

        print(f"      Enter 1 to {len(options)}, the name of an option, or a signed "
              f"axis such as -x.")


def ask_number(question: str, default: float | None = None,
               allow_negative: bool = True, integer: bool = False) -> float:
    """Ask for a number, with an optional default. integer=True (G5.1.3.a) returns an int and
    refuses anything that is not a whole number (prompts.ask_number)."""
    return prompts.ask_number(question, default, allow_negative, integer=integer,
                              reader=_reader, geometry=_chain_geometry)


def ask_text(question: str, default: str = "") -> str:
    return prompts.ask_text(question, default, reader=_reader, geometry=_chain_geometry)


def _reader(prompt: str) -> str:
    """Looks _input up at call time, so tests that patch setup_run._input
    keep working."""
    return _input(prompt)


class InputClosed(PipelineError):
    """Standard input ended (or Ctrl-C) inside a question. A PipelineError, so every existing handler
    is unchanged; a distinct class so a menu that runs in the menu's own process (Copy a run) can
    end the action cleanly instead of letting a traceback out (D3, N12)."""


def _input(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        raise InputClosed("Cancelled. Nothing was written.") from None


OFFSET_WARNING_MULTIPLIER = 2.0
"""Trigger a warning when an offset's magnitude exceeds this many times the
loaded face's own characteristic size (the square root of its recorded
area). The same kind of geometry-relative scaling clean_stress.py already
uses for its own exclusion-radius floor, for the same reason: a fixed
millimetre threshold is either meaningless on a small part or useless on a
large one. This is a WARNING, not a block - an unusually large offset can
be entirely genuine (a real long lever arm), and this project does not
refuse an unusual case just because it looks odd; it flags what it cannot
fully vouch for and lets the person decide, the same posture the yield
check already takes for a result approaching yield rather than failing it
outright."""


def _offset_sanity_warning(offset: list[float], face_area: float) -> str | None:
    """
    Returns a warning string if an offset looks large relative to the
    loaded face's own size, or None if it looks reasonable.

    Uses sqrt(face_area) as the face's characteristic dimension - the same
    idea as treating a face's area as if it were a square of that side
    length, a rough but serviceable stand-in for "how big is this face"
    without needing its actual, possibly irregular, shape.
    """
    import math

    if face_area <= 0:
        return None
    magnitude = math.sqrt(sum(float(v) ** 2 for v in offset))
    characteristic = math.sqrt(face_area)
    if magnitude <= OFFSET_WARNING_MULTIPLIER * characteristic:
        return None
    return (
        f"this offset ({magnitude:.1f} mm) is more than "
        f"{OFFSET_WARNING_MULTIPLIER:g}x the loaded face's own characteristic "
        f"size ({characteristic:.1f} mm, from its {face_area:.1f} mm^2 area). "
        f"Not blocked - a large offset can be genuine - but double-check this "
        f"is what you intended, since the pilot node now sits well away from "
        f"the face itself."
    )


# --------------------------------------------------------------------------- #
# Per-entity questions
# --------------------------------------------------------------------------- #

def _flush_setup_log(run_dir: Path | None, lines: list[str]) -> None:
    """Append the buffered offset notes to the run's setup.log. Nothing is
    written while questions are still being asked (a cancelled setup leaves
    nothing on disk); this runs only once the configuration is confirmed and
    the run folder exists."""
    if run_dir is None or not lines:
        return
    with open(run_layout.ensure_parent(run_layout.setup_log_file(run_dir)), "a", encoding="utf-8") as f:
        for line in lines:
            f.write(f"NOTE: {line}\n")


def _role_options(is_face: bool, modal: bool = False,
                  buckling: bool = False) -> tuple[list[tuple[str, str]], int]:
    """The options of the question "What is <tag> for?" for a face or an edge of a static, modal
    or buckling run, and the number of the option Enter takes when the run gives no earlier role
    ("Nothing"). Asked by _entity_steps; read by _guided_edit_problem (G5.2.2.b3) for the role the
    questions would keep, so the two never offer different roles."""
    options = [
        ("fixed", "Fully fixed - clamped, cannot move at all"),
        ("symmetry", "Held in one direction only - a symmetry plane or a support"),
        ("force", "Carries a force"),
    ]
    if is_face:
        options.append(("pressure", "Carries a pressure"))
    options.append(("none", "Nothing - only used for measuring results"))
    # Last, so the numbers of the older answers do not move; Enter still means "Nothing".
    default_index = len(options)
    options.append(("displacement",
                    "Prescribed displacement - moved a set distance in one direction"))
    if modal:
        # G5.1.3.a: the supports and "Nothing" only, in the static order; Enter = "Nothing" (3).
        options = [option for option in options if option[0] in MODAL_ROLES]
        default_index = len(options)
    if buckling:
        # G5.2.3.a: supports, force, pressure and "Nothing", in the static order (the numbers
        # of a face keep their static meaning); A2's words for roles 2 and "Nothing" (Enter).
        # An EDGE is offered no load: `fea setup --config` refuses a load on an edge ("a load
        # needs a FACE", setup_config._check_loads) and so does the solver-input builder, so
        # the menu never writes a buckling run the terminal command refuses.
        words = {"symmetry": BUCKLING_SUPPORT_LABEL, "none": BUCKLING_NONE_LABEL}
        options = [(k, words.get(k, label)) for k, label in options
                   if k in BUCKLING_ROLES and (is_face or k not in ("force", "pressure"))]
        default_index = [k for k, _ in options].index("none") + 1
    return options, default_index


def _entity_steps(name: str, entry: dict[str, Any],
                  existing: dict[str, Any] | None = None,
                  verbose: bool = False,
                  log_lines: list[str] | None = None,
                  modal: bool = False, buckling: bool = False) -> list:
    """
    The questions that describe what one tagged entity is for, as chain steps
    (see core.prompts.run_chain): the role, then - only for the role chosen -
    its direction, value, centroid-or-offset and so on. Answers are kept in
    the shared state under "<tag>:<field>", so stepping back shows the earlier
    answer as the default. Nothing is written to disk by any step; offset
    notes are buffered in log_lines.

    modal=True (G5.1.3.a, a new modal run): the role question offers MODAL_ROLES only (fixed,
    held in one direction, nothing; Enter = nothing, number 3); any other answer is refused by
    ask_choice and the question is asked again.

    buckling=True (G5.2.3.a, a new buckling run): the role question offers BUCKLING_ROLES only,
    with role 2 and "Nothing" in BUCKLING_SUPPORT_LABEL / BUCKLING_NONE_LABEL words (Enter =
    nothing); role 2 prints BUCKLING_SYMMETRY_NOTE; the force direction, the force size and the
    pressure have no default (only an earlier answer, after stepping back), and the size and the
    pressure refuse 0 and a number that is not finite in place (R-2 a, R-4); the force acts
    through the centroid: "through" is set to "1" without asking (A3, R-3).
    G5.2.3.a2 (the guided edit of a buckling run, the SAME steps): with `existing` (the tag's role
    in the edited run) the run's own direction, size and pressure are the defaults, as on a static
    edit; the refusals in place stay.
    """
    if modal and buckling:
        raise PipelineError("Internal error: a run is modal or buckling, never both. "
                            "Nothing was written.")
    members = fingerprint.as_members(entry)
    is_face = entry["dim"] == fingerprint.DIM_FACE
    kind = "face" if is_face else "edge"
    if len(members) > 1:
        kind = f"{len(members)} {kind}s"
    centroid = ", ".join(f"{v:.1f}" for v in fingerprint.entry_centroid(entry))
    size_label = "area" if is_face else "length"
    existing_role = existing.get("role") if existing else None

    def key(field: str) -> str:
        return f"{name}:{field}"

    def role_is(state: dict, *roles: str) -> bool:
        return state.get(key("role")) in roles

    def role_step(state: dict):
        print()
        print("  " + "-" * 62)
        print(f"  {name}   ({kind} at {centroid}, {size_label} "
              f"{fingerprint.entry_size(entry):.1f})")
        print("  " + "-" * 62)

        options, default_index = _role_options(is_face, modal, buckling)
        role_keys = [k for k, _ in options]
        previous = state.get(key("role"), existing_role)
        if previous in role_keys:
            default_index = role_keys.index(previous) + 1
        state[key("role")] = ask_choice(f"What is {name} for?", options,
                                        default=default_index)

    def symmetry_axis_step(state: dict):
        if not role_is(state, "symmetry"):
            return prompts.SKIP
        default = state.get(key("sym_axis"))
        if default is None:
            default = str(existing["dof"][0]) if existing_role == "symmetry" else "1"
        if modal:
            # G5.1.3.a (E-3): one direction held on a modal run keeps the symmetric modes only.
            print()
            for line in MODAL_SYMMETRY_NOTE:
                print(f"      {line}")
        if buckling:
            # G5.2.3.a (A2): a real support only; a non-symmetric buckled shape would be missed.
            print()
            for line in BUCKLING_SYMMETRY_NOTE:
                print(f"      {line}")
        state[key("sym_axis")] = ask_axis(
            "Held in which direction?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=int(default),
        )

    def displacement_axis_step(state: dict):
        if not role_is(state, "displacement"):
            return prompts.SKIP
        default = state.get(key("disp_axis"))
        if default is None:
            default = (str(existing["dof"][0])
                       if existing_role == "displacement" and existing.get("dof") else "1")
        print()
        print("      The face is pushed or pulled a set distance (not a force). Every")
        print("      other held face is a support; the reaction is what the solver reports.")
        state[key("disp_axis")] = ask_axis(
            "Moved in which direction?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=int(default),
        )

    def displacement_value_step(state: dict):
        if not role_is(state, "displacement"):
            return prompts.SKIP
        default = state.get(key("disp_value"))
        if default is None and existing_role == "displacement":
            default = existing["value"]
        while True:
            value = ask_number(
                "Displacement in mm (negative moves it the other way)", default=default)
            problem = displacement_options.value_problem(value)
            if problem:
                print(f"      {problem}")
                continue
            break
        state[key("disp_value")] = float(value)

    def force_axis_step(state: dict):
        if not role_is(state, "force"):
            return prompts.SKIP
        default = state.get(key("axis"))
        if default is None:
            has_axis = (existing_role == "force"
                        and existing.get("axis_index") is not None)
            if has_axis:
                default = str(existing["axis_index"] + 1)
            elif not buckling:
                default = "2"
        # G5.2.3.a (A3, R-4): no default on a NEW buckling run (only an earlier answer, stepping
        # back); G5.2.3.a2: on an edit the run's own direction
        state[key("axis")] = ask_axis(
            "Which direction does the force act along?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=int(default) if default is not None else None,
        )

    def _buckling_load_number(question: str, default: float | None) -> float:
        """G5.2.3.a (R-2 a): a force size or a pressure of a buckling run: 0 and a number that is
        not finite are refused in place and asked again (buckling_problems counts neither)."""
        import math
        while True:
            value = ask_number(question, default=default)
            if not math.isfinite(value):
                print(f"      {BUCKLING_NOT_FINITE}")
                continue
            if value == 0:
                print(f"      {BUCKLING_ZERO_LOAD}")
                continue
            return value

    def force_magnitude_step(state: dict):
        if not role_is(state, "force"):
            return prompts.SKIP
        default = state.get(key("magnitude"))
        if buckling:
            # G5.2.3.a (A3, R-4): no default (only an earlier answer); 0 and nan/inf refused.
            # G5.2.3.a2: on an edit the run's own size is the default.
            if default is None and existing_role == "force":
                default = existing["magnitude"]
            state[key("magnitude")] = _buckling_load_number(
                "Total force in newtons (negative acts the other way)", default)
            return
        if default is None:
            default = existing["magnitude"] if existing_role == "force" else -500.0
        state[key("magnitude")] = ask_number(
            "Total force in newtons (negative acts the other way)",
            default=default,
        )

    has_existing_offset = bool(
        existing and existing_role == "force" and "offset_axis_index" in existing
    )

    def through_step(state: dict):
        if not role_is(state, "force"):
            return prompts.SKIP
        if buckling:
            # G5.2.3.a (A3, R-3): a buckling force acts through the centroid; not asked
            # (buckling_problems refuses an offset force)
            state[key("through")] = "1"
            return prompts.SKIP
        default = state.get(key("through"))
        if default is None:
            default = "2" if has_existing_offset else "1"
        print()
        print("      A force can act through the face's centroid, or through an")
        print("      offset point - an off-centroid load creates a moment (bending")
        print("      and twisting together), not just a straight force.")
        state[key("through")] = ask_choice(
            "Through the centroid, or offset?",
            [("1", "Through the centroid"), ("2", "Offset from the centroid")],
            default=int(default),
        )

    def offset_axis_step(state: dict):
        if not (role_is(state, "force") and state.get(key("through")) == "2"):
            return prompts.SKIP
        default = state.get(key("offset_axis"))
        if default is None:
            default = str(existing["offset_axis_index"] + 1) if has_existing_offset else "1"
        state[key("offset_axis")] = ask_axis(
            "Which direction is the offset along?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=int(default),
        )

    def offset_distance_step(state: dict):
        if not (role_is(state, "force") and state.get(key("through")) == "2"):
            return prompts.SKIP
        default = state.get(key("offset_distance"))
        if default is None:
            default = existing["offset_distance"] if has_existing_offset else 0.0
        state[key("offset_distance")] = ask_number(
            "Offset distance in mm (negative goes the other way)",
            default=default,
        )
        offset = [0.0, 0.0, 0.0]
        offset[AXES[int(state[key("offset_axis")])][1]] = state[key("offset_distance")]
        warning = _offset_sanity_warning(offset, fingerprint.entry_size(entry))
        if warning:
            print()
            if verbose:
                print(f"      NOTE: {warning}")
            else:
                print("      NOTE: this offset looks unusually large - see the "
                      "setup log for details.")
            if log_lines is not None and warning not in log_lines:
                log_lines.append(warning)

    def pressure_step(state: dict):
        if not role_is(state, "pressure"):
            return prompts.SKIP
        default = state.get(key("pressure"))
        if default is None and not buckling:
            default = existing["magnitude"] if existing_role == "pressure" else 0.1
        print()
        print("      Pressure is positive INTO the face, so a positive value")
        print("      pushes on the surface rather than pulling.")
        if buckling:
            # G5.2.3.a (R-4, N-1): no default (only an earlier answer); 0 and nan/inf refused.
            # G5.2.3.a2: on an edit the run's own pressure is the default.
            if default is None and existing_role == "pressure":
                default = existing["magnitude"]
            state[key("pressure")] = _buckling_load_number("Pressure in MPa", default)
            return
        state[key("pressure")] = ask_number("Pressure in MPa", default=default)

    return [role_step, symmetry_axis_step, displacement_axis_step, displacement_value_step,
            force_axis_step, force_magnitude_step,
            through_step, offset_axis_step, offset_distance_step, pressure_step]


def _entity_role_from_state(state: dict, name: str) -> dict[str, Any] | None:
    """Build the role dictionary for one tag from the answers in `state`
    (None if it has no role). Only the answers that belong to the chosen role
    are read, so a stale answer left over from a role the user stepped back
    from can never leak into the result."""
    def key(field: str) -> str:
        return f"{name}:{field}"

    role = state.get(key("role"), "none")
    if role == "fixed":
        return {"kind": "constraint", "dof": [1, 2, 3]}
    if role == "symmetry":
        return {"kind": "constraint", "dof": [int(state[key("sym_axis")])]}
    if role == "displacement":
        return {"kind": "constraint", "dof": [int(state[key("disp_axis")])],
                "value": float(state[key("disp_value")])}
    if role == "force":
        vector = [0.0, 0.0, 0.0]
        vector[AXES[int(state[key("axis")])][1]] = state[key("magnitude")]
        result = {"kind": "load", "type": "force", "vector": vector}
        if state[key("through")] == "2":
            offset = [0.0, 0.0, 0.0]
            offset[AXES[int(state[key("offset_axis")])][1]] = state[key("offset_distance")]
            result["offset"] = offset
        return result
    if role == "pressure":
        return {"kind": "load", "type": "pressure", "magnitude": state[key("pressure")]}
    return None


def ask_entity_role(name: str, entry: dict[str, Any],
                    existing: dict[str, Any] | None = None,
                    run_dir: Path | None = None,
                    verbose: bool = False) -> dict[str, Any] | None:
    """
    Ask what one tagged entity is for (its own small chain: /b steps back
    through its questions, and out of the first one cancels).

    Args:
        run_dir: The run folder whose setup.log the offset sanity-check
            warning's full text is appended to (once the questions are answered).
        verbose: When True, that warning prints in full on the console.

    Returns:
        A dictionary describing the role, or None if it has none.
    """
    log_lines: list[str] = []
    state = prompts.run_chain(
        _entity_steps(name, entry, existing, verbose, log_lines)
    )
    _flush_setup_log(run_dir, log_lines)
    return _entity_role_from_state(state, name)


def _valued_edit_problem(constraints: Any) -> str | None:
    """None when the guided questions can keep every prescribed displacement of `constraints`
    (one dof, and the only constraint entry of its tag), else one sentence saying what they
    cannot keep. The questions give each tag one role, so anything else would be rewritten."""
    if not displacement_options.has_valued_entry(constraints):
        return None
    per_tag: dict[str, int] = {}
    for entry in constraints:
        tag = str(entry["target"]).upper()
        per_tag[tag] = per_tag.get(tag, 0) + 1
    for entry in displacement_options.valued_entries(constraints):
        tag = str(entry["target"]).upper()
        if len(entry["dof"]) != 1:
            return (f"the prescribed displacement on {tag} acts in dof {list(entry['dof'])} "
                    f"and the questions give one direction.")
        if per_tag[tag] > 1:
            return (f"{tag} has more than one constraint entry, one with a \"value\"; "
                    f"the questions give each tag one role.")
    return None


def _existing_defaults_for_tag(run_config, tag_name: str) -> dict[str, Any] | None:
    """
    Look up a tag's currently-configured role and value from an
    already-loaded run_config module, in the shape ask_entity_role() needs
    to pre-fill its own questions during an edit.

    Uses the exact same module-loading mechanism run.py already relies on
    (a plain attribute read off an imported .py file) rather than parsing
    the file as text - by the time this runs, run_config is already a
    working Python module, exactly as run.py itself would load it.

    Returns None if the tag has no constraint or load recorded at all,
    which correctly maps to today's own "none" role default for an entity
    nobody has assigned a role to.
    """
    tag_name = tag_name.upper()

    for entry in getattr(run_config, "CONSTRAINTS", []):
        if str(entry["target"]).upper() == tag_name and "value" in entry:
            # A prescribed displacement (L2.2): shown as such, with its direction and value as
            # the default answers - never as a symmetry plane or a fixed face.
            return {"role": "displacement", "dof": list(entry["dof"]), "value": entry["value"]}

    from tagging import config_patch
    for entry in getattr(run_config, "CONSTRAINTS", []):
        if str(entry["target"]).upper() == tag_name:
            dof = entry["dof"]
            # G5.2.2.b3 (B2): dof read as a set: [3, 2, 1] or (1, 2, 3) is fully fixed too
            if config_patch.dof_multiset(dof) == [1, 2, 3]:
                return {"role": "fixed"}
            return {"role": "symmetry", "dof": dof}

    for entry in getattr(run_config, "LOADS", []):
        if str(entry["target"]).upper() == tag_name:
            if entry["type"] == "force":
                vector = entry["vector"]
                axis_index = next((i for i, v in enumerate(vector) if v), None)
                magnitude = vector[axis_index] if axis_index is not None else 0.0
                result = {"role": "force", "axis_index": axis_index, "magnitude": magnitude}
                offset = entry.get("offset")
                if offset and any(float(v) != 0.0 for v in offset):
                    offset_axis_index = next((i for i, v in enumerate(offset) if v), None)
                    result["offset_axis_index"] = offset_axis_index
                    result["offset_distance"] = offset[offset_axis_index]
                return result
            return {"role": "pressure", "magnitude": entry["magnitude"]}

    return None


def _gravity_text(gravity: dict | None) -> str:
    """One short phrase for a GRAVITY dict in the guided summary ("none" when absent)."""
    if gravity is None:
        return "none"
    direction = ", ".join(f"{float(v):g}" for v in gravity["direction"])
    return f"direction ({direction}), g = {float(gravity.get('g', 9810.0)):g} mm/s^2"


def _range_text(analysis: Any) -> str:
    """G5.1.3.c: the frequency range of a modal block for the change summary ("none" when absent)."""
    span = analysis.get("frequency_range") if isinstance(analysis, dict) else None
    if span is None:
        return "none"
    return f"{float(span[0]):g} to {float(span[1]):g} Hz"


def _range_floats(analysis: Any) -> tuple[float, float] | None:
    """The range of a modal block as two floats, so [0, 500] and [0.0, 500.0] compare equal."""
    span = analysis.get("frequency_range") if isinstance(analysis, dict) else None
    return None if span is None else (float(span[0]), float(span[1]))


def _build_change_summary(
    old_material: str,
    old_constraints: list[dict], old_loads: list[dict],
    new_material: str,
    new_constraints: list[dict], new_loads: list[dict],
    old_symmetry_plane: str | None = None, new_symmetry_plane: str | None = None,
    old_gravity: dict | None = None, new_gravity: dict | None = None,
    old_analysis: Any = None, new_analysis: Any = None,
) -> list[str]:
    """
    Compare an edit's old and new values, returning only the lines that
    actually changed.

    An entity whose description is identical before and after produces no
    line at all, so this highlights exactly what an edit session touched -
    printed before the final overwrite confirmation, so the effect of the
    edit is visible before committing to it, not only inferable from a full
    new summary block.

    G5.1.3.c: old_analysis / new_analysis (the raw ANALYSIS values; keywords, None by default):
    when both are modal, a line for the number of modes and one for the frequency range, each only
    when it changed (the range compared as floats).
    G5.2.3.a2: when both are buckling, "  buckling factors      5 -> 8" when the count changed
    (never "modes": G5.2.3.a PLAN_AMENDMENT_A A8).
    """
    lines = []

    if old_material != new_material:
        lines.append(f"  material              {old_material} -> {new_material}")
    if old_symmetry_plane != new_symmetry_plane:
        lines.append(
            f"  symmetry              {old_symmetry_plane or 'none'} -> "
            f"{new_symmetry_plane or 'none'}"
        )
    from tagging import config_patch
    if not config_patch.same_gravity(old_gravity, new_gravity):
        lines.append(
            f"  gravity               {_gravity_text(old_gravity)} -> {_gravity_text(new_gravity)}"
        )

    def describe(entry):
        if "dof" in entry:
            dof = entry["dof"]
            labels = "".join(AXES[d][0] for d in dof)
            if "value" in entry:
                return displacement_options.describe_entry(entry)
            return "fully fixed" if len(dof) == 3 else f"held in {labels} only"
        if entry["type"] == "force":
            vector = entry["vector"]
            axis = next((AXES[i + 1][0] for i, v in enumerate(vector) if v), "?")
            magnitude = next((v for v in vector if v), 0.0)
            return f"{abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}"
        return f"{entry['magnitude']:g} MPa pressure"

    old_by_target = {e["target"]: e for e in old_constraints + old_loads}
    new_by_target = {e["target"]: e for e in new_constraints + new_loads}

    for target in sorted(set(old_by_target) | set(new_by_target)):
        old_entry = old_by_target.get(target)
        new_entry = new_by_target.get(target)
        old_desc = describe(old_entry) if old_entry else "(none)"
        new_desc = describe(new_entry) if new_entry else "(none)"
        if old_desc != new_desc:
            lines.append(f"  {target:<20} {old_desc} -> {new_desc}")

    if analysis_options.is_modal(old_analysis) and analysis_options.is_modal(new_analysis):
        if old_analysis.get("modes") != new_analysis.get("modes"):
            lines.append(f"  {'modes':<22}{old_analysis.get('modes')} -> {new_analysis.get('modes')}")
        if _range_floats(old_analysis) != _range_floats(new_analysis):
            lines.append(f"  {'frequency range':<22}{_range_text(old_analysis)} -> "
                         f"{_range_text(new_analysis)}")
    if analysis_options.is_buckling(old_analysis) and analysis_options.is_buckling(new_analysis):
        if old_analysis.get("modes") != new_analysis.get("modes"):
            lines.append(f"  {'buckling factors':<22}{old_analysis.get('modes')} -> "
                         f"{new_analysis.get('modes')}")

    return lines


# --------------------------------------------------------------------------- #
# Suggested element size
# --------------------------------------------------------------------------- #

def suggest_element_size(step_path: Path) -> float | None:
    """
    Propose an element size from the part's smallest overall dimension.

    Roughly five elements across the thinnest direction, which is a reasonable
    starting point for a bending problem with quadratic tetrahedra. It is a
    starting point, not an answer - mesh density has to be checked by refining
    and seeing whether the result moves.
    """
    try:
        from meshing import gmsh_import
        gmsh = gmsh_import.import_step(step_path)
        try:
            bbox = gmsh.model.getBoundingBox(-1, -1)
        finally:
            gmsh_import.finalize_gmsh()
    except Exception as exc:  # noqa: BLE001 - a suggestion is never load-bearing
        log.warning("Could not measure the geometry to suggest a size: %s", exc)
        return None

    spans = [bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]]
    smallest = min(s for s in spans if s > 0)
    suggestion = smallest / 5.0

    # Round to something a person would actually type.
    for step in (0.1, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 500):
        if suggestion <= step:
            return float(step)
    return float(round(suggestion))


# --------------------------------------------------------------------------- #
# File generation
# --------------------------------------------------------------------------- #

def _num(value: Any) -> str:
    """Text for a number written into run_config.py: exact (06 D16). One implementation, shared
    with Copy a run: tagging.config_patch.exact_number_text."""
    from tagging.config_patch import exact_number_text
    return exact_number_text(value)


def _extract_validation(config_path: Path) -> tuple[str, Any] | None:
    """
    Source text and value of an existing run's top-level VALIDATION
    assignment, or None when the run has none.

    The text is taken by AST span (comments inside the block survive), the
    same technique tagging/config_patch.py uses. Raises PipelineError when
    the block cannot be carried safely - the file does not parse, VALIDATION
    is assigned more than once, or its value is not a plain literal dict -
    so the caller can stop before anything is written.
    """
    import ast

    source = config_path.read_text(encoding="utf-8")
    manual = (f"{config_path} was NOT changed. Its VALIDATION block must be "
              f"restored by hand after editing.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise PipelineError(
            f"Cannot read {config_path} to carry its VALIDATION block ({exc}). {manual}"
        ) from exc
    found = [
        node for node in tree.body
        if (isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "VALIDATION" for t in node.targets))
        or (isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name) and node.target.id == "VALIDATION")
    ]
    if not found:
        return None
    if len(found) > 1:
        raise PipelineError(
            f"VALIDATION is assigned {len(found)} times in {config_path}, so it "
            f"cannot be carried safely. {manual}"
        )
    node = found[0]
    try:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            raise ValueError("not a plain assignment")
        value = ast.literal_eval(node.value)
        if not isinstance(value, dict):
            raise ValueError("not a dict")
    except ValueError as exc:
        raise PipelineError(
            f"VALIDATION in {config_path} is not a plain literal dict ({exc}), so "
            f"it cannot be carried safely. {manual}"
        ) from exc
    text = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    return text, value


def _verify_rendered(text: str, expected: dict[str, Any], validation_value: Any) -> None:
    """
    Re-import the text about to be written (the importlib mechanism run.py
    uses, via config_patch) and confirm VALIDATION equals the original, every
    other assignment equals what the edit intended, and no other top-level
    name appeared. Raises PipelineError on any difference.
    """
    import ast
    import tempfile
    from tagging import config_patch

    def same(a, b):
        # Exact equality, nested lists and dicts included. bool is kept
        # distinct from the numbers it compares equal to (True == 1).
        if isinstance(a, bool) or isinstance(b, bool):
            return a is b
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return a == b

    names = {
        t.id for node in ast.parse(text).body if isinstance(node, ast.Assign)
        for t in node.targets if isinstance(t, ast.Name)
    }
    if names != set(expected) | {"VALIDATION"}:
        raise PipelineError(
            f"Verification of the rewritten configuration failed: top-level "
            f"names {sorted(names)} differ from the expected "
            f"{sorted(set(expected) | {'VALIDATION'})}. Nothing was written."
        )
    # WINDOWS-UNTESTED [W-052]: on Windows the cleanup of a TemporaryDirectory under %TEMP% can raise PermissionError (a virus scanner or an unclosed handle on the imported run_config.py copy), and %TEMP% can hold a non-ASCII user name or an 8.3 short name; this folder is a validation throwaway, so ignore_cleanup_errors=True (Python 3.10+, the project is 3.12) lets a failed cleanup leave a stray temp folder silently instead of raising after the validation already passed (macOS and Linux differ only when a cleanup would have raised) | RISK: LOW | VERIFY: on a real Windows machine with antivirus active create, copy and edit a run and confirm no cleanup error appears and the validation result is unchanged; note any stray tmp folders left under %TEMP%
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        candidate = run_layout.config_file(Path(tmp))
        candidate.write_text(text, encoding="utf-8")
        module = config_patch._load_config_module(candidate, "_edit_verify")
    if getattr(module, "VALIDATION", None) != validation_value:
        raise PipelineError(
            "Verification of the rewritten configuration failed: VALIDATION "
            "differs from the original. Nothing was written."
        )
    for key, value in expected.items():
        if not same(getattr(module, key, None), value):
            raise PipelineError(
                f"Verification of the rewritten configuration failed: {key} "
                f"differs from what the edit intended. Nothing was written."
            )


def _carried_max_increments(existing_analysis: Any,
                            default: int = analysis_options.DEFAULT_MAX_INCREMENTS) -> Any:
    """An edit keeps the run's own max_increments; a new run uses the default."""
    if isinstance(existing_analysis, dict) and "max_increments" in existing_analysis:
        return existing_analysis["max_increments"]
    return default


def analysis_block_lines(analysis: dict) -> list[str]:
    """The ANALYSIS assignment and its docstring for a run with large deflection and/or the
    O1.1 strain output (never plasticity). Without "strain" the lines are EXACTLY those written
    before O1.1 existed. Shared by render_config() and tagging/config_patch.py so a patched file
    and a freshly written one cannot differ."""
    nlgeom = bool(analysis.get("nlgeom"))
    strain = bool(analysis.get("strain"))
    if nlgeom:
        max_increments = analysis.get("max_increments", 100)
        strain_part = ', "strain": True' if strain else ""
        lines = [
            f'ANALYSIS = {{"nlgeom": True, "max_increments": {max_increments}{strain_part}}}',
            '"""Large deflection (geometric nonlinearity): the solver accounts for',
            "the part's changing shape as it deforms, instead of assuming",
            'displacements stay small. Not yet supported together with an offset',
            "(eccentric) force load, a pressure load, or a symmetry plane - the run",
            'is refused rather than risk an unvalidated combination."""',
        ]
        if strain:
            lines[-1:] = [
                'is refused rather than risk an unvalidated combination.',
                '"strain": True also writes the total (Lagrange) strain to the results (O1.1)."""',
            ]
        return lines
    return [
        'ANALYSIS = {"strain": True}',
        '"""Strain output (O1.1): the solver also writes the total strain (CalculiX E) to the',
        "results, and the strain components, the equivalent strain and the maximum shear join",
        "the report and the exported fields. Small-strain (engineering-style) total strain here,",
        "because large deflection is off. Not supported together with plasticity in this slice.",
        '"""',
    ]


def analysis_trailer_lines(analysis: dict) -> list[str]:
    """The fixed 3-line trailer comment that follows the VALIDATION preamble when an ANALYSIS
    block was written. With large deflection on the lines are EXACTLY the original text (byte
    identical to before); a strain-only ANALYSIS gets wording that names the strain output, since
    large deflection is off there."""
    if analysis.get("nlgeom"):
        return [
            "# ANALYSIS (above) switches on large deflection for this run. Absent,",
            "# it means the standard, geometrically linear analysis - see",
            "# solving/analysis_options.py.",
        ]
    return [
        "# ANALYSIS (above) switches on the strain output for this run. Absent,",
        "# it means the standard output without strain - see",
        "# solving/analysis_options.py.",
    ]


def modal_block_lines(analysis: dict) -> list[str]:
    """G5.1.2.a: the ANALYSIS assignment and its docstring for a MODAL run (a validated block:
    "type" "modal", "modes", optional "frequency_range"). The numbers are written as given (repr),
    so the file reads back as the same parsed settings."""
    span = analysis.get("frequency_range")
    range_part = (f', "frequency_range": [{span[0]!r}, {span[1]!r}]' if span is not None else "")
    return [
        f'ANALYSIS = {{"type": "modal", "modes": {analysis["modes"]!r}{range_part}}}',
        '"""Modal analysis: the natural frequencies and mode shapes of the supported part. "modes"',
        'is the number of natural frequencies asked for; "frequency_range", when given, is handed',
        "to CalculiX as the lower and upper value of *FREQUENCY, in Hz. A modal run takes no load,",
        "no gravity, no prescribed displacement, no symmetry plane and no validation case - see",
        'solving/analysis_options.py."""',
    ]


def buckling_block_lines(analysis: dict) -> list[str]:
    """G5.2.2.a: the ANALYSIS assignment and its docstring for a BUCKLING run (a validated block:
    "type" "buckling" and "modes" only). The count is written as given (repr), so the file reads
    back as the same parsed settings. G5.2.3.a (A9): the docstring's last sentence no longer says
    "Not solved in this version" (`fea run` solves a buckling run since G5.2.2.f)."""
    return [
        f'ANALYSIS = {{"type": "buckling", "modes": {analysis["modes"]!r}}}',
        '"""Linear buckling analysis: the buckling factors and buckling mode shapes of the supported',
        'part. "modes" is the number of buckling factors asked for. All loads of a buckling run are',
        "scaled together: each buckling factor multiplies every force and pressure of the run. A",
        "buckling run needs at least one force or pressure and takes no gravity, no prescribed",
        "displacement, no symmetry plane and no validation case but buckling_euler_column. It is",
        'solved by fea run as one *BUCKLE step - see solving/analysis_options.py."""',
    ]


def _constraint_lines(constraints: list[dict], local_axes: Any = None) -> list[str]:
    """The per-entry lines of the CONSTRAINTS list, as render_config() writes them. G8.2.2.b: the
    "curve" of an entry is written after its "value" only when the entry has one (a validated
    curve name), so an entry without it is written as before. G7.2.2.a: the "system" of an entry is
    written last, only when the entry has one, and its comment names the system and the dofs in the
    system's own letters (_local_comment; `local_axes`: the parsed LOCAL_AXES, for the letters)."""
    lines: list[str] = []
    for entry in constraints:
        if "system" in entry:
            lines.append(_local_constraint_line(entry, local_axes))
            continue
        dof = entry["dof"]
        labels = "".join(AXES[d][0] for d in dof)
        if "value" in entry:
            # Prescribed displacement (L2.2): the value is written, never dropped. float()
            # then repr() round-trips exactly; an int 1 is written 1.0 and reads back equal.
            value = float(entry["value"])
            curve, note = _curve_parts(entry)
            lines.append(
                f'    {{"target": "{entry["target"]}", "dof": {dof}, "value": {value!r}{curve}}},'
                f"  # prescribed displacement {value:g} mm in {labels}{note}"
            )
            continue
        comment = "fully fixed" if len(dof) == 3 else f"held in {labels} only"
        lines.append(
            f'    {{"target": "{entry["target"]}", "dof": {dof}}},'
            f"  # {comment}"
        )
    return lines


def _local_constraint_line(entry: dict, local_axes: Any) -> str:
    """G7.2.2.a: one CONSTRAINTS line of an entry that names a system of local axes: target, dof, the
    "value" and "curve" when it has them, then "system"; the comment names the system and the held
    (or driven) dofs in its own letters (x', y', z' or r, t, z), never in global x, y, z."""
    from solving import local_axes_options

    dof = entry["dof"]
    name = entry["system"]
    system = local_axes.get(name) if local_axes is not None else None
    words = local_axes_options.held_words(dof, system)
    curve, note = _curve_parts(entry)
    if "value" in entry:
        value = float(entry["value"])
        return (f'    {{"target": "{entry["target"]}", "dof": {dof}, "value": {value!r}{curve}, '
                f'"system": {_literal(name)}}},'
                f"  # prescribed displacement {value:g} mm in {words}, local axes {name}{note}")
    held = f"held in {words} (fully fixed)" if len(dof) == 3 else f"held in {words} only"
    return (f'    {{"target": "{entry["target"]}", "dof": {dof}, "system": {_literal(name)}}},'
            f"  # {held}, local axes {name}")


def _curve_parts(entry: dict) -> tuple[str, str]:
    """G8.2.2.b: the text an entry's "curve" adds inside its braces and to its comment, or two
    empty texts when the entry names no curve."""
    if "curve" not in entry:
        return "", ""
    return f', "curve": {_literal(entry["curve"])}', f", curve {entry['curve']}"


def _load_lines(loads: list[dict]) -> list[str]:
    """The per-entry lines of the LOADS list, as render_config() writes them. G8.2.2.b: the
    "curve" of an entry is written last, only when the entry has one."""
    lines: list[str] = []
    for entry in loads:
        curve, note = _curve_parts(entry)
        if entry["type"] == "force":
            vector = entry["vector"]
            axis = next((AXES[i + 1][0] for i, v in enumerate(vector) if v), "?")
            magnitude = next((v for v in vector if v), 0.0)
            offset = entry.get("offset")
            if offset and any(float(v) != 0.0 for v in offset):
                lines.append(
                    f'    {{"target": "{entry["target"]}", "type": "force", '
                    f'"vector": [{_num(vector[0])}, {_num(vector[1])}, {_num(vector[2])}], '
                    f'"offset": [{_num(offset[0])}, {_num(offset[1])}, {_num(offset[2])}]{curve}}},'
                    f"  # {abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}, "
                    f"offset {[round(v, 4) for v in offset]} mm from centroid{note}"
                )
            else:
                lines.append(
                    f'    {{"target": "{entry["target"]}", "type": "force", '
                    f'"vector": [{_num(vector[0])}, {_num(vector[1])}, {_num(vector[2])}]{curve}}},'
                    f"  # {abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}{note}"
                )
        else:
            lines.append(
                f'    {{"target": "{entry["target"]}", "type": "pressure", '
                f'"magnitude": {_num(entry["magnitude"])}{curve}}},'
                f"  # MPa, positive into the face{note}"
            )
    return lines


def _symmetry_lines(symmetry_plane: str) -> list[str]:
    """The SYMMETRY_PLANE assignment and its docstring, as render_config() writes them."""
    return [
        f'SYMMETRY_PLANE = "{symmetry_plane}"',
        '"""Declares the geometry, constraints and load are all symmetric about',
        f"this plane (the {symmetry_plane[0]}-{symmetry_plane[1]} plane, i.e. "
        f"{AXES_NOT_IN[symmetry_plane]} = 0). Checked, warning-only, after solving -",
        'see postprocessing/symmetry.py. A symmetric geometry with a deliberately',
        'asymmetric load must NOT declare this."""',
    ]


def _gravity_lines(gravity: dict) -> list[str]:
    """The GRAVITY assignment and its docstring, as render_config() writes them. `gravity` is
    the validated dict: "direction" (three numbers, written as given) and optional "g"
    (mm/s^2, written explicitly, default 9810.0). G8.2.2.b: its "curve" is written last, only
    when the block has one."""
    direction = ", ".join(_num(float(v)) for v in gravity["direction"])
    g = _num(float(gravity.get("g", 9810.0)))
    curve, _ = _curve_parts(gravity)
    return [
        f'GRAVITY = {{"direction": [{direction}], "g": {g}{curve}}}',
        '"""Self-weight: a body load on the whole part (the BODY element set), in the',
        "direction a free body would fall, with g in mm/s^2 (standard gravity is 9810,",
        "NOT 9.81). Needs the material's density. Not an entry in LOADS - see",
        'solving/gravity_options.py."""',
    ]


def centrifugal_lines(centrifugal: Any) -> list[str]:
    """G7.1.2.a: the CENTRIFUGAL assignment and its docstring, as render_config() writes them.
    `centrifugal` is a validated block (a CentrifugalOptions, or its raw dictionary, parsed here by
    solving.centrifugal_options.parse_centrifugal): the keys in the order speed, unit, axis_point,
    axis_direction, the unit in the spelling of centrifugal_options.UNITS, every number exact (_num)."""
    from solving import centrifugal_options

    options = (centrifugal if isinstance(centrifugal, centrifugal_options.CentrifugalOptions)
               else centrifugal_options.parse_centrifugal(centrifugal))
    point = ", ".join(_num(v) for v in options.axis_point)
    direction = ", ".join(_num(v) for v in options.axis_direction)
    return [
        f'CENTRIFUGAL = {{"speed": {_num(options.speed)}, "unit": "{options.unit}", '
        f'"axis_point": [{point}], "axis_direction": [{direction}]}}',
        '"""A centrifugal load: the whole part spins at "speed" (in "unit": rpm, rad/s or Hz) about',
        'the axis through "axis_point" (mm) along "axis_direction" (its unit vector is used). Needs',
        "the material's density. Not an entry in LOADS. fea run does not solve it in this version -",
        'see solving/centrifugal_options.py."""',
    ]


def _parsed_local_axes(local_axes: Any):
    """G7.2.2.a: a LocalAxesOptions as it is, or a raw validated block parsed
    (solving.local_axes_options.parse_local_axes)."""
    from solving import local_axes_options

    if isinstance(local_axes, local_axes_options.LocalAxesOptions):
        return local_axes
    return local_axes_options.parse_local_axes(local_axes)


def local_axes_lines(local_axes: Any) -> list[str]:
    """G7.2.2.a: the LOCAL_AXES assignment and its docstring, as render_config() writes them.
    `local_axes` is a validated block (a LocalAxesOptions, or its raw dictionary, parsed here by
    solving.local_axes_options.parse_local_axes): one line per system in the order given, the name in
    upper case, "type" first in the spelling of local_axes_options.SYSTEM_TYPES, then its two vectors,
    every number exact (_num)."""
    options = _parsed_local_axes(local_axes)
    lines = ["LOCAL_AXES = {"]
    for system in options.systems:
        first, second = system.keys
        lines.append(
            f'    {_literal(system.name)}: {{"type": "{system.type}", '
            f'"{first}": [{", ".join(_num(v) for v in system.first)}], '
            f'"{second}": [{", ".join(_num(v) for v in system.second)}]}},')
    lines += [
        "}",
        '"""Local axes: named systems that a CONSTRAINTS entry names with "system"; its dofs 1, 2, 3',
        "are then read in that system. Rectangular: x' along \"x_direction\", y' in the plane of",
        "\"x_direction\" and \"xy_direction\", z' = x' x y'. Cylindrical: r (radial), t (tangential)",
        "and z along \"axis_direction\", about the axis through \"axis_point\" (mm). fea run does not",
        'solve a run with local axes in this version - see solving/local_axes_options.py."""',
    ]
    return lines


def _literal(value: Any) -> str:
    """G8.2.2.b: a validated value of a load history (a text, a number, true or false, or a list
    or dict of these) as Python source that core.config_loader executes and ast.literal_eval reads
    back as the same value: texts in double quotes (json.dumps, ASCII), floats by repr."""
    import json

    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_literal(key)}: {_literal(item)}" for key, item in value.items()) + "}"
    raise PipelineError(f"Internal error: the load-history value {value!r} cannot be written into "
                        f"run_config.py. Nothing was written.")


HISTORY_POINTS_PER_LINE = 6
"""G8.2.2.b: the [time, factor] pairs of a table curve written on one line of CURVES."""


def history_block_lines(curves: dict | None, history: dict | None,
                        csv_sources: dict | None = None) -> list[str]:
    """
    G8.2.2.b: the CURVES and HISTORY assignments and their docstrings, as render_config() writes
    them for a validated load history (solving/history_options.py). Above CURVES, one comment line
    per curve whose points were read from a CSV file: "# curve <name>: points read at setup from
    <absolute path> (sha256 <hex>)" (no name the run reads). Each curve is one entry of CURVES, its
    keys in the order given; a table's points follow on lines of HISTORY_POINTS_PER_LINE pairs.
    HISTORY holds its keys in the order duration, output_count, response.
    """
    lines: list[str] = []
    if curves is not None:
        for name in curves:
            if csv_sources and name in csv_sources:
                lines.append(csv_comment_line(name, *csv_sources[name]))
        lines.append("CURVES = {")
        for name, spec in curves.items():
            head = ", ".join(f"{_literal(key)}: {_literal(item)}" for key, item in spec.items()
                             if key != "points")
            if "points" not in spec:
                lines.append(f"    {_literal(name)}: {{{head}}},")
                continue
            points = spec["points"]
            lines.append(f"    {_literal(name)}: {{{head}, \"points\": [")
            for start in range(0, len(points), HISTORY_POINTS_PER_LINE):
                lines.append("        " + ", ".join(_literal(point) for point in
                                                    points[start:start + HISTORY_POINTS_PER_LINE]) + ",")
            lines.append("    ]},")
        lines += [
            "}",
            '"""Load curves: each named curve gives the factor by which a load that names it',
            '("curve": "<name>" on a force, a pressure, GRAVITY or a prescribed displacement) is',
            "multiplied at each time of the load history; its shape and parameters are those of",
            "core/load_curves.py. A load without a curve is held at its full value for the whole",
            'history - see solving/history_options.py."""',
        ]
    if history is not None:
        if lines:
            lines.append("")
        body = ", ".join(f"{_literal(key)}: {_literal(history[key])}"
                         for key in ("duration", "output_count", "response") if key in history)
        lines += [
            f"HISTORY = {{{body}}}",
            '"""The load history: its duration (in the time unit of the curves), the number of',
            "evenly spaced output times asked (the corners and peaks of the curves are added to",
            "them; one step is solved per output time) and the optional response place, a tag. Set",
            "up and checked in this version; fea run does not solve a load history yet - see",
            'solving/history_options.py."""',
        ]
    return lines


def render_config(material: str,
                  constraints: list[dict], loads: list[dict],
                  project: str, run_name: str,
                  symmetry_plane: str | None = None,
                  analysis: dict | None = None,
                  validation_source: str | None = None,
                  gravity: dict | None = None,
                  curves: dict | None = None,
                  history: dict | None = None,
                  csv_sources: dict | None = None,
                  centrifugal: Any = None,
                  local_axes: Any = None) -> str:
    """
    Render a run_config.py from the answers given.

    Element size is deliberately NOT part of this file: it is owned
    exclusively by the Mesh (Create/Edit) menu's own per-run state
    (meshing/mesh_run_state.py), not by run setup/editing - see
    cli.py's project_menu for that flow. A run's mesh must already
    exist, built through that menu, before this run can be solved.

    Args:
        analysis: Optional dict with "nlgeom": True to write an ANALYSIS
            block. None, or a dict with nlgeom not True, writes nothing -
            the config produced is byte-identical to before this parameter
            existed.
        validation_source: Optional source text of an existing run's
            VALIDATION assignment, carried across an edit unchanged. None
            writes the explanatory "absent" comment, byte-identical to before
            this parameter existed.
        gravity: Optional validated GRAVITY dict ({"direction": [...], "g": ...}),
            written as a GRAVITY block after LOADS/SYMMETRY_PLANE. None writes
            nothing - the config produced is byte-identical to before this
            parameter existed.
        curves, history, csv_sources: G8.2.2.b, an optional validated load history
            (history_block_lines), written after GRAVITY. None writes nothing - the
            config produced is byte-identical to before these parameters existed.
        centrifugal: G7.1.2.a, an optional validated centrifugal load (centrifugal_lines),
            written as a CENTRIFUGAL block after GRAVITY and before the load history. None
            writes nothing - the config produced is byte-identical to before this parameter
            existed.
        local_axes: G7.2.2.a, an optional validated LOCAL_AXES block (local_axes_lines), written
            after CENTRIFUGAL and before the load history; the CONSTRAINTS entries that name a
            system carry it (_constraint_lines). None writes nothing - the config produced is
            byte-identical to before this parameter existed.
    """
    lines = [
        '"""',
        f"{project} - {run_name}",
        "",
        "Written by the guided setup. This is an ordinary configuration file:",
        "edit it directly whenever that is quicker than answering questions again.",
        "",
        f"Units are {cfg.UNIT_SYSTEM} throughout - lengths in mm, forces in N,",
        "stresses and pressures in MPa.",
        '"""',
        "",
        f'MATERIAL = "{material}"',
        "",
        "CONSTRAINTS = [",
    ]

    # G7.2.2.a: the call without local axes is the call it has always been
    lines += (_constraint_lines(constraints) if local_axes is None
              else _constraint_lines(constraints, local_axes=_parsed_local_axes(local_axes)))

    lines += [
        "]",
        '"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid',
        'elements have no rotation, so a full clamp is all three."""',
        "",
        "LOADS = [",
    ]

    lines += _load_lines(loads)

    lines += ["]"]

    if symmetry_plane:
        lines += [""] + _symmetry_lines(symmetry_plane)

    if gravity:
        lines += [""] + _gravity_lines(gravity)

    if centrifugal is not None:
        lines += [""] + centrifugal_lines(centrifugal)

    if local_axes is not None:
        lines += [""] + local_axes_lines(local_axes)

    if curves is not None or history is not None:
        lines += [""] + history_block_lines(curves, history, csv_sources)

    if analysis and analysis.get("type") == "modal":
        # G5.1.2.a: a modal block (validated before; it carries no nlgeom, plasticity or strain)
        lines += [""] + modal_block_lines(analysis)
    elif analysis and analysis.get("type") == "buckling":
        # G5.2.2.a: a buckling block (validated before; it carries "modes" only)
        lines += [""] + buckling_block_lines(analysis)
    elif analysis and analysis.get("strain") and analysis.get("plasticity"):
        # O1.1: refused in this slice (analysis_options.parse_analysis refuses it too); never written
        # as a plastic block with the strain key silently dropped.
        raise PipelineError("ANALYSIS 'strain' is not supported together with plasticity in this "
                            "slice. Nothing was written.")
    if analysis and analysis.get("plasticity") and analysis.get("nlgeom"):
        # D12 (2026-10-05): lifted. Both flags together use the dedicated
        # NL_PLASTIC_* increment schedule (solving/pygccx_builder.py,
        # core/pipeline_config.py) - see validate_bar_plastic_finite_strain.
        max_increments = analysis.get("max_increments", 100)
        lines += [
            "",
            f'ANALYSIS = {{"plasticity": True, "nlgeom": True, '
            f'"max_increments": {max_increments}}}',
            '"""Plasticity together with large deflection (geometric nonlinearity):',
            "the material yields and hardens along its own stress-strain curve AND",
            "the solver accounts for the part's changing shape as it deforms (D12).",
            "Uses a dedicated increment schedule, tighter than plasticity alone -",
            "see core/pipeline_config.py's NL_PLASTIC_INITIAL_INCREMENT. Still not",
            "supported together with an offset (eccentric) force load, a pressure",
            "load, or a symmetry plane - the run is refused rather than risk an",
            'unvalidated combination."""',
        ]
    elif analysis and analysis.get("plasticity"):
        max_increments = analysis.get("max_increments", 100)
        lines += [
            "",
            f'ANALYSIS = {{"plasticity": True, "max_increments": {max_increments}}}',
            '"""Plasticity: the material yields and then hardens along the stress-strain',
            "curve in its own definition (core/materials/library), instead of staying",
            "purely elastic. Required when the material has a plasticity curve, and",
            "refused when it has none. Combined with large deflection, this uses a",
            "dedicated increment schedule - see core/pipeline_config.py. Not yet",
            "supported together with an offset (eccentric) force load, a pressure",
            "load, or a symmetry plane - the run is refused rather than risk an",
            'unvalidated combination."""',
        ]
    elif analysis and (analysis.get("nlgeom") or analysis.get("strain")):
        lines += [""] + analysis_block_lines(analysis)

    if validation_source is not None:
        lines += ["", validation_source, ""]
    else:
        lines += [
            "",
            "# VALIDATION is optional. It compares the result against a known answer and",
            "# fails the run if they disagree. There is no known answer for a real part,",
            "# so it is absent here - see the bundled example projects for how it is used.",
            "",
        ]
    if analysis and (analysis.get("nlgeom") or analysis.get("strain")):
        # Mentioned only on a run that actually wrote an ANALYSIS block above -
        # a run with none gets a config byte-identical to before this feature
        # existed, including this trailing comment text.
        lines += [*analysis_trailer_lines(analysis), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def setup_run(project_dir: Path, run_name: str | None = None,
              edit: bool = False, verbose: bool = False) -> Path:
    """
    Ask what each tagged entity does and write a run configuration (see
    _setup_run). The Gmsh reference window opened for the session is closed
    when the setup ends by ANY route - completion, "/b" or "/q" out to the
    menu, an error, Ctrl-C - and only that window: the process this call
    started, never one that was already open.
    """
    from core.fs_safety import remove_tree
    from viewing import native_gmsh

    global _chain_geometry

    launched: list = []
    created: list = []
    _chain_geometry = _geometry_opener(project_dir)
    try:
        # Every prompt of the chain offers /g, the review prompt of a Gmsh tag pick included.
        with prompts.geometry_offered(_chain_geometry):
            return _setup_run(project_dir, run_name, edit, verbose, launched, created)
    finally:
        _chain_geometry = None
        for process in launched:
            native_gmsh.close_launched(process)
        # A new run folder made for a Gmsh tag pick is removed again unless the run was
        # written (cancel, "/b" out, an error): no half-made run is left behind.
        for folder in created:
            if folder.is_dir() and not run_layout.config_file(folder).exists():
                remove_tree(folder, allowed_root=folder.parent, best_effort=True)


def _setup_run(project_dir: Path, run_name: str | None, edit: bool, verbose: bool,
               launched: list, created: list) -> Path:
    """
    Ask what each tagged entity does and write a run configuration.

    Args:
        edit: When True and run_name names an existing run, every question
            defaults to that run's OWN CURRENT value instead of a generic
            default - pressing Enter on every question reproduces the run
            unchanged. Requires run_name to be given; editing "the next new
            run" has no existing configuration to read defaults from.
        verbose: When True, the offset sanity-check warning's full text
            prints to the console (in addition to always being logged to
            this project's setup.log) instead of a short notice only.

    Tags live inside each run. A new run is asked, right after its name, where its tags come
    from: the previous run's tags are replicated (the default) or the run starts with new
    tags picked in Gmsh. A new run folder made for such a pick is listed in `created` so the
    wrapper can remove it again if the setup does not finish.

    Returns:
        Path to the written run_config.py.
    """
    project_dir = Path(project_dir)
    project = project_dir.name
    state: dict[str, Any] = {}

    existing_config = None
    existing_modal = None     # G5.1.3.c: the parsed ANALYSIS of a modal run being edited
    existing_buckling = None  # G5.2.3.a2: the parsed ANALYSIS of a buckling run being edited
    history_edit = False      # G8.2.3.b1: the edit of a run that holds CURVES or HISTORY
    carried = None
    tags_run_dir = None       # the run folder whose manifest is read for the tag questions
    tags_choice = None        # "replicate", "new", "own" (an existing run) or None (edit)
    tags_source = None        # the run the tags were replicated from, or "new"
    if edit:
        if not run_name:
            raise PipelineError(
                "Editing requires an existing run name - there is nothing to "
                "load defaults from otherwise."
            )
        tags_run_dir = run_layout.require_existing_run(
            project_dir, run_name, "Nothing to edit. Use the plain setup flow to create it first.")
        run_layout.require_current_layout(tags_run_dir)
        # One writer per run (GM.4.2.a): a run another process writes into is not edited; refused
        # here, before the first question (RunLocked is a PipelineError), nothing changed.
        run_lock.refuse_if_locked(tags_run_dir)
        existing_path = run_layout.config_file(tags_run_dir)
        existing_config = load_config_module(existing_path, "existing_run_config")
        # G8.2.3.b1 (E1, A5): a run that holds a load history (CURVES or HISTORY) is edited with the
        # questions of a new load-history run (G8.2.3.a), the run's answers as the defaults; what
        # those questions cannot change (history_problems' other branches: a validation block,
        # plasticity, nlgeom, a symmetry plane, a modal or buckling type, ...) is refused HERE,
        # before any other check and before the first question, in one line; nothing is written.
        history_edit = history_options.has_history(getattr(existing_config, "CURVES", None),
                                                   getattr(existing_config, "HISTORY", None))
        if history_edit:
            problem = _history_edit_problem(existing_config, list(fingerprint.load_manifest(
                run_layout.require_manifest(tags_run_dir))["tags"]))
            if problem:
                raise PipelineError(f"The load history in {existing_path} is not valid ({problem}) - "
                                    f"fix it by hand before editing this run. Nothing was written.")
        elif history_options.uses_history(None, None, getattr(existing_config, "LOADS", None),
                                          getattr(existing_config, "CONSTRAINTS", None),
                                          getattr(existing_config, "GRAVITY", None)):
            # G8.2.3.b1 round 2 (ROUND2.md R2-1, CRITIC_WORK C-1): a load, support or gravity that
            # names a "curve" while the run holds no CURVES and no HISTORY is refused HERE, before
            # the first question, in one line, in the rule module's own words: the static, modal
            # and buckling questions carry no curve, so their write would drop it in silence.
            found = history_options.history_problems(
                curves=None, history=None, loads=getattr(existing_config, "LOADS", None),
                constraints=getattr(existing_config, "CONSTRAINTS", None),
                gravity=getattr(existing_config, "GRAVITY", None),
                analysis=getattr(existing_config, "ANALYSIS", None),
                validation=getattr(existing_config, "VALIDATION", None),
                symmetry_plane=getattr(existing_config, "SYMMETRY_PLANE", None),
                tag_names=list(fingerprint.load_manifest(
                    run_layout.require_manifest(tags_run_dir))["tags"]))
            problem = " ".join(message for _, message in found)
            raise PipelineError(f"The load history in {existing_path} is not valid ({problem}) - "
                                f"fix it by hand before editing this run. Nothing was written.")
        # G5.1.3.c: a modal run is edited with the questions of a new modal run (its supports,
        # material, modes and range, each with the run's current answer as the default); its block
        # is read once, here, and a block the rules refuse stops the edit before any question.
        # G5.2.3.a2: a buckling run likewise, with the questions of a new buckling run (G5.2.3.a).
        # Any other type word but "static" is still refused here, before the first question, with
        # the line of config_patch.analysis_type_refusal (G5.1.2.a).
        from tagging import config_patch
        existing_raw_analysis = getattr(existing_config, "ANALYSIS", None)
        if (analysis_options.is_modal(existing_raw_analysis)
                or analysis_options.is_buckling(existing_raw_analysis)):
            try:
                parsed = analysis_options.parse_analysis(existing_raw_analysis)
            except PipelineError as exc:
                raise PipelineError(
                    f"ANALYSIS in {existing_path} is not valid ({exc}) - fix it by hand before "
                    f"editing this run. Nothing was written."
                ) from exc
            if analysis_options.is_modal(existing_raw_analysis):
                existing_modal = parsed
                state["analysis_type"] = analysis_options.MODAL
                state["frequency_range"] = existing_modal.frequency_range
            else:
                existing_buckling = parsed
                state["analysis_type"] = analysis_options.BUCKLING
        else:
            type_refusal = config_patch.analysis_type_refusal(existing_raw_analysis)
            if type_refusal:
                raise PipelineError(type_refusal)
        try:
            parse_gravity(getattr(existing_config, "GRAVITY", None))
        except PipelineError as exc:
            raise PipelineError(
                f"GRAVITY in {existing_path} is not valid ({exc}) - fix it by hand before "
                f"editing this run. Nothing was written."
            ) from exc
        # Read BEFORE any question is asked: an unsafe block stops the edit
        # here, with the file untouched, rather than after a full session.
        carried = _extract_validation(existing_path)
        # G5.2.2.b3 (B1): the guided questions keep ONE role per tag. What they cannot keep or
        # would write back otherwise (a prescribed displacement they cannot express, two entries on
        # a tag, a support in two directions, a force along two axes, ...; on a buckling run also
        # what no question of it can change: G5.2.3.a2 E3) stops the edit HERE, before the first
        # question, in one line, nothing written: ONE function for the static, modal and buckling
        # edits, which reads the run's own tags (the manifest) for the roles each tag is offered.
        edit_type = (analysis_options.MODAL if existing_modal is not None
                     else analysis_options.BUCKLING if existing_buckling is not None
                     else analysis_options.STATIC)
        problem = _guided_edit_problem(
            existing_config, edit_type, carried[1] if carried is not None else None,
            fingerprint.load_manifest(run_layout.require_manifest(tags_run_dir))["tags"],
            history=history_edit)
        if problem:
            raise PipelineError(f"Run '{run_name}': {problem}")

    print()
    print("=" * 66)
    print(f"  {'EDIT RUN' if edit else 'SET UP A RUN'}  -  {project}"
          + (f" / {run_name}" if edit else ""))
    print("=" * 66)

    if not edit:
        # The run name comes first, then the analysis type (G5.1.3.a; Enter = static), then where
        # its tags come from (the recon found the tags were loaded before the name was known).
        previous = run_record.previous_run(project_dir, warn=print)

        def chosen_name() -> str:
            return run_name if run_name is not None else state["run_name"]

        def keeps_own_tags(name: str) -> bool:
            folder = run_layout.run_root(project_dir, name)
            return folder.is_dir() and not run_record.is_leftover_run_folder(folder)

        def say_new_tags() -> None:
            print()
            print("      This project has no earlier run to take tags from, so this run")
            print("      starts with new tags: you pick them in Gmsh next.")

        def pick_new_tags(name: str) -> None:
            """The run folder made for new tags (removed again by the wrapper if the setup does
            not finish), then the Gmsh pick into it."""
            problem = check_directory_name(name)
            if problem is not None:
                raise PipelineError(f"Invalid run name {name!r}: {problem}.")
            run_record.remove_leftover_run_folder(project_dir, name)
            folder = run_layout.run_root(project_dir, name)
            folder.mkdir(parents=True)
            created.append(folder)
            from tagging import interactive
            interactive.tag_interactively(project_dir, folder)
            state["picked_for"] = name

        def run_name_step(_state: dict):
            if run_name is not None:
                return prompts.SKIP
            existing_names = {p.name for p in run_layout.run_folders(project_dir)}
            index = 1
            while f"run_{index:02d}" in existing_names:
                index += 1
            # A leftover folder (only a setup folder, or nothing) is not a taken name: it is
            # removed when its name is used (run_record.remove_leftover_run_folder).
            existing_run_names = run_record.taken_run_names(project_dir)
            state["run_name"] = ask_valid_name(
                ask_text,
                "Name for this run",
                default=state.get("run_name", f"run_{index:02d}"),
                existing=existing_run_names,
            )

        def pick_without_terminal_step(_state: dict):
            """G5.1.3.a: a run whose tags will be new because the project has no earlier run, and
            no terminal on standard input: the pick is started HERE, before the type question, so
            the click tool's own refusal ("needs a terminal", or its other refusals) ends the set-up
            before any other question is asked. Never a question itself (stepping back passes over
            it); at a terminal the pick comes after the prelude, as before."""
            from tagging import interactive
            name = chosen_name()
            if (previous is not None or keeps_own_tags(name) or state.get("picked_for") == name
                    or interactive._stdin_is_terminal()):
                return prompts.SKIP
            say_new_tags()
            pick_new_tags(name)
            return prompts.SKIP

        def analysis_type_step(_state: dict):
            """G5.1.3.a: static (the default; every later question as before) or modal.
            G5.2.3.a: or buckling (A1), the third answer. G8.2.3.a: or a static run with a load
            history (A1), the fourth answer, after the three that stand (Enter stays static)."""
            options = [
                (analysis_options.STATIC,
                 "static  -  supports and loads: displacements and stresses (the standard analysis)"),
                (analysis_options.MODAL,
                 "modal  -  natural frequencies and mode shapes of the supported part (no loads)"),
                (analysis_options.BUCKLING, BUCKLING_TYPE_LABEL),
                (HISTORY_TYPE, HISTORY_TYPE_LABEL),
            ]
            keys = [k for k, _ in options]
            previous = state.get("analysis_type")
            default = keys.index(previous) + 1 if previous in keys else 1
            state["analysis_type"] = ask_choice(ANALYSIS_TYPE_QUESTION, options, default=default)

        def tags_step(_state: dict):
            name = chosen_name()
            if keeps_own_tags(name):
                state["tags"] = "own"       # an existing run keeps its own tags
                return prompts.SKIP
            if state.get("picked_for") == name:
                state["tags"] = "new"       # picked already (pick_without_terminal_step)
                return prompts.SKIP
            if previous is None:
                say_new_tags()
                state["tags"] = "new"
                return prompts.SKIP
            options = [
                ("replicate", f"Replicate the tags of {previous}"),
                ("new", "New tags - start blank and pick them in Gmsh"),
            ]
            default = 2 if state.get("tags") == "new" else 1
            print()
            state["tags"] = ask_choice("Where do this run's tags come from?", options,
                                       default=default)

        prompts.run_chain([run_name_step, pick_without_terminal_step, analysis_type_step,
                           tags_step], state)
        if run_name is None:
            run_name = state["run_name"]
        tags_choice = state["tags"]
        new_run_dir = run_layout.run_root(project_dir, run_name)
        if tags_choice == "own":
            tags_run_dir = new_run_dir
        elif tags_choice == "replicate":
            tags_run_dir = run_layout.run_root(project_dir, previous)
            tags_source = previous
        else:
            if state.get("picked_for") != run_name:
                pick_new_tags(run_name)
            tags_run_dir = new_run_dir
            tags_source = run_record.TAGS_NEW
    modal = state.get("analysis_type") == analysis_options.MODAL
    # G5.2.3.a: a NEW buckling run; G5.2.3.a2: or the edit of a buckling run (the same steps, the
    # run's own answers as the defaults)
    buckling = state.get("analysis_type") == analysis_options.BUCKLING
    # G8.2.3.a: a NEW static run with a load history (the static roles; no symmetry plane, large
    # deflection, plastic material or known-answer check; then the history questions)
    # G8.2.3.b1: or the edit of a run that holds one (the same steps, the run's answers as defaults)
    history_run = state.get("analysis_type") == HISTORY_TYPE or history_edit
    # G5.2.3.a2 (A2): an edited buckling run whose VALIDATION names buckling_euler_column gets the
    # case's rule in place (after the roles, at the factor count), as the modal edit does its case
    buckling_case = (buckling and carried is not None
                     and analysis_options.names_buckling_case(carried[1]))

    manifest = fingerprint.load_manifest(run_layout.require_manifest(tags_run_dir))
    entries = manifest["tags"]
    if edit:
        print(f"  {len(entries)} tagged entities. Current values are shown as")
        print("  defaults - press Enter to keep them, or type a new value.")
        if modal:
            print(f"  {MODAL_SUPPORT_RULE}")      # G5.1.3.c: the rule of the new modal run
        if buckling:
            for line in BUCKLING_RULE:            # G5.2.3.a2: the two lines of the new buckling run
                print(f"  {line}")
            if buckling_case:
                for line in BUCKLING_CASE_LINE:   # G5.2.3.a2 (the Owner's Eye E-6)
                    print(f"  {line}")
        if history_edit:
            print(f"  {HISTORY_EDIT_LINE}")       # G8.2.3.b1 (A7, E-6)
    else:
        print(f"  {len(entries)} tagged entities. For each one, say what it does.")
        if modal:
            print(f"  {MODAL_SUPPORT_RULE}")      # G5.1.3.a (E-4): the rule before the questions
        if buckling:
            for line in BUCKLING_RULE:            # G5.2.3.a (A5): the two lines before the questions
                print(f"  {line}")
        print("  Press Enter to take the default shown in brackets.")

    # A visual reference alongside the text questions below, showing every
    # tagged face and edge already named and coloured - the same view
    # `fea view <project> --tags` shows on its own. This is read-only: it is
    # never clicked or driven from here, only rotated and looked at while
    # answering. If it cannot be opened for any reason, setup carries on
    # with text only - a missing visual aid should never block writing a
    # run configuration, which is the part that actually matters.
    step_files = sorted(
        p for p in (project_dir / "geometry").glob("*")
        if p.suffix.lower() in (".step", ".stp")
    )
    if step_files and tags_choice != "new" and prompts.stdin_is_terminal():
        # (Not after a fresh Gmsh pick: those tags were just on screen. Not without a terminal:
        # no one is there to look at a window; nothing is printed about it.)
        try:
            from viewing import gmsh_viewer
            process = gmsh_viewer.view_geometry(
                step_path=step_files[0],
                run_dir=tags_run_dir,
                show_tags=True,
                show_labels=False,
                background=True,
            )
            if process is not None:
                launched.append(process)
        except Exception as exc:  # noqa: BLE001 - a visual aid is never load-bearing
            log.warning("Could not open the tagged-geometry view: %s", exc)
            print(f"\n  (Continuing with text only - could not open the geometry "
                  f"view: {exc})\n")

    # ------------------------------------------------------------------ chain
    # The questions run as an ordered chain with an answer history (see
    # core.prompts.run_chain): "/b" steps back one question with the earlier
    # answer shown as the default, "/b" at the first question and "/q"
    # anywhere cancel. Nothing is written until the final confirmation below.
    existing_plane = getattr(existing_config, "SYMMETRY_PLANE", None) if existing_config else None
    log_lines: list[str] = []
    available = material_loader.available_materials()

    def collect() -> tuple[list[dict], list[dict]]:
        constraints: list[dict] = []
        loads: list[dict] = []
        for name in sorted(entries):
            role = _entity_role_from_state(state, name)
            if role is None:
                continue
            if role["kind"] == "constraint":
                entry = {"target": name, "dof": role["dof"]}
                if "value" in role:
                    entry["value"] = role["value"]
                constraints.append(entry)
            else:
                loads.append({"target": name, **{k: v for k, v in role.items() if k != "kind"}})
        return constraints, loads

    def current_symmetry_plane() -> str | None:
        choice = state.get("symmetry", "none")
        return choice if choice != "none" else None

    def current_run_name() -> str:
        return run_name if run_name is not None else state["run_name"]

    def current_gravity() -> dict | None:
        """The run's gravity as answered ({"direction": [...], "g": ...}) or None."""
        if state.get("gravity_use") != "yes":
            return None
        return {"direction": list(state["gravity_dir"]), "g": float(state["gravity_g"])}

    def current_gravity_options():
        return parse_gravity(current_gravity())

    # ---------------------------------------------------------------- gravity
    # Three chain steps (the yes/no, the direction, g) so that "/b" steps back one question at a
    # time, as it does for the questions of a tag; the run-level question stands outside the
    # per-entity chain, after every tag has been asked and before the "no loads" check.
    existing_gravity = getattr(existing_config, "GRAVITY", None) if existing_config else None
    gravity_axes = [
        (f"{sign}{axis}", [(1 if sign == "+" else -1) if k == index else 0 for k in range(3)])
        for index, axis in enumerate("xyz") for sign in ("+", "-")
    ]

    def previous_gravity():
        """The earlier answer if there is one (stepping back), else the file's, else None."""
        if "gravity_use" in state:
            return current_gravity()
        return existing_gravity

    def gravity_use_step(_state: dict):
        print()
        print("      Self-weight is a load on the whole part; it needs the material's density.")
        state["gravity_use"] = ask_choice(
            "Include the part's own weight (gravity)?",
            [("no", "No"), ("yes", "Yes - the part's own weight acts on it")],
            default=2 if previous_gravity() is not None else 1,
        )

    def gravity_direction_step(_state: dict):
        if state.get("gravity_use") != "yes":
            return prompts.SKIP
        before = state.get("gravity_dir")
        if before is None and existing_gravity is not None:
            before = list(existing_gravity["direction"])
        options = [(name, f"{name}  (the part is pulled toward {name})") for name, _ in gravity_axes]
        default = None
        keep = None
        if before is not None:
            norm = sum(float(c) ** 2 for c in before) ** 0.5
            unit = [float(c) / norm for c in before]
            match = [i for i, (_, vec) in enumerate(gravity_axes)
                     if all(abs(unit[k] - vec[k]) < 1e-12 for k in range(3))]
            if match:
                default = match[0] + 1
            else:
                keep = list(before)
                options.append(("keep", "Keep the direction already in the file ("
                                + ", ".join(f"{float(v):g}" for v in keep) + ")"))
                default = len(options)
        print()
        print("      Which way does the part fall? Check this against YOUR model's axes -")
        print("      there is no default for a new run, because a guessed direction would")
        print("      give a confident wrong result.")
        choice = ask_choice("Which direction does gravity act in?", options, default=default)
        state["gravity_dir"] = keep if choice == "keep" else dict(gravity_axes)[choice]

    def gravity_g_step(_state: dict):
        if state.get("gravity_use") != "yes":
            return prompts.SKIP
        default = state.get("gravity_g")
        if default is None:
            default = (existing_gravity or {}).get("g", 9810.0)
        while True:
            g = ask_number(
                "Gravity g in mm/s^2 (standard gravity is 9810, NOT 9.81)",
                default=default, allow_negative=False)
            try:
                parse_gravity({"direction": state["gravity_dir"], "g": float(g)})
            except PipelineError as exc:
                print(f"      {exc}")
                continue
            break
        state["gravity_g"] = float(g)

    def gravity_validation_step(_state: dict):
        if carried is None:
            return prompts.SKIP
        _constraints, loads = collect()
        refusal = gravity_validation_refusal(carried[1], current_gravity_options(), loads)
        if refusal:
            raise PipelineError(
                f"{refusal} (A guided edit keeps the VALIDATION block unchanged: edit "
                f"VALIDATION in run_config.py by hand first, or keep the gravity setting.) "
                f"Nothing was written."
            )
        return prompts.SKIP

    def check_roles_step(_state: dict):
        constraints, loads = collect()
        if not constraints:
            raise PipelineError(
                "No constraints were set. An unconstrained part can drift freely and the "
                "solver will report a singular stiffness matrix. At least one entity must "
                "be held."
            )
        # The shared predicate (solving.gravity_options.has_any_load): gravity counts.
        if not has_any_load(loads, current_gravity_options(), constraints):
            # "Nothing was written." only here, at the guided site: NO_LOADS_TEXT itself is also raised at
            # run time (pygccx_builder, setup_config), where a run folder may exist, and tests assert it.
            raise PipelineError(
                f"{NO_LOADS_TEXT} No loads were set. With nothing pushing on it, every "
                f"displacement would be zero. Nothing was written."
            )
        return prompts.SKIP

    # --------------------------------------------------------------- material
    def material_step(_state: dict):
        default = 1
        previous = state.get("material")
        if previous is None and existing_config is not None:
            previous = getattr(existing_config, "MATERIAL", None)
        if previous in available:
            default = available.index(previous) + 1
        state["material"] = ask_choice(
            "Which material?", [(m, m) for m in available], default=default,
        )

    def gravity_material_step(_state: dict):
        """Asked after BOTH the gravity answer and the material: a gravity run needs a
        material with a density (load_material also refuses an out-of-range one, e.g. the
        kg/m^3 figure 7850), and gravity cannot be combined with a pressure load."""
        gravity = current_gravity_options()
        constraints, loads = collect()
        # A prescribed displacement (a constraint with a "value") always reaches the check, with
        # or without gravity (L2.2-C2a2); a run without either keeps the old early skip.
        if gravity is None and not displacement_options.has_valued_entry(constraints):
            return prompts.SKIP
        try:
            if gravity is not None:
                material_loader.require_density(material_loader.load_material(state["material"]))
            analysis_options.refuse_unsupported(
                analysis_options.parse_analysis(None), loads, current_symmetry_plane(), gravity,
                constraints)
        except PipelineError as exc:
            raise PipelineError(f"{exc} Nothing was written.") from exc
        return prompts.SKIP

    # ------------------------------------------------------------ symmetry
    symmetry_options = [
        ("none", "None - do not check"),
        ("XY", "XY plane (mirrors z)"),
        ("YZ", "YZ plane (mirrors x)"),
        ("XZ", "XZ plane (mirrors y)"),
    ]

    def symmetry_step(_state: dict):
        default = 1
        previous = state.get("symmetry", existing_plane)
        if previous in ("XY", "YZ", "XZ"):
            default = [k for k, _ in symmetry_options].index(previous) + 1
        print()
        print("      Only declare this if the geometry, constraints AND load are all")
        print("      genuinely symmetric about the chosen plane - an asymmetric load on")
        print("      symmetric geometry is a legitimate case and must stay 'none'.")
        state["symmetry"] = ask_choice(
            "Is this run symmetric about a plane?", symmetry_options, default=default,
        )
        constraints, loads = collect()
        if displacement_options.has_valued_entry(constraints) and current_symmetry_plane():
            # R1: a prescribed displacement is refused with a symmetry plane (the later checks
            # of this chain read the plane only when large deflection is asked).
            try:
                analysis_options.refuse_unsupported(
                    analysis_options.parse_analysis(None), loads, current_symmetry_plane(),
                    current_gravity_options(), constraints)
            except PipelineError as exc:
                raise PipelineError(f"{exc} Nothing was written.") from exc

    # ------------------------------------------------------ large deflection
    existing_analysis = getattr(existing_config, "ANALYSIS", None) if existing_config else None
    # O1.1: an edit CARRIES a run's strain key (nlgeom_step) so that Edit values never drops it
    # silently; strain_step below asks the question, after the material and large deflection are known.
    carried_strain = isinstance(existing_analysis, dict) and existing_analysis.get("strain") is True

    def nlgeom_step(_state: dict):
        material = state["material"]
        constraints, loads = collect()
        symmetry_plane = current_symmetry_plane()
        previous = state.get("nlgeom")
        if previous is None:
            previous = "yes" if (existing_analysis and existing_analysis.get("nlgeom")) else "no"
        nlgeom_default = 2 if previous == "yes" else 1

        # A material with a plasticity curve is solved as plastic, always: it
        # must never be solved as if elastic, so there is no option to decline.
        # Large deflection IS offered together with plasticity (D12,
        # 2026-10-05) - see solving/analysis_options.py. Loading the material
        # here also refuses a broken or unit-mismatched material file at setup
        # instead of at run time.
        material_is_plastic = material_loader.has_plasticity(
            material_loader.load_material(material)
        )
        if material_is_plastic:
            print()
            print(f"      Material '{material}' has a plasticity curve, so this run is set up")
            print("      as a plastic analysis (the material yields and hardens).")
            nlgeom_choice = ask_choice(
                "Should this analysis also allow for large deflection?",
                [("no", "No - plasticity only (small deflections)"),
                 ("yes", "Yes - plasticity together with large deflection (D12)")],
                default=nlgeom_default,
            )
            if carried_strain:
                raise PipelineError(
                    "This run has the strain output on (ANALYSIS 'strain'), which is not supported "
                    "together with plasticity in this slice. Nothing was written.")
            candidate = {"plasticity": True,
                         "max_increments": _carried_max_increments(existing_analysis)}
            if nlgeom_choice == "yes":
                candidate["nlgeom"] = True
            try:
                plastic_options = analysis_options.parse_analysis(candidate)
                analysis_options.check_material_matches_analysis(
                    plastic_options, material, True
                )
                analysis_options.refuse_unsupported(
                    plastic_options, loads, symmetry_plane, current_gravity_options(),
                    constraints)
            except PipelineError as exc:
                raise PipelineError(f"{exc} Nothing was written.") from exc
            state["nlgeom"] = nlgeom_choice
            state["analysis"] = candidate
            return
        while True:
            nlgeom_choice = ask_choice(
                "Should this analysis allow for large deflection?",
                [("no", "No - small deflections only (the standard analysis)"),
                 ("yes", "Yes - Geometric Nonlinearity - the part bends or rotates enough that its shape changes noticeably")],
                default=nlgeom_default,
            )
            if nlgeom_choice == "no":
                state["nlgeom"], state["analysis"] = "no", ({"strain": True} if carried_strain else None)
                return
            candidate = {"nlgeom": True, "max_increments": _carried_max_increments(existing_analysis, 100)}
            if carried_strain:
                candidate["strain"] = True
            try:
                analysis_options.refuse_unsupported(
                    analysis_options.parse_analysis(candidate), loads, symmetry_plane,
                    current_gravity_options(), constraints
                )
            except PipelineError as exc:
                print()
                print(f"  {exc}")
                nlgeom_default = 1
                continue
            state["nlgeom"], state["analysis"] = "yes", candidate
            return

    # ------------------------------------------------------------------ strain
    def _strain_unsupported_reasons(loads: list[dict], symmetry_plane: str | None,
                                    gravity: Any) -> list[str]:
        """What keeps the strain output from being offered. Not measured with O1.1 (PK-18): a
        symmetry plane, a pressure load and an offset (eccentric) force load; GRAVITY is added by the
        Builder because no strain run with gravity was measured either (INFERRED from the O1.1 test
        list, not a measured defect). Plasticity is refused by analysis_options.parse_analysis and is
        handled by the caller."""
        reasons: list[str] = []
        if gravity is not None:
            reasons.append("GRAVITY (self-weight)")
        if symmetry_plane:
            reasons.append(f"a symmetry plane ({symmetry_plane})")
        if any(entry.get("type") == "pressure" for entry in loads):
            reasons.append("a pressure load")
        if any(entry.get("type") == "force" and entry.get("offset") for entry in loads):
            reasons.append("an offset (eccentric) force load")
        return reasons

    def strain_step(_state: dict):
        """O1.1: one guided question for the strain output (ANALYSIS "strain": True). Default NO, so
        every run that answers with Enter writes the same run_config.py and .inp as before. Asked
        after the material (nlgeom_step has decided plasticity) and after large deflection. A plastic
        run is not asked (strain is refused with plasticity); a run with a symmetry plane, a pressure
        load or an offset force is not asked either and says why, loudly: those combinations were not
        measured with the strain output. An edit of a run that already has the key keeps it (the
        question defaults to yes there), with a warning for those combinations."""
        analysis = state["analysis"]
        if analysis and analysis.get("plasticity"):
            print()
            print("  The strain output is not offered for a run with a plastic material: it is not "
                  "supported together with plasticity, so it is refused rather than risk a wrong answer.")
            return prompts.SKIP
        _constraints, loads = collect()
        reasons = _strain_unsupported_reasons(loads, current_symmetry_plane(), current_gravity_options())
        if reasons:
            print()
            if carried_strain:
                print(f"  WARNING: this run's strain output is kept, but it has not been checked "
                      f"together with {' or '.join(reasons)}.")
                return prompts.SKIP
            print(f"  The strain output is not offered for a run with {' or '.join(reasons)}: that "
                  f"combination has not been checked, so it is refused rather than risk a wrong answer.")
            return prompts.SKIP
        previous = state.get("strain")
        if previous is None:
            previous = "yes" if carried_strain else "no"
        choice = ask_choice(
            "Should the results also include the strain?",
            [("no", "No - stresses and displacements only (the standard output)"),
             ("yes", "Yes - also write the strain, the equivalent strain and the maximum shear "
                     "(a numerical request: the strain output is not validated)")],
            default=2 if previous == "yes" else 1,
        )
        state["strain"] = choice
        updated = dict(analysis) if analysis else {}
        if choice == "yes":
            updated["strain"] = True
        else:
            updated.pop("strain", None)
        state["analysis"] = updated or None

    # ------------------------------------------------------------------- modal
    # G5.1.3.a: the questions of a NEW modal run after its role questions: the support check
    # (silent when a support was given), the material, the number of modes, the optional frequency
    # range. No gravity, symmetry plane, large deflection or strain question is asked, and the menu
    # adds no rule: every refusal is one of solving.analysis_options (analysis_problems,
    # modal_problems), the rules `fea setup --config` applies.
    # G5.1.3.c: the guided EDIT of a modal run asks the same steps (no copy), each with the run's
    # current answer as the default; on a run whose VALIDATION names the modal case, the rules of
    # analysis_options.modal_case_problems are applied in place as well (CRITIC_PLAN N-2).
    entity_steps: list = []      # the role questions of every tag (filled where the chain is built)
    tag_dims = {str(name).upper(): entry["dim"] for name, entry in entries.items()}

    def _case_problems(block: dict, branches: tuple[str, ...]) -> list[tuple[str, str]]:
        """G5.1.3.c: the problems of modal_case_problems in `branches` for the VALIDATION an edited
        run carries ([] on a new run, or when the run's VALIDATION does not name the case)."""
        if carried is None:
            return []
        constraints, _ = collect()
        return [problem for problem in analysis_options.modal_case_problems(
                    carried[1], analysis_spec=block, constraints=constraints, tag_dims=tag_dims)
                if problem[0] in branches]

    def modal_support_step(_state: dict):
        """A modal run with no support (E-4 of the Owner's Eye): the words of the rule
        modal_without_support are printed and the role of every tag is asked again in place, until
        one is a support (/b at the first of them steps back to the last role question, /q
        cancels). Any other problem of modal_problems here is a fault of the questions: refused,
        nothing written. G5.1.3.c: on an edited run whose VALIDATION names the modal case, a
        support that case refuses (modal_case_support) is asked again in the same way."""
        while True:
            constraints, loads = collect()
            problems = analysis_options.modal_problems(
                constraints=constraints, loads=loads, symmetry_plane=None, gravity_present=False,
                validation=None)
            problems += _case_problems({"type": analysis_options.MODAL}, ("modal_case_support",))
            if not problems:
                return prompts.SKIP
            if any(branch not in ("modal_without_support", "modal_case_support")
                   for branch, _ in problems):
                raise PipelineError(" ".join(message for _, message in problems)
                                    + " Nothing was written.")
            print()
            for _, message in problems:
                print(f"      {message}")
            print(f"      {MODAL_SUPPORT_RULE}")
            print("      Say again what each tagged entity does.")
            try:
                prompts.run_chain(list(entity_steps), state)
            except prompts.BackAtStart:
                raise prompts.GoBack() from None

    modal_choices: list[str] = []

    def modal_material_step(_state: dict):
        """E-1 of the Owner's Eye: the material list of a modal run holds only the materials a
        modal run accepts (modal_materials: analysis_options.modal_problems decides), under two
        lines that say so. None in the library: refused, nothing written.
        G5.1.3.c (work review C-1 of G5.1.3.a): the default is the earlier answer (stepping back)
        or, on an edit, the run's own material; with neither there is NO default (Enter is refused
        and asked again), so Enter never picks a benchmark-only material. An edited run whose
        material is not on the list gets the words of modal_problems for it, then no default."""
        if not modal_choices:
            accepted, unreadable = modal_materials()
            for message in unreadable:
                print(f"      Not listed: {message}")
            if not accepted:
                raise PipelineError(
                    "No material of the library can be used for a modal run: each one has no "
                    "density or has a plasticity curve. Add \"density\" (tonne/mm^3, e.g. 7.85e-9 "
                    "for steel) to an elastic material file. Nothing was written.")
            modal_choices.extend(accepted)
        previous = state.get("material")
        print()
        if previous is None and existing_config is not None:
            previous = getattr(existing_config, "MATERIAL", None)
            if previous not in modal_choices:
                try:
                    reasons = [message for branch, message in analysis_options.modal_problems(
                        constraints=[], loads=[], symmetry_plane=None, gravity_present=False,
                        validation=None, **modal_material_facts(str(previous)))
                        if branch in MODAL_MATERIAL_BRANCHES]
                except PipelineError as exc:
                    reasons = [str(exc)]
                for message in reasons:
                    print(f"      {message}")
        default = modal_choices.index(previous) + 1 if previous in modal_choices else None
        for line in MODAL_MATERIAL_NOTE:
            print(f"      {line}")
        state["material"] = ask_choice(
            "Which material?", [(m, m) for m in modal_choices], default=default,
        )

    def _refused_in_place(block: dict, case_branches: tuple[str, ...] = ()) -> bool:
        """Print every problem analysis_problems finds in `block` (True when there is one), and
        (G5.1.3.c, an edit) those of modal_case_problems in `case_branches`."""
        problems = analysis_options.analysis_problems(block)
        if not problems:
            problems = _case_problems(block, case_branches)
        for _, message in problems:
            print(f"      {message}")
        return bool(problems)

    def modes_step(_state: dict):
        """A whole number (an int is stored); Enter takes the number shown: the earlier answer, else
        (G5.1.3.c) the edited run's own, else MODAL_MODES_OFFERED."""
        default = state.get("modes", existing_modal.modes if existing_modal is not None
                            else MODAL_MODES_OFFERED)
        print()
        print("      A modal analysis finds the natural frequencies of the supported part and its")
        print("      mode shapes, the lowest first.")
        while True:
            modes = ask_number("Number of modes to find", default=default, integer=True)
            block = {"type": analysis_options.MODAL, "modes": modes}
            if not _refused_in_place(block, ("modal_case_modes",)):
                break
        state["modes"] = modes
        state["analysis"] = block

    def frequency_range_step(_state: dict):
        """Optional. The current range is state["frequency_range"] (G5.1.3.c, CRITIC_PLAN C-2: None
        on a new run; on an edit the run's own, from parse_analysis), never state["analysis"],
        which modes_step rewrites. With no current range, Enter at the first answer: no range (the
        key is left out), and the prompt and the lines above are those of G5.1.3.a. With a current
        range, Enter keeps it and the word none (any case) removes it; none is also accepted with
        no current range. Else the low and the high end in Hz, read as float(); the block is kept
        only when analysis_problems finds no problem in it, else every problem is printed and the
        range is asked again (/b at the high end asks the low end again)."""
        modes = state["modes"]
        current = state.get("frequency_range")
        print()
        for line in (MODAL_RANGE_NOTE if current is None else MODAL_RANGE_NOTE_KEEP):  # E-2
            print(f"      {line}")
        question = ("Lowest frequency in Hz (Enter = no range)" if current is None else
                    f"Lowest frequency of the range in Hz [{float(current[0]):g} to "
                    f"{float(current[1]):g}] (Enter = keep, none = no range)")
        while True:
            low_text = ask_text(question)
            block: dict[str, Any] = {"type": analysis_options.MODAL, "modes": modes}
            if not low_text and current is not None:
                block["frequency_range"] = [float(current[0]), float(current[1])]
            elif low_text and low_text.strip().lower() != "none":
                try:
                    low = float(low_text)
                except ValueError:
                    print("      That is not a number.")
                    continue
                try:
                    high = ask_number("Highest frequency in Hz")
                except prompts.GoBack:
                    continue
                block["frequency_range"] = [low, float(high)]
            if not _refused_in_place(block, ("modal_case_range",)):
                break
        span = block.get("frequency_range")
        state["frequency_range"] = None if span is None else (span[0], span[1])
        state["analysis"] = block

    # ---------------------------------------------------------------- buckling
    # G5.2.3.a: the questions of a NEW buckling run after its role questions: the check of the roles
    # (silent when a support and a load were given), the material, the number of buckling factors.
    # No gravity, symmetry plane, large deflection, plasticity, strain or known-answer question. The
    # menu adds no rule: every refusal is one of solving.analysis_options (analysis_problems,
    # buckling_problems), the rules `fea setup --config` applies.
    # G5.2.3.a2: the guided EDIT of a buckling run asks the same steps (no copy), each with the run's
    # current answer as the default; on a run whose VALIDATION names buckling_euler_column, the rule
    # of analysis_options.buckling_case_problems is applied in place as well (A2), on the run's tags.
    def _buckling_case_now(block: dict, wanted) -> list[tuple[str, str]]:
        """G5.2.3.a2 (A2): the problems of buckling_case_problems whose branch `wanted` accepts, for
        the VALIDATION an edited buckling run carries, on the tags of its manifest ([] on a new run,
        or when the run's VALIDATION does not name the case)."""
        if not buckling_case:
            return []
        constraints, loads = collect()
        return [problem for problem in analysis_options.buckling_case_problems(
                    carried[1], analysis_spec=block, constraints=constraints, loads=loads,
                    geometry=entries)
                if wanted(problem[0])]

    def buckling_roles_step(_state: dict):
        """R-2 (b): right after the last role question, buckling_problems (no symmetry plane, no
        gravity, no validation). With no load and/or no support, A4's line(s) name what is missing
        and the role of every tag is asked again in place (/b at the first of them steps back to the
        last role question, /q cancels); the summary is not reached until both are there. Any other
        branch here is a fault of the questions: refused, nothing written.
        G5.2.3.a2 (A2): on an edited run whose VALIDATION names the case, once a support and a load
        are there, every branch of the case's rule but the factor count (BUCKLING_CASE_FACTOR_
        BRANCHES, asked at its own question) and the fixed ones (refused before the first question)
        is checked as well: its words are printed and the roles are asked again in the same way."""
        case_block = {"type": analysis_options.BUCKLING,
                      "modes": (existing_buckling.modes if existing_buckling is not None
                                else BUCKLING_FACTORS_OFFERED)}
        while True:
            constraints, loads = collect()
            problems = _buckling_role_problems(constraints, loads)
            branches = [branch for branch, _ in problems]
            if any(branch not in BUCKLING_REASK_BRANCHES for branch in branches):
                raise PipelineError(" ".join(message for _, message in problems)
                                    + " Nothing was written.")
            case = [] if problems else _buckling_case_now(
                case_block, lambda branch: branch not in (BUCKLING_CASE_FACTOR_BRANCHES
                                                          + BUCKLING_CASE_FIXED_BRANCHES))
            if not problems and not case:
                return prompts.SKIP
            print()
            if "buckling_without_load" in branches:
                print(f"      {BUCKLING_NO_LOAD_LINE}")
            if "buckling_without_support" in branches:
                print(f"      {BUCKLING_NO_SUPPORT_LINE}")
            for _, message in case:
                print(f"      {message}")
            print("      Say again what each tagged entity does.")
            try:
                prompts.run_chain(list(entity_steps), state)
            except prompts.BackAtStart:
                raise prompts.GoBack() from None

    buckling_choices: list[str] = []

    def buckling_material_step(_state: dict):
        """R-5, A7: the materials a buckling run accepts (buckling_materials: buckling_problems
        decides), under A7's lines. The default is the earlier answer (stepping back); with none
        there is NO default (K-d, as on a new modal run). None in the library: refused, nothing
        written. G5.2.3.a2: on an edit the run's own material is the default; a material of the run
        the list leaves out gets the words of the rule for it printed above the list, and no
        default (the Owner's Eye E-4, as the modal edit does)."""
        if not buckling_choices:
            accepted, unreadable = buckling_materials()
            for message in unreadable:
                print(f"      Not listed: {message}")
            if not accepted:
                raise PipelineError(
                    "No material of the library can be used for a buckling run: each one has a "
                    "plasticity curve. Add an elastic material file (without a plasticity curve) "
                    "to the library. Nothing was written.")
            buckling_choices.extend(accepted)
        previous = state.get("material")
        print()
        if previous is None and existing_config is not None:
            previous = getattr(existing_config, "MATERIAL", None)
            if previous not in buckling_choices:
                try:
                    is_plastic = material_loader.has_plasticity(
                        material_loader.load_material(str(previous)))
                    reasons = [message for branch, message in analysis_options.buckling_problems(
                        constraints=[], loads=[], symmetry_plane=None, gravity_present=False,
                        validation=None, material_name=str(previous), is_plastic=is_plastic)
                        if branch in BUCKLING_MATERIAL_BRANCHES]
                except PipelineError as exc:
                    reasons = [str(exc)]
                for message in reasons:
                    print(f"      {message}")
        default = buckling_choices.index(previous) + 1 if previous in buckling_choices else None
        for line in BUCKLING_MATERIAL_NOTE:
            print(f"      {line}")
        state["material"] = ask_choice(
            "Which material?", [(m, m) for m in buckling_choices], default=default,
        )

    def buckling_factors_step(_state: dict):
        """K-e, A6: a whole number (an int is stored); Enter takes the number shown: the earlier
        answer, else (G5.2.3.a2) the edited run's own count, else BUCKLING_FACTORS_OFFERED. Stored
        only when analysis_problems finds no problem in the block, else every problem is printed
        and it is asked again. G5.2.3.a2 (A2): on an edited run whose VALIDATION names the case, a
        count the case refuses (BUCKLING_CASE_FACTOR_BRANCHES, 4 to 8) likewise."""
        default = state.get("factors", existing_buckling.modes if existing_buckling is not None
                            else BUCKLING_FACTORS_OFFERED)
        print()
        for line in BUCKLING_FACTORS_NOTE:
            print(f"      {line}")
        while True:
            factors = ask_number(BUCKLING_FACTORS_QUESTION, default=default, integer=True)
            block = {"type": analysis_options.BUCKLING, "modes": factors}
            if _refused_in_place(block):
                continue
            case = _buckling_case_now(block, lambda branch: branch in BUCKLING_CASE_FACTOR_BRANCHES)
            for _, message in case:
                print(f"      {message}")
            if not case:
                break
        state["factors"] = factors
        state["analysis"] = block

    # ----------------------------------------------------------- load history (G8.2.3.a)
    # The questions of a NEW static run with a load history, after the static questions it keeps
    # (roles, gravity, material, strain): the duration (H1), the number of output times (H2), a
    # curve for each load in the read-back order of solving.history_options (H3: held at full
    # value, a new curve with its name, shape and parameters, or a curve made earlier in this
    # set-up), the response place (H4); then the whole history judged by
    # history_options.history_problems, the rules `fea setup --config` applies. A refusal is printed
    # in its own words and the question it names is asked again, each earlier answer its default.
    # Answers are kept in state["history_curves"][<load key>] ("load:<TAG>", "gravity",
    # "driven:<TAG>"): choice ("held", "new", "use"), name, uses, shape_key, shape, values (per
    # shape), points, typed_points, csv, source.
    history_choices: list[str] = []
    # G8.2.3.b1: on the edit of a run with a load history, its own curves (CURVES, in the file's
    # order), the CSV file of each curve read from one (the comment line above CURVES: path,
    # sha256, the line itself) and the curve each of its loads names (history key -> name). A run
    # curve is offered to every load ("Use curve"); "Change curve" asks its shape and parameters
    # with its values as the defaults (state["run_curve_edits"][name]) and applies to every load
    # on it; a run curve no load names is removed (A1).
    run_curves: dict = {}
    run_sources: dict = {}
    old_named: dict = {}
    if history_edit:
        from tagging import config_patch
        run_curves.update(getattr(existing_config, "CURVES", None) or {})
        span = config_patch.csv_comment_span(
            run_layout.config_file(tags_run_dir).read_bytes().decode("utf-8"))
        for line in (span[2] if span else []):
            found = _CSV_LINE.fullmatch(line)
            if found:
                run_sources[found.group(1)] = (found.group(2), found.group(3), line)
        by_upper = {str(name).upper(): name for name in entries}

        def tag_of(entry: dict) -> str:
            return by_upper.get(str(entry.get("target")).upper(), str(entry.get("target")))

        for entry in getattr(existing_config, "LOADS", None) or []:
            if "curve" in entry:
                old_named[f"load:{tag_of(entry)}"] = entry["curve"]
        old_gravity_curve = (existing_gravity or {}).get("curve") if existing_gravity else None
        if old_gravity_curve is not None:
            old_named["gravity"] = old_gravity_curve
        for entry in getattr(existing_config, "CONSTRAINTS", None) or []:
            if "value" in entry and "curve" in entry:
                old_named[f"driven:{tag_of(entry)}"] = entry["curve"]

    def history_material_step(_state: dict):
        """The materials a load history takes (history_materials), under HISTORY_MATERIAL_NOTE. The
        default is the earlier answer (stepping back), else none (as on a new modal or buckling
        run). None in the library: refused, nothing written. G8.2.3.b1 (E-8): on an edit the run's
        own material is the default; one the list leaves out is named, and there is no default."""
        if not history_choices:
            accepted, unreadable = history_materials()
            for message in unreadable:
                print(f"      Not listed: {message}")
            if not accepted:
                raise PipelineError(
                    "No material of the library can be used for a load history: each one has a "
                    "plasticity curve. Add an elastic material file (without a plasticity curve) to "
                    "the library. Nothing was written.")
            history_choices.extend(accepted)
        previous = state.get("material")
        default = history_choices.index(previous) + 1 if previous in history_choices else None
        print()
        if history_edit and previous is not None and previous not in history_choices:
            print(f"      This run's material {previous} is not listed: a load history needs an "
                  f"elastic material.")
        for line in HISTORY_MATERIAL_NOTE:
            print(f"      {line}")
        state["material"] = ask_choice(
            "Which material?", [(m, m) for m in history_choices], default=default)

    def history_duration_step(_state: dict):
        """H1: no default on a new run (the earlier answer when stepping back); refused in place in
        the words of core.load_curves (the rule history_problems applies: duration_invalid)."""
        print()
        for line in HISTORY_TIME_NOTE:
            print(f"      {line}")
        while True:
            duration = ask_number(HISTORY_DURATION_QUESTION, default=state.get("history_duration"))
            try:
                load_curves.output_times(duration, 1, [])
            except load_curves.LoadCurveError as exc:
                print(f"      {exc}")
                continue
            break
        state["history_duration"] = duration

    def history_count_step(_state: dict):
        """H2: a whole number (an int is stored), no default on a new run; refused in place in the
        words of core.load_curves (output_count_invalid)."""
        while True:
            count = ask_number(HISTORY_COUNT_QUESTION, default=state.get("history_count"),
                               integer=True)
            try:
                load_curves.output_times(1.0, count, [])
            except load_curves.LoadCurveError as exc:
                print(f"      {exc}")
                continue
            break
        state["history_count"] = count

    def history_items() -> list[tuple[str, str, str]]:
        """(key, head, words) of each load that can take a curve, in the read-back order of
        solving.history_options: the loads (in LOADS order), gravity, the prescribed
        displacements. head: the read-back's name of the load ("force LOAD_FACE")."""
        constraints, loads = collect()
        items = []
        for entry in loads:
            tag = entry["target"]
            if entry["type"] == "force":
                magnitude = next((v for v in entry["vector"] if v), 0.0)
                axis = next((AXES[i + 1][0] for i, v in enumerate(entry["vector"]) if v), "?")
                items.append((f"load:{tag}", f"force {tag}",
                              f"the force on {tag} ({abs(magnitude):g} N along "
                              f"{'-' if magnitude < 0 else '+'}{axis})"))
            else:
                items.append((f"load:{tag}", f"pressure {tag}",
                              f"the pressure on {tag} ({entry['magnitude']:g} MPa)"))
        if current_gravity() is not None:
            items.append(("gravity", "gravity", "gravity (the part's own weight)"))
        for entry in constraints:
            if "value" in entry:
                tag = entry["target"]
                items.append((f"driven:{tag}", f"driven displacement {tag}",
                              f"the prescribed displacement of {tag} "
                              f"({float(entry['value']):g} mm)"))
        return items

    def curve_answers(key: str) -> dict:
        return state.setdefault("history_curves", {}).setdefault(key, {})

    def history_item(key: str):
        return next((item for item in history_items() if item[0] == key), None)

    def asks_new_curve(key: str) -> bool:
        return history_item(key) is not None and curve_answers(key).get("choice") == "new"

    def asks_curve_values(key: str) -> bool:
        """G8.2.3.b1: the shape and parameter questions are asked for this load: a new curve, or
        "Change curve" of a run curve (its answers are the run curve's, curve_record)."""
        return history_item(key) is not None and curve_answers(key).get("choice") in ("new", "change")

    def curve_record(key: str) -> dict:
        """The answers the shape and parameter questions of this load fill: its own (a new curve)
        or, for "Change curve", those of the run curve it changes (G8.2.3.b1)."""
        record = curve_answers(key)
        if record.get("choice") == "change":
            return state["run_curve_edits"][record["uses"]]
        return record

    def current_curve(key: str) -> str | None:
        """The curve this load names now (None: held at full value)."""
        record = state.get("history_curves", {}).get(key, {})
        if record.get("choice") == "new":
            return record.get("name")
        if record.get("choice") in ("use", "change"):
            return record.get("uses")
        return None

    def float_spec(spec: dict) -> dict:
        """A changed run curve as the edit writes it: every number a float (A9)."""
        if spec["shape"] == "table":
            return {"shape": "table", "points": [[float(t), float(f)] for t, f in spec["points"]]}
        return {key: (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
                      else value) for key, value in spec.items()}

    def run_curve_final(name: str, label: bool = False) -> tuple[dict, Any, bool]:
        """(spec, CSV source or None, kept) of a run curve as it is to be written: its own spec
        (kept True) unless a load now asks "Change curve" for it and the answers differ BY VALUE
        (config_patch.same_curve: 3 equals 3.0, a left-out parameter equals its default).
        G8.2.3.b1 round 2 (R2-2 a, CRITIC_WORK C-4): a "Change" record that gives no spec ends the
        edit with one "Internal error ... Nothing was written." line (never the run's own curve in
        silence); only a list label (label=True, in the middle of the questions, nothing written)
        shows the run's own curve then."""
        from tagging import config_patch
        original = run_curves[name]
        kept_source = run_sources.get(name)
        changing = any(curve_answers(key).get("choice") == "change"
                       and curve_answers(key).get("uses") == name for key, _, _ in history_items())
        if not changing:
            return original, kept_source, True
        record = state["run_curve_edits"][name]
        try:
            spec = float_spec(curve_spec(record))
        except (KeyError, TypeError, ValueError) as exc:
            if label:
                return original, kept_source, True
            raise PipelineError(f"Internal error: the answers for curve {name} give no curve "
                                f"({type(exc).__name__}: {exc}). Nothing was written.") from exc
        if config_patch.same_curve(spec, original):
            return original, kept_source, True
        return spec, (record.get("source") if record.get("shape_key") == "csv" else None), False

    def run_curve_words(name: str) -> str:
        """A run curve in a list label (E-10: a file table by its file name, never its path)."""
        spec, source, _ = run_curve_final(name, label=True)
        if spec.get("shape") == "table":
            count = len(spec.get("points") or [])
            return f"table, {count} points" + (f" from {Path(source[0]).name}" if source else "")
        return HISTORY_SHAPE_WORDS.get(spec.get("shape"), str(spec.get("shape")))

    def seed_run_curve(name: str, spec: dict) -> dict:
        """The answers of "Change curve" seeded from a run curve: its shape and parameters (a
        parameter it leaves out takes the module's default at its question), a table's points, and
        for a curve read from a CSV file that file as the path's default (A3)."""
        shape = spec["shape"]
        record: dict[str, Any] = {"name": name, "shape": shape}
        if shape == "table":
            record["shape_key"] = "csv" if name in run_sources else "points"
            record["points"] = [list(point) for point in spec["points"]]
            record["typed_points"] = [list(point) for point in spec["points"]]
            if name in run_sources:
                record["csv"] = run_sources[name][0]
        else:
            record["shape_key"] = shape
            record["values"] = {shape: {key: value for key, value in spec.items() if key != "shape"}}
        return record

    def curves_made_before(key: str | None) -> list[tuple[str, str]]:
        """(name, shape) of each new curve answered for the loads before `key` (None: all)."""
        made = []
        for item_key, _, _ in history_items():
            if item_key == key:
                break
            record = state.get("history_curves", {}).get(item_key, {})
            if record.get("choice") == "new" and record.get("name") and record.get("shape"):
                made.append((record["name"], record["shape"]))
        return made

    def curve_spec(record: dict) -> dict:
        """The CURVES entry of a new curve: its shape and its parameters in the order of
        core.load_curves (a table: its points, typed or read from the CSV file)."""
        if record["shape_key"] in ("points", "csv"):
            return {"shape": "table", "points": [list(point) for point in record["points"]]}
        values = record["values"][record["shape"]]
        return {"shape": record["shape"],
                **{name: values[name] for name, _ in HISTORY_PARAMETERS[record["shape"]]}}

    def history_curves_intro_step(_state: dict):
        print()
        print(f"      {HISTORY_FACTOR_LINE}")
        return prompts.SKIP

    def curve_choice_step(key: str):
        def step(_state: dict):
            item = history_item(key)
            if item is None:
                return prompts.SKIP
            record = curve_answers(key)
            options = [("held", HISTORY_HELD), ("new", HISTORY_NEW)]
            # G8.2.3.b1 (A2): the run's own curves first, then those made earlier in this edit;
            # on a load whose curve is a run curve, "Change curve" last
            options += [(f"use:{name}", f"Use curve {name} ({run_curve_words(name)})")
                        for name in run_curves]
            options += [(f"use:{name}", f"Use curve {name} ({HISTORY_SHAPE_WORDS[shape]})")
                        for name, shape in curves_made_before(key)]
            mine = record.get("uses") if record.get("choice") in ("use", "change") else None
            if mine in run_curves:
                others = [head for other, head, _ in history_items()
                          if other != key and current_curve(other) == mine]
                options.append((f"change:{mine}", f"Change curve {mine}"
                                + (f" (also used by: {', '.join(others)})" if others else "")))
            keys = [k for k, _ in options]
            previous = (f"{record['choice']}:{record.get('uses')}" if record.get("choice") in ("use", "change")
                        else record.get("choice"))
            default = keys.index(previous) + 1 if previous in keys else 1
            if record.get("unknown") and previous not in keys:
                # G8.2.3.b1 (A5): the run names a curve it does not define: no default
                print()
                print(f"      This load names the curve '{record['unknown']}', which the run does not "
                      f"define: choose its curve.")
                default = None
            choice = ask_choice(f"Curve for {item[2]}?", options, default=default)
            if choice.startswith(("use:", "change:")):
                record["choice"], record["uses"] = choice.split(":", 1)
            else:
                record["choice"] = choice
        return step

    def curve_name_step(key: str):
        def step(_state: dict):
            if not asks_new_curve(key):
                return prompts.SKIP
            record = curve_answers(key)
            taken = list(run_curves) + [name for name, _ in curves_made_before(key)]
            default = record.get("name")
            if not default or default in taken:
                number = 1
                while f"curve{number}" in taken:
                    number += 1
                default = f"curve{number}"
            while True:
                name = ask_text("Name of the new curve", default=default)
                if not history_options.is_curve_name(name):
                    print(f"      The curve name {name!r} is refused: {history_options.NAME_RULE}")
                    continue
                if name in taken:
                    if name in run_curves:          # G8.2.3.b1 (A1, E-9)
                        print(f"      A curve named {name} is already in this run: choose another "
                              f"name, or use that curve.")
                    else:
                        print(f"      A curve named {name} was made earlier in this set-up: choose "
                              f"another name, or use that curve.")
                    continue
                break
            record["name"] = name
        return step

    def curve_shape_step(key: str):
        def step(_state: dict):
            if not asks_curve_values(key):
                return prompts.SKIP
            record = curve_record(key)
            options = [(menu_key, words) for menu_key, _, words in HISTORY_SHAPES]
            keys = [k for k, _ in options]
            previous = record.get("shape_key")
            default = keys.index(previous) + 1 if previous in keys else None
            chosen = ask_choice(f"Shape of curve {record['name']}", options, default=default)
            record["shape_key"] = chosen
            record["shape"] = next(shape for k, shape, _ in HISTORY_SHAPES if k == chosen)
        return step

    def curve_parameter_step(key: str, index: int):
        """The index-th parameter of the curve's shape (not a table), named as core.load_curves
        names it (A2); the default is the earlier answer, else the module's own default, else none.
        Each answer is checked at once with the parameters typed before it (a parameter the module
        still misses is not a problem yet), and refused in place in the module's words."""
        def step(_state: dict):
            if not asks_curve_values(key):
                return prompts.SKIP
            record = curve_record(key)
            shape = record["shape"]
            if record["shape_key"] in ("points", "csv") or index >= len(HISTORY_PARAMETERS[shape]):
                return prompts.SKIP
            parameters = HISTORY_PARAMETERS[shape]
            name, words = parameters[index]
            values = record.setdefault("values", {}).setdefault(shape, {})
            if index == 0:
                print()
                print(f"      {HISTORY_TIMES_LINE}")
            shown = values.get(name, history_defaults(shape).get(name))
            while True:
                if name == "smooth":
                    value = ask_choice(words, [("no", "No - a straight line"),
                                               ("yes", "Yes - S-shaped, with no kink at its start and end")],
                                       default=2 if shown else 1) == "yes"
                else:
                    value = ask_number(words, default=shown)
                spec = {"shape": shape, **{n: values[n] for n, _ in parameters[:index] if n in values},
                        name: value}
                try:
                    load_curves.curve_from_spec(spec)
                except load_curves.LoadCurveError as exc:
                    if exc.branch != "missing_parameter":
                        print(f"      {exc}")
                        continue
                break
            values[name] = value
        return step

    def curve_points_step(key: str):
        """A table typed as points, one "t, f" per answer; an empty answer (or the word end where
        an earlier point is shown) ends it. Each point is checked at once by core.load_curves and
        refused in place in its words; /b takes back the last point (at the first point it steps
        back to the shape)."""
        def step(_state: dict):
            if not asks_curve_values(key) or curve_record(key).get("shape_key") != "points":
                return prompts.SKIP
            record = curve_record(key)
            shown_at = dict(enumerate(record.get("typed_points") or []))
            print()
            for line in HISTORY_POINTS_NOTE:
                print(f"      {line}")
            if shown_at:
                print(f"      {HISTORY_POINTS_KEEP}")
            points: list = []
            while True:
                shown = shown_at.get(len(points))
                try:
                    answer = ask_text(f"Point {len(points) + 1} (t, f)",
                                      default=f"{shown[0]!r}, {shown[1]!r}" if shown else "")
                except prompts.GoBack:
                    if not points:
                        raise
                    taken_back = points.pop()
                    shown_at[len(points)] = taken_back      # asked again, itself the default
                    continue
                if answer.strip().lower() in ("", "end"):
                    try:
                        load_curves.curve_from_spec({"shape": "table", "points": points})
                    except load_curves.LoadCurveError as exc:
                        print(f"      {exc}")
                        continue
                    break
                point = parse_point(answer)
                if point is None:
                    print(f"      {HISTORY_POINT_WORDS}")
                    continue
                # one point alone is checked as a pair with itself: only "not increasing" can be
                # said of the second, so any other refusal is about the point typed
                trial = points + [point] if points else [point, point]
                try:
                    load_curves.curve_from_spec({"shape": "table", "points": trial})
                except load_curves.LoadCurveError as exc:
                    if points or exc.branch != "not_increasing":
                        print(f"      {exc}")
                        continue
                points.append(point)
            record["typed_points"] = points
            record["points"] = points
        return step

    def curve_csv_step(key: str):
        """A table read from a CSV file: the path as pasted or dragged (csv_path_from_answer, A5),
        then it must be a full path (the menu's one rule, PLAN M-3), then the file is read ONCE by
        history_options.read_csv_curves, refused in place in its words."""
        def step(_state: dict):
            if not asks_curve_values(key) or curve_record(key).get("shape_key") != "csv":
                return prompts.SKIP
            record = curve_record(key)
            print()
            for line in HISTORY_CSV_NOTE:
                print(f"      {line}")
            name = record["name"]
            while True:
                path = csv_path_from_answer(ask_text(HISTORY_CSV_QUESTION, default=record.get("csv", "")))
                if not path or not os.path.isabs(path):
                    print(f"      {HISTORY_CSV_FULL_PATH}"
                          + (f" {path!r} does not start at the top of a disk." if path else ""))
                    continue
                read, sources, refused = history_options.read_csv_curves(
                    {name: {"shape": "table", "csv": path}}, None)
                if refused:
                    print(f"      {refused[name][1]}")
                    continue
                break
            record["csv"] = path
            record["points"] = read[name]["points"]
            record["source"] = sources[name]
        return step

    curve_value_steps: dict = {}      # key -> the parameter, points and CSV steps of its new curve
    curve_shape_steps: dict = {}      # key -> its shape step

    def curve_done_step(key: str):
        """The whole new curve, checked against the duration (core.load_curves: curve_from_spec,
        corners_and_peaks); a refusal is printed and the curve's values are asked again in place,
        each earlier answer its default."""
        def step(_state: dict):
            if not asks_curve_values(key):
                return prompts.SKIP
            while True:
                try:
                    curve = load_curves.curve_from_spec(curve_spec(curve_record(key)))
                    curve.corners_and_peaks(state["history_duration"])
                    return prompts.SKIP
                except load_curves.LoadCurveError as exc:
                    print()
                    print(f"      {exc}")
                    print(f"      {HISTORY_CURVE_AGAIN}")
                try:
                    prompts.run_chain(list(curve_value_steps[key]), state)
                except prompts.BackAtStart:
                    raise prompts.GoBack() from None
        return step

    history_curve_steps: list = [history_curves_intro_step]
    for history_key in ([f"load:{name}" for name in sorted(entries)] + ["gravity"]
                        + [f"driven:{name}" for name in sorted(entries)]):
        curve_value_steps[history_key] = ([curve_parameter_step(history_key, index) for index in range(4)]
                                          + [curve_points_step(history_key), curve_csv_step(history_key)])
        curve_shape_steps[history_key] = curve_shape_step(history_key)
        history_curve_steps += ([curve_choice_step(history_key), curve_name_step(history_key),
                                 curve_shape_steps[history_key]] + curve_value_steps[history_key]
                                + [curve_done_step(history_key)])

    def history_any_curve_step(_state: dict):
        """M-3: a history with no load on a curve is named in place and H3 is asked again."""
        while True:
            if any(current_curve(key) is not None for key, _, _ in history_items()):
                return prompts.SKIP
            print()
            print(f"      {HISTORY_NO_CURVE_LINE}")
            if history_edit:
                print(f"      {HISTORY_EDIT_CONSTANT}")      # G8.2.3.b1 (A7, E-7)
            try:
                prompts.run_chain(list(history_curve_steps), state)
            except prompts.BackAtStart:
                raise prompts.GoBack() from None

    def history_unused_step(_state: dict):
        """G8.2.3.b1 (A1): after the last curve question, each run curve no load names now is said
        in one line; it is removed from the run (never written unused). /b, or No at "Write this
        configuration?", is the way back."""
        named = {current_curve(key) for key, _, _ in history_items()}
        unused = [name for name in run_curves if name not in named]
        if unused:
            print()
            for name in unused:
                print(f"      Curve {name} is now used by no load; it is removed from the run.")
        return prompts.SKIP

    def history_response_step(_state: dict):
        """H4 (A4): a numbered list, none (Enter) or a tag of this run."""
        options = [(None, "None")] + [(name, name) for name in sorted(entries)]
        keys = [k for k, _ in options]
        previous = state.get("history_response")
        default = keys.index(previous) + 1 if previous in keys else 1
        print()
        for line in HISTORY_RESPONSE_NOTE:
            print(f"      {line}")
        state["history_response"] = ask_choice(HISTORY_RESPONSE_QUESTION, options, default=default)

    def history_now() -> tuple[dict, dict, list, list, Any, dict]:
        """(curves, history, constraints, loads, gravity, csv sources) of the answers, each load,
        prescribed displacement and gravity with the "curve" it names; CURVES in the order the
        curves were made. G8.2.3.b1: on an edit the run's own curves that a load still names come
        first, in the file's order (run_curve_final), then the curves made in the edit."""
        constraints, loads = collect()
        gravity = current_gravity()
        curves: dict = {}
        sources: dict = {}
        named: dict = {}
        for key, _, _ in history_items():
            if current_curve(key) is not None:
                named[key] = current_curve(key)
        for name in run_curves:
            if name in named.values():
                spec, source, _ = run_curve_final(name)
                curves[name] = spec
                if source:
                    sources[name] = tuple(source[:2])
        for key, _, _ in history_items():
            record = state.get("history_curves", {}).get(key, {})
            if record.get("choice") == "new":
                curves[record["name"]] = curve_spec(record)
                if record.get("shape_key") == "csv":
                    sources[record["name"]] = record["source"]
        loads = [dict(entry, curve=named[f"load:{entry['target']}"])
                 if f"load:{entry['target']}" in named else entry for entry in loads]
        constraints = [dict(entry, curve=named[f"driven:{entry['target']}"])
                       if f"driven:{entry['target']}" in named else entry for entry in constraints]
        if gravity is not None and "gravity" in named:
            gravity = dict(gravity, curve=named["gravity"])
        history: dict = {"duration": state["history_duration"], "output_count": state["history_count"]}
        if history_edit:
            # G8.2.3.b1 (A9): a number answered with Enter equals the run's own by value; the run's
            # own is kept as written (2 stays 2, never 2.0), so HISTORY is rewritten only when a
            # value changes and then from the run's own JSON with only that value replaced
            old_history = getattr(existing_config, "HISTORY", None) or {}
            for key in ("duration", "output_count"):
                if key in old_history and old_history[key] == history[key] \
                        and not isinstance(old_history[key], bool):
                    history[key] = old_history[key]
        if state.get("history_response"):
            history["response"] = str(state["history_response"]).upper()
        return curves, history, constraints, loads, gravity, sources

    def history_comment_lines(curves: dict, sources: dict) -> list[str]:
        """G8.2.3.b1 (A3): the CSV comment lines above CURVES of an edit: a run curve kept as it was
        keeps its line, the same bytes; a curve whose points were read from a CSV file in the edit
        gets render_config's line for that file; any other curve none."""
        lines = []
        for name in curves:
            if name in run_curves and run_curve_final(name)[2]:
                if name in run_sources:
                    lines.append(run_sources[name][2])
                continue
            if name in sources:
                lines.append(csv_comment_line(name, *sources[name]))
        return lines

    def history_change_lines() -> list[str]:
        """G8.2.3.b1 (E6, A7): the CHANGES lines of a load history, in the summary's names and its
        20-character column: the duration, the output times, each load whose curve changed, each run
        curve changed (old -> new, and the loads on it) or removed, each new curve, the response."""
        curves, history, _, _, _, sources = history_now()
        old = getattr(existing_config, "HISTORY", None) or {}
        lines = []

        def number(value: Any) -> str:
            return format(value + 0.0, ".10g") if isinstance(value, (int, float)) else str(value)

        if old.get("duration") != history["duration"]:
            lines.append(f"  {'duration':<20} {number(old.get('duration'))} -> {number(history['duration'])}")
        if old.get("output_count") != history["output_count"]:
            lines.append(f"  {'output times':<20} {old.get('output_count')} -> {history['output_count']}")
        users: dict = {}
        for key, head, _ in history_items():
            now = current_curve(key)
            if now is not None:
                users.setdefault(now, []).append(head)
            before = old_named.get(key)
            if before != now:
                lines.append(f"  {head:<20} "
                             + " -> ".join(f"curve {name}" if name else "held at full value (no curve)"
                                           for name in (before, now)))
        for name in run_curves:
            if name not in curves:
                lines.append(f"  {'curve ' + name:<20} removed (no load uses it)")
                continue
            spec, _, kept = run_curve_final(name)
            if not kept:
                lines.append(f"  {'curve ' + name:<20} {_curve_change_words(run_curves[name], spec)}"
                             f" ({', '.join(users.get(name, []))})")
        for name, spec in curves.items():
            if name not in run_curves:
                lines.append(f"  {'curve ' + name:<20} new: {_curve_words(name, spec, sources)}")
        old_response = old.get("response")
        old_response = old_response.strip().upper() if isinstance(old_response, str) else None
        if old_response != history.get("response"):
            lines.append(f"  {'response place':<20} {old_response or 'none'} -> "
                         f"{history.get('response') or 'none'}")
        return lines

    def _curve_change_words(before: dict, after: dict) -> str:
        """A run curve's change in one phrase: the parameters that changed ("value 3 -> 4"; a
        parameter left out read as the module's default), or the two curves in the summary's
        words when the shape changed."""
        def number(value: Any) -> str:
            if isinstance(value, bool):
                return "yes" if value else "no"
            return format(value + 0.0, ".10g")

        try:
            first, second = load_curves.curve_from_spec(before), load_curves.curve_from_spec(after)
        except (load_curves.LoadCurveError, TypeError, ValueError):
            first = second = None
        if first is not None and first.shape == second.shape and first.shape != "table":
            return ", ".join(f"{name} {number(first.parameters[name])} -> {number(value)}"
                             for name, value in second.parameters.items()
                             if first.parameters.get(name) != value)
        if first is not None and first.shape == second.shape == "table":
            return (f"table, {len(before['points'])} points -> table, {len(after['points'])} "
                    f"points")
        try:
            return f"{_curve_words('', before, {})} -> {_curve_words('', after, {})}"
        except (KeyError, TypeError, ValueError):
            return "changed"

    def history_problems_now() -> list[tuple[str, str]]:
        curves, history, constraints, loads, gravity, _ = history_now()
        return history_options.history_problems(
            curves=curves, history=history, loads=loads, constraints=constraints, gravity=gravity,
            analysis=state["analysis"], validation=None, symmetry_plane=current_symmetry_plane(),
            tag_names=list(entries))

    def history_check_step(_state: dict):
        """M-3, A3: after H4 the whole history is judged by history_options.history_problems. A
        problem is printed with HISTORY_CHOOSE_AGAIN and the questions it names are asked again in
        place (H1 and H2 for the duration or the output times; the named curve's shape and values
        for a curve; H3 for a load without its curve). Any other problem is a fault of the
        questions: refused, nothing written."""
        while True:
            problems = history_problems_now()
            if not problems:
                return prompts.SKIP
            branches = [branch for branch, _ in problems]
            curve_names = [found.group(1) for branch, message in problems if branch == "curve_refused"
                           for found in [re.match(r"curve '([^']*)'", message)] if found]
            curve_keys = [key for key, _, _ in history_items()
                          if (curve_answers(key).get("choice") == "new"
                              and curve_answers(key).get("name") in curve_names)
                          or (curve_answers(key).get("choice") in ("use", "change")
                              and curve_answers(key).get("uses") in run_curves
                              and curve_answers(key).get("uses") in curve_names)]
            if any(branch in ("duration_invalid", "output_count_invalid", "output_times_refused")
                   for branch in branches):
                again = [history_duration_step, history_count_step]
            elif curve_keys:
                key = curve_keys[0]
                if curve_answers(key).get("choice") == "use":
                    curve_answers(key)["choice"] = "change"     # G8.2.3.b1: a run curve refused
                again = [curve_shape_steps[key]] + curve_value_steps[key] + [curve_done_step(key)]
            elif all(branch in ("history_without_curve", "unknown_curve", "unused_curve")
                     for branch in branches):
                # G8.2.3.b1 round 2 (R2-2 b, CRITIC_WORK C-4): a run curve no load names after
                # these questions is said in place here too (A1), never only in CHANGES
                again = list(history_curve_steps) + [history_any_curve_step, history_unused_step]
            else:
                raise PipelineError(" ".join(message for _, message in problems)
                                    + " Nothing was written.")
            print()
            for _, message in problems:
                print(f"      {message}")
            if curve_keys and again[0] is curve_shape_steps[curve_keys[0]]:
                print(f"      {HISTORY_CURVE_AGAIN}")
            print(f"      {HISTORY_CHOOSE_AGAIN}")
            try:
                prompts.run_chain(again, state)
            except prompts.BackAtStart:
                raise prompts.GoBack() from None

    def _curve_words(name: str, spec: dict, sources: dict) -> str:
        """A curve as the summary shows it; numbers with ten significant digits (the digits of a
        time on the cut lines of history_options), so two near times never read as one."""
        def number(value: float) -> str:
            return format(value + 0.0, ".10g")

        if spec["shape"] == "table":
            points = spec["points"]
            shown = ", ".join(f"({number(t)}, {number(f)})" for t, f in points[:6])
            more = (f", ... ({len(points)} points in all, the last ({number(points[-1][0])}, "
                    f"{number(points[-1][1])}))" if len(points) > 6 else "")
            source = f"; read from {sources[name][0]}" if name in sources else ""
            return f"table, {len(points)} points: {shown}{more}{source}"
        words = ", ".join(f"{key} {('yes' if value else 'no') if isinstance(value, bool) else number(value)}"
                          for key, value in spec.items() if key != "shape")
        return f"{HISTORY_SHAPE_WORDS[spec['shape']]}: {words}"

    def history_summary_lines() -> list[str]:
        """E-10, M-4: the summary's lines of the history: the type, duration, output times, each
        load's curve or "held at full value", each curve's shape and parameters, the response."""
        curves, history, _, _, _, sources = history_now()
        lines = [f"  {'analysis':<20} {HISTORY_SUMMARY_WORDS}",
                 f"  {'duration':<20} {format(history['duration'] + 0.0, '.10g')} "
                 f"(in the time unit of the curves)",
                 f"  {'output times':<20} {history['output_count']} asked, evenly spaced "
                 f"(the curves' corners and peaks are added)"]
        for key, head, _ in history_items():
            name = current_curve(key)
            lines.append(f"  {head:<20} " + (f"curve {name}" if name else "held at full value (no curve)"))
        for name, spec in curves.items():
            lines.append(f"  {'curve ' + name:<20} {_curve_words(name, spec, sources)}")
        lines.append(f"  {'response place':<20} {history.get('response', 'none')}")
        return lines

    # ---------------------------------------------------------------- summary
    def summary_step(_state: dict):
        constraints, loads = collect()
        material = state["material"]
        symmetry_plane = current_symmetry_plane()
        analysis = state["analysis"]
        config_path = run_layout.config_file(run_layout.run_root(project_dir, current_run_name()))
        print()
        print("=" * 66)
        print("  SUMMARY")
        print("=" * 66)
        for entry in constraints:
            if "value" in entry:
                print(f"  {entry['target']:<20} {displacement_options.describe_entry(entry)}")
                continue
            labels = "".join(AXES[d][0] for d in entry["dof"])
            held = "fully fixed" if len(entry["dof"]) == 3 else f"held in {labels}"
            print(f"  {entry['target']:<20} {held}")
        for entry in loads:
            if entry["type"] == "force":
                magnitude = next((v for v in entry["vector"] if v), 0.0)
                axis = next((AXES[i + 1][0] for i, v in enumerate(entry["vector"]) if v), "?")
                print(f"  {entry['target']:<20} {abs(magnitude):g} N along "
                      f"{'-' if magnitude < 0 else '+'}{axis}")
            else:
                print(f"  {entry['target']:<20} {entry['magnitude']:g} MPa pressure")
        print(f"  {'material':<20} {material}")
        if symmetry_plane:
            print(f"  {'symmetry':<20} {symmetry_plane} plane")
        if current_gravity() is not None:
            print(f"  {'gravity':<20} {_gravity_text(current_gravity())}  (self-weight)")
        if analysis and analysis.get("plasticity"):
            print(f"  {'plasticity':<20} yes (curve from the material)")
        if analysis and analysis.get("nlgeom"):
            print(f"  {'large deflection':<20} yes")
        if analysis and analysis.get("strain"):
            print(f"  {'strain output':<20} yes" + (" (kept from the run)" if carried_strain else ""))
        if analysis and analysis.get("type") == analysis_options.MODAL:
            span = analysis.get("frequency_range")
            print(f"  {'analysis':<20} modal, {analysis['modes']} modes")
            print(f"  {'frequency range':<20} "
                  + (f"{span[0]:g} to {span[1]:g} Hz" if span is not None else "none"))
        if analysis and analysis.get("type") == analysis_options.BUCKLING:
            # G5.2.3.a (A8): "analysis  buckling, 5 factors" (never "modes")
            count = analysis["modes"]
            print(f"  {'analysis':<20} buckling, {count} factor{'' if count == 1 else 's'}")
        if history_run:
            # G8.2.3.a (M-4, E-10): the history, then A1's line after "writing to"
            for line in history_summary_lines():
                print(line)
        print(f"  {'writing to':<20} {config_path}")
        if history_run:
            print(f"  {HISTORY_NOT_SOLVED}")
        print("=" * 66)

        if existing_config is not None:
            old_material = getattr(existing_config, "MATERIAL", None)
            if not isinstance(old_material, str) or not old_material:
                raise PipelineError(
                    f"{config_path} defines no MATERIAL (or MATERIAL is not a "
                    f"non-empty string) - fix it by hand before editing this run."
                )
            change_lines = _build_change_summary(
                old_material=old_material,
                old_constraints=list(getattr(existing_config, "CONSTRAINTS", [])),
                old_loads=list(getattr(existing_config, "LOADS", [])),
                new_material=material,
                new_constraints=constraints,
                new_loads=loads,
                old_symmetry_plane=existing_plane,
                new_symmetry_plane=symmetry_plane,
                old_gravity=existing_gravity,
                new_gravity=current_gravity(),
                old_analysis=getattr(existing_config, "ANALYSIS", None),
                new_analysis=analysis,
            )
            if history_edit:
                change_lines += history_change_lines()      # G8.2.3.b1 (E6, A7)
            print()
            if change_lines:
                print("  CHANGES")
                print("  " + "-" * 62)
                for line in change_lines:
                    print(line)
                print("  " + "-" * 62)
            else:
                print("  No values were actually changed from the current run.")
            if carried is not None:
                print("  VALIDATION block kept unchanged.")
                from tagging import config_patch
                warning = config_patch.check_validation_consistency(loads, carried[1])
                if warning and loads != list(getattr(existing_config, "LOADS", [])):
                    print(f"  WARNING: {warning}")
                    print("  The VALIDATION block was not changed; edit it by hand if the")
                    print("  new load is intended.")
                from solving.gravity_options import GRAVITY_VALIDATION_CASES
                if (isinstance(carried[1], dict)
                        and str(carried[1].get("case", "")).lower() in GRAVITY_VALIDATION_CASES
                        and not config_patch.same_gravity(existing_gravity, current_gravity())):
                    print("  WARNING: this run carries a self-weight VALIDATION case, which reads")
                    print("  the run's own gravity; the changed gravity is what it will check")
                    print("  against (it refuses after the solve if the new direction does not")
                    print("  fit the case - the bar axis for a hanging bar, across it for a")
                    print("  cantilever).")
        return prompts.SKIP

    def overwrite_step(_state: dict):
        config_path = run_layout.config_file(run_layout.run_root(project_dir, current_run_name()))
        if not config_path.is_file():
            return prompts.SKIP
        print()
        print(f"  {config_path} already exists.")
        confirm = ask_choice(
            "Overwrite it?",
            [("no", "No, cancel"), ("yes", "Yes, overwrite")],
            default=1,
        )
        if confirm == "no":
            raise PipelineError("Cancelled. Nothing was written.")

    def confirm_step(_state: dict):
        options = [("yes", "Yes"), ("no", "No, cancel")]
        # G8.2.3.a (P4): a run with a load history is offered no known-answer check
        # (history_options refuses a validation case with a history: with_validation)
        if not edit and not history_run:
            # The trigger of the known-answer step (C2a). It is a THIRD option on this existing
            # question, so an old answer sequence (1, 2, Enter, "yes", "no", "n", ...) is read
            # exactly as before and no input line is added. The label must not start with "y" or
            # "n": the question also accepts a typed label prefix, and "yes" must stay unambiguous.
            # On a new modal run (G5.1.3.c) it offers the one modal case (modal_known_answer_cases).
            # On a new buckling run (G5.2.3.c, which reverses G5.2.3.a's R-6) the one buckling case
            # (buckling_known_answer_cases); a refusal of it comes back to this question.
            options.append(("known_answer",
                            "Add a known-answer check (VALIDATION case) first, then write"))
        confirm = ask_choice("Write this configuration?", options, default=1)
        state["confirm"] = confirm
        if confirm == "no":
            raise PipelineError("Cancelled. Nothing was written.")

    # ------------------------------------------------------- known-answer check
    # C2a/C2b: an optional VALIDATION block for a FRESH run, reached only through the third option
    # of the question above. The menu only asks for the keys of the case and hands them to the
    # headless checker (setup_config.validate_config) and the headless text writer
    # (setup_config.validation_block_source); it has no rule of its own, and every refusal is the
    # headless one, unchanged.
    known_answer_cases = [
        ("hanging_bar_self_weight",
         "hanging_bar_self_weight  -  a bar hanging under its own weight (needs gravity, no loads)"),
        ("cantilever_self_weight",
         "cantilever_self_weight  -  a cantilever bending under its own weight (needs gravity, no loads)"),
        ("bar_prescribed_displacement",
         "bar_prescribed_displacement  -  a bar pulled or pushed a stated distance (needs one "
         "prescribed displacement, no loads)"),
        # Entry 4 (C2 of the plastic LD batch). Entries are only ever APPENDED, so the numbers of
        # the older sequences keep their meaning: 1 to 4 are fixed, 5 and 6 came with M-2 slice A.
        ("cantilever_plastic_large_deflection",
         "cantilever_plastic_large_deflection  -  a plastic cantilever with large deflection "
         "(PROVISIONAL, tetrahedral meshes only; needs a control run and a linear twin run)"),
        ("cantilever_end_load",
         "cantilever_end_load  -  a cantilever with a force on its free end (one force load)"),
        ("cantilever_udl",
         "cantilever_udl  -  a cantilever with a pressure on one face (one pressure load)"),
        # Entries 7 to 9 (M-2 slice B), appended again. The labels of 8 and 9 do NOT start with the
        # case name on purpose: a typed prefix is matched against the label, and "b", "bar", "bar_"
        # and "bar_p" resolve to bar_prescribed_displacement today; a label starting "bar_..." would
        # make them ambiguous. The case name stays in the label text (after the dash).
        ("cantilever_large_deflection",
         "cantilever_large_deflection  -  a cantilever with a force on its free end and large "
         "deflection (needs large deflection switched on; one force load)"),
        ("bar_bilinear_plastic",
         "plastic bar, small strain  -  bar_bilinear_plastic: a bar pulled by a force past yield "
         "(needs plasticity; one force load)"),
        ("bar_plastic_finite_strain",
         "plastic bar, finite strain  -  bar_plastic_finite_strain: a bar pulled by a force with "
         "plasticity and large deflection (needs both; one force load)"),
        # Entries 10 and 11 (M-2 slice C), appended again. Entry 11 does NOT start with the case
        # name on purpose: "cantilever_plastic" is today a unique typed prefix of entry 4
        # (cantilever_plastic_large_deflection) and a label starting "cantilever_plastic_inc..."
        # would make it ambiguous. Entry 10 starts "nafems_le10": no old label starts with "n".
        ("nafems_le10",
         "nafems_le10  -  the NAFEMS LE10 thick elliptic plate: one stress at a point compared "
         "with the published value (the plate comes from fixtures/make_le10_plate.py)"),
        ("cantilever_plastic_increment",
         "plastic cantilever, load increment  -  cantilever_plastic_increment: the plastic increment "
         "of the tip deflection beyond a station (needs plasticity; a control run and a plastic run)"),
    ]
    # (M-2 slice A) the axis of the two beam cases: the int 0/1/2 the validators read, never a float.
    beam_axes = [("0", "x  (axis 0)"), ("1", "y  (axis 1)"), ("2", "z  (axis 2)")]
    beam_signs = [("1", "+  (the tip moves along +axis)"), ("-1", "-  (the tip moves along -axis)")]
    # The two roles of the plastic large-deflection case (the linear twin run carries no block).
    plastic_ld_roles = [
        ("plastic_nlgeom", "plastic_nlgeom  -  the large-deflection plastic run (names its control and twin runs)"),
        ("control", "control  -  the plasticity-only control run"),
    ]
    # G5.1.3.c: the one known-answer case of a MODAL run (analysis_options.MODAL_CASE), offered by
    # the same third option of "Write this configuration?" on a new modal run; its block is
    # {"case": "modal_cantilever"} only, judged by setup_config.validate_config like every case.
    modal_known_answer_cases = [
        (analysis_options.MODAL_CASE,
         f"{analysis_options.MODAL_CASE}  -  a beam clamped at one end face: its lowest natural "
         f"frequencies named by their mode shapes (needs one fully fixed face, at least "
         f"{analysis_options.MODAL_CASE_MIN_MODES} modes and no range)"),
    ]
    # G5.2.3.c: the one known-answer case of a BUCKLING run (analysis_options.BUCKLING_CASE), offered by
    # the same third option on a new buckling run; its block is {"case": "buckling_euler_column"}
    # only, judged by setup_config.validate_config like every case, on the run's own tags.
    buckling_known_answer_cases = [(analysis_options.BUCKLING_CASE, BUCKLING_CASE_LABEL)]
    # The numbers of the plastic case, in the order they are asked. "force" is signed (it must
    # match this run's own load; the headless check judges that). The values are written as typed.
    plastic_ld_numbers = [
        ("force", "Force on the load tag (N, signed; the same number as this run's load)", True),
        ("length", "Cantilever length (mm)", False),
        ("width", "Cantilever width (mm)", False),
        ("height", "Cantilever height (mm)", False),
        ("slab_half_width", "slab_half_width (mm)", False),
    ]
    # (C2b) the five numbers of the bar case, in the order the headless block lists them, with the
    # unit shown. The menu asks for them and writes them as typed; the headless checker judges them.
    bar_numbers = [
        ("delta", "The driven end moves by (delta, mm; negative = the other way)", True),
        ("length", "Bar length along the pull (mm)", False),
        ("width", "Bar width (mm)", False),
        ("height", "Bar height (mm)", False),
        ("youngs_modulus", "Young's modulus of the material (MPa)", False),
    ]

    def _tag_choice(question: str, optional: bool):
        """A tag of this run, picked by number (so the name is exactly the manifest's)."""
        names = sorted(entries)
        options = [(name, name) for name in names]
        if optional:
            options.append(("", "None - leave it out"))
        return ask_choice(question, options, default=len(options) if optional else None)

    def known_answer_step(_state: dict):
        state.pop("validation_block", None)
        if state.get("confirm") != "known_answer":
            return prompts.SKIP
        print()
        print("      A known-answer check compares the result with a closed-form answer and")
        print("      stops the run when they disagree. It does not make a result correct on")
        if buckling:
            # G5.2.3.c: the case's material and set-up (A1, A2), then the one case (no default, as
            # on a modal run). A refusal is printed in place with A3's last line and the set-up
            # goes back to "Write this configuration?" (C2, C4): nothing is written.
            for line in buckling_case_offer_lines(state["material"]):
                print(f"      {line}")
            case = ask_choice("Which known-answer check?", buckling_known_answer_cases, default=None)
            block = {"case": case}
            try:
                _check_known_answer(block)
            except PipelineError as exc:
                lines = str(exc).splitlines()
                if not (len(lines) > 2 and lines[0].startswith(KNOWN_ANSWER_REFUSED)
                        and lines[-1] == "Nothing was written."):
                    raise
                print()
                print(f"  {lines[0]}")
                for line in lines[1:-1]:
                    print(line)
                print(f"  {BUCKLING_CASE_NOT_YET}")
                raise prompts.GoBack() from None
            state["validation_block"] = block
            return
        if modal:
            print("      its own. This case asks for no numbers: its reference values are its own.")
            case = ask_choice("Which known-answer check?", modal_known_answer_cases, default=None)
            block = {"case": case}
            _check_known_answer(block)
            state["validation_block"] = block
            return
        print("      its own; the numbers asked here are written into run_config.py as typed.")
        case = ask_choice("Which known-answer check?", known_answer_cases, default=None)
        block: dict[str, Any] = {"case": case}
        if case == "hanging_bar_self_weight":
            target = _tag_choice("Tag at the free end of the bar (optional)?", optional=True)
            if target:
                block["target"] = target
        elif case == "cantilever_self_weight":
            block["target"] = _tag_choice("Which tag is the free tip of the cantilever?",
                                          optional=False)
        elif case == "bar_prescribed_displacement":
            print()
            print("      This check states its own numbers; they are not read from the run, so")
            print("      type the same delta as the prescribed displacement and the real bar size.")
            for key, question, signed in bar_numbers:
                block[key] = ask_number(question, allow_negative=signed)
        elif case == "cantilever_plastic_large_deflection":
            block = _plastic_ld_block()
        elif case in ("cantilever_end_load", "cantilever_udl"):
            block = _beam_block(case)
        elif case in ("cantilever_large_deflection", "bar_bilinear_plastic",
                      "bar_plastic_finite_strain"):
            block = _force_case_block(case)
        elif case == "nafems_le10":
            block = _le10_block()
        elif case == "cantilever_plastic_increment":
            block = _plastic_increment_block()
        _check_known_answer(block)
        state["validation_block"] = block

    def _beam_block(case: str) -> dict:
        """The block of cantilever_end_load / cantilever_udl (M-2 slice A). The menu asks, writes the
        typed numbers and has no rule of its own: setup_config.validate_config (next) judges force or
        pressure against the run's loads exactly as for a headless file, and the solve judges the
        rest. Key order: case, target, direction, force|pressure, length, width, height, then
        expected_sign (udl only). tolerance is not asked (the validator's default applies)."""
        udl = case == "cantilever_udl"
        print()
        print("      This check states its own numbers; they are not read from the run, so")
        print("      type the same " + ("pressure" if udl else "force") + " as this run's load and the real beam size.")
        if udl:
            print("      width is the face width the pressure acts on. CalculiX pressure is")
            print("      positive INTO the face. This check needs a pressure load; setup")
            print("      refuses a force-only run and a run with a force load beside the")
            print("      pressure load, so use one pressure load and no force load here.")
        target = _tag_choice("Which tag is the free tip of the cantilever?", optional=False)
        axis = ask_choice("Along which axis is the tip deflection measured?", beam_axes,
                          default=None)
        block: dict[str, Any] = {"case": case, "target": target,
                                 "direction": int(axis)}        # an int, never a float
        if udl:
            block["pressure"] = ask_number("Pressure (MPa; the same as this run's pressure load)",
                                           allow_negative=True)
        else:
            block["force"] = ask_number("Force on the tip tag (N, signed; the same number as "
                                        "this run's load)", allow_negative=True)
        block["length"] = ask_number("Cantilever length (mm)", allow_negative=False)
        block["width"] = ask_number("Cantilever width (mm)" + (", the face the pressure acts on" if udl else ""),
                                    allow_negative=False)
        block["height"] = ask_number("Cantilever height (mm)", allow_negative=False)
        if udl:
            sign = ask_choice("Which way must the tip deflect (checks the pressure acts the right way)?",
                              beam_signs, default=None)
            block["expected_sign"] = int(sign)
        return block

    def _force_case_block(case: str) -> dict:
        """The block of cantilever_large_deflection, bar_bilinear_plastic and bar_plastic_finite_strain
        (M-2 slice B). The menu asks, writes the typed numbers and has no rule of its own:
        setup_config.validate_config (next) judges the force against the run's loads and the ANALYSIS
        requirement (large deflection / plasticity) with the headless text, and the solve judges the
        rest. Key order: case, target, direction, force, length, width, height, then axis
        (cantilever_large_deflection only). tolerance and body_target are not asked (left out; the
        validator defaults apply)."""
        large = case == "cantilever_large_deflection"
        small_strain = case == "bar_bilinear_plastic"
        print()
        print("      This check states its own numbers; they are not read from the run, so")
        print("      type the same force as this run's load and the real " + ("beam" if large else "bar") + " size.")
        if large:
            print("      Needs large deflection switched on (setup refuses a run without it).")
            print("      The closed form is the elastica; the check compares the tip deflection and")
            print("      the shortening along the beam's own axis. Use one force load on the tip tag.")
            print("      Note (measured in one coarse Smoke test, ss304 beam, 8000 N, direction only):")
            print("      the validator said PASS, but the run itself ended with exit 2 on the separate")
            print("      yield gate, which applies to an elastic material: the elastic peak stress")
            print("      there (2426 MPa) was above the yield (215 MPa). The words 'Result NOT TRUSTED'")
            print("      are read from run.py; the test did not capture them.")
        else:
            print("      Needs a material with a plasticity curve and plasticity switched on"
                  + ("" if small_strain else ", AND large deflection") + " (setup refuses a run")
            print("      without them). One force load on the loaded end face; length is the bar")
            print("      length along the pull; width and height are its cross-section.")
            print("      Note (measured in coarse Smoke tests, 10 mm tet mesh, one bar, direction only):")
            print("      with the guided tag constraint, a fully clamped end, the validator FAILED a")
            print("      block that was judged correct (bilinear: -0.595% against the provisional 0.10%;")
            print("      finite strain: uniformity identity 0.67 against 1e-5). The cause is believed")
            print("      to be the clamp (inferred, not proven); a finer mesh was not tried.")
        if small_strain:
            print("      WARNING: this check is NOT refused when large deflection is also on, but its")
            print("      small-strain closed form is then not a fair comparison and the result ends")
            print("      INCONCLUSIVE, never PASS. For a plastic run with large deflection use")
            print("      bar_plastic_finite_strain instead.")
            analysis = state.get("analysis") or {}
            if analysis.get("nlgeom"):
                print("      Large deflection IS on for this run: the check will end INCONCLUSIVE.")
        if case == "bar_plastic_finite_strain":
            print("      body_target (the tag of the whole bar body, default BODY) is not asked and")
            print("      not written. The check reads the stresses over the node set called BODY when")
            print("      the run has a load or constraint tag of that name; otherwise it uses every")
            print("      node of the results, which for a uniform bar is the body.")
        if not large:
            print("      Control or comparison runs (for example an elastic control run) are separate")
            print("      runs, each set up by its own guided setup; this step writes only the block of")
            print("      THIS run. No sibling run is named in the block.")
        target = _tag_choice("Which tag is the loaded " + ("free tip of the cantilever?" if large else "end face of the bar?"),
                             optional=False)
        axis = ask_choice("Along which axis does the force act (the deflection or pull axis)?",
                          beam_axes, default=None)
        block: dict[str, Any] = {"case": case, "target": target,
                                 "direction": int(axis)}        # an int, never a float
        block["force"] = ask_number("Force on the tag (N, signed; the same number as this run's load)",
                                    allow_negative=True)
        block["length"] = ask_number(("Cantilever" if large else "Bar") + " length (mm)"
                                     + ("" if large else ", along the pull"), allow_negative=False)
        block["width"] = ask_number(("Cantilever" if large else "Bar") + " width (mm)", allow_negative=False)
        block["height"] = ask_number(("Cantilever" if large else "Bar") + " height (mm)", allow_negative=False)
        if large:
            length_axis = ask_choice("Along which axis does the cantilever's own length lie "
                                     "(the shortening is measured along it)?", beam_axes, default=None)
            block["axis"] = int(length_axis)
        return block

    def _le10_block() -> dict:
        """The block of nafems_le10 (M-2 slice C). Key order: case, point, component, reference (the
        validator's docstring order; no headless generator exists). The menu asks for exactly the keys
        the shared rule (solving.validation_block_options) and the validator read, writes the typed
        numbers (floats; point is a list of three) and has no rule of its own: setup_config.
        validate_config (next) gives the headless text. tolerance is not asked (the validator's
        default applies)."""
        print()
        print("      This check states its own numbers; they are not read from the run: type the")
        print("      coordinate (mm) of the node where the stress is read, the stress component and")
        print("      the published value (MPa; not zero, the error is divided by it).")
        print("      No geometry check exists at setup: the plate comes from")
        print("      fixtures/make_le10_plate.py, and a point that is not on a mesh node is found")
        print("      only at the solve, where it fails loudly. The mesh size and the tolerance are")
        print("      not asked (the check's own default tolerance applies).")
        print("      Note, qualifying 'fails loudly' above: it fails loudly only for a point farther")
        print("      than 1 mm from a node (the 1 mm limit is read from validation.py, not measured);")
        print("      a point within 1 mm is accepted silently as the nearest node. Measured in one")
        print("      Smoke test on a stand-in beam run (a corner node; not the LE10 plate, which was")
        print("      not run): a point 0.4 mm off the node passed. Exactly 1 mm was not tried.")
        point = [ask_number("Point x (mm)", allow_negative=True),
                 ask_number("Point y (mm)", allow_negative=True),
                 ask_number("Point z (mm)", allow_negative=True)]
        component = ask_choice("Which stress component is compared?",
                               [(c, c) for c in ("xx", "yy", "zz", "xy", "yz", "zx")], default=None)
        reference = ask_number("Published value of that stress (MPa, signed)", allow_negative=True)
        return {"case": "nafems_le10", "point": point, "component": component,
                "reference": reference}

    plastic_increment_roles = [
        ("control", "control  -  the elastic control run (writes no control_run)"),
        ("plastic", "plastic  -  the plastic run (names its control run)"),
    ]

    def _plastic_increment_block() -> dict:
        """The block of cantilever_plastic_increment (M-2 slice C). Key order as in the saved runs of
        projects/plasticity_cantilever: case, role, target, length, width, height, station,
        slab_half_width, then control_run (role plastic only). The force is not a key: run.py takes it
        from this run's own load. The menu has no rule of its own; setup_config.validate_config (next)
        gives the headless text (key rule, plasticity requirement). tolerance is not asked."""
        print()
        print("      Needs a material with a plasticity curve and plasticity switched on (setup")
        print("      refuses a run without them). The check compares the plastic increment of the")
        print("      tip deflection BEYOND the station with beam theory, not the whole tip value")
        print("      (the clamp's boundary layer would spoil that); length, width and height are")
        print("      the real cantilever size and are not read from the run.")
        print("      Note (measured on one mesh pair, direction only): the result depends on the")
        print("      mesh. A coarse mesh can FAIL this provisional check: 4 mm passed (+1.6% against")
        print("      the provisional 5%), 6 mm failed (-11.1%).")
        print("      If large deflection is also on, setup does NOT refuse it: the check then ends")
        print("      INCONCLUSIVE, never PASS.")
        analysis = state.get("analysis") or {}
        if analysis.get("nlgeom"):
            print("      Large deflection IS on for this run: the check will end INCONCLUSIVE.")
        print("      Two runs make this check: a control run (role control) and a plastic run (role")
        print("      plastic). The control run is a SEPARATE guided run, set up by its own guided")
        print("      setup; this step writes only the block of THIS run. For role plastic the name")
        print("      of the control run is typed and is NOT looked up now, and the results of the")
        print("      control run and of any sibling run are not checked at setup: a typo or an")
        print("      unsolved control run shows up only as INCONCLUSIVE after the solve.")
        role = ask_choice("Which role does this run have?", plastic_increment_roles, default=None)
        target = _tag_choice("Which tag is the tip face the force acts on?", optional=False)
        numbers: dict[str, float] = {}
        for key, question, signed in (
                ("length", "Cantilever length (mm)", False),
                ("width", "Cantilever width (mm)", False),
                ("height", "Cantilever height (mm)", False),
                ("station", "Station x1 (mm from the fixed end; 0 or more, less than the length)", True),
                ("slab_half_width", "slab_half_width (mm)", False)):
            if key == "slab_half_width":
                print()
                print("      slab_half_width must equal the mesh element size you will use for")
                print("      this run. That can be checked only after the Mesh step (it comes later);")
                print("      a different size is found only after the solve.")
            numbers[key] = ask_number(question, allow_negative=signed)
        block: dict[str, Any] = {"case": "cantilever_plastic_increment", "role": role, "target": target,
                                 **numbers}
        if role == "plastic":
            block["control_run"] = ask_text("Name of the control run (typed, not checked now)")
        return block

    def _plastic_ld_block() -> dict:
        """The block of cantilever_plastic_large_deflection, keys in the order of the headless
        generator (tools/make_plastic_ld_benchmark.py _validation). The menu has no rule here and
        refuses nothing early: setup_config.validate_config (next) judges what it judges, the
        presolve check (LD_VALIDATION_CONFIG) and the solve judge the rest, as for a headless file."""
        print()
        print("      PROVISIONAL: tetrahedral meshes only; the tolerances are provisional and a")
        print("      coarse run is a direction only. Three runs make this check: a control run")
        print("      (plasticity only), a linear twin run (plasticity, no large deflection) and")
        print("      the large-deflection run. The runs are set up one by one (each by its own")
        print("      guided setup); this step writes only the block of THIS run. The twin needs")
        print("      no block. The names of the other runs are typed here and are NOT looked up")
        print("      now: a typo shows up only as INCONCLUSIVE after the solve.")
        role = ask_choice("Which role does this run have?", plastic_ld_roles, default=None)
        target = _tag_choice("Which tag carries the load (the free end)?", optional=False)
        clamp_target = _tag_choice("Which tag is the clamped end?", optional=False)
        numbers: dict[str, float] = {}
        for key, question, signed in plastic_ld_numbers:
            if key == "slab_half_width":
                print()
                print("      slab_half_width must equal the mesh element size you will use for")
                print("      this run (the Mesh step comes later; a different size is found only")
                print("      after the solve).")
            numbers[key] = ask_number(question, allow_negative=signed)
        block: dict[str, Any] = {
            "case": "cantilever_plastic_large_deflection", "role": role, "target": target,
            "clamp_target": clamp_target,
            "direction": 1,                                  # the int 1, never asked, never a float
            "force": numbers["force"], "length": numbers["length"], "width": numbers["width"],
            "height": numbers["height"],
            "station": cfg.VALIDATION_PLASTIC_LD_STATION_MM,  # the one public constant, not asked
            "slab_half_width": numbers["slab_half_width"],
        }
        if role == "plastic_nlgeom":
            block["control_run"] = ask_text("Name of the control run (typed, not checked now)")
            block["twin_run"] = ask_text("Name of the linear twin run (typed, not checked now)")
        return block

    def _check_known_answer(block: dict) -> None:
        """Hand the block to the headless checker. The run's context (tags, run name) gives the same
        problems with and without the block, so only the problems the block adds are reported.
        G5.2.3.c: on a buckling run the checker is given the run's own tags (run_tags=entries: the
        tags replicated or picked for this run), which the buckling case's face tests read."""
        from tagging import setup_config
        constraints, loads = collect()
        config: dict[str, Any] = {"material": state["material"], "constraints": constraints,
                                  "loads": loads}
        if current_gravity() is not None:
            config["gravity"] = current_gravity()
        if current_symmetry_plane():
            config["symmetry_plane"] = current_symmetry_plane()
        if state["analysis"]:
            config["analysis"] = state["analysis"]
        name = current_run_name()
        run_tags = entries if buckling else None
        without = setup_config.validate_config(project_dir, name, config, run_tags=run_tags)
        with_block = setup_config.validate_config(project_dir, name, {**config, "validation": block},
                                                  run_tags=run_tags)
        added = [p for p in with_block if p not in without]
        if added:
            body = "\n".join(f"  {i}. {p}" for i, p in enumerate(added, 1))
            raise PipelineError(
                f"{KNOWN_ANSWER_REFUSED} ({len(added)} problem"
                f"{'s' if len(added) != 1 else ''}):\n{body}\nNothing was written.")

    def known_answer_confirm_step(_state: dict):
        block = state.get("validation_block")
        if block is None:
            return prompts.SKIP
        from tagging import setup_config
        print()
        print("  This block will be written into run_config.py:")
        for line in setup_config.validation_block_source(block).splitlines():
            print(f"      {line}")
        confirm = ask_choice("Write this configuration with this known-answer check?",
                             [("yes", "Yes"), ("no", "No, cancel")], default=1)
        if confirm == "no":
            raise PipelineError("Cancelled. Nothing was written.")

    def _known_answer_source() -> str | None:
        block = state.get("validation_block") if state.get("confirm") == "known_answer" else None
        if block is None:
            return None
        from tagging import setup_config
        return setup_config.validation_block_source(block)

    steps: list = []
    for name, entry in sorted(entries.items()):
        tag_defaults = _existing_defaults_for_tag(existing_config, name) if existing_config else None
        steps += _entity_steps(name, entry, tag_defaults, verbose, log_lines, modal=modal,
                               buckling=buckling)
    # asked again by modal_support_step when no tag is a support, and by buckling_roles_step when
    # no tag carries a load or none is a support (G5.2.3.a)
    entity_steps.extend(steps)
    if modal:
        # G5.1.3.a: supports, material, modes, range, then the summary and the confirmation.
        steps += [modal_support_step, modal_material_step, modes_step, frequency_range_step,
                  summary_step, overwrite_step, confirm_step,
                  known_answer_step, known_answer_confirm_step]
    elif buckling:
        # G5.2.3.a: the check of the roles, material, number of factors, then the summary and the
        # confirmation; G5.2.3.c: on a new run its third option, the buckling known-answer check.
        steps += [buckling_roles_step, buckling_material_step, buckling_factors_step,
                  summary_step, overwrite_step, confirm_step,
                  known_answer_step, known_answer_confirm_step]
    elif history_run:
        # G8.2.3.a: the static questions a load history keeps (no symmetry plane, large deflection,
        # plastic material or known-answer check), then H1 to H4, the check of the whole history,
        # the summary and the confirmation (Yes / No).
        steps += [gravity_use_step, gravity_direction_step, gravity_g_step, check_roles_step,
                  history_material_step, gravity_material_step, strain_step,
                  history_duration_step, history_count_step, *history_curve_steps,
                  history_any_curve_step, history_unused_step, history_response_step,
                  history_check_step, summary_step, overwrite_step, confirm_step]
    else:
        steps += [gravity_use_step, gravity_direction_step, gravity_g_step, gravity_validation_step,
                  check_roles_step, material_step, gravity_material_step,
                  symmetry_step, nlgeom_step, strain_step, summary_step, overwrite_step, confirm_step,
                  known_answer_step, known_answer_confirm_step]
    # Set on every path (G5.1.3.a): the static path's nlgeom_step and strain_step set it as before;
    # the modal path's modes and range steps set the modal block; the buckling path's factor step
    # sets the buckling block (G5.2.3.a).
    state["analysis"] = None
    if history_edit:
        # G8.2.3.b1 (E1): the run's own answers seeded as the defaults of the history questions
        old_history = getattr(existing_config, "HISTORY", None) or {}
        state["material"] = getattr(existing_config, "MATERIAL", None)
        if "duration" in old_history:
            state["history_duration"] = old_history["duration"]
        if "output_count" in old_history:
            state["history_count"] = old_history["output_count"]
        response = old_history.get("response")
        state["history_response"] = next((name for name in entries if isinstance(response, str)
                                          and str(name).upper() == response.strip().upper()), None)
        for key, name in old_named.items():
            record = curve_answers(key)
            if name in run_curves:
                record["choice"], record["uses"] = "use", name
            else:
                record["unknown"] = name
        state["run_curve_edits"] = {name: seed_run_curve(name, spec) for name, spec in run_curves.items()}
        if isinstance(getattr(existing_config, "ANALYSIS", None), dict):
            state["analysis"] = existing_raw_analysis if existing_raw_analysis else None
    prompts.run_chain(steps, state)

    constraints, loads = collect()
    material = state["material"]
    symmetry_plane = current_symmetry_plane()
    analysis = state["analysis"]
    run_name = current_run_name()
    run_dir = run_layout.run_root(project_dir, run_name)
    config_path = run_layout.config_file(run_dir)

    if modal:
        # G5.1.3.a: the modal configuration about to be written, judged once more by the rules of
        # `fea setup --config` (no load, gravity, prescribed displacement or symmetry plane ever
        # reaches run_config.py of a modal run); a fault of the questions above stops here, loudly.
        # G5.1.3.c: with the VALIDATION it will carry (the edited run's own, or the known-answer
        # block of a new run), judged by modal_problems and modal_case_problems as well.
        validation = (carried[1] if carried is not None else
                      state.get("validation_block") if state.get("confirm") == "known_answer"
                      else None)
        problems = [message for _, message in analysis_options.analysis_problems(analysis)]
        problems += [message for _, message in analysis_options.modal_problems(
            constraints=constraints, loads=loads, symmetry_plane=symmetry_plane,
            gravity_present=current_gravity() is not None, validation=validation,
            **modal_material_facts(material))]
        problems += [message for _, message in analysis_options.modal_case_problems(
            validation, analysis_spec=analysis, constraints=constraints, tag_dims=tag_dims)]
        if problems:
            raise PipelineError(" ".join(problems) + " Nothing was written.")
    if buckling:
        # G5.2.3.a (R-2 c): the buckling configuration about to be written, judged once more by the
        # rules of `fea setup --config` (analysis_problems, buckling_problems with the material's
        # plasticity fact); a fault of the questions above (a configuration with no load or no
        # support among them) stops here, loudly.
        # G5.2.3.a2: on an edit with the VALIDATION it keeps, and the case's rule on the run's tags
        # (the second guard of A2; E4). G5.2.3.c: on a new run with the known-answer block chosen.
        validation = (carried[1] if carried is not None else
                      state.get("validation_block") if state.get("confirm") == "known_answer"
                      else None)
        problems = buckling_write_problems(
            analysis, constraints, loads, symmetry_plane, current_gravity() is not None, material,
            validation=validation, geometry=entries)
        if problems:
            raise PipelineError(" ".join(problems) + " Nothing was written.")
    history_parts = None
    if history_run:
        # G8.2.3.a: the history about to be written, judged once more by history_problems (the
        # rule module of `fea setup --config`); a fault of the questions above stops here, loudly.
        problems = history_problems_now()
        if problems:
            raise PipelineError(" ".join(message for _, message in problems) + " Nothing was written.")
        history_parts = history_now()
        constraints, loads = history_parts[2], history_parts[3]

    if not run_dir.exists() or run_record.is_leftover_run_folder(run_dir):
        problem = check_directory_name(run_name)
        if problem is not None:
            raise PipelineError(f"Invalid run name {run_name!r}: {problem}.")

    existing_text = None
    if existing_config is not None:
        # An edit patches the existing file in place: only the assignments whose value changed
        # are replaced; the docstring, hand-written comments, ELEMENT_SIZE and VALIDATION stay
        # byte for byte, and answering every question with its default changes nothing.
        from tagging import config_patch
        existing_text = config_path.read_bytes().decode("utf-8")
        history_patch: dict = {}
        gravity_now = current_gravity()
        if history_parts is not None:
            # G8.2.3.b1 (A4): the constraints, loads AND gravity history_check_step judged, with
            # their curves; CURVES and HISTORY patched in place, each only when it differs by value
            curves, history, _, _, gravity_now, sources = history_parts
            history_patch = {"curves": curves, "history": history,
                             "curve_comments": history_comment_lines(curves, sources)}
        patched = config_patch.patch_setup_values(
            existing_text, material, constraints, loads, symmetry_plane, analysis,
            gravity=gravity_now, **history_patch)
        if not patched.ok:
            raise PipelineError(f"{patched.reason} Nothing was written.")
        rendered = patched.new_text
        if history_parts is not None:
            # G8.2.3.b1 (A4): the patched text read back (parsed, never executed) and judged by the
            # rule module once more before it is written
            from tagging import copy_run
            snapshot = copy_run.read_snapshot_from_text(rendered)
            problems = history_options.history_problems(
                curves=snapshot.curves, history=snapshot.history, loads=snapshot.loads,
                constraints=snapshot.constraints, gravity=snapshot.gravity,
                analysis=snapshot.analysis, validation=snapshot.validation,
                symmetry_plane=snapshot.symmetry_plane, tag_names=list(entries))
            if problems:
                raise PipelineError("Internal error: the edited run_config.py breaks the rules of a "
                                    "load history (" + " ".join(message for _, message in problems)
                                    + "). Nothing was written.")
    elif history_parts is not None:
        # G8.2.3.a: the one shared writer, with the curves, the history and the CSV sources (the
        # call render_from_config makes for `fea setup --config`)
        curves, history, _, _, gravity, sources = history_parts
        rendered = render_config(
            material, constraints, loads, project, run_name,
            symmetry_plane=symmetry_plane, analysis=analysis,
            validation_source=(carried[0] if carried else _known_answer_source()),
            gravity=gravity, curves=curves, history=history, csv_sources=sources or None,
        )
    else:
        rendered = render_config(
            material, constraints, loads, project, run_name,
            symmetry_plane=symmetry_plane, analysis=analysis,
            validation_source=(carried[0] if carried else _known_answer_source()),
            gravity=current_gravity(),
        )

    if edit:
        # Checked AGAIN directly before the write (work review C-24): a background run can have
        # been started on this run while the questions stood open. RunLocked is a PipelineError,
        # as at the first check; nothing was written.
        run_lock.refuse_if_locked(run_dir)
    if tags_choice == "replicate":
        # Immediately before the folder is made: a cancel before this point deleted nothing.
        run_record.remove_leftover_run_folder(project_dir, run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    if tags_choice == "replicate":
        run_record.replicate_manifest(tags_run_dir, run_dir)
    if tags_choice in ("replicate", "new"):
        # Manifest and record first, run_config.py last: a listed run always has its tags.
        run_record.write_record(run_dir, run_record.KIND_NORMAL, tags_source=tags_source)
    if rendered != existing_text:
        config_path.write_bytes(rendered.encode("utf-8"))
    _flush_setup_log(run_dir, log_lines)

    if history_run:
        # G8.2.3.a (M-4, A1): the lines of `fea setup --config` for the written file (the read-back
        # of history_options), then the next steps: a history is checked, not solved (E-1)
        from tagging import setup_config
        print()
        for line in setup_config.written_message(config_path).splitlines():
            print(f"  {line}")
        print()
        print("  Check the boundary conditions are on the right faces, then check the run:")
        print(f"      fea view {project} {run_name} --tags")
        print(f"      fea presolve-check {project} {run_name}")
        print(f"  {HISTORY_NOT_SOLVED}")
        print()
        return config_path
    print()
    print(f"  Written: {config_path}")
    if buckling:
        # G5.2.3.a: the second line `fea setup --config` prints for a written buckling run
        # (setup_config.written_message)
        print(f"  {analysis_options.BUCKLING_LOADS_SCALED}")
    print()
    print("  Check the boundary conditions are on the right faces, then run it:")
    print(f"      fea view {project} {run_name} --tags")
    print(f"      fea run {project} {run_name}")
    print()
    return config_path


def _parser():
    """The argument parser of `python -m tagging.setup_run` (the word --json is taken out before
    it parses: core.json_stdout)."""
    import argparse

    parser = argparse.ArgumentParser(description="Build a run configuration by answering questions.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name", nargs="?", default=None)
    parser.add_argument("--edit", action="store_true",
                        help="Pre-fill every question with the named run's "
                             "current values instead of a generic default.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print full warning detail (e.g. the offset "
                             "sanity-check warning) to the terminal instead "
                             "of a short notice, matching this project's "
                             "console/log split elsewhere.")
    parser.add_argument("--config", type=Path, default=None, metavar="FILE.json",
                        help="Non-interactive: write the run from this JSON file instead "
                             "of asking questions (no prompts, no Gmsh window). Required "
                             "fields: material, constraints, loads; every missing field is "
                             "listed at once. The one word - reads the JSON text from "
                             "standard input. See tagging/setup_config.py.")
    parser.add_argument("--no-physical-defaults", action="store_true",
                        help="With --config: refuse a configuration that leaves out a physical "
                             "value the validator would fill in (today: gravity g, 9810.0 "
                             "mm/s^2). Without this word such a value is filled in as before.")
    return parser


def _write_from_config(args, notes=None) -> Path:
    """The `--config` route of a parsed command line; the checks that come before the file."""
    if args.edit:
        raise PipelineError("--config and --edit cannot be combined: a run written from a "
                            "file is never edited in place; write a new run.")
    if not args.run_name:
        raise PipelineError("--config needs the run name: fea setup <project> <run> --config FILE.json")
    from tagging import setup_config
    return setup_config.write_run_from_config_file(
        args.project_dir, args.run_name, args.config,
        physical_defaults=not args.no_physical_defaults, notes=notes)


def config_json_body(argv: list[str]) -> dict:
    """The ONE body of `python -m tagging.setup_run <project folder> <run> --config FILE|- --json`
    (schema: tagging.setup_config.json_body). It prints nothing to stdout itself: every line the
    writer would print stands in `notes`. An interrupt is not caught."""
    from core import json_stdout
    from core.resource_policy import ResourceStop
    from tagging import setup_config

    args, fault = json_stdout.parse(_parser(), json_stdout.without_flag(list(argv)))
    if args is None:
        return setup_config.json_body("usage_error", fault)
    project, run = Path(args.project_dir).name, args.run_name
    if args.config is None:
        return setup_config.json_body(
            "usage_error", "--json is the answer form of --config: give --config FILE.json or "
                           "--config - (the guided set-up asks questions and has no JSON body).",
            project=project, run=run)
    notes: list[str] = []
    try:
        path = _write_from_config(args, notes)
    except setup_config.ConfigRefused as exc:
        return setup_config.json_body("refused", str(exc), project=project, run=run,
                                      problems=exc.problems, notes=notes)
    except ResourceStop as exc:
        return setup_config.json_body("resource_stop", str(exc), project=project, run=run, notes=notes)
    except PipelineError as exc:
        return setup_config.json_body("error", str(exc), project=project, run=run, notes=notes)
    return setup_config.json_body("written", setup_config.written_message(path), project=project, run=run,
                                  run_config=str(path), notes=notes)


def main(argv: list[str] | None = None) -> int:
    import contextlib
    import sys

    from core import json_stdout
    from core.logging_setup import setup_logging

    words = sys.argv[1:] if argv is None else list(argv)
    if json_stdout.requested(words):
        # Called in process (a test, cli.py): what Python prints while the body is built goes to
        # stderr, then the ONE object is printed. The process entry below moves the descriptor.
        from tagging import setup_config
        try:
            with contextlib.redirect_stdout(sys.stderr):
                body = config_json_body(words)
        except Exception as exc:  # noqa: BLE001 - one body on every ending
            body = setup_config.json_error_body(f"{type(exc).__name__}: {exc}")
        sys.stdout.write(setup_config.json_text(body))
        return body["exit_code"]

    args = _parser().parse_args(words)

    if args.config is not None:
        path = _write_from_config(args)
        from tagging import setup_config
        for line in setup_config.written_message(path).splitlines():
            print(f"  {line}")
        return 0

    if args.no_physical_defaults:
        raise PipelineError("--no-physical-defaults is a word of --config: the guided set-up asks "
                            "for every value.")

    setup_logging()
    import logging
    logging.disable(logging.INFO)

    setup_run(args.project_dir, args.run_name, edit=args.edit, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    import sys
    from core import json_stdout
    from core.resource_policy import EXIT_CODE_RESOURCE_STOP, ResourceStop
    if json_stdout.requested(sys.argv[1:]):
        # `--json`: ONE JSON object on stdout on every ending. Descriptor 1 is moved to stderr
        # first (Gmsh's own output and every print land there), the body is the last write.
        from tagging import setup_config
        sys.exit(json_stdout.run_process(lambda: config_json_body(sys.argv[1:]),
                                         setup_config.json_error_body, setup_config.json_text))
    try:
        sys.exit(main())
    except (prompts.GoBack, prompts.ChainCancelled):
        # Typed /b at the first question or /q anywhere: a normal return to
        # the menu, nothing written.
        print("\n  Cancelled. Nothing was written.\n")
        sys.exit(0)
    except ResourceStop as exc:
        print(f"\n  {exc}\n")
        sys.exit(EXIT_CODE_RESOURCE_STOP)
    except PipelineError as exc:
        print(f"\n  {exc}\n")
        sys.exit(1)
