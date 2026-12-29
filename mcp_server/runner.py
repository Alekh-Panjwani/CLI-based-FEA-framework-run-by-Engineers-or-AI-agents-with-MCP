"""Synchronous subprocess runner of the MCP door: one command of the coverage table, one envelope.

run_command(command, params) builds the argv ONLY from the typed parameters of that command's
entry in coverage.json, lets names_guard check every project and run word, starts the command as
ONE real process (a list of words, no shell; stdin is the null device; stdout and stderr are
captured; FEA_NO_GUI=1 forced) and returns the envelope of envelope.py. It prints nothing.
A command whose entry has the slot "stdin" gets the JSON text of that ONE parameter on its
standard input instead of the null device (a configuration: never an argv word, never a file).
The types of a NEW name and of a STEP path (new_project_name, new_run_name, step_path) are
checked here before the launch, like every other type; this runner writes and removes nothing.
A command whose entry has the slot "precheck" (G6.5.6.a: start-study) has its typed values judged
TOGETHER by that check after the guard and before the launch, by the pipeline's OWN parsers
(imported at call time, never restated here); a value they refuse is the envelope "refused" with
the pipeline's own line, and no process is started.

What is returned, and what can still be raised:
  - EVERY fault that comes before the launch is the envelope "refused", exit_code null, and NO
    process is started; nothing is raised there (one net around all the checks). A fault of the
    request (a command that is not in the table, a name the guard does not list, a value that
    cannot be passed to the command, a value the pipeline's own parsers refuse in a precheck, a
    bad timeout_s) keeps the plain `next` text. A value that
    cannot be passed is a whole number too long to be written as text, or a criteria nested
    deeper than the limit of core.tagging_json (the one rule tagging.resolve reads too; refused
    here, so no process is started for it). A fault of the SERVER's set-up (the coverage file,
    the workspace, a pipeline module that cannot be imported, a folder that cannot be listed, any
    other exception) has data.reason = the class name of the fault and a `next` text that says
    the client cannot mend it.
  - The launch call itself: OSError and ValueError are the envelope "error" ("could not be
    started"). Another exception class from the launch call (a caller's `environ` that holds a
    value that is not a text: TypeError) is NOT caught and leaves this call.
  - After the start: a time limit, and any exception from the wait, are the envelope "error",
    exit_code null; the summary says that the process WAS started and that its group was ended.
  - KeyboardInterrupt and SystemExit are never caught (the group is still ended on the way out).

Contract for callers:
  - The call BLOCKS until the child ends or its time limit passes: call it from a worker thread,
    never from the protocol loop.
  - The child runs in its own session. Its whole process group is ended on every way out of this
    call, but it is NOT ended when the server process itself exits or is killed.
Standard library only at import time; importing this module prints nothing.
"""
import json
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

from mcp_server import coverage, envelope, names_guard

CLI_SCRIPT_NAME = "cli.py"
GRACE_S = 5.0       # PROVISIONAL: wait for the pipes and the exit status after the group was ended
TAG_NAME = re.compile(r"[A-Za-z0-9_]+")
# The field keys of a report, joined by commas (or the one word "all"): letters, digits and
# underscore only. Which keys a result file holds is the command's answer, not this door's.
FIELD_LIST = re.compile(r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*")
# ONE field key (the field of a picture, GM.20.2.c1): the form of one member of FIELD_LIST. Which
# keys exist, and which of them a result file holds, is the command's answer, not this door's.
FIELD_KEY = re.compile(r"[A-Za-z0-9_]+")
# The id of a background job as `fea start-run` gives it (core.run_job.JOB_ID, restated: no pipeline
# module is imported at import time).
JOB_ID = re.compile(r"job-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
SCALE_WORDS = ("default", "true", "auto")     # the words of `--scale` of view.py, restated: view.py is never imported
# The name of a material as `fea edit-run --material` takes it: letters, digits, underscore, hyphen
# and dot, the first character no hyphen and no dot. Which materials exist is the command's answer.
MATERIAL_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
AXIS_WORDS = ("x", "y", "z")                  # the axis words of `fea edit-run --axis TAG=x|y|z`, restated
ENV_NO_GUI = "FEA_NO_GUI"
ENV_WORKSPACE = "FEA_WORKSPACE"
ENV_ENCODING = "PYTHONIOENCODING"
STEP_SUFFIXES = (".step", ".stp")     # the command's own rule (cli.check_step_source), restated: cli.py is never imported
# Exceptions of the checks before the launch that a value of the REQUEST causes: a whole number too
# long to be written as text (ValueError), and a criteria nested deeper than the limit of
# core.tagging_json (that module's CriteriaTooDeep, a ValueError, raised in _plain_text BEFORE the
# value is written as JSON). RecursionError stays listed for a value that cannot be written for its
# nesting; the depth rule now refuses a criteria long before that. Every other class that is not a
# Refusal is taken as a fault of the server's set-up.
REQUEST_FAULTS = (ValueError, RecursionError)


class WaitFailed(Exception):
    """The child WAS started and the wait for it raised; its process group has been ended."""


def default_root() -> Path:
    """The pipeline folder: the parent of mcp_server/."""
    return Path(__file__).resolve().parent.parent


def _refuse(reason: str):
    raise names_guard.Refusal(reason)


def _finite(value) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _number_text(value) -> str:
    return str(value) if type(value) is int else repr(value)


def number_list_text(values) -> str:
    """The ONE writer of the text of a number_list (the element sizes of a convergence study): the
    members, each as _number_text writes it, joined by commas with no blank. The study's own
    reader of `--sizes` (tools.convergence._parse_sizes) reads the same numbers back from it. The
    members are judged by the caller (_plain_text); nothing is checked here."""
    return ",".join(_number_text(value) for value in values)


def _tag_pair(name: str, value, second: str) -> tuple:
    """(tag, the other member) of an object {"tag": NAME, second: ...} with exactly these two keys
    and a tag by the tag-name rule; a Refusal otherwise. The other member is judged by the caller."""
    if type(value) is not dict or set(value) != {"tag", second}:
        _refuse(f"parameter '{name}' must be an object with exactly the keys 'tag' and '{second}'")
    tag = value["tag"]
    if type(tag) is not str or TAG_NAME.fullmatch(tag) is None:
        _refuse(f"parameter '{name}': 'tag' must be a tag name (letters, digits, underscore)")
    return tag, value[second]


def _plain_text(name: str, spec: dict, value):
    """The argv text of a parameter that is not a project or a run (a flag stays true / false).
    A json_object nested deeper than the limit of core.tagging_json leaves this function as that
    module's CriteriaTooDeep (a ValueError, NOT a Refusal): it is caught nowhere but by the one
    net of run_command, which answers it as a fault of the request."""
    kind = spec["type"]
    if kind == "flag":
        if type(value) is not bool:
            _refuse(f"parameter '{name}' must be true or false")
        return value
    if kind == "positive_int":
        if type(value) is not int or value <= 0:
            _refuse(f"parameter '{name}' must be a positive whole number")
        return str(value)
    if kind == "positive_number":
        if not _finite(value) or value <= 0:
            _refuse(f"parameter '{name}' must be a positive finite number")
        return _number_text(value)
    if kind == "number":
        # A finite number of either sign (a force value). It reaches the command inside ONE word
        # that begins with the option's name (the form `joined`), so a minus sign is never an option.
        if not _finite(value):
            _refuse(f"parameter '{name}' must be a finite number (not a text, not true / false)")
        return _number_text(value)
    if kind == "number_list":
        # A list of ONE or more finite numbers of either sign (the sizes of a convergence study).
        # Only the FORM is judged here: one size alone, a zero and a negative size are the
        # study's own refusals. The text reaches the command inside ONE word that begins with
        # the option's name (the form `joined`), so a leading minus sign is never an option.
        if type(value) is not list or not value or not all(_finite(part) for part in value):
            _refuse(f"parameter '{name}' must be a list of one or more finite numbers, such as [5, 4] "
                    f"(not a text, not an empty list; no member may be true / false, null, a text "
                    f"or a list)")
        return number_list_text(value)
    if kind == "watch_list":
        # The watched quantities of a convergence study (G6.5.6.a): a list of ONE or more texts,
        # each ONE item as `fea converge --watch` takes it (KIND:TAG or KIND:TAG@PCT). They reach
        # the command as ONE word joined by commas (the form `joined`), which the study splits
        # again at each comma: a member that holds a comma would become two items, so it is
        # refused here, as is a member with white space or another character that cannot be
        # printed. Only the FORM is judged here; what a member says is judged by the study's own
        # parser in the entry's precheck (_precheck), and whether its tag is a tag of the run by
        # the study itself.
        if type(value) is not list or not value or any(type(member) is not str for member in value):
            _refuse(f"parameter '{name}' must be a list of one or more texts, each ONE watched "
                    f"quantity KIND:TAG or KIND:TAG@PCT, such as [\"disp:LOAD\", \"mises:HOLE@3\"] "
                    f"(not a text, not an empty list; no member may be a number, true / false, null "
                    f"or a list)")
        for member in value:
            if "," in member or not member.isprintable() or any(char.isspace() for char in member):
                _refuse(f"parameter '{name}': the member {member!r:.80} holds a comma, white space or "
                        f"a character that cannot be printed; give each quantity as a member of its "
                        f"own, such as [\"disp:A\", \"disp:B\"]")
        return ",".join(value)
    if kind == "allow_object":
        # The allowable changes of a convergence study's two verdicts in percent (G6.5.6.a): an
        # object of ONE or more keys, each value a finite number (not true / false). It reaches the
        # command as ONE word KEY=PCT joined by commas (the form `joined`), each number as
        # _number_text writes it. A key that holds a comma, '=' or white space would change the
        # items the study reads, so it is refused here. Only the FORM is judged here: which keys
        # exist and which percents are allowed is the study's own parser, in the precheck.
        if type(value) is not dict or not value:
            _refuse(f"parameter '{name}' must be an object of one or more allowable changes in "
                    f"percent, such as {{\"disp\": 1.5, \"stress\": 5}} (not a text, not an empty "
                    f"object)")
        items = []
        for key, number in value.items():
            if (type(key) is not str or "," in key or "=" in key or not key.isprintable()
                    or any(char.isspace() for char in key)):
                _refuse(f"parameter '{name}': the key {key!r:.80} holds a comma, '=', white space or a "
                        f"character that cannot be printed")
            if not _finite(number):
                _refuse(f"parameter '{name}': the value of {key!r:.80} must be a finite number in "
                        f"percent (not a text, not true / false, not null)")
            items.append(f"{key}={_number_text(number)}")
        return ",".join(items)
    if kind == "tag_number":
        tag, number = _tag_pair(name, value, "value")
        if not _finite(number):
            _refuse(f"parameter '{name}': 'value' must be a finite number (not a text, not true / false)")
        return f"{tag}={_number_text(number)}"
    if kind == "tag_axis":
        tag, axis = _tag_pair(name, value, "axis")
        if type(axis) is not str or axis not in AXIS_WORDS:
            _refuse(f"parameter '{name}': 'axis' must be one of {list(AXIS_WORDS)}")
        return f"{tag}={axis}"
    if kind == "material_name":
        if type(value) is not str or MATERIAL_NAME.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be a material name (letters, digits, underscore, hyphen "
                    f"and dot; the first character a letter, a digit or an underscore)")
        return value
    if kind == "choice":
        if type(value) is not str or value not in spec["choices"]:
            _refuse(f"parameter '{name}' must be one of {spec['choices']}")
        return value
    if kind == "tag_name":
        if type(value) is not str or TAG_NAME.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be a tag name (letters, digits, underscore)")
        return value
    if kind == "field_list":
        if type(value) is not str or FIELD_LIST.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be ONE text of field keys joined by commas, or 'all' "
                    f"(letters, digits, underscore and comma only; no blank)")
        return value
    if kind == "field_key":
        if type(value) is not str or FIELD_KEY.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be ONE field key, such as \"U\" or \"S_Mises\" (letters, "
                    f"digits and underscore only: no comma, no blank, no path)")
        return value
    if kind == "job_id":
        if type(value) is not str or JOB_ID.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be a job id as start_run gave it in data.job "
                    f"(job-YYYYMMDD-HHMMSS-xxxxxx)")
        return value
    if kind == "report_scale":
        if type(value) is str:
            if value not in SCALE_WORDS:
                _refuse(f"parameter '{name}' must be one of {list(SCALE_WORDS)} or a positive finite number")
            return value
        if not _finite(value) or value <= 0:
            _refuse(f"parameter '{name}' must be one of {list(SCALE_WORDS)} or a positive finite number")
        return _number_text(value)
    if kind == "vector3":
        if type(value) not in (list, tuple) or len(value) != 3 or not all(_finite(part) for part in value):
            _refuse(f"parameter '{name}' must be three finite numbers")
        return ",".join(repr(float(part)) for part in value)
    if kind == "json_object":
        # The ONE depth rule of a criteria (the rule tagging.resolve reads too), FIRST and for a
        # value of any type: a list nested too deep gets the same answer as an object. The
        # pipeline module is imported here, never at import time. The fault of the rule is not
        # caught here and is not turned into a Refusal.
        from core import tagging_json
        tagging_json.check_criteria_depth(value)
        if type(value) is not dict:
            _refuse(f"parameter '{name}' must be a JSON object, not a text")
        try:
            return json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as error:
            _refuse(f"parameter '{name}' cannot be written as JSON: {error}")
    if kind == "new_project_name":
        _new_name(name, value, "project")
        return value
    if kind == "step_path":
        _step_path(name, value)
        return value
    if kind == coverage.STDIN_TYPE:
        # A configuration: one JSON object of strict JSON. The criteria depth rule of json_object
        # does NOT apply to it (a configuration is deeper by its form); the command's own
        # validator judges what it holds.
        if type(value) is not dict:
            _refuse(f"parameter '{name}' must be a JSON object, not a {type(value).__name__}")
        try:
            return json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as error:
            _refuse(f"parameter '{name}' cannot be written as strict JSON: {error}")
    _refuse(f"parameter '{name}' has a type this runner does not know: {kind}")


def _precheck(check: str, texts: dict) -> None:
    """The check named by an entry's slot "precheck" (coverage.PRECHECKS), on the texts of the
    typed values (a flag as true / false; a parameter that was not given is not in `texts`).
    A Refusal when the pipeline's own rules refuse the values; nothing otherwise.

    convergence_words (start-study, G6.5.6.a): the study's OWN parsers, in the order the study
    itself runs them (tools.convergence._study_body): parse_auto on --auto with --sizes, --force,
    --ratio and --max-steps; then parse_watch on the --watch word and parse_allow on the --allow
    word (the parameter change_limits), each exactly as the command line will hold it. The module is imported here, at call time
    (never at import time: no pipeline module then). A refusal keeps the study's own line, which
    names the command's option words (--watch for watch, --max-steps for max_steps). What the study
    can only judge with the run itself (a tag the run does not hold, a run that holds a study
    already, a node ceiling) is not judged here: it arrives in run_status. An exception of another
    class leaves this function as it is (the one net of run_command answers it)."""
    if check != "convergence_words":
        _refuse(f"the precheck {check!r} is not a check this runner knows")
    from tools import convergence
    try:
        convergence.parse_auto(texts.get("auto") is True, "sizes" in texts, texts.get("force") is True,
                               texts.get("ratio"), texts.get("max_steps"))
        if "watch" in texts:
            convergence.parse_watch([texts["watch"]])
        if "change_limits" in texts:
            convergence.parse_allow([texts["change_limits"]])
    except convergence.StudyRefused as refusal:
        _refuse(f"refused by the study's own check of its words (tools.convergence), before any "
                f"process: {refusal}")


def _new_name(name: str, value, what: str) -> None:
    """A NEW project or run name: a text that passes the pipeline's own folder-name rule
    (core.names.check_directory_name, imported at call time). Whether a PROJECT name is taken
    stays the command's answer; a run name is also held against the project (_new_run_name)."""
    if type(value) is not str:
        _refuse(f"parameter '{name}' must be a text, not {type(value).__name__}")
    from core import names
    reason = names.check_directory_name(value)
    if reason is not None:
        _refuse(f"parameter '{name}': {value!r:.80} cannot be the name of a new {what}: {reason}")


def _new_run_name(name: str, value, project_dir: Path) -> None:
    """A NEW run name of the project folder the guard checked. Refused when ANYTHING of that name
    stands under the project's runs folder (a run, a folder with or without a setup folder, a
    file, a link), or when a staging entry `.creating_<run>` stands in the project folder: the
    command would remove such a leftover, and this door removes nothing."""
    _new_name(name, value, "run")
    from core import run_layout
    # WINDOWS-UNTESTED [W-MCP-003]: a name is held against the entries of the runs folder ignoring letter case and with os.path.lexists, as on macOS; a Windows junction or a reserved name that exists in another form is assumed to be seen the same way | RISK: MEDIUM | VERIFY: a Windows run of T9 of tests/test_mcp_write_tools_gm32a.py (folder, file, link, staging entry, letter-case twin) must show every row refused and no file changed
    runs = run_layout.runs_dir(project_dir)
    lowered = value.lower()
    taken = [entry for entry in (sorted(os.listdir(runs)) if os.path.isdir(runs) else [])
             if entry.lower() == lowered]
    if taken or os.path.lexists(os.path.join(runs, value)):
        found = os.path.join(runs, taken[0] if taken else value)
        kind = ("a link" if os.path.islink(found) else "a folder" if os.path.isdir(found) else "a file")
        _refuse(f"parameter '{name}': {kind} named {os.path.basename(found)!r} already stands in the "
                f"runs folder of {project_dir.name}; a run is never overwritten and this tool removes "
                f"nothing. Take another run name (a name left behind by an interrupted set-up is "
                f"freed at the terminal only)")
    staging = os.path.join(project_dir, f".creating_{value}")
    if os.path.lexists(staging):
        _refuse(f"parameter '{name}': the staging entry {os.path.basename(staging)!r} of an interrupted "
                f"set-up stands in the project folder of {project_dir.name}; this tool removes nothing. "
                f"Take another run name (the name is freed at the terminal only)")


def _step_path(name: str, value) -> None:
    """A STEP file: a text, an absolute path, an existing regular file, and BOTH the name given
    and the real path it resolves to end in a STEP suffix (a link named x.step that points to
    another kind of file is refused). No folder of the disk is excluded."""
    # WINDOWS-UNTESTED [W-MCP-004]: os.path.isabs, isfile and realpath judge a STEP path as on POSIX; a drive-relative path (C:x.step), a UNC path and a link that cannot be resolved are assumed to be refused or resolved by these calls | RISK: MEDIUM | VERIFY: a Windows run of the step_path rows of T5 must show each refused, and a C:\...\x.step path accepted and copied
    if type(value) is not str:
        _refuse(f"parameter '{name}' must be a text, not {type(value).__name__}")
    if value == "" or "\x00" in value or "\n" in value or "\r" in value:
        _refuse(f"parameter '{name}' is empty or holds a character no path of a STEP file has")
    if not os.path.isabs(value):
        _refuse(f"parameter '{name}' must be an absolute path, not {value!r:.200}")
    if os.path.isdir(value):
        _refuse(f"parameter '{name}': {value!r:.200} is a folder, not a STEP file")
    if not os.path.isfile(value):
        _refuse(f"parameter '{name}': the file {value!r:.200} does not exist")
    real = os.path.realpath(value)
    for shown in (value, real):
        if not shown.lower().endswith(STEP_SUFFIXES):
            _refuse(f"parameter '{name}': {shown!r:.200} is not a .step or .stp file")


def _words(command: str, entry: dict, params, environ) -> list:
    """The words after the entry point, from the typed parameters only; a Refusal otherwise."""
    if type(params) is not dict:
        _refuse("the parameters must be an object of named values")
    declared = entry["parameters"]
    for name in params:
        if type(name) is not str or name not in declared:
            _refuse(f"unknown parameter {name!r}; {command} takes: {sorted(declared) or 'no parameter'}")
    for name, spec in declared.items():
        if spec["required"] and name not in params:
            _refuse(f"required parameter '{name}' is missing")
    for group in entry["exclusive"]:
        if sum(1 for name in group if name in params) > 1:
            _refuse(f"give only one of {group}")
    texts, folders = {}, {}
    for name, value in params.items():
        if declared[name]["type"] not in ("project", "run", "new_run_name"):
            texts[name] = _plain_text(name, declared[name], value)
    for name, value in params.items():
        if declared[name]["type"] == "project":
            folders[name] = names_guard.project_folder(value, environ)
            texts[name] = value
    for name, value in params.items():
        if declared[name]["type"] == "run":
            if len(folders) != 1:
                _refuse(f"run '{name}' needs exactly one project")
            names_guard.run_folder(next(iter(folders.values())), value)
            texts[name] = value
        elif declared[name]["type"] == "new_run_name":
            if len(folders) != 1:
                _refuse(f"new run '{name}' needs exactly one project")
            _new_run_name(name, value, next(iter(folders.values())))
            texts[name] = value
    if coverage.PRECHECK_FIELD in entry:
        _precheck(entry[coverage.PRECHECK_FIELD], texts)
    words = []
    for item in entry["argv"]:
        if type(item) is str:
            words.append(item)
        elif "project_dir" in item:
            words.append(str(folders[item["project_dir"]]))
        elif "flag" in item:
            if texts.get(item["flag"]) is True:
                words.append(item["word"])
        elif item["value"] in texts:
            text = texts[item["value"]]
            if type(text) is not str:
                _refuse(f"parameter '{item['value']}' has no text form")
            if "joined" in item:
                # ONE word that starts with the option's own name: a negative number inside it
                # cannot be read as an option (the two-word form would be).
                words.append(item["joined"] + text)
                continue
            if text.startswith("-"):
                _refuse(f"parameter '{item['value']}' would be read as an option")
            if "option" in item:
                words.extend([item["option"], text])
            else:
                words.append(text)
    return words


def _stdin_bytes(entry: dict, params):
    """The bytes for the child's standard input: the JSON text of the ONE parameter the entry's
    "stdin" slot names (already checked by _words), or None when the entry has no such slot or
    the parameter was not given (the child then reads the null device, as every other command)."""
    name = entry.get(coverage.STDIN_FIELD)
    if name is None or type(params) is not dict or name not in params:
        return None
    return json.dumps(params[name], allow_nan=False).encode("utf-8")


def _time_limit(entry: dict, timeout_s):
    """The time limit of this call in seconds: the table's, or the caller's own when it is a finite
    number above 0 (not a bool, not a text); a Refusal otherwise, BEFORE any process."""
    if timeout_s is None:
        return entry["timeout_s"]
    if not _finite(timeout_s) or timeout_s <= 0:
        _refuse(f"timeout_s must be a finite number above 0, not {type(timeout_s).__name__} {timeout_s!r:.40}")
    return timeout_s


def _refused_before_launch(label: str, error: Exception) -> dict:
    """The envelope of ANY exception of the checks before the launch (nothing was started). The
    guard's and the loader's own sentences are kept as they are; the text of another exception is
    put on one line and cut to 300 characters."""
    kind = type(error).__name__
    if isinstance(error, names_guard.SetupFault):
        return envelope.refused(f"{label}{error}", error.fault)
    if isinstance(error, names_guard.Refusal):
        return envelope.refused(f"{label}{error}")
    if isinstance(error, coverage.CoverageError):
        return envelope.refused(f"{label}{error}", kind)
    reason = " ".join(str(error).split())[:300]
    if isinstance(error, REQUEST_FAULTS):
        return envelope.refused(f"{label}a value of the request cannot be passed to the command "
                                f"({kind}: {reason})")
    return envelope.refused(f"{label}the server could not check the request ({kind}: {reason})", kind)


def _end_group(process) -> None:
    """End the child's whole process group (the child, and whatever it started in that group)."""
    # WINDOWS-UNTESTED [W-MCP-002]: no process group on Windows, only the first child is ended there | RISK: HIGH | VERIFY: a Windows run of TableP P4 must show the grandchild ended (a job object may be needed)
    if hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        try:
            process.kill()
        except OSError:
            pass


def _start_and_wait(argv: list, cwd: str, env: dict, limit: float, stdin_data=None):
    """(return code, or None when the time limit ended it; stdout bytes; stderr bytes). An exception
    of the launch call itself leaves as it is (nothing was started); an exception that comes after
    the start leaves as WaitFailed, after the group was ended. stdin_data: None = the child's
    standard input is the null device; bytes = they are written to it and it is then closed."""
    options = {"start_new_session": True} if os.name == "posix" else {}
    # WINDOWS-UNTESTED [W-MCP-005]: the configuration is written to the child's standard input as UTF-8 bytes through a pipe and the pipe is closed; the child (cli.py, then tagging.setup_run, which inherits it) is assumed to read it whole with PYTHONIOENCODING=utf-8 as on POSIX | RISK: MEDIUM | VERIFY: a Windows run of T2 must show run_config.py byte-identical to the terminal's, with a configuration that holds a non-ASCII tag name refused by the validator's own sentence and not by a decoding error
    process = subprocess.Popen(argv, cwd=cwd, env=env,
                               stdin=subprocess.DEVNULL if stdin_data is None else subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    try:
        try:
            out, err = process.communicate(input=stdin_data, timeout=limit)
            return process.returncode, out, err
        except subprocess.TimeoutExpired:
            _end_group(process)
            try:
                out, err = process.communicate(timeout=GRACE_S)
            except subprocess.TimeoutExpired as late:
                out, err = late.stdout, late.stderr
            return None, out or b"", err or b""
    except Exception as error:
        raise WaitFailed(f"{type(error).__name__}: {' '.join(str(error).split())[:300]}") from error
    finally:
        _end_group(process)
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        try:
            process.wait(timeout=GRACE_S)
        except subprocess.TimeoutExpired:
            pass


def run_command(command, params=None, *, environ=None, root=None, python=None, timeout_s=None,
                coverage_file=None) -> dict:
    """Run one command of the coverage table and return its envelope (schema: envelope.build).

    command        a command id of coverage.json ("list", "summary", "run", "mesh", "tag", "reaction",
                   "presolve-check", "tagging.resolve", "status", "materials", "new", "setup",
                   "view", "start-run", "run-status", "stop-run", "start-study", "view-picture",
                   "start-check"); any
                   other word is refused
    params         {name: value} of that command's typed parameters; an unknown or extra name, a
                   missing required one, a wrong type, a criteria nested deeper than the limit of
                   core.tagging_json, or values the entry's precheck refuses (start-study: the
                   study's own parsers, _precheck) is refused before any process
    environ        the environment mapping of the child AND of the guard (default os.environ); the
                   child gets a copy with FEA_NO_GUI=1, PYTHONIOENCODING=utf-8 and FEA_WORKSPACE set
                   to the workspace folder the guard checked
    root, python   the pipeline folder and the interpreter (defaults: the parent of mcp_server/,
                   sys.executable)
    timeout_s      overrides the command's time limit of coverage.json for this call: a finite
                   number above 0 (not a bool, not a text), else refused before any process
    coverage_file  another coverage file (tests); a malformed one is refused, never replaced

    Never fill environ, root, python, timeout_s or coverage_file from a client's text.
    """
    label = ""
    try:
        table = coverage.load(coverage_file)
        if type(command) is not str or command not in table:
            _refuse(f"unknown command {command!r:.80}; the commands are: {sorted(table)}")
        label = f"{command}: "
        entry = table[command]
        source = os.environ if environ is None else environ
        words = _words(command, entry, {} if params is None else params, source)
        workspace = names_guard.workspace_folder(source)
        stdin_data = _stdin_bytes(entry, params)
        limit = _time_limit(entry, timeout_s)
        folder = default_root() if root is None else Path(root)
        program = sys.executable if python is None else str(python)
        if entry["entry"] == "module":
            argv = [program, "-m", entry["module"], *words]
        else:
            argv = [program, str(folder.joinpath(CLI_SCRIPT_NAME)), *words]
        child_env = dict(source)
        child_env[ENV_NO_GUI] = "1"
        child_env[ENV_ENCODING] = "utf-8"
        child_env[ENV_WORKSPACE] = str(workspace)
    except Exception as error:      # the ONE net of the checks before the launch: nothing was started
        return _refused_before_launch(label, error)
    try:
        if stdin_data is None:
            returncode, out, err = _start_and_wait(argv, str(folder), child_env, limit)
        else:
            returncode, out, err = _start_and_wait(argv, str(folder), child_env, limit, stdin_data=stdin_data)
    except WaitFailed as failure:
        return envelope.wait_failure(command, entry, failure)
    except (OSError, ValueError) as error:
        return envelope.launch_failure(command, entry, error)
    stdout = out.decode("utf-8", errors="replace")
    stderr = err.decode("utf-8", errors="replace")
    if returncode is None:
        return envelope.timed_out(command, entry, limit, stdout, stderr)
    return envelope.interpret(command, entry, returncode, stdout, stderr)
