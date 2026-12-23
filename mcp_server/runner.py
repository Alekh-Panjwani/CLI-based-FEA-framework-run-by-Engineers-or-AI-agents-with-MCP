"""Synchronous subprocess runner of the MCP door: one command of the coverage table, one envelope.

run_command(command, params) builds the argv ONLY from the typed parameters of that command's
entry in coverage.json, lets names_guard check every project and run word, starts the command as
ONE real process (a list of words, no shell; stdin is the null device; stdout and stderr are
captured; FEA_NO_GUI=1 forced) and returns the envelope of envelope.py. It prints nothing.

What is returned, and what can still be raised:
  - EVERY fault that comes before the launch is the envelope "refused", exit_code null, and NO
    process is started; nothing is raised there (one net around all the checks). A fault of the
    request (a command that is not in the table, a name the guard does not list, a value that
    cannot be passed to the command, a bad timeout_s) keeps the plain `next` text. A value that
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
ENV_NO_GUI = "FEA_NO_GUI"
ENV_WORKSPACE = "FEA_WORKSPACE"
ENV_ENCODING = "PYTHONIOENCODING"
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
    if kind == "choice":
        if type(value) is not str or value not in spec["choices"]:
            _refuse(f"parameter '{name}' must be one of {spec['choices']}")
        return value
    if kind == "tag_name":
        if type(value) is not str or TAG_NAME.fullmatch(value) is None:
            _refuse(f"parameter '{name}' must be a tag name (letters, digits, underscore)")
        return value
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
    _refuse(f"parameter '{name}' has a type this runner does not know: {kind}")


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
        if declared[name]["type"] not in ("project", "run"):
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


def _start_and_wait(argv: list, cwd: str, env: dict, limit: float):
    """(return code, or None when the time limit ended it; stdout bytes; stderr bytes). An exception
    of the launch call itself leaves as it is (nothing was started); an exception that comes after
    the start leaves as WaitFailed, after the group was ended."""
    options = {"start_new_session": True} if os.name == "posix" else {}
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, **options)
    try:
        try:
            out, err = process.communicate(timeout=limit)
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
        for stream in (process.stdout, process.stderr):
            try:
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
                   "presolve-check", "tagging.resolve"); any other word is refused
    params         {name: value} of that command's typed parameters; an unknown or extra name, a
                   missing required one, a wrong type or a criteria nested deeper than the limit of
                   core.tagging_json is refused before any process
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
        returncode, out, err = _start_and_wait(argv, str(folder), child_env, limit)
    except WaitFailed as failure:
        return envelope.wait_failure(command, entry, failure)
    except (OSError, ValueError) as error:
        return envelope.launch_failure(command, entry, error)
    stdout = out.decode("utf-8", errors="replace")
    stderr = err.decode("utf-8", errors="replace")
    if returncode is None:
        return envelope.timed_out(command, entry, limit, stdout, stderr)
    return envelope.interpret(command, entry, returncode, stdout, stderr)
