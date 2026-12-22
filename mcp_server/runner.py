"""Synchronous subprocess runner of the MCP door: one command of the coverage table, one envelope.

run_command(command, params) builds the argv ONLY from the typed parameters of that command's
entry in coverage.json, lets names_guard check every project and run word, starts the command as
ONE real process (a list of words, no shell; stdin is the null device; stdout and stderr are
captured; FEA_NO_GUI=1 forced) and returns the envelope of envelope.py. It prints nothing and
raises nothing for a bad request: a request that is not in the table, or a name the guard does
not list, is the envelope "refused", and NO process is started.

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
    """The argv text of a parameter that is not a project or a run (a flag stays true / false)."""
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
    """(return code, or None when the time limit ended it; stdout bytes; stderr bytes)."""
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
                   missing required one or a wrong type is refused before any process
    environ        the environment mapping of the child AND of the guard (default os.environ); the
                   child gets a copy with FEA_NO_GUI=1, PYTHONIOENCODING=utf-8 and FEA_WORKSPACE set
                   to the workspace folder the guard checked
    root, python   the pipeline folder and the interpreter (defaults: the parent of mcp_server/,
                   sys.executable)
    timeout_s      overrides the command's time limit of coverage.json for this call
    coverage_file  another coverage file (tests); a malformed one is refused, never replaced
    """
    try:
        table = coverage.load(coverage_file)
    except coverage.CoverageError as error:
        return envelope.refused(str(error))
    if type(command) is not str or command not in table:
        return envelope.refused(f"unknown command {command!r}; the commands are: {sorted(table)}")
    entry = table[command]
    source = os.environ if environ is None else environ
    try:
        words = _words(command, entry, {} if params is None else params, source)
        workspace = names_guard.workspace_folder(source)
    except names_guard.Refusal as refusal:
        return envelope.refused(f"{command}: {refusal}")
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
    limit = entry["timeout_s"] if timeout_s is None else timeout_s
    try:
        returncode, out, err = _start_and_wait(argv, str(folder), child_env, limit)
    except (OSError, ValueError) as error:
        return envelope.launch_failure(command, entry, error)
    stdout = out.decode("utf-8", errors="replace")
    stderr = err.decode("utf-8", errors="replace")
    if returncode is None:
        return envelope.timed_out(command, entry, limit, stdout, stderr)
    return envelope.interpret(command, entry, returncode, stdout, stderr)
