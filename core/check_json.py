"""The ONE JSON body of `fea check <project> [run] ... --json` (GM.20.2.c3).

tools/check_solver_determinism.py (the process that runs the check) builds its body with
build_body(); cli.py builds the refusals it makes before a child exists with refusal_body() and the
body of its safety net with net_body(), and reads a child's stdout back with read_child_body().
Nothing in this module prints, reads a file or imports another pipeline module.

The status words and their exit codes (STATUS_CODES):
    deterministic 0, non_deterministic 2, not_compared 0, usage_error 2, error 1, help 0,
    locked 1 (the run is held by another live process, or its lock could not be checked; no solve
    was started and nothing was changed), not_static 1 (the run's run_config.py asks for an
    analysis type other than static: refused before the lock and before any solve, G5.1.2.d1),
    load_history 1 (the run's run_config.py holds a load history, HISTORY or CURVES: refused before
    the lock and before any solve; the check compares one final state, G8.2.2.c),
    and the refusals of cli.py: unknown_project 1, no_solved_run 1, ambiguous_run 1.
The keys of a body are described in the docstring of tools/check_solver_determinism.py.
"""

import json
import math

COMMAND = "check"

DETERMINISTIC = "deterministic"
NON_DETERMINISTIC = "non_deterministic"
NOT_COMPARED = "not_compared"
USAGE_ERROR = "usage_error"
ERROR = "error"
HELP = "help"
LOCKED = "locked"
NOT_STATIC = "not_static"
LOAD_HISTORY = "load_history"
UNKNOWN_PROJECT = "unknown_project"
NO_SOLVED_RUN = "no_solved_run"
AMBIGUOUS_RUN = "ambiguous_run"

STATUS_CODES = {DETERMINISTIC: 0, NON_DETERMINISTIC: 2, NOT_COMPARED: 0, USAGE_ERROR: 2, ERROR: 1,
                HELP: 0, LOCKED: 1, NOT_STATIC: 1, LOAD_HISTORY: 1, UNKNOWN_PROJECT: 1,
                NO_SOLVED_RUN: 1, AMBIGUOUS_RUN: 1}
"""The exit code that belongs to each status word; read_child_body() holds a child's body to it."""


def _clean(value):
    """JSON-safe copy: non-finite floats become the strings 'nan' / 'inf' (strict JSON has none)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def build_body(status: str, exit_code: int, message: str, *, project, run, input_name, solver,
               trials, pinned: bool, sweep: bool, results: list, solves_run: int,
               trial_folders_left: list) -> dict:
    """The body of a check process (tools/check_solver_determinism.py), on every path of it."""
    body = {
        "command": COMMAND,
        "status": status,
        "exit_code": exit_code,
        "read_only": False,
        "mode": "sweep" if sweep else ("pinned" if pinned else "unpinned"),
        "pinned": pinned,
        "sweep": sweep,
    }
    if not pinned:
        body["describes_real_runs"] = False
    body.update({
        "project": project, "run": run, "input": input_name,
        "solver": solver, "trials": trials,
        "results": results,
        # "deterministic" is None where one solve was compared with nothing: in neither list
        "safe_threads": [r["threads"] for r in results if r["deterministic"] is True],
        "unsafe_threads": [r["threads"] for r in results if r["deterministic"] is False],
        "solves_run": solves_run,
        "trial_folders_left": trial_folders_left,
        "message": message,
    })
    if status in (ERROR, USAGE_ERROR, LOCKED):
        body["error"] = message   # the error message under the key "error" (equal to "message")
    return body


def refusal_body(status: str, exit_code: int, message: str, **fields) -> dict:
    """A refusal of cli.py before any check process: nothing was started, nothing was written."""
    body = {"command": COMMAND, "status": status, "exit_code": exit_code, "project": None,
            "run": None, "read_only": False, "results": [], "solves_run": 0, "trial_folders_left": []}
    body.update(fields)
    body["message"] = message
    body["error"] = message
    return body


def net_body(message: str, child_exit_code: int) -> dict:
    """The body of cli.py's safety net: the check process did not deliver its own. Status error,
    exit code 1. What the process had started is not known, so solves_run and trial_folders_left
    are null, never 0 or empty; no result is claimed. child_exit_code is the child's raw return
    code (negative: ended by that signal) and stands on this body only."""
    return {"command": COMMAND, "status": ERROR, "exit_code": STATUS_CODES[ERROR], "project": None,
            "run": None, "read_only": False, "results": [], "solves_run": None,
            "trial_folders_left": None, "child_exit_code": child_exit_code, "message": message,
            "error": message}


def dumps(body: dict) -> str:
    """The text a check process writes to stdout: the object and ONE newline, strict JSON."""
    return json.dumps(_clean(body), indent=2, allow_nan=False) + "\n"


def read_child_body(data: bytes, returncode: int) -> dict | None:
    """The body a check process wrote, key for key, or None when its stdout cannot be passed on.

    A body only when the bytes are exactly ONE JSON object with command "check", a known status
    word, and an exit_code that is a whole number, equals the child's return code and belongs to
    that status. Everything else (empty, cut off, stray text, a mismatch) is None, which is never a
    verdict."""
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("command") != COMMAND:
        return None
    status, code = body.get("status"), body.get("exit_code")
    if not isinstance(status, str) or status not in STATUS_CODES:
        return None
    if type(code) is not int or code != returncode or code != STATUS_CODES[status]:
        return None
    return body
