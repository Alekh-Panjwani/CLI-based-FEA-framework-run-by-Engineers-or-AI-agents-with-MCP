"""The ONE JSON body of `fea run <project> [run] --json` (GM.1.2.b).

run.py (the process that runs the analysis) and cli.py (the refusals it makes before a child exists,
and the safety net around the child) all build their body with build_body() below. The schema (the
flag, every key, the eight status words and their exit codes) is the docstring of build_body(): it
stands there and nowhere else. Nothing in this module prints, reads a file or imports another
pipeline module.
"""

import json

COMMAND = "run"

OK = "ok"
UNTRUSTED = "untrusted"
RESOURCE_STOP = "resource_stop"
ERROR = "error"
UNKNOWN_RUN = "unknown_run"
USAGE_ERROR = "usage_error"
UNKNOWN_PROJECT = "unknown_project"
AMBIGUOUS_RUN = "ambiguous_run"

EXIT_CODES = {OK: 0, UNTRUSTED: 2, RESOURCE_STOP: 3, ERROR: 1, UNKNOWN_RUN: 1, USAGE_ERROR: 2,
              UNKNOWN_PROJECT: 1, AMBIGUOUS_RUN: 1}
"""The exit code that belongs to each status word (the exit codes of run.py and of cli.py's refusals).
build_body() refuses a pair that is not in this table; the status is never looked up FROM a code."""

STATUS_WORDS = tuple(EXIT_CODES)


def build_body(status: str, exit_code: int, message: str, *, project: str | None = None,
               run: str | None = None, run_folder: str | None = None, summary_path: str | None = None,
               untrusted_reasons: list | None = None, stop_reason: str | None = None,
               check_id: str | None = None, child_exit_code: int | None = None) -> dict:
    """The body of `fea run <project> [run] --json` for one outcome. This docstring is the schema.

    `fea run <project> [run] --json` (also `python run.py <project_dir> <run> --json`) writes exactly
    ONE JSON object and one newline to stdout and nothing else. All human text (progress, banners,
    the stop or error block) goes to stderr, unchanged. The word --json may stand anywhere after
    `run`; only the exact word selects it. The command is NOT read-only: it solves and writes into
    the run folder.

    Keys on EVERY body
        command        "run"
        status         one of the eight words below: the verdict. It is set where the outcome is
                       decided and is never worked out from the exit number.
        exit_code      the process exit code; fixed per status (EXIT_CODES), so exit 2 alone is
                       ambiguous (untrusted and usage_error): read status
        read_only      false
        project        the project folder name, in full also when a prefix was typed; null when no
                       project was established (usage_error, unknown_project, a body from the net)
        run            the run name; null when no existing run was established (usage_error,
                       unknown_project, ambiguous_run, unknown_run, a body from the net)
        run_folder     the run folder, only when THIS command started the run; else null
        summary_path   the run_summary.txt THIS command wrote; null when it wrote none (also when
                       the write failed: a file left by an earlier run is never reported)
        message        narrative text; "" when status is ok
        error          null when status is ok; otherwise equal to message

    Status words (exit code)
        ok               (0)  completed, every check passed
        untrusted        (2)  completed and results written, but the result is NOT trusted
        resource_stop    (3)  the resource policy refused to solve or stopped the solver; run
                              incomplete
        error            (1)  a refusal or an error; no trusted result
        unknown_run      (1)  the project has no such run; nothing was started
        usage_error      (2)  the command line of run.py was not accepted (also --help with --json:
                              the usage text is on stderr); nothing was started
        unknown_project  (1)  no project word, no such project, or several match; nothing was
                              started
        ambiguous_run    (1)  no run was named and the project has none or several; nothing was
                              started

    Extra keys (present only as said; no other key exists)
        untrusted_reasons   with untrusted: the reasons, in the pipeline's own words (a list of
                            strings)
        stop_reason         with resource_stop: the reason token of the stop (node_ceiling,
                            memory_budget, mesh_stopped, time_limit, memory_exceeded, ram_minimum, ...)
        check_id            with error, only when a named pre-solve check refused the run
        child_exit_code     with error, only in a body written by the safety net in cli.py: run.py
                            did not deliver one body that matches its exit code; this is its raw
                            return code (negative = ended by that signal). Such a body says nothing
                            about the run.

    No result numbers are in the body (they stay in the run folder). The text form (dumps) is strict
    JSON, ASCII only.

    Raises ValueError for anything outside the schema: an unknown status word, an exit code that does
    not belong to the status, a message with ok or none without it, an extra key with the wrong status
    or a missing one. A caller must never be able to write a body that contradicts itself."""
    if not isinstance(status, str) or status not in EXIT_CODES:
        raise ValueError(f"unknown status word {status!r}")
    if type(exit_code) is not int or exit_code != EXIT_CODES[status]:
        raise ValueError(f"exit code {exit_code!r} does not belong to status {status!r} "
                         f"(expected {EXIT_CODES[status]})")
    if not isinstance(message, str) or (status == OK) != (message == ""):
        raise ValueError(f"status {status!r} with message {message!r}: the message is empty for ok "
                         f"and only for ok")
    if (untrusted_reasons is not None) != (status == UNTRUSTED):
        raise ValueError(f"untrusted_reasons belongs to status untrusted and only to it (status {status!r})")
    if (stop_reason is not None) != (status == RESOURCE_STOP):
        raise ValueError(f"stop_reason belongs to status resource_stop and only to it (status {status!r})")
    if status != ERROR and (check_id is not None or child_exit_code is not None):
        raise ValueError(f"check_id and child_exit_code belong to status error only (status {status!r})")
    if child_exit_code is not None and type(child_exit_code) is not int:
        raise ValueError(f"child_exit_code must be a whole number, not {child_exit_code!r}")

    body = {"command": COMMAND, "status": status, "exit_code": exit_code, "read_only": False,
            "project": project, "run": run, "run_folder": run_folder, "summary_path": summary_path}
    if untrusted_reasons is not None:
        body["untrusted_reasons"] = [str(reason) for reason in untrusted_reasons]
    if stop_reason is not None:
        body["stop_reason"] = str(stop_reason)
    if check_id is not None:
        body["check_id"] = str(check_id)
    if child_exit_code is not None:
        body["child_exit_code"] = child_exit_code
    body["message"] = message
    body["error"] = None if status == OK else message
    return body


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON (a NaN is refused, not
    written) and ASCII only (non-ASCII characters are escaped, so no console encoding can break it)."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"


def read_child_body(data: bytes, returncode: int) -> dict | None:
    """The body a `run.py ... --json` child wrote, or None when its stdout cannot be passed on.

    Passed on only when the bytes are exactly ONE JSON object (nothing before or after it but white
    space) with command "run", a known status word, and an exit_code that is a whole number, equals
    the child's return code and belongs to that status. Everything else is None: the safety net in
    cli.py then writes its own error body."""
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("command") != COMMAND:
        return None
    status, code = body.get("status"), body.get("exit_code")
    if not isinstance(status, str) or status not in EXIT_CODES:
        return None
    if type(code) is not int or code != returncode or code != EXIT_CODES[status]:
        return None
    return body
