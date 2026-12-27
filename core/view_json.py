"""The ONE JSON body of `fea view <project> <run> --report --json` (GM.3.2.b).

build_body() builds every body of the command and its docstring is the schema. view.py (the
command) and cli.py (its own refusals) build every body with it. Nothing in this module prints,
reads a file or imports another pipeline module: a body holds only what its caller established
and handed in.
"""

import json

COMMAND = "view"

OK = "ok"
NO_RESULTS = "no_results"
SOLVE_FAILED = "solve_failed"
UNKNOWN_PROJECT = "unknown_project"
UNKNOWN_RUN = "unknown_run"
ERROR = "error"
USAGE_ERROR = "usage_error"
LOCKED = "locked"
NOT_STATIC = "not_static"
LOAD_HISTORY = "load_history"

EXIT_CODES = {OK: 0, NO_RESULTS: 1, SOLVE_FAILED: 1, UNKNOWN_PROJECT: 1, UNKNOWN_RUN: 1, ERROR: 1,
              USAGE_ERROR: 2, LOCKED: 1, NOT_STATIC: 1, LOAD_HISTORY: 1}
"""The exit code that belongs to each status word: the codes `fea view` has without --json (0 done,
1 a refusal or an error, 2 a command line that was not accepted). A status is never looked up FROM
a code."""

KEYS = ("command", "status", "exit_code", "project", "run", "report_path", "report_data_path",
        "images", "fields", "increment", "message")


def build_body(status: str, message: str, *, project: str | None = None, run: str | None = None,
               report_path: str | None = None, report_data_path: str | None = None,
               images: list | None = None, fields: list | None = None,
               increment: int | None = None, static_or_modal: bool = True) -> dict:
    """One body of `fea view <project> <run> --report --json`: the same eleven keys in every status.
    With status not_static on a run whose type is neither static nor modal (a buckling run, or a
    type word no door knows) the key increment is left out: ten keys (G5.2.1.b2).

        command           "view"
        status            "ok"               the report was written (exit code 0)
                          "no_results"       the run holds no results: no results folder, or no
                                             result file of this run and none of another job name (1)
                          "solve_failed"     the marker of a run not completed stands: no solve has
                                             completed since the last start of this run (it failed,
                                             was ended, was refused before its solve, or is still
                                             running); nothing is rendered (1)
                          "unknown_project"  no project word, a word that is no project, or a
                                             project folder that does not exist (1)
                          "unknown_run"      the project has no complete run of that name (1)
                          "error"            every other fault the command words itself: an unknown
                                             field key, an increment the run does not hold, an old
                                             run layout, a result file under another job name, no
                                             run word, a fault nobody foresaw (1)
                          "usage_error"      the command line was not accepted, or --json stands
                                             with neither --report nor --picture (2)
                          "locked"           another process is writing into this run and holds
                                             its lock, or the lock file could not be checked
                                             (core/run_lock.py); nothing was rendered, converted
                                             or written (1)
                          "not_static"       the run's run_config.py asks for an analysis type
                                             other than static (a modal run, or a type word no
                                             door knows): the report shows a static result only;
                                             no result file was read and nothing was written
                                             (G5.1.2.d) (1)
                          "load_history"     the run's run_config.py holds a load history
                                             (HISTORY or CURVES): the report reads one final
                                             state and does not read a load history in this
                                             version; no result file was read and nothing was
                                             written; every key stands, increment null
                                             (G8.2.2.c) (1)
                          The word is set by the PLACE in the code that met the fault, never by
                          reading a message text.
        exit_code         the code of the status word (EXIT_CODES); the process ends with it
        project, run      the project folder's name and the run name, null where not established
        report_path       the HTML report, an absolute path; null unless status is "ok"
        report_data_path  the JSON data file beside it; null unless status is "ok"
        images            the PNG files rendered for this report, absolute paths, in the order of
                          `fields`; [] unless status is "ok"
        fields            the field keys rendered; [] unless status is "ok"
        increment         the increment number rendered (a whole number); null unless status is
                          "ok"; absent with status "not_static" on a run whose type is neither
                          static nor modal (static_or_modal False)
        message           one text: what was done, or why nothing was
    static_or_modal: not a key. True (the default) keeps every key. False is set by the caller,
    with status "not_static" only, when it read the run's type word and that word is neither
    "static" nor "modal"; the body then has no key increment.
    A pair of status and a set value that does not fit the rules above is a ValueError: no body is
    built from it."""
    if status not in EXIT_CODES:
        raise ValueError(f"unknown status word {status!r}")
    if type(message) is not str or not message.strip():
        raise ValueError("the message of a body is a text that says something")
    if type(static_or_modal) is not bool:
        raise ValueError(f"static_or_modal is true or false, not {static_or_modal!r}")
    if not static_or_modal and status != NOT_STATIC:
        raise ValueError(f"status {status!r} keeps the key increment: only not_static leaves it out")
    delivered = (report_path, report_data_path, increment)
    if status == OK:
        if any(value is None for value in delivered) or not fields or images is None:
            raise ValueError("status ok carries the report path, the data path, the fields, the "
                             "images and the increment")
    elif any(value is not None for value in delivered) or images or fields:
        raise ValueError(f"status {status!r} carries no report path, image, field or increment")
    if increment is not None and type(increment) is not int:
        raise ValueError(f"the increment is a whole number, not {increment!r}")
    body = {"command": COMMAND, "status": status, "exit_code": EXIT_CODES[status],
            "project": project, "run": run, "report_path": report_path,
            "report_data_path": report_data_path,
            "images": [str(path) for path in (images or [])],
            "fields": [str(key) for key in (fields or [])],
            "increment": increment, "message": " ".join(message.split())}
    if not static_or_modal:
        del body["increment"]
    return body


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON and ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"
