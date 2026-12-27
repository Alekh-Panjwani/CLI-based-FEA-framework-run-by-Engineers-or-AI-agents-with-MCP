"""The ONE JSON body of `fea view-picture <project> <run> --field F --json` (GM.20.2.c1).

The picture door: one picture of one field of one run, made without a window, at the place the
pipeline chooses (core/run_layout.picture_file). build_body() builds every body of the door and its
docstring is the schema. view.py (the command) and cli.py (its own refusals) build every body with
it. The body of the report door (core/view_json.py) is another body with other keys: the two share
no command word. Nothing in this module prints, reads a file or imports another
pipeline module: a body holds only what its caller established and handed in.
"""

import json

COMMAND = "view-picture"
OPTION = "--picture"
"""The exact word that selects this door (with --json). No prefix of it selects it."""

OK = "ok"
NO_RESULTS = "no_results"
SOLVE_FAILED = "solve_failed"
UNKNOWN_FIELD = "unknown_field"
NO_PICTURE_ROUTE = "no_picture_route"
LOCKED = "locked"
UNKNOWN_PROJECT = "unknown_project"
UNKNOWN_RUN = "unknown_run"
USAGE_ERROR = "usage_error"
ERROR = "error"
NOT_STATIC = "not_static"
LOAD_HISTORY = "load_history"

EXIT_CODES = {OK: 0, NO_RESULTS: 1, SOLVE_FAILED: 1, UNKNOWN_FIELD: 1, NO_PICTURE_ROUTE: 1, LOCKED: 1,
              UNKNOWN_PROJECT: 1, UNKNOWN_RUN: 1, USAGE_ERROR: 2, ERROR: 1, NOT_STATIC: 1, LOAD_HISTORY: 1}
"""The exit code that belongs to each status word: the codes the same words have at
`fea view --report --json` (core/view_json.EXIT_CODES); the two words new here (unknown_field,
no_picture_route) are refusals and take 1. A status is never looked up FROM a code."""

KEYS = ("command", "status", "exit_code", "project", "run", "field", "picture_path", "peak",
        "peak_unit", "scale", "scale_mode", "increment", "show_undeformed", "used_saved_view",
        "also_written", "message")


def build_body(status: str, message: str, *, project: str | None = None, run: str | None = None,
               field: str | None = None, picture_path: str | None = None,
               peak: float | None = None, peak_unit: str | None = None,
               scale: float | None = None, scale_mode: str | None = None,
               increment: int | None = None, show_undeformed: bool | None = None,
               used_saved_view: bool | None = None, also_written: list | None = None,
               static_or_modal: bool = True) -> dict:
    """One body of `fea view-picture <project> <run> --field F --json`: the same
    sixteen keys in every status. With status not_static on a run whose type is neither static
    nor modal (a buckling run, or a type word no door knows) the key increment is left out:
    fifteen keys (G5.2.1.b2).

        command           "view-picture"
        status            "ok"                the picture was written (exit code 0)
                          "no_results"        the run holds no results: no results folder, or no
                                              result file of this run and none of another job
                                              name (1)
                          "solve_failed"      the marker of a run not completed stands: no solve has
                                              completed since the last start of this run; nothing is
                                              rendered or converted (1)
                          "unknown_field"     the field word is no field key of the pipeline, or
                                              the results of this run do not hold it; the message
                                              names the word and lists the fields that can be
                                              shown; no picture is written or replaced (1)
                          "no_picture_route"  --picture stood with --geometry, --tags or --mesh:
                                              no picture without a window exists for the geometry,
                                              the tags or the mesh; the message names the word; no
                                              window was opened (1)
                          "locked"            another process is writing into this run and holds
                                              its lock, or the lock file could not be checked
                                              (core/run_lock.py); nothing was rendered, converted
                                              or written (1)
                          "unknown_project"   no project word, a word that is no project, or a
                                              project folder that does not exist (1)
                          "unknown_run"       the project has no complete run of that name (1)
                          "usage_error"       the command line was not accepted: a fault of the
                                              parser, or --picture together with --report,
                                              --paraview, --export-vtu, --screenshot or
                                              --report-only (2)
                          "error"             every other fault the command words itself: an
                                              increment the run does not hold, an old run layout, a
                                              result file under another job name, no run word, a
                                              fault nobody foresaw (1)
                          "not_static"        the run's run_config.py asks for an analysis type
                                              other than static (a modal run, or a type word no
                                              door knows): the picture shows a static result
                                              only; no result file was read and nothing was
                                              written (G5.1.2.d) (1)
                          "load_history"      the run's run_config.py holds a load history
                                              (HISTORY or CURVES): the picture reads one final
                                              state and does not read a load history in this
                                              version; no result file was read and nothing was
                                              written; every key stands, peak and increment null
                                              (G8.2.2.c) (1)
                          The word is set by the PLACE in the code that met the fault, never by
                          reading a message text.
        exit_code         the code of the status word (EXIT_CODES); the process ends with it
        project, run      the project folder's name and the run name, null where not established
        field             the field word of the call, null where the command line was not read
        picture_path      the PNG file, its real absolute path inside the run folder; null unless
                          status is "ok"
        peak              the value of the field with the largest magnitude, with its sign, as the
                          picture's own text states it (a number); null unless status is "ok"
        peak_unit         the unit of `peak` ("mm", "MPa", "N", "%", or "" for a field without a
                          unit); null unless status is "ok"
        scale             the factor the deformation is drawn with (a number); null unless "ok"
        scale_mode        the rule that gave the factor, as the picture's own text names it; null
                          unless status is "ok"
        increment         the increment number shown (a whole number); null unless status is
                          "ok"; absent with status "not_static" on a run whose type is neither
                          static nor modal (static_or_modal False)
        show_undeformed   whether the undeformed outline is drawn; null unless status is "ok"
        used_saved_view   whether the view saved by the results window for this field gave the
                          scale and the outline switch (true only when no --scale was given and a
                          saved view of these results stands); null unless status is "ok"
        also_written      every file the door wrote beside the picture, absolute paths: the VTU
                          file or files a conversion added where none stood. A list in EVERY
                          status ([] when nothing was added), so a refusal that came after a
                          conversion names the files too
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
    delivered = (picture_path, peak, peak_unit, scale, scale_mode, increment, show_undeformed,
                 used_saved_view)
    if status == OK:
        if any(value is None for value in delivered) or field is None:
            raise ValueError("status ok carries the field, the picture path, the peak with its unit, "
                             "the scale with its mode, the increment and the two switches")
    elif any(value is not None for value in delivered):
        raise ValueError(f"status {status!r} carries no picture path, peak, scale, increment or switch")
    if increment is not None and type(increment) is not int:
        raise ValueError(f"the increment is a whole number, not {increment!r}")
    for name, value in (("peak", peak), ("scale", scale)):
        if value is not None and (type(value) not in (int, float) or value != value
                                  or value in (float("inf"), float("-inf"))):
            raise ValueError(f"{name} is a finite number, not {value!r}")
    for name, value in (("show_undeformed", show_undeformed), ("used_saved_view", used_saved_view)):
        if value is not None and type(value) is not bool:
            raise ValueError(f"{name} is true or false, not {value!r}")
    body = {"command": COMMAND, "status": status, "exit_code": EXIT_CODES[status],
            "project": project, "run": run, "field": field,
            "picture_path": None if picture_path is None else str(picture_path),
            "peak": None if peak is None else float(peak), "peak_unit": peak_unit,
            "scale": None if scale is None else float(scale), "scale_mode": scale_mode,
            "increment": increment, "show_undeformed": show_undeformed,
            "used_saved_view": used_saved_view,
            "also_written": [str(path) for path in (also_written or [])],
            "message": " ".join(message.split())}
    if not static_or_modal:
        del body["increment"]
    return body


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON and ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"
