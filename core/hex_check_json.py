"""The ONE JSON body of `fea hex-check <project | STEP file> --json` (G6.3.2.a).

build_body() builds every body of the command and its docstring is the schema. tools/hex_check.py
(the command) builds every body with it. Nothing in this module prints, reads a file or imports
another pipeline module: a body holds only what its caller established and handed in.
"""

import json

COMMAND = "hex-check"

OK = "ok"
ERROR = "error"
USAGE_ERROR = "usage_error"

EXIT_CODES = {OK: 0, ERROR: 1, USAGE_ERROR: 2}
"""The exit code that belongs to each status word. build_body refuses a pair that is not in this
table; a status is never looked up FROM a code."""

BLOCK = "block"
SWEPT = "swept"
NOT_HEXABLE = "not_hexable"
VERDICTS = (BLOCK, SWEPT, NOT_HEXABLE)

REASONS = ("several_solids", "end_of_several_faces", "step_at_level", "taper", "wall_not_parallel",
           "imprinted_patch", "wall_not_spanning", "end_not_rectangular", "wall_of_several_faces",
           "length_rule", "no_direction", "not_todays_direction")

REPORT_KEYS = ("step_file", "solids", "directions", "today", "part", "tet")
KEYS = ("command", "status", "exit_code", "read_only", "project", "message", "error", *REPORT_KEYS)


def build_body(status: str, exit_code: int, message: str, *, project: str | None = None,
               report: dict | None = None) -> dict:
    """The body of `fea hex-check <project | STEP file> --json` (also `python -m tools.hex_check
    <project folder | STEP file> --json`) for one outcome. This docstring is the schema.

    With the exact word --json the command writes ONE JSON object and one newline to stdout and
    nothing else; every other text goes to stderr. Without --json the same report is printed as
    text (one line per direction, the line of today's hex build, the part line, the tet line).
    The command is READ-ONLY: it reads the STEP file with Gmsh's geometry calls and builds no
    mesh, writes no file and changes no project.

    Keys on EVERY body (no other key exists)
        command     "hex-check"
        status      ok, error or usage_error (below)
        exit_code   the process exit code; fixed per status
        read_only   true
        project     the project folder's name when a project was given and found; else null
        message     narrative text; "" when status is ok
        error       null when status is ok; otherwise equal to message
      The report keys: given with ok, null on every other status.
        step_file   the full path of the STEP file that was read
        solids      the number of solids in the file
        directions  a list (empty when the file holds more or fewer than one solid), one object per
                    direction d: an axis whose two extreme planes of the part (min and max of p.d)
                    each hold at least one planar face normal to d. Each object:
            axis         [dx, dy, dz], a unit vector; its first non-zero component is positive
            axis_name    "x", "y" or "z" for a global axis; else null
            ends         two objects, the min end first: side ("min" or "max"), normal (the
                         outward normal, -axis or +axis), position (p.axis of the end plane, mm,
                         not rounded), faces (the face tags in that plane, as Gmsh numbers them on
                         import), face_count
            verdict      "block", "swept" or "not_hexable"
            reason       null for block; else one word of REASONS: for not_hexable why the part is
                         not a sweep along the axis (end_of_several_faces, step_at_level, taper,
                         wall_not_parallel, imprinted_patch, wall_not_spanning); for swept why it
                         is not a block (end_not_rectangular, wall_of_several_faces, length_rule)
            reason_text  "" for block; else one line
        today       what today's `fea mesh --hex` takes: the verdict of tools/sweep_classifier.py
                    on the same file, run unchanged. An object: status ("builds" when it reports
                    SWEEPABLE, else "refuses"), axis (its axis or null), axis_name, cap_faces (its
                    two cap faces or null), reason (its own text)
        part        verdict (block only when the direction of `today` is block; else swept when
                    any direction is block or swept; else not_hexable), reason (null for block,
                    else a word of REASONS: several_solids, no_direction, not_todays_direction or
                    the reason of the direction of `today`), reason_text
        tet         available (true for one solid; false for several: today's tet sizing calls the
                    same classifier, which refuses them), line (the sentence of the report)

    Status words (exit code)
        ok           (0)  the report was made, whatever the verdicts
        error        (1)  the input was refused: no such file or project, a file that is not
                          .step/.stp, a project with no STEP file or with several, a file Gmsh
                          cannot read or that holds no solid; nothing was written
        usage_error  (2)  the command line was not accepted; nothing was read or written

    Raises ValueError for anything outside the schema."""
    if not isinstance(status, str) or status not in EXIT_CODES:
        raise ValueError(f"unknown status word {status!r}")
    if type(exit_code) is not int or exit_code != EXIT_CODES[status]:
        raise ValueError(f"exit code {exit_code!r} does not belong to status {status!r} "
                         f"(expected {EXIT_CODES[status]})")
    if not isinstance(message, str) or (status == OK) != (message == ""):
        raise ValueError(f"status {status!r} with message {message!r}: the message is empty for ok "
                         f"and only for ok")
    if (report is not None) != (status == OK):
        raise ValueError(f"the report belongs to status ok and only to it (status {status!r})")
    if report is not None:
        if set(report) != set(REPORT_KEYS):
            raise ValueError(f"the report keys are exactly {', '.join(REPORT_KEYS)}")
        for direction in report["directions"]:
            if direction["verdict"] not in VERDICTS:
                raise ValueError(f"verdict {direction['verdict']!r} is not one of {VERDICTS}")
            if (direction["reason"] is None) != (direction["verdict"] == BLOCK):
                raise ValueError("a direction has a reason unless it is block")
            if direction["reason"] is not None and direction["reason"] not in REASONS:
                raise ValueError(f"reason {direction['reason']!r} is not one of REASONS")
        part = report["part"]
        if part["verdict"] not in VERDICTS or (part["reason"] is None) != (part["verdict"] == BLOCK):
            raise ValueError("the part verdict is a verdict word and has a reason unless it is block")
    body = {"command": COMMAND, "status": status, "exit_code": exit_code, "read_only": True,
            "project": project, "message": message, "error": None if status == OK else message}
    body.update((key, None if report is None else report[key]) for key in REPORT_KEYS)
    return body


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON, ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"
