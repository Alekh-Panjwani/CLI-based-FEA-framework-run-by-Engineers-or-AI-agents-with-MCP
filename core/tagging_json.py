"""The JSON bodies of the two read-only tagging commands under --json (GM.1.2.d):

    python -m tagging.pick <project_dir> --list [--list-edges] --json     (door: fea tag <project> ...)
    python -m tagging.resolve <project_dir> --dim face|edge --criteria JSON --json

Each command has ONE body function and its docstring is that command's schema (the flag, every key,
every status word with its exit code): build_pick_body() and build_resolve_body(). The tools and
cli.py (its refusals and its safety net for `fea tag`) build every body with them. Nothing in this
module prints, reads a file or imports another pipeline module.
"""

import json

PICK_COMMAND = "tagging.pick"
RESOLVE_COMMAND = "tagging.resolve"
UNITS = "mm"

OK = "ok"
ERROR = "error"
USAGE_ERROR = "usage_error"
UNKNOWN_PROJECT = "unknown_project"
AMBIGUOUS = "ambiguous"
NO_MATCH = "no_match"

PICK_EXIT_CODES = {OK: 0, UNKNOWN_PROJECT: 1, ERROR: 1, USAGE_ERROR: 2}
RESOLVE_EXIT_CODES = {OK: 0, AMBIGUOUS: 1, NO_MATCH: 1, UNKNOWN_PROJECT: 1, ERROR: 1, USAGE_ERROR: 2}
"""The exit code that belongs to each status word. A body function refuses a pair that is not in
its table; a status is never looked up FROM a code."""


def entity(found: dict) -> dict:
    """One face or edge as it stands in a body: {tag, centroid [x,y,z], size, direction [x,y,z]} and,
    only when the entity carries one, outward_normal [x,y,z]. Numbers are passed on unrounded."""
    item = {"tag": int(found["tag"]),
            "centroid": [float(v) for v in found["centroid"]],
            "size": float(found["size"]),
            "direction": [float(v) for v in found["direction"]]}
    if "outward_normal" in found:
        item["outward_normal"] = [float(v) for v in found["outward_normal"]]
    return item


def _check_common(table: dict, status, exit_code, message) -> None:
    if not isinstance(status, str) or status not in table:
        raise ValueError(f"unknown status word {status!r}")
    if type(exit_code) is not int or exit_code != table[status]:
        raise ValueError(f"exit code {exit_code!r} does not belong to status {status!r} "
                         f"(expected {table[status]})")
    if not isinstance(message, str) or (status == OK) != (message == ""):
        raise ValueError(f"status {status!r} with message {message!r}: the message is empty for ok "
                         f"and only for ok")


def build_pick_body(status: str, exit_code: int, message: str, *, project_dir: str | None = None,
                    geometry_file: str | None = None, faces: list | None = None,
                    edges: list | None = None, child_exit_code: int | None = None) -> dict:
    """The body of `python -m tagging.pick <project_dir> --list [--list-edges] --json` and of its
    door `fea tag <project> --list [--list-edges] --json`, for one outcome. This docstring is the schema.

    With the exact word --json (anywhere among the arguments; no abbreviation selects it) the command
    writes ONE JSON object and one newline to stdout and nothing else; every other text goes to
    stderr. It lists the faces and/or edges of the project's STEP geometry and is read-only: it
    writes nothing. Without --json the command is unchanged (there the tables of faces AND edges are
    printed whichever of the two list flags is given; under --json each list is given only when its
    own flag is).

    Keys on EVERY body (no other key exists)
        command          "tagging.pick"
        status           one of the four words below: the verdict, set where the outcome is decided
                         and never worked out from the exit number
        exit_code        the process exit code; fixed per status
        read_only        true
        project_dir      the project folder, as a full path; null when no existing project folder
                         was established (usage_error, unknown_project, a body from the net)
        geometry_file    the name of the STEP file read; null unless the file was found
        units            "mm" (coordinates in mm, face sizes in mm2, edge sizes in mm)
        faces            with --list and status ok: the list of ALL faces; else null
        edges            with --list-edges and status ok: the list of ALL edges; else null
        child_exit_code  null, except in a body written by the safety net in cli.py (see error)
        message          narrative text; "" when status is ok
        error            null when status is ok; otherwise equal to message

    One face or edge
        tag        the topological number of the entity in THIS import of the geometry (the number
                   `--tag NAME=<tag>` takes); identify an entity by its centroid, not by this number
        centroid   [x, y, z]
        size       the area of a face, the length of an edge
        direction  [x, y, z], a unit vector. For an edge: its tangent at mid length (the sign has no
                   meaning). For a face: the AXIS of its normal at the middle of the face, with an
                   ARBITRARY sign: it does NOT say which way the face points out of the solid. Only
                   `tagging.resolve` with a "normal" criterion establishes that sense (its key
                   outward_normal).
        Numbers are not rounded.

    Status words (exit code)
        ok               (0)  the lists asked for are complete
        unknown_project  (1)  the project folder does not exist; at the fea door: no project word,
                              no such project, or several match
        error            (1)  the geometry could not be read (for example "No .step or .stp file
                              found in <folder>"), a number was not finite, or, in a body with
                              child_exit_code (the safety net of `fea tag ... --json` in cli.py):
                              tagging.pick did not deliver exactly one body that matches its exit
                              code; child_exit_code is then its raw return code and the body says
                              nothing about the geometry
        usage_error      (2)  the command line was not accepted; nothing was read. Also: --json
                              without --list and without --list-edges (at the fea door the Gmsh click
                              tool is NOT started); --json together with --tag or --tag-edge (the
                              writing forms are refused under --json, decided on the parsed
                              arguments, so `--tag=A=1` and an abbreviation such as `--tag-e` are
                              refused too; the manifest is not touched); --help together with --json
        --run NAME is accepted beside the list flags and has no effect, as without --json.

    No body is written when the command is interrupted (Ctrl-C), when FEA_WORKSPACE is not an absolute
    path or the `fea` wrapper finds no virtual environment (text on stderr, stdout empty). A reader
    first checks that stdout is one JSON object and takes anything else as a failure.

    Raises ValueError for anything outside the schema, so no caller can write a body that
    contradicts itself."""
    _check_common(PICK_EXIT_CODES, status, exit_code, message)
    if status != OK and (faces is not None or edges is not None):
        raise ValueError(f"faces and edges belong to status ok only (status {status!r})")
    if status == OK and faces is None and edges is None:
        raise ValueError("status ok needs the list of faces or the list of edges")
    if status == OK and (project_dir is None or geometry_file is None):
        raise ValueError("status ok needs project_dir and geometry_file")
    if child_exit_code is not None and (status != ERROR or type(child_exit_code) is not int):
        raise ValueError(f"child_exit_code is a whole number and belongs to status error only "
                         f"(status {status!r}, {child_exit_code!r})")
    return {"command": PICK_COMMAND, "status": status, "exit_code": exit_code, "read_only": True,
            "project_dir": project_dir, "geometry_file": geometry_file, "units": UNITS,
            "faces": None if faces is None else [entity(f) for f in faces],
            "edges": None if edges is None else [entity(e) for e in edges],
            "child_exit_code": child_exit_code,
            "message": message, "error": None if status == OK else message}


def build_resolve_body(status: str, exit_code: int, message: str, *, project_dir: str | None = None,
                       geometry_file: str | None = None, dim: str | None = None,
                       criteria: dict | None = None, match: dict | None = None,
                       candidates: list | None = None, checked: int | None = None) -> dict:
    """The body of `python -m tagging.resolve <project_dir> --dim face|edge --criteria JSON --json`
    for one outcome. This docstring is the schema.

    With the exact word --json (anywhere among the arguments; no abbreviation selects it) the command
    writes ONE JSON object and one newline to stdout and nothing else; every other text goes to
    stderr. It searches the faces or the edges of the project's STEP geometry for the ones that meet
    ALL the criteria and is read-only: it writes nothing. The command has no `fea` door. Without
    --json the command is unchanged.

    Keys on EVERY body (no other key exists)
        command        "tagging.resolve"
        status         one of the six words below: the verdict. ok / ambiguous / no_match are decided
                       from the NUMBER of candidates found, never from a message text or an exit code
        exit_code      the process exit code; fixed per status
        read_only      true
        project_dir    the project folder, as a full path; null with usage_error and unknown_project
        geometry_file  the name of the STEP file read; null unless the file was found
        units          "mm" (coordinates in mm, face sizes in mm2, edge sizes in mm)
        dim            "face" or "edge" as asked; null with usage_error
        criteria       the criteria object as it was read (also with status error, when one of its
                       keys or values was refused); null when it was not read as a JSON object
        match          with ok: the ONE entity that meets every criterion; else null
        candidates     every entity that meets every criterion: [match] with ok, two or more with
                       ambiguous, [] with no_match; null with error, usage_error and unknown_project
        checked        how many faces (or edges) of the geometry were looked at; null with error,
                       usage_error and unknown_project
        message        narrative text; "" when status is ok
        error          null when status is ok; otherwise equal to message

    One entity: {tag, centroid [x, y, z], size, direction [x, y, z]} as in the body of tagging.pick
    (direction of a face = the axis of its normal with an arbitrary sign; of an edge = its tangent).
    When the criteria hold "normal" (faces), every entity also has
        outward_normal   [x, y, z]: the normal pointing OUT of the solid, established by probing both
                         sides of the face. "normal" is compared with THIS vector, signed: [1,0,0]
                         meets a +x face and not a -x face.

    Criteria keys (a key outside the set of the --dim asked is status error; nothing is ignored)
        face:  normal, tolerance_deg, size_min, size_max, centroid_near, radius
        edge:  direction, tolerance_deg, size_min, size_max, centroid_near, radius
        normal / direction and centroid_near are lists of exactly 3 numbers; the other four are
        numbers. normal or direction needs tolerance_deg (degrees) and centroid_near needs radius;
        tolerance_deg or radius alone is refused too. An edge direction is compared unsigned.
        size_min and size_max are inclusive bounds on the area (faces) or the length (edges).

    Status words (exit code)
        ok               (0)  exactly one entity meets every criterion: match
        ambiguous        (1)  two or more do: candidates lists them all; nothing is chosen
        no_match         (1)  none does: candidates is []
        unknown_project  (1)  the project folder does not exist
        error            (1)  --criteria is not valid JSON, is not a JSON object, is empty, holds a
                              key that is not a criterion of that --dim, a vector that does not have
                              3 components, a value that is not a finite number, or a key without
                              its companion; or the geometry could not be read; or the outward
                              direction of a face could not be established
        usage_error      (2)  the command line was not accepted (--dim must be face or edge; --dim
                              and --criteria are required); nothing was read. Also: --json together
                              with --tag (the writing form is refused under --json, decided on the
                              parsed arguments, so `--tag=A` and an abbreviation such as `--ta` are
                              refused too; the manifest is not touched); --help together with --json
        --run NAME without --tag is accepted and has no effect, as without --json.

    No body is written when the command is interrupted (Ctrl-C). A reader first checks that stdout is
    one JSON object and takes anything else as a failure.

    Raises ValueError for anything outside the schema, so no caller can write a body that
    contradicts itself."""
    _check_common(RESOLVE_EXIT_CODES, status, exit_code, message)
    counted = status in (OK, AMBIGUOUS, NO_MATCH)
    if counted != (candidates is not None) or counted != (checked is not None):
        raise ValueError(f"candidates and checked belong to ok, ambiguous and no_match and only to "
                         f"them (status {status!r})")
    if (match is not None) != (status == OK):
        raise ValueError(f"match belongs to status ok and only to it (status {status!r})")
    if counted:
        count = len(candidates)
        if type(checked) is not int or checked < count:
            raise ValueError(f"checked {checked!r} cannot be less than the {count} candidate(s)")
        if (status == OK and count != 1) or (status == AMBIGUOUS and count < 2) \
                or (status == NO_MATCH and count != 0):
            raise ValueError(f"status {status!r} does not belong to {count} candidate(s)")
        if project_dir is None or geometry_file is None or dim is None or criteria is None:
            raise ValueError(f"status {status!r} needs project_dir, geometry_file, dim and criteria")
    if dim is not None and dim not in ("face", "edge"):
        raise ValueError(f"dim is 'face' or 'edge', not {dim!r}")
    if criteria is not None and not isinstance(criteria, dict):
        raise ValueError("criteria is a JSON object or null")
    listed = None if candidates is None else [entity(c) for c in candidates]
    found = None if match is None else entity(match)
    if status == OK and listed != [found]:
        raise ValueError("with status ok the one candidate is the match")
    return {"command": RESOLVE_COMMAND, "status": status, "exit_code": exit_code, "read_only": True,
            "project_dir": project_dir, "geometry_file": geometry_file, "units": UNITS,
            "dim": dim, "criteria": criteria, "match": found, "candidates": listed,
            "checked": checked, "message": message, "error": None if status == OK else message}


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON (a number that is not
    finite raises ValueError and is never written) and ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"


def read_child_pick_body(data: bytes, returncode: int) -> dict | None:
    """The body a `python -m tagging.pick ... --json` child wrote, or None when its stdout cannot be
    passed on: passed on only when the bytes are exactly ONE JSON object with command "tagging.pick",
    a known status word and an exit_code that is a whole number, equals the child's return code and
    belongs to that status. Everything else is None: the net in cli.py then writes its own error body."""
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("command") != PICK_COMMAND:
        return None
    status, code = body.get("status"), body.get("exit_code")
    if not isinstance(status, str) or status not in PICK_EXIT_CODES:
        return None
    if type(code) is not int or code != returncode or code != PICK_EXIT_CODES[status]:
        return None
    return body
