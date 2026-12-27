"""The ONE JSON body of `fea mesh <project> [run] ... --json` (GM.1.2.e).

build_body() builds every body of the command and its docstring is the schema (the flag, every key,
every status word with its exit code, the stop object and its detail keys). tools/mesh_cli.py (the
command) and cli.py (its own refusals and its safety net) build every body with it. Nothing in this
module prints, reads a file or imports another pipeline module: a body holds only what its caller
established and handed in.
"""

import json

COMMAND = "mesh"

OK = "ok"
RESOURCE_STOP = "resource_stop"
ERROR = "error"
USAGE_ERROR = "usage_error"
UNKNOWN_PROJECT = "unknown_project"
UNKNOWN_RUN = "unknown_run"
AMBIGUOUS_RUN = "ambiguous_run"
LOCKED = "locked"
TARGET_UNDECIDED = "target_undecided"

EXIT_CODES = {OK: 0, RESOURCE_STOP: 3, ERROR: 1, USAGE_ERROR: 2, UNKNOWN_PROJECT: 1, UNKNOWN_RUN: 1,
              AMBIGUOUS_RUN: 1, LOCKED: 1, TARGET_UNDECIDED: 3}
"""The exit code that belongs to each status word. build_body refuses a pair that is not in this
table; a status is never looked up FROM a code."""

MESH_FIELDS = ("mesher", "kind", "size", "nodes", "iterations", "thinnest", "volume",
               "elements_across", "divisions", "note")
STOP_KEYS = ("reason", "message", "before_build", "record_written", "detail")
TARGET_KEYS = ("reason", "nearest_below", "nearest_above")
TARGET_REASONS = ("gap", "tie")
NEAREST_KEYS = ("nodes", "divisions", "size")
KEYS = ("command", "status", "exit_code", "read_only", "project", "run", "run_folder", "mesh_path",
        "mesh_state_path", "message", "error", *MESH_FIELDS, "stop", "stop_reason", "child_exit_code",
        *TARGET_KEYS)

STOP_FOOTER = "\n  Exit code 3"
"""A stop text ends with this line; the text of a stop record and of stop.message is cut before it."""


def mesh_fields(result) -> dict:
    """The ten mesh fields of a sizing result (meshing.mesh_sizing.SizingResult, or any object with
    the same attributes), as plain numbers and NOT rounded."""
    return {"mesher": str(result.mesher), "kind": str(result.kind), "size": float(result.size),
            "nodes": int(result.nodes), "iterations": int(result.iterations),
            "thinnest": float(result.thinnest), "volume": float(result.volume),
            "elements_across": float(result.elements_across),
            "divisions": None if result.divisions is None else [int(d) for d in result.divisions],
            "note": str(result.note)}


def stop_fields(exc) -> dict:
    """The stop object of a resource stop: a COPY of what the exception carries (its reason, its text
    cut before the "Exit code 3" line, its attributes before_build and record_written, its detail).
    Nothing is decided here and no file is looked at: an attribute the exception does not carry, or
    carries as None, is null (not established)."""
    return {"reason": exc.reason, "message": str(exc).split(STOP_FOOTER)[0],
            "before_build": getattr(exc, "before_build", None),
            "record_written": getattr(exc, "record_written", None),
            "detail": dict(getattr(exc, "detail", None) or {})}


def target_fields(exc) -> dict:
    """The three keys of a node target that decides no single mesh: a COPY of what the exception
    carries (meshing.mesh_sizing.TargetUndecided: reason, nearest_below, nearest_above; each
    nearest is None or an object with nodes, divisions and size). Nothing is decided here."""
    def one(mesh):
        if mesh is None:
            return None
        return {"nodes": int(mesh.nodes), "divisions": [int(d) for d in mesh.divisions],
                "size": float(mesh.size)}
    return {"reason": str(exc.reason), "nearest_below": one(exc.nearest_below),
            "nearest_above": one(exc.nearest_above)}


def build_body(status: str, exit_code: int, message: str, *, project: str | None = None,
               run: str | None = None, run_folder: str | None = None, mesh_path: str | None = None,
               mesh_state_path: str | None = None, mesh: dict | None = None,
               stop: dict | None = None, child_exit_code: int | None = None,
               target: dict | None = None) -> dict:
    """The body of `fea mesh <project> [run] [--hex] [--size S | --target-nodes N] --json` (also
    `python -m tools.mesh_cli <project_dir> <run> ... --json`) for one outcome. This docstring is the
    schema.

    With the exact word --json (anywhere after the command word; no abbreviation such as --js selects
    it, and no --help shows it) the command writes ONE JSON object and one newline to stdout and
    nothing else; every other text (the report lines, the stop block, "Created ...", log lines, Gmsh)
    goes to stderr. Without --json the command is unchanged. The command is NOT read-only: it builds
    the run's mesh and replaces the one on disk.

    Keys on EVERY body (no other key exists)
        command          "mesh"
        status           one of the nine words below: the verdict, set from what THIS process
                         established; never worked out from the exit number and never from a file an
                         earlier command wrote
        exit_code        the process exit code; fixed per status (the same code as without --json)
        read_only        false
        project          the name of the project folder; null when no existing project folder was
                         established (usage_error, unknown_project, a body of the net)
        run              the run name; null when no existing run was established (usage_error,
                         unknown_project, unknown_run, ambiguous_run, a body of the net)
        run_folder       the run's folder as a full path, whenever run is given; else null
        mesh_path        with ok: the mesh file this command built; else null
        mesh_state_path  with ok: the mesh_state.json this command wrote. With resource_stop: the
                         file that holds the record of THIS stop, and only when stop.record_written
                         is true. Else null; null does not say that no such file is on disk
        message          narrative text; "" when status is ok
        error            null when status is ok; otherwise equal to message
      The ten mesh fields, mesher to note: given with ok, from the sizing result THIS process got
      back; null on every other status. Lengths are measured from the geometry and not rounded (a
      20 mm side can read 20.0000002).
        mesher           "tet" or "hex"
        kind             "linear", "nonlinear", "modal" or "buckling", the run's analysis kind (it
                         sets the node target and the node ceiling; a modal run takes the linear
                         ones, PROVISIONAL for it; a buckling run (G5.2.2.e) the linear ceiling and
                         its own target TARGET_NODES_BUCKLING, equal to the linear one, PROVISIONAL
                         until G5.2.2.k)
        size             element size, mm. tet: the size the mesh was built with. hex: the element
                         size asked for (--size) or found by the sizing loop; the hex mesh is built
                         from `divisions`, and mesh_state.json stores the mean edge length of the
                         built elements instead, so that number can differ from this one
        nodes            the node count of the mesh that was built
        iterations       how many sizes the sizing procedure went through (1 with --size)
        thinnest         mm. tet: the smallest span of the part as the sizing procedure measures it
                         (a prism along a global axis: the smallest of its three bounding-box spans;
                         any other part: the smaller of the smallest bounding-box span and
                         2 x volume / surface area). hex: the smaller side of the rectangular
                         cross-section only; the axial length is left out, so on a short prism the
                         hex value and the tet value differ
        volume           the part's volume, mm3
        elements_across  thinnest / size: a ratio of two lengths, not rounded. It is NOT taken from
                         the mesh; on hex the number of elements the built mesh has across each side
                         is in `divisions`
        divisions        hex: [axial, across side a, across side b], the element counts the mesh was
                         built with; tet: null
        note             why the sizing ended ("size given by the caller", "within 30 percent of the
                         target", "at the finest allowed size (thickness / 8)", "no change in size",
                         "iteration limit"). A hex mesh found from a node target always says
                         "within 30 percent of the target" (iterations 1): it is the hex mesh
                         whose node count is nearest to the target, and no other is built
        stop             null unless status is resource_stop; then the object below
        stop_reason      null unless status is resource_stop; then equal to stop.reason
        child_exit_code  null, except in a body written by the safety net of cli.py (see error)
      The three keys of a node target that decides no single mesh: null unless status is
      target_undecided (hex only).
        reason           "gap": no hex mesh the size rule can give has a node count inside the
                         window of the target (7 x target <= 10 x nodes <= 13 x target, both ends
                         inside). "tie": two such meshes inside the window are equally near the
                         target
        nearest_below    gap: the nearest mesh with FEWER nodes than the target that the thickness
                         check and the node ceiling accept, an object {nodes, divisions, size}:
                         nodes its exact count, divisions [axial, across side a, across side b],
                         size the element size in mm that builds exactly this mesh when given back
                         as --size; null when no such mesh exists on that side (message says why).
                         tie: the one of the two with the lower count; null when one of those two
                         checks refuses it (it is not named; message says so)
        nearest_above    the same with MORE nodes than the target; tie: the one with the higher
                         count, or null as above

    stop (with status resource_stop; it describes the stop THIS command raised, not a record on disk)
        reason           "thickness", "node_ceiling", "memory_budget", "ram_minimum" or
                         "target_unreachable"
        message          the stop text (what was measured, the limit, the options) without its last
                         "Exit code 3" line; equal to the body's message
        before_build     true: the stop came before this request's mesh was built, so this command
                         built no mesh. false: this command built a mesh and then refused it; the
                         run's mesh file now holds the REFUSED mesh. null: not established
        record_written   true: the record of THIS stop (its reason and message) was stored in the
                         run's mesh_state.json by this command, and mesh_state_path names the file.
                         false: it was not stored. null: not established. false or null does NOT
                         mean that nothing was written or that the files on disk are as before: with
                         before_build false (and likewise with status error after a tet build) this
                         command may have replaced the run's mesh and left a "sizing_unfinished"
                         record in mesh_state.json, and `fea run` then refuses that mesh. Only
                         before_build true together with record_written false says that this command
                         changed neither the mesh nor mesh_state.json: nothing was written, and an
                         older accepted mesh of the run stays accepted (a hex thickness stop). With
                         record_written true and before_build true (a predicted stop: this command
                         built no mesh, but stored the record) an OLDER accepted mesh of the run is
                         refused by `fea run` from then on, until a later build passes
        detail           the numbers the stop carries, not rounded; {} when it carries none.
                         `ceiling`, wherever it appears, is the node ceiling for the run's kind, a
                         PROVISIONAL constant of the pipeline. By the place that raised the stop:
                         - thickness (thinnest / size is below two; tet: after the build, hex:
                           before it): size, thinnest, elements_across (thinnest / size),
                           needed_size (the size that gives a ratio of two, cut to 6 digits),
                           needed_nodes (on tet: the forecast of the tet relation
                           volume x C^3 / needed_size^3 for needed_size, cut to a whole number as
                           the text prints it; null on hex, where no forecast is established. The
                           stop text still prints the tet number on hex: a known defect, queued),
                           ceiling, kind, mesher. The words "elements across" in the text of a hex
                           stop are the ratio thinnest / size, not a count of elements of a hex
                           mesh (the hex mesh THIS command builds has 4 or more elements across each
                           side of the cross-section)
                         - node_ceiling, predicted, tet (--size refused before any build): mesher,
                           kind, ceiling, nodes. Here nodes is a FORECAST from the volume and the
                           size (volume x C^3 / size^3), a number with decimals; no mesh exists
                         - node_ceiling, predicted, hex (--size refused before any build): mesher,
                           kind, ceiling, nodes. Here nodes is the exact whole number the divisions
                           of that size would give; that mesh was not built
                         - node_ceiling or memory_budget from the node check: nodes, mesher, kind,
                           ceiling, ram_bytes, budget_bytes, estimate_bytes. Here nodes is, on tet,
                           the node count of the mesh just built (before_build false), and on hex the
                           exact number of a mesh that was not built
                         - ram_minimum, target_unreachable: {}

    Status words (exit code)
        ok               (0)  the mesh was built and passed every check; mesh_path, mesh_state_path
                              and the ten mesh fields are given
        resource_stop    (3)  the resource policy stopped the request (too many nodes, too little
                              memory, too few elements across, node target out of reach); the mesh is
                              NOT accepted for solving; see stop
        error            (1)  the request was refused or failed for another reason (--size together
                              with --target-nodes, a value that is not positive, no STEP file, hex on
                              a part that is not a rectangular prism, the mesher failed, a number was
                              not finite). After a tet build that failed late the run's mesh may have
                              been replaced (see record_written). In a body with child_exit_code (the
                              safety net of `fea mesh ... --json` in cli.py): the mesh command did
                              not deliver exactly one body that matches its exit code;
                              child_exit_code is then its raw return code and the body says nothing
                              about the mesh
        usage_error      (2)  the command line was not accepted (an unknown flag, a value that is not
                              a number, a missing word, --help together with --json); nothing was
                              read or written
        unknown_project  (1)  the project folder does not exist; at the fea door: no project word, no
                              such project, or several match; nothing was written
        unknown_run      (1)  the project has no such run (no run_config.py); nothing was written
        ambiguous_run    (1)  fea door only: no run was named and the project has none or several;
                              nothing was started
        locked           (1)  another process is writing into this run and holds its lock, or the
                              lock file could not be checked (core/run_lock.py); nothing was built
                              and nothing of the run was changed; message names the holder or the
                              lock file; project, run and run_folder are given
        target_undecided (3)  hex only, with a node target (--target-nodes, or the default target
                              when neither --size nor --target-nodes is given): the target decides
                              no single mesh (reason: gap or tie). It is NOT a resource stop:
                              stop is null. Nothing was built and no file of the run was written,
                              replaced or removed: a mesh the run holds stays as it is. message is
                              ONE line that names the two meshes (nearest_below, nearest_above);
                              repeat with one of their sizes as --size or with another target

    No body is written when the command is interrupted (Ctrl-C), when FEA_WORKSPACE is not an
    absolute path or the `fea` wrapper finds no virtual environment. A reader first checks that
    stdout is one JSON object and takes anything else as a failure.

    Arguments: mesh = the ten mesh fields (mesh_fields()), stop = the stop object (stop_fields()).
    Raises ValueError for anything outside the schema, so no caller can write a body that
    contradicts itself."""
    if not isinstance(status, str) or status not in EXIT_CODES:
        raise ValueError(f"unknown status word {status!r}")
    if type(exit_code) is not int or exit_code != EXIT_CODES[status]:
        raise ValueError(f"exit code {exit_code!r} does not belong to status {status!r} "
                         f"(expected {EXIT_CODES[status]})")
    if not isinstance(message, str) or (status == OK) != (message == ""):
        raise ValueError(f"status {status!r} with message {message!r}: the message is empty for ok "
                         f"and only for ok")
    if (run is None) != (run_folder is None) or (run is not None and project is None):
        raise ValueError("run and run_folder are given together, and only with a project")
    if status in (OK, RESOURCE_STOP, TARGET_UNDECIDED) and run is None:
        raise ValueError(f"status {status!r} needs project, run and run_folder")
    if status in (USAGE_ERROR, UNKNOWN_PROJECT) and project is not None:
        raise ValueError(f"status {status!r} establishes no project")
    if status in (UNKNOWN_RUN, AMBIGUOUS_RUN) and (project is None or run is not None):
        raise ValueError(f"status {status!r} names the project and no run")
    if (mesh is not None) != (status == OK) or (mesh_path is not None) != (status == OK):
        raise ValueError(f"the mesh fields and mesh_path belong to status ok and only to it "
                         f"(status {status!r})")
    if (stop is not None) != (status == RESOURCE_STOP):
        raise ValueError(f"stop belongs to status resource_stop and only to it (status {status!r})")
    if (target is not None) != (status == TARGET_UNDECIDED):
        raise ValueError(f"reason, nearest_below and nearest_above belong to status target_undecided "
                         f"and only to it (status {status!r})")
    if target is not None:
        if set(target) != set(TARGET_KEYS):
            raise ValueError(f"the target keys are exactly {', '.join(TARGET_KEYS)}")
        if target["reason"] not in TARGET_REASONS:
            raise ValueError(f"reason is one of {', '.join(TARGET_REASONS)}, not {target['reason']!r}")
        for key in ("nearest_below", "nearest_above"):
            named = target[key]
            if named is None:
                continue
            if not isinstance(named, dict) or set(named) != set(NEAREST_KEYS):
                raise ValueError(f"{key} is null or an object with exactly {', '.join(NEAREST_KEYS)}")
            counts = named["divisions"]
            if (type(named["nodes"]) is not int or type(named["size"]) is not float
                    or not isinstance(counts, list) or len(counts) != 3
                    or any(type(count) is not int for count in counts)):
                raise ValueError(f"{key}: nodes is a whole number, divisions three whole numbers, "
                                 f"size a number")
    if mesh is not None and set(mesh) != set(MESH_FIELDS):
        raise ValueError(f"the mesh fields are exactly {', '.join(MESH_FIELDS)}")
    if stop is not None:
        if set(stop) != set(STOP_KEYS):
            raise ValueError(f"the stop object has exactly the keys {', '.join(STOP_KEYS)}")
        if not isinstance(stop["reason"], str) or not stop["reason"]:
            raise ValueError("stop.reason is a non-empty word")
        if stop["message"] != message:
            raise ValueError("stop.message is the body's message")
        for key in ("before_build", "record_written"):
            if not any(stop[key] is allowed for allowed in (True, False, None)):   # 1 and 0.0 are refused
                raise ValueError(f"stop.{key} is true, false or null, not {stop[key]!r}")
        if not isinstance(stop["detail"], dict):
            raise ValueError("stop.detail is an object")
        try:
            json.dumps(stop["detail"], allow_nan=False)
        except (TypeError, ValueError) as fault:
            raise ValueError(f"stop.detail cannot be written as strict JSON ({fault})") from fault
    written = status == OK or (stop is not None and stop["record_written"] is True)
    if (mesh_state_path is not None) != written:
        raise ValueError("mesh_state_path is given with ok, and with a resource stop whose record "
                         "this command wrote, and only then")
    if child_exit_code is not None and (status != ERROR or type(child_exit_code) is not int):
        raise ValueError(f"child_exit_code is a whole number and belongs to status error only "
                         f"(status {status!r}, {child_exit_code!r})")
    fields = dict(mesh) if mesh is not None else dict.fromkeys(MESH_FIELDS)
    body = {"command": COMMAND, "status": status, "exit_code": exit_code, "read_only": False,
            "project": project, "run": run, "run_folder": run_folder, "mesh_path": mesh_path,
            "mesh_state_path": mesh_state_path, "message": message,
            "error": None if status == OK else message}
    body.update((key, fields[key]) for key in MESH_FIELDS)
    body.update(stop=None if stop is None else {key: stop[key] for key in STOP_KEYS},
                stop_reason=None if stop is None else stop["reason"],
                child_exit_code=child_exit_code)
    body.update((key, None if target is None else target[key]) for key in TARGET_KEYS)
    return body


def dumps(body: dict) -> str:
    """The text written to stdout: the object and ONE newline. Strict JSON (a number that is not
    finite raises ValueError and is never written) and ASCII only."""
    return json.dumps(body, indent=2, allow_nan=False) + "\n"


def read_child_body(data: bytes, returncode: int) -> dict | None:
    """The body a `python -m tools.mesh_cli ... --json` child wrote, or None when its stdout cannot
    be passed on: passed on only when the bytes are exactly ONE JSON object with command "mesh",
    exactly the keys of the schema, a known status word and an exit_code that is a whole number,
    equals the child's return code and belongs to that status. Everything else is None: the net in
    cli.py then writes its own error body. The status is never taken from the return code."""
    try:
        body = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(body, dict) or body.get("command") != COMMAND or set(body) != set(KEYS):
        return None
    status, code = body.get("status"), body.get("exit_code")
    if not isinstance(status, str) or status not in EXIT_CODES:
        return None
    if type(code) is not int or code != returncode or code != EXIT_CODES[status]:
        return None
    return body
