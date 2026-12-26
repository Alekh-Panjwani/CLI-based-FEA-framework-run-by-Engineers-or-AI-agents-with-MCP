"""The result envelope of the MCP runner: one shape for every command, built in ONE place.

Schema: the docstring of `build`. The status is taken from the JSON body the command printed,
never from the exit number alone (`interpret`). A failure is never turned into "ok".
Standard library only; importing this module prints nothing.
"""
import json

KEYS = ("ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next")

OK = "ok"
ERROR = "error"
UNTRUSTED = "untrusted"
RESOURCE_STOP = "resource_stop"
REFUSED = "refused"
STATUSES = (OK, ERROR, UNTRUSTED, RESOURCE_STOP, REFUSED)

TAIL_LIMIT = 4000        # PROVISIONAL (pre-plan benchmark): characters of child output kept
HALF_TAIL = TAIL_LIMIT // 2

NEXT = {
    OK: "ok means only that the command delivered its result. Read the banners and status fields in "
        "data (and the summary text where there is one) before you call a result clean; never judge "
        "it from this status alone.",
    ERROR: "The command did not deliver. Read summary, data and stdout_tail for the reason and correct "
           "the input or the project state before calling again.",
    UNTRUSTED: "The run finished but its result is NOT trusted. Do not retry the same call: read the "
               "summary file named in paths for the failed checks and change the model first.",
    RESOURCE_STOP: "A resource limit stopped the command. Do not retry the same call: read data for "
                   "the stop reason and change the size or the model first.",
    REFUSED: "The request was refused before anything ran: no process was started. Correct the command "
             "name or the parameters named in summary, then call again.",
}
NEXT_SERVER_SETUP = (
    "The request was refused before anything ran: no process was started. The fault is in the SERVER's "
    "set-up (summary says what, data.reason names its class), not in the request: the client cannot mend "
    "it by changing the request. Do not retry; report it to whoever runs the server.")
NEXT_WRITER_INTERRUPTED = (
    "The command was ended before it finished (time limit or signal) while it may have been writing. "
    "The run folder may hold a refused mesh or an older summary: read no result from it before the "
    "state of that run is checked.")


def build(status, exit_code, summary, data=None, paths=None, stdout_tail="", next_text=None) -> dict:
    """The envelope: a dict with EXACTLY these eight keys.

        ok           true only when status is "ok"
        exit_code    the return code of the child process (a negative number = ended by a signal),
                     or null when no process ended with one (refused, launch failure, timeout)
        status       "ok" | "error" | "untrusted" | "resource_stop" | "refused"
                     ok             the command delivered (read the banners in data all the same;
                                    `run-status` delivers with exit_code 4 and data.status
                                    "running" while the job is not finished)
                     error          anything that is not one of the other four: the command's own
                                    error words, no JSON body, another command's body, an unknown
                                    word, a mismatch of body and return code, a signal, a timeout,
                                    a launch failure, a wait that failed after the start
                     untrusted      `run` and `run-status` (the job's run): the run finished,
                                    its result is not trusted; `run-status` of a check job: the
                                    solves did not reproduce each other
                     resource_stop  `run`, `mesh`, `setup` and `run-status` (the job's run): a
                                    resource limit stopped the command
                     refused        the request was refused before the launch; NO process was started
                                    (a fault of the request, or a fault of the server's set-up)
        summary      one line of text for a person
        data         the parsed JSON body of the command, unchanged; {} when there was none; for a
                     refusal caused by the server's set-up {"reason": <class name of the fault>}
        paths        the non-null path values of the body ({} when there was no body)
        stdout_tail  at most 4,000 characters: the END of the child's stderr when a body was read,
                     else the end of stdout, a line break, the end of stderr (2,000 each at most;
                     when both are that long: 1,999 of stdout, the line break, 2,000 of stderr)
        next         what to do now, one fixed text per status ("untrusted" and "resource_stop"
                     say "do not retry"; a writing command ended by a time limit, a signal or a
                     failed wait says that the run folder must be checked first; a refusal caused
                     by the server's set-up says that the client cannot mend it)
    """
    if status not in STATUSES:
        raise ValueError(f"envelope status {status!r} is not one of {STATUSES}")
    if exit_code is not None and type(exit_code) is not int:
        raise ValueError(f"envelope exit_code {exit_code!r} is neither null nor a whole number")
    return {
        "ok": status == OK,
        "exit_code": exit_code,
        "status": status,
        "summary": str(summary),
        "data": {} if data is None else data,
        "paths": {} if paths is None else paths,
        "stdout_tail": str(stdout_tail)[-TAIL_LIMIT:],
        "next": NEXT[status] if next_text is None else next_text,
    }


def refused(summary, setup_fault=None) -> dict:
    """The request was refused before the launch: no process was started. setup_fault = the class
    name of a fault of the SERVER's set-up (the coverage file, the workspace, the pipeline modules,
    a folder that cannot be listed): it goes to data.reason and `next` says the client cannot mend
    it. None = a fault of the request itself."""
    if setup_fault is None:
        return build(REFUSED, None, summary)
    return build(REFUSED, None, summary, {"reason": str(setup_fault)}, None, "", NEXT_SERVER_SETUP)


def tail_without_body(stdout: str, stderr: str) -> str:
    """The end of stdout, a line break, the end of stderr (2,000 characters each at most: 4,001 in
    all when both are that long). build() keeps the LAST 4,000 characters, so the envelope then
    holds 1,999 of stdout, the line break and 2,000 of stderr."""
    return stdout[-HALF_TAIL:] + "\n" + stderr[-HALF_TAIL:]


def _interrupted_next(entry: dict):
    return NEXT_WRITER_INTERRUPTED if entry.get("writes") else None


def launch_failure(command: str, entry: dict, reason) -> dict:
    """The program could not be started: error, exit_code null."""
    return build(ERROR, None, f"{command}: the process could not be started: {reason}")


def wait_failure(command: str, entry: dict, reason) -> dict:
    """The process WAS started and the wait for it then failed; its process group was ended: error,
    exit_code null (no return code was read). A writing command gets the interrupted-writer text."""
    return build(ERROR, None, f"{command}: the process was started, then the wait for it failed "
                              f"({reason}); the process group was ended",
                 {}, {}, "", _interrupted_next(entry))


def timed_out(command: str, entry: dict, seconds, stdout: str, stderr: str) -> dict:
    """The time limit ended the process group: error, exit_code null."""
    return build(ERROR, None, f"{command}: timed out after {seconds:g} s; the process group was ended",
                 {}, {}, tail_without_body(stdout, stderr), _interrupted_next(entry))


def _one_object(stdout: str):
    """(body, None) when the WHOLE stdout is one JSON object, else (None, why not)."""
    if not stdout.strip():
        return None, "stdout is empty: no JSON body"
    try:
        body = json.loads(stdout)
    except ValueError:
        return None, "stdout is not exactly one JSON object"
    if type(body) is not dict:
        return None, "stdout is JSON but not an object"
    return body, None


def _body_problem(command: str, entry: dict, body: dict, returncode: int):
    """Why this body is not a body of this command with this return code; None when it is."""
    keys = entry["body"]
    if keys["command"] is None:
        if "command" in body:
            return f"the body has a command key ({body['command']!r}); a body of {command} has none"
    elif type(body.get("command")) is not str or body["command"] != keys["command"]:
        return f"the body's command is {body.get('command')!r}, not {keys['command']!r}"
    word = body.get(keys["status_key"])
    if type(word) is not str:
        return f"the body has no text under '{keys['status_key']}'"
    if word not in entry["statuses"]:
        return f"the status word {word!r} is not in the table of {command}"
    code_key = keys["exit_code_key"]
    if code_key is None:
        if "exit_code" in body:
            return f"the body has an exit_code key; a body of {command} has none"
    else:
        if code_key not in body or type(body[code_key]) is not int:
            return f"the body's {code_key} is missing or not a whole number"
        if body[code_key] != returncode:
            return f"the body says exit code {body[code_key]}, the process ended with {returncode}"
    expected = entry["statuses"][word]["exit_code"]
    if returncode != expected:
        return f"status {word!r} belongs to exit code {expected}, the process ended with {returncode}"
    return None


def interpret(command: str, entry: dict, returncode: int, stdout: str, stderr: str) -> dict:
    """The envelope of a process that ended with `returncode`. entry = this command's entry of the
    coverage table. The envelope word is the table's word for the body's status, and only when the
    whole stdout is one JSON object of THIS command whose exit code agrees with the return code and
    with the table; everything else is "error"."""
    interrupted = _interrupted_next(entry) if returncode < 0 else None
    body, problem = _one_object(stdout)
    if body is None:
        return build(ERROR, returncode, f"{command}: {problem} (exit code {returncode})", {}, {},
                     tail_without_body(stdout, stderr), interrupted)
    paths = {key: body[key] for key in entry["path_keys"] if type(body.get(key)) is str}
    problem = _body_problem(command, entry, body, returncode)
    if problem is not None:
        return build(ERROR, returncode, f"{command}: {problem}", body, paths, stderr, interrupted)
    word = body[entry["body"]["status_key"]]
    detail = next((body[key] for key in ("message", "error", "reason", "note")
                   if type(body.get(key)) is str and body[key]), "")
    summary = f"{command}: status {word!r}, exit code {returncode}" + (f": {detail[:300]}" if detail else "")
    return build(entry["statuses"][word]["envelope"], returncode, summary, body, paths, stderr)
