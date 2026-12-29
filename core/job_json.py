"""The ONE JSON body of `fea start-run`, `fea run-status` and `fea stop-run` (GM.4.2.b), and of
`fea start-study` (GM.20.2.b2: the convergence study as a background job) and of
`fea start-check` (GM.20.2.c4: the solver determinism check as a background job).

build_body() builds every body of these commands and its docstring is the schema.
core/run_job.py (the commands) and cli.py (its own refusals) build every body with it. Nothing in
this module prints, reads a file or imports another pipeline module: a body holds only what its
caller established and handed in.
"""

import json

START = "start-run"
STATUS = "run-status"
STOP = "stop-run"
START_STUDY = "start-study"
START_CHECK = "start-check"

STARTED = "started"
LOCKED = "locked"
BUSY = "busy"
STUDY_CHILD = "study_child"
RUNNING = "running"
OK = "ok"
UNTRUSTED = "untrusted"
RESOURCE_STOP = "resource_stop"
ERROR = "error"
SIZE_FAILED = "size_failed"
REFUSED = "refused"
LOST = "lost"
STOPPED = "stopped"
NOT_RUNNING = "not_running"
NO_JOB = "no_job"
OTHER_JOB = "other_job"
UNKNOWN_PROJECT = "unknown_project"
UNKNOWN_RUN = "unknown_run"
USAGE_ERROR = "usage_error"
DETERMINISTIC = "deterministic"
NOT_COMPARED = "not_compared"
NON_DETERMINISTIC = "non_deterministic"

START_EXIT_CODES = {STARTED: 0, LOCKED: 1, BUSY: 1, STUDY_CHILD: 1, ERROR: 1, UNKNOWN_PROJECT: 1,
                    UNKNOWN_RUN: 1, USAGE_ERROR: 2}
"""`fea start-run`: 0 only when the job was started. Every other status: nothing of the run was
changed (`error` after the job's process could not be started: nothing is left of the job)."""

STATUS_EXIT_CODES = {RUNNING: 4, OK: 0, UNTRUSTED: 2, RESOURCE_STOP: 3, ERROR: 1, LOST: 1, STOPPED: 1,
                     NO_JOB: 1, OTHER_JOB: 1, UNKNOWN_PROJECT: 1, UNKNOWN_RUN: 1, USAGE_ERROR: 2,
                     SIZE_FAILED: 2, REFUSED: 1, DETERMINISTIC: 0, NOT_COMPARED: 0, NON_DETERMINISTIC: 2}
"""`fea run-status`: 0 = the job has ended and did what was asked (a run whose result is trusted,
or a BUCKLING run that asked no validation case, was solved and whose buckling factors were stored,
which no check judged: the Status phrase of its summary is "COMPLETED - buckling factors not checked
yet" (G5.2.2.f; G5.2.2.j: a buckling run whose case buckling_euler_column passed is trusted);
a study with every size recorded, a check that reproduced or, `not_compared`, made one solve and
so established NOTHING). `deterministic`, `not_compared` and `non_deterministic` (2) are the words
of a job that is a determinism check (GM.20.2.c4). `running` has the
exit code 4, which no other status of the command uses (MEND C-5): a script that goes on after
exit 0 never reads the files of an EARLIER solve as this job's. `size_failed` (2) and `refused`
(1) are the words of a job that is a convergence study (GM.20.2.b2): the study's own word and
code; a plain run never answers them."""

STOP_EXIT_CODES = {STOPPED: 0, NOT_RUNNING: 1, NO_JOB: 1, OTHER_JOB: 1, ERROR: 1, UNKNOWN_PROJECT: 1,
                   UNKNOWN_RUN: 1, USAGE_ERROR: 2}
"""`fea stop-run`: 0 only when this call ended a job that was running."""

CODES_OF = {START: START_EXIT_CODES, STATUS: STATUS_EXIT_CODES, STOP: STOP_EXIT_CODES}
"""Command word -> its table of status words and exit codes."""

START_STUDY_EXIT_CODES = {STARTED: 0, LOCKED: 1, BUSY: 1, STUDY_CHILD: 1, ERROR: 1, UNKNOWN_PROJECT: 1,
                          UNKNOWN_RUN: 1, USAGE_ERROR: 2}
"""`fea start-study` (GM.20.2.b2): the status words and codes of start-run, word for word (a dict
display of its own: the gate of the MCP door reads a table only in that form). The table stands
BESIDE CODES_OF (the three commands that have a tool at the MCP door)."""
assert START_STUDY_EXIT_CODES == START_EXIT_CODES

START_CHECK_EXIT_CODES = {STARTED: 0, LOCKED: 1, BUSY: 1, STUDY_CHILD: 1, ERROR: 1, UNKNOWN_PROJECT: 1,
                          UNKNOWN_RUN: 1, USAGE_ERROR: 2}
"""`fea start-check` (GM.20.2.c4): the status words and codes of start-run, word for word."""
assert START_CHECK_EXIT_CODES == START_EXIT_CODES

_TABLES = {**CODES_OF, START_STUDY: START_STUDY_EXIT_CODES, START_CHECK: START_CHECK_EXIT_CODES}

KEYS = ("command", "status", "exit_code", "project", "run", "job", "started_at", "seconds",
        "log_tail", "result", "message")


def build_body(command: str, status: str, message: str, *, project: str | None = None,
               run: str | None = None, job: str | None = None, started_at: str | None = None,
               seconds: float | None = None, log_tail: list | None = None,
               result: dict | None = None) -> dict:
    """One body of a job command: the same eleven keys for every command, in every status.

        command     "start-run" | "run-status" | "stop-run" | "start-study" | "start-check"
        status      start-run:   "started" (0: the job runs in the background; `job` is its id),
                                 "locked" (1: another live process writes into the run, or its
                                 lock could not be checked; nothing changed), "busy" (1: a
                                 background job of this workspace is alive; one at a time;
                                 nothing changed), "study_child" (1: the run word names a
                                 convergence-study child, "<run>/<size>"; a job is started for
                                 a run only; nothing changed),
                                 "error" (1: the job could not be started; nothing is left)
                    start-study: the words and codes of start-run ("started": the convergence
                                 study of the run goes on in the background as the run's job;
                                 "study_child": a study is started for a run, not for a child)
                    start-check: the words and codes of start-run ("started": the determinism
                                 check of the run goes on in the background as the run's job);
                                 "error" also: the run has no solver input yet
                    run-status:  "running" (4: not finished; read NO result of this run yet),
                                 then the word and the code of the run's own answer: "ok" (0),
                                 "untrusted" (2), "resource_stop" (3), "error" (1: also every
                                 other word the run answered, which `result.status` names);
                                 "lost" (1: no process of the job is left and it left no
                                 answer), "stopped" (1: ended by stop-run)
                                 A job that is a convergence study (started by start-study):
                                 "running" as above, then the STUDY's own word and code: "ok"
                                 (0: every size recorded; NOT "converged", see the verdicts
                                 in `result`), "size_failed" (2), "resource_stop" (3),
                                 "refused" (1: refused before anything was built or written;
                                 `result.message` is the reason), "error" (1: also every
                                 other word the study answered); "lost", "stopped" as above.
                                 A RUNNING job carries no key that says "study": its message
                                 names the study and what it does (its sizes, its refinement
                                 until settled, the quantities it adds from the stored results
                                 or the quantities it watches: run_job.study_description, since
                                 G6.5.2.g); once ended, `result.command` is "converge".
                                 A job that is a determinism check (start-check): "running" as
                                 above, then "deterministic" (0), "not_compared" (0: one solve,
                                 nothing established), "non_deterministic" (2), "error" (1: also
                                 every other word of the check, named in `result.status`);
                                 "lost", "stopped" as above. These words speak of repeatability
                                 only, never of whether results are right.
                    stop-run:    "stopped" (0: the job was ended by this call), "not_running"
                                 (1: the job had ended already; nothing was changed), "error"
                                 (1: the job could not be ended, or could not be checked)
                    run-status and stop-run: "no_job" (1: the run has no job record),
                                 "other_job" (1: the --job given is not this run's job)
                    all five:    "unknown_project" (1), "unknown_run" (1), "usage_error" (2)
        exit_code   the process exit code: the code of that status of that command
        project     the project name, null when none was established
        run         the run name, null when none was established
        job         the id of the run's job, null when the run has none (or none was read)
        started_at  local time "YYYY-MM-DD HH:MM:SS" of the job's start, null without a job
        seconds     run-status "running" only: whole seconds since the start; else null
        log_tail    run-status "running" only: the last lines of the run's pipeline log, or,
                    for a study job, of the JOB's own log (the study's progress); a list of
                    texts, [] when the log is not there yet; else null
        result      run-status only, when the job has ended and left an answer: the body of the
                    job's `fea run --json` (for a study job: of its `fea converge --json`,
                    core/study_json.py; for a check job: of its `fea check --json`,
                    core/check_json.py), whole and unchanged; else null
        message     one text for a person: what happened and what to do now
    """
    codes = _TABLES[command]
    if status not in codes:
        raise ValueError(f"{status!r} is no status word of {command}")
    body = {"command": command, "status": status, "exit_code": codes[status], "project": project,
            "run": run, "job": job, "started_at": started_at, "seconds": seconds,
            "log_tail": log_tail, "result": result, "message": str(message)}
    assert tuple(body) == KEYS
    return body


def dumps(body: dict) -> str:
    """The text form of a body: ONE line of ASCII JSON and a line break."""
    return json.dumps(body, ensure_ascii=True, allow_nan=False) + "\n"
