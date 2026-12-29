"""A run that goes on in the background (GM.4.2.b): start, status, stop.

`fea start-run`, `fea run-status` and `fea stop-run` (cli.job_command) are these three functions;
each returns ONE body of core/job_json.py.

start   takes the run's lock for the job (core/run_lock.py), starts the job command (cli.py:
        `fea run <project> <run> --json`) as a process of its own: its own session and process
        group, standard input the null device, standard output the result file and standard
        error the log file of the run's job folder (core/run_layout.py). It writes the job record
        and returns at once. The run inside the job is the same code as a foreground run, under
        its own time limit and memory guard; nothing waits for it.
        The job is DETACHED BY DESIGN: it goes on when the terminal or the MCP server that
        started it ends, and it is found and ended from any process by its record (stop).
status  starts nothing and writes nothing. `running` while ANY process of the job's group lives;
        after that the word of the run's own answer, read from the result file; `lost` when no
        process of the group is left and no answer was left; `stopped` after stop.
stop    PROVES that the process group of the record is the job's (group_proof), sends SIGTERM
        to it, proves it again and sends SIGKILL after TERM_WAIT_S, waits until no process of
        the group is left, notes the stop in the record, writes the run's marker of a run not
        completed and removes the lock. A group that is not proven is never signalled.

A start that is REFUSED (study_child, locked, busy, error before the job's process is started)
changes nothing of the run: the record, result and log of an earlier, ended job stay, and status
still gives that job's answer (round 2, row J3). They are replaced only by a start that goes on.
A study child ("<run>/<size>") is refused: the one-job rule reads the records of runs only.

ONE background job per workspace at a time (machine safety: the memory budget of
core/resource_policy.py is for ONE solver): start is refused with `busy` while a job of any run
of the workspace is alive. What this limit does NOT cover, named (plan review C-8, reversible):
the limit of the machine is now ONE background solve PLUS whatever else is started beside it. A
foreground `fea run` on another run is not refused while a job lives, and one tool call of the
MCP server (a mesh build that loads Gmsh and a STEP file) can run beside the job.

A job can also be the solver determinism CHECK of the run (`fea start-check`, GM.20.2.c4: the job
is `fea check <project> <run> [--threads N] [--trials N] --json`; kind "check"). It is refused at
the door for a run with no solver input. NO resource check is made and the check's solves have no
memory or time limit. status reads the body of core/check_json.py; the log tail is the JOB's log;
stop writes NO marker, removes the trial folders the ended check left beside the solver input
(only while the run's lock is the job's or no lock stands) and then the lock by the token.

A record stores no project name, run name or path, so a rename leaves nothing stale. The record
holds the lock's token: it stands in the same folder as the lock file, which holds it too.

A job is a RUN (`fea start-run`: the job is `fea run <project> <run> --json`) or a convergence
STUDY of the run (`fea start-study`, GM.20.2.b2: the job is `fea converge <project> <run> --sizes
... --json`, and since G6.5.2.g with every word of `fea start-study`: --watch, --allow, --auto,
--ratio, --max-steps). The record's `kind` says which ("run" | "study"; a record without it is a
run) and a study record holds the `sizes` text ("" when --sizes was not given) and, each only when
given, `watch` and `allow` (lists of the typed texts), `auto` (true), `ratio` and `max_steps` (the
typed texts): STUDY_RECORD_KEYS. A record without them reads as before. Every message that names a
study job names it by study_description. A study job stands in the BASE run's job folder, so the
one-job rules hold unchanged. For a study job: status reads the body of core/study_json.py and
gives the study's own word; the log tail is that of the JOB's log (the study's progress goes
to standard error); stop writes NO marker into the base run's results (the study wrote none
there), removes the base run's lock by the token and then the lock of every size run of the
study whose holder is gone (run_lock.remove_if_stale). Nothing is deleted by stop.

clear_ended is the removal of MEND C-6 (a): a door that holds the run's lock and goes on to WRITE
removes the record, result and log of an ENDED job first, so run-status never answers with the
body of a job whose results the door has replaced; it then says `no_job`. A door that is refused
before it writes does not call it (the report door on a run with no completed solve).

Not closed, named: two start-run on two runs of one workspace in the same instant can BOTH be
refused as busy (each sees the other's record; neither started: the safe side). A record whose
identity could not be read at the start (`ps` failed) is proven only once the job's run holds
the lock: for that instant the job counts as gone. Processes of a job that outlive BOTH its
leading process and its run (a solver the watcher has not ended yet) are not proven: status
then says `lost` and start is not `busy` while they still end.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from core import job_json, run_layout, run_lock
from core.fs_safety import remove_tree
from core.logging_setup import PipelineError

JOB_ID = re.compile(r"job-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
"""The form of a job id (the MCP door holds the same rule, restated in mcp_server/runner.py)."""

TERM_WAIT_S = 5.0
"""PROVISIONAL: the wait between SIGTERM and SIGKILL of stop. No measured basis."""

GONE_WAIT_S = 15.0
"""PROVISIONAL: how long stop waits after SIGKILL until no process of the group is left."""

POLL_S = 0.1
"""PROVISIONAL: the pause between two readings of the job's group while stop waits."""

LOG_TAIL_LINES = 10
"""PROVISIONAL: how many last lines of the run's pipeline log a `running` answer carries."""

LOG_TAIL_BYTES = 8000
"""PROVISIONAL: how much of the end of the pipeline log is read for those lines."""

PIPELINE_ROOT = Path(__file__).resolve().parent.parent
CLI_SCRIPT_NAME = "cli.py"

PHASE_STARTING = "starting"
PHASE_STARTED = "started"

KIND_RUN = "run"
KIND_STUDY = "study"
KIND_CHECK = "check"

CHECK_RUNNING_MESSAGE = ("The background job {job}, the determinism check of run '{run}', is NOT "
                         "finished (started {at}, {seconds} s ago). Ask again with `fea run-status`.")
TRIALS_LEFT = "Trial folder(s) left"
"""The words with which stop's message names trial folders it did not remove (the menu looks for them)."""

STUDY_RUNNING_MESSAGE = ("The background job {job}, the convergence study of run '{run}' "
                         "({described}), is NOT finished (started {at}, {seconds} s ago). Ask again with "
                         "`fea run-status`; read no result of this study meanwhile: its size runs "
                         "and its manifest are incomplete or of an earlier study.")
"""{described}: study_description of the record ("sizes <text>" for a job of --sizes alone)."""

STUDY_RECORD_KEYS = ("watch", "allow", "auto", "ratio", "max_steps")
"""The keys a study record holds beside `sizes`, each only when its word was given to `fea
start-study` (G6.5.2.g): watch and allow, the list of the typed texts of each --watch and --allow;
auto, true; ratio and max_steps, the typed text of the last --ratio and --max-steps."""

STUDY_NO_WORDS = "its words are not on record"
"""What study_description gives for a study record that holds no sizes and none of the words
(only a record not written by `fea start-study` can be so); never "sizes " with no text."""

STOP_MARKER_LINE = ("Stopped by `fea stop-run` at {at}: the background job {job} was ended before "
                    "its run completed. The results here are incomplete or of an earlier solve.")
RUNNING_MESSAGE = ("The background job {job} of run '{run}' is NOT finished (started {at}, {seconds} s "
                   "ago). Ask again with `fea run-status`; read no result of this run meanwhile: the "
                   "result files on disk are incomplete or of an earlier solve.")
STUDY_CHILD_LINE = ("'{run}' names a convergence-study child. A background job is started for a run "
                    "only; a study child is solved by `fea run` or `fea converge`. Nothing was "
                    "started and nothing was changed.")
NOT_YOURS_LINE = ("It may be a job you did not start (the user's, or another agent's): end it only "
                  "on the user's word, never to make room for this run.")
UNPROVEN_LINE = ("The processes of group {group} cannot be shown to be those of the job {job}: the "
                 "job's leading process is gone or its pid belongs to another process now, and the "
                 "run's lock does not name a member of that group as the job's holder. Nothing was "
                 "signalled and nothing was changed. Read `fea run-status {project} {run}`: when it "
                 "says that the job has ended, there is nothing to stop.")

PROVEN, UNPROVEN, GONE, UNREADABLE = "proven", "unproven", "gone", "unreadable"

_STARTED: list = []
"""The Popen objects of the jobs this process started (kept so that none is collected while its
child runs; a job is never waited for)."""


def _now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_job_id() -> str:
    return f"job-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def read_record(run_dir) -> dict | None:
    """The job record of a run, or None when there is none or it cannot be read as one."""
    try:
        record = json.loads(run_layout.job_record_file(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(record, dict) or not isinstance(record.get("job"), str)
            or type(record.get("pid")) is not int or record["pid"] <= 0
            or record.get("phase") not in (PHASE_STARTING, PHASE_STARTED)):
        return None
    return record


def kind_of(record: dict | None) -> str | None:
    """The kind of a record's job, "run" | "study" | "check" (a record without `kind` is a run),
    or None when there is no record. THE one reader of the kind."""
    if record is None:
        return None
    return record["kind"] if record.get("kind") in (KIND_STUDY, KIND_CHECK) else KIND_RUN


def study_sizes_of(record: dict | None) -> str | None:
    """The sizes text of a record whose job is a convergence study, or None when the job is a run
    (a record without `kind` is a run) or there is no record."""
    if kind_of(record) != KIND_STUDY:
        return None
    return str(record.get("sizes") or "")


def _texts_of(record: dict, key: str) -> list[str]:
    value = record.get(key)
    return [str(text) for text in value] if isinstance(value, list) else []


def study_description(record: dict) -> str:
    """What a study job does, from its record (G6.5.2.g): the ONE text every message and menu line
    that names a study job gives. A record of --sizes alone (or one written before G6.5.2.g) gives
    exactly "sizes <text>", so those texts read as before. Otherwise the parts, joined by "; ":
    "sizes <text>" when --sizes was given; "refining until settled (ratio R, at most N steps)" for
    --auto, with the typed values or the defaults of `fea converge --auto`
    (tools.convergence.AUTO_RATIO_DEFAULT, AUTO_MAX_STEPS_DEFAULT); "adding <items> from the stored
    results" for the add form (--watch with neither --sizes nor --auto); then "watching <items>"
    when --watch was given and the job is not the add form. <items> are the typed --watch texts
    as typed (an @PCT kept), joined by ", ". Never "sizes " with no text (STUDY_NO_WORDS)."""
    sizes = str(record.get("sizes") or "")
    watch = _texts_of(record, "watch")
    auto = record.get("auto") is True
    parts = [f"sizes {sizes}"] if sizes else []
    if auto:
        ratio, steps = record.get("ratio"), record.get("max_steps")
        if ratio is None or steps is None:
            # the defaults are those of the study itself (one source), read only when one is needed
            from tools.convergence import AUTO_MAX_STEPS_DEFAULT, AUTO_RATIO_DEFAULT
            ratio = AUTO_RATIO_DEFAULT if ratio is None else ratio
            steps = AUTO_MAX_STEPS_DEFAULT if steps is None else steps
        parts.append(f"refining until settled (ratio {ratio}, at most {steps} steps)")
    elif not sizes and watch:
        parts.append(f"adding {', '.join(watch)} from the stored results")
        watch = []
    if watch:
        parts.append(f"watching {', '.join(watch)}")
    return "; ".join(parts) or STUDY_NO_WORDS


def study_restart(record: dict, run_dir) -> tuple[str, bool]:
    """(words, remove_first) of the advice to start a stopped study job again (G6.5.2.g): words =
    the job's own recorded words of `fea start-study` (--sizes <text>; --auto [--ratio R]
    [--max-steps N]; each --watch and --allow as typed; --force is not recorded and is not given),
    for a record of --sizes alone exactly "--sizes <text>" as before. remove_first: the job was
    --auto and the run's study manifest exists, so `fea converge --auto` would refuse the words
    (tools.convergence.AUTO_HELD: a run that holds a study) until the study is removed with `fea
    delete-study <project> <run> --yes`; with no manifest the words alone start it again."""
    sizes = str(record.get("sizes") or "")
    words = [f"--sizes {sizes}"] if sizes else []
    auto = record.get("auto") is True
    if auto:
        ratio, steps = record.get("ratio"), record.get("max_steps")
        tail = (f" --ratio {ratio}" if ratio is not None else "") + \
               (f" --max-steps {steps}" if steps is not None else "")
        words.append(f"--auto{tail}")
    words += [f"--watch {text}" for text in _texts_of(record, "watch")]
    words += [f"--allow {text}" for text in _texts_of(record, "allow")]
    remove_first = auto and run_layout.study_manifest_file(run_dir).is_file()
    return " ".join(words), remove_first


def _restart_line(record: dict, run_dir, project: str, run_name: str, lead: str) -> str:
    """The last sentence of the stopped and stop texts of a study job: `lead` and the command, or
    for an --auto job whose run holds a study the removal first (study_restart)."""
    words, remove_first = study_restart(record, run_dir)
    command = f"`fea start-study {project} {run_name} {words}`"
    if not remove_first:
        return f"{lead} {command}."
    return (f"The sizes it finished stay in the study; --auto starts only on a run that holds no "
            f"study, so to start it again remove the study first with `fea delete-study {project} "
            f"{run_name} --yes` (this deletes those sizes), then {command}.")


def _write_record(run_dir, record: dict) -> None:
    path = run_layout.job_record_file(run_dir)
    temp = run_layout.job_record_temp_file(run_dir, f"job.{os.getpid()}")
    temp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def group_members(group: int) -> list[int] | None:
    """The pids of the live processes (no zombies) of a process group; None when the process
    listing could not be read (never taken as "no process")."""
    # WINDOWS-UNTESTED [W-GM42B-1]: the processes of a job are found with `ps -A -o pid= -o pgid= -o stat=` and a process group, which win32 does not have; `fea start-run` is refused there, so this function is never reached with a job | RISK: LOW | VERIFY: on Windows `fea start-run <project> <run> --json` answers status error with the line "no background job on this system" and starts nothing
    env = dict(os.environ)
    env["LC_ALL"] = "C"
    env["TZ"] = "UTC"
    try:
        from solving import lifeline
        done = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "pgid=", "-o", "stat="],
                              capture_output=True, text=True, timeout=lifeline.PS_TIMEOUT_S, env=env)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    members = []
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        if int(parts[1]) == group and not parts[2].startswith("Z"):
            members.append(int(parts[0]))
    return members


def _identity_of(pid: int) -> tuple[str, str | None]:
    """solving.lifeline.read_identity, with every fault of the reading as ("unreadable", None)."""
    try:
        from solving import lifeline
        return lifeline.read_identity(pid)
    except Exception:  # noqa: BLE001 - not readable is never taken as proven and never as gone
        return UNREADABLE, None


def group_proof(record: dict, run_dir) -> tuple[str, list[int]]:
    """(word, the live members of the record's process group) for a STARTED job (work review
    C-31). The number of a group whose processes have all ended can be given to a new process
    later, so live members alone prove nothing. The group is the job's only when PROVEN:
    (i)  the process with the record's pid is alive and has the record's identity, a non-empty
         text (that pid was not given away, so the group of that number is still the job's); or
    (ii) the run's lock holds the record's token and its holder is a member of the group whose
         identity now is the lock record's (the job's run, after its leading process has gone).
    "proven" | "unproven" (live members, no proof) | "gone" (no live member) | "unreadable" (the
    process listing, or an identity a proof needed, could not be read: never taken as gone)."""
    pid, identity = record["pid"], record.get("identity")
    members = group_members(pid)
    if members is None:
        return UNREADABLE, []
    if not members:
        return GONE, []
    unread = False
    if isinstance(identity, str) and identity:
        state, now = _identity_of(pid)
        if state == "alive" and now == identity:
            return PROVEN, members
        unread = state not in ("alive", "gone")
    token, lock = record.get("token"), run_lock.record_of(run_dir)
    if (lock is not None and isinstance(token, str) and token and lock["token"] == token
            and lock["pid"] in members and isinstance(lock.get("identity"), str) and lock["identity"]):
        state, now = _identity_of(lock["pid"])
        if state == "alive" and now == lock["identity"]:
            return PROVEN, members
        unread = unread or state not in ("alive", "gone")
    return (UNREADABLE if unread else UNPROVEN), members


def job_alive(record: dict, run_dir) -> str:
    """"alive" | "gone" | "unreadable" for the job of a record. A started job is alive while its
    process group is PROVEN to be the job's (group_proof): while ANY process of it lives (MEND
    C-4) and the proof holds. Members that are not proven count as GONE, for `running` and for
    `busy` alike (C-31). A job that is still being started is alive while the start-run process
    that wrote the record lives with the record's identity; a record without identity proves
    nothing."""
    pid, identity = record["pid"], record.get("identity")
    if record["phase"] == PHASE_STARTING:
        if not isinstance(identity, str) or not identity:
            return GONE
        state, now = _identity_of(pid)
        if state == "gone":
            return GONE
        if state != "alive":
            return UNREADABLE
        return "alive" if now == identity else GONE
    word, _members = group_proof(record, run_dir)
    return {PROVEN: "alive", UNPROVEN: GONE}.get(word, word)


def clear_ended(run_dir) -> bool:
    """Remove the record, result and log of an ENDED job of a run (MEND C-6 (a)). Called by a
    door that HOLDS the run's lock and goes on to write. Nothing is removed while the job is
    alive or cannot be checked, and nothing in the job's own process. True: files were removed."""
    if run_lock.is_job_process():
        return False
    files = [run_layout.job_record_file(run_dir), run_layout.job_result_file(run_dir),
             run_layout.job_log_file(run_dir)]
    if not any(os.path.lexists(path) for path in files):
        return False
    record = read_record(run_dir)
    if record is not None and job_alive(record, run_dir) != "gone":
        return False
    for path in files:
        with contextlib.suppress(OSError):
            path.unlink()
    return True


def _other_live_job(projects_dir: Path, own_run_dir: Path) -> tuple[str, str, dict] | None:
    """(project, run, record) of a live job of ANOTHER run of the workspace, or None. A job that
    cannot be checked counts as live (the safe side)."""
    try:
        projects = sorted(entry for entry in projects_dir.iterdir()
                          if entry.is_dir() and not entry.is_symlink())
    except OSError:
        return None
    for project in projects:
        try:
            folders = run_layout.run_folders(project)
        except OSError:
            continue
        for folder in folders:
            if folder == own_run_dir or not os.path.lexists(run_layout.job_record_file(folder)):
                continue
            record = read_record(folder)
            if record is not None and job_alive(record, folder) != "gone":
                return project.name, run_layout.ref_of(folder), record
    return None


def job_command(run_words: list[str]) -> list[str]:
    """The command of the job: cli.py of this pipeline with the words of the run (cli.job_command
    builds them: `run <project> <run> [the run's own override words] --json`)."""
    return [sys.executable, str(PIPELINE_ROOT / CLI_SCRIPT_NAME), *run_words]


def start(project_dir, run_name: str, run_words: list[str], *, kind: str = KIND_RUN,
          sizes: str | None = None, study: dict | None = None) -> dict:
    """`fea start-run`: one body of core/job_json.py (command "start-run"). run_words: the words of
    the job's `fea run`, from the command word on. kind "study" (`fea start-study`, command
    "start-study"): run_words are the words of the job's `fea converge`, sizes its --sizes text
    (None: not given), study the record keys of its other words, each only when given
    (STUDY_RECORD_KEYS; G6.5.2.g).
    kind "check" (`fea start-check`, command "start-check"): the words of the job's `fea check`."""
    if kind not in (KIND_RUN, KIND_STUDY, KIND_CHECK):
        raise ValueError(f"{kind!r} is no kind of a background job")
    given = dict(study or {})                   # the record keys of the study's other words
    if set(given) - set(STUDY_RECORD_KEYS) or (given and kind != KIND_STUDY):
        raise ValueError(f"start: {sorted(given)} are not keys of a study record "
                         f"({', '.join(STUDY_RECORD_KEYS)}), or the job is no study")
    study = kind == KIND_STUDY
    check = kind == KIND_CHECK
    command_word = {KIND_RUN: job_json.START, KIND_STUDY: job_json.START_STUDY,
                    KIND_CHECK: job_json.START_CHECK}[kind]
    project_dir = Path(project_dir)
    names = {"project": project_dir.name, "run": run_name}

    def body(status, message, **more):
        return job_json.build_body(command_word, status, message, **names, **more)

    if "/" in run_name:
        # Work review C-32: the record of a study child lies under its base run, where the scan of
        # the one-job rule (_other_live_job) does not read; refused BEFORE anything is created.
        return body(job_json.STUDY_CHILD, STUDY_CHILD_LINE.format(run=run_name))
    if sys.platform == "win32" or not hasattr(os, "killpg"):
        # WINDOWS-UNTESTED [W-GM42B-2]: a background job needs a session and a process group of its own (start_new_session, os.killpg) and the `ps` identity; none exists on win32, so start-run is refused there before anything is created | RISK: LOW | VERIFY: on Windows `fea start-run <project> <run>` prints this one line, exits 1 and leaves no `.job` folder
        return body(job_json.ERROR, "There is no background job on this system (it needs a POSIX "
                                    "process group). Nothing was started. Use `fea run` instead.")
    run_dir = run_layout.run_root(project_dir, run_name)
    if check and run_layout.solve_failed_file(run_layout.results_dir(run_dir)).exists():
        # A solve that failed, was stopped or was ended leaves its solver input behind; the marker
        # tells. Refused before a lock or `.job`, so the earlier job's record stays readable.
        return body(job_json.ERROR, f"Run '{run_name}': its last solve did not complete; solve it "
                                    f"first (`fea run {project_dir.name} {run_name}`), then check. "
                                    f"A solve of the run that is still going reads the same. "
                                    f"Nothing was started and nothing was changed.")
    if check and not run_layout.inp_files(run_layout.results_dir(run_dir)):
        # Refused at the door, before a lock or a job folder is made (the check keeps its own test).
        return body(job_json.ERROR, f"Run '{run_name}' has no solver input yet: it must be solved "
                                    f"first (`fea run {project_dir.name} {run_name}`), then checked. "
                                    f"Nothing was started and nothing was changed.")
    if run_lock.own_identity() is None:
        return body(job_json.ERROR, "The identity of this process could not be read (`ps`), so its "
                                    "record could not be told from that of a process that has "
                                    "ended. Nothing was started. Give the command again.")
    try:
        hold = run_lock.take(run_dir, run_lock.WHAT_JOB_START)
    except run_lock.RunLocked as refused:
        live = read_record(run_dir)
        if (live is not None and (check or kind_of(live) == KIND_CHECK)
                and job_alive(live, run_dir) != "gone"):
            return body(job_json.LOCKED, f"{refused} The holder is the run's background job "
                                         f"{live['job']}.", job=live["job"],
                        started_at=live.get("started_at"))
        return body(job_json.LOCKED, str(refused))
    if not hold.created:
        return body(job_json.ERROR, f"This process already holds the lock of run '{run_name}'; a "
                                    f"background job is started by a process that does not write "
                                    f"into the run itself. Nothing was started.")
    handed = False

    def busy_other(other):
        return body(job_json.BUSY,
                    f"A background job of this workspace is alive or could not be checked: "
                    f"{other[2]['job']} of run '{other[1]}' of project '{other[0]}' (started "
                    f"{other[2].get('started_at')}). One background job runs at a time (the "
                    f"memory budget is for one solver). Nothing was started and nothing of run "
                    f"'{run_name}' was changed. Wait for it (`fea run-status {other[0]} "
                    f"{other[1]}`). {NOT_YOURS_LINE} (`fea stop-run {other[0]} {other[1]}`)")

    try:
        earlier = read_record(run_dir)
        if earlier is not None and job_alive(earlier, run_dir) != "gone":
            return body(job_json.BUSY,
                        f"The background job {earlier['job']} of this run (started "
                        f"{earlier.get('started_at')}) is still alive or could not be checked. "
                        f"Nothing was started. Wait for it (`fea run-status`). {NOT_YOURS_LINE} "
                        f"(`fea stop-run`)", job=earlier["job"], started_at=earlier.get("started_at"))
        # Round 2, row J3: every refusal comes BEFORE anything of the run is changed. The record,
        # result and log of the run's earlier, ENDED job stay until this start goes on.
        other = _other_live_job(project_dir.parent, run_dir)
        if other is not None:
            return busy_other(other)
        try:
            kept = run_layout.job_record_file(run_dir).read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            kept = None
        except OSError as error:
            return body(job_json.ERROR, f"The record of the run's earlier job could not be read "
                                        f"({error}). Nothing was started and nothing was changed.")
        from solving import lifeline
        job = new_job_id()
        started_at = _now()
        record = {"job": job, "phase": PHASE_STARTING, "pid": os.getpid(),
                  "identity": run_lock.own_identity(), "host": socket.gethostname(),
                  "token": hold.token, "started_at": started_at, "started_epoch": time.time(),
                  "stopped_at": None, "kind": kind}
        if study:
            record["sizes"] = str(sizes or "")
            record.update(given)                 # G6.5.2.g: each key only when its word was given
        _write_record(run_dir, record)
        # The scan again, now that this start's own record stands: of two starts in one instant
        # each sees the other's record here. Refused: the earlier record is put back as it was.
        other = _other_live_job(project_dir.parent, run_dir)
        if other is not None:
            _put_back(run_dir, kept)
            return busy_other(other)
        command = job_command(list(run_words))
        env = dict(os.environ)
        env[run_lock.TOKEN_ENV] = hold.token      # the lock passes to the job by this ONE variable
        env["FEA_NO_GUI"] = "1"                   # a job has no terminal: never a window
        try:
            # From here the start goes on: the result and log of an earlier job are emptied.
            with open(run_layout.job_result_file(run_dir), "wb") as out, \
                    open(run_layout.job_log_file(run_dir), "wb") as err:
                process = subprocess.Popen(command, cwd=str(PIPELINE_ROOT), env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                           start_new_session=True)
        except (OSError, ValueError) as error:
            _remove_job_files(run_dir)
            return body(job_json.ERROR, f"The job could not be started ({type(error).__name__}: "
                                        f"{error}). Nothing is left of it; the lock was removed."
                                        + (" The record, result and log of the run's earlier, ended "
                                           "job were removed with it." if kept is not None else ""))
        _STARTED.append(process)
        state, identity = lifeline.read_identity(process.pid)
        record.update(phase=PHASE_STARTED, pid=process.pid,
                      identity=identity if state == "alive" else None)
        _write_record(run_dir, record)
        run_lock.hand_over(hold, run_dir, process.pid, record["identity"])
        handed = True
        if check:
            return body(job_json.STARTED,
                        f"The background job {job}, the determinism check of run '{run_name}', was "
                        f"started (process {process.pid}). NO resource check was made: the check's "
                        f"solves have no memory or time limit. The answer of the run's earlier job, "
                        f"if any, is replaced. It goes on when this terminal or the MCP server ends. "
                        f"Follow it with `fea run-status {project_dir.name} {run_name}`; end it with "
                        f"`fea stop-run {project_dir.name} {run_name}`.",
                        job=job, started_at=started_at)
        if study:
            return body(job_json.STARTED,
                        f"The background job {job}, the convergence study of run '{run_name}' "
                        f"({study_description(record)}), was started (process {process.pid}). It goes "
                        f"on when this terminal or the MCP server ends. Follow it with `fea "
                        f"run-status {project_dir.name} {run_name}`; end it with `fea stop-run "
                        f"{project_dir.name} {run_name}`. Read no result of this study before "
                        f"run-status says that the job has ended.", job=job, started_at=started_at)
        return body(job_json.STARTED,
                    f"The background job {job} of run '{run_name}' was started (process "
                    f"{process.pid}). It goes on when this terminal or the MCP server ends. Follow "
                    f"it with `fea run-status {project_dir.name} {run_name}`; end it with `fea "
                    f"stop-run {project_dir.name} {run_name}`. Read no result of this run before "
                    f"run-status says that the job has ended.", job=job, started_at=started_at)
    finally:
        if not handed:
            run_lock.release(hold)


def _remove_job_files(run_dir) -> None:
    for path in (run_layout.job_record_file(run_dir), run_layout.job_result_file(run_dir),
                 run_layout.job_log_file(run_dir)):
        with contextlib.suppress(OSError):
            path.unlink()


def _put_back(run_dir, kept: bytes | None) -> None:
    """A start that is refused after it wrote its own record: the record file is again what it
    was before (the bytes of the earlier job's record, or no file). Result and log were not
    touched yet."""
    path = run_layout.job_record_file(run_dir)
    if kept is None:
        with contextlib.suppress(OSError):
            path.unlink()
        return
    temp = run_layout.job_record_temp_file(run_dir, f"job.{os.getpid()}")
    temp.write_bytes(kept)
    os.replace(temp, path)


def _log_tail(project_dir: Path, run_name: str) -> list[str]:
    run_dir = run_layout.run_root(project_dir, run_name)
    try:
        path = run_layout.pipeline_log_file(run_dir, run_name)
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_BYTES))
            text = handle.read().decode("utf-8", errors="replace")
    except (OSError, ValueError, PipelineError):
        return []
    return text.splitlines()[-LOG_TAIL_LINES:]


def _result_body(run_dir) -> dict | None:
    """The ONE body the job's `fea run --json` wrote, or None when the result file holds none."""
    from core import run_json
    try:
        data = run_layout.job_result_file(run_dir).read_bytes()
        loaded = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(loaded, dict) or type(loaded.get("exit_code")) is not int:
        return None
    return run_json.read_child_body(data, loaded["exit_code"])


def _job_log_tail(run_dir) -> list[str]:
    """The last lines of the JOB's own log (what the job wrote on standard error): the progress of
    a study job, which writes nothing into the base run's pipeline log."""
    try:
        with open(run_layout.job_log_file(run_dir), "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_BYTES))
            text = handle.read().decode("utf-8", errors="replace")
    except (OSError, ValueError, PipelineError):
        return []
    return [line for line in text.splitlines() if line.strip()][-LOG_TAIL_LINES:]


def _study_result_body(run_dir) -> dict | None:
    """The ONE body the job's `fea converge --json` wrote (core/study_json.read_child_body), or
    None when the result file holds none."""
    from core import study_json
    try:
        data = run_layout.job_result_file(run_dir).read_bytes()
        loaded = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(loaded, dict) or type(loaded.get("exit_code")) is not int:
        return None
    return study_json.read_child_body(data, loaded["exit_code"])


def _study_status(record: dict, run_dir, project_dir: Path, run_name: str, body) -> dict:
    """run-status for a job that is a convergence study (GM.20.2.b2). Read only."""
    from core import study_json
    job, described = record["job"], study_description(record)
    if record.get("stopped_at"):
        return body(job_json.STOPPED,
                    f"The background job {job}, the convergence study of run '{run_name}' "
                    f"({described}), was ended by `fea stop-run` at {record['stopped_at']} before the "
                    f"study completed. The study manifest holds every size the job had recorded "
                    f"by then (there is none when it had recorded no size and none was on "
                    f"record); a size that was on record and that the job had begun to solve "
                    f"again is no longer a point of the study and is named there under "
                    f"replaced_not_completed; a size run it had begun "
                    f"is incomplete. The results of run '{run_name}' itself were not touched. "
                    + _restart_line(record, run_dir, project_dir.name, run_name,
                                    "Start the study again with"))
    if job_alive(record, run_dir) != "gone":
        seconds = None
        if isinstance(record.get("started_epoch"), (int, float)):
            seconds = max(0, int(time.time() - record["started_epoch"]))
        return body(job_json.RUNNING,
                    STUDY_RUNNING_MESSAGE.format(job=job, run=run_name, described=described,
                                                 at=record.get("started_at"), seconds=seconds),
                    seconds=seconds, log_tail=_job_log_tail(run_dir))
    result = _study_result_body(run_dir)
    if result is None:
        return body(job_json.LOST,
                    f"No process of the background job {job} (the convergence study of run "
                    f"'{run_name}', {described}) is left and it left no answer of a study: it "
                    f"was ended from outside, or the machine was restarted. Its size runs and its "
                    f"manifest may be incomplete. What the job wrote on standard error: "
                    f"{run_layout.job_log_file(run_dir)}")
    word = result["status"]
    own = {study_json.OK: job_json.OK, study_json.SIZE_FAILED: job_json.SIZE_FAILED,
           study_json.RESOURCE_STOP: job_json.RESOURCE_STOP, study_json.REFUSED: job_json.REFUSED,
           study_json.ERROR: job_json.ERROR}
    if word in own:
        return body(own[word],
                    f"The background job {job} has ended; its convergence study ({described}) "
                    f"answered {word!r}" + (f": {result['message']}" if result.get("message") else "."),
                    result=result)
    return body(job_json.ERROR,
                f"The background job {job} has ended; its convergence study ({described}) "
                f"answered {word!r} (exit code {result['exit_code']}): {result.get('message') or ''}",
                result=result)


def _check_result_body(run_dir) -> dict | None:
    """The ONE body the job's `fea check --json` wrote (core/check_json.read_child_body), or None
    when the result file holds none."""
    from core import check_json
    try:
        data = run_layout.job_result_file(run_dir).read_bytes()
        loaded = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(loaded, dict) or type(loaded.get("exit_code")) is not int:
        return None
    return check_json.read_child_body(data, loaded["exit_code"])


def _check_status(record: dict, run_dir, run_name: str, body) -> dict:
    """run-status for a job that is a determinism check (GM.20.2.c4). Read only."""
    job = record["job"]
    if record.get("stopped_at"):
        return body(job_json.STOPPED,
                    f"The background job {job}, the determinism check of run '{run_name}', was ended "
                    f"by `fea stop-run` at {record['stopped_at']} before the check completed. Nothing "
                    f"is established about repeatability. The run's own results were not touched. "
                    f"Start the check again when needed.")
    if job_alive(record, run_dir) != "gone":
        seconds = None
        if isinstance(record.get("started_epoch"), (int, float)):
            seconds = max(0, int(time.time() - record["started_epoch"]))
        return body(job_json.RUNNING,
                    CHECK_RUNNING_MESSAGE.format(job=job, run=run_name,
                                                 at=record.get("started_at"), seconds=seconds),
                    seconds=seconds, log_tail=_job_log_tail(run_dir))
    result = _check_result_body(run_dir)
    if result is None:
        return body(job_json.LOST,
                    f"No process of the background job {job} (the determinism check of run "
                    f"'{run_name}') is left and it left no answer of a check: it was ended from "
                    f"outside, or the machine was restarted. Nothing is established about "
                    f"repeatability; the run's own results were not touched. What the job wrote on "
                    f"standard error: {run_layout.job_log_file(run_dir)}")
    word = result["status"]
    own = {job_json.DETERMINISTIC, job_json.NOT_COMPARED, job_json.NON_DETERMINISTIC, job_json.ERROR}
    said = f": {result['message']}" if result.get("message") else "."
    return body(word if word in own else job_json.ERROR,
                f"The background job {job} has ended; its determinism check answered {word!r} "
                f"(repeatability only, not whether the results are right){said}", result=result)


def _remove_trial_folders(record: dict, run_dir) -> str:
    """The trial folders a stopped check left beside the run's solver input are removed: folders
    of the check's name only, no symbolic link followed, and only while the run's lock is the
    stopped job's or no lock stands. Returns what stop's message adds."""
    raw = run_layout.raw_dir(run_dir)
    pattern = re.compile(re.escape(run_layout.DETERMINISM_TRIAL_PREFIX) + r"[0-9]+")
    try:
        found = sorted(entry for entry in raw.iterdir()
                       if pattern.fullmatch(entry.name) and entry.is_dir() and not entry.is_symlink())
    except (FileNotFoundError, NotADirectoryError):
        return ""
    except OSError as error:
        return f" {TRIALS_LEFT}: {raw} could not be read ({error})."
    if not found:
        return ""
    lock = run_lock.record_of(run_dir)
    if os.path.lexists(run_layout.lock_file(run_dir)) \
            and (lock is None or lock.get("token") != record.get("token")):
        return (f" {TRIALS_LEFT} in {raw}: the run's lock is not this job's (another process may be "
                f"using them): {', '.join(entry.name for entry in found)}.")
    left = []
    for entry in found:
        try:
            remove_tree(entry, allowed_root=raw)
        except (PipelineError, OSError) as error:
            left.append(f"{entry} ({error})")
    if left:
        return f" {TRIALS_LEFT}, could not be removed: {'; '.join(left)}."
    return f" {len(found)} determinism trial folder(s) were removed from beside the solver input."


def _job_refusal(command: str, run_dir, job, names: dict):
    """(record, None) or (None, body of no_job / other_job) for run-status and stop-run."""
    record = read_record(run_dir)
    if record is None:
        return None, job_json.build_body(
            command, job_json.NO_JOB,
            f"Run '{names['run']}' has no background job: none was started, or a later command "
            f"that wrote into the run removed the record of the ended one.", **names)
    if job is not None and job != record["job"]:
        return None, job_json.build_body(
            command, job_json.OTHER_JOB,
            f"The job of run '{names['run']}' is {record['job']}, not {job}. Nothing was changed.",
            job=record["job"], started_at=record.get("started_at"), **names)
    return record, None


def status(project_dir, run_name: str, job: str | None = None) -> dict:
    """`fea run-status`: one body of core/job_json.py (command "run-status"). Read only."""
    project_dir = Path(project_dir)
    names = {"project": project_dir.name, "run": run_name}
    run_dir = run_layout.run_root(project_dir, run_name)
    record, refusal = _job_refusal(job_json.STATUS, run_dir, job, names)
    if refusal is not None:
        return refusal
    facts = {"job": record["job"], "started_at": record.get("started_at"), **names}

    def body(word, message, **more):
        return job_json.build_body(job_json.STATUS, word, message, **facts, **more)

    if record.get("kind") == KIND_STUDY:
        return _study_status(record, run_dir, project_dir, run_name, body)
    if record.get("kind") == KIND_CHECK:
        return _check_status(record, run_dir, run_name, body)
    if record.get("stopped_at"):
        return body(job_json.STOPPED,
                    f"The background job {record['job']} was ended by `fea stop-run` at "
                    f"{record['stopped_at']} before its run completed. The results of this run are "
                    f"incomplete or of an earlier solve; the marker of a run not completed stands.")
    if job_alive(record, run_dir) != "gone":
        seconds = None
        if isinstance(record.get("started_epoch"), (int, float)):
            seconds = max(0, int(time.time() - record["started_epoch"]))
        return body(job_json.RUNNING,
                    RUNNING_MESSAGE.format(job=record["job"], run=run_name,
                                           at=record.get("started_at"), seconds=seconds),
                    seconds=seconds, log_tail=_log_tail(project_dir, run_name))
    result = _result_body(run_dir)
    if result is None:
        return body(job_json.LOST,
                    f"No process of the background job {record['job']} is left and it left no "
                    f"answer: it was ended from outside, or the machine was restarted. The results "
                    f"of this run are incomplete or of an earlier solve. What the job wrote on "
                    f"standard error: {run_layout.job_log_file(run_dir)}")
    word = result["status"]
    if word in (job_json.OK, job_json.UNTRUSTED, job_json.RESOURCE_STOP, job_json.ERROR):
        return body(word, f"The background job {record['job']} has ended; its run answered "
                          f"{word!r}" + (f": {result['message']}" if result.get("message") else "."),
                    result=result)
    return body(job_json.ERROR,
                f"The background job {record['job']} has ended; its run answered {word!r} (exit "
                f"code {result['exit_code']}): {result.get('message') or ''}", result=result)


def stop(project_dir, run_name: str, job: str | None = None) -> dict:
    """`fea stop-run`: one body of core/job_json.py (command "stop-run")."""
    project_dir = Path(project_dir)
    names = {"project": project_dir.name, "run": run_name}
    run_dir = run_layout.run_root(project_dir, run_name)
    record, refusal = _job_refusal(job_json.STOP, run_dir, job, names)
    if refusal is not None:
        return refusal
    facts = {"job": record["job"], "started_at": record.get("started_at"), **names}

    def body(word, message):
        return job_json.build_body(job_json.STOP, word, message, **facts)

    if not hasattr(os, "killpg"):
        return body(job_json.ERROR, "There is no background job on this system. Nothing was changed.")
    if record["phase"] != PHASE_STARTED:
        return body(job_json.ERROR, f"The job {record['job']} is still being started by process "
                                    f"{record['pid']}. Nothing was changed. Ask again in a moment.")
    group = record["pid"]
    proof, members = group_proof(record, run_dir)
    if proof == GONE:
        return body(job_json.NOT_RUNNING,
                    f"The background job {record['job']} had ended already. Nothing was changed. "
                    f"Its answer: `fea run-status {project_dir.name} {run_name}`.")
    if proof == UNREADABLE:
        return body(job_json.ERROR,
                    f"The processes of the job {record['job']} could not be read (the system's "
                    f"process listing failed). No signal was sent. Give the command again.")
    if proof != PROVEN:
        # Work review C-31: live processes with that group number that are not PROVEN to be the
        # job's are never signalled (the number of an ended group can belong to others now).
        return body(job_json.ERROR, UNPROVEN_LINE.format(group=group, job=record["job"],
                                                         project=project_dir.name, run=run_name))
    # The members of the proven group with their identities: what is left of them after SIGTERM
    # is still the job's, also when the leading process and the run have ended by then.
    seen = {}
    for member in members:
        state, text = _identity_of(member)
        if state == "alive" and text:
            seen[member] = text
    # WINDOWS-UNTESTED [W-GM42B-3]: SIGTERM and SIGKILL go to the job's process group with os.killpg, POSIX only; not reached on win32 (no job is started there) | RISK: LOW | VERIFY: none on Windows while start-run is refused there
    _signal_group(group, signal.SIGTERM)
    left = _wait_gone(group, TERM_WAIT_S)
    if left:
        # Proven AGAIN before SIGKILL: by (i) or (ii) of group_proof, or by a process that was a
        # member of the proven group before SIGTERM and still is one, under the same identity.
        if (group_proof(record, run_dir)[0] != PROVEN
                and not any(pid in seen and _identity_of(pid) == ("alive", seen[pid]) for pid in left)):
            return body(job_json.ERROR,
                        f"The job {record['job']} was asked to end (SIGTERM). The processes left in "
                        f"group {group} ({left}) can no longer be shown to be the job's, so NO "
                        f"forced end was sent. The lock and the record were left as they are. "
                        f"Read `fea run-status {project_dir.name} {run_name}`.")
        _signal_group(group, signal.SIGKILL)
        left = _wait_gone(group, GONE_WAIT_S)
    if left is None or left:
        return body(job_json.ERROR,
                    f"The job {record['job']} was signalled and its processes could not be seen "
                    f"to end within {TERM_WAIT_S + GONE_WAIT_S:g} s (left: {left}). The lock and "
                    f"the record were left as they are. Give the command again.")
    stopped_at = _now()
    record["stopped_at"] = stopped_at
    _write_record(run_dir, record)
    if record.get("kind") == KIND_STUDY:
        # A study writes nothing into the BASE run's results: NO marker is put there. The base
        # lock goes by the token; then the lock of each size run whose holder is gone. Nothing
        # is deleted and THIS door writes no manifest: the study itself has written its record
        # before each folder it replaced and after each size it recorded (GM.20.2.b4).
        described = study_description(record)
        if isinstance(record.get("token"), str):
            run_lock.remove_by_token(run_dir, record["token"])
        removed, kept = [], []
        try:
            children = run_layout.study_sizes(run_dir)
        except OSError:
            children = []
        for size in children:
            word, lock = run_lock.remove_if_stale(run_layout.study_dir(run_dir) / size)
            if word == "removed":
                removed.append(size)
            elif word == "kept":
                kept.append(f"{size} (process {lock['pid']})" if lock else f"{size} (not readable)")
        return body(job_json.STOPPED,
                    f"The background job {record['job']}, the convergence study of run "
                    f"'{run_name}' ({described}), was ended; no process of it is left and the "
                    f"lock of the run was removed. Nothing was deleted and no marker was written: "
                    f"the results of run '{run_name}' itself are "
                    f"as they were, and a size run the study had begun is incomplete. The study "
                    f"manifest holds every size the study had recorded before it was ended (there "
                    f"is none when it had recorded no size and none was on record); a size that "
                    f"was on record and that the study had begun to solve again is no longer a "
                    f"point of the study and is named there under replaced_not_completed."
                    + (f" The lock its size run left behind was removed: {', '.join(removed)}."
                       if removed else "")
                    + (f" A lock of a size run is still held or could not be checked and was "
                       f"left: {', '.join(kept)}." if kept else "")
                    + " " + _restart_line(record, run_dir, project_dir.name, run_name,
                                          "The study can be started again:"))
    if record.get("kind") == KIND_CHECK:
        # A check writes no result of the run: NO marker. The trial folders first, then the lock.
        trials = _remove_trial_folders(record, run_dir)
        if isinstance(record.get("token"), str):
            run_lock.remove_by_token(run_dir, record["token"])
        return body(job_json.STOPPED,
                    f"The background job {record['job']}, the determinism check of run "
                    f"'{run_name}', was ended; no process of it is left. No marker was written: the "
                    f"run's own results are as they were.{trials}")
    marker = run_layout.solve_failed_file(run_layout.results_dir(run_dir))
    marked = ""
    try:
        run_layout.ensure_parent(marker).write_text(
            STOP_MARKER_LINE.format(at=stopped_at, job=record["job"]) + "\n", encoding="utf-8")
    except OSError as error:
        marked = f" The marker of a run not completed could NOT be written ({error})."
    if isinstance(record.get("token"), str):
        run_lock.remove_by_token(run_dir, record["token"])
    return body(job_json.STOPPED,
                f"The background job {record['job']} of run '{run_name}' was ended; no process of "
                f"it is left and the run's lock was removed. The results of this run are incomplete "
                f"or of an earlier solve: the marker of a run not completed was written, so no "
                f"report is made from them. Start the run again to get results." + marked)


def _signal_group(group: int, number: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, number)


def _wait_gone(group: int, seconds: float) -> list[int] | None:
    """The live processes of the group that are left after at most `seconds` ([] = none; None =
    the listing could not be read at the last look)."""
    deadline = time.monotonic() + seconds
    while True:
        left = group_members(group)
        if left == [] or time.monotonic() >= deadline:
            return left
        time.sleep(POLL_S)
