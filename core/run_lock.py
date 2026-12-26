"""One writer per run folder (GM.4.2.a): the lock of a run.

A run folder has ONE writer at a time. The lock is the file core.run_layout.lock_file(run folder),
in the folder core.run_layout.job_dir(run folder). It is created with O_CREAT | O_EXCL, so of two
processes that arrive together exactly one creates it. Its record (one JSON object) says who holds
it: `what` (run, mesh, report, picture, study, check, job), `pid`, `identity` (the start time of that process, read as
solving/lifeline.py reads it), `host`, `token` (a random text only the holder knows) and `at`
(local time). The record stores no project name, run name or path, so a rename leaves nothing stale.

The lock belongs to a PROCESS and is taken once, by the outermost door of that process (take, or
`with held(...)`). A door that finds the lock held by its OWN process goes on: it neither refuses,
replaces nor removes it. A door removes the lock at its end only if it created it and the file
still holds its token. After a door has ended normally neither the lock nor its folder is left.

A lock found by another process is
  LIVE and refused (RunLocked, nothing changed) when its holder is alive: `ps` gives the pid the
        identity of the record. The line names the holder.
  LIVE and refused, "could not be checked", when the record cannot be parsed, holds no identity,
        names another host, or the identity cannot be read now (`ps` failed or timed out). The line
        names the lock file and says to remove it by hand only when no pipeline process works on
        that run. A lock is never taken from a holder that may be alive.
  STALE only when `ps` says that no such pid exists, or gives that pid ANOTHER identity. The door
        replaces it and says so in one line on stderr. Replacing is exclusive for any number
        of doors (GM.4.2.b1): the door judges WITHOUT the guard; for a stale verdict it enters
        the GUARD (below), reads the lock file again, and removes it (os.unlink) only if it is
        byte for byte the record that was judged stale; it leaves the guard and takes the lock
        by the ordinary exclusive create, which it may lose (it is then refused like any second
        writer). Other bytes, or no file: nothing is removed and the lock is judged anew. The
        lock file is never renamed or moved, and no door removes a record it did not judge.

The GUARD (`_guard`, ONE context manager, never nested) is a KERNEL lock, not the existence of a
file: fcntl.flock, exclusive and not blocking, on the file core.run_layout.lock_guard_file(run
folder), beside the lock. The kernel gives it to one process and drops it when that process
ends or dies, so a guard is never judged, renamed or removed by a door that does not hold it;
the guard file holds no record, and a file left by a door that died blocks nobody. Every change
of the lock file that is NOT the exclusive create or the release by its live holder is made
inside the guard: the removal of a stale lock, the rewrite of the holder for a job (`_rewrite`)
and the removal by token (`remove_by_token`); the last two read the token again inside it. A
guard another process holds for longer than GUARD_WAIT_S, or a volume that gives no such lock
(flock fails with another error), refuses the door with one line that names the guard file;
a door never goes on without the guard.

The doors that DELETE, RENAME or REWRITE a run take no lock: they call refuse_if_locked (ONE
function) and are refused while a live lock of another process stands; a stale lock does not
refuse them and is left for the next writer.

The lock of a BACKGROUND JOB (GM.4.2.b, core/run_job.py) passes from `fea start-run` to the job
by its TOKEN. start-run creates the lock (what = "job-start", holder = itself), starts the job
with the token in the child's environment under the ONE name TOKEN_ENV (never an argument), and
then rewrites the holder to the job's leading process (hand_over: what = "job"; a temp file and
os.replace, by a process that knows the token; the file is read back after it). The job's run.py
calls adopt_job as its first act on the run: it finds its own token in the lock, waits until
start-run has handed the lock over (at most HAND_OVER_WAIT_S; a start-run that was killed never
does, and the job then goes on), rewrites the holder to ITSELF the same way, and removes the lock
when the run ends. The token is taken out of the environment at that first reading (job_token),
so no child of run.py gets it. Without its token in the lock the job's run.py is a writer like
any other and is refused by a live lock; NO lock file while the token is in the environment is a
fault (a PipelineError), never a free run. `_record_bytes` is the one writer of a record's text.
A job whose run.py (or study) ends BEFORE it has adopted the lock would leave it with the job's
leading process as holder: that process (cli.py) therefore calls release_unadopted as its last
act on every way out. It READS the token (it never takes it out of the environment: its child
must inherit it), waits for the hand-over as adopt_job does, and removes the lock only while it
holds the job's token AND its holder is still the leading process itself; a lock a child has
adopted is never removed by it. Left, named: a signal that ends the leading process itself (no
code of it runs): the stale path; `fea stop-run` removes by the token.

A convergence study (GM.20.2.b2) is a writer of its BASE run: tools.convergence.run_convergence_study
holds the base run's lock (what = "study"; as a background job it adopts the job's lock first,
as its first act on the run, before any refusal of its own) for the whole study, and each child
solve and mesh build takes the child's own lock inside it. delete-study and the menu's delete of
a study are refused by refuse_if_locked, read BEFORE they look for the study's manifest.

The determinism check (GM.20.2.c3, tools/check_solver_determinism.py) writes trial folders into
a run and so is a writer too: it holds the lock (what = "check") for its whole length, adopting a
job's lock first.

Not closed, named: a door that takes no lock is not stopped by one (tag with a
run: the manual names them; untag of a named tag is refused by refuse_if_locked since GM.20.2.b1). The check of refuse_if_locked and the act that follows it are two steps:
a writer that starts between them is not seen. A folder on a network or synced drive: the
exclusive create is assumed to hold there, not tested.

Replacing a STALE lock (GM.4.2.b1; the race named by the GM.4.2.a work review, C-22, is closed
by the guard): of any number of doors that arrive together at one stale lock exactly one takes
it; the lock file of a live holder is never moved away, and os.link is no longer used. Between
the removal of the stale lock and the exclusive create no holder exists, so a door that sees
"no lock" in that instant is right. Not closed, named: flock on a network or synced drive is
assumed, not tested (a system that refuses flock gives the refusal; a share that accepts flock
without excluding cannot be seen by this code).

A lock whose record could NOT be written (the write after the exclusive create failed: a full
disk) is removed by the door that created it, and that door is refused with one line that names
the lock file: no empty lock is left to refuse every later door.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import secrets
import socket
import sys
import time
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError

WHAT_RUN = "run"
WHAT_MESH = "mesh"
WHAT_REPORT = "report"
WHAT_PICTURE = "picture"         # the picture door `fea view-picture --json` (GM.20.2.c1)
WHAT_STUDY = "study"             # the lock of a BASE run while a convergence study of it runs (GM.20.2.b2)
WHAT_CHECK = "check"             # the lock of a run while the determinism check solves it (GM.20.2.c3)
WHAT_JOB_START = "job-start"     # the lock of a background job while `fea start-run` still holds it
WHAT_JOB = "job"                 # the lock of a background job, held by the job

TOKEN_ENV = "FEA_JOB_LOCK_TOKEN"
"""The ONE environment variable by which `fea start-run` hands the token of the run's lock to the
job it starts (core/run_job.py). Never an argument. job_token() takes it out of the environment."""

HAND_OVER_WAIT_S = 10.0
"""PROVISIONAL: how long the job's run.py waits for `fea start-run` to hand the lock over (the
holder rewritten to the job's leader) before it rewrites the holder to itself. It orders the two
rewrites; a start-run that was killed in between never hands over. No measured basis."""

JOB_LOCK_MISSING_LINE = ("This run was started as a background job and its lock file {path} is not "
                         "there: the lock was removed or taken by another process. Nothing was "
                         "changed and the run was not started. Start the job again with "
                         "`fea start-run`.")

RECORD_KEYS = ("what", "pid", "identity", "host", "token", "at")

READ_WAIT_S = 0.5
"""PROVISIONAL: how long a door reads again a lock record that does not parse before it takes it as
unparsable. The holder writes the record in one write straight after the exclusive create; this
wait covers the instant between the two. No measured basis."""

READ_STEP_S = 0.02
"""PROVISIONAL: the pause between two such readings."""

GUARD_WAIT_S = 2.0
"""PROVISIONAL: how long a door waits for the guard (`_guard`) while another process holds it. A
door holds the guard for one read, one compare and one unlink or rename. No measured basis."""

GUARD_OPEN_TRIES = 3
"""PROVISIONAL: how often the open of the guard file is made before a failure of it refuses the
door, while the job folder is there. No measured basis for the number."""

LOCKED_LINE = ("Run '{run}' is in use: {what} (process {pid} on {host}, since {at}) is writing into "
               "it and holds its lock ({path}). Nothing was changed. Wait until that process has "
               "ended, then try again.")
UNCHECKED_LINE = ("Run '{run}' may be in use: its lock file {path} could not be checked ({why}). "
                  "Nothing was changed. Remove that file by hand only when no pipeline process "
                  "works on this run.")
REPLACED_LINE = ("The lock of run '{run}' was left by a process that no longer exists ({what}, "
                 "process {pid}); it was replaced.")
GUARD_BUSY_LINE = ("Run '{run}' may be in use: its lock could not be checked, because another "
                   "process held the guard file {path} beside it for longer than {wait:g} s. "
                   "Nothing was changed. Give the command again.")
GUARD_REFUSED_LINE = ("Run '{run}' cannot be guarded: the system gave no file lock (flock) on the "
                      "guard file {path} beside the run's lock ({why}). Nothing was changed but that empty file. The "
                      "run folder may lie on a volume without file locks; work on a local disk.")


class RunLocked(PipelineError):
    """A door was refused because another process holds, or may hold, the run's lock. `holder` is
    the lock record as read (None when it could not be parsed); `checked` is False for a lock that
    could not be checked."""

    def __init__(self, message: str, holder: dict | None = None, checked: bool = True):
        super().__init__(message)
        self.holder = holder
        self.checked = checked


class Hold:
    """What take() returns: the lock file, this process's token and whether THIS call created the
    lock (False when the process held it already: the inner door then removes nothing)."""

    def __init__(self, path: Path, token: str, created: bool):
        self.path, self.token, self.created = Path(path), token, created


_HELD: dict[str, str] = {}
"""The locks this process holds: lock file path -> token. A door of the same process that finds
its path here, with the same pid and token in the file, goes on (the lock is taken once)."""

_OWN_IDENTITY: list = []
"""The own identity, read ONCE per process and kept (one `ps` per process, not one per door)."""


def own_identity() -> str | None:
    """The identity of this process as solving.lifeline.read_identity gives it, read once and kept
    (C-9: one `ps` per process, not one per door); None when it could not be read (the record then
    holds no identity, and another process takes the lock as LIVE and not checkable: the safe
    side). A reading that failed is not kept: the next door reads again."""
    if _OWN_IDENTITY:
        return _OWN_IDENTITY[0]
    if sys.platform == "win32":
        # WINDOWS-UNTESTED [W-GM42A-1]: the identity of a process is read with `ps` (solving/lifeline.py, W-075), which win32 does not have; there no identity is stored, so every lock of another process counts as "could not be checked": a second writer is refused, and a lock left by a killed process is never judged stale and must be removed by hand, as its refusal line says | RISK: MEDIUM | VERIFY: on Windows two `fea mesh` on one run: the second is refused; after the first was killed, the next door is refused with the "could not be checked" line that names the lock file
        return None
    try:
        from solving import lifeline
        state, text = lifeline.read_identity(os.getpid())
    except Exception:  # noqa: BLE001 - no identity is the safe side, never a failed door
        return None
    if state == "alive" and isinstance(text, str) and text:
        _OWN_IDENTITY.append(text)
        return text
    return None


_JOB_TOKEN: list = []
"""The token `fea start-run` put into this process's environment (None when there was none),
taken out of the environment at the first reading and kept here."""


def job_token() -> str | None:
    """The token of the background job this process IS (the job's run.py), or None. The variable
    is REMOVED from os.environ at the first call, so no process started later inherits it."""
    if not _JOB_TOKEN:
        _JOB_TOKEN.append(os.environ.pop(TOKEN_ENV, None) or None)
    return _JOB_TOKEN[0]


def is_job_process() -> bool:
    """Whether this process was started as a background job (a token stood in its environment)."""
    return job_token() is not None


class _NoJobFolder(Exception):
    """`_guard` found no job folder: there is no lock file either, and nothing was created."""


@contextlib.contextmanager
def _guard(run_dir):
    """The GUARD of a run's lock (GM.4.2.b1, MEND C-1): `with _guard(run folder):` holds the
    kernel lock fcntl.flock (exclusive) on the guard file for the body. NEVER nested. The file is
    opened with O_CREAT | O_RDWR (never O_EXCL); a flock another process holds is asked for again
    every READ_STEP_S for at most GUARD_WAIT_S, then RunLocked (GUARD_BUSY_LINE); any other
    OSError of flock is RunLocked (GUARD_REFUSED_LINE) at once, with no fallback. Holding the
    flock it makes sure that the file it locked is still the file at that path (a door that
    left the guard meanwhile has removed its file); otherwise it opens again. At its end it
    removes the guard file FIRST and closes the descriptor after it; it removes no folder (an
    empty job folder is left when a holder ended in the instant another door held the guard;
    the next door that takes the lock removes it). No job folder: _NoJobFolder, nothing created
    (there is then no lock file either). An open that fails with another OSError: no job
    folder when the folder is not there then, else the open is made again, GUARD_OPEN_TRIES
    times in all, before the refusal (MEASURED on macOS, APFS: an open with O_CREAT in a folder
    that another process removes in that instant fails with EINVAL in place of ENOENT)."""
    if sys.platform == "win32":
        # WINDOWS-UNTESTED [W-GM42B1-1]: win32 has no fcntl.flock; the guard does nothing there. No lock is judged stale on win32 (W-GM42A-1) and `fea start-run` is refused there, so no door reaches a change of the lock file that needs the guard | RISK: LOW | VERIFY: on Windows a lock left by a killed `fea mesh` is refused with the "could not be checked" line and is never removed by a door; `fea start-run` answers error and creates nothing
        yield
        return
    import fcntl
    run_dir = Path(run_dir)
    path = run_layout.lock_guard_file(run_dir)
    deadline = time.monotonic() + GUARD_WAIT_S
    tries = 0

    def refused(line: str, **words) -> RunLocked:
        return RunLocked(line.format(run=run_layout.ref_of(run_dir), path=path, **words), checked=False)

    while True:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        except (FileNotFoundError, NotADirectoryError):
            raise _NoJobFolder() from None
        except OSError as error:
            if not path.parent.is_dir():
                raise _NoJobFolder() from None
            tries += 1
            if tries < GUARD_OPEN_TRIES:
                continue
            raise refused(GUARD_REFUSED_LINE, why=f"the file could not be opened: {error}") from error
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            if time.monotonic() >= deadline:
                raise refused(GUARD_BUSY_LINE, wait=GUARD_WAIT_S) from None
            time.sleep(READ_STEP_S)
            continue
        except OSError as error:
            os.close(descriptor)
            raise refused(GUARD_REFUSED_LINE, why=str(error)) from error
        try:
            mine, there = os.fstat(descriptor), os.stat(path)
            same = (mine.st_dev, mine.st_ino) == (there.st_dev, there.st_ino)
        except OSError:
            same = False                         # the path is gone: the file locked was removed
        if same:
            break
        os.close(descriptor)
        if time.monotonic() >= deadline:
            raise refused(GUARD_BUSY_LINE, wait=GUARD_WAIT_S)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)                      # FIRST: the next door then opens a new file
        os.close(descriptor)


def _rewrite(run_dir: Path, path: Path, what: str, pid: int, identity: str | None, token: str) -> None:
    """Rewrite the holder of a lock whose token this process knows: a temp file written outside
    the guard; INSIDE the guard the lock is read again, and only if it holds this token is
    os.replace made (MEND C-2); then the file is read back. A PipelineError when the lock does
    not hold this token (another door removed or replaced it; nothing is changed then), or does
    not hold this token and this holder afterwards: never taken as a free run. A guard that
    could not be had: the RunLocked of `_guard`, nothing changed."""
    changed = PipelineError(f"The lock file {path} did not keep the record written for the background "
                            f"job (another process changed it). The run was not started.")
    temp = run_layout.job_record_temp_file(run_dir, f"lock.{os.getpid()}.{token}")
    try:
        temp.write_bytes(_record_bytes(what, pid, identity, token))
        with _guard(run_dir):
            now = None
            with contextlib.suppress(OSError):
                now = _parse(path.read_bytes())
            if now is None or now["token"] != token:
                raise changed
            os.replace(temp, path)
    except _NoJobFolder:
        raise changed from None
    finally:
        with contextlib.suppress(OSError):
            temp.unlink()                        # left only when the replace was not made
    back = None
    with contextlib.suppress(OSError):
        back = _parse(path.read_bytes())
    if back is None or back["token"] != token or back["pid"] != int(pid):
        raise changed


def hand_over(hold: "Hold", run_dir, pid: int, identity: str | None) -> None:
    """`fea start-run` hands the lock it created to the job's leading process (MEND C-4): the
    holder is rewritten to (pid, identity), what = "job". After it this process no longer holds
    the lock and release(hold) removes nothing. When the job's run.py has made itself the holder
    already (it does so only after HAND_OVER_WAIT_S), the record is left as it is."""
    run_dir = Path(run_dir)
    _HELD.pop(str(hold.path), None)
    hold.created = False
    record = None
    with contextlib.suppress(OSError):
        record = _parse(hold.path.read_bytes())
    if record is None or record["token"] != hold.token:
        raise PipelineError(f"The lock file {hold.path} no longer holds the lock this command took "
                            f"for the background job (another process changed it).")
    if record["pid"] != os.getpid():
        return                                   # the job holds it under its own pid already
    _rewrite(run_dir, hold.path, WHAT_JOB, pid, identity, hold.token)


def adopt_job(run_dir) -> "Hold | None":
    """The first act of the job's run.py on its run (MEND C-4). None: this process is no
    background job, or the lock does not hold its token (it is then a writer like any other, and
    the ordinary take judges the lock). Otherwise the lock is this process's own: the holder is
    rewritten to this process (pid, identity) and the Hold returned removes the lock at release.
    NO lock file while the token stood in the environment is a PipelineError."""
    token = job_token()
    if token is None or token in _HELD.values():
        return None
    run_dir = Path(run_dir)
    path = run_layout.lock_file(run_dir)
    deadline = time.monotonic() + HAND_OVER_WAIT_S
    while True:
        data, record = _read(path)
        if data is None:
            raise PipelineError(JOB_LOCK_MISSING_LINE.format(path=path))
        if record is None or record["token"] != token:
            return None
        if record.get("what") != WHAT_JOB_START or time.monotonic() >= deadline:
            break                                # handed over, or start-run never will
        time.sleep(READ_STEP_S)
    _rewrite(run_dir, path, WHAT_JOB, os.getpid(), own_identity(), token)
    _HELD[str(path)] = token
    return Hold(path, token, True)


def release_unadopted(run_dir) -> bool:
    """The last act of a job's LEADING process (cli.py) on every way out (GM.20.2.b2, round 2):
    remove the job's lock when no child ever adopted it. True: it was removed. The token is READ
    from the environment and stays there (job_token is never called here: it would take the token
    from the child). No token (the terminal door), no lock file, or a lock that does not hold
    this token: False, nothing read further and nothing changed. While the record still reads
    "job-start" the start door has not handed the lock over: wait as adopt_job does (at most
    HAND_OVER_WAIT_S), or the start door's hand_over would find its lock gone. Then, INSIDE the
    guard, the lock is read again and removed only if it holds this token AND its holder is this
    process (the pid of the record); a lock whose holder is another process (a child that adopted
    it and was killed; a start door that never handed over) is left as it is. Never raises."""
    token = os.environ.get(TOKEN_ENV) or None
    if token is None:
        return False
    try:
        path = run_layout.lock_file(run_dir)
        deadline = time.monotonic() + HAND_OVER_WAIT_S
        while True:
            data, record = _read(path)
            if data is None or record is None or record["token"] != token:
                return False
            if record.get("what") != WHAT_JOB_START or time.monotonic() >= deadline:
                break                            # handed over, or the start door never will
            time.sleep(READ_STEP_S)
        with _guard(run_dir):
            record = _parse(path.read_bytes())
            if record is not None and record["token"] == token and record["pid"] == os.getpid():
                path.unlink()
                return True
    except (OSError, _NoJobFolder, RunLocked):
        pass
    return False


def remove_by_token(run_dir, token: str) -> bool:
    """Remove the lock of a run only if it holds this token (`fea stop-run`, after no process of
    the job is left). True: it was removed. The read, the compare of the token and the unlink
    are made INSIDE the guard (MEND C-2). No job folder, or no guard (held by another process
    for GUARD_WAIT_S, or refused by the system): False, nothing created or removed."""
    path = run_layout.lock_file(run_dir)
    try:
        with _guard(run_dir):
            record = _parse(path.read_bytes())
            if record is not None and record["token"] == token:
                path.unlink()
                return True
    except (OSError, _NoJobFolder, RunLocked):
        pass
    return False


def record_of(run_dir) -> dict | None:
    """The record of the run's lock as it stands now, or None when there is no lock file or it
    holds no record. Read only (core/run_job.py proves a job's process group with it)."""
    try:
        return _parse(run_layout.lock_file(run_dir).read_bytes())
    except OSError:
        return None


def remove_if_stale(run_dir) -> tuple[str, dict | None]:
    """The lock of a run folder whose holder is gone is removed (`fea stop-run` on a study job,
    for the children of that study; GM.20.2.b2). ("none", None): no lock file. ("removed",
    record): `_judge` said "stale" and the file, read again INSIDE the guard, was byte for byte
    the record judged (the removal of `_replace_stale`). ("kept", record): the holder is live,
    or the lock could not be checked ("unchecked" is left like a live one), or it changed while
    it was judged, or the guard could not be had. A lock of this process is kept. Never raises."""
    run_dir = Path(run_dir)
    path = run_layout.lock_file(run_dir)
    try:
        data, record = _read(path)
        if data is None:
            return "none", None
        if _is_own(path, record):
            return "kept", record
        verdict, _why = _judge(record)
        if verdict != "stale":
            return "kept", record
        _replace_stale(run_dir, path, data)
    except (OSError, RunLocked):
        return "kept", None
    if os.path.lexists(path):
        return "kept", record
    return "removed", record


def _record_bytes(what: str, pid: int, identity: str | None, token: str) -> bytes:
    """The text of a lock record: the ONE writer of it (the seam of GM.4.2.b)."""
    record = {"what": what, "pid": int(pid), "identity": identity, "host": socket.gethostname(),
              "token": token, "at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    return (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")


def _parse(data: bytes) -> dict | None:
    """The record of a lock file's bytes, or None when it is no record."""
    try:
        record = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(record, dict) or type(record.get("pid")) is not int or record["pid"] <= 0:
        return None
    if not isinstance(record.get("token"), str) or not record["token"]:
        return None
    return record


def _read(path: Path) -> tuple[bytes | None, dict | None]:
    """(the bytes of the lock file, its record). (None, None): no lock file. A file that does not
    parse is read again for READ_WAIT_S (its holder may be between create and write); after that
    it is (bytes, None)."""
    deadline = time.monotonic() + READ_WAIT_S
    while True:
        try:
            data = path.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            return None, None
        record = _parse(data)
        if record is not None or time.monotonic() >= deadline:
            return data, record
        time.sleep(READ_STEP_S)


def _judge(record: dict | None) -> tuple[str, str]:
    """("live" | "unchecked" | "stale", why) for the record of ANOTHER process's lock (MEND C-3)."""
    if record is None:
        return "unchecked", "its record cannot be read as a lock record"
    if record.get("host") != socket.gethostname():
        return "unchecked", f"it was written on another machine ({record.get('host')!r})"
    identity = record.get("identity")
    if not isinstance(identity, str) or not identity:
        return "unchecked", "its record holds no identity of the holding process"
    if sys.platform == "win32":
        return "unchecked", "the identity of a process cannot be read on this system"
    try:
        from solving import lifeline
        state, now = lifeline.read_identity(record["pid"])
    except Exception:  # noqa: BLE001 - not readable is LIVE, never stale
        state, now = "unreadable", None
    if state == "gone":
        return "stale", "no such process"
    if state == "alive" and isinstance(now, str) and now:
        return ("live", "") if now == identity else ("stale", "that pid now belongs to another process")
    return "unchecked", f"the identity of process {record['pid']} could not be read"


def _is_own(path: Path, record: dict | None) -> bool:
    # By the TOKEN, not by the path text: one run folder can be named by two path texts.
    return (record is not None and record["pid"] == os.getpid()
            and record["token"] in _HELD.values())


def _refusal(run_dir: Path, path: Path, record: dict | None, verdict: str, why: str) -> RunLocked:
    run = run_layout.ref_of(run_dir)
    if verdict == "live":
        return RunLocked(LOCKED_LINE.format(
            run=run, what=record.get("what"), pid=record["pid"], host=record.get("host"),
            at=record.get("at"), path=path), holder=record)
    return RunLocked(UNCHECKED_LINE.format(run=run, path=path, why=why), holder=record, checked=False)


def _create(path: Path, data: bytes) -> bool:
    """The ordinary exclusive create of the lock with its record. False: the lock exists (lost).
    A record that cannot be written whole: the file this call created is removed again and the
    door is refused with a PipelineError that names the lock file (work review C-23: an empty
    lock would refuse every later door until a hand removal)."""
    for _ in range(50):
        try:
            path.parent.mkdir(exist_ok=True)
            # WINDOWS-UNTESTED [W-GM42A-2]: O_CREAT | O_EXCL is assumed to be an atomic "create only if absent" on NTFS as on POSIX local file systems | RISK: LOW | VERIFY: on Windows start two `fea mesh` on one run at the same instant, 20 times: exactly one builds each time and the other is refused
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        except FileNotFoundError:
            continue        # the folder was removed by a door that ended between mkdir and open
        except OSError as error:
            raise PipelineError(
                f"The lock file {path} could not be created ({error}). Nothing was changed. "
                f"Make the run folder writable, then try again.") from error
        fault = None
        try:
            written = os.write(descriptor, data)
            if written != len(data):
                fault = OSError(f"only {written} of {len(data)} bytes were written")
        except OSError as error:
            fault = error
        finally:
            os.close(descriptor)
        if fault is not None:
            # This call created the file (O_EXCL), so it is this door's own and holds no record
            # another door could trust: remove it before the refusal.
            with contextlib.suppress(OSError):
                os.unlink(path)
            with contextlib.suppress(OSError):
                os.rmdir(path.parent)            # only an empty folder goes
            raise PipelineError(
                f"The record of the lock file {path} could not be written ({fault}); the lock "
                f"file was removed again. Nothing else was changed. Free space on the disk or "
                f"make the run folder writable, then try again.") from fault
        return True
    raise PipelineError(f"The lock file {path} could not be created: its folder keeps disappearing.")


def _replace_stale(run_dir: Path, path: Path, judged: bytes) -> None:
    """Take a lock judged stale out of the way (GM.4.2.b1, MEND C-1): INSIDE the guard the lock
    file is read again and removed with os.unlink only if it is byte for byte the record that
    was judged stale. Other bytes, no file or no job folder: nothing is removed; the caller goes
    back to the exclusive create and judges the lock anew. Never a rename, never os.link.
    Raises the RunLocked of `_guard` when the guard could not be had (nothing changed)."""
    try:
        with _guard(run_dir):
            try:
                now = path.read_bytes()
            except OSError:
                return                           # no file (another door removed it), or not readable
            if now == judged:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(path)
    except _NoJobFolder:
        return                                   # no folder, so no lock: go to the create


def take(run_dir, what: str, err=None) -> Hold:
    """Take the lock of a run for this process, or raise RunLocked with nothing changed. A lock
    this process holds already is left as it is (Hold.created False). A stale lock is replaced,
    with one line on stderr."""
    run_dir = Path(run_dir)
    path = run_layout.lock_file(run_dir)
    token = secrets.token_hex(16)
    mine = _record_bytes(what, os.getpid(), own_identity(), token)
    replaced = None
    for _ in range(3):
        if _create(path, mine):
            _HELD[str(path)] = token
            if replaced is not None:             # said only by the door that then holds the lock
                print(REPLACED_LINE.format(run=run_layout.ref_of(run_dir), what=replaced.get("what"),
                                           pid=replaced["pid"]),
                      file=err if err is not None else sys.stderr)
            return Hold(path, token, True)
        data, record = _read(path)
        if data is None:
            continue                             # it ended between the create and the read
        if _is_own(path, record):
            return Hold(path, record["token"], False)
        verdict, why = _judge(record)
        if verdict != "stale":
            raise _refusal(run_dir, path, record, verdict, why)
        _replace_stale(run_dir, path, data)
        replaced = record
    data, record = _read(path)
    verdict, why = _judge(record) if data is not None else ("unchecked", "")
    raise _refusal(run_dir, path, record, "live" if verdict == "live" else "unchecked",
                   why or "it changed while it was checked")


def release(hold: Hold) -> None:
    """Remove the lock, only if this call created it and the file still holds its token; then the
    folder, when nothing else is in it. Never raises: the end of a door is never masked."""
    if not hold.created:
        return
    _HELD.pop(str(hold.path), None)
    try:
        record = _parse(hold.path.read_bytes())
        if record is not None and record["token"] == hold.token:
            hold.path.unlink()
    except OSError:
        pass
    with contextlib.suppress(OSError):
        os.rmdir(hold.path.parent)               # only an empty folder goes


@contextlib.contextmanager
def held(run_dir, what: str):
    """`with held(run folder, what):` the lock is taken before the body and released after it, on
    every way the body ends. Inside a hold of the same process it changes nothing."""
    hold = take(run_dir, what)
    try:
        yield hold
    finally:
        release(hold)


def refuse_if_locked(run_dir) -> None:
    """The ONE refusal of the doors that delete, rename or rewrite a run (delete-run, rename-run,
    edit-run, the guided edit, the menu's Delete a run; through refuse_if_project_locked the
    doors of a whole project): RunLocked while a lock of ANOTHER process that is live, or cannot
    be checked, stands on the run or on one of its convergence-study children. Read only: nothing
    is created, replaced or removed; a stale lock does not refuse and is left where it is."""
    run_dir = Path(run_dir)
    folders = [run_dir]
    with contextlib.suppress(OSError):
        folders += [run_layout.study_dir(run_dir) / size for size in run_layout.study_sizes(run_dir)]
    for folder in folders:
        path = run_layout.lock_file(folder)
        data, record = _read(path)
        if data is None or _is_own(path, record):
            continue
        verdict, why = _judge(record)
        if verdict != "stale":
            raise _refusal(folder, path, record, verdict, why)


def refuse_if_project_locked(project_dir) -> None:
    """refuse_if_locked for every folder under the project's runs folder (delete-project,
    rename-project and the menu's Delete this project)."""
    for folder in run_layout.run_folders(project_dir):
        if folder.is_dir() and not folder.is_symlink():
            refuse_if_locked(folder)
