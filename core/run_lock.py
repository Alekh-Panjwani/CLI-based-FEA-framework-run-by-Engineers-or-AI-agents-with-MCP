"""One writer per run folder (GM.4.2.a): the lock of a run.

A run folder has ONE writer at a time. The lock is the file core.run_layout.lock_file(run folder),
in the folder core.run_layout.job_dir(run folder). It is created with O_CREAT | O_EXCL, so of two
processes that arrive together exactly one creates it. Its record (one JSON object) says who holds
it: `what` (run, mesh, report), `pid`, `identity` (the start time of that process, read as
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
        replaces it and says so in one line on stderr. Replacing is atomic: the lock is renamed
        to a name of the door's own, read there, and removed only if it is byte for byte the
        record that was judged stale; the door then takes the lock by the ordinary exclusive
        create, which it may lose (it is then refused like any second writer). A moved file that
        is NOT that record is put back with os.link (never over an existing file) and the door is
        refused. Never unlink-then-create, never os.replace onto a lock the door does not hold.

The doors that DELETE, RENAME or REWRITE a run take no lock: they call refuse_if_locked (ONE
function) and are refused while a live lock of another process stands; a stale lock does not
refuse them and is left for the next writer.

The seam of GM.4.2.b (not built here): the holder of a lock is told by its TOKEN, not by its pid,
so a later leaf can hand a lock on by rewriting the record (temp file and os.replace by a process
that knows the token); `_record_bytes` is the one writer of the record's text.

Not closed, named: a door that takes no lock is not stopped by one (`fea converge` and its
children take the lock per child run only; `fea check`, tag and untag with a run, delete-study:
the manual names them). The check of refuse_if_locked and the act that follows it are two steps:
a writer that starts between them is not seen. A folder on a network or synced drive: the
exclusive create is assumed to hold there, not tested.

Not closed, named (GM.4.2.a work review, ruling (a) and C-22): replacing a STALE lock is safe for
TWO doors that arrive together and is NOT closed beyond that. (1) With THREE doors at one stale
lock inside one reading of the process listing, a door can move away the fresh lock of the door
that won; it then puts that lock back with os.link, but when the third door has created a lock
meanwhile the put-back finds a file and the moved lock is removed: two doors then both believe
they hold the run. (2) While a door has moved a lock away, the lock's path is empty for an
instant: a deleting door, or an inner door of the holder itself, that looks in that instant sees
"no lock". (3) On a file system without hard links (exFAT, FAT, some network shares) os.link
always fails, so there two doors at one stale lock are enough to leave the winner with no lock
file for the whole of its work. No door of the pipeline starts writers in parallel; a person or
a script that starts three at once on a run whose last writer was killed can meet (1).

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

RECORD_KEYS = ("what", "pid", "identity", "host", "token", "at")

READ_WAIT_S = 0.5
"""PROVISIONAL: how long a door reads again a lock record that does not parse before it takes it as
unparsable. The holder writes the record in one write straight after the exclusive create; this
wait covers the instant between the two. No measured basis."""

READ_STEP_S = 0.02
"""PROVISIONAL: the pause between two such readings."""

LOCKED_LINE = ("Run '{run}' is in use: {what} (process {pid} on {host}, since {at}) is writing into "
               "it and holds its lock ({path}). Nothing was changed. Wait until that process has "
               "ended, then try again.")
UNCHECKED_LINE = ("Run '{run}' may be in use: its lock file {path} could not be checked ({why}). "
                  "Nothing was changed. Remove that file by hand only when no pipeline process "
                  "works on this run.")
REPLACED_LINE = ("The lock of run '{run}' was left by a process that no longer exists ({what}, "
                 "process {pid}); it was replaced.")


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


def _replace_stale(run_dir: Path, path: Path, judged: bytes, token: str) -> None:
    """Take a lock judged stale out of the way (rename, compare, remove). Raises RunLocked when
    the file moved was not the record judged stale; it is then put back, never over another."""
    moved = run_layout.lock_moved_file(run_dir, f"{os.getpid()}.{token}")
    try:
        os.rename(path, moved)
    except FileNotFoundError:
        return                                   # another door took it away: go to the create
    try:
        same = moved.read_bytes() == judged
    except OSError:
        same = False
    if same:
        moved.unlink(missing_ok=True)
        return
    # Not the record that was judged: a lock another door created meanwhile. Put it back.
    with contextlib.suppress(FileExistsError, OSError):
        os.link(moved, path)
    moved.unlink(missing_ok=True)
    data, record = _read(path)
    verdict, why = _judge(record) if data is not None else ("unchecked", "it changed while it was checked")
    raise _refusal(run_dir, path, record, "live" if verdict == "live" else "unchecked",
                   why or "it changed while it was checked")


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
        _replace_stale(run_dir, path, data, token)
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
