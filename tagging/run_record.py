"""The record every run carries, and the rules that depend on it.

A small file, setup/run_meta.json, is written when a run is created. It decides which run
is "the previous run" (the default source of tags for the next new run) and what a
run's tags were copied from. Folder modification times and run names are never used
for either: order comes only from the creation sequence number stored here.

The record is metadata. It is NOT an input of the mesh (meshing/mesh_state.py does not
hash it), so replicating a manifest gives an identical manifest_hash.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from core import run_layout
from core.fs_safety import remove_tree
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

RECORD_VERSION = 1

KIND_NORMAL = "normal"
KIND_CONVERGENCE_CHILD = "convergence_child"
KIND_COPY = "copy"
TAGS_NEW = "new"

KNOWN_KINDS = (KIND_NORMAL, KIND_COPY, KIND_CONVERGENCE_CHILD)
"""Every kind a run record can carry: the one place that lists them. A record of any other kind
is invalid."""

# Kinds that can be "the previous run". Convergence children never qualify.
_PREVIOUS_KINDS = (KIND_NORMAL, KIND_COPY)


def _read(run_dir: Path) -> tuple[dict | None, str | None]:
    """(record, None) for a valid record; (None, None) when the run has no record file;
    (None, reason) when the file cannot be read or is not a valid record. A boolean is not a
    sequence number, although Python counts it as an int; the kind must be one of KNOWN_KINDS."""
    path = run_layout.record_file(run_dir)
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"Unreadable run record {path}: {exc}"
    sequence = data.get("sequence") if isinstance(data, dict) else None
    if not isinstance(sequence, int) or isinstance(sequence, bool):
        return None, f"Run record {path} has no creation sequence"
    kind = data.get("kind")
    if not isinstance(kind, str):
        return None, f"Run record {path} has no valid kind"
    if kind not in KNOWN_KINDS:
        return None, f"Run record {path} has an unknown kind {kind!r}"
    return data, None


def read_record(run_dir: Path) -> dict | None:
    """The run's record, or None when it has none or it cannot be read."""
    record, problem = _read(run_dir)
    if problem is not None:
        log.warning("%s", problem)
    return record


def _records(runs_dir: Path) -> list[tuple[Path, dict]]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    found = []
    for run_dir in runs_dir.iterdir():
        if run_dir.is_dir():
            record = read_record(run_dir)
            if record is not None:
                found.append((run_dir, record))
    return found


def next_sequence(runs_dir: Path) -> int:
    """One more than the highest creation sequence of any run (so equal clock readings never tie)."""
    return max((record["sequence"] for _, record in _records(runs_dir)), default=0) + 1


def write_record(run_dir: Path, kind: str, tags_source: str, parent: str | None = None,
                 runs_dir: Path | None = None) -> dict:
    """Write the record of a run that is being created in <project>/runs/<run>. runs_dir is the
    folder whose runs set the sequence number; it is the run folder's parent unless the run is
    built elsewhere first (the headless creation builds it in a staging folder)."""
    run_dir = Path(run_dir)
    record = {
        "record_version": RECORD_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sequence": next_sequence(Path(runs_dir) if runs_dir is not None
                                  else run_layout.runs_dir(run_layout.project_dir_of(run_dir))),
        "kind": kind,
        "parent": parent,
        "tags_source": tags_source,
    }
    run_layout.ensure_parent(run_layout.record_file(run_dir)).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def previous_run(project_dir: Path, warn=None) -> str | None:
    """The run with the highest creation sequence among normal or copied runs that have BOTH
    a record and a tag manifest; None when there is no such run (the first run of a project).

    warn: an optional function that is called with one line of text for each run skipped
    because its record is unreadable or invalid (a run with no record at all is not an error
    and is not reported), so a changed default tag source is never silent."""
    if warn is not None:
        for run_dir in run_layout.run_folders(project_dir):
            if run_dir.is_dir() and _read(run_dir)[1] is not None:
                warn(f"Note: run '{run_dir.name}' has an unreadable or invalid run record and is not "
                     f"offered as a tag source.")
    candidates = [
        (record["sequence"], run_dir.name)
        for run_dir, record in _records(run_layout.runs_dir(project_dir))
        if record.get("kind") in _PREVIOUS_KINDS and run_layout.manifest_exists(run_dir)
    ]
    return max(candidates)[1] if candidates else None


def replicate_manifest(source_run_dir: Path, target_run_dir: Path) -> Path:
    """Copy a run's manifest into another run, byte for byte."""
    source = run_layout.require_manifest(source_run_dir)
    target = run_layout.manifest_file(target_run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def run_has_results(run_dir: Path) -> bool:
    """The ONE rule of the mark "solved" (G-H.14.2.b1): the run holds a solver result file
    (results/raw/*.frd) AND the marker of a run not completed does not stand
    (run_layout.solve_failed_file). So: a solve that completed; not one that failed, was ended, was
    refused before its solve, or is still running. No file is opened; a partial result file with
    no marker still counts. The menus, `fea list`, `fea status`, delete-run and the tag-edit
    refusal all ask here."""
    results = run_layout.results_dir(run_dir)
    return any(run_layout.frd_files(results)) and not run_layout.solve_failed_file(results).is_file()


def run_has_report(run_dir: Path, ref: str | None = None) -> bool:
    """The ONE rule of the mark "report": the run's saved HTML report is a file AND the marker of a
    run not completed does not stand (see run_has_results)."""
    run_dir = Path(run_dir)
    return (run_layout.report_file(run_dir, ref).is_file()
            and not run_layout.solve_failed_file(run_layout.results_dir(run_dir)).is_file())


RUN_NOT_COMPLETED_PREFIX = "RUN NOT COMPLETED:"
"""The first words of the marker's first line as a run start writes it (run.py)."""

NOT_SHOWN_LINE = ("Nothing of this run is shown or converted until a solve completes. If the run is "
                  "still solving, wait for it; otherwise run the analysis again.")
"""The ONE fixed line every door prints after the marker's own text."""


def not_completed_text(results_folder) -> str | None:
    """None when the marker of a run not completed (run_layout.solve_failed_file) does not stand.
    Else the marker's own text (stripped; a marker that cannot be read or is empty gives its path
    in its place) and NOT_SHOWN_LINE, as the doors print it (`fea view`, `fea open-report`, the
    menu's View results)."""
    marker = run_layout.solve_failed_file(results_folder)
    if not marker.is_file():
        return None
    try:
        text = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        text = ""
    return (text or f"The marker of a run not completed stands: {marker}") + "\n" + NOT_SHOWN_LINE


def not_completed_first_line(results_folder) -> str | None:
    """The first line of not_completed_text, or None when the marker does not stand."""
    text = not_completed_text(results_folder)
    return None if text is None else text.splitlines()[0]


def refuse_tag_edit_if_results(run_dir: Path) -> None:
    """Tags of a run that has solve results are never changed: the results would then
    describe tags that no longer exist."""
    if run_has_results(run_dir):
        raise PipelineError(
            f"This run has results. Create a new run to change its tags.\n"
            f"({Path(run_dir).name!r} was solved with the tags it has now; changing them "
            f"would leave results that no longer match.)"
        )


def complete_runs(project_dir: Path) -> list[str]:
    """The names of the runs that exist as complete runs (they have a run_config.py), sorted."""
    return run_layout.list_runs(project_dir)


HEADLESS_ROUTE = ('fea setup <project> <run> --config FILE.json, with the "tags" setting of the '
                  'configuration (see tagging/setup_config.py)')


def require_run_name(project_dir: Path, run_name: str | None, how: str = "--run NAME") -> str:
    """The run name a command that acts on a run's tags was given. There is no default: without
    a name this raises PipelineError saying how to give one (`how`) and listing the runs of the
    project."""
    project_dir = Path(project_dir)
    if run_name:
        return run_name
    available = complete_runs(project_dir)
    if available:
        raise PipelineError(
            f"Name the run (tags live inside each run): {how}.\n"
            f"Runs of {project_dir.name}: {', '.join(available)}.")
    raise PipelineError(
        f"{project_dir.name} has no runs yet, and tags live inside each run. Create the first "
        f"run with the menu (Set up a new run) or headlessly with {HEADLESS_ROUTE}.")


def target_run_dir(project_dir: Path, run_name: str | None, how: str = "--run NAME") -> Path:
    """The run folder a tag command acts on. The run must be named (see require_run_name) and
    must exist as a complete run (it has a run_config.py): a command that edits tags never
    creates a run, so no folder that nothing can finish is left behind. Raises PipelineError."""
    project_dir = Path(project_dir)
    run_name = require_run_name(project_dir, run_name, how)
    run_dir = run_layout.require_existing_run(
        project_dir, run_name,
        f"A tag command never creates a run. Create a run headlessly with {HEADLESS_ROUTE}; in a terminal "
        f"use the menu (Set up a new run).")
    run_layout.require_current_layout(run_dir)
    return run_dir


def is_leftover_run_folder(run_dir: Path) -> bool:
    """True for the remains of an unfinished new-run setup: a real folder (never a symbolic
    link) that holds nothing, or only the real setup folder (named "setup"; with or without files in it).
    A folder with a run_config.py, a run_meta.json, a results folder or any other entry is not
    one."""
    run_dir = Path(run_dir)
    try:
        if run_dir.is_symlink() or not run_dir.is_dir():
            return False
        if run_layout.record_file(run_dir).exists():
            return False                      # a run record means a real run
        return all(entry.name == run_layout.setup_folder_name() and entry.is_dir()
                   and not entry.is_symlink() for entry in run_dir.iterdir())
    except OSError:
        return False


def taken_run_names(project_dir: Path) -> list[str]:
    """The names of the folders under runs/ a new run may not use: every folder that is not a
    leftover (a leftover is removed when its name is used, see remove_leftover_run_folder)."""
    return [d.name for d in run_layout.run_folders(project_dir)
            if d.is_dir() and not is_leftover_run_folder(d)]


def remove_leftover_run_folder(project_dir: Path, run_name: str, say=print) -> bool:
    """Remove runs/<run_name> when it is a leftover (is_leftover_run_folder), saying so in one
    line; True when it was removed. Anything else, including a symbolic link, is left alone and
    False is returned. The removal goes through core.fs_safety.remove_tree with the runs folder
    as the only place it may delete in. Call it immediately before the run folder is created."""
    run_dir = run_layout.run_root(project_dir, run_name)
    if not is_leftover_run_folder(run_dir):
        return False
    remove_tree(run_dir, allowed_root=run_layout.runs_dir(project_dir))
    say(f"  Removed the leftover folder runs/{run_dir.name}: it held only a setup folder or "
        f"nothing, the remains of an unfinished setup, so the name can be used.")
    return True
