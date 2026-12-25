"""
Rename one run of a project (`fea rename-run`, the run screen's "Rename run").

What a rename changes (G-H.1.3.a, stored-name table):
  - the run folder itself (runs/<old> -> runs/<new>);
  - the solver/log/report file NAMES inside the run and inside each convergence-study child, because
    their names carry the run name (core.run_layout: job name <project>_<stem>, pipeline_<stem>.log,
    report_<stem>.html, report_data_<stem>.json, render_<stem>[_<field>].png);
  - the base run name and the child names in studies/convergence/convergence_study.json.
Nothing else is touched: file CONTENTS of solver output, logs and written reports are history and
are never rewritten (a moved file keeps its bytes). A convergence-study child cannot be renamed on
its own (its name derives from its base run). Nothing is guessed: any conflict stops the rename
before the first move (RenameRefused); a failure half way undoes the moves already done.
"""

import json
import os
from pathlib import Path

from core import names, run_layout, run_lock
from core.logging_setup import PipelineError
from core.project_files import PROJECT_CONFIG_NAME


REFUSED = "refused"                  # nothing was changed
LOCKED = "locked"                    # a live lock stands (or could not be checked): nothing was changed
FAILED = "failed"                    # the rename broke off after it had begun; `undone` says how it stands
UNKNOWN_PROJECT = "unknown_project"  # nothing was changed


class RenameRefused(PipelineError):
    """The rename was refused or failed; the message is one plain line.

    status  one of REFUSED, LOCKED, FAILED, UNKNOWN_PROJECT. Every word but FAILED says that nothing
            was changed. A caller reads THIS word, never the message text.
    undone  None unless status is FAILED. True: every change made before the fault was taken back,
            the old names stand. False: taking back failed too; files can stand under the old AND
            the new name, and the message says to check by hand."""

    def __init__(self, message: str, status: str = REFUSED, undone: bool | None = None):
        super().__init__(message)
        self.status = status
        self.undone = undone


def _moves_of_folder(old_project: str, new_project: str, folder: Path, old_ref: str,
                     new_ref: str) -> list[tuple[Path, Path]]:
    """(source, target) for every file of one run folder (a run or a study child) whose name carries
    the run name. Every name is built or matched through core.run_layout. A job-name file matches only
    when the old job name is followed by '.' or '_solver.log', so a run 'r' never takes the files of a
    run 'r_tet'."""
    moves: list[tuple[Path, Path]] = []
    raw = run_layout.raw_dir(folder)
    old_job = run_layout.jobname(old_project, old_ref)
    new_job = run_layout.jobname(new_project, new_ref)
    if raw.is_dir() and old_job != new_job:
        solver_log = run_layout.solver_log_file(run_layout.results_dir(folder), old_job).name
        # raw itself and every nested subfolder (e.g. raw/_determinism_trial_0), files only
        for here, dirs, files in os.walk(raw):
            dirs.sort()
            for fname in sorted(files):
                if fname.startswith(old_job + ".") or fname == solver_log:
                    moves.append((Path(here) / fname, Path(here) / (new_job + fname[len(old_job):])))
    if old_ref == new_ref:      # a project rename: only the job-name files carry the project name
        return moves
    for old_path, new_path in (
            (run_layout.pipeline_log_file(folder, old_ref), run_layout.pipeline_log_file(folder, new_ref)),
            (run_layout.report_file(folder, old_ref), run_layout.report_file(folder, new_ref)),
            (run_layout.report_data_file(folder, old_ref), run_layout.report_data_file(folder, new_ref)),
            (run_layout.render_whole_file(folder, old_ref), run_layout.render_whole_file(folder, new_ref))):
        if old_path.is_file():
            moves.append((old_path, new_path))
    # renders: one per field; the field is the part between the old stem and ".png"
    marker = "\x00"
    pattern = run_layout.render_file(folder, marker, old_ref)
    head, tail = pattern.name.split(marker)
    if pattern.parent.is_dir():
        for entry in sorted(pattern.parent.iterdir()):
            if entry.name.startswith(head) and entry.name.endswith(tail) \
                    and len(entry.name) > len(head) + len(tail):
                field = entry.name[len(head):len(entry.name) - len(tail)]
                moves.append((entry, run_layout.render_file(folder, field, new_ref)))
    return moves


def _check_targets(moves: list[tuple[Path, Path]]) -> None:
    targets = [dst for _, dst in moves]
    for src, dst in moves:
        if os.path.lexists(dst) and not (dst.exists() and src.exists() and os.path.samefile(src, dst)):
            raise RenameRefused(f"'{dst}' already exists next to '{src.name}' (a file under the old "
                                f"and one under the new name); nothing was renamed.")
    if len(set(targets)) != len(targets):
        raise RenameRefused("two files would get the same new name; nothing was renamed.")


def plan_run_rename(project_dir, old: str, new: str) -> tuple[list[tuple[Path, Path]], Path | None]:
    """Every file move a rename of run `old` to `new` needs (base run and children), and the study
    manifest path when there is one. Raises RenameRefused for any problem; moves nothing."""
    project_dir = Path(project_dir)
    moves: list[tuple[Path, Path]] = []
    pairs = [(old, new)]
    run_folder = run_layout.run_root(project_dir, old)
    for size in run_layout.study_sizes(run_folder):
        pairs.append((f"{old}/{size}", f"{new}/{size}"))
    for old_ref, new_ref in pairs:
        moves += _moves_of_folder(project_dir.name, project_dir.name, run_layout.run_root(project_dir, old_ref), old_ref, new_ref)
    _check_targets(moves)
    manifest = run_layout.study_manifest_file(run_folder)
    return moves, (manifest if manifest.is_file() else None)


def check_new_name(project_dir, old: str, new: str) -> None:
    project_dir = Path(project_dir)
    if "/" in old or "\\" in old:
        raise RenameRefused(f"'{old}' is a convergence-study child; rename its base run "
                            f"'{old.split('/')[0]}' instead (the child's name derives from it).")
    if old not in run_layout.list_runs(project_dir):
        raise RenameRefused(f"No run is named exactly '{old}' in '{project_dir.name}'. Runs: "
                            f"{', '.join(run_layout.list_runs(project_dir)) or 'none'}.")
    if new == old:
        raise RenameRefused(f"The new name is the same as the old one ('{old}'); nothing to do.")
    if run_layout.is_old_layout(run_layout.run_root(project_dir, old)):
        raise RenameRefused(f"Run '{old}' has the old folder layout; it is not renamed.")
    from tagging import run_record
    existing = [n for n in run_record.taken_run_names(project_dir)
                if not (n == old and new.lower() == old.lower())]   # case-only rename: own name is free
    reason = names.check_directory_name(new, existing)
    if reason:
        raise RenameRefused(f"'{new}' is not a valid run name: {reason}.")
    runs = run_layout.runs_dir(project_dir)
    if (runs / new).exists() and new.lower() != old.lower():
        raise RenameRefused(f"A folder named '{new}' already exists in the runs folder.")
    if (runs / old).is_symlink():
        raise RenameRefused(f"The run folder of '{old}' is a symbolic link; it is not renamed.")
    try:                                         # one writer per run (GM.4.2.a): never under a writer
        run_lock.refuse_if_locked(runs / old)
    except run_lock.RunLocked as locked:
        raise RenameRefused(str(locked), status=LOCKED) from None


def _renamed_manifest(manifest: Path, old: str, new: str) -> dict:
    """The data of the study manifest with the base run_name and the child names set to `new`;
    every other value is kept. RenameRefused (nothing was changed) when the manifest names another
    run. Reads only."""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RenameRefused(f"The study manifest {manifest} cannot be read ({error}); "
                            f"nothing was renamed.") from None
    if type(data) is not dict or data.get("run_name") != old:
        raise RenameRefused(f"The study manifest {manifest} names run "
                            f"{data.get('run_name') if type(data) is dict else None!r}, not '{old}' "
                            f"(a study folder copied from another run?); nothing was renamed. Put "
                            f"`run_name` right in that file or remove the study (fea delete-study), "
                            f"then rename again.")
    data["run_name"] = new
    sizes = data.get("sizes", [])
    if type(sizes) is not list or any(type(entry) is not dict for entry in sizes):
        raise RenameRefused(f"The study manifest {manifest} holds `sizes` that is no list of objects; "
                            f"nothing was renamed.")
    for entry in sizes:
        name = entry.get("run_name", "")
        if type(name) is not str or not name.startswith(old + "/"):
            raise RenameRefused(f"The study manifest names '{name}', not '{old}/<size>mm'; "
                                f"nothing was renamed.")
        entry["run_name"] = new + name[len(old):]
    return data


def _rewrite_manifest(manifest: Path, old: str, new: str) -> None:
    """Base run_name and child names in the study manifest; every other byte of the data is kept
    (same json.dumps form the writer uses, tools/convergence.py). The data and its checks are
    _renamed_manifest's: one copy of the rule."""
    data = _renamed_manifest(manifest, old, new)
    tmp = manifest.with_name(manifest.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest)


def rename_run(project_dir, old: str, new: str) -> list[tuple[Path, Path]]:
    """Rename run `old` to `new` in the project. Returns the file moves made. Raises RenameRefused."""
    project_dir = Path(project_dir)
    check_new_name(project_dir, old, new)
    moves, manifest = plan_run_rename(project_dir, old, new)
    if manifest is not None:
        # judge the manifest before any move (a bad one, or one that names another run, is a plain
        # refusal with nothing changed; GM.20.2.a: it used to be found after the moves)
        _renamed_manifest(manifest, old, new)
        original = manifest.read_bytes()
    done: list[tuple[Path, Path]] = []
    manifest_changed = False
    runs = run_layout.runs_dir(project_dir)
    try:
        for src, dst in moves:
            os.rename(src, dst)
            done.append((src, dst))
        if manifest is not None:
            _rewrite_manifest(manifest, old, new)
            manifest_changed = True
        os.rename(runs / old, runs / new)
    except (OSError, RenameRefused, ValueError) as error:
        try:
            if manifest_changed:
                manifest.write_bytes(original)
            for src, dst in reversed(done):
                os.rename(dst, src)
        except OSError as undo_error:
            raise RenameRefused(
                f"Rename of '{old}' failed ({error}). UNDO FAILED ({undo_error}): files of the run can "
                f"stand under the old and under the new name; check the run folder by hand.",
                status=FAILED, undone=False) from None
        raise RenameRefused(f"Rename of '{old}' failed ({error}); changes were undone.",
                            status=FAILED, undone=True) from None
    return done



def _undo(done: list[tuple[Path, Path]]) -> str:
    """Take the moves back, last first. "" when all were taken back, else one sentence."""
    try:
        for src, dst in reversed(done):
            os.rename(dst, src)
    except OSError as undo_error:
        return f" UNDO FAILED ({undo_error}); check the project by hand."
    return ""


def rename_project(projects_root, old: str, new: str) -> list[tuple[Path, Path]]:
    """Rename project `old` to `new` under projects_root: the solver files of every run and study child
    (their job name starts with the project name), PROJECT_NAME in project_config.py, then the project
    folder. Pipeline logs, reports and renders carry no project name and are not touched. Raises
    RenameRefused; a failure half way undoes the moves."""
    from tagging import fingerprint

    root = Path(projects_root)
    project_dir = root / old
    existing = [p.name for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    if "/" in old or "\\" in old or not (project_dir / PROJECT_CONFIG_NAME).is_file():
        raise RenameRefused(f"No project is named exactly '{old}'.", status=UNKNOWN_PROJECT)
    if new == old:
        raise RenameRefused(f"The new name is the same as the old one ('{old}'); nothing to do.")
    if new != fingerprint.normalise_name(new).lower():
        raise RenameRefused(f"'{new}' is not a valid project name: use lower-case letters, digits and "
                            f"underscores only (for example '{fingerprint.normalise_name(new).lower()}').")
    reason = names.check_directory_name(
        new, [n for n in existing if not (n == old and new.lower() == old.lower())])
    if reason:
        raise RenameRefused(f"'{new}' is not a valid project name: {reason}.")
    if project_dir.is_symlink():
        raise RenameRefused(f"The folder of '{old}' is a symbolic link; it is not renamed.")
    try:                                         # one writer per run (GM.4.2.a): no run of it is being written
        run_lock.refuse_if_project_locked(project_dir)
    except run_lock.RunLocked as locked:
        raise RenameRefused(str(locked), status=LOCKED) from None
    config = project_dir / PROJECT_CONFIG_NAME
    text = config.read_text(encoding="utf-8")
    line = f'PROJECT_NAME = "{old}"\n'
    if text.count(line) != 1:
        raise RenameRefused(f"project_config.py of '{old}' does not hold exactly one line {line.strip()}; "
                            f"nothing was renamed.")
    new_text = text.replace(line, f'PROJECT_NAME = "{new}"\n')
    head = f'"""\n{old}\n'
    if text.startswith(head):
        new_text = f'"""\n{new}\n' + new_text[len(head):]
    moves: list[tuple[Path, Path]] = []
    for run in run_layout.list_runs(project_dir):
        pairs = [run] + [f"{run}/{size}" for size in run_layout.study_sizes(run_layout.run_root(project_dir, run))]
        for ref in pairs:
            moves += _moves_of_folder(old, new, run_layout.run_root(project_dir, ref), ref, ref)
    _check_targets(moves)
    done: list[tuple[Path, Path]] = []
    config_changed = False
    try:
        for src, dst in moves:
            os.rename(src, dst)
            done.append((src, dst))
        # The flag stands BEFORE the write (GM.20.2.a round 2): a write that breaks off after it
        # has emptied the file is put back too. Putting back a file that was not changed is harmless.
        config_changed = True
        config.write_text(new_text, encoding="utf-8")
        os.rename(project_dir, root / new)
    except OSError as error:
        problems = ""
        if config_changed:
            try:
                config.write_text(text, encoding="utf-8")
            except OSError as undo_error:
                problems = f" UNDO of project_config.py FAILED ({undo_error})."
        problems += _undo(done)
        if problems:
            raise RenameRefused(
                f"Rename of project '{old}' failed ({error}).{problems} Files of the project can stand "
                f"under the old and under the new name.", status=FAILED, undone=False) from None
        raise RenameRefused(f"Rename of project '{old}' failed ({error}); changes were undone.",
                            status=FAILED, undone=True) from None
    return done
