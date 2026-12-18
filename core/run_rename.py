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

from core import names, run_layout
from core.logging_setup import PipelineError


class RenameRefused(PipelineError):
    """The rename was refused or failed; the message is one plain line."""


def _moves_of_folder(project_dir: Path, folder: Path, old_ref: str, new_ref: str) -> list[tuple[Path, Path]]:
    """(source, target) for every file of one run folder (a run or a study child) whose name carries
    the run name. Every name is built or matched through core.run_layout. A job-name file matches only
    when the old job name is followed by '.' or '_solver.log', so a run 'r' never takes the files of a
    run 'r_tet'."""
    moves: list[tuple[Path, Path]] = []
    raw = run_layout.raw_dir(folder)
    old_job = run_layout.jobname(project_dir, old_ref)
    new_job = run_layout.jobname(project_dir, new_ref)
    if raw.is_dir():
        solver_log = run_layout.solver_log_file(run_layout.results_dir(folder), old_job).name
        for entry in sorted(raw.iterdir()):
            if entry.name.startswith(old_job + ".") or entry.name == solver_log:
                moves.append((entry, raw / (new_job + entry.name[len(old_job):])))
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
        moves += _moves_of_folder(project_dir, run_layout.run_root(project_dir, old_ref), old_ref, new_ref)
    targets = [dst for _, dst in moves]
    for src, dst in moves:
        if os.path.lexists(dst) and not (dst.exists() and src.exists() and os.path.samefile(src, dst)):
            raise RenameRefused(f"'{dst}' already exists next to '{src.name}' (a file under the old "
                                f"and one under the new run name); nothing was renamed.")
    if len(set(targets)) != len(targets):
        raise RenameRefused("two files would get the same new name; nothing was renamed.")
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


def _rewrite_manifest(manifest: Path, old: str, new: str) -> None:
    """Base run_name and child names in the study manifest; every other byte of the data is kept
    (same json.dumps form the writer uses, tools/convergence.py)."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("run_name") != old:
        raise RenameRefused(f"The study manifest names run {data.get('run_name')!r}, not '{old}'; "
                            f"nothing was renamed.")
    data["run_name"] = new
    for entry in data.get("sizes", []):
        name = entry.get("run_name", "")
        if not name.startswith(old + "/"):
            raise RenameRefused(f"The study manifest names '{name}', not '{old}/<size>mm'; "
                                f"nothing was renamed.")
        entry["run_name"] = new + name[len(old):]
    tmp = manifest.with_name(manifest.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest)


def rename_run(project_dir, old: str, new: str) -> list[tuple[Path, Path]]:
    """Rename run `old` to `new` in the project. Returns the file moves made. Raises RenameRefused."""
    project_dir = Path(project_dir)
    check_new_name(project_dir, old, new)
    moves, manifest = plan_run_rename(project_dir, old, new)
    if manifest is not None:
        # validate the manifest before any move (a bad one refuses with nothing changed)
        original = manifest.read_bytes()
        json.loads(original.decode("utf-8"))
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
        problems = []
        try:
            if manifest_changed:
                manifest.write_bytes(original)
            for src, dst in reversed(done):
                os.rename(dst, src)
        except OSError as undo_error:
            problems.append(f" UNDO FAILED ({undo_error}); check the run folder by hand.")
        raise RenameRefused(f"Rename of '{old}' failed ({error}); changes were undone."
                            + "".join(problems)) from None
    return done

