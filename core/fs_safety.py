"""Safe deletion of folder trees (menu deletes and tool scratch clean-up).

Deleting a folder is the only destructive operation in the pipeline. On
Windows it can fail in ways it never does on macOS: a file that another program
holds open cannot be deleted, and read-only files (and, on Unix, read-only
folders) block deletion. This module makes those failures survivable and loud:
permissions are cleared where that is the only obstacle, and anything still
blocked is named to the person instead of surfacing as a bare traceback.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path

from core.logging_setup import PipelineError

# At most this many blocked items are listed in an error message.
_MAX_LISTED = 5


def open_files_warning() -> str:
    """One line to show BEFORE a delete is confirmed."""
    return (
        "Close any Gmsh or ParaView window that shows files from this folder "
        "first: an open file can block the delete (this is common on Windows)."
    )


def _is_inside(child: Path, parent: Path) -> bool:
    """True if `child` is strictly inside `parent` (both already resolved)."""
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return child != parent


def _rmtree(target: Path, handler) -> None:
    # Python 3.12 renamed the error callback argument (onerror -> onexc); the
    # callback below works with both signatures.
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=handler)
    else:
        shutil.rmtree(target, onerror=handler)


# WINDOWS-UNTESTED [W-011]: the menu actions Delete a run and Delete this project behave on Windows as remove_tree did in the headless tests, and a real Gmsh or ParaView window holding files blocks a delete the same way a file held open by Python did (read-only files, a held-open file named in the message, repeating after release and a working directory inside the target were verified with the function itself on Windows) | RISK: MEDIUM | VERIFY: on a real Windows desktop open a run's mesh in Gmsh, choose Delete a run in fea, confirm the warning line appears before the confirmation and the delete stops naming the blocked file; close the window, repeat, and confirm the run is deleted and the project still lists correctly; repeat for Delete this project
def remove_tree(path, *, allowed_root=None, best_effort: bool = False) -> list:
    """Delete the folder `path` and everything in it.

    allowed_root: if given, `path` must be strictly INSIDE it, otherwise
        PipelineError is raised and nothing is deleted (protects against an
        empty or wrong name pointing the delete at a parent folder).
    best_effort: if True, never raise for blocked items (used for scratch
        clean-up); the blocked paths are returned instead.

    Returns the list of blocked paths (empty when everything was deleted).
    Raises PipelineError when the target is a symbolic link, is not a folder,
    lies outside allowed_root, or (unless best_effort) could not be fully deleted.
    """
    target = Path(path)
    if target.is_symlink():
        raise PipelineError(
            "Refusing to delete '" + str(target) + "': it is a symbolic link."
        )
    if not target.exists():
        if best_effort:
            return []
        raise PipelineError(
            "Cannot delete '" + str(target) + "': the folder does not exist."
        )
    if not target.is_dir():
        raise PipelineError(
            "Refusing to delete '" + str(target) + "': it is not a folder."
        )
    resolved = target.resolve()
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if not _is_inside(resolved, root):
            raise PipelineError(
                "Refusing to delete '" + str(target) + "': it is not inside '"
                + str(root) + "'."
            )

    def clear_permissions(func, failed_path, exc):
        # Pass 1: remove the obstacle if it is a permission flag. Never retried
        # here; pass 2 shows what is really still blocked.
        for candidate in (failed_path, os.path.dirname(failed_path)):
            try:
                cand = Path(candidate).resolve()
                if cand == resolved or _is_inside(cand, resolved):
                    os.chmod(candidate, stat.S_IRWXU)
            except OSError:
                pass

    blocked: list = []

    def record_blocked(func, failed_path, exc):
        error = exc[1] if isinstance(exc, tuple) else exc
        blocked.append((str(failed_path), error))

    _rmtree(target, clear_permissions)
    if target.exists():
        _rmtree(target, record_blocked)

    if not target.exists() and not blocked:
        return []
    # A folder that could not be removed only because it still holds a blocked
    # file is a consequence, not a cause: keep the innermost blocked items only.
    all_paths = [p for p, _ in blocked]
    blocked = [
        (p, e)
        for p, e in blocked
        if not any(q != p and q.startswith(p + os.sep) for q in all_paths)
    ]
    blocked_paths = [p for p, _ in blocked]
    if best_effort:
        return blocked_paths
    listing = "\n".join(
        "    " + p + "  (" + type(e).__name__ + ": " + str(e) + ")"
        for p, e in blocked[:_MAX_LISTED]
    )
    more = ""
    if len(blocked) > _MAX_LISTED:
        more = "\n    ... and " + str(len(blocked) - _MAX_LISTED) + " more"
    detail = ""
    if blocked:
        detail = (
            " " + str(len(blocked)) + " item(s) were blocked, for example:\n"
            + listing + more + "\n"
        )
    raise PipelineError(
        "Could not delete '" + str(target) + "'." + detail
        + "Close any program that has files from this folder open (Gmsh, "
        "ParaView, a text editor, a terminal inside it), then run the delete "
        "again. Some files may already have been deleted; the folder is still "
        "there, so the delete can simply be repeated."
    )

def remove_file(path, *, best_effort: bool = False) -> bool:
    """
    Delete one file, naming the file if something blocks it.

    A missing file is not an error. On Windows a file that another program
    holds open cannot be deleted; a bare unlink then raises PermissionError.

    Args:
        path: The file to delete.
        best_effort: If True, a blocked file is reported by returning False
            and nothing is raised (for files that are regenerated on demand).
            If False, a blocked file raises PipelineError naming it.

    Returns:
        True if the file is gone afterwards, False if it was blocked and
        best_effort is True.

    Raises:
        PipelineError: If the file could not be deleted and best_effort is False.
    """
    # WINDOWS-UNTESTED [W-012]: deleting a file that another program holds open succeeds, but on Windows it raises PermissionError: the two former bare unlink calls (cli.py, when a tag is removed, and tools/convergence.py, when a convergence study is deleted) now go through core.fs_safety.remove_file, which clears a read-only flag and otherwise reports a blocked file by name (untag: a note, because the stale tagging file is rebuilt on demand; study delete: a PipelineError that says to close the program and repeat): verified headless on Windows Server 2025 and 2022 (T16, run 10): with a file really held open a plain unlink fails, remove_file returns False in best-effort mode and otherwise raises a PipelineError naming the file (PermissionError WinError 32), a convergence study whose manifest is held open stops with a named error, and the file is removed once the handle is closed | RISK: LOW | VERIFY: with Gmsh open on the tagging file run fea untag on a real desktop and read the note
    target = Path(path)
    try:
        target.unlink(missing_ok=True)
        return True
    except OSError as exc:
        # The read-only flag is the one obstacle that can be cleared safely.
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            target.unlink(missing_ok=True)
            return True
        except OSError:
            pass
        if best_effort:
            return False
        raise PipelineError(
            f"Could not delete '{target}'  ({type(exc).__name__}: {exc}).\n"
            f"Close any program that has this file open (Gmsh, ParaView, a text "
            f"editor, a terminal inside its folder), then repeat the action."
        ) from exc
