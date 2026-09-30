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


# WINDOWS-UNTESTED [W-011]: folder deletion first clears read-only flags on whatever blocked it (the file and its parent folder, inside the target only), then deletes again and names up to five still-blocked items in a PipelineError; this follows documented Windows behaviour (open or read-only files block a delete) and has only been tested with a Unix read-only-folder analogue and a simulated lock | RISK: MEDIUM | VERIFY: on Windows, delete a run and a project while a Gmsh window or result file is open and with read-only files present: read-only files are removed, a locked file stops the delete with a message naming it, the folder is still listed so the delete can be repeated after closing the program, and nothing outside the target folder is touched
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
