"""Where a run keeps its tags.

The one place that builds the tag folder and the tag manifest path. Every reader and
writer of the manifest goes through these functions, so a change of where tags live is a
change here and nowhere else. They take the RUN folder (projects/<p>/runs/<r>): tags live
inside each run, not at the project level.
"""

from pathlib import Path

from core.logging_setup import PipelineError

TAG_FOLDER_NAME = "tagging"
MANIFEST_NAME = "tag_manifest.json"

NO_MANIFEST_REASON = "this run has no tag manifest (tags live inside each run)"


def tag_dir(run_dir: Path) -> Path:
    """The folder that holds a run's tags (and the scratch files of the tagging steps)."""
    return Path(run_dir) / TAG_FOLDER_NAME


def manifest_path(run_dir: Path) -> Path:
    """The tag manifest of a run (the file may not exist yet)."""
    return tag_dir(run_dir) / MANIFEST_NAME


def manifest_exists(run_dir: Path) -> bool:
    """True when the run has a tag manifest file."""
    return manifest_path(run_dir).is_file()


def require_manifest(run_dir: Path) -> Path:
    """The run's manifest path, or a clear PipelineError when the run has none.

    There is deliberately no fallback to a project-level manifest: a run made with the
    older layout (one manifest for the whole project) has no tags of its own and is
    refused here rather than read through a file that no longer belongs to it.
    """
    path = manifest_path(run_dir)
    if not path.is_file():
        raise PipelineError(
            f"The run {Path(run_dir).name!r} has no tag manifest (expected {path}).\n"
            f"Tags live inside each run. A run with the older layout (tags at the project level) or "
            f"whose tag folder was removed has none; a project-level file is never used.\n"
            f"Create a new run: its tags are replicated from an earlier run, or picked in Gmsh."
        )
    return path
