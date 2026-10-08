"""Where a project keeps its tags.

The one place that builds the tag folder and the tag manifest path. Every reader and
writer of the manifest goes through these functions, so a change of where tags live is a
change here and nowhere else. Both take the PROJECT folder.
"""

from pathlib import Path

TAG_FOLDER_NAME = "tagging"
MANIFEST_NAME = "tag_manifest.json"


def tag_dir(project_dir: Path) -> Path:
    """The folder that holds a project's tags (and the scratch files of the tagging steps)."""
    return Path(project_dir) / TAG_FOLDER_NAME


def manifest_path(project_dir: Path) -> Path:
    """The tag manifest of a project (the file may not exist yet)."""
    return tag_dir(project_dir) / MANIFEST_NAME


def manifest_exists(project_dir: Path) -> bool:
    """True when the project has a tag manifest file."""
    return manifest_path(project_dir).is_file()
