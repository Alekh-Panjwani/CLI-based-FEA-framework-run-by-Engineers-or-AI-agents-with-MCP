"""Where the user's projects live: the workspace, kept outside the code folder.

The code folder (fea_pipeline/) holds code and the operator manual only. Projects and their runs are
user data, so they live in a separate workspace folder:

    FEA_WORKSPACE set      ->  $FEA_WORKSPACE/projects/
    FEA_WORKSPACE unset    ->  <folder that holds fea_pipeline>/fea_workspace/projects/

An empty value counts as unset. A relative value is refused with a WorkspaceError: it would point to a
different folder depending on where a command is started, which is a silent wrong result. The folder
is not created here; `fea new` creates it with the first project.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

ENV_VAR = "FEA_WORKSPACE"
CODE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = CODE_ROOT.parent / "fea_workspace"
PROJECTS_FOLDER_NAME = "projects"


class WorkspaceError(RuntimeError):
    """FEA_WORKSPACE holds a value that cannot be used."""


def workspace_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The workspace folder: FEA_WORKSPACE when set (absolute paths only), else the default."""
    env = os.environ if environ is None else environ
    raw = env.get(ENV_VAR, "")
    if not raw.strip():
        return DEFAULT_WORKSPACE
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise WorkspaceError(
            f"{ENV_VAR} must be an absolute path; it is set to '{raw}'. "
            f"Set it to a full path, or unset it to use {DEFAULT_WORKSPACE}."
        )
    return path


def projects_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The folder that holds one sub-folder per project."""
    return workspace_dir(environ) / PROJECTS_FOLDER_NAME
