"""Name guard of the MCP door: an EXISTING project or run is accepted only by exact listing.

The listing rules are the fea door's own. Runs and study children are CALLS of the pipeline:
core.run_layout.list_runs, and core.run_layout.study_sizes of the base run. The PROJECT rule is
RESTATED here, not called (cli.py holds it and cli.py is never imported by the server): a project
is a directory directly in the projects folder that holds the file named by the pipeline's
constant core.project_files.PROJECT_CONFIG_NAME. Two copies of that one rule exist (here and
cli.list_projects); a test asks the real `fea list --json` and compares. The word must equal a
listed name exactly (never a prefix, a part or another letter case) and its real path must lie
inside the real parent folder (a link that points outside is refused).

Every refusal of a WORD is a Refusal with one sentence; a workspace that cannot be used is a
SetupFault (a Refusal the client cannot mend). A missing pipeline module (ImportError) or a
folder that cannot be listed (OSError) is NOT caught here: runner.run_command turns it into the
envelope "refused". Nothing here starts a process or changes a file. The pipeline modules are
imported inside the functions (importing this module prints nothing and loads no pipeline module).
"""
import os
from pathlib import Path


class Refusal(Exception):
    """The word is not an existing name the door may act on; str() is the reason."""


class SetupFault(Refusal):
    """The server's own set-up stops the request (the workspace, the pipeline modules): no change
    of the request mends it. `fault` is the class name that goes to the envelope's data.reason."""

    def __init__(self, reason: str, fault: str = "SetupFault"):
        super().__init__(reason)
        self.fault = fault


def _inside(parent: Path, child: Path) -> bool:
    """Whether the real path of child lies strictly inside the real path of parent."""
    real_parent = os.path.realpath(parent)
    real_child = os.path.realpath(child)
    try:
        return real_child != real_parent and os.path.commonpath([real_parent, real_child]) == real_parent
    except ValueError:      # different drives
        return False


def _plain_word(word, what: str) -> None:
    if type(word) is not str:
        raise Refusal(f"the {what} must be a text, not {type(word).__name__}")
    if word == "":
        raise Refusal(f"the {what} is empty")
    if word.startswith("-"):
        raise Refusal(f"the {what} {word!r} starts with '-'")
    if "\x00" in word or "\\" in word:
        raise Refusal(f"the {what} {word!r} holds a character that no listed name has")


def workspace_folder(environ) -> Path:
    """The workspace folder of this environment mapping (the one the child will get), checked: an
    absolute path whose projects folder exists. Otherwise a SetupFault."""
    try:
        from core import workspace
    except ImportError as error:
        raise SetupFault(f"the pipeline's workspace module cannot be imported ({error})",
                         type(error).__name__) from None
    try:
        folder = workspace.workspace_dir(environ)
    except workspace.WorkspaceError as error:
        raise SetupFault(str(error), type(error).__name__) from None
    if not workspace.projects_dir(environ).is_dir():
        raise SetupFault(f"the workspace {folder} has no projects folder")
    return folder


def projects_folder(environ) -> Path:
    from core import workspace
    workspace_folder(environ)
    return workspace.projects_dir(environ)


def listed_projects(projects: Path) -> list:
    """The project names the fea door lists: directories that hold the project configuration."""
    from core import project_files
    return sorted(d.name for d in Path(projects).iterdir()
                  if d.is_dir() and d.joinpath(project_files.PROJECT_CONFIG_NAME).is_file())


def project_folder(word, environ) -> Path:
    """The folder of the existing project `word`, or a Refusal."""
    _plain_word(word, "project name")
    projects = projects_folder(environ)
    if "/" in word or os.sep in word or word in (".", ".."):
        raise Refusal(f"the project name {word!r} is a path, not a name")
    if word not in listed_projects(projects):
        raise Refusal(f"{word!r} is not a project of {projects} (the exact, full name is needed)")
    folder = projects / word
    if not _inside(projects, folder):
        raise Refusal(f"the project {word!r} is a link to a folder outside {projects}")
    return folder


def run_folder(project_dir, word) -> Path:
    """The folder of the existing run `word` ("<run>" or "<run>/<study child>") of the project
    folder project_dir (as returned by project_folder), or a Refusal."""
    from core import run_layout
    _plain_word(word, "run name")
    project_dir = Path(project_dir)
    base, slash, child = word.partition("/")
    if base not in run_layout.list_runs(project_dir):
        raise Refusal(f"{base!r} is not a run of {project_dir.name} (the exact, full name is needed)")
    base_folder = run_layout.run_root(project_dir, base)
    if not _inside(project_dir, base_folder):
        raise Refusal(f"the run {base!r} is a link to a folder outside the project")
    if not slash:
        return base_folder
    if child not in run_layout.study_sizes(base_folder):
        raise Refusal(f"{word!r} is not a study child of run {base!r} of {project_dir.name}")
    folder = run_layout.run_root(project_dir, word)
    if not _inside(base_folder, folder):
        raise Refusal(f"the study child {word!r} is a link to a folder outside the run")
    return folder
