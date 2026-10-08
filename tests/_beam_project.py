"""Test helper: a throw-away copy of the beam_cantilever project (geometry and
saved tag manifest only) in a temporary folder, with helpers to write a run
configuration and build a real mesh. Used by the tests that need a real Gmsh
mesh or a real solve; everything is deleted with the temporary folder, and the
real project is only read.
"""

import shutil
from pathlib import Path

from tagging.setup_run import render_config

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "projects" / "beam_cantilever"

FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]


def make_project(root: Path, name: str = "beamcopy") -> Path:
    """Copy geometry/, tagging/ and project_config.py of beam_cantilever."""
    project = Path(root) / name
    shutil.copytree(SOURCE / "geometry", project / "geometry",
                    ignore=shutil.ignore_patterns("_view_*"))
    shutil.copytree(SOURCE / "tagging", project / "tagging",
                    ignore=shutil.ignore_patterns("_*.geo"))
    shutil.copy2(SOURCE / "project_config.py", project / "project_config.py")
    (project / "runs").mkdir()
    return project


def write_run(project: Path, run: str, material="ss304", constraints=None, loads=None,
              analysis=None, symmetry_plane=None, validation_source=None) -> Path:
    text = render_config(
        material=material, constraints=constraints or FIXED, loads=loads or LOAD,
        project=project.name, run_name=run, symmetry_plane=symmetry_plane,
        analysis=analysis, validation_source=validation_source)
    run_dir = project / "runs" / run
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.py").write_text(text, encoding="utf-8")
    return run_dir
