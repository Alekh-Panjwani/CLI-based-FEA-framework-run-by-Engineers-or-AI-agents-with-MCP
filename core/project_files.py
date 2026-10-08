"""
Files every project needs for the ./fea menu to list it, shared by the menu's
"Create a new project" (cli.new_project) and the headless commands (fea setup
--config, fea mesh), so a project the headless route works in is listed by
./fea list exactly like one created through the menu.

Nothing here is a physical input: the project name, the fallback element size
and the curvature setting are technical settings, with the same values the menu
writes.
"""

from __future__ import annotations

from pathlib import Path

from core import pipeline_config as cfg
from tagging import paths as tag_paths

PROJECT_CONFIG_NAME = "project_config.py"


def project_config_text(slug: str) -> str:
    """The text of project_config.py exactly as the menu's new-project step writes it."""
    return (
        f'"""\n'
        f"{slug}\n"
        f"\n"
        f"Settings shared by every run of this part. Anything that changes\n"
        f"between runs belongs in that run's own run_config.py instead.\n"
        f"\n"
        f"Units are {cfg.UNIT_SYSTEM}: lengths in mm, forces in N, stresses and\n"
        f"pressures in MPa.\n"
        f'"""\n'
        f"\n"
        f'PROJECT_NAME = "{slug}"\n'
        f"\n"
        f"DEFAULT_ELEMENT_SIZE = 5.0\n"
        f'"""Fallback element size in mm. Setting up a run suggests one from the\n'
        f'geometry and overrides this, so it rarely matters."""\n'
        f"\n"
        f"CURVATURE_ELEMENTS = 12\n"
        f'"""Elements placed around a full turn of curvature. Higher values\n'
        f'resolve fillets and holes more finely."""\n'
    )


def ensure_project_files(project_dir: Path) -> list[str]:
    """Create whatever the menu needs and the project lacks: the folders geometry/,
    tagging/ and runs/, and project_config.py. Never overwrites an existing file.

    Returns:
        The names of the things that were created (empty when nothing was missing).
    """
    project_dir = Path(project_dir)
    created: list[str] = []
    for folder in (project_dir / "geometry", tag_paths.tag_dir(project_dir), project_dir / "runs"):
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            created.append(f"{folder.name}/")
    config = project_dir / PROJECT_CONFIG_NAME
    if not config.is_file():
        config.write_text(project_config_text(project_dir.name), encoding="utf-8")
        created.append(PROJECT_CONFIG_NAME)
    return created
