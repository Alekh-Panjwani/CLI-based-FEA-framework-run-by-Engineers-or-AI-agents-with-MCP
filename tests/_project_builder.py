"""Test helper: builds throw-away projects from STEP files and declarative specs.

Every project is created in a temporary folder at test time, through the
pipeline's own public routes: tagging/pick.py (the coordinate-table route) writes
the tag manifest, core/project_files.ensure_project_files makes the project
skeleton and project_config.py, and tagging/setup_run.render_config writes run
configurations. NOTHING here reads the tracked project folders. The on-disk layout of
a project (folder names, where the tags live) is known only to this module, so a
later change of layout changes this one file instead of every test.
"""

import contextlib
import io
import shutil
import tempfile
from pathlib import Path

from core import project_files
from tagging import fingerprint, pick
from tagging import paths as tag_paths
from tagging.setup_run import render_config
from tests.fixtures import specs

REPO = Path(__file__).resolve().parent.parent
STEP_DIR = Path(__file__).resolve().parent / "fixtures" / "step"

FIXED = specs.BEAM_FIXED
LOAD = specs.BEAM_LOAD

# Tags are recorded once per process per case, by the real tagging route, then
# copied into each project that needs them.
_tag_cache_dir = tempfile.TemporaryDirectory(prefix="fea_test_tags_")
_tag_cache: dict[str, Path] = {}


def step_file(key: str = "beam") -> Path:
    """The fixture STEP file for a key of specs.STEP_FILES."""
    return STEP_DIR / specs.STEP_FILES[key]


def _skeleton(project: Path, step_key: str | None) -> Path:
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    project_files.ensure_project_files(project)
    if step_key is not None:
        shutil.copy2(step_file(step_key), project / "geometry" / step_file(step_key).name)
    return project


def _built_manifest(case_key: str) -> Path:
    """Record the tags of a case with tagging/pick.py and return the manifest file."""
    if case_key in _tag_cache:
        return _tag_cache[case_key]
    case = specs.CASES[case_key]
    work = _skeleton(Path(_tag_cache_dir.name) / case_key, case["step"])
    argv = [str(work)]
    for name, tag in case["tags"].items():
        argv += ["--tag", f"{name}={tag['entity']}"]
    with contextlib.redirect_stdout(io.StringIO()):
        code = pick.main(argv)
    if code != 0:
        raise RuntimeError(f"tagging.pick returned {code} for case {case_key}")
    manifest_file = tag_paths.manifest_path(work)
    manifest = fingerprint.load_manifest(manifest_file)
    for name, tag in case["tags"].items():
        got = fingerprint.entry_centroid(manifest["tags"][name])
        if any(abs(a - b) > 1e-6 for a, b in zip(got, tag["centroid"])):
            raise AssertionError(
                f"fixture {case_key}: tag {name} (entity {tag['entity']}) has centroid "
                f"{list(got)}, the spec says {tag['centroid']}")
    _tag_cache[case_key] = manifest_file
    return manifest_file


def install_tags(project: Path, case_key: str = "beam") -> Path:
    """Put the tags of a case into a project. Returns the manifest file written."""
    project = Path(project)
    target = tag_paths.manifest_path(project)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_built_manifest(case_key), target)
    return target


def make_project(root: Path, name: str = "beamcopy", case_key: str = "beam") -> Path:
    """A project with the case's STEP file, its tags, project_config.py and an empty runs/."""
    project = _skeleton(Path(root) / name, specs.CASES[case_key]["step"])
    install_tags(project, case_key)
    return project


def bare_project(root: Path, name: str = "proj", step_key: str | None = None,
                 case_key: str | None = None) -> Path:
    """A project skeleton; with step_key a STEP file, with case_key also its tags."""
    project = _skeleton(Path(root) / name, step_key)
    if case_key is not None:
        install_tags(project, case_key)
    return project


def geometry_and_tags_only(root: Path, name: str = "bare", case_key: str = "beam") -> Path:
    """The case's STEP file and tags and nothing else: no project_config.py, no runs/."""
    project = Path(root) / name
    (project / "geometry").mkdir(parents=True)
    shutil.copy2(step_file(specs.CASES[case_key]["step"]),
                 project / "geometry" / step_file(specs.CASES[case_key]["step"]).name)
    install_tags(project, case_key)
    return project


def run_dir_of(project: Path, run: str) -> Path:
    return Path(project) / "runs" / run


def write_run(project: Path, run: str, material="ss304", constraints=None, loads=None,
              analysis=None, symmetry_plane=None, validation_source=None) -> Path:
    text = render_config(
        material=material, constraints=constraints or FIXED, loads=loads or LOAD,
        project=Path(project).name, run_name=run, symmetry_plane=symmetry_plane,
        analysis=analysis, validation_source=validation_source)
    run_dir = run_dir_of(project, run)
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.py").write_text(text, encoding="utf-8")
    return run_dir


def run_config_text(key: str) -> str:
    """A hand-edited run configuration text of tests/fixtures/specs.py: "large_deflection" or "linear_beam"."""
    return {"large_deflection": specs.LARGE_DEFLECTION_RUN_TEXT,
            "linear_beam": specs.LINEAR_BEAM_RUN_TEXT}[key]


def write_run_text(project: Path, run: str, text: str) -> Path:
    """Write a run folder holding exactly this run_config.py text."""
    run_dir = run_dir_of(project, run)
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.py").write_text(text, encoding="utf-8")
    return run_dir
