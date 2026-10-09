"""Test helper: builds throw-away projects from STEP files and declarative specs.

Every project is created in a temporary folder at test time, through the
pipeline's own public routes: tagging/pick.py (the coordinate-table route, its
record_tags function) writes the tag manifest, core/project_files.ensure_project_files makes the project
skeleton and project_config.py, tagging/setup_run.render_config writes run
configurations and tagging/run_record writes the run record. NOTHING here reads the
tracked project folders. The on-disk layout of a project (folder names, where the tags
live: inside each run) is known only to this module and to tagging/paths.py, so a
later change of layout changes those files instead of every test.
"""

import contextlib
import io
import shutil
import tempfile
from pathlib import Path

from core import project_files, run_layout
from tagging import fingerprint, pick
from tagging import run_record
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
    tag_args = [f"{name}={tag['entity']}" for name, tag in case["tags"].items()]
    # pick.record_tags is what the command "tagging.pick --run R --tag ..." calls once it has
    # checked that the run exists; the scratch run "tags" here is never a real run.
    with contextlib.redirect_stdout(io.StringIO()):
        manifest_file = pick.record_tags(work, run_dir_of(work, "tags"), tag_args, [])
    manifest = fingerprint.load_manifest(manifest_file)
    for name, tag in case["tags"].items():
        got = fingerprint.entry_centroid(manifest["tags"][name])
        if any(abs(a - b) > 1e-6 for a, b in zip(got, tag["centroid"])):
            raise AssertionError(
                f"fixture {case_key}: tag {name} (entity {tag['entity']}) has centroid "
                f"{list(got)}, the spec says {tag['centroid']}")
    _tag_cache[case_key] = manifest_file
    return manifest_file


def install_tags(run_dir: Path, case_key: str = "beam") -> Path:
    """Put the tags of a case into a run folder. Returns the manifest file written."""
    target = run_layout.manifest_file(run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_built_manifest(case_key), target)
    return target


def make_project(root: Path, name: str = "beamcopy", case_key: str = "beam",
                 previous_run: str | None = None) -> Path:
    """A project with the case's STEP file, project_config.py and an empty runs/. Tags live
    inside runs: write_run() gives a run its tags, and previous_run (a run name) makes the
    project start with one tagged run, the source a new run replicates its tags from."""
    project = _skeleton(Path(root) / name, specs.CASES[case_key]["step"])
    if previous_run is not None:
        write_run(project, previous_run, tags=case_key)
    return project


def bare_project(root: Path, name: str = "proj", step_key: str | None = None) -> Path:
    """A project skeleton; with step_key a STEP file."""
    return _skeleton(Path(root) / name, step_key)


def geometry_only(root: Path, name: str = "bare", case_key: str = "beam",
                  previous_run: str | None = None) -> Path:
    """The case's STEP file and nothing else (no project_config.py, no runs/), or with
    previous_run one tagged run and still no project_config.py."""
    project = Path(root) / name
    (project / "geometry").mkdir(parents=True)
    shutil.copy2(step_file(specs.CASES[case_key]["step"]),
                 project / "geometry" / step_file(specs.CASES[case_key]["step"]).name)
    if previous_run is not None:
        write_run(project, previous_run, tags=case_key)
    return project


def run_dir_of(project: Path, run: str) -> Path:
    return run_layout.run_root(Path(project), run)


def new_run_entries(run_dir: Path) -> list[str]:
    """The names directly inside the folder of a run that was just set up (its configuration, its
    record and its tags): what a complete new run holds and nothing else."""
    files = [run_layout.config_file(run_dir), run_layout.record_file(run_dir),
             run_layout.manifest_file(run_dir)]
    return sorted({p.relative_to(run_dir).parts[0] for p in files})


def project_entries() -> list[str]:
    """The names directly inside a project folder made by "new project" (before any run)."""
    return sorted(["geometry", "project_config.py", run_layout.RUNS_FOLDER])


def write_run(project: Path, run: str, material="ss304", constraints=None, loads=None,
              analysis=None, symmetry_plane=None, validation_source=None,
              tags: str | None = "beam", kind: str = run_record.KIND_NORMAL,
              tags_source: str = run_record.TAGS_NEW, parent: str | None = None) -> Path:
    """A run with its configuration, its tags (a case key of tests/fixtures/specs.py, or None
    for a run without a manifest) and its run record."""
    text = render_config(
        material=material, constraints=constraints or FIXED, loads=loads or LOAD,
        project=Path(project).name, run_name=run, symmetry_plane=symmetry_plane,
        analysis=analysis, validation_source=validation_source)
    return write_run_text(project, run, text, tags=tags, kind=kind,
                          tags_source=tags_source, parent=parent)


def run_config_text(key: str) -> str:
    """A hand-edited run configuration text of tests/fixtures/specs.py: "large_deflection" or "linear_beam"."""
    return {"large_deflection": specs.LARGE_DEFLECTION_RUN_TEXT,
            "linear_beam": specs.LINEAR_BEAM_RUN_TEXT}[key]


def write_run_text(project: Path, run: str, text: str, tags: str | None = "beam",
                   kind: str = run_record.KIND_NORMAL, tags_source: str = run_record.TAGS_NEW,
                   parent: str | None = None) -> Path:
    """Write a run folder holding exactly this run_config.py text, its tags and its record."""
    run_dir = run_dir_of(project, run)
    run_dir.mkdir(parents=True)
    run_layout.ensure_stage_dirs(run_dir)
    if tags is not None:
        install_tags(run_dir, tags)
        run_record.write_record(run_dir, kind, tags_source=tags_source, parent=parent)
    run_layout.config_file(run_dir).write_text(text, encoding="utf-8")
    return run_dir
