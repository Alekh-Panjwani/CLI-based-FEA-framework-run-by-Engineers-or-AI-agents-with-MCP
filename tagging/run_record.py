"""The record every run carries, and the rules that depend on it.

A small file, run_meta.json, is written when a run is created. It decides which run
is "the previous run" (the default source of tags for the next new run) and what a
run's tags were copied from. Folder modification times and run names are never used
for either: order comes only from the creation sequence number stored here.

The record is metadata. It is NOT an input of the mesh (meshing/mesh_state.py does not
hash it), so replicating a manifest gives an identical manifest_hash.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from core.logging_setup import PipelineError, get_logger
from tagging import paths as tag_paths

log = get_logger(__name__)

RECORD_NAME = "run_meta.json"
RECORD_VERSION = 1

KIND_NORMAL = "normal"
KIND_CONVERGENCE_CHILD = "convergence_child"
KIND_COPY = "copy"
TAGS_NEW = "new"

# Kinds that can be "the previous run". Convergence children never qualify.
_PREVIOUS_KINDS = (KIND_NORMAL, KIND_COPY)


def record_path(run_dir: Path) -> Path:
    return Path(run_dir) / RECORD_NAME


def read_record(run_dir: Path) -> dict | None:
    """The run's record, or None when it has none or it cannot be read."""
    path = record_path(run_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Unreadable run record %s: %s", path, exc)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("sequence"), int):
        log.warning("Run record %s has no creation sequence", path)
        return None
    return data


def _records(runs_dir: Path) -> list[tuple[Path, dict]]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    found = []
    for run_dir in runs_dir.iterdir():
        if run_dir.is_dir():
            record = read_record(run_dir)
            if record is not None:
                found.append((run_dir, record))
    return found


def next_sequence(runs_dir: Path) -> int:
    """One more than the highest creation sequence of any run (so equal clock readings never tie)."""
    return max((record["sequence"] for _, record in _records(runs_dir)), default=0) + 1


def write_record(run_dir: Path, kind: str, tags_source: str, parent: str | None = None) -> dict:
    """Write the record of a run that is being created in <project>/runs/<run>."""
    run_dir = Path(run_dir)
    record = {
        "record_version": RECORD_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sequence": next_sequence(run_dir.parent),
        "kind": kind,
        "parent": parent,
        "tags_source": tags_source,
    }
    record_path(run_dir).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def previous_run(project_dir: Path) -> str | None:
    """The run with the highest creation sequence among normal or copied runs that have BOTH
    a record and a tag manifest; None when there is no such run (the first run of a project)."""
    candidates = [
        (record["sequence"], run_dir.name)
        for run_dir, record in _records(Path(project_dir) / "runs")
        if record.get("kind") in _PREVIOUS_KINDS and tag_paths.manifest_exists(run_dir)
    ]
    return max(candidates)[1] if candidates else None


def replicate_manifest(source_run_dir: Path, target_run_dir: Path) -> Path:
    """Copy a run's manifest into another run, byte for byte."""
    source = tag_paths.require_manifest(source_run_dir)
    target = tag_paths.manifest_path(target_run_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def run_has_results(run_dir: Path) -> bool:
    """True when the run holds a solver result file (results/*.frd), the same test the menu
    uses to mark a run as solved."""
    results = Path(run_dir) / "results"
    return results.is_dir() and any(results.glob("*.frd"))


def refuse_tag_edit_if_results(run_dir: Path) -> None:
    """Tags of a run that has solve results are never changed: the results would then
    describe tags that no longer exist."""
    if run_has_results(run_dir):
        raise PipelineError(
            f"This run has results. Create a new run to change its tags.\n"
            f"({Path(run_dir).name!r} was solved with the tags it has now; changing them "
            f"would leave results that no longer match.)"
        )


def target_run_dir(project_dir: Path, run_name: str | None) -> Path:
    """The run folder a tag command acts on: the named run, or the previous run when no name is
    given. Raises when neither exists. The folder itself need not exist yet."""
    project_dir = Path(project_dir)
    if run_name:
        return project_dir / "runs" / run_name
    previous = previous_run(project_dir)
    if previous is None:
        raise PipelineError(
            "Create a run first: tags live inside each run, and this project has no earlier run "
            "to default to. Name the run these tags belong to with --run NAME."
        )
    return project_dir / "runs" / previous
