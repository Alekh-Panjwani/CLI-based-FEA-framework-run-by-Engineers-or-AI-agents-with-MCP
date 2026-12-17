"""
Per-run mesh-state tracking for the standalone Meshing menu.

WHY THIS IS A SEPARATE FILE FROM mesh_state.py
-----------------------------------------------
meshing/mesh_state.py answers a different question: "is the mesh ON DISK
still valid, given the run's current inputs?" (a derived, internal
staleness fingerprint, mesh.mesh_inputs.json, written automatically
beside mesh.msh). This module answers a different one: "what did the
user EXPLICITLY choose to build for this run, and did they build it
yet?" - the mesher type and element size as a deliberate, persistent,
user-facing choice, tracked per run regardless of whether the mesh file
happens to be stale.

The distinction matters once hex meshing is wired in (Part 3): a run
could have a stale-but-present tet mesh, or no mesh at all, or a hex
mesh - mesh_state.py's staleness check does not know about "mesher
type" as a concept at all, and was never meant to.

STORAGE FORMAT
--------------
A plain, git-trackable JSON file inside the run's own directory,
runs/<run_name>/mesh/mesh_state.json - matching this project's own standing
"config format is the real interface" discipline (Agentic Discipline
Check 1): readable, diffable, editable by hand if genuinely needed, no
binary or opaque format. Lives in the run's mesh/ folder with the mesh it describes,
not inside results/, since it is describing the RUN's own mesh choice, not a
generated artifact of a solve.

Not merged into run_config.py itself: run_config.py is written by the
guided setup (tagging/setup_run.py) and edited by answering its
questions again; mesh-state is written by an entirely separate menu
flow (this module + cli.py's new Meshing menu) with its own edit path,
and keeping the two files separate means neither flow needs to parse or
preserve the other's content.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core import run_layout
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

MESH_STATE_VERSION = 1

MESHER_TET = "tet"
"""meshing/mesh_config.py's Delaunay tet-generation path (unchanged by
Part 3a's hex addition)."""

MESHER_HEX = "hex"
"""meshing/hex_mesher.py's guided transfinite+recombine hex path (Part 3a),
scoped to rectangular sweeps. Its element_size field (see save_state) is not
meaningful for hex - hex-specific division counts/target size live in the
opaque stats dict instead, which this module does not need to know the
shape of."""

VALID_MESHER_TYPES = (MESHER_TET, MESHER_HEX)


def load_state(run_dir: Path) -> dict[str, Any] | None:
    """
    Read a run's mesh-state record, or None if it has never been built.

    Returns:
        The state dict, or None if no mesh_state.json exists yet (a run
        that has not been meshed through this menu at all - shown as
        NOT BUILT).
    """
    path = run_layout.mesh_state_file(run_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Mesh state file {path} is not valid JSON: {exc}") from exc

    if payload.get("state_version") != MESH_STATE_VERSION:
        raise PipelineError(
            f"Mesh state file {path} has version {payload.get('state_version')}; "
            f"this pipeline reads version {MESH_STATE_VERSION}."
        )
    return payload


def save_state(
    run_dir: Path,
    mesher_type: str,
    element_size: float,
    stats: dict[str, Any],
    stop: dict[str, str] | None = None,
) -> None:
    """
    Persist a run's mesh-state record after a successful build.

    `stop` (G2.19.2.a) is the record of a mesh that was built and then REJECTED by a
    sizing check ({"reason", "message"}); it is written in the SAME file write as the
    build state, so no crash can leave a rejected mesh with a clean state. A normal
    build passes None and so clears any earlier stop.

    Args:
        run_dir: The run's own directory (runs/<project>/<run_name>).
        mesher_type: One of VALID_MESHER_TYPES.
        element_size: The element size actually used for this build. For
            hex, where three different per-direction sizes may apply,
            this is a representative average (their mean actual edge
            length / division count) - the exact per-direction values
            live in `stats` instead; nothing downstream reads this field
            for a hex-built mesh yet (Part 3b's job).
        stats: The dict returned by meshing.mesher.build_mesh() (or
            meshing.hex_mesher.build_hex_mesh() for hex) - carries
            whatever element-count/type detail that mesher reports, so a
            mesher type can carry its own stats shape without this module
            needing to know its structure.
    """
    if mesher_type not in VALID_MESHER_TYPES:
        raise PipelineError(
            f"'{mesher_type}' is not a valid mesher type. Valid: {VALID_MESHER_TYPES}"
        )

    payload = {
        "state_version": MESH_STATE_VERSION,
        "built": True,
        "mesher_type": mesher_type,
        "element_size": float(element_size),
        "stats": stats,
    }
    if stop is not None:
        payload["stop"] = _checked_stop(stop)
    path = run_layout.ensure_parent(run_layout.mesh_state_file(run_dir))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote mesh state to %s", path)


STOP_PENDING = "sizing_unfinished"
"""Reason of the record a sizing build is saved with BEFORE its checks have run
(G2.19.2.a). It is replaced by the real stop reason, or removed, when the checks end;
a kill in between leaves the mesh refused."""

STOP_REASONS_RECORDED = ("thickness", "target_unreachable", "memory_budget", "node_ceiling",
                         STOP_PENDING)

STOP_REASON_WORDS = {
    "thickness": "thickness",
    "target_unreachable": "the target node count cannot be reached",
    "memory_budget": "it needs more memory than the solver budget allows",
    "node_ceiling": "it has more nodes than the pipeline ceiling allows",
    STOP_PENDING: "its sizing checks did not finish",
}
"""Plain words of each recorded stop reason for the one-line mesh label (G2.23.2.a). The
thickness wording is the one the label always had."""


def _checked_stop(stop: dict[str, Any]) -> dict[str, Any]:
    """Validate a stop record: reason + message, and an optional `before_build: true` (the
    stop was raised before any mesh of that request was built; G2.23.2.a round 2)."""
    keys = set(stop)
    if (not {"reason", "message"} <= keys or not keys <= {"reason", "message", "before_build"}
            or stop["reason"] not in STOP_REASONS_RECORDED or not stop["message"]
            or ("before_build" in keys and stop["before_build"] is not True)):
        raise PipelineError(f"A mesh stop record needs a reason in {STOP_REASONS_RECORDED} and a "
                            f"message (and only optionally before_build true); got {stop!r}.")
    checked = {"reason": str(stop["reason"]), "message": str(stop["message"])}
    if "before_build" in keys:
        checked["before_build"] = True
    return checked


def is_stop_only(state: dict[str, Any] | None) -> bool:
    """True for a mesh_state.json that holds only a stop record (the run never had a mesh:
    a "stop" and no element_size). Every reader that needs a built mesh goes through
    load_built_state() instead of load_state()."""
    return bool(state) and "stop" in state and "element_size" not in state


def load_built_state(run_dir: Path) -> dict[str, Any] | None:
    """Like load_state, but None for a run without a built mesh (no file, or a stop-only
    file). Readers of element_size / mesher_type use this one."""
    state = load_state(run_dir)
    return None if state is None or is_stop_only(state) else state


def stop_of(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """The stop record of a loaded state, or None. A malformed record is an error, never
    ignored (hard rule 13)."""
    if not state or "stop" not in state:
        return None
    stop = state["stop"]
    if not isinstance(stop, dict):
        raise PipelineError(f"The mesh stop record is malformed: {stop!r}")
    return _checked_stop(stop)


def _rewrite_stop(run_dir: Path, stop: dict[str, Any] | None, create: bool = False) -> None:
    state = load_state(run_dir)
    if state is None and create and stop is not None:
        state = {"state_version": MESH_STATE_VERSION, "built": False}
    if state is None:
        raise PipelineError(f"Cannot record a mesh stop for {run_dir}: it has no mesh_state.json.")
    state.pop("stop", None)
    if stop is not None:
        state["stop"] = _checked_stop(stop)
    path = run_layout.ensure_parent(run_layout.mesh_state_file(run_dir))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    # WINDOWS-UNTESTED [W-054]: os.replace is an atomic overwrite on the same volume | RISK: LOW | VERIFY: a stop on Windows leaves mesh_state.json with the "stop" key and no .tmp file beside it
    os.replace(tmp, path)


def set_stop(run_dir: Path, reason: str, message: str, before_build: bool = False,
             create: bool = False) -> None:
    """Mark the mesh on disk as rejected (atomic rewrite of mesh_state.json).

    before_build: the stop was raised before the request's mesh was built (the mesh on disk,
    if any, is an older one). create: with no mesh_state.json, write a stop-only file."""
    stop = {"reason": reason, "message": message}
    if before_build:
        stop["before_build"] = True
    _rewrite_stop(run_dir, stop, create=create)


def clear_stop(run_dir: Path) -> None:
    """Remove a stop record (atomic rewrite); a no-op without one."""
    state = load_state(run_dir)
    if state is not None and "stop" in state:
        if is_stop_only(state):
            run_layout.mesh_state_file(run_dir).unlink()
        else:
            _rewrite_stop(run_dir, None)


# --------------------------------------------------------------------------- #
# The one place a run's mesh status is decided and worded
# --------------------------------------------------------------------------- #
#
# Every screen that shows or acts on "is this run's mesh built" (the run picker,
# the Mesh (Create/Edit) status line, the "View the mesh" header, the
# project-menu entries, the "Run an analysis" picker) goes through
# mesh_status() and mesh_label() below, so they cannot disagree. The stale
# decision itself stays in meshing.mesh_state.check_mesh_current(), which this
# calls and does not repeat; run.py calls the same function before a solve.

NO_STATE = "NO_STATE"          # no mesh_state.json
FILE_MISSING = "FILE_MISSING"  # state present, mesh.msh absent
STALE = "STALE"                # mesh.msh present, check_mesh_current says out of date
CANNOT_CHECK = "CANNOT_CHECK"  # the check (or reading the state) raised
CURRENT = "CURRENT"            # mesh.msh present and current
STOPPED = "STOPPED"            # mesh.msh present but REJECTED by a sizing check; run.py refuses it


@dataclass(frozen=True)
class MeshStatus:
    state: str
    reason: str = ""      # why STALE / the message for CANNOT_CHECK, else ""
    previous: str = ""    # "tet, 5 mm" / "hex, 10x4x4 divisions" / "hex"; "" if unknown or no mesh
    before_build: bool = False  # STOPPED: the stop came before the request's mesh was built


def mesh_file_exists(run_dir: Path) -> bool:
    return run_layout.mesh_file(run_dir).is_file()


def _previous(state: dict[str, Any]) -> str:
    mesher_type = state.get("mesher_type", "?")
    if mesher_type == MESHER_HEX:
        stats = state.get("stats", {})
        axial = stats.get("divisions_axial")
        cross_a = stats.get("divisions_cross_a")
        cross_b = stats.get("divisions_cross_b")
        if axial is not None and cross_a is not None and cross_b is not None:
            return f"hex, {axial}x{cross_a}x{cross_b} divisions"
        return "hex"
    return f"{mesher_type}, {state.get('element_size'):g} mm"


def mesh_status(run_dir: Path) -> MeshStatus:
    """The status of one run's mesh, decided here and nowhere else."""
    run_dir = Path(run_dir)
    try:
        state = load_state(run_dir)
    except PipelineError as exc:
        return MeshStatus(CANNOT_CHECK, str(exc))
    if state is None:
        return MeshStatus(NO_STATE)
    if is_stop_only(state):
        try:
            stop = stop_of(state)
        except PipelineError as exc:
            return MeshStatus(CANNOT_CHECK, str(exc))
        if stop is None:
            return MeshStatus(CANNOT_CHECK, "mesh_state.json holds neither a mesh nor a stop")
        return MeshStatus(STOPPED, stop["reason"], "", True)
    previous = _previous(state)
    if not mesh_file_exists(run_dir):
        return MeshStatus(FILE_MISSING, previous=previous)
    try:
        stop = stop_of(state)
    except PipelineError as exc:
        return MeshStatus(CANNOT_CHECK, str(exc), previous)
    if stop is not None:
        return MeshStatus(STOPPED, stop["reason"], previous, bool(stop.get("before_build")))

    from meshing import mesh_state

    try:
        ok, reason = mesh_state.check_mesh_current(
            run_layout.project_dir_of(run_dir), run_layout.ref_of(run_dir))
    except PipelineError as exc:
        return MeshStatus(CANNOT_CHECK, str(exc), previous)
    if not ok:
        return MeshStatus(STALE, reason, previous)
    return MeshStatus(CURRENT, previous=previous)


def mesh_label(status: MeshStatus) -> str:
    """The one-line wording of a status, the same on every screen."""
    if status.state == NO_STATE:
        return "NOT BUILT"
    if status.state == FILE_MISSING:
        return f"NOT BUILT (mesh file missing; was {status.previous})"
    if status.state == STALE:
        return f"BUILT ({status.previous}), OUT OF DATE ({status.reason})"
    if status.state == STOPPED:
        words = STOP_REASON_WORDS.get(status.reason, status.reason)
        if status.before_build and not status.previous:
            return (f"STOPPED: the last mesh request stopped before building ({words}); "
                    f"there is no mesh to solve; build a new mesh")
        if status.before_build:
            return (f"STOPPED: the last mesh request stopped before building ({words}); the "
                    f"older mesh ({status.previous}) is refused until a new build passes")
        return (f"STOPPED ({status.previous}): the mesh was rejected ({words}) "
                f"and is not solved; build a new mesh")
    if status.state == CANNOT_CHECK:
        if status.previous:
            return f"BUILT ({status.previous}), CANNOT CHECK ({status.reason})"
        return f"CANNOT CHECK ({status.reason})"
    return f"BUILT ({status.previous})"


def offers_analysis(status: MeshStatus) -> bool:
    """Whether "Run an analysis" is offered for this run. A stale,
    unreadable-check or STOPPED mesh is offered: run.py then refuses it with its
    own reason, as before."""
    return status.state in (CURRENT, STALE, CANNOT_CHECK, STOPPED)


def offers_build_not_edit(status: MeshStatus) -> bool:
    """The Mesh screen says "Build the mesh" (else "Edit and regenerate")."""
    return status.state in (NO_STATE, FILE_MISSING)


def describe(state: dict[str, Any] | None, mesh_file_present: bool = True) -> str:
    """Label for a state already loaded, without the staleness check (kept for
    callers that only have the state dict). Same wording as mesh_label()."""
    if state is None:
        return mesh_label(MeshStatus(NO_STATE))
    if is_stop_only(state):
        stop = stop_of(state)
        return mesh_label(MeshStatus(STOPPED, stop["reason"], "", True))
    previous = _previous(state)
    if not mesh_file_present:
        return mesh_label(MeshStatus(FILE_MISSING, previous=previous))
    stop = stop_of(state)
    if stop is not None:
        return mesh_label(MeshStatus(STOPPED, stop["reason"], previous,
                                     bool(stop.get("before_build"))))
    return mesh_label(MeshStatus(CURRENT, previous=previous))
