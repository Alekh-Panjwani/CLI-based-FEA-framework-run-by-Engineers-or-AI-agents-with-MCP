"""
Meshing stage orchestrator.

Takes a project geometry and a run configuration, and produces a saved mesh file
with named physical groups ready for the solving stage.

Each Gmsh attempt runs in a subprocess (meshing/mesh_worker.py) because Gmsh's
high-order optimiser can abort the whole process from C++ ("Failed to reach
critical value ... ScaledJac"), which Python cannot catch. A failed attempt
walks down FALLBACK_LADDER, loudly; whatever succeeds is re-checked from node
coordinates alone (meshing/mesh_quality.py) and refused if any element is
inverted or too distorted. The rung used is returned in the stats and so lands
in the run's mesh_state.json.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from core.logging_setup import PipelineError, get_logger
from meshing import mesh_quality

log = get_logger(__name__)

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent

ATTEMPT_TIMEOUT_S = 1800
"""A single attempt that runs longer than this is killed and counted as failed."""

HEARTBEAT_S = 60
"""Seconds between the 'Still meshing' progress lines printed while a worker runs."""

FALLBACK_LADDER = (
    # (rung name, high_order_optimize, curvature multiplier on the requested value)
    ("requested", 1, 1),
    ("high_order_optimize_2", 2, 1),
)
"""Order of attempts, each measured on the failing parts (see the commit message).
Rung 0 is exactly what the caller asked for; every later rung is a recorded
deviation, never silent."""


def _heartbeat(stop: threading.Event, started: float) -> None:
    while not stop.wait(HEARTBEAT_S):
        secs = int(time.monotonic() - started)
        print(f"  Still meshing: {secs // 60} min {secs % 60} s in this attempt "
              f"(each attempt stops at {ATTEMPT_TIMEOUT_S // 60} min).", flush=True)


def _run_worker(job: dict) -> dict:
    """Run one attempt in a subprocess. Always returns a dict with 'ok'."""
    with tempfile.TemporaryDirectory(prefix="mesh_attempt_") as tmp:
        job_path = Path(tmp) / "job.json"
        result_path = Path(tmp) / "result.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        cmd = [sys.executable, "-m", "meshing.mesh_worker", str(job_path), str(result_path)]
        stop = threading.Event()
        beat = threading.Thread(target=_heartbeat, args=(stop, time.monotonic()), daemon=True)
        beat.start()
        try:
            proc = subprocess.run(cmd, cwd=_PIPELINE_ROOT, capture_output=True, text=True,
                                  timeout=ATTEMPT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "retryable": True,
                    "message": f"the meshing process exceeded {ATTEMPT_TIMEOUT_S} s and was stopped"}
        finally:
            stop.set()
            beat.join()
        if result_path.is_file():
            return json.loads(result_path.read_text(encoding="utf-8"))
        tail = (proc.stderr or "").strip().splitlines()[-1:] or ["(no output)"]
        return {"ok": False, "retryable": True,
                "message": f"the meshing process died with return code {proc.returncode}: {tail[0]}"}



def _curv_for(curvature_elements: int, curv_mult) -> int:
    return int(curvature_elements * curv_mult) if curvature_elements > 0 else 0


def _curv_text(curv: int) -> str:
    return "curvature refinement off" if curv <= 0 else f"curvature refinement {curv}"


def _attempt_label(index: int, total: int, element_size: float, curv: int, hoo: int) -> str:
    return (f"Meshing attempt {index + 1} of {total} (size {element_size:g} mm, "
            f"{_curv_text(curv)}, curved-element optimisation mode {hoo})")


def _next_hint(ladder, index: int, curvature_elements: int) -> str:
    """Say what comes next, only if an attempt remains and only what is true of it."""
    if index + 1 >= len(ladder):
        return ""
    this = (ladder[index][1], _curv_for(curvature_elements, ladder[index][2]))
    nxt = (ladder[index + 1][1], _curv_for(curvature_elements, ladder[index + 1][2]))
    return ("Trying the next attempt with different settings." if this != nxt
            else "Trying the next attempt.")


def _reason_then(reason: str, hint: str) -> str:
    """Reason verbatim, ended by a full stop, then the hint (if any)."""
    if not hint:
        return reason
    return reason + ("" if reason.endswith(".") else ".") + " " + hint


def _changed_text(ladder, index: int, curvature_elements: int, curv: int, hoo: int) -> str:
    """Success-line clause: what differs from the request (ladder[0]), or the plain fact."""
    if index == 0:
        return "with the requested settings"
    req_curv = _curv_for(curvature_elements, ladder[0][2])
    req_hoo = ladder[0][1]
    changes = []
    if curv != req_curv:
        changes.append(f"{_curv_text(req_curv)} -> {_curv_text(curv)}")
    if hoo != req_hoo:
        changes.append(f"curved-element optimisation mode {req_hoo} -> {hoo}")
    if not changes:
        return "after earlier attempts did not succeed (settings equal the request)"
    return "with a different setting than requested: " + ", ".join(changes)


def build_mesh(
    step_path: Path,
    run_dir: Path,
    mesh_path: Path,
    required_tags: set[str],
    element_size: float,
    curvature_elements: int = 12,
    allow_ambiguous_tags: bool = False,
    verbose: bool = False,
    ladder=None,
) -> dict[str, Any]:
    """
    Run the complete meshing stage.

    Args:
        step_path: Input STEP file.
        run_dir: The run folder, used to locate the tag manifest.
        mesh_path: Destination for the generated .msh file.
        required_tags: Tag names the run configuration refers to.
        element_size: Target global element size in millimetres.
        curvature_elements: Curvature-based refinement setting.
        allow_ambiguous_tags: Debugging flag for fingerprint resolution.
        verbose: Whether Gmsh writes progress to the terminal.
        ladder: Attempt sequence (default FALLBACK_LADDER); for tests.

    Returns:
        Dictionary of mesh statistics: nodes, tet10_elements, entity_tags, and
        the record of the attempt that produced the mesh (mesh_rung,
        requested_element_size, effective_curvature_elements, min_element_size_mm,
        min_scaled_jacobian, fallback_used, attempts).

    Raises:
        PipelineError: every attempt failed, or the mesh that was produced fails
            the independent quality check.
    """
    log.info("--- Meshing stage ---")
    ladder = FALLBACK_LADDER if ladder is None else ladder
    mesh_path = Path(mesh_path)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    attempts: list[dict] = []
    lines: list[str] = []   # one text line per failed or refused attempt
    total = len(ladder)

    for index, (rung, hoo, curv_mult) in enumerate(ladder):
        curv = _curv_for(curvature_elements, curv_mult)
        candidate = mesh_path.with_name(mesh_path.stem + ".attempt" + mesh_path.suffix)
        job = {
            "step_path": str(step_path), "run_dir": str(run_dir),
            "required_tags": sorted(required_tags), "element_size": element_size,
            "curvature_elements": curv, "high_order_optimize": hoo,
            "mesh_path": str(candidate), "verbose": verbose,
            "allow_ambiguous_tags": allow_ambiguous_tags,
        }
        started = time.time()
        result = _run_worker(job)
        elapsed = round(time.time() - started, 1)

        if not result["ok"]:
            candidate.unlink(missing_ok=True)  # never keep a partial attempt file
            attempts.append({"rung": rung, "ok": False, "message": result["message"],
                             "seconds": elapsed})
            if not result.get("retryable", False):
                raise PipelineError(result["message"])
            lines.append(f"{_attempt_label(index, total, element_size, curv, hoo)}: "
                         f"failed: {result['message']}")
            log.warning("%s failed: %s", _attempt_label(index, total, element_size, curv, hoo),
                        _reason_then(result["message"],
                                     _next_hint(ladder, index, curvature_elements)))
            continue

        stats = result["stats"]
        quality = stats.pop("quality")
        try:
            mesh_quality.check_quality(quality)
        except PipelineError as exc:
            attempts.append({"rung": rung, "ok": False, "message": str(exc),
                             "seconds": elapsed,
                             "min_scaled_jacobian": quality["min_scaled_jacobian"]})
            lines.append(f"{_attempt_label(index, total, element_size, curv, hoo)}: "
                         f"refused by the mesh quality check: {exc}")
            log.warning("%s refused by the mesh quality check: %s",
                        _attempt_label(index, total, element_size, curv, hoo),
                        _reason_then(str(exc), _next_hint(ladder, index, curvature_elements)))
            candidate.unlink(missing_ok=True)
            continue

        os.replace(candidate, mesh_path)
        attempts.append({"rung": rung, "ok": True, "seconds": elapsed})
        stats["entity_tags"] = {k: (v[0], list(v[1])) for k, v in stats["entity_tags"].items()}
        stats.update({
            "mesh_rung": rung,
            "fallback_used": index > 0,
            "requested_element_size": element_size,
            "effective_curvature_elements": curv,
            "high_order_optimize": hoo,
            "min_element_size_mm": quality["min_edge_mm"],
            "min_scaled_jacobian": quality["min_scaled_jacobian"],
            "attempts": attempts,
        })
        if index > 0:
            log.warning(
                "The mesh was built on attempt %d of %d %s. %s nodes, smallest element "
                "%.3g mm, min scaled Jacobian %.3f",
                index + 1, total, _changed_text(ladder, index, curvature_elements, curv, hoo),
                f"{stats['nodes']:,}", quality["min_edge_mm"], quality["min_scaled_jacobian"])
        return stats

    raise PipelineError(
        f"Meshing at {element_size:g} mm failed: every setting tried failed. "
        f"No mesh was written.\n" + "\n".join(lines))
