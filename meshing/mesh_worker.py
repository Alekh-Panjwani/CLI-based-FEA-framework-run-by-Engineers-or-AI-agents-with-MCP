"""
One Gmsh tet-meshing attempt, run in its OWN process.

Gmsh's high-order optimiser can raise a C++ exception that Python cannot catch
("libc++abi: terminating due to uncaught exception ... Failed to reach
critical value ... ScaledJac"); in-process that kills the whole menu. So
meshing/mesher.py starts this module as a subprocess, and a crash becomes a
non-zero return code and a missing result file - a structured failure the
parent can act on.

Usage (internal):  python -m meshing.mesh_worker <job.json> <result.json>

The job file carries everything as plain JSON; the result file is written last,
atomically, so its absence means the process died.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from meshing import gmsh_import, mesh_config, mesh_quality, physical_groups, tag_resolution

_TET10_TYPE = mesh_config.TET10_GMSH_TYPE


def _final_quality(gmsh) -> dict:
    """Quality of the final C3D10 mesh, from coordinates only (no Gmsh opinion)."""
    types, _, node_blocks = gmsh.model.mesh.getElements(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(np.asarray(tags))
    sorted_tags = np.asarray(tags)[order]
    coords = np.asarray(xyz).reshape(-1, 3)[order]
    for t, nodes in zip(types, node_blocks):
        if int(t) == _TET10_TYPE:
            conn = np.searchsorted(sorted_tags, np.asarray(nodes)).reshape(-1, 10)
            return mesh_quality.tet10_quality(coords[conn])
    raise PipelineError("No C3D10 elements found for the quality check.")


def run_job(job: dict) -> dict:
    gmsh = gmsh_import.import_step(Path(job["step_path"]), verbose=job.get("verbose", False))
    entity_tags = tag_resolution.resolve_project_tags(
        gmsh, Path(job["run_dir"]), set(job["required_tags"]),
        allow_ambiguous=job.get("allow_ambiguous_tags", False))
    physical_groups.create_physical_groups(gmsh, entity_tags)
    mesh_config.configure_mesh(
        gmsh, element_size=job["element_size"],
        curvature_elements=job["curvature_elements"],
        high_order_optimize=job["high_order_optimize"])
    stats = mesh_config.generate_mesh(gmsh)
    stats["quality"] = _final_quality(gmsh)
    mesh_config.write_mesh(gmsh, job["mesh_path"])
    stats["entity_tags"] = {k: [v[0], list(v[1])] for k, v in entity_tags.items()}
    return stats


def main(argv: list[str]) -> int:
    job_path, result_path = Path(argv[1]), Path(argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    try:
        result = {"ok": True, "stats": run_job(job)}
    except PipelineError as exc:
        # A deliberate refusal (bad tags, no volume, linear tets ...): retrying
        # with other optimiser settings would not change it.
        result = {"ok": False, "retryable": False, "message": str(exc)}
    except Exception as exc:  # Gmsh raised a catchable Python error
        # Gmsh's Python API raises a plain Exception at every error site: that
        # is a Gmsh reason, shown verbatim. Any other class is a pipeline bug
        # and keeps its class name so it is never hidden.
        if type(exc) is Exception:
            reason = str(exc).strip()
            message = f"Gmsh: {reason}" if reason else "Gmsh stopped without giving a reason"
        else:
            message = f"internal error in the mesh step ({type(exc).__name__}): {exc}"
        result = {"ok": False, "retryable": True, "message": message}
    tmp = result_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, result_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
