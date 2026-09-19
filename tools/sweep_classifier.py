"""
Sweep classifier - is a STEP file's solid a simple prismatic sweep?

Answers exactly one question, per the scoped first build task: given a
STEP file containing a single solid, is that solid a simple, constant-
cross-section prismatic sweep (extrudable along one axis), or not?

Deliberately does NOT do: Gmsh meshing, hex generation, transfinite
setup, decomposition suggestions for the NOT_SWEEPABLE case, or handling
of more than one solid or more than one candidate sweep axis.

Uses Gmsh's own OCC-backed geometry kernel (gmsh.model.getType,
gmsh.model.getNormal, gmsh.model.getParametrizationBounds) rather than a
direct pythonocc-core dependency, since Gmsh is already this pipeline's
installed geometry/meshing engine (see meshing/gmsh_import.py,
tagging/fingerprint.py) and this avoids adding a new, heavier CAD-kernel
dependency for a task Gmsh's own API already covers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import gmsh

# Matches this project's own convention for a tools/ script meant to be run
# directly (python tools/sweep_classifier.py), not only imported as a
# package - see tools/check_solver_determinism.py's identical pattern.
# Without this, `from core.logging_setup import PipelineError` below fails
# with ModuleNotFoundError when run as a direct script from any cwd, since
# tools/ is not on sys.path by default - confirmed directly against the
# real repo layout, not assumed.
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from core.logging_setup import PipelineError
except ImportError:  # pragma: no cover - allows standalone use before wiring
    class PipelineError(RuntimeError):
        """Fallback used only if this module is run outside the pipeline
        package (e.g. during early sandbox testing). Once wired into the
        pipeline proper, core.logging_setup.PipelineError is used, matching
        every other hard-failure path in this project."""


@dataclass
class FaceInfo:
    tag: int
    gmsh_type: str
    normal: list[float] | None = None   # unit normal, planar faces only
    axis: list[float] | None = None     # unit axis, cylindrical faces only


@dataclass
class SweepResult:
    status: str                      # "SWEEPABLE" or "NOT_SWEEPABLE"
    step_file: str
    num_solids: int
    tolerance_deg: float
    axis: list[float] | None = None
    cap_faces: list[int] | None = None
    wall_faces: list[int] | None = None
    reason: str = ""
    face_summary: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _unit(v) -> list[float]:
    # Cast every component to a plain Python float immediately: gmsh's own
    # Python API returns numpy-typed floats when numpy happens to be
    # importable in the running interpreter (confirmed directly against
    # the real gmsh 4.15.2 API in sandbox testing), and numpy float64,
    # while JSON-serialisable, reprs as "np.float64(0.0)" rather than
    # "0.0" wherever it lands inside an f-string or tuple - a real,
    # environment-dependent gmsh quirk worth normalising away at the
    # point of extraction rather than downstream.
    v = [float(c) for c in v]
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-12:
        raise PipelineError(f"Degenerate zero-length vector encountered: {v}")
    return [c / n for c in v]


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _angle_deg_between(a, b) -> float:
    """Angle in [0, 90] between two directions, ignoring sign (a line and
    its own reverse are the same direction for parallel/perpendicular
    purposes here)."""
    d = max(-1.0, min(1.0, abs(_dot(a, b))))
    return math.degrees(math.acos(d))


def _classify_faces(surfaces) -> list[FaceInfo]:
    """Build a FaceInfo for every boundary surface: Plane -> normal at its
    parametric midpoint; Cylinder -> axis derived from two sampled surface
    normals (a cylinder's normal is always radial, i.e. perpendicular to
    its axis, so the cross product of two non-parallel radial normals
    gives the axis direction); anything else is recorded with no
    normal/axis, which later disqualifies it from being a recognised
    cap or wall."""
    faces: list[FaceInfo] = []
    for dim, tag in surfaces:
        gtype = gmsh.model.getType(dim, tag)
        (umin, vmin), (umax, vmax) = gmsh.model.getParametrizationBounds(dim, tag)

        if gtype == "Plane":
            umid, vmid = (umin + umax) / 2.0, (vmin + vmax) / 2.0
            normal = _unit(gmsh.model.getNormal(tag, [umid, vmid]))
            faces.append(FaceInfo(tag=tag, gmsh_type=gtype, normal=normal))

        elif gtype == "Cylinder":
            v = (vmin + vmax) / 2.0
            u1 = umin + 0.15 * (umax - umin)
            u2 = umin + 0.55 * (umax - umin)
            n1 = [float(c) for c in gmsh.model.getNormal(tag, [u1, v])]
            n2 = [float(c) for c in gmsh.model.getNormal(tag, [u2, v])]
            cx = n1[1] * n2[2] - n1[2] * n2[1]
            cy = n1[2] * n2[0] - n1[0] * n2[2]
            cz = n1[0] * n2[1] - n1[1] * n2[0]
            axis = _unit([cx, cy, cz])
            faces.append(FaceInfo(tag=tag, gmsh_type=gtype, axis=axis))

        else:
            # Cone, Sphere, Torus, BSpline Surface, etc. - not a shape this
            # classifier recognises as a valid sweep cap or wall.
            faces.append(FaceInfo(tag=tag, gmsh_type=gtype))

    return faces


def _try_axis_candidate(cap_a: FaceInfo, cap_b: FaceInfo, others: list[FaceInfo],
                         tolerance_deg: float):
    """Given a candidate pair of end caps, check whether every remaining
    face is a valid wall for that axis. Returns (ok: bool, reason: str)."""
    axis = cap_a.normal

    for face in others:
        if face.gmsh_type == "Plane":
            if face.normal is None:
                return False, f"face {face.tag} is planar but has no usable normal"
            angle = _angle_deg_between(face.normal, axis)
            # A valid flat wall's normal must be PERPENDICULAR to the axis
            # (angle near 90deg between normal and axis).
            if angle < 90.0 - tolerance_deg:
                return False, (
                    f"face {face.tag} is planar with its normal {angle:.2f} deg "
                    f"from perpendicular to the candidate sweep axis "
                    f"{tuple(round(c, 4) for c in axis)} - this indicates a "
                    f"second cross-section change along the sweep direction "
                    f"(e.g. a step, boss, or pocket), not a flat side wall"
                )
        elif face.gmsh_type == "Cylinder":
            if face.axis is None:
                return False, f"face {face.tag} is cylindrical but has no usable axis"
            angle = _angle_deg_between(face.axis, axis)
            # A valid cylindrical wall's axis must be PARALLEL to the
            # candidate sweep axis.
            if angle > tolerance_deg:
                return False, (
                    f"face {face.tag} is cylindrical with its axis "
                    f"{angle:.2f} deg away from the candidate sweep axis "
                    f"{tuple(round(c, 4) for c in axis)} - not aligned with "
                    f"the rest of the solid's sweep direction"
                )
        else:
            return False, (
                f"face {face.tag} is of type {face.gmsh_type!r}, which this "
                f"classifier does not recognise as a valid sweep wall or cap "
                f"(only Plane and Cylinder are handled)"
            )

    return True, "every remaining face is a flat wall or cylindrical wall aligned with this axis"


def classify_sweepability(step_path: str, tolerance_deg: float = 1.0) -> SweepResult:
    """Load a STEP file containing exactly one solid and decide whether it
    is a simple, constant-cross-section prismatic sweep.

    Raises PipelineError (a hard, structural failure per this project's
    agentic-discipline Check 3) if the file does not exist, does not
    import, or does not contain exactly one solid - both are genuinely
    out of this script's declared scope, not a NOT_SWEEPABLE verdict.
    """
    path = Path(step_path)
    if not path.exists():
        raise PipelineError(f"STEP file not found: {step_path}")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add(path.stem)
        try:
            gmsh.model.occ.importShapes(str(path))
        except Exception as exc:  # pragma: no cover - gmsh raises plain Exception
            raise PipelineError(f"Gmsh/OCC failed to import {step_path}: {exc}") from exc
        gmsh.model.occ.synchronize()

        volumes = gmsh.model.getEntities(3)
        if len(volumes) != 1:
            raise PipelineError(
                f"{step_path} contains {len(volumes)} solid(s); this classifier "
                f"only handles exactly one solid per file (see MESHING_CONTEXT.txt "
                f"scope notes) - not attempting a verdict"
            )

        surfaces = gmsh.model.getBoundary(volumes, oriented=False)
        faces = _classify_faces(surfaces)
        face_summary = [
            {"tag": f.tag, "type": f.gmsh_type} for f in faces
        ]

        planar = [f for f in faces if f.gmsh_type == "Plane" and f.normal is not None]
        unrecognised = [f for f in faces if f.gmsh_type not in ("Plane", "Cylinder")]

        if unrecognised:
            tags = ", ".join(f"{f.tag} ({f.gmsh_type})" for f in unrecognised)
            return SweepResult(
                status="NOT_SWEEPABLE",
                step_file=str(path),
                num_solids=1,
                tolerance_deg=tolerance_deg,
                reason=(
                    f"face(s) {tags} are of a type this classifier does not "
                    f"recognise as a valid sweep wall or cap (only Plane and "
                    f"Cylinder are handled)"
                ),
                face_summary=face_summary,
            )

        if len(planar) < 2:
            return SweepResult(
                status="NOT_SWEEPABLE",
                step_file=str(path),
                num_solids=1,
                tolerance_deg=tolerance_deg,
                reason=(
                    f"found only {len(planar)} planar face(s); a simple sweep "
                    f"requires exactly two parallel planar end caps"
                ),
                face_summary=face_summary,
            )

        # Try every pair of planar faces whose normals are (anti-)parallel
        # as a candidate pair of end caps.
        best_failure_reason = None
        for i in range(len(planar)):
            for j in range(i + 1, len(planar)):
                cap_a, cap_b = planar[i], planar[j]
                pair_angle = _angle_deg_between(cap_a.normal, cap_b.normal)
                if pair_angle > tolerance_deg:
                    continue  # these two planar faces are not parallel to each other

                others = [f for f in faces if f.tag not in (cap_a.tag, cap_b.tag)]
                ok, reason = _try_axis_candidate(cap_a, cap_b, others, tolerance_deg)
                if ok:
                    wall_tags = [f.tag for f in others]
                    return SweepResult(
                        status="SWEEPABLE",
                        step_file=str(path),
                        num_solids=1,
                        tolerance_deg=tolerance_deg,
                        axis=cap_a.normal,
                        cap_faces=[cap_a.tag, cap_b.tag],
                        wall_faces=wall_tags,
                        reason=(
                            f"faces {cap_a.tag} and {cap_b.tag} form a pair of "
                            f"parallel planar end caps along axis "
                            f"{tuple(round(c, 4) for c in cap_a.normal)}, and "
                            f"every other face is a flat or cylindrical wall "
                            f"aligned with that axis"
                        ),
                        face_summary=face_summary,
                    )
                elif best_failure_reason is None:
                    best_failure_reason = (
                        f"tried caps {cap_a.tag}/{cap_b.tag} along axis "
                        f"{tuple(round(c, 4) for c in cap_a.normal)}: {reason}"
                    )

        return SweepResult(
            status="NOT_SWEEPABLE",
            step_file=str(path),
            num_solids=1,
            tolerance_deg=tolerance_deg,
            reason=best_failure_reason or (
                "no pair of parallel planar faces could serve as end caps "
                "with every other face forming a consistent wall set"
            ),
            face_summary=face_summary,
        )
    finally:
        gmsh.finalize()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify whether a STEP file's single solid is a simple prismatic sweep."
    )
    parser.add_argument("step_file", help="Path to a STEP file containing exactly one solid")
    parser.add_argument(
        "--tolerance-deg", type=float, default=1.0,
        help="Angular tolerance, in degrees, for parallel/perpendicular face checks (default: 1.0)"
    )
    args = parser.parse_args()

    result = classify_sweepability(args.step_file, tolerance_deg=args.tolerance_deg)

    # Data/narrative split per this project's agentic-discipline Check 2:
    # the structured verdict goes to stdout as JSON (machine-readable),
    # the one-line human summary goes to stderr (narrative, never the
    # thing a caller should parse).
    print(json.dumps(result.to_dict(), indent=2))
    print(f"\n{result.status}: {result.reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
