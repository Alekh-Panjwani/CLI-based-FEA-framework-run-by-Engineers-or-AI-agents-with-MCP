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

A CAP (one of exactly two required end faces) must be a literal Plane, by
gmsh's own type name. A WALL is judged purely GEOMETRICALLY, not by type
name: a face is a valid wall exactly when its surface normal stays
perpendicular to the candidate sweep axis across its ENTIRE parametric
domain (sampled at a grid of points, not just one). This deliberately
recognises more than "Plane + Cylinder" - a non-circular hole (elliptical,
or any other closed profile extruded straight along the axis) is a
genuinely valid, constant-cross-section wall even though Gmsh's own
getType() reports it as "Unknown" (Gmsh has no distinct name for a
general surface of linear extrusion). Confirmed directly against a real
part: the first version of this classifier, restricted to Plane/Cylinder
by type name, incorrectly reported NOT_SWEEPABLE on the NAFEMS LE10
benchmark plate - a flat plate of constant thickness with an ELLIPTICAL
hole through it, which is geometrically a perfectly ordinary sweep -
solely because its elliptical hole wall's gmsh type is "Unknown", not
"Cylinder". Reproduced synthetically and fixed; see WHY section of the
prompt this shipped with.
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
    normal: list[float] | None = None          # unit normal, planar faces only
    sample_normals: list[list[float]] = field(default_factory=list)
    # ^ several unit normals sampled across this face's full parametric
    # domain, used by the generic wall check below regardless of the
    # face's named gmsh type.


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


def _sample_normals(dim: int, tag: int, n_u: int = 5, n_v: int = 3) -> list[list[float]]:
    """Sample unit normals across a face's FULL parametric domain (not
    just its midpoint), skipping the extreme domain edges where some
    surface parametrisations are degenerate (a cone's apex, a sphere's
    poles, a periodic seam). Used by the generic wall check below.

    This is deliberately GEOMETRIC, not type-based: a valid sweep wall is
    defined by "its normal is perpendicular to the sweep axis everywhere
    on the face", which holds for a flat side wall and a circular
    cylindrical wall alike, but ALSO for a wall whose cross-section is
    some other constant, non-circular curve extruded straight along the
    axis (an elliptical hole, a keyway, any closed profile) - Gmsh's own
    getType() has no clean name for that last case (confirmed directly:
    it reports "Unknown" for it, see module docstring), so recognising it
    by type name alone under-recognises real, legitimately sweepable
    parts.
    """
    (umin, vmin), (umax, vmax) = gmsh.model.getParametrizationBounds(dim, tag)
    normals = []
    for iu in range(n_u):
        fu = 0.1 + 0.8 * iu / max(n_u - 1, 1)
        u = umin + fu * (umax - umin)
        for iv in range(n_v):
            fv = 0.1 + 0.8 * iv / max(n_v - 1, 1)
            v = vmin + fv * (vmax - vmin)
            try:
                n = gmsh.model.getNormal(tag, [u, v])
            except Exception:
                continue  # skip a degenerate sample point rather than fail the whole face
            normals.append(_unit(n))
    return normals


def _classify_faces(surfaces) -> list[FaceInfo]:
    """Build a FaceInfo for every boundary surface: every face gets a set
    of sampled normals across its full parametric domain (used for the
    generic wall check); a face whose gmsh type is "Plane" additionally
    gets its single representative normal (used when this face is tried
    as an END CAP specifically - a cap must be genuinely flat, which the
    generic wall test alone does not require)."""
    faces: list[FaceInfo] = []
    for dim, tag in surfaces:
        gtype = gmsh.model.getType(dim, tag)
        sample_normals = _sample_normals(dim, tag)

        normal = None
        if gtype == "Plane":
            (umin, vmin), (umax, vmax) = gmsh.model.getParametrizationBounds(dim, tag)
            umid, vmid = (umin + umax) / 2.0, (vmin + vmax) / 2.0
            normal = _unit(gmsh.model.getNormal(tag, [umid, vmid]))

        faces.append(FaceInfo(tag=tag, gmsh_type=gtype, normal=normal,
                               sample_normals=sample_normals))

    return faces


def _try_axis_candidate(cap_a: FaceInfo, cap_b: FaceInfo, others: list[FaceInfo],
                         tolerance_deg: float):
    """Given a candidate pair of end caps, check whether every remaining
    face is a valid wall for that axis: a face is a valid wall exactly
    when EVERY sampled normal across its full surface is perpendicular to
    the candidate axis (see _sample_normals for why this is checked
    geometrically rather than by gmsh type name). Returns (ok, reason)."""
    axis = cap_a.normal

    for face in others:
        if not face.sample_normals:
            return False, (
                f"face {face.tag} ({face.gmsh_type}) produced no usable normal "
                f"samples - cannot confirm it as a valid wall"
            )
        worst_angle = 0.0
        for n in face.sample_normals:
            angle = _angle_deg_between(n, axis)
            worst_angle = max(worst_angle, abs(90.0 - angle))
        if worst_angle > tolerance_deg:
            return False, (
                f"face {face.tag} ({face.gmsh_type}) has a normal up to "
                f"{worst_angle:.2f} deg away from perpendicular to the "
                f"candidate sweep axis {tuple(round(c, 4) for c in axis)} "
                f"across its surface - not a constant-cross-section wall "
                f"along this axis (e.g. a step, boss, pocket, taper, or a "
                f"genuinely curved end)"
            )

    return True, "every remaining face's normal stays perpendicular to this axis across its full surface"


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
        # NOTE: there is deliberately no upfront rejection of "unrecognised"
        # gmsh face types here. A wall's validity is judged purely
        # geometrically (see _try_axis_candidate) - by whether its normal
        # stays perpendicular to the candidate axis across its whole
        # surface - not by its gmsh type name. A non-circular hole wall
        # (elliptical, or any other closed profile extruded straight along
        # the axis) is a genuinely valid, constant-cross-section sweep
        # wall even though Gmsh's own getType() reports it as "Unknown"
        # (confirmed directly: this is exactly what happened on the real
        # NAFEMS LE10 plate fixture, whose elliptical-hole wall faces
        # report as "Unknown" - see module docstring). Only a CAP is still
        # required to be a literal "Plane", since a genuinely curved or
        # tapered end is not a valid constant-cross-section end regardless
        # of how its normal behaves.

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
                            f"every other face's normal stays perpendicular to "
                            f"that axis across its full surface - a constant "
                            f"cross-section held all the way along the sweep"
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
