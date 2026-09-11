"""
Generate the NAFEMS LE10 thick plate geometry as a STEP file.

Test LE10 from NAFEMS Publication TNSB Rev. 3, "The Standard NAFEMS
Benchmarks", October 1990.

GEOMETRY
--------
An elliptic plate with a central elliptic hole, modelled as one quarter by
symmetry:

    outer ellipse   (x/3250)^2 + (y/2750)^2 = 1
    inner ellipse   (x/2000)^2 + (y/1000)^2 = 1
    thickness       600 mm

Published in metres; converted here to millimetres for the pipeline's
mm-N-MPa-t unit system. The conversion is a factor of 1000 on every length and
is applied once, in the constants below, so it is auditable rather than spread
through the code.

The four NAFEMS reference points, in the quarter model:

    A = (0, 1000)      inner ellipse on the y-axis
    B = (0, 2750)      outer ellipse on the y-axis
    C = (3250, 0)      outer ellipse on the x-axis
    D = (2000, 0)      inner ellipse on the x-axis

Point D on the upper surface, (2000, 0, 300), is where the target stress is
evaluated.

WHY THE SOLID IS BUILT AS TWO HALVES
------------------------------------
The benchmark constrains uz along the midplane line of the outer elliptical
face - a line, not a face. A single extruded solid has no edge there, so there
is nothing to tag.

Building the plate as two half-thickness solids and fusing them leaves the
shared boundary as an edge on every lateral face, including the outer
elliptical one. That edge is the line the benchmark needs. The cost is that
each lateral face arrives split into an upper and a lower half, so the
symmetry and outer constraints are tagged as pairs. That is stated explicitly
rather than hidden, because a boundary condition applied to half a face is a
silent error of exactly the kind this pipeline exists to prevent.

The model spans z from -300 to +300 so that the midplane sits at z = 0.

Usage:
    python -m fixtures.make_le10_plate
"""

import argparse
import sys
from pathlib import Path

import gmsh

# Published dimensions in metres, and the single conversion applied to them.
METRES_TO_MM = 1000.0

OUTER_SEMI_X_M = 3.25
OUTER_SEMI_Y_M = 2.75
INNER_SEMI_X_M = 2.0
INNER_SEMI_Y_M = 1.0
THICKNESS_M = 0.6

OUTER_SEMI_X = OUTER_SEMI_X_M * METRES_TO_MM   # 3250 mm
OUTER_SEMI_Y = OUTER_SEMI_Y_M * METRES_TO_MM   # 2750 mm
INNER_SEMI_X = INNER_SEMI_X_M * METRES_TO_MM   # 2000 mm
INNER_SEMI_Y = INNER_SEMI_Y_M * METRES_TO_MM   # 1000 mm
THICKNESS = THICKNESS_M * METRES_TO_MM         # 600 mm
HALF_THICKNESS = THICKNESS / 2.0               # 300 mm

DEFAULT_OUTPUT = Path("projects/nafems_le10/geometry/le10_plate.step")


def _elliptic_disk(semi_x: float, semi_y: float) -> int:
    """Create a planar elliptical face centred on the origin, at z = 0."""
    curve = gmsh.model.occ.addEllipse(0.0, 0.0, 0.0, semi_x, semi_y)
    loop = gmsh.model.occ.addCurveLoop([curve])
    return gmsh.model.occ.addPlaneSurface([loop])


def make_le10_plate(output: Path) -> Path:
    """
    Write the LE10 quarter plate to a STEP file.

    Returns:
        The path written.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("le10")

        outer = _elliptic_disk(OUTER_SEMI_X, OUTER_SEMI_Y)
        inner = _elliptic_disk(INNER_SEMI_X, INNER_SEMI_Y)
        plate, _ = gmsh.model.occ.cut([(2, outer)], [(2, inner)])

        # Keep the first quadrant only.
        margin = OUTER_SEMI_X * 2.0
        quadrant = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, margin, margin)
        quarter, _ = gmsh.model.occ.intersect(plate, [(2, quadrant)])

        # Extrude in two halves so a midplane edge exists on every lateral face.
        lower = gmsh.model.occ.extrude(quarter, 0.0, 0.0, -HALF_THICKNESS)
        gmsh.model.occ.synchronize()

        upper_base = gmsh.model.occ.copy(quarter)
        upper = gmsh.model.occ.extrude(upper_base, 0.0, 0.0, HALF_THICKNESS)
        gmsh.model.occ.synchronize()

        lower_solids = [(dim, tag) for dim, tag in lower if dim == 3]
        upper_solids = [(dim, tag) for dim, tag in upper if dim == 3]
        fused, _ = gmsh.model.occ.fuse(lower_solids, upper_solids)
        gmsh.model.occ.synchronize()

        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.write(str(output))

        volumes = gmsh.model.getEntities(3)
        faces = gmsh.model.getEntities(2)
        edges = gmsh.model.getEntities(1)
        bbox = gmsh.model.getBoundingBox(-1, -1)
    finally:
        gmsh.finalize()

    print(f"Wrote {output}")
    print(f"  outer ellipse semi-axes : {OUTER_SEMI_X:.0f} x {OUTER_SEMI_Y:.0f} mm")
    print(f"  inner ellipse semi-axes : {INNER_SEMI_X:.0f} x {INNER_SEMI_Y:.0f} mm")
    print(f"  thickness               : {THICKNESS:.0f} mm  (z from "
          f"{-HALF_THICKNESS:.0f} to {HALF_THICKNESS:.0f}, midplane at z = 0)")
    print(f"  volumes / faces / edges : {len(volumes)} / {len(faces)} / {len(edges)}")
    print(f"  bounding box            : x [{bbox[0]:.1f}, {bbox[3]:.1f}], "
          f"y [{bbox[1]:.1f}, {bbox[4]:.1f}], z [{bbox[2]:.1f}, {bbox[5]:.1f}]")
    print()
    print("  Reference point D (target stress location): (2000, 0, 300)")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the NAFEMS LE10 plate STEP.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    make_le10_plate(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
