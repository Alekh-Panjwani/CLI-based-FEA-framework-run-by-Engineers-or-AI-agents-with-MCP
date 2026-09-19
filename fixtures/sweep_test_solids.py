"""
Sweep-classifier test fixtures.

Generates a small, purpose-built set of synthetic STEP files used to
prove tools/sweep_classifier.py's own logic, per this project's standing
"fixtures/ = test geometry generators, not dependencies" convention.
Every fixture is built directly with Gmsh's own OCC kernel (no external
CAD tool, no manual STEP authoring), so this script has no dependency
beyond gmsh itself.

Run directly: python fixtures/sweep_test_solids.py
Writes into:  fixtures/sweep_test_solids/*.step

Fixture set, and what each one is FOR:
  simple_cylinder.step   plain cylinder, R=10 H=40, axis Z
                         -> canonical SWEEPABLE case
  simple_box.step        rectangular block, 20 x 30 x 50
                         -> SWEEPABLE; exercises the "more than one pair
                            of parallel planar faces exists, the correct
                            pair must still be found" path (a box has 3
                            valid candidate sweep axes)
  tilted_cylinder.step   a cylinder off-origin and NOT aligned with any
                         global axis
                         -> SWEEPABLE; proves the classifier makes no
                            hidden assumption that a sweep axis must be
                            global X/Y/Z or pass through the origin
  tube.step              a hollow tube (outer cylinder minus a concentric
                         inner bore, both along Z)
                         -> SWEEPABLE; exercises TWO cylindrical walls
                            (outer and inner) plus two annular planar caps
  stepped_shaft.step     two coaxial cylinders of different radius, fused
                         (R=10 H=30 base + R=5 H=15 boss) - a genuine,
                         simple mechanical "boss" feature
                         -> NOT_SWEEPABLE; this is the required "one with
                            a real feature, confirmed correctly rejected
                            with a sensible reason" case from
                            MESHING_CONTEXT.txt's own open item 1
  sphere.step            a plain sphere
                         -> NOT_SWEEPABLE; exercises the "unrecognised
                            face type" rejection path (Sphere is neither
                            Plane nor Cylinder)
  two_boxes.step         two disjoint solids in one file
                         -> out of scope by design (MESHING_CONTEXT.txt:
                            "No handling of more than one solid"); must
                            raise PipelineError, not return a verdict
  elliptical_hole_plate.step   a flat plate of constant thickness with an
                         ELLIPTICAL (non-circular) through-hole
                         -> SWEEPABLE; added after a real false negative
                            was found on the real NAFEMS LE10 benchmark
                            plate, which has exactly this shape. A
                            circular hole's wall is Gmsh type "Cylinder";
                            a non-circular hole's wall reports as
                            "Unknown" - this fixture is the permanent
                            regression guard against re-narrowing the
                            wall check back to a type-name allowlist.
"""

from pathlib import Path

import gmsh

OUT_DIR = Path(__file__).parent / "sweep_test_solids"


def _write(name: str):
    gmsh.model.occ.synchronize()
    gmsh.write(str(OUT_DIR / f"{name}.step"))
    gmsh.model.remove()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    gmsh.model.add("simple_cylinder")
    gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 40, 10)
    _write("simple_cylinder")

    gmsh.model.add("simple_box")
    gmsh.model.occ.addBox(0, 0, 0, 20, 30, 50)
    _write("simple_box")

    gmsh.model.add("tilted_cylinder")
    gmsh.model.occ.addCylinder(5, -3, 2, 7, 4, 12, 6)
    _write("tilted_cylinder")

    gmsh.model.add("tube")
    outer = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 50, 10)
    inner = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 50, 6)
    gmsh.model.occ.cut([(3, outer)], [(3, inner)])
    _write("tube")

    gmsh.model.add("stepped_shaft")
    base = gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 30, 10)
    boss = gmsh.model.occ.addCylinder(0, 0, 30, 0, 0, 15, 5)
    gmsh.model.occ.fuse([(3, base)], [(3, boss)])
    _write("stepped_shaft")

    gmsh.model.add("sphere")
    gmsh.model.occ.addSphere(0, 0, 0, 10)
    _write("sphere")

    gmsh.model.add("two_boxes")
    gmsh.model.occ.addBox(0, 0, 0, 10, 10, 10)
    gmsh.model.occ.addBox(50, 0, 0, 10, 10, 10)
    _write("two_boxes")

    gmsh.model.add("elliptical_hole_plate")
    plate = gmsh.model.occ.addBox(0, 0, 0, 60, 40, 5)
    disk = gmsh.model.occ.addDisk(30, 20, -1, 10, 5)  # rx=10, ry=5 -> ellipse
    hole = gmsh.model.occ.extrude([(2, disk)], 0, 0, 7)
    hole_vol = [tag for dim, tag in hole if dim == 3][0]
    gmsh.model.occ.cut([(3, plate)], [(3, hole_vol)])
    _write("elliptical_hole_plate")

    gmsh.finalize()
    print(f"Wrote 8 fixture STEP files to {OUT_DIR}")


if __name__ == "__main__":
    main()
