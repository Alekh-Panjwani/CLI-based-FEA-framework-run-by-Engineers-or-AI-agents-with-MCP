"""
Generate a small symmetric cantilever beam as a STEP file, centred on the
origin in y and z, for exercising the symmetry check (postprocessing/symmetry.py).

fixtures/make_test_beam.py's own beam runs y: 0 -> height and z: 0 -> width,
so its mid-plane sits at y = height/2 and z = width/2, NOT at a coordinate
plane through the origin - useless for a symmetry check, which mirrors a
coordinate's SIGN (x -> -x etc.), i.e. about the plane at 0. This fixture
exists solely to have geometry that is actually symmetric about z = 0 (the
XY plane).

This is a test fixture, not part of the pipeline. Nothing in `core/`,
`meshing/`, `solving/` or `postprocessing/` imports it.

Default geometry: 200 x 20 x 20 mm, x: 0 -> 200, y: 0 -> 20, z: -10 -> 10.
Symmetric about z = 0 (the XY plane). A tip force applied along -y through
the free end face's centroid (z = 0 by construction) lies exactly on that
plane, so the load itself is symmetric too - required for the symmetry check
to legitimately apply; see postprocessing/symmetry.py's own module docstring
for why an asymmetric load on symmetric geometry must NOT declare this check.

Usage:
    python -m fixtures.make_symmetric_plate
    python -m fixtures.make_symmetric_plate --length 200 --width 20 --height 20
"""

import argparse
import sys
from pathlib import Path

import gmsh

DEFAULT_OUTPUT = Path("projects/symmetry_test/geometry/symmetric_beam_200x20x20.step")


def make_symmetric_beam(length: float, width: float, height: float, output: Path) -> Path:
    """
    Write a rectangular prism, centred on the origin in y and z, to a STEP file.

    Args:
        length: Extent along x, mm. 0 -> length.
        width: Extent along z, mm. Centred: -width/2 -> width/2.
        height: Extent along y, mm (the bending direction for a -y tip load).
            0 -> height (NOT centred - only the symmetry plane, z = 0, needs
            to pass through the origin; the y extent is irrelevant to an XY
            symmetry check).
        output: Destination path.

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
        gmsh.model.add("symmetric_beam")
        gmsh.model.occ.addBox(0.0, 0.0, -width / 2.0, length, height, width)
        gmsh.model.occ.synchronize()

        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.write(str(output))
    finally:
        gmsh.finalize()

    print(f"Wrote {output}")
    print(f"  length (x) : {length} mm,  0 -> {length}")
    print(f"  height (y) : {height} mm,  0 -> {height}   <- load acts along -y")
    print(f"  width  (z) : {width} mm,  {-width / 2:g} -> {width / 2:g}   <- symmetric about z = 0")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a symmetric-about-z=0 cantilever beam STEP."
    )
    parser.add_argument("--length", type=float, default=200.0, help="Extent along x, mm.")
    parser.add_argument("--height", type=float, default=20.0, help="Extent along y, mm.")
    parser.add_argument("--width", type=float, default=20.0, help="Extent along z, mm (centred).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output STEP path.")
    args = parser.parse_args(argv)

    make_symmetric_beam(args.length, args.width, args.height, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
