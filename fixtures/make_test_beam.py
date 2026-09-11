"""
Generate the cantilever test beam as a STEP file.

The pipeline is designed around arbitrary STEP input from any source, so the
commissioning case needs a STEP file without introducing a CAD dependency. Gmsh
already embeds the OpenCASCADE kernel, so it can author and export a simple
solid directly.

This is a test fixture, not part of the pipeline. Nothing in `core/`,
`meshing/`, `solving/` or `postprocessing/` imports it.

Default geometry: 400 x 20 x 20 mm, origin at one end face.
Slenderness L/h = 20, which keeps shear deflection below about 0.2% and makes
Euler-Bernoulli beam theory a fair comparison.

Usage:
    python -m fixtures.make_test_beam
    python -m fixtures.make_test_beam --length 400 --width 20 --height 20
"""

import argparse
import sys
from pathlib import Path

import gmsh

DEFAULT_OUTPUT = Path("projects/beam_cantilever/geometry/beam_400x20x20.step")


def make_beam(length: float, width: float, height: float, output: Path) -> Path:
    """
    Write a rectangular prism to a STEP file.

    Args:
        length: Extent along x, mm.
        height: Extent along y, mm (the bending direction for a -y tip load).
        width: Extent along z, mm.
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
        gmsh.model.add("test_beam")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, length, height, width)
        gmsh.model.occ.synchronize()

        # Author in millimetres so the STEP header declares millimetres.
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.write(str(output))
    finally:
        gmsh.finalize()

    print(f"Wrote {output}")
    print(f"  length (x) : {length} mm")
    print(f"  height (y) : {height} mm   <- load acts along -y, so this is the bending depth")
    print(f"  width  (z) : {width} mm")
    print(f"  slenderness L/h : {length / height:.1f}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the cantilever test beam STEP.")
    parser.add_argument("--length", type=float, default=400.0, help="Extent along x, mm.")
    parser.add_argument("--height", type=float, default=20.0, help="Extent along y, mm.")
    parser.add_argument("--width", type=float, default=20.0, help="Extent along z, mm.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output STEP path.")
    args = parser.parse_args(argv)

    make_beam(args.length, args.width, args.height, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
