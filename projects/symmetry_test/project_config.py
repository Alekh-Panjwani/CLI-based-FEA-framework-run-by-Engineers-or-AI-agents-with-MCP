"""
symmetry_test

A cantilever beam, centred on the origin in z, built to exercise the
symmetry check (postprocessing/symmetry.py). Not a validated benchmark - it
exists purely to have geometry, constraints and a load that are genuinely
symmetric about z = 0 (the XY plane).

Geometry: 200 x 20 x 20 mm rectangular prism.
    x  length,  0 -> 200 mm
    y  depth,   0 -> 20 mm   (bending direction: the tip load acts along -y)
    z  width,  -10 -> 10 mm  (centred: symmetric about z = 0)

Settings here are shared by every run in this project. Anything that changes
between runs belongs in the run's own run_config.py.
"""

PROJECT_NAME = "symmetry_test"

DEFAULT_ELEMENT_SIZE = 4.0
"""Target global element edge length in mm."""

CURVATURE_ELEMENTS = 12
"""Elements Gmsh aims to place around 2*pi of curvature. Has no effect on
this prismatic part."""
