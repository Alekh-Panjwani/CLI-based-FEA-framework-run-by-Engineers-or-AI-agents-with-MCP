"""
Project-level settings for the cantilever commissioning case.

Geometry: 400 x 20 x 20 mm rectangular prism, origin at the fixed end face.
    x  length,  0 -> 400 mm
    y  depth,   0 -> 20 mm   (bending direction: the tip load acts along -y)
    z  width,   0 -> 20 mm

Slenderness L/h = 20, which keeps shear deflection below roughly 0.2% and makes
the Euler-Bernoulli closed-form solution a fair comparison.

Settings here are shared by every run in this project. Anything that changes
between runs belongs in the run's own run_config.py.
"""

PROJECT_NAME = "beam_cantilever"

DEFAULT_ELEMENT_SIZE = 4.0
"""Target global element edge length in mm. Five elements through the 20 mm
depth. A run may override this with its own ELEMENT_SIZE."""

CURVATURE_ELEMENTS = 12
"""Elements Gmsh aims to place around 2*pi of curvature. Has no effect on this
prismatic part, but applies automatically to fillets and holes in real
geometry."""
