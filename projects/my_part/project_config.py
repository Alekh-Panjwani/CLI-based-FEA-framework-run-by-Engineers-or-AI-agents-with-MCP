"""
Project-level settings for my_part.

Settings here are shared by every run in this project. Anything that changes
between runs belongs in the run's own run_config.py.
"""

PROJECT_NAME = "my_part"

DEFAULT_ELEMENT_SIZE = 5.0
"""Target global element edge length in mm. Fallback only - setting up a run
suggests one from the geometry and overrides this, so it rarely matters."""

CURVATURE_ELEMENTS = 12
"""Elements Gmsh aims to place around 2*pi of curvature. Resolves fillets and
holes more finely at higher values."""
