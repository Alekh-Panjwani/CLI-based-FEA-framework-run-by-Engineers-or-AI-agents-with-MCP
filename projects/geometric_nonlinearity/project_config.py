"""
geometric_nonlinearity

Settings shared by every run of this part. Anything that changes
between runs belongs in that run's own run_config.py instead.

Units are mm-N-MPa-t: lengths in mm, forces in N, stresses and
pressures in MPa.
"""

PROJECT_NAME = "geometric_nonlinearity"

DEFAULT_ELEMENT_SIZE = 5.0
"""Fallback element size in mm. Setting up a run suggests one from the
geometry and overrides this, so it rarely matters."""

CURVATURE_ELEMENTS = 12
"""Elements placed around a full turn of curvature. Higher values
resolve fillets and holes more finely."""
