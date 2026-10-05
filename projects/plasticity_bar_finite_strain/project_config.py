"""
plasticity_bar_finite_strain

Settings shared by every run of this part. Anything that changes
between runs belongs in that run's own run_config.py instead.

Units are mm-N-MPa-t: lengths in mm, forces in N, stresses and
pressures in MPa.

Built the way plasticity_bar itself was stored (commit d7da1dc): same
geometry (beam_400x20x20.step), same tags and constraint layout (the
layout that keeps the bar uniaxial - FIXED_END held in x, EDGE_FIX_Y
held in y, EDGE_FIX_Z held in z), reused here unchanged for D12's
finite-strain benchmark (nlgeom + plasticity together).
"""

PROJECT_NAME = "plasticity_bar_finite_strain"

DEFAULT_ELEMENT_SIZE = 5.0
"""Fallback element size in mm. Setting up a run suggests one from the
geometry and overrides this, so it rarely matters."""

CURVATURE_ELEMENTS = 12
"""Elements placed around a full turn of curvature. Higher values
resolve fillets and holes more finely."""
