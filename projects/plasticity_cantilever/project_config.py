"""
plasticity_cantilever

Second plasticity benchmark (decision D11): a cantilever under a transverse
tip load, perfectly plastic (benchmark_perfect_plastic), validated on the
plastic increment of tip deflection BEYOND a station x1=20mm - never on the
whole-tip increment, which the clamp's own boundary layer pulls well below
beam theory. Reuses beam_cantilever's own geometry and tag manifest (copied
verbatim; tag fingerprints are pure geometric data, re-matched fresh from the
STEP file at mesh time).

Settings shared by every run of this part. Anything that changes
between runs belongs in that run's own run_config.py instead.

Units are mm-N-MPa-t: lengths in mm, forces in N, stresses and
pressures in MPa.
"""

PROJECT_NAME = "plasticity_cantilever"

DEFAULT_ELEMENT_SIZE = 3.5
"""Fallback element size in mm. This is the benchmark's gated mesh size -
the validation's slab half-width (3.5mm) must equal the run's actual built
element size, or the validator reports INCONCLUSIVE."""

CURVATURE_ELEMENTS = 12
"""Elements placed around a full turn of curvature. Higher values
resolve fillets and holes more finely."""
