"""
plasticity_bar_finite_strain - elastic_control

Written for the D12 finite-strain bar benchmark, following plasticity_bar's
own run_config.py style exactly (same constraint layout, same conventions).

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.

LOAD SIZING: this run's force (5000 N) is read VERBATIM from the N1
measurement task's own scratch run configuration
(scratchpad/nlpl_output / the nlpl_n1 scratch copy,
projects/nlpl_bar/runs/elastic/run_config.py), sized so the engineering
strain at load stays below the material's initial yield (an elastic
control, at or below yield - see plasticity_bar's own elastic_control run
for the small-strain precedent). Loaded-face engineering strain is gated
against the H1 closed form (validation case bar_plastic_finite_strain) with
a 5 percent tolerance - see core/pipeline_config.py's
VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL docstring for the measured
margins this tolerance was calibrated from.
"""

MATERIAL = "benchmark_plastic_finite_strain"

CONSTRAINTS = [
    {"target": "EDGE_FIX_Y", "dof": [2]},  # held in y only
    {"target": "EDGE_FIX_Z", "dof": [3]},  # held in z only
    {"target": "FIXED_END", "dof": [1]},  # held in x only
]
"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid
elements have no rotation, so a full clamp is all three. Same layout as
plasticity_bar (commit d7da1dc) - the layout that keeps the bar uniaxial."""

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [5000.0, 0, 0]},  # 5000 N along +x
]

ANALYSIS = {"plasticity": True, "nlgeom": True, "max_increments": 100}
"""Plasticity together with large deflection (geometric nonlinearity):
the material yields and hardens along its own stress-strain curve AND
the solver accounts for the part's changing shape as it deforms (D12).
Uses a dedicated increment schedule, tighter than plasticity alone -
see core/pipeline_config.py's NL_PLASTIC_INITIAL_INCREMENT. Still not
supported together with an offset (eccentric) force load, a pressure
load, or a symmetry plane - the run is refused rather than risk an
unvalidated combination."""

# This run validates against the finite-strain closed form (Hencky law, H1)
# for a force-driven uniaxial bar under large deflection, derived from the
# material's own hardening curve (validation case bar_plastic_finite_strain).
# The force must equal the load above.
VALIDATION = {
    "case": "bar_plastic_finite_strain",
    "target": "LOAD_FACE",
    "body_target": "BODY",
    "direction": 0,
    "force": 5000.0,
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
}
