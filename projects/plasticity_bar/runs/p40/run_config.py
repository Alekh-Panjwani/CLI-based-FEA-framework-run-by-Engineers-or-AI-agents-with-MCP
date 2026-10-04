"""
plasticity_bar - elastic_control

Written by the guided setup. This is an ordinary configuration file:
edit it directly whenever that is quicker than answering questions again.

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "benchmark_plastic"

CONSTRAINTS = [
    {"target": "EDGE_FIX_Y", "dof": [2]},  # held in y only
    {"target": "EDGE_FIX_Z", "dof": [3]},  # held in z only
    {"target": "FIXED_END", "dof": [1]},  # held in x only
]
"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid
elements have no rotation, so a full clamp is all three."""

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [16000, 0, 0]},  # 16000 N along +x
]

ANALYSIS = {"plasticity": True, "max_increments": 100}
"""Plasticity: the material yields and then hardens along the stress-strain
curve in its own definition (core/materials/library), instead of staying
purely elastic. Required when the material has a plasticity curve, and
refused when it has none. Not yet supported together with large deflection,
an offset (eccentric) force load, a pressure load, or a symmetry plane -
the run is refused rather than risk an unvalidated combination."""

# VALIDATION is optional. It compares the result against a known answer and
# fails the run if they disagree. There is no known answer for a real part,
# so it is absent here - see the bundled example projects for how it is used.

# This run validates against the closed-form answer for a force-driven uniaxial
# bar, derived from the material's own hardening curve (validation case
# bar_bilinear_plastic). The force must equal the load above.
VALIDATION = {
    "case": "bar_bilinear_plastic",
    "target": "LOAD_FACE",
    "direction": 0,
    "force": 16000,
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
}
