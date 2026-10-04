"""
plasticity_cantilever - p104N

Plastic case for the D11 cantilever perfect-plasticity benchmark: 104N
develops a growing plastic zone from the fixed end. Validated against beam
theory on the plastic increment of tip deflection BEYOND x1=20mm (Gate B),
using the elastic control run (control_40N) to subtract the elastic part via
a force-ratio scaling, never a second closed-form elastic calculation of its
own, so any elastic-side pipeline quirk the control itself has cancels out
of the comparison rather than being double-counted.

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "benchmark_perfect_plastic"

ELEMENT_SIZE = 3.5
"""The benchmark's gated mesh size. Must match control_40N's own mesh size -
the validator reports INCONCLUSIVE, never PASS, on a mismatch."""

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -104.0, 0]},  # 104 N along -y
]

ANALYSIS = {"plasticity": True, "max_increments": 100}

# This run validates the plastic increment beyond x1=20mm (Gate B): the FE
# increment (this run's own D_FE(x1) minus (104/40) times control_40N's own
# D_FE(x1)) against the beam-theory plastic increment beyond x1, derived from
# a perfectly-plastic rectangular-section curvature law using THIS run's own
# loaded material (E, nu, yield read from the material, never from this
# block).
VALIDATION = {
    "case": "cantilever_plastic_increment",
    "role": "plastic",
    "control_run": "control_40N",
    "target": "LOAD_FACE",
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
    "station": 20.0,
    "slab_half_width": 3.5,
}
