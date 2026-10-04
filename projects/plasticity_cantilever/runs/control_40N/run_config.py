"""
plasticity_cantilever - control_40N

Elastic control for the D11 cantilever perfect-plasticity benchmark: 40N is
below first yield for this section and material (My ~ 160 N*mm bending
moment at the root corresponds to a tip load well above 40N - see the
validation block below and postprocessing/validation.py's
cantilever_plastic_curvature for the derivation), so this run stays purely
elastic and checks the boundary conditions and slab measurement themselves
before any plastic result is trusted (Gate A).

96N is deliberately not included in this benchmark: at that load the signal
beyond x1 is at the measurement noise floor (micrometre-level), established
during this benchmark's own design (Phase 1c measurements).

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "benchmark_perfect_plastic"

ELEMENT_SIZE = 3.5
"""The benchmark's gated mesh size. The validator checks this matches its
own slab half-width and reports INCONCLUSIVE, never PASS, on a mismatch."""

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]
"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid
elements have no rotation, so a full clamp is all three. FIXED_END is the
ONLY constraint - no edge constraints, unlike plasticity_bar's bar (which
needs them to prevent rigid-body drift along its own loaded axis; a
cantilever's own clamp already removes all 6 rigid-body modes, confirmed by
this benchmark's own rigid-body rank test, see the acceptance report)."""

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -40.0, 0]},  # 40 N along -y
]

ANALYSIS = {"plasticity": True, "max_increments": 100}
"""Plasticity: the material yields and then hardens (here: stays perfectly
plastic past first yield) along the curve in its own definition
(core/materials/library/benchmark_perfect_plastic.json), instead of staying
purely elastic. Required when the material has a plasticity curve, and
refused when it has none."""

# This run validates the elastic control (Gate A): D_FE(x1) - the loaded
# face's mean deflection minus the slab-measured w(x1) and theta(x1)*(L-x1) -
# against beam theory with the Timoshenko shear term, at x1=20mm. The slab
# half-width must equal the mesh element size (3.5mm here).
VALIDATION = {
    "case": "cantilever_plastic_increment",
    "role": "control",
    "target": "LOAD_FACE",
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
    "station": 20.0,
    "slab_half_width": 3.5,
}
