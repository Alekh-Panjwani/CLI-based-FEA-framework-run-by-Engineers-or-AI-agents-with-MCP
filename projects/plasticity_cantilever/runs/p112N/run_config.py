"""
plasticity_cantilever - p112N

Plastic case for the D11 cantilever perfect-plasticity benchmark: 112N, the
second of two plastic loads (see p104N's own run_config.py for the full
rationale - identical except for the load magnitude).

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "benchmark_perfect_plastic"

ELEMENT_SIZE = 3.5

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -112.0, 0]},  # 112 N along -y
]

ANALYSIS = {"plasticity": True, "max_increments": 100}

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
