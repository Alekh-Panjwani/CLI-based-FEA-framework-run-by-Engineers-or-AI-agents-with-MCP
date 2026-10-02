"""
geometric_nonlinearity - 0_1

Written by the guided setup. This is an ordinary configuration file:
edit it directly whenever that is quicker than answering questions again.

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "benchmark_soft"

CONSTRAINTS = [
    {"target": "FIXED", "dof": [1, 2, 3]},  # fully fixed
]
"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid
elements have no rotation, so a full clamp is all three."""

LOADS = [
    {"target": "LOAD", "type": "force", "vector": [0, -8.33333, 0]},  # 8.33333 N along -y
]

ANALYSIS = {"nlgeom": True, "max_increments": 100}
"""Large deflection (geometric nonlinearity): the solver accounts for
the part's changing shape as it deforms, instead of assuming
displacements stay small. Not yet supported together with an offset
(eccentric) force load, a pressure load, or a symmetry plane - the run
is refused rather than risk an unvalidated combination."""

# VALIDATION is optional. It compares the result against a known answer and
# fails the run if they disagree. There is no known answer for a real part,
# so it is absent here - see the bundled example projects for how it is used.

# ANALYSIS (above) switches on large deflection for this run. Absent,
# it means the standard, geometrically linear analysis - see
# solving/analysis_options.py.

VALIDATION = {
    "case": "cantilever_large_deflection",
    "target": "LOAD",
    "direction": 1,
    "force": -8.33333,
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
}
