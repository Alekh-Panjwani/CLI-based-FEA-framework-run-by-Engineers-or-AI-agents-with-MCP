"""
torsion_test - run_01

Written by the guided setup. This is an ordinary configuration file:
edit it directly whenever that is quicker than answering questions again.

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "ss304"

ELEMENT_SIZE = 2
"""Target element edge length in mm. Smaller means a finer mesh and a
longer solve. If a result changes when this is reduced, the mesh was too
coarse to trust."""

CONSTRAINTS = [
    {"target": "FIX", "dof": [1, 2, 3]},  # fully fixed
    {"target": "FIX2", "dof": [1, 2, 3]},  # fully fixed
]
"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid
elements have no rotation, so a full clamp is all three."""

LOADS = [
    {"target": "LOAD", "type": "force", "vector": [0, -500, 0]},  # 500 N along -y
]

# VALIDATION is optional. It compares the result against a known answer and
# fails the run if they disagree. There is no known answer for a real part,
# so it is absent here - see the bundled example projects for how it is used.
