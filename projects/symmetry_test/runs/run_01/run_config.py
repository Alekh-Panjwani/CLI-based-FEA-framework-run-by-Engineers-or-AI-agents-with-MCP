"""
symmetry_test - run_01

A cantilever beam, symmetric about z = 0, loaded straight down (-y) through
the free end face's centroid - which lies exactly on the symmetry plane by
construction, so the load itself is symmetric too. Exists to exercise the
symmetry check's PASSING case (gate 2 of prompt_04_symmetry_check.txt).

Units are mm-N-MPa-t throughout - lengths in mm, forces in N,
stresses and pressures in MPa.
"""

MATERIAL = "ss304"

ELEMENT_SIZE = 4
"""Target element edge length in mm."""

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},  # 500 N along -y
]

SYMMETRY_PLANE = "XY"
"""Declares the geometry, constraints and load are all symmetric about
this plane (the X-Y plane, i.e. z = 0). Checked, warning-only, after solving -
see postprocessing/symmetry.py."""

# VALIDATION is optional. It compares the result against a known answer and
# fails the run if they disagree. There is no known answer for a real part,
# so it is absent here - see the bundled example projects for how it is used.
