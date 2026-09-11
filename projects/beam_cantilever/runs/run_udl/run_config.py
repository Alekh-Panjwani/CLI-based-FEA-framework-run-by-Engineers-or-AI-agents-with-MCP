"""
Run UDL - cantilever under a uniformly distributed pressure load.

Validation case two. Exists to verify the pressure load path, which travels
through a completely different CalculiX keyword to a concentrated force:
proving one says nothing about the other.

0.1 MPa on the upper face gives w = 0.1 x 20 = 2 N/mm, a tip deflection of
about 2.49 mm and a peak bending stress of about 120 MPa at the root - below
the 215 MPa annealed yield strength of SS304, so linear-elastic analysis holds.

CalculiX pressure is positive INTO the face. The upper face's outward normal
is +y, so a positive magnitude pushes the beam in -y. `expected_sign` in the
validation block asserts that: if the convention were inverted the run fails
loudly rather than reporting a plausible number of the wrong sign.
"""

MATERIAL = "ss304"

ELEMENT_SIZE = 4.0

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},
]

LOADS = [
    {"target": "TOP_FACE", "type": "pressure", "magnitude": 0.1},
]
"""Uniform pressure in MPa, positive acting into the face."""

VALIDATION = {
    "case": "cantilever_udl",
    "target": "LOAD_FACE",
    "pressure": 0.1,
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
    "direction": 1,
    "expected_sign": -1,
}
