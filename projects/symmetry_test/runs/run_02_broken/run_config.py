"""
symmetry_test - run_02_broken

Same fixture as run_01, but with the symmetry deliberately broken: the load
now has a Z component as well as -Y (a genuinely asymmetric load direction -
a uniform force along +z is NOT symmetric under z -> -z mirroring, unlike a
force along -y through a point on the z = 0 plane, which is). Exists to
exercise the symmetry check's WARNING case (gate 3 of
prompt_04_symmetry_check.txt) - proving it has real sensitivity, not just a
permissive threshold that always passes.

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
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 250]},  # deliberately asymmetric: +z component added
]

SYMMETRY_PLANE = "XY"
"""Declared the same as run_01, but the load above is deliberately NOT
symmetric about z = 0 (a uniform +z force component does not mirror to
itself) - this run exists to prove the check actually catches that, not
just to pass."""

# VALIDATION is optional. It compares the result against a known answer and
# fails the run if they disagree. There is no known answer for a real part,
# so it is absent here - see the bundled example projects for how it is used.
