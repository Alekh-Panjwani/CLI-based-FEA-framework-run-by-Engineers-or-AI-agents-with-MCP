"""
Run 01 - cantilever with a 500 N transverse tip load.

Expected result: approximately 4.15 mm tip deflection, approximately 150 MPa
peak bending stress at the fixed end. Peak stress sits well below the 215 MPa
annealed yield strength of SS304, so linear-elastic analysis is valid.

Material properties are referenced by name and resolved from the library. They
are never written inline here.
"""

MATERIAL = "ss304"

ELEMENT_SIZE = 4.0
"""Overrides the project default. Omit to inherit DEFAULT_ELEMENT_SIZE."""

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},
]
"""Fully fixed face. dof 1, 2, 3 are x, y, z translation. Solid elements have
no rotational degrees of freedom, so encastre is all three translations."""

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]},
]
"""Resultant force in newtons, applied to the named face through a distributing
coupling. 500 N acting in the -y direction."""

VALIDATION = {
    "case": "cantilever_end_load",
    "target": "LOAD_FACE",
    "force": 500.0,
    "length": 400.0,
    "width": 20.0,
    "height": 20.0,
    "direction": 1,
}
"""Analytical comparison. `width` is the section dimension perpendicular to the
load, `height` is parallel to it. `direction` is the displacement axis to
measure: 0 = x, 1 = y, 2 = z."""
