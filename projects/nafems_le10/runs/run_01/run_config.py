MATERIAL = "le10_steel"
ELEMENT_SIZE = 100.0
CONSTRAINTS = [
    {"target": "SYM_Y", "dof": [2]},
    {"target": "SYM_X", "dof": [1]},
    {"target": "OUTER_LOWER", "dof": [1, 2]},
    {"target": "OUTER_UPPER", "dof": [1, 2]},
    {"target": "OUTER_MIDLINE", "dof": [3]},
]
LOADS = [{"target": "TOP", "type": "pressure", "magnitude": 1.0}]
VALIDATION = {
    "case": "nafems_le10",
    "point": [2000.0, 0.0, 300.0],
    "component": "yy",
    "reference": -5.38,
    "tolerance": 0.05,
}
