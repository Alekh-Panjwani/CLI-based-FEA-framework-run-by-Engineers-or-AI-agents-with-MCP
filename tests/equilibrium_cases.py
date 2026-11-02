"""
Synthetic equilibrium inputs shared by the golden-text tests and the gravity tests
(L1.2 chunk C4). A small two-cube bar (the same nodes as tests.test_body_force.two_cube_mesh):
nodes 1..12, x = 0 face (1-4) held, x = 2 face (9-12) loaded, a pilot node 13.

`parsed` mimics frd_parser.parse_frd: node_ids, coordinates, nodal_force (the printed reaction
forces; nonzero only where a test puts them).
"""

import numpy as np

from tests.test_body_force import two_cube_mesh

_ELEMENTS, COORDS = two_cube_mesh()
NODE_IDS = sorted(COORDS)
FIXED = [n for n in NODE_IDS if COORDS[n][0] == 0]
LOADED = [n for n in NODE_IDS if COORDS[n][0] == 2]
NODE_SETS = {"FIXED_END": FIXED, "LOAD_FACE": LOADED}
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
TAGS = {"LOAD_FACE": {"members": [{"centroid": [2.0, 0.5, 0.5], "size": 1.0,
                                   "direction": [1.0, 0.0, 0.0]}]}}


def parsed_with_forces(per_node: dict[int, tuple[float, float, float]]) -> dict:
    forces = np.zeros((len(NODE_IDS), 3))
    for node, vec in per_node.items():
        forces[NODE_IDS.index(node)] = vec
    coords = np.array([COORDS[n] for n in NODE_IDS], dtype=float)
    return {"node_ids": np.array(NODE_IDS), "coordinates": coords, "nodal_force": forces}


def spread(total, nodes=None):
    """Spread a total reaction vector equally over the held nodes."""
    nodes = nodes or FIXED
    return {n: tuple(c / len(nodes) for c in total) for n in nodes}


def force_load(vector, pilot_position=(2.0, 0.5, 0.5), offset=None):
    entry = {"target": "LOAD_FACE", "vector": list(vector), "pilot_node": 13,
             "pilot_position": list(pilot_position)}
    if offset is not None:
        entry["offset"] = list(offset)
        entry["applied_moment"] = list(np.cross(offset, vector))
    return entry


def golden_cases():
    """name -> (parsed, node_sets, constraints, loads, manifest_tags)."""
    cases = {}
    # 1 single plain force, balanced by the reaction
    cases["single_force"] = (parsed_with_forces(spread((0.0, 10.0, 0.0))), NODE_SETS, CONSTRAINTS,
                             [force_load((0.0, -10.0, 0.0))], TAGS)
    # 2 pressure only: magnitude comparison (2 MPa on 1 mm^2 -> 2 N)
    cases["pressure"] = (parsed_with_forces(spread((-2.0, 0.0, 0.0))), NODE_SETS, CONSTRAINTS,
                         [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}], TAGS)
    # 3 single eccentric force: offset (0, 0.2, 0) from the face centroid, force (0,0,-10); the
    # reactions on the held nodes balance force and moment about the origin.
    pos = (2.0, 0.7, 0.5)
    force = (0.0, 0.0, -10.0)
    per = _reactions_for(force, pos)
    cases["single_eccentric"] = (parsed_with_forces(per), NODE_SETS, CONSTRAINTS,
                                 [force_load(force, pos, offset=(0.0, 0.2, 0.0))], TAGS)
    # 4 eccentric + plain force (known defect pinned: the moment check omits the plain force's moment)
    f2 = (0.0, -4.0, 0.0)
    pos2 = (2.0, 0.5, 0.5)
    per4 = _reactions_for(force, pos, extra=[(f2, pos2)])
    cases["eccentric_plus_force"] = (parsed_with_forces(per4), NODE_SETS, CONSTRAINTS,
                                     [force_load(force, pos, offset=(0.0, 0.2, 0.0)),
                                      force_load(f2, pos2)], TAGS)
    return cases


def _reactions_for(force, pos, extra=()):
    """Reaction forces on the four held nodes that exactly balance force at pos (and the extras)
    in force and in moment about the origin. Node forces fx_i, fy_i, fz_i; 12 unknowns, minimum-norm."""
    pts = [np.array(COORDS[n], dtype=float) for n in FIXED]
    loads = [(np.array(force, float), np.array(pos, float))] + [
        (np.array(f, float), np.array(p, float)) for f, p in extra]
    rhs_f = -sum(f for f, _ in loads)
    rhs_m = -sum(np.cross(p, f) for f, p in loads)
    a = np.zeros((6, 12))
    for i, r in enumerate(pts):
        for d in range(3):
            a[d, 3 * i + d] = 1.0
        skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])   # cross(r, f) = skew @ f
        a[3:, 3 * i:3 * i + 3] = skew
    sol = np.linalg.lstsq(a, np.concatenate([rhs_f, rhs_m]), rcond=None)[0]
    # rounded so the printed residuals do not depend on the platform's least-squares noise
    return {n: tuple(round(float(c), 6) + 0.0 for c in sol[3 * i:3 * i + 3]) for i, n in enumerate(FIXED)}
