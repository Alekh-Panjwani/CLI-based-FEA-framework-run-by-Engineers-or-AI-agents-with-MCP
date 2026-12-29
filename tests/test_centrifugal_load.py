"""
Unit tests for solving/centrifugal_load.py (G7.1.2.e). No mesher and no solver: every element and
mesh is built in memory. No expected value is read from the module under test:

  * Totals (done_test rows (1)-(3)) are derived by hand from the volume V, the first moment
    Q = integral(x dV) and the second moment S = integral(x x^T dV) of the body:
        box a x b x c, centre c0:  V = abc, Q = V c0, S = V (c0 c0^T + diag(a^2, b^2, c^2) / 12);
        tetrahedron v1..v4:        V = det[v2-v1, v3-v1, v4-v1] / 6, Q = V mean(v),
                                   S = V/20 (sum v v^T + (sum v)(sum v)^T)   (integral L_i L_j = V/20,
                                   integral L_i^2 = V/10).
    With y = x - p, r = y - (y.d) d and b = rho w2 r:
        F   = rho w2 [(Q - V p) - ((Q - V p).d) d]
        M_O = rho w2 [p x Q - (S d - (p.d) Q) x d]     (integral x x y dV = p x Q;
                                                       integral (y.d) x dV = S d - (p.d) Q)
        M_q = M_O - q x F.
  * Every nodal load (row (1)) is integrated HERE, f_n = rho w2 integral(N_n r dV), with the tests' own
    shape functions (written from CalculiX's node order below, not taken from body_force), the tests'
    own geometry map (affine for tetrahedra, trilinear from the eight corners for bricks) and the
    tests' own rules: Gauss-Legendre with 6 points per coordinate on bricks (exact to degree 11 per
    coordinate) and, on tetrahedra, the collapsed (Duffy) product x = u, y = (1-u) v,
    z = (1-u)(1-v) w with 4 Gauss-Legendre points in each of u, v, w (exact to total degree 5). Both
    are above p + 1 (p = 1 for C3D4 and C3D8, 2 for C3D10 and C3D20) and above the degree of the
    integrand.

Run with:
    python -m unittest tests.test_centrifugal_load -v
"""

import ast
import itertools
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import equilibrium
from solving import body_force, centrifugal_options
from solving import centrifugal_load as cl

REPO = Path(__file__).resolve().parent.parent
MODULE = REPO / "solving" / "centrifugal_load.py"

RHO = 7.85e-9                                       # steel, tonne/mm^3
W2 = centrifugal_options.omega_squared(3000, "rpm")  # (100 pi)^2 (rad/s)^2, by the one conversion
TYPES = ("C3D4", "C3D10", "C3D8", "C3D8R", "C3D20", "C3D20R")
TETS = ("C3D4", "C3D10")
BRICKS = ("C3D8", "C3D8R", "C3D20", "C3D20R")

# CalculiX node order (its element library), written here, not read from body_force.
HEX_CORNERS = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
               (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
HEX20_REF = [np.array(c, float) for c in HEX_CORNERS] + [
    (np.array(HEX_CORNERS[a], float) + np.array(HEX_CORNERS[b], float)) / 2 for a, b in HEX_EDGES]
TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]

# The box H, offset from every axis below; sides 12 x 8 x 17 (unequal: d x (S_c d) is not zero).
H_LO, H_HI = np.array([30.0, -12.0, 5.0]), np.array([42.0, -4.0, 22.0])
# The tetrahedron T (positive orientation in CalculiX order: det = 2479).
T_VERTS = [np.array(v, float) for v in ((31, -10, 6), (45, -7, 9), (36, 2, 8), (38, -5, 24))]
P0, D0 = (-5.0, 4.0, -3.0), (0.0, 0.6, 0.8)          # p . d = 0
P1, D1 = (-5.0, 34.0, 37.0), (2.0, -1.0, 3.0)        # p . d = 96: a projection of x instead of x - p shows
Q_POINT = (7.0, -11.0, 13.0)                         # the stated point of the moment
AXES = ((P0, D0), (P1, D1))


# ------------------------------------------------------------------ the tests' own shape functions
def hex_shape(nodes: int, xi: np.ndarray) -> np.ndarray:
    if nodes == 8:
        return np.array([np.prod(1 + xi * np.array(c)) / 8 for c in HEX_CORNERS])
    out = []
    for i, ref in enumerate(HEX20_REF):
        if i < 8:
            out.append(np.prod(1 + xi * ref) / 8 * (xi @ ref - 2))
        else:
            k = int(np.flatnonzero(ref == 0)[0])
            out.append((1 - xi[k] ** 2) * np.prod([1 + xi[j] * ref[j] for j in range(3) if j != k]) / 4)
    return np.array(out)


def tet_shape(nodes: int, s: np.ndarray) -> np.ndarray:
    lam = np.array([1 - s.sum(), s[0], s[1], s[2]])
    if nodes == 4:
        return lam
    return np.concatenate([lam * (2 * lam - 1), [4 * lam[a] * lam[b] for a, b in TET_EDGES]])


def trilinear(corners: np.ndarray, xi: np.ndarray) -> tuple[np.ndarray, float]:
    """x(xi) and detJ of the trilinear map of eight corners (CalculiX order)."""
    signs = np.array(HEX_CORNERS, float)
    n = np.array([np.prod(1 + xi * c) / 8 for c in signs])
    dn = np.array([[c[a] * np.prod([1 + xi[j] * c[j] for j in range(3) if j != a]) / 8 for a in range(3)]
                   for c in signs])
    return n @ corners, float(np.linalg.det(dn.T @ corners))


def brick_rule(count: int):
    s, w = np.polynomial.legendre.leggauss(count)
    for (a, wa), (b, wb), (c, wc) in itertools.product(zip(s, w), repeat=3):
        yield np.array([a, b, c]), wa * wb * wc


def tet_rule(count: int):
    s, w = np.polynomial.legendre.leggauss(count)
    s, w = (s + 1) / 2, w / 2
    for (u, wu), (v, wv), (t, wt) in itertools.product(zip(s, w), repeat=3):
        yield np.array([u, (1 - u) * v, (1 - u) * (1 - v) * t]), wu * wv * wt * (1 - u) ** 2 * (1 - v)


def unit(d) -> np.ndarray:
    d = np.array(d, float)
    return d / np.linalg.norm(d)


def own_nodal_loads(element_type: str, coords, p, d) -> np.ndarray:
    """f_n = rho w2 integral(N_n r dV) by the tests' own functions and rules (module docstring)."""
    x_nodes = np.array(coords, float)
    p, d = np.array(p, float), unit(d)
    loads = np.zeros((len(x_nodes), 3))
    if element_type in TETS:
        nodes = 4 if element_type == "C3D4" else 10
        jac = np.column_stack([x_nodes[1] - x_nodes[0], x_nodes[2] - x_nodes[0], x_nodes[3] - x_nodes[0]])
        det = float(np.linalg.det(jac))
        if nodes == 10:      # straight-sided: mid-side nodes at the edge midpoints
            for k, (a, b) in enumerate(TET_EDGES):
                np.testing.assert_allclose(x_nodes[4 + k], (x_nodes[a] + x_nodes[b]) / 2, atol=1e-12)
        for s, w in tet_rule(4):
            y = x_nodes[0] + jac @ s - p
            r = y - (y @ d) * d
            loads += w * det * np.outer(tet_shape(nodes, s), r)
    else:
        nodes = 8 if element_type in ("C3D8", "C3D8R") else 20
        corners = x_nodes[:8]
        if nodes == 20:
            for k, (a, b) in enumerate(HEX_EDGES):
                np.testing.assert_allclose(x_nodes[8 + k], (corners[a] + corners[b]) / 2, atol=1e-12)
        for xi, w in brick_rule(6):
            x, det = trilinear(corners, xi)
            y = x - p
            r = y - (y @ d) * d
            loads += w * det * np.outer(hex_shape(nodes, xi), r)
    return RHO * W2 * loads


# ------------------------------------------------------------------------------ bodies and hand values
def box_nodes(lo, hi, element_type: str) -> list[np.ndarray]:
    lo, hi = np.array(lo, float), np.array(hi, float)
    corners = [lo + (np.array(c) + 1) / 2 * (hi - lo) for c in HEX_CORNERS]
    if element_type in ("C3D8", "C3D8R"):
        return corners
    return corners + [(corners[a] + corners[b]) / 2 for a, b in HEX_EDGES]


def signed_volume(v) -> float:
    return float(np.linalg.det(np.array([v[1] - v[0], v[2] - v[0], v[3] - v[0]]))) / 6


def tet_nodes(vertices, element_type: str) -> list[np.ndarray]:
    vertices = [np.array(v, float) for v in vertices]
    if element_type == "C3D4":
        return vertices
    return vertices + [(vertices[a] + vertices[b]) / 2 for a, b in TET_EDGES]


def box_tets(lo, hi) -> list[list[np.ndarray]]:
    """The box cut into 6 tetrahedra along its main diagonal (Kuhn), each positively oriented."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    out = []
    for order in itertools.permutations(range(3)):
        bits = [0, 0, 0]
        path = [lo.copy()]
        for axis in order:
            bits[axis] = 1
            path.append(lo + np.array(bits) * (hi - lo))
        if signed_volume(path) < 0:
            path[1], path[2] = path[2], path[1]
        out.append(path)
    return out


class Mesh:
    """Nodes shared by coordinate; ids from 1."""

    def __init__(self):
        self.ids, self.coords, self.elements = {}, {}, []

    def node(self, xyz) -> int:
        key = tuple(float(c) for c in xyz)
        if key not in self.ids:
            self.ids[key] = len(self.ids) + 1
            self.coords[self.ids[key]] = key
        return self.ids[key]

    def add(self, element_type: str, points) -> list[int]:
        ids = [self.node(p) for p in points]
        self.elements.append((element_type, ids))
        return ids


def one_element(element_type: str, points) -> Mesh:
    mesh = Mesh()
    mesh.add(element_type, points)
    return mesh


def box_mesh(element_type: str, lo=H_LO, hi=H_HI) -> Mesh:
    """Box H as one brick, or as 6 tetrahedra."""
    mesh = Mesh()
    if element_type in BRICKS:
        mesh.add(element_type, box_nodes(lo, hi, element_type))
    else:
        for vertices in box_tets(lo, hi):
            mesh.add(element_type, tet_nodes(vertices, element_type))
    return mesh


def box_moments(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    size, centre = hi - lo, (lo + hi) / 2
    volume = float(np.prod(size))
    return volume, volume * centre, volume * (np.outer(centre, centre) + np.diag(size ** 2) / 12)


def tet_moments(vertices):
    v = np.array(vertices, float)
    volume = signed_volume(v)
    total = v.sum(axis=0)
    return volume, volume * v.mean(axis=0), volume / 20 * (v.T @ v + np.outer(total, total))


def hand(volume, first, second, p, d):
    """F and M_O by hand (module docstring)."""
    p, d = np.array(p, float), unit(d)
    arm = first - volume * p
    force = RHO * W2 * (arm - (arm @ d) * d)
    moment = RHO * W2 * (np.cross(p, first) - np.cross(second @ d - (p @ d) * first, d))
    return force, moment


def run(mesh: Mesh, p, d, **kwargs) -> cl.CentrifugalLoad:
    return cl.centrifugal_load(mesh.elements, mesh.coords, RHO, W2, p, d, **kwargs)


class _Close(unittest.TestCase):
    def assert_close(self, got, want, rel, scale=None, msg=None):
        got, want = np.array(got, float), np.array(want, float)
        bound = rel * (np.linalg.norm(want) if scale is None else scale)
        self.assertGreater(bound, 0.0, msg)
        self.assertLessEqual(float(np.linalg.norm(got - want)), bound, msg)


# ------------------------------------------------------------------------------------------- rules
class RuleTests(_Close):
    """The quadrature of each type, stated with the degree it integrates exactly (done_test (1))."""

    NEEDED = {"C3D4": 2, "C3D10": 3, "C3D8": 4, "C3D8R": 4, "C3D20": 5, "C3D20R": 5}
    # degree of N_n r detJ: tet affine (detJ 0, r 1, N 1 or 2, total); brick trilinear (detJ 2,
    # r 1, N 1 or 2, per coordinate)

    def test_one_row_per_supported_type(self):
        self.assertEqual(tuple(cl.QUADRATURE), body_force.SUPPORTED_TYPES)
        self.assertEqual(tuple(cl.QUADRATURE), TYPES)

    def test_stated_degree_covers_the_degree_of_the_integrand(self):
        for name, row in cl.QUADRATURE.items():
            with self.subTest(name=name):
                self.assertEqual(row.needed_degree, self.NEEDED[name])
                self.assertGreaterEqual(row.exact_degree, row.needed_degree)
                self.assertEqual(row.degree_kind, "total" if name in TETS else "per coordinate")
                points, weights = cl.quadrature_rule(name)
                self.assertEqual((len(points), len(weights)), (row.points, row.points))
                self.assertTrue(np.all(weights > 0))
        self.assertEqual(cl.QUADRATURE["C3D8R"], cl.QUADRATURE["C3D8"])
        self.assertEqual(cl.QUADRATURE["C3D20R"], cl.QUADRATURE["C3D20"])

    def test_tet_rule_is_exact_to_total_degree_3_and_not_4(self):
        points, weights = cl.quadrature_rule("C3D10")
        self.assertTrue(np.all(points >= 0) and np.all(points.sum(axis=1) <= 1))
        misses = []
        for a, b, c in itertools.product(range(5), repeat=3):
            if a + b + c > 4:
                continue
            exact = math.factorial(a) * math.factorial(b) * math.factorial(c) / math.factorial(a + b + c + 3)
            got = float(np.sum(weights * points[:, 0] ** a * points[:, 1] ** b * points[:, 2] ** c))
            if a + b + c <= 3:
                self.assertAlmostEqual(got / exact, 1.0, delta=1e-13, msg=(a, b, c))
            elif abs(got / exact - 1.0) > 1e-6:
                misses.append((a, b, c))
        self.assertTrue(misses)        # the check sees a rule that is not exact

    def test_brick_rule_is_exact_to_degree_5_per_coordinate_and_not_6(self):
        points, weights = cl.quadrature_rule("C3D20")

        def exact(k):
            return 0.0 if k % 2 else 2.0 / (k + 1)

        for a, b, c in itertools.product(range(6), repeat=3):
            want = exact(a) * exact(b) * exact(c)
            got = float(np.sum(weights * points[:, 0] ** a * points[:, 1] ** b * points[:, 2] ** c))
            self.assertAlmostEqual(got, want, delta=1e-13, msg=(a, b, c))
        got = float(np.sum(weights * points[:, 0] ** 6))
        self.assertGreater(abs(got - exact(6) * 4), 1e-3)

    def test_no_shape_function_of_its_own(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertFalse(defined & {"_tet4", "_tet10", "_hex8", "_hex20"})
        for name in TYPES:
            with self.subTest(name=name):
                n, _, _ = cl._TABLES[name]
                points, _ = cl.quadrature_rule(name)
                np.testing.assert_array_equal(n, [body_force._ELEMENTS[name][0](pt)[0] for pt in points])


# --------------------------------------------------------------------------- row (1): one element
class SingleElementTests(_Close):
    """Row (1): box H for the bricks; tet T, and H cut into 6 tetrahedra, for the tetrahedra."""

    def bodies(self):
        for name in BRICKS:
            yield name, "box H", box_mesh(name), box_moments(H_LO, H_HI)
        for name in TETS:
            yield name, "tet T", one_element(name, tet_nodes(T_VERTS, name)), tet_moments(T_VERTS)
            yield name, "box H as 6 tets", box_mesh(name), box_moments(H_LO, H_HI)

    def test_totals_equal_the_hand_values(self):
        seen = set()
        for name, label, mesh, (volume, first, second) in self.bodies():
            for p, d in AXES:
                with self.subTest(name=name, body=label, p=p, d=d):
                    seen.add(name)
                    result = run(mesh, p, d)
                    force, moment_o = hand(volume, first, second, p, d)
                    self.assertAlmostEqual(result.volume / volume, 1.0, delta=1e-12)
                    self.assertAlmostEqual(result.mass / (RHO * volume), 1.0, delta=1e-12)
                    self.assert_close(result.centroid, first / volume, 1e-12)
                    self.assert_close(result.resultant, force, 1e-10)
                    self.assert_close(result.moment_about_origin, moment_o, 1e-10)
                    self.assert_close(result.moment_about_axis_point, moment_o - np.cross(p, force), 1e-10)
                    self.assert_close(result.moment_about(Q_POINT), moment_o - np.cross(Q_POINT, force), 1e-10)
                    self.assert_close(np.sum(list(result.nodal_loads.values()), axis=0), result.resultant, 1e-12)
                    self.assertEqual(result.element_types, (name,))
                    self.assertEqual(result.n_elements, len(mesh.elements))
        self.assertEqual(seen, set(TYPES))

    def test_every_nodal_load_equals_the_tests_own_integral(self):
        for name, label, mesh, _ in self.bodies():
            if len(mesh.elements) != 1:
                continue
            ids = mesh.elements[0][1]
            coords = [mesh.coords[n] for n in ids]
            for p, d in AXES:
                with self.subTest(name=name, body=label, p=p, d=d):
                    result = run(mesh, p, d)
                    own = own_nodal_loads(name, coords, p, d)
                    for node, want in zip(ids, own):
                        self.assert_close(result.nodal_loads[node], want, 1e-10, msg=f"node {node}")

    def test_every_nodal_load_of_the_six_tets_equals_the_tests_own_integral(self):
        for name in TETS:
            for p, d in AXES:
                with self.subTest(name=name, p=p, d=d):
                    mesh = box_mesh(name)
                    want = {}
                    for _, ids in mesh.elements:
                        for node, load in zip(ids, own_nodal_loads(name, [mesh.coords[n] for n in ids], p, d)):
                            want[node] = want.get(node, 0.0) + load
                    result = run(mesh, p, d)
                    self.assertEqual(set(result.nodal_loads), set(want))
                    for node, load in want.items():
                        self.assert_close(result.nodal_loads[node], load, 1e-10, msg=f"node {node}")

    def test_bricks_with_straight_edges_that_are_not_boxes(self):
        """Any 8-node brick, and a 20-node brick with its mid-side nodes at the edge midpoints, is a
        trilinear map: the stated degrees (4 and 5 per coordinate) hold there too."""
        corners = np.array([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0),
                            (1, 2, 12), (8, 1, 12), (9, 9, 13), (2, 8, 11)], float) + H_LO
        for name in BRICKS:
            points = list(corners)
            if name in ("C3D20", "C3D20R"):
                points += [(corners[a] + corners[b]) / 2 for a, b in HEX_EDGES]
            mesh = one_element(name, points)
            for p, d in AXES:
                with self.subTest(name=name, p=p, d=d):
                    result = run(mesh, p, d)
                    own = own_nodal_loads(name, points, p, d)
                    for node, want in zip(mesh.elements[0][1], own):
                        self.assert_close(result.nodal_loads[node], want, 1e-10, msg=f"node {node}")
                    self.assert_close(result.resultant, own.sum(axis=0), 1e-10)

    def test_reduced_types_get_the_integral_of_their_full_twins(self):
        for full, reduced in (("C3D8", "C3D8R"), ("C3D20", "C3D20R")):
            with self.subTest(full=full):
                a, b = run(box_mesh(full), P1, D1), run(box_mesh(reduced), P1, D1)
                self.assertEqual(a.nodal_loads, b.nodal_loads)


# ----------------------------------------------------------------- moments, axis invariance (C5, A1)
class MomentTests(_Close):
    def test_moment_about_the_axis_point_is_not_centroid_arm_cross_resultant(self):
        volume, first, second = box_moments(H_LO, H_HI)
        centre = first / volume
        d = unit(D0)
        central = second - volume * np.outer(centre, centre)          # S_c = V diag(a^2, b^2, c^2)/12
        spin = RHO * W2 * np.cross(d, central @ d)                     # rho w2 d x (S_c d)
        self.assertGreater(np.linalg.norm(spin), 0.0)
        for name in TYPES:
            with self.subTest(name=name):
                result = run(box_mesh(name), P0, D0)
                arm_cross = np.cross(centre - np.array(P0), result.resultant)
                gap = np.array(result.moment_about_axis_point) - arm_cross
                self.assertGreater(np.linalg.norm(gap), 1e-3 * np.linalg.norm(result.moment_about_axis_point))
                self.assert_close(gap, spin, 1e-9)

    def test_moment_about_any_point_is_the_sum_over_the_nodes(self):
        for name in TYPES:
            with self.subTest(name=name):
                mesh = box_mesh(name)
                result = run(mesh, P1, D1)
                for q in (Q_POINT, (0.0, 0.0, 0.0), P1, (1e3, -2e3, 5e2)):
                    direct = sum(np.cross(np.array(mesh.coords[n]) - np.array(q), np.array(f))
                                 for n, f in result.nodal_loads.items())
                    self.assert_close(result.moment_about(q), direct, 1e-10)
                self.assertEqual(result.moment_about(P1), result.moment_about_axis_point)
                self.assert_close(result.moment_about((0, 0, 0)), result.moment_about_origin, 1e-12)


class AxisInvarianceTests(_Close):
    """Amendment A1 (and the Critic's MR-1 axes): the loads depend on the axis LINE only."""

    def test_loads_do_not_change_along_the_axis_or_with_the_direction_s_length_or_sign(self):
        moved = tuple(np.array(P0) + 50 * np.array(D0))
        np.testing.assert_allclose(moved, (-5.0, 34.0, 37.0), atol=1e-12)
        self.assertNotEqual(float(np.dot(moved, D0)), 0.0)
        variants = (("p + 50 d", moved, D0), ("7 d", P0, tuple(7 * np.array(D0))), ("-d", P0, tuple(-np.array(D0))),
                    ("(0,-6,-8)", P0, (0.0, -6.0, -8.0)), ("both", (-5.0, 34.0, 37.0), (0.0, -6.0, -8.0)))
        for name in TYPES:
            mesh = box_mesh(name)
            base = run(mesh, P0, D0)
            for label, p, d in variants:
                with self.subTest(name=name, variant=label):
                    other = run(mesh, p, d)
                    for node, load in base.nodal_loads.items():
                        self.assert_close(other.nodal_loads[node], load, 1e-10, msg=f"node {node}")
                    self.assert_close(other.resultant, base.resultant, 1e-10)
                    self.assert_close(other.moment_about_origin, base.moment_about_origin, 1e-10)


# ----------------------------------------------------------------------------- rows (2), (3): the rod
L, SIDE = 400.0, 20.0
AREA = SIDE * SIDE


def rod(element_type: str) -> Mesh:
    """400 x 20 x 20 along x, end face x = 0 centred on the origin; 10 mm boxes (40 x 2 x 2)."""
    mesh = Mesh()
    for i, j, k in itertools.product(range(40), range(2), range(2)):
        lo = np.array([10.0 * i, -10.0 + 10.0 * j, -10.0 + 10.0 * k])
        hi = lo + 10.0
        if element_type in BRICKS:
            mesh.add(element_type, box_nodes(lo, hi, element_type))
        else:
            for vertices in box_tets(lo, hi):
                mesh.add(element_type, tet_nodes(vertices, element_type))
    return mesh


class RodTests(_Close):
    """Row (2): the rod spinning about an axis through the centre of one end face, perpendicular to
    its length; row (3), must fail: the axis point moved 10 mm along the rod."""

    @classmethod
    def setUpClass(cls):
        cls.meshes = {name: rod(name) for name in TYPES}

    def test_resultant_is_rho_a_w2_l2_over_2_and_nothing_else(self):
        axial = RHO * AREA * W2 * L ** 2 / 2
        for name in TYPES:
            for d in ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)):
                with self.subTest(name=name, d=d):
                    result = run(self.meshes[name], (0.0, 0.0, 0.0), d)
                    self.assertAlmostEqual(result.volume, L * AREA, delta=1e-9 * L * AREA)
                    self.assertAlmostEqual(result.resultant[0] / axial, 1.0, delta=1e-9)
                    self.assertLessEqual(abs(result.resultant[1]), 1e-9 * axial)
                    self.assertLessEqual(abs(result.resultant[2]), 1e-9 * axial)
                    self.assertLessEqual(float(np.linalg.norm(result.moment_about_axis_point)), 1e-9 * axial * L)

    def test_must_fail_axis_point_moved_10_mm_along_the_rod(self):
        axial = RHO * AREA * W2 * L ** 2 / 2
        drop = RHO * AREA * W2 * L * 10.0
        for name in TYPES:
            with self.subTest(name=name):
                base = run(self.meshes[name], (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
                moved = run(self.meshes[name], (10.0, 0.0, 0.0), (0.0, 0.0, 1.0))
                self.assertAlmostEqual((base.resultant[0] - moved.resultant[0]) / drop, 1.0, delta=1e-9)
                self.assertAlmostEqual(moved.resultant[0] / (axial - drop), 1.0, delta=1e-9)
                self.assertGreater(abs(moved.resultant[0] / axial - 1.0), 1e-3)   # the row (2) value fails


# ------------------------------------------------------------------------- row (4): the held share
class HeldShareTests(_Close):
    def face(self, mesh: Mesh) -> list[int]:
        return sorted(n for n, c in mesh.coords.items() if c[0] == H_LO[0])

    def test_held_share_on_box_h_equals_the_sum_of_the_tests_own_loads(self):
        for name in TYPES:
            with self.subTest(name=name):
                mesh = box_mesh(name)
                own = {}
                for _, ids in mesh.elements:
                    for node, load in zip(ids, own_nodal_loads(name, [mesh.coords[n] for n in ids], P1, D1)):
                        own[node] = own.get(node, 0.0) + load
                face = self.face(mesh)
                face_sum = np.sum([own[n] for n in face], axis=0)
                other = next(n for n in sorted(own) if n not in face)     # a node off the face
                self.assertNotIn(other, face)
                scale = np.linalg.norm(face_sum)
                all_dofs = [(n, dof) for n in face for dof in (1, 2, 3)]
                result = run(mesh, P1, D1, held=all_dofs)
                self.assert_close(result.held.total, face_sum, 1e-10)
                self.assertEqual(sorted(result.held.node_loads), sorted(str(n) for n in face))
                for n in face:
                    self.assert_close(result.held.node_loads[str(n)], own[n], 1e-10)
                x_only = run(mesh, P1, D1, held=[(n, 1) for n in face]).held.total
                self.assert_close(x_only, (face_sum[0], 0.0, 0.0), 1e-10, scale=scale)
                self.assertEqual(x_only[1:], (0.0, 0.0))
                mixed = run(mesh, P1, D1, held=all_dofs + [(other, 2)]).held.total
                self.assert_close(mixed, face_sum + np.array([0.0, own[other][1], 0.0]), 1e-10, scale=scale)

    def test_each_node_dof_counts_once_and_dof_is_one_based(self):
        loads = {1: (1.0, 2.0, 3.0), 2: (10.0, 20.0, 30.0)}
        self.assertEqual(cl.held_share(loads, [(1, 1), (1, 1), (2, 3), (2, 3)]).total, (1.0, 0.0, 30.0))
        self.assertEqual(cl.held_share(loads, [(2, 2)]).total, (0.0, 20.0, 0.0))
        share = cl.held_share(loads, [(2, 2), (1, 3), (99, 1)])
        self.assertEqual(share.node_loads, {"1": [1.0, 2.0, 3.0], "2": [10.0, 20.0, 30.0]})
        self.assertEqual(cl.held_share(loads, [(99, 1)]), cl.HeldShare(total=(0.0, 0.0, 0.0), node_loads={}))
        self.assertEqual(cl.held_share(loads, []).total, (0.0, 0.0, 0.0))

    def test_none_given_is_none_and_the_function_gives_the_same_share(self):
        mesh = box_mesh("C3D10")
        self.assertIsNone(run(mesh, P0, D0).held)
        held = [(n, 1) for n in self.face(mesh)]
        result = run(mesh, P0, D0, held=held)
        self.assertEqual(result.held, cl.held_share(result.nodal_loads, held))

    def test_the_node_loads_read_as_the_gravity_record_s_constrained_node_loads(self):
        mesh = box_mesh("C3D20R")
        result = run(mesh, P1, D1, held=[(n, 3) for n in self.face(mesh)])
        record = equilibrium.validated_gravity({"weight": list(result.resultant), "centroid": list(result.centroid),
                                                "constrained_node_loads": result.held.node_loads})
        self.assertEqual(sorted(record["node_loads"]), self.face(mesh))
        for node, vector in record["node_loads"].items():
            np.testing.assert_array_equal(vector, result.nodal_loads[node])


# ---------------------------------------------------------------------------- row (5): refusals
class RefusalTests(unittest.TestCase):
    """One message of the module's own words per refusal."""

    def setUp(self):
        self.mesh = one_element("C3D4", T_VERTS)

    def refused(self, call) -> str:
        with self.assertRaises(PipelineError) as ctx:
            call()
        return str(ctx.exception)

    def body(self, **change):
        args = dict(elements=self.mesh.elements, node_coordinates=self.mesh.coords, rho=RHO,
                    omega_squared=W2, axis_point=P0, axis_direction=D0)
        args.update(change)
        return lambda: cl.centrifugal_load(**args)

    def test_each_refusal_has_its_own_words(self):
        first = {}

        def check(branch, words, **change):
            text = self.refused(self.body(**change))
            self.assertIn(words, text, (branch, change))
            self.assertNotIn("Gravity", text)
            self.assertNotIn("CENTRIFUGAL '", text)       # not centrifugal_options' words
            first.setdefault(branch, text)

        for value in (0, 0.0, -1.0, float("nan"), float("inf"), True, "7", None, 10 ** 400):
            check("density", "The centrifugal load needs a density that is a finite number greater than zero",
                  rho=value)
        for value in (0, -2.0, float("nan"), float("inf"), False, "1"):
            check("omega2", "The centrifugal load needs omega^2", omega_squared=value)
        for value in ((0, 0, 0), [0.0, -0.0, 0.0]):
            check("axis zero", cl.AXIS_ZERO_TEXT, axis_direction=value)
        for value in ((0, 0, float("nan")), (0, 0, float("inf")), (0, 1), "z", [0, 0, True], None):
            check("axis invalid", "The centrifugal load needs its axis direction as a list of three finite numbers",
                  axis_direction=value)
        for value in ((0, 0, float("nan")), (1, 2), None, [0, float("inf"), 0], (0, 0, True)):
            check("point", "The centrifugal load needs its axis point as a list of three finite numbers",
                  axis_point=value)
        for value in ("C3D6", "C3D15", "C3D8I", "S3", "", None):
            check("type", "The centrifugal load cannot be applied to element type",
                  elements=[(value, [1, 2, 3, 4])])
        check("no elements", "No elements were given: there is no body for the centrifugal load",
              elements=[])
        check("not a pair", "element 1 is not a pair (element type, node ids)", elements=[("C3D4",)])
        check("ids", "the node ids of element 1 (type C3D4) must be integers",
              elements=[("C3D4", [1.5, 2, 3, 4])])
        check("count", "element 1 (type C3D4) needs 4 node ids, got 3", elements=[("C3D4", [1, 2, 3])])
        check("missing node", "node 99 of element 2 (type C3D4) has no coordinates",
              elements=[("C3D4", [1, 2, 3, 4]), ("C3D4", [1, 2, 3, 99])])
        check("coordinates", "node 2 has coordinates that are not three finite numbers",
              node_coordinates={**self.mesh.coords, 2: (float("nan"), 0.0, 0.0)})
        check("jacobian", "has a Jacobian determinant that is not positive",
              elements=[("C3D4", [1, 3, 2, 4])])
        degenerate = {**self.mesh.coords, 4: self.mesh.coords[1]}      # node 4 on node 1: det 0
        check("jacobian", "has a Jacobian determinant that is not positive", node_coordinates=degenerate)
        for value in ((1, 0), (1, 4), (1.0, 1), (True, 1), (1, True), 5, (1, 2, 3), "ab"):
            check("held", "A held node-DOF of the centrifugal load must be a pair (node id, dof)", held=[value])
        result = self.body()()
        for value in ((0, 0, float("nan")), (1, 2), "q"):
            text = self.refused(lambda: result.moment_about(value))
            self.assertIn("The point for the moment of the centrifugal load must be", text)
            first.setdefault("moment point", text)
        self.assertEqual(len(first), 15)
        self.assertEqual(len(set(first.values())), len(first))

    def test_zero_axis_is_refused_in_this_module_s_words_not_the_options_words(self):
        text = self.refused(self.body(axis_direction=(0, 0, 0)))
        self.assertEqual(text, cl.AXIS_ZERO_TEXT)
        self.assertNotEqual(text, centrifugal_options.DIRECTION_ZERO_TEXT)


# ------------------------------------------------------------------- row (6): imports and reuse
class ImportTests(unittest.TestCase):
    BARRED = ("pygccx", "gmsh", "tagging", "viewing", "meshing", "solving.pygccx_builder")

    def test_the_module_imports_only_numpy_body_force_and_centrifugal_options(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported |= {f"{node.module}.{alias.name}" if node.module == "solving" else node.module
                             for alias in node.names}
        self.assertEqual(imported, {"__future__", "math", "numbers", "operator", "dataclasses", "typing", "numpy",
                                    "core.logging_setup", "solving.body_force", "solving.centrifugal_options"})

    def test_importing_it_loads_no_deck_builder_tagging_or_viewing_module(self):
        code = ("import sys; import solving.centrifugal_load; "
                f"barred = {self.BARRED!r}; "
                "print(sorted(m for m in sys.modules if m in barred or m.split('.')[0] in barred))")
        done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "[]")

    def test_the_axis_is_normalised_by_the_one_function(self):
        self.assertIs(cl.unit_direction, centrifugal_options.unit_direction)
        result = run(one_element("C3D4", T_VERTS), P0, (0.0, 3.0, 4.0))
        self.assertEqual(result.axis_direction, centrifugal_options.unit_direction((0.0, 3.0, 4.0)))


if __name__ == "__main__":
    unittest.main()
