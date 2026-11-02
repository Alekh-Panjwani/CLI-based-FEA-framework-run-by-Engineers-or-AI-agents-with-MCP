"""
Unit tests for solving/body_force.py (L1.2 chunk C2). Expected values are
hand-derived (integration of the shape functions on a reference element, then
scaled) or MEASURED from CalculiX (recon L1_1_CONSUMERS.txt section 3.3); none
is read from body_force itself.

Derivations (V = element volume):
  C3D4   : each node V/4, centroid at the mean of the 4 vertices.
  C3D10  : corner N = L(2L-1): integral = 2*(V/10) - V/4 = -V/20 (using
           integral(L^a dV) = a! 3! V/(a+3)!); mid-side N = 4 La Lb:
           4 * V/20 = V/5. Check: 4*(-1/20) + 6*(1/5) = 1.
  C3D8   : V/8 each.
  C3D20  : box [-1,1]^3 (V=8). Corner N = (1/8)(1+a)(1+b)(1+c)(a+b+c-2), only the
           even terms survive: (1/8)(-2*8 + 3*(8/3)) = -1 = -V/8; mid-side
           N = (1/4)(1-x^2)(1+b)(1+c): (1/4)(4/3)(2)(2) = 4/3 = V/6.
           Check: 8*(-1/8) + 12*(1/6) = 1.

Run with:
    python -m unittest tests.test_body_force -v
"""

import math
import unittest

import numpy as np

from core.logging_setup import PipelineError
from solving import body_force as bf

CUBE8 = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CUBE20_MID = [(.5, 0, 0), (1, .5, 0), (.5, 1, 0), (0, .5, 0),
              (.5, 0, 1), (1, .5, 1), (.5, 1, 1), (0, .5, 1),
              (0, 0, .5), (1, 0, .5), (1, 1, .5), (0, 1, .5)]
CUBE20 = CUBE8 + CUBE20_MID
TET4 = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))      # CalculiX nodes 5..10
TET10 = TET4 + [tuple((np.array(TET4[a]) + np.array(TET4[b])) / 2) for a, b in _EDGES]


def affine(coords, matrix, shift):
    return [tuple(np.asarray(matrix) @ np.asarray(p) + shift) for p in coords]


class ElementIntegralsTests(unittest.TestCase):
    def check(self, item, volume, centroid, shares, places=12):
        self.assertAlmostEqual(item.volume, volume, places)
        for got, want in zip(item.centroid, centroid):
            self.assertAlmostEqual(got, want, places)
        self.assertEqual(len(item.shares), len(shares))
        for got, want in zip(item.shares, shares):
            self.assertAlmostEqual(got, want, places)
        self.assertAlmostEqual(sum(item.shares), item.volume, places)

    def test_tet4_unit_corner_tet(self):
        v = 1 / 6
        self.check(bf.element_integrals("C3D4", TET4), v, (.25, .25, .25), [v / 4] * 4)

    def test_tet4_regular_tet_edge_two(self):
        a = 2.0
        pts = [(0, 0, 0), (a, 0, 0), (a / 2, a * math.sqrt(3) / 2, 0),
               (a / 2, a * math.sqrt(3) / 6, a * math.sqrt(2.0 / 3.0))]
        v = a ** 3 / (6 * math.sqrt(2))                     # textbook regular-tet volume
        item = bf.element_integrals("C3D4", pts)
        self.check(item, v, tuple(np.mean(pts, axis=0)), [v / 4] * 4)

    def test_tet10_straight_corner_minus_v20_mid_v5(self):
        v = 1 / 6
        self.check(bf.element_integrals("C3D10", TET10), v, (.25, .25, .25),
                   [-v / 20] * 4 + [v / 5] * 6)

    def test_hex8_unit_cube_v8_each(self):
        for name in ("C3D8", "C3D8R"):
            with self.subTest(name=name):
                self.check(bf.element_integrals(name, CUBE8), 1.0, (.5, .5, .5), [1 / 8] * 8)

    def test_hex20_box_corner_minus_v8_mid_v6(self):
        for name in ("C3D20", "C3D20R"):
            with self.subTest(name=name):
                box = [(2 * x, 3 * y, 5 * z) for x, y, z in CUBE20]      # 2 x 3 x 5 box, V = 30
                v = 30.0
                self.check(bf.element_integrals(name, box), v, (1.0, 1.5, 2.5),
                           [-v / 8] * 8 + [v / 6] * 12)

    def test_affine_mapped_elements_scale_with_the_jacobian(self):
        m = np.array([[2.0, 0.3, 0.1], [0.0, 1.5, 0.2], [0.1, 0.0, 3.0]])
        shift = np.array([10.0, -4.0, 7.0])
        det = abs(np.linalg.det(m))
        for name, ref, ref_shares, ref_vol in (
                ("C3D4", TET4, [1 / 24] * 4, 1 / 6),
                ("C3D10", TET10, [-1 / 120] * 4 + [1 / 30] * 6, 1 / 6),
                ("C3D8", CUBE8, [1 / 8] * 8, 1.0),
                ("C3D20R", CUBE20, [-1 / 8] * 8 + [1 / 6] * 12, 1.0),
                ("C3D20", CUBE20, [-1 / 8] * 8 + [1 / 6] * 12, 1.0)):
            with self.subTest(name=name):
                item = bf.element_integrals(name, affine(ref, m, shift))
                centroid = m @ (np.mean(TET4, axis=0) if name in ("C3D4", "C3D10")
                                else np.array([.5, .5, .5])) + shift
                self.check(item, det * ref_vol, tuple(centroid),
                           [det * s for s in ref_shares], places=9)

    def test_unsupported_types_refused_loudly(self):
        for name in ("C3D6", "C3D15", "C3D8I", "C3D27", "S3", ""):
            with self.subTest(name=name):
                with self.assertRaises(PipelineError) as ctx:
                    bf.element_integrals(name, CUBE8)
                self.assertIn("Refusing rather than approximating", str(ctx.exception))

    def test_wrong_node_count_nonfinite_and_inverted_refused(self):
        with self.assertRaises(PipelineError):
            bf.element_integrals("C3D10", TET4)
        bad = [list(p) for p in TET4]
        bad[1][0] = float("nan")
        with self.assertRaises(PipelineError):
            bf.element_integrals("C3D4", bad)
        inverted = [TET4[0], TET4[2], TET4[1], TET4[3]]
        with self.assertRaises(PipelineError) as ctx:
            bf.element_integrals("C3D4", inverted)
        self.assertIn("Jacobian", str(ctx.exception))

    def test_lowercase_type_accepted(self):
        self.assertAlmostEqual(bf.element_integrals("c3d4", TET4).volume, 1 / 6)


def two_cube_mesh():
    """Two unit C3D8 cubes sharing a face: nodes 1..12."""
    coords = {}
    for i, (x, y, z) in enumerate([(a, b, c) for a in (0, 1, 2) for b in (0, 1) for c in (0, 1)], 1):
        coords[i] = (x, y, z)
    index = {xyz: n for n, xyz in coords.items()}

    def cube(x0):
        return ("C3D8", [index[(x0 + x, y, z)] for x, y, z in CUBE8])

    return [cube(0), cube(1)], coords


class BodyForceTests(unittest.TestCase):
    def test_volume_centroid_weight_and_load_sum(self):
        elements, coords = two_cube_mesh()
        rho, g = 7.85e-9, 9810.0
        direction = np.array([1.0, -2.0, 2.0]) / 3.0
        result = bf.body_force(elements, coords, rho, tuple(g * direction))
        self.assertAlmostEqual(result.volume, 2.0, 12)
        self.assertEqual(tuple(round(c, 12) for c in result.centroid), (1.0, 0.5, 0.5))
        expected_w = rho * g * 2.0 * direction
        for got, want in zip(result.weight, expected_w):
            self.assertAlmostEqual(got, want, 18)
        total = np.sum(list(result.nodal_loads.values()), axis=0)
        np.testing.assert_allclose(total, expected_w, rtol=1e-12, atol=0)

    def test_shared_nodes_carry_both_elements(self):
        elements, coords = two_cube_mesh()
        result = bf.body_force(elements, coords, 1e-9, (0.0, 0.0, -1000.0))
        by_x = {x: sorted(round(result.nodal_loads[n][2], 15) for n, c in coords.items() if c[0] == x)
                for x in (0, 1, 2)}
        # end nodes carry V/8 = 1/8 of one cube, shared nodes 2/8: each times rho*g = -1e-6
        self.assertEqual(set(by_x[0]), {-1e-6 / 8})
        self.assertEqual(set(by_x[2]), {-1e-6 / 8})
        self.assertEqual(set(by_x[1]), {-2e-6 / 8})

    def test_bad_inputs_refused(self):
        elements, coords = two_cube_mesh()
        for rho in (0, -1, float("nan"), True, "7"):
            with self.subTest(rho=rho), self.assertRaises(PipelineError):
                bf.body_force(elements, coords, rho, (0, 0, -9810.0))
        for g in ((0, 0, 0), (0, 0), (0, 0, float("inf"))):
            with self.subTest(g=g), self.assertRaises(PipelineError):
                bf.body_force(elements, coords, 1e-9, g)
        with self.assertRaises(PipelineError):
            bf.body_force([], coords, 1e-9, (0, 0, -1.0))
        with self.assertRaises(PipelineError):
            bf.body_force([("C3D8", [1, 2, 3, 4, 5, 6, 7, 99])], coords, 1e-9, (0, 0, -1.0))
        with self.assertRaises(PipelineError):
            bf.body_force([("C3D6", [1, 2, 3, 4, 5, 6])], coords, 1e-9, (0, 0, -1.0))

    def test_recon_bar_c3d20r_matches_calculix_measurement(self):
        # MEASURED (L1_1_CONSUMERS.txt 3.3): bar 10 x 10 x 100, C3D20R 2x2x20 (621 nodes, 80 elements),
        # rho 7.85e-3, g 9810 along -z: W = 770085.000 and the gravity load on the z = 0 nodes
        # (which CalculiX leaves out of the printed reaction) = 6417.375.
        ids, coords = {}, {}

        def node(i, j, k):
            if (i, j, k) not in ids:
                ids[(i, j, k)] = len(ids) + 1
                coords[ids[(i, j, k)]] = (i * 2.5, j * 2.5, k * 2.5)
            return ids[(i, j, k)]

        ref = [(int(x), int(y), int(z)) for x, y, z in bf._HEX20_REF]
        elements = [("C3D20R", [node(2 * a + 1 + x, 2 * b + 1 + y, 2 * c + 1 + z) for x, y, z in ref])
                    for a in range(2) for b in range(2) for c in range(20)]
        self.assertEqual((len(elements), len(coords)), (80, 621))
        result = bf.body_force(elements, coords, 7.85e-3, (0.0, 0.0, -9810.0))
        self.assertAlmostEqual(result.volume, 10000.0, 6)
        self.assertAlmostEqual(result.weight[2], -770085.0, 3)
        fixed = [n for n, c in coords.items() if c[2] == 0.0]
        self.assertEqual(len(fixed), 21)
        self.assertAlmostEqual(sum(result.nodal_loads[n][2] for n in fixed), -6417.375, 3)


class MaskedCorrectionTests(unittest.TestCase):
    LOADS = {1: (1.0, 2.0, 3.0), 2: (10.0, 20.0, 30.0), 3: (100.0, 200.0, 300.0), 4: (7.0, 8.0, 9.0)}

    def test_mask_built_like_equilibrium_counts_each_node_dof_once(self):
        constraints = [{"target": "a", "dof": [1, 2, 3]},        # nodes 1, 2 all DOF
                       {"target": "B", "dof": [2]},              # node 2 again (y) and node 3 (y)
                       {"target": "B", "dof": [2, 3]}]           # node 2, 3 y again, plus z
        node_sets = {"A": [1, 2], "B": [2, 3]}
        mask = bf.constrained_dof_mask(constraints, node_sets)
        self.assertEqual(mask, {(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (3, 1), (3, 2)})
        corr = bf.masked_correction(self.LOADS, mask)
        # node 1 all: (1,2,3); node 2 all: (10,20,30); node 3 y,z only: (0,200,300)
        self.assertEqual(corr, (11.0, 222.0, 333.0))

    def test_single_dof_constraint_takes_only_that_component(self):
        mask = bf.constrained_dof_mask([{"target": "S", "dof": [1]}], {"S": [3]})
        self.assertEqual(bf.masked_correction(self.LOADS, mask), (100.0, 0.0, 0.0))

    def test_loaded_but_unconstrained_node_contributes_nothing(self):
        mask = bf.constrained_dof_mask([{"target": "S", "dof": [1, 2, 3]}], {"S": [1]})
        self.assertEqual(bf.masked_correction(self.LOADS, mask), (1.0, 2.0, 3.0))   # not nodes 2-4

    def test_constrained_node_without_a_load_and_unknown_set(self):
        mask = bf.constrained_dof_mask([{"target": "S", "dof": [3]}, {"target": "NOPE", "dof": [1]}],
                                       {"S": [99]})
        self.assertEqual(bf.masked_correction(self.LOADS, mask), (0.0, 0.0, 0.0))

    def test_known_nodes_filter_matches_equilibrium_skip(self):
        mask = bf.constrained_dof_mask([{"target": "S", "dof": [1, 2, 3]}], {"S": [1, 2]}, known_nodes=[2])
        self.assertEqual(mask, {(2, 0), (2, 1), (2, 2)})

    def test_a_list_with_repeats_is_still_counted_once(self):
        # a plain list of pairs (not a set) with a repeat must not double count
        self.assertEqual(bf.masked_correction(self.LOADS, [(1, 0), (1, 0)]), (1.0, 0.0, 0.0))

    def test_correction_of_a_real_fixed_face_equals_the_face_share(self):
        # two cubes, left face x = 0 fixed in all DOF: its 4 nodes carry V/8 each of cube 1
        elements, coords = two_cube_mesh()
        result = bf.body_force(elements, coords, 1e-9, (0.0, -1000.0, 0.0))
        left = [n for n, c in coords.items() if c[0] == 0]
        mask = bf.constrained_dof_mask([{"target": "FIX", "dof": [1, 2, 3]}], {"FIX": left})
        corr = bf.masked_correction(result.nodal_loads, mask)
        self.assertAlmostEqual(corr[1], -1e-6 * 4 / 8, 15)
        self.assertEqual((corr[0], corr[2]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
