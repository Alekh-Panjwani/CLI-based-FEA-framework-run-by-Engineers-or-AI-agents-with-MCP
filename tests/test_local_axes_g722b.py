"""
Unit tests for solving/local_axes.py (G7.2.2.b). No mesher and no solver. No expected value is read
from the module under test: every frame and vector below is worked by hand here (Q has the ROWS
x', y', z' in global components; s65 = sqrt(65), s209 = sqrt(209), s13585 = sqrt(13585) = s209 s65).

Rectangular (x' = a/|a|; y' = the part of b at right angles to x', normalised; z' = x' x y'):
  RI  a = (1,0,0), b = (0,1,0)                         Q = I
  R30 a = (c,s,0), b = (-s,c,0), c = cos 30, s = sin 30 Q = [[c,s,0],[-s,c,0],[0,0,1]]
  RM  the manual's example a = (0,1,0), b = (0,0,1)    Q = [[0,1,0],[0,0,1],[1,0,0]]
                                                       ((0,1,0) x (0,0,1) = (1,0,0))
  R4  a = (4,-2,4) (|a| = 6, not unit), b = (6,3,0) (not at right angles: b.x' = 3):
        x' = (2,-1,2)/3; b - 3x' = (4,4,-2), |.| = 6, y' = (2,2,-1)/3;
        z' = (2,-1,2) x (2,2,-1)/9 = (1-4, 4+2, 4+2)/9 = (-1,2,2)/3
      the same with b = b - 10a = (-34,23,-40) (obtuse: b.x' = -57; b + 57x' = (4,4,-2)).

Cylindrical (e = (b-a)/|b-a|; r = (p-a) - ((p-a).e) e; x' = r/|r|; z' = e; y' = z' x x'):
  CZ1 a = (0,0,0), b = (0,0,1), p = (8,0,5):  x' = (1,0,0), y' = (0,0,1) x (1,0,0) = (0,1,0)
  CZ2 p = (0,8,5):                            x' = (0,1,0), y' = (0,0,1) x (0,1,0) = (-1,0,0)
  Tilted axis a = (5,-3,2), d = (7,4,12), b = a + d = (12,1,14), |d|^2 = 209. Two directions at
  right angles to d: r1 = (4,-7,0) (28 - 28 = 0, |r1|^2 = 65) and
  r2 = d x r1 = (4*0 - 12*(-7), 12*4 - 7*0, 7*(-7) - 4*4) = (84,48,-65) (|r2|^2 = 13585 = 209*65).
  d x r2 = d (d.r1) - r1 (d.d) = -209 r1 = (-836,1463,0) (checked by components:
  (4*(-65) - 12*48, 12*84 - 7*(-65), 7*48 - 4*84)).
  T1 beyond b, t = 1.5:  p = a + 1.5d + r1 = (19.5,-4,20):
        x' = r1/s65, y' = r2/s13585, z' = d/s209
  T2 behind a, t = -0.75: p = a - 0.75d - r1 = (-4.25,1,-7):
        x' = -r1/s65, y' = -r2/s13585, z' = d/s209
  T3 t = 0.5, radial along r2: p = a + 0.5d + r2 = (92.5,47,-57):
        x' = r2/s13585, y' = (-836,1463,0)/(s209 s13585) = -r1/s65, z' = d/s209
  Swapped (a <-> b): x' unchanged, z' = -d/s209, y' = z' x x' = minus the y' above.
  Moved along the axis (a + 2.5d, a + 4d) and (a - 1.5d, a + 0.25d): the frames above unchanged.

Vectors (to_local = Q v, to_global = Q^T w):
  R30: v (100,0,0) -> (100c, -100s, 0) = (50 sqrt3, -50, 0); v (0,0,7) -> (0,0,7);
       v (1,1,0) -> (c+s, c-s, 0); to_global (100,0,0) = 100 x' = (50 sqrt3, 50, 0)
  R4:  v (3,6,9) -> ((6-6+18)/3, (6+12-9)/3, (-3+12+18)/3) = (6,3,9);
       to_global (3,0,-3) = 3x' - 3z' = (2,-1,2) - (-1,2,2) = (3,-3,0)
  CZ2: v (1,2,3) -> (2,-1,3)
  T1:  v (11,-3,12) = r1 + d -> (65/s65, (924-144-780)/s13585, 209/s209) = (s65, 0, s209)
  T2:  v r2 = (84,48,-65) -> (0, -s13585, 0)
  T3:  v -r1 = (-4,7,0) -> (0, s65, 0)

On-axis tolerance, by hand: tau = 1e-4 x max(1, the largest absolute coordinate of a, b, p).

Run with:
    python -m unittest tests.test_local_axes_g722b -v
"""

import ast
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from solving import local_axes as la
from solving.local_axes import LocalAxesError

REPO = Path(__file__).resolve().parent.parent
MODULE = REPO / "solving" / "local_axes.py"

TOL = 1e-12
C30, S30 = math.sqrt(3.0) / 2.0, 0.5
S65, S209, S13585 = math.sqrt(65.0), math.sqrt(209.0), math.sqrt(13585.0)

A_T = (5.0, -3.0, 2.0)
D_T = (7.0, 4.0, 12.0)
B_T = (12.0, 1.0, 14.0)
R1 = (4.0, -7.0, 0.0)
R2 = (84.0, 48.0, -65.0)


def _v(values, scale):
    return [c / scale for c in values]


def _neg(values):
    return [-c for c in values]


def along(s):
    """a + s d on the tilted axis."""
    return tuple(A_T[i] + s * D_T[i] for i in range(3))


# ------------------------------------------------------------------- the hand cases
RECT = {
    "RI": (((1, 0, 0), (0, 1, 0)), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "R30": (((C30, S30, 0.0), (-S30, C30, 0.0)), [[C30, S30, 0], [-S30, C30, 0], [0, 0, 1]]),
    "RM": (((0, 1, 0), (0, 0, 1)), [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    "R4": (((4, -2, 4), (6, 3, 0)), [_v((2, -1, 2), 3), _v((2, 2, -1), 3), _v((-1, 2, 2), 3)]),
    "R4obtuse": (((4, -2, 4), (-34, 23, -40)), [_v((2, -1, 2), 3), _v((2, 2, -1), 3), _v((-1, 2, 2), 3)]),
}

T1 = (19.5, -4.0, 20.0)
T2 = (-4.25, 1.0, -7.0)
T3 = (92.5, 47.0, -57.0)
HAND_T1 = [_v(R1, S65), _v(R2, S13585), _v(D_T, S209)]
HAND_T2 = [_v(_neg(R1), S65), _v(_neg(R2), S13585), _v(D_T, S209)]
HAND_T3 = [_v(R2, S13585), _v(_neg(R1), S65), _v(D_T, S209)]

CYL = {
    "CZ1": (((0, 0, 0), (0, 0, 1), (8, 0, 5)), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "CZ2": (((0, 0, 0), (0, 0, 1), (0, 8, 5)), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
    "T1": ((A_T, B_T, T1), HAND_T1),
    "T2": ((A_T, B_T, T2), HAND_T2),
    "T3": ((A_T, B_T, T3), HAND_T3),
    "T1swapped": ((B_T, A_T, T1), [HAND_T1[0], _neg(HAND_T1[1]), _neg(HAND_T1[2])]),
    "T2swapped": ((B_T, A_T, T2), [HAND_T2[0], _neg(HAND_T2[1]), _neg(HAND_T2[2])]),
    "T1moved": ((along(2.5), along(4.0), T1), HAND_T1),
    "T2moved": ((along(2.5), along(4.0), T2), HAND_T2),
    "T3moved": ((along(-1.5), along(0.25), T3), HAND_T3),
}


def frame_problem(Q, hand, tol=TOL):
    """None when Q is a 3 x 3 orthonormal frame with det +1 equal to `hand` component by component
    within tol, else the reason."""
    Q = np.asarray(Q, dtype=float)
    H = np.asarray(hand, dtype=float)
    if Q.shape != (3, 3) or not np.all(np.isfinite(Q)):
        return f"not a finite 3 x 3 frame: {Q!r}"
    if np.max(np.abs(Q @ Q.T - np.eye(3))) > tol:
        return f"not orthonormal: {Q!r}"
    if abs(np.linalg.det(Q) - 1.0) > tol:
        return f"det {np.linalg.det(Q)!r} is not +1"
    if np.max(np.abs(Q - H)) > tol:
        return f"{Q!r} differs from the hand frame {H!r}"
    return None


class HandValuesAreFrames(unittest.TestCase):
    """The hand frames themselves are orthonormal with det +1 (a check of this file's arithmetic)."""

    def test_every_hand_frame(self):
        for name, (_, hand) in {**RECT, **CYL}.items():
            with self.subTest(name):
                self.assertIsNone(frame_problem(hand, hand))


# ------------------------------------------------------------------- C1: rectangular
class Rectangular(unittest.TestCase):
    def test_hand_cases(self):
        for name, ((a, b), hand) in RECT.items():
            with self.subTest(name):
                self.assertIsNone(frame_problem(la.rectangular_frame(a, b), hand))
                self.assertIsNone(frame_problem(la.frame(("R", a, b)), hand))

    def test_points_may_be_arrays_and_integers(self):
        Q = la.rectangular_frame(np.array([4, -2, 4]), np.array([6.0, 3.0, 0.0]))
        self.assertIsNone(frame_problem(Q, RECT["R4"][1]))

    def test_b_just_off_the_limit_is_accepted(self):
        # angle 1e-8 rad > 1e-9 rad: y' = (0,1,0) exactly by hand
        self.assertIsNone(frame_problem(la.rectangular_frame((1, 0, 0), (1, 1e-8, 0)),
                                        [[1, 0, 0], [0, 1, 0], [0, 0, 1]]))

    def test_large_finite_points(self):
        self.assertIsNone(frame_problem(la.rectangular_frame((1e300, 0, 0), (0, 1e300, 0)), np.eye(3)))
        self.assertIsNone(frame_problem(la.rectangular_frame((1e-300, 0, 0), (0, 1e-300, 0)), np.eye(3)))


class RectangularRefusals(unittest.TestCase):
    """A3: one message each; a LocalAxesError (a PipelineError); never a NaN axis."""

    def refused(self, a, b):
        with self.assertRaises(LocalAxesError) as caught:
            la.rectangular_frame(a, b)
        self.assertIsInstance(caught.exception, PipelineError)
        return str(caught.exception)

    def test_each_cause_its_own_message(self):
        nan, inf = float("nan"), float("inf")
        texts = {
            "a zero": self.refused((0, 0, 0), (0, 1, 0)),
            "a nan": self.refused((nan, 0, 0), (0, 1, 0)),
            "b zero": self.refused((1, 0, 0), (0, 0, 0)),
            "b nan": self.refused((1, 0, 0), (0, nan, 0)),
            "parallel": self.refused((1, 2, 3), (2.5, 5, 7.5)),
        }
        self.assertEqual(texts["a zero"], la.R_A_ZERO_TEXT)
        self.assertEqual(texts["b zero"], la.R_B_ZERO_TEXT)
        self.assertEqual(texts["parallel"], la.R_PARALLEL_TEXT)
        self.assertTrue(texts["a nan"].startswith("point a is not finite"), texts["a nan"])
        self.assertTrue(texts["b nan"].startswith("point b is not finite"), texts["b nan"])
        self.assertEqual(len(set(texts.values())), 5)
        self.assertTrue(self.refused((inf, 0, 0), (0, 1, 0)).startswith("point a is not finite"))
        self.assertTrue(self.refused((1, 0, 0), (0, -inf, 0)).startswith("point b is not finite"))
        self.assertTrue(self.refused((10 ** 400, 0, 0), (0, 1, 0)).startswith("point a is not finite"))

    def test_zero_b_is_refused_before_the_angle(self):
        # C-3: 0/0 would give NaN axes; -0.0 is zero too
        self.assertEqual(self.refused((3, 4, 0), (0.0, -0.0, 0.0)), la.R_B_ZERO_TEXT)

    def test_parallel_and_antiparallel_within_the_limit(self):
        self.assertEqual(self.refused((1, 0, 0), (-4, 0, 0)), la.R_PARALLEL_TEXT)
        self.assertEqual(self.refused((1, 1, 1), (2, 2, 2)), la.R_PARALLEL_TEXT)
        self.assertEqual(self.refused((1, 0, 0), (1, 1e-10, 0)), la.R_PARALLEL_TEXT)
        self.assertEqual(self.refused((1, 0, 0), (-1, 1e-10, 0)), la.R_PARALLEL_TEXT)

    def test_malformed_points(self):
        for a in ((1, 0), (1, 0, 0, 0), "abc", (True, 0, 0), (1, "0", 0), None, np.zeros((3, 1))):
            with self.subTest(repr(a)):
                self.assertTrue(self.refused(a, (0, 1, 0)).startswith("point a must be three numbers"))

    def test_type_letters(self):
        for kind in ("r", "S", "rectangular", None):
            with self.subTest(kind), self.assertRaises(LocalAxesError):
                la.frame((kind, (1, 0, 0), (0, 1, 0)))


# ------------------------------------------------------------------- C2: cylindrical
class Cylindrical(unittest.TestCase):
    def test_hand_cases(self):
        for name, ((a, b, p), hand) in CYL.items():
            with self.subTest(name):
                self.assertIsNone(frame_problem(la.cylindrical_frame(a, b, p), hand))
                self.assertIsNone(frame_problem(la.frame(("C", a, b), p), hand))

    def test_many_node_form_row_by_row(self):
        """C-2: the frames of the hand nodes through the many-node form, each against its own hand."""
        frames = la.cylindrical_frames(A_T, B_T, [T1, T2, T3])
        self.assertEqual(frames.shape, (3, 3, 3))
        for k, hand in enumerate((HAND_T1, HAND_T2, HAND_T3)):
            with self.subTest(k):
                self.assertIsNone(frame_problem(frames[k], hand))
        frames = la.cylindrical_frames((0, 0, 0), (0, 0, 1), np.array([[8.0, 0, 5], [0, 8.0, 5]]))
        self.assertIsNone(frame_problem(frames[0], CYL["CZ1"][1]))
        self.assertIsNone(frame_problem(frames[1], CYL["CZ2"][1]))
        self.assertEqual(la.cylindrical_frames((0, 0, 0), (0, 0, 1), []).shape, (0, 3, 3))

    def test_t_is_never_clamped(self):
        # beyond b and behind a the radial direction is measured from the axis LINE (hand: T1, T2);
        # from the nearer end point it would not be at right angles to the axis
        Q = la.cylindrical_frame(A_T, B_T, T1)
        self.assertLessEqual(abs(float(Q[0] @ np.array(D_T))), TOL * S209)
        self.assertAlmostEqual(la.axis_distance(A_T, B_T, T1), S65, delta=TOL * 100)
        self.assertAlmostEqual(la.axis_distance(A_T, B_T, T2), S65, delta=TOL * 100)
        self.assertAlmostEqual(la.axis_distance(A_T, B_T, T3), S13585, delta=TOL * 1000)

    def test_frame_needs_a_point(self):
        with self.assertRaises(LocalAxesError):
            la.frame(("C", (0, 0, 0), (0, 0, 1)))

    def test_refusals(self):
        nan = float("nan")
        cases = {
            "a == b": ((1, 2, 3), (1, 2, 3), (5, 5, 5), la.C_SAME_TEXT),
            "a nan": ((nan, 0, 0), (0, 0, 1), (5, 5, 5), "axis point a is not finite"),
            "b inf": ((0, 0, 0), (0, float("inf"), 1), (5, 5, 5), "axis point b is not finite"),
            "node nan": ((0, 0, 0), (0, 0, 1), (5, nan, 5), "node is not finite"),
            "span": ((-1e308, 0, 0), (1e308, 0, 0), (0, 5, 0), la.C_SPAN_TEXT),
            "far node": ((0, 0, 0), (0, 0, 1), (1.5e308, 1.5e308, 0), "a node lies too far"),
        }
        for name, (a, b, p, text) in cases.items():
            with self.subTest(name):
                with self.assertRaises(LocalAxesError) as caught:
                    la.cylindrical_frame(a, b, p)
                self.assertTrue(str(caught.exception).startswith(text), str(caught.exception))
                with self.assertRaises(LocalAxesError):
                    la.cylindrical_frames(a, b, [p])


# ------------------------------------------------------------------- tau (A1)
def hand_tau(a, b, p):
    return 1e-4 * max(1.0, *(abs(c) for c in (*a, *b, *p)))


class OnAxis(unittest.TestCase):
    CASES = {
        # (a, b, a point on the axis, a unit radial direction at right angles to the axis)
        "floor S = 1 mm": ((0, 0, 0), (0, 0, 1), (0, 0, 0.5), (1, 0, 0)),
        "S from b": ((0, 0, -300), (0, 0, 2000), (0, 0, 700), (0, 1, 0)),
        "S from the node": (A_T, B_T, along(100.0), _v(R1, S65)),
    }

    def test_half_tau_refused_and_two_tau_accepted(self):
        for name, (a, b, foot, radial) in self.CASES.items():
            # tau at the foot point: the radial offsets below change no coordinate's size class here
            tau = hand_tau(a, b, foot)
            for factor, refused in ((0.5, True), (2.0, False)):
                p = tuple(foot[i] + factor * tau * radial[i] for i in range(3))
                self.assertAlmostEqual(hand_tau(a, b, p), tau, delta=tau * 1e-9)
                with self.subTest(name, factor=factor):
                    self.assertAlmostEqual(la.on_axis_tolerance(a, b, p), tau, delta=tau * 1e-9)
                    if refused:
                        with self.assertRaises(LocalAxesError) as caught:
                            la.cylindrical_frame(a, b, p)
                        self.assertIn("closer than the tolerance", str(caught.exception))
                    else:
                        Q = la.cylindrical_frame(a, b, p)
                        self.assertLessEqual(np.max(np.abs(Q[0] - np.array(radial))), 1e-6)

    def test_values_of_tau(self):
        self.assertEqual(la.on_axis_tolerance((0, 0, 0), (0, 0, 1), (0.1, 0, 0.5)), 1e-4)
        self.assertAlmostEqual(la.on_axis_tolerance((0, 0, -300), (0, 0, 2000), (0, 0.4, 700)), 0.2,
                               delta=1e-15)
        self.assertAlmostEqual(la.on_axis_tolerance(A_T, B_T, along(100.0)), 0.1202, delta=1e-15)

    def test_r_equal_to_tau_is_not_refused(self):
        Q = la.cylindrical_frame((0, 0, 0), (0, 0, 1), (1e-4, 0, 0.5))
        self.assertIsNone(frame_problem(Q, np.eye(3)))

    def test_on_and_float_noise_nodes_are_refused_never_nan(self):
        noisy = tuple(A_T[i] + 0.37 * D_T[i] for i in range(3))     # on the axis up to rounding
        for p in ((0, 0, 3), (0, 0, -40)):
            with self.subTest(p), self.assertRaises(LocalAxesError):
                la.cylindrical_frame((0, 0, 0), (0, 0, 1), p)
        self.assertLess(la.axis_distance(A_T, B_T, noisy), 1e-12)
        with self.assertRaises(LocalAxesError):
            la.cylindrical_frame(A_T, B_T, noisy)
        with self.assertRaises(LocalAxesError) as caught:
            la.cylindrical_frames(A_T, B_T, [T1, noisy, T2, A_T])
        self.assertIn("(2 of the 4 node(s) given are this close.)", str(caught.exception))


# ------------------------------------------------------------------- C3 and A2: vectors
class Vectors(unittest.TestCase):
    def assertRows(self, got, hand):
        got = np.asarray(got, dtype=float)
        hand = np.asarray(hand, dtype=float)
        self.assertEqual(got.shape, hand.shape)
        self.assertLessEqual(np.max(np.abs(got - hand)), 1e-12 * max(1.0, float(np.max(np.abs(hand)))))

    def test_single_vectors(self):
        q30 = la.rectangular_frame(*RECT["R30"][0])
        q4 = la.rectangular_frame(*RECT["R4"][0])
        qz2 = la.cylindrical_frame(*CYL["CZ2"][0])
        qt1 = la.cylindrical_frame(*CYL["T1"][0])
        self.assertRows(la.to_local(q30, (100, 0, 0)), (50 * math.sqrt(3), -50, 0))
        self.assertRows(la.to_global(q30, (100, 0, 0)), (50 * math.sqrt(3), 50, 0))
        self.assertRows(la.to_local(q4, (3, 6, 9)), (6, 3, 9))
        self.assertRows(la.to_global(q4, (6, 3, 9)), (3, 6, 9))
        self.assertRows(la.to_global(q4, (3, 0, -3)), (3, -3, 0))
        self.assertRows(la.to_local(qz2, (1, 2, 3)), (2, -1, 3))
        self.assertRows(la.to_local(qt1, (11, -3, 12)), (S65, 0, S209))
        self.assertRows(la.to_global(qt1, (0, S13585, 0)), R2)

    def test_many_vectors_stacked_each_row_against_its_own_hand_value(self):
        """A2 (C-2): a form transposed in both directions would pass the round trip; these rows
        would not (Q30 and Q4 are not symmetric)."""
        q30 = la.rectangular_frame(*RECT["R30"][0])
        self.assertRows(la.to_local(q30, [[100, 0, 0], [0, 0, 7], [1, 1, 0]]),
                        [[50 * math.sqrt(3), -50, 0], [0, 0, 7], [C30 + S30, C30 - S30, 0]])
        self.assertRows(la.to_global(q30, [[100, 0, 0], [0, 0, 7]]), [[50 * math.sqrt(3), 50, 0], [0, 0, 7]])
        q4 = la.rectangular_frame(*RECT["R4"][0])
        self.assertRows(la.to_local(q4, np.array([[3.0, 6, 9], [6, -3, 6]])), [[6, 3, 9], [9, 0, 0]])
        self.assertRows(la.to_global(q4, [[6, 3, 9], [3, 0, -3], [9, 0, 0]]), [[3, 6, 9], [3, -3, 0], [6, -3, 6]])
        self.assertEqual(la.to_local(q4, np.zeros((0, 3))).shape, (0, 3))

    def test_one_frame_per_node_stacked(self):
        frames = la.cylindrical_frames(A_T, B_T, [T1, T2, T3])
        self.assertRows(la.to_local(frames, [[11, -3, 12], R2, _neg(R1)]),
                        [[S65, 0, S209], [0, -S13585, 0], [0, S65, 0]])
        self.assertRows(la.to_global(frames, [[S65, 0, S209], [0, -S13585, 0], [0, S65, 0]]),
                        [[11, -3, 12], R2, _neg(R1)])

    def test_round_trip_on_random_vectors(self):
        rng = np.random.default_rng(722)
        frames = [la.rectangular_frame(*ab) for ab, _ in RECT.values()]
        frames += [la.cylindrical_frame(*abp) for abp, _ in CYL.values()]
        frames += [la.rectangular_frame(rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)) for _ in range(20)]
        for k, Q in enumerate(frames):
            V = rng.uniform(-1, 1, (50, 3))
            with self.subTest(k):
                self.assertLessEqual(np.max(np.abs(la.to_global(Q, la.to_local(Q, V)) - V)), 1e-12)
                self.assertLessEqual(np.max(np.abs(la.to_local(Q, la.to_global(Q, V)) - V)), 1e-12)
                for v in V[:5]:
                    self.assertLessEqual(np.max(np.abs(la.to_global(Q, la.to_local(Q, v)) - v)), 1e-12)
        stack = la.cylindrical_frames(A_T, B_T, [along(s) + np.array(R1) * w for s, w in
                                                  ((0.2, 1.0), (1.7, -3.0), (-2.0, 0.5))])
        V = rng.uniform(-1, 1, (3, 3))
        self.assertLessEqual(np.max(np.abs(la.to_global(stack, la.to_local(stack, V)) - V)), 1e-12)

    def test_shapes_that_do_not_fit_are_refused(self):
        Q = np.eye(3)
        for v in ((1, 2), [[1, 2, 3, 4]], np.zeros((2, 2, 3))):
            with self.subTest(repr(v)), self.assertRaises(LocalAxesError):
                la.to_local(Q, v)
        with self.assertRaises(LocalAxesError):
            la.to_global(np.zeros((2, 3, 3)), np.zeros((3, 3)))


# ------------------------------------------------------------------- C5: must fail
class MustFailSwappedAxes(unittest.TestCase):
    """C5: with x' and y' swapped (det -1) the hand check finds EVERY hand case wrong."""

    def test_swapped_frames_fail_every_hand_case(self):
        built = {name: la.rectangular_frame(*ab) for name, (ab, _) in RECT.items()}
        built.update({name: la.cylindrical_frame(*abp) for name, (abp, _) in CYL.items()})
        hands = {name: hand for name, (_, hand) in {**RECT, **CYL}.items()}
        self.assertEqual(len(built), 15)
        for name, Q in built.items():
            with self.subTest(name):
                self.assertIsNone(frame_problem(Q, hands[name]))
                swapped = Q[[1, 0, 2]]
                self.assertAlmostEqual(float(np.linalg.det(swapped)), -1.0, delta=TOL)
                self.assertIsNotNone(frame_problem(swapped, hands[name]))
                self.assertGreater(float(np.max(np.abs(swapped - np.asarray(hands[name], dtype=float)))), 0.5)


# ------------------------------------------------------------------- C4: node rules
#   A tube about the z axis: bore radius 10 from z = 0 to z = 50; the end faces share the rim nodes.
COORDS = {
    1: (10, 0, 0), 2: (0, 10, 0), 3: (-10, 0, 0),          # bore rim at z = 0 (also in END0)
    4: (10, 0, 50), 5: (0, 10, 50), 6: (-10, 0, 50),       # bore rim at z = 50 (also in END50)
    7: (20, 0, 0), 8: (0, 20, 0), 9: (20, 0, 50),
    20: (0, 0, 0), 22: (5, 0, 0),                          # a solid end face crossing the axis
}
HALF_TAU, TWO_TAU = 0.5e-4 * 50, 2e-4 * 50                 # tau = 1e-4 x max(1, 50) at these nodes
COORDS[21] = (HALF_TAU, 0, 0)
COORDS[23] = (0, TWO_TAU, 0)
TAGS = {
    "BORE": [1, 2, 3, 4, 5, 6],
    "END0": [1, 2, 3, 7, 8],
    "END50": [4, 5, 6, 9],
    "SHAFT": [20, 21, 22, 23],
    "EMPTY": [],
    "FAR": [100, 101],                                     # no coordinates
}
SYSTEMS = {
    "CYL": ("C", (0, 0, 0), (0, 0, 50)),
    "ROT": ("R", (C30, S30, 0), (-S30, C30, 0)),
    "ALIGNED": ("R", (1, 0, 0), (0, 1, 0)),
}


def conflicts(entries, systems=SYSTEMS, tags=TAGS, coords=COORDS):
    return la.node_conflicts(tags, coords, systems, entries)


def summary(found):
    return [(c.kind, c.tags, c.systems, c.node_count, c.example_node) for c in found]


class NodeRules(unittest.TestCase):
    def test_must_fail_bore_cylindrical_end_held_in_global_x(self):
        found = conflicts([("BORE", "CYL", [1]), ("END0", None, [1])])
        self.assertEqual(summary(found), [("mixed_global", ("BORE", "END0"), ("CYL", None), 3, 1)])
        self.assertEqual(found[0].entries, (0, 1))
        for words in ("'BORE'", "'END0'", "'CYL'", "dof [1]", "share 3 node(s)", "Nothing is converted"):
            self.assertIn(words, found[0].message)

    def test_global_entry_of_one_or_two_dofs(self):
        for dofs in ([2], [3], [1, 2], [2, 3]):
            with self.subTest(dofs):
                self.assertEqual(summary(conflicts([("BORE", "CYL", [1]), ("END50", None, dofs)])),
                                 [("mixed_global", ("BORE", "END50"), ("CYL", None), 3, 4)])

    def test_nothing_converted_a_global_dof_parallel_to_a_local_axis(self):
        # ALIGNED has x' = global x exactly; the global x hold is still a conflict (D-13)
        self.assertEqual(summary(conflicts([("END0", "ALIGNED", [1]), ("BORE", None, [1])])),
                         [("mixed_global", ("END0", "BORE"), ("ALIGNED", None), 3, 1)])

    def test_global_entry_holding_all_three_dofs_is_frame_free(self):
        self.assertEqual(conflicts([("BORE", "CYL", [1]), ("END0", None, [1, 2, 3])]), [])
        self.assertEqual(conflicts([("BORE", "CYL", [1, 2, 3]), ("END0", None, [3, 1, 2])]), [])

    def test_driven_global_entry_is_a_conflict_even_with_three_dofs(self):
        found = conflicts([("BORE", "CYL", [1]), ("END0", None, [1, 2, 3], True)])
        self.assertEqual(summary(found), [("mixed_global", ("BORE", "END0"), ("CYL", None), 3, 1)])
        self.assertIn("dof [1, 2, 3] with a value", found[0].message)
        self.assertEqual(conflicts([("BORE", "CYL", [1], True), ("END0", None, [1, 2, 3], False)]), [])

    def test_two_systems(self):
        found = conflicts([("BORE", "CYL", [1]), ("END0", "ROT", [3])])
        self.assertEqual(summary(found), [("two_systems", ("BORE", "END0"), ("CYL", "ROT"), 3, 1)])
        self.assertIn("last *TRANSFORM", found[0].message)

    def test_one_tag_in_two_systems(self):
        """N-3: no grouping by tag hides it."""
        self.assertEqual(summary(conflicts([("BORE", "CYL", [1]), ("BORE", "ROT", [2])])),
                         [("two_systems", ("BORE", "BORE"), ("CYL", "ROT"), 6, 1)])

    def test_one_tag_local_and_global(self):
        """N-3: a bore held radially in CYL and also in global z."""
        self.assertEqual(summary(conflicts([("BORE", "CYL", [1]), ("BORE", None, [3])])),
                         [("mixed_global", ("BORE", "BORE"), ("CYL", None), 6, 1)])

    def test_one_system_shared_nodes_no_conflict(self):
        self.assertEqual(conflicts([("BORE", "CYL", [1]), ("END0", "CYL", [3]), ("END50", "CYL", [2])]), [])

    def test_global_only_and_apart(self):
        self.assertEqual(conflicts([("END0", None, [1]), ("END50", None, [2])]), [])
        self.assertEqual(conflicts([("END0", "ROT", [1]), ("END50", "CYL", [1]), ("BORE", None, [3])])[0].tags,
                         ("END0", "BORE"))
        self.assertEqual(conflicts([("END0", "ROT", [1]), ("END50", "ALIGNED", [2])]), [])
        self.assertEqual(conflicts([]), [])
        self.assertEqual(conflicts([("EMPTY", "CYL", [1]), ("EMPTY", None, [2])]), [])

    def test_on_axis_half_tau_conflicts_two_tau_does_not(self):
        found = conflicts([("SHAFT", "CYL", [1])])
        self.assertEqual(summary(found), [("on_axis", ("SHAFT",), ("CYL",), 2, 20)])
        self.assertIn("closer to the axis than the tolerance", found[0].message)
        self.assertIn("0.005 mm", found[0].message)          # tau = 1e-4 x 50 at node 20
        # without nodes 20 and 21 nothing is close
        tags = {**TAGS, "SHAFT": [22, 23]}
        self.assertEqual(conflicts([("SHAFT", "CYL", [1])], tags=tags), [])

    def test_float_noise_on_axis_node(self):
        coords = {1: tuple(0.37 * c for c in D_T), 2: T1}
        coords[1] = tuple(A_T[i] + coords[1][i] for i in range(3))
        found = la.node_conflicts({"N": [1, 2]}, coords, {"T": ("C", A_T, B_T)}, [("N", "T", [2])])
        self.assertEqual(summary(found), [("on_axis", ("N",), ("T",), 1, 1)])

    def test_rectangular_nodes_need_no_coordinates(self):
        self.assertEqual(conflicts([("FAR", "ROT", [1])]), [])

    def test_merged_and_ordered(self):
        entries = [("BORE", "CYL", [1]), ("END0", "ROT", [1]), ("BORE", "CYL", [2]),
                   ("SHAFT", "CYL", [3]), ("END50", None, [3]), ("END0", None, [2])]
        found = conflicts(entries)
        self.assertEqual([c.kind for c in found], ["two_systems", "on_axis", "mixed_global", "mixed_global",
                                                   "mixed_global"])
        self.assertEqual(found[0].entries, (0, 1, 2))
        self.assertEqual(found[0].node_count, 3)
        self.assertEqual([(c.tags, c.node_count) for c in found[2:]],
                         [(("BORE", "END50"), 3), (("BORE", "END0"), 3), (("END0", "END0"), 5)])
        self.assertEqual(conflicts(entries), found)                       # deterministic

    def test_refusals(self):
        cases = {
            "tag in another case": ([("bore", "CYL", [1])], "names the tag 'bore', which has no node set"),
            "missing tag": ([("NOPE", None, [1]), ("BORE", "CYL", [1])], "names the tag 'NOPE'"),
            "unknown system": ([("BORE", "XYZ", [1])], "names the system 'XYZ', which is not defined"),
            "no coordinates": ([("FAR", "CYL", [1])], "node 100 of tag 'FAR'"),
            "dof 4": ([("BORE", "CYL", [4])], "dofs must be"),
            "no dofs": ([("BORE", "CYL", [])], "dofs must be"),
            "bool dof": ([("BORE", "CYL", [True])], "dofs must be"),
            "driven word": ([("BORE", None, [1], "yes")], "driven must be"),
            "short entry": ([("BORE", "CYL")], "must be (tag"),
        }
        for name, (entries, words) in cases.items():
            with self.subTest(name):
                with self.assertRaises(LocalAxesError) as caught:
                    conflicts(entries)
                self.assertIn(words, str(caught.exception))

    def test_a_refused_system_names_itself(self):
        with self.assertRaises(LocalAxesError) as caught:
            conflicts([("BORE", None, [1])], systems={**SYSTEMS, "BAD": ("R", (0, 0, 0), (0, 1, 0))})
        self.assertEqual(str(caught.exception), f"local axes system 'BAD': {la.R_A_ZERO_TEXT}")
        with self.assertRaises(LocalAxesError) as caught:
            conflicts([], systems={"AX": ("C", (1, 1, 1), (1, 1, 1))})
        self.assertEqual(str(caught.exception), f"local axes system 'AX': {la.C_SAME_TEXT}")


class CouplingFaceRule(unittest.TestCase):
    """G7.2.2.c (PLAN.md E4, Amendment A2 N-3): a node of a local entry on the face of a force (the
    force tag's whole node set) is a conflict of the kind coupling_face; a global entry on the same
    face is not judged by this rule (it has no *TRANSFORM)."""

    def test_local_tag_touching_a_force_face(self):
        found = la.node_conflicts(TAGS, COORDS, SYSTEMS, [("BORE", "CYL", [1])], coupling_faces={"END0": TAGS["END0"]})
        self.assertEqual(summary(found), [("coupling_face", ("BORE", "END0"), ("CYL", None), 3, 1)])
        self.assertEqual(found[0].entries, (0,))
        for words in ("'BORE'", "'END0'", "'CYL'", "shares 3 node(s)", "distributing coupling",
                      "Put the force on another face"):
            self.assertIn(words, found[0].message)

    def test_apart_or_global_is_no_conflict(self):
        self.assertEqual(la.node_conflicts(TAGS, COORDS, SYSTEMS, [("END50", "ROT", [1])],
                                           coupling_faces={"END0": TAGS["END0"]}), [])
        self.assertEqual(la.node_conflicts(TAGS, COORDS, SYSTEMS, [("BORE", None, [1, 2, 3])],
                                           coupling_faces={"END0": TAGS["END0"]}), [])
        self.assertEqual(la.node_conflicts(TAGS, COORDS, SYSTEMS, [("BORE", "CYL", [1])]), [])

    def test_last_in_the_order_of_kinds(self):
        found = la.node_conflicts(TAGS, COORDS, SYSTEMS, [("BORE", "CYL", [1]), ("END0", None, [1])],
                                  coupling_faces={"END50": TAGS["END50"]})
        self.assertEqual([c.kind for c in found], ["mixed_global", "coupling_face"])
        self.assertEqual(found[1].tags, ("BORE", "END50"))

    def test_refused_faces(self):
        for faces, words in (([1, 2], "the coupling faces must be a mapping"),
                             ({"": [1]}, "named by its force tag"),
                             ({"F": "12"}, "the coupling face of tag 'F' must be a list of node ids"),
                             ({"F": [1.5]}, "the coupling face of tag 'F' holds 1.5")):
            with self.subTest(faces=faces):
                with self.assertRaises(LocalAxesError) as caught:
                    la.node_conflicts(TAGS, COORDS, SYSTEMS, [("BORE", "CYL", [1])], coupling_faces=faces)
                self.assertIn(words, str(caught.exception))


# ------------------------------------------------------------------- the source and C6
class Source(unittest.TestCase):
    BARRED = ("pygccx", "gmsh", "tagging", "viewing", "meshing", "solving.pygccx_builder")

    def test_imports(self):
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "a relative import")
                imported.add(node.module)
        self.assertEqual(imported, {"__future__", "math", "numbers", "collections.abc", "dataclasses", "typing",
                                    "numpy", "core.logging_setup"})

    def test_importing_it_loads_no_barred_module(self):
        code = ("import sys; import solving.local_axes; "
                f"barred = {self.BARRED!r}; "
                "print(sorted(m for m in sys.modules if m in barred or m.split('.')[0] in barred))")
        done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "[]")

    def test_the_docstring_quotes_the_manual_with_its_source(self):
        doc = " ".join(la.__doc__.split())
        for words in ("A rectangular system is defined by specifying a point a on the local X' axis and a point "
                      "b belonging to the X'-Y' plane but not on the X' axis. A right hand system is assumed",
                      "When using a cylindrical system two points a and b on the axis must be given. The X' "
                      "axis is in radial direction, the Z' axis in axial direction from point a to point b, and "
                      "Y' is in tangential direction such that X'-Y'-Z' is a right hand system",
                      "https://www.feacluster.com/CalculiX/ccx_2.18/doc/ccx/node342.html"):
            self.assertIn(words, doc)

    def test_constants(self):
        self.assertEqual((la.PARALLEL_LIMIT_RAD, la.ON_AXIS_RELATIVE, la.ON_AXIS_SCALE_FLOOR_MM), (1e-9, 1e-4, 1.0))
        self.assertEqual(la.SYSTEM_TYPES, ("R", "C"))
        # ("two_systems", "on_axis", "mixed_global") before G7.2.2.c added coupling_face (its PLAN.md E4)
        self.assertEqual(la.CONFLICT_KINDS, ("two_systems", "on_axis", "mixed_global", "coupling_face"))


if __name__ == "__main__":
    unittest.main()
