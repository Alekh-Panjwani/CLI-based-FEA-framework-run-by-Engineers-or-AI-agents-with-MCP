"""
G8.2.2.e: the force and moment balance at each output time of a load history
(postprocessing.equilibrium.check_history_equilibrium), the driven-value check, and the floor
and zero-time inputs of check_equilibrium.

Pure: nothing is meshed or solved. Every case is built by hand in two node layouts of the held
face x = 0 of the 400 x 20 x 20 mm beam: T (9 nodes: corners, edge mid-points and centre, as a
C3D10 face) and H (the 4 corners, as a C3D8 face); the loaded face x = 400 carries its applied
share and one unheld node (200, 10, 10) carries (123, -456, 789) N, neither of which may change a
verdict. The cases C0-C4, the faults and the floor rows are those of the leaf's case annex
(AGENTS/runs/designer-20261228-0017/G8.2.2.e/PLAN_CASES.md). The curves are written here so that
their factors at the output times equal the hand table there (:15); every expected value is a hand
sum of nominal x those HAND factors, typed below, never taken from core.load_curves.

Exact reactions on a held face of N nodes, c = (0, 10, 10), d_i = r_i - c, R = -A(t), Q = -M(t),
C = Q - c x R: F_i = R / N + C_x / S_yz (0, -d_iz, d_iy) + (C_y d_iz / S_z - C_z d_iy / S_y, 0, 0).

Run with:
    python -m unittest tests.test_history_equilibrium_g822e -v
"""

import re
import unittest

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import equilibrium as eq

CENTRE = np.array([0.0, 10.0, 10.0])
FREE_FORCE = (123.0, -456.0, 789.0)

# ---- hand factor tables (PLAN_CASES.md:15) ----------------------------------------------------
H1_TIMES = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
H1_P = [0.0, 2.121320343559643, 3.0, 2.121320343559643, 0.0, 0.0, 0.0]
H1_W = [0.1, 0.9, 0.1, -0.7, 0.1, 0.9, 0.1]
C0_TIMES = [0.25, 0.5, 0.75, 1.0]
C0_P = [0.0, 3.0, 0.0, 0.0]
H2_TIMES = [0.5, 1.0, 1.5, 2.0]
H2_F = [0.25, 0.5, 0.75, 1.0]
H3_TIMES = [2.0, 3.5, 4.0, 6.0, 8.0, 10.0]
H3_F = [0.0, -1.0, -0.888888888888889, -0.444444444444444, 0.0, 0.0]

# curves whose factors at those times are the hand tables (half sine 3 sin(pi (t - .25) / .5) on
# [.25, .75); sine .1 + .8 sin(4 pi (t - .25)) from .25, peaks at .375, .625, .875; table t / 2;
# triangle 0 at 2, -1 at 3.5, 0 at 8)
PULSE = {"shape": "half_sine", "start": 0.25, "duration": 0.5, "value": 3.0}
WAVE = {"shape": "sine", "amplitude": 0.8, "frequency": 2.0, "start": 0.25, "mean": 0.1}
TAB = {"shape": "table", "points": [[0.0, 0.0], [2.0, 1.0]]}
TRI = {"shape": "triangular", "start": 2.0, "duration": 6.0, "value": -1.0, "peak_at": 0.25}

# ---- nominal values (PLAN_CASES.md:9-13, :16) -------------------------------------------------
F_A = np.array([0.0, -500.0, 0.0])               # C2 force a, pilot (400, 10, 10)
M_A = np.array([5000.0, 0.0, -200000.0])
F_B = np.array([0.0, 0.0, 200.0])                # C2 force b, pilot (400, 30, 10), offset (0, 20, 0)
M_B = np.array([6000.0, -80000.0, 0.0])
M_C0 = np.array([10000.0, 0.0, -200000.0])       # C0 force (0, -500, 0) at pilot (400, 10, 20)
W = np.array([0.0, -12.5568, 0.0])               # C3 weight
M_W = np.array([125.568, 0.0, -2511.36])         # centroid (200, 10, 10) x W
SUM_G = np.array([0.0, -0.15696, 0.0])           # C3 gravity load on the held nodes, W / 80
M_C3 = np.array([5125.568, 0.0, -202511.36])     # C3 nominal moment, force and weight
DRIVE = 60.3125                                  # C4 reaction per unit factor, N


class Layout:
    """The nodes of one layout: held face 1..N at x = 0, loaded face 101.. at x = 400, node 999."""

    def __init__(self, kind):
        values = (0.0, 20.0) if kind == "H" else (0.0, 10.0, 20.0)
        points = [(y, z) for y in values for z in values]
        self.kind, self.n = kind, len(points)
        self.fixed = list(range(1, self.n + 1))
        self.loaded = list(range(101, 101 + self.n))
        self.node_ids = np.array(self.fixed + self.loaded + [999])
        self.coords = np.array([(0.0, y, z) for y, z in points] + [(400.0, y, z) for y, z in points]
                               + [(200.0, 10.0, 10.0)])
        self.node_sets = {"FIXED_END": list(self.fixed), "LOAD_FACE": list(self.loaded)}
        self.d = self.coords[:self.n] - CENTRE
        self.s_y = float((self.d[:, 1] ** 2).sum())
        self.s_z = float((self.d[:, 2] ** 2).sum())

    def held(self, applied, moment):
        r = -np.asarray(applied, dtype=float)
        q = -np.asarray(moment, dtype=float)
        cc = q - np.cross(CENTRE, r)
        out = np.zeros((self.n, 3))
        for i, (_, dy, dz) in enumerate(self.d):
            out[i] = r / self.n + cc[0] / (self.s_y + self.s_z) * np.array([0.0, -dz, dy])
            out[i, 0] += cc[1] * dz / self.s_z - cc[2] * dy / self.s_y
        return out

    def couple(self, delta_y, c_y):
        """A net y force delta_y even over the held nodes and a pure couple C_y (F_x = C_y d_z / S_z)."""
        out = np.zeros((self.n, 3))
        out[:, 1] = delta_y / self.n
        out[:, 0] = c_y * self.d[:, 2] / self.s_z
        return out

    def frame(self, applied, moment=(0.0, 0.0, 0.0), *, held_extra=None, held=None,
              load_face=None, displacement=None):
        forces = np.zeros((len(self.node_ids), 3))
        forces[:self.n] = self.held(applied, moment) if held is None else held
        if held_extra is not None:
            forces[:self.n] += held_extra
        forces[self.n:2 * self.n] = (np.asarray(applied, dtype=float) / self.n
                                     if load_face is None else load_face)
        forces[-1] = FREE_FORCE
        disp = np.zeros_like(forces) if displacement is None else displacement
        return {"node_ids": self.node_ids.copy(), "coordinates": self.coords.copy(),
                "nodal_force": forces, "displacement": disp}

    def gravity_metadata(self):
        """build_metadata["gravity"] in the shape of solving/pygccx_builder._gravity_metadata."""
        share = (SUM_G / self.n).tolist()
        return {"direction": [0.0, -1.0, 0.0], "g": 9810.0, "rho": 8.0e-9, "volume": 160000.0,
                "centroid": [200.0, 10.0, 10.0], "weight": W.tolist(),
                "element_types": ["C3D10" if self.kind == "T" else "C3D8"], "n_elements": 1,
                "constrained_node_loads": {str(n): list(share) for n in self.fixed}}

    def gravity_on_held(self, factor):
        return np.tile(SUM_G / self.n * factor, (self.n, 1))


LAYOUTS = (Layout("T"), Layout("H"))


def meta_force(vector, pilot, offset=None):
    """A force load of build_metadata["loads"], as solving/pygccx_builder.py writes it (no "type",
    target upper case, no curve key)."""
    entry = {"target": "LOAD_FACE", "vector": [float(v) for v in vector], "pilot_node": 500,
             "pilot_position": [float(v) for v in pilot]}
    if offset is not None:
        entry["offset"] = [float(v) for v in offset]
        entry["applied_moment"] = [float(v) for v in np.cross(offset, vector)]
    return entry


def meta_pressure(target, magnitude):
    return {"target": target, "type": "pressure", "magnitude": float(magnitude)}


FIXED = {"target": "fixed_end", "dof": [1, 2, 3]}
TAGS = {"LOAD_FACE": {"members": [{"centroid": [400.0, 10.0, 10.0], "size": 400.0,
                                   "direction": [1.0, 0.0, 0.0]}]},
        "SIDES": {"members": [{"centroid": [200.0, 20.0, 10.0], "size": 8000.0,
                               "direction": [0.0, 1.0, 0.0]}]}}


def case_c0():
    return dict(curves={"pulse": PULSE}, history={"duration": 1.0, "output_count": 4},
                loads=[{"target": "load_face", "type": "force", "vector": [0, -500, 0],
                        "offset": [0, 0, 10], "curve": "pulse"}],
                metadata_loads=[meta_force(F_A, (400, 10, 20), offset=(0, 0, 10))],
                constraints=[FIXED])


def case_c1():
    return dict(curves={"pulse": PULSE, "wave": WAVE}, history={"duration": 1.0, "output_count": 4},
                loads=[{"target": "load_face", "vector": [0, -500, 0], "curve": "pulse"},
                       {"target": "load_face", "type": "pressure", "magnitude": 2.5, "curve": "wave"},
                       {"target": "sides", "type": "pressure", "magnitude": 0.1}],
                metadata_loads=[meta_force(F_A, (400, 10, 10)), meta_pressure("LOAD_FACE", 2.5),
                                meta_pressure("SIDES", 0.1)],
                constraints=[FIXED], manifest_tags=TAGS)


def case_c2():
    return dict(curves={"pulse": PULSE, "wave": WAVE}, history={"duration": 1.0, "output_count": 4},
                loads=[{"target": "load_face", "type": "force", "vector": [0, -500, 0], "curve": "pulse"},
                       {"target": "load_face", "type": "force", "vector": [0, 0, 200],
                        "offset": [0, 20, 0], "curve": "wave"}],
                metadata_loads=[meta_force(F_A, (400, 10, 10)),
                                meta_force(F_B, (400, 30, 10), offset=(0, 20, 0))],
                constraints=[FIXED])


def case_c3(layout):
    return dict(curves={"tab": TAB}, history={"duration": 2.0, "output_count": 4},
                loads=[{"target": "load_face", "type": "force", "vector": [0, -500, 0], "curve": "tab"}],
                metadata_loads=[meta_force(F_A, (400, 10, 10))], constraints=[FIXED],
                gravity_spec={"direction": [0, -1, 0], "g": 9810.0, "curve": "tab"},
                gravity_metadata=layout.gravity_metadata())


def case_c4():
    return dict(curves={"tri": TRI}, history={"duration": 10.0, "output_count": 5},
                loads=[], metadata_loads=[],
                constraints=[FIXED, {"target": "load_face", "dof": [2], "value": 0.5, "curve": "tri"}])


# ---- hand values per time ---------------------------------------------------------------------
def c0_hand(k):
    return C0_P[k] * F_A, C0_P[k] * M_C0


def c1_hand(k):
    return np.array([-1000.0 * H1_W[k], -500.0 * H1_P[k] - 800.0, 0.0]), np.zeros(3)


def c2_hand(k, a_factor=None, b_factor=None):
    p = H1_P[k] if a_factor is None else a_factor
    w = H1_W[k] if b_factor is None else b_factor
    return p * F_A + w * F_B, p * M_A + w * M_B


def c3_hand(k, gravity_factor=None):
    f = H2_F[k]
    g = f if gravity_factor is None else gravity_factor
    return f * F_A + g * W, f * M_A + g * M_W


def frames_c0(layout, hand=c0_hand, count=4, extra=None):
    out = []
    for k in range(count):
        applied, moment = hand(k)
        out.append(layout.frame(applied, moment, held_extra=(extra or {}).get(k)))
    return out


def frames_c1(layout, hand=c1_hand):
    return [layout.frame(*hand(k)) for k in range(7)]


def frames_c2(layout, hand=c2_hand):
    return [layout.frame(*hand(k)) for k in range(7)]


def frames_c3(layout, hand=c3_hand, printed_gravity=None):
    out = []
    for k in range(4):
        applied, moment = hand(k)
        g = H2_F[k] if printed_gravity is None else printed_gravity
        out.append(layout.frame(applied, moment, held_extra=layout.gravity_on_held(g)))
    return out


def frame_c4(layout, factor, reaction_factor=None, uy=None):
    """C4 at one time: FIXED_END -60.3125 f in y, LOAD_FACE +60.3125 f in y (its only held dof)
    and 7 N in x (not held); driven nodes u = (-0.003 f, 0.5 f, 0.002 f), or u_y = uy."""
    r = factor if reaction_factor is None else reaction_factor
    held = np.zeros((layout.n, 3))
    held[:, 1] = -DRIVE * r / layout.n
    load_face = np.zeros((layout.n, 3))
    load_face[:, 1] = DRIVE * r / layout.n
    load_face[:, 0] = 7.0
    disp = np.zeros((len(layout.node_ids), 3))
    disp[layout.n:2 * layout.n] = (-0.003 * factor, 0.5 * factor if uy is None else uy, 0.002 * factor)
    return layout.frame((0.0, 0.0, 0.0), held=held, load_face=load_face, displacement=disp)


def frames_c4(layout):
    return [frame_c4(layout, f) for f in H3_F]


def run(layout, case, frames):
    return eq.check_history_equilibrium(frames, node_sets=layout.node_sets, **case)


def time_lines(text):
    return [line for line in text.splitlines() if line.startswith("t = ")]


def failing_times(result):
    return [row.time for row in result.rows if not row.balanced]


class FixtureTests(unittest.TestCase):
    def test_the_hand_reactions_carry_exactly_the_applied_load_and_moment(self):
        for layout in LAYOUTS:
            applied, moment = np.array([3.0, -1060.66, 180.0]), np.array([16006.6, -72000.0, -424264.07])
            forces = layout.held(applied, moment)
            np.testing.assert_allclose(forces.sum(axis=0), -applied, atol=1e-9)
            np.testing.assert_allclose(np.cross(layout.coords[:layout.n], forces).sum(axis=0), -moment,
                                       atol=1e-7)


class ExactCasesTests(unittest.TestCase):
    """E1 and E2: the values the check forms equal the hand sums within 1e-9 x the peak, and every
    exact case balances at every time, zero times included, on T and H."""

    def assert_passes(self, result, times):
        self.assertEqual(len(result.rows), len(times))
        np.testing.assert_allclose(result.times, times, rtol=0, atol=1e-12)
        self.assertTrue(all(row.balanced for row in result.rows))
        self.assertNotIn("DOES NOT BALANCE", result.text)
        self.assertFalse(eq.equilibrium_failed(result.text))
        self.assertEqual(eq.equilibrium_banner(result.text), "")
        self.assertFalse(result.balance_failed)
        lines = time_lines(result.text)
        self.assertEqual(len(lines), len(times))                   # one verdict line per time
        for line in lines:
            self.assertRegex(line, r"^t = \S+: BALANCED \(")
        self.assertEqual(result.text.count("EQUILIBRIUM OF A LOAD HISTORY"), 1)
        self.assertNotIn("\nEQUILIBRIUM\n", result.text)           # no full block when all balance

    def assert_values(self, result, hand, moment=True):
        peak_force = max(float(np.linalg.norm(hand(k)[0])) for k in range(len(result.rows)))
        peak_moment = max(float(np.linalg.norm(hand(k)[1])) for k in range(len(result.rows)))
        for k, row in enumerate(result.rows):
            applied, applied_moment = hand(k)
            np.testing.assert_allclose(row.applied, applied, rtol=0, atol=1e-9 * peak_force)
            if moment:
                np.testing.assert_allclose(row.applied_moment, applied_moment, rtol=0,
                                           atol=1e-9 * peak_moment)
            else:
                self.assertIsNone(row.applied_moment)

    def test_c0_zero_times_and_moment(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                result = run(layout, case_c0(), frames_c0(layout))
                self.assert_passes(result, C0_TIMES)
                self.assert_values(result, c0_hand)
                for k, row in enumerate(result.rows):
                    self.assertAlmostEqual(row.load_factors[0], C0_P[k], delta=1e-12)
                self.assertAlmostEqual(result.floor_force, 0.015, delta=1e-12)
                self.assertAlmostEqual(result.floor_moment, 6.0075, delta=1e-4)
                row = result.rows[1]                                   # t = 0.5
                self.assertAlmostEqual(row.force_tolerance, 7.5, delta=1e-9)
                self.assertAlmostEqual(row.moment_tolerance, 3003.75, delta=0.01)
                for k in (0, 2, 3):                                    # zero times: the floors
                    self.assertEqual(result.rows[k].force_tolerance, result.floor_force)
                    self.assertEqual(result.rows[k].moment_tolerance, result.floor_moment)

    def test_c1_pressure_magnitude_only(self):
        tolerances = [4.0311, 10.3345, 11.5109, 9.9399, 4.0311, 6.0208, 4.0311]
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                result = run(layout, case_c1(), frames_c1(layout))
                self.assert_passes(result, H1_TIMES)
                self.assert_values(result, c1_hand, moment=False)
                for k, row in enumerate(result.rows):
                    self.assertAlmostEqual(row.load_factors[0], H1_P[k], delta=1e-12)
                    self.assertAlmostEqual(row.load_factors[1], H1_W[k], delta=1e-12)
                    self.assertEqual(row.load_factors[2], 1.0)
                    self.assertAlmostEqual(row.force_tolerance, tolerances[k], delta=1e-4)
                    self.assertIsNone(row.moment_balanced)
                self.assertAlmostEqual(result.floor_force, 0.0230217, delta=1e-7)
                self.assertEqual(result.text.count("Compared by magnitude only"), 1)
                self.assertIn("magnitude difference", time_lines(result.text)[0])

    def test_c2_two_curves_with_moment(self):
        tol_f = [0.1, 5.3791, 7.5007, 5.3493, 0.1, 0.9, 0.1]
        tol_m = [40.112, 2153.14, 3001.28, 2139.96, 40.112, 361.01, 40.112]
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                result = run(layout, case_c2(), frames_c2(layout))
                self.assert_passes(result, H1_TIMES)
                self.assert_values(result, c2_hand)
                for k, row in enumerate(result.rows):
                    self.assertAlmostEqual(row.force_tolerance, tol_f[k], delta=1e-4)
                    self.assertAlmostEqual(row.moment_tolerance, tol_m[k], delta=0.01)
                # spot rows typed from the hand table (PLAN_CASES.md:23)
                np.testing.assert_allclose(result.rows[1].applied, [0.0, -1060.660, 180.0], atol=1e-3)
                np.testing.assert_allclose(result.rows[1].applied_moment, [16006.60, -72000.0, -424264.07],
                                           atol=0.01)
                self.assertAlmostEqual(result.floor_force, 0.0150013, delta=1e-7)
                self.assertAlmostEqual(result.floor_moment, 6.00256, delta=1e-5)

    def test_c3_gravity_and_its_correction(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                result = run(layout, case_c3(layout), frames_c3(layout))
                self.assert_passes(result, H2_TIMES)
                self.assert_values(result, c3_hand)
                for k, row in enumerate(result.rows):
                    f = H2_F[k]
                    self.assertAlmostEqual(row.gravity_factor, f, delta=1e-12)
                    np.testing.assert_allclose(row.gravity_correction, f * SUM_G, rtol=0,
                                               atol=1e-9 * 512.5568)
                    self.assertAlmostEqual(row.force_tolerance, 0.640696 * f / 0.25, delta=1e-5)
                    self.assertAlmostEqual(row.moment_tolerance, 1012.881 * f, delta=1e-2)
                np.testing.assert_allclose(result.rows[3].applied_moment, M_C3, atol=1e-6)
                self.assertAlmostEqual(result.floor_force, 0.00512557, delta=1e-8)
                self.assertAlmostEqual(result.floor_moment, 2.02576, delta=1e-5)
                self.assertEqual(result.text.count("Gravity: the weight"), 1)

    def test_c4_driven_zero_times_and_value(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                result = run(layout, case_c4(), frames_c4(layout))
                self.assert_passes(result, H3_TIMES)
                self.assertTrue(result.driven)
                self.assertEqual([row.zero_time for row in result.rows],
                                 [True, False, False, False, True, True])
                self.assertAlmostEqual(result.driven_zero_floor, 0.001, delta=1e-15)
                self.assertAlmostEqual(result.peak_reaction_scale, DRIVE, delta=1e-9)
                for k, row in enumerate(result.rows):
                    self.assertAlmostEqual(row.driven_factors[0], H3_F[k], delta=1e-12)
                    self.assertIsNone(row.applied)
                    self.assertTrue(row.value_ok)
                    self.assertAlmostEqual(row.value_tolerance, 1e-5, delta=1e-18)
                    self.assertAlmostEqual(row.reaction_scale, DRIVE * abs(H3_F[k]), delta=1e-9)
                self.assertFalse(eq.driven_value_failed(result.text))
                self.assertFalse(result.value_failed)
                self.assertTrue(eq.is_displacement_report(result.text))
                value_lines = [l for l in result.text.splitlines() if l.startswith("Driven value at t = ")]
                self.assertEqual(len(value_lines), 6)
                text = result.text
                self.assertEqual(text.count("cannot see a wrong prescribed value"), 1)
                self.assertLess(text.index("cannot see a wrong prescribed value"),
                                text.index("So the driven value is checked on its own"))

    def test_every_printed_time_reads_back_within_1e_9_of_the_duration(self):
        layout = LAYOUTS[0]
        for case, frames, times, duration in (
                (case_c2(), frames_c2(layout), H1_TIMES, 1.0),
                (case_c4(), frames_c4(layout), H3_TIMES, 10.0)):
            result = run(layout, case, frames)
            printed = [float(re.match(r"^t = (\S+): ", line).group(1)) for line in time_lines(result.text)]
            for got, want in zip(printed, times):
                self.assertLessEqual(abs(got - want), 1e-9 * duration)
            for line in result.text.splitlines():
                match = re.search(r"at t = (\S+): ", line)
                if match:
                    self.assertTrue(any(abs(float(match.group(1)) - t) <= 1e-9 * duration
                                        for t in times))


class FaultTests(unittest.TestCase):
    """E3 and E4: each fault fails exactly at the times listed, each in its own line naming the time."""

    def assert_fails_at(self, result, times):
        self.assertEqual(failing_times(result), times)
        self.assertTrue(eq.equilibrium_failed(result.text))
        lines = time_lines(result.text)
        for row, line in zip(result.rows, lines):
            self.assertTrue(line.startswith(f"t = {format(row.time, '.10g')}: "), line)
            if row.balanced:
                self.assertIn(": BALANCED (", line)
            else:
                self.assertIn(": *** DOES NOT BALANCE *** (", line)
        first = times[0]
        self.assertEqual(result.text.count("Full check at the first output time that does not balance"), 1)
        self.assertIn(f"Full check at the first output time that does not balance, t = {format(first, '.10g')}:",
                      result.text)
        self.assertEqual(result.text.count("\nEQUILIBRIUM\n"), 1)

    def test_main_fault_force_b_curve_ignored_fails_at_all_seven_times(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                frames = frames_c2(layout, hand=lambda k: c2_hand(k, b_factor=1.0))
                result = run(layout, case_c2(), frames)
                self.assert_fails_at(result, H1_TIMES)
                for k, row in enumerate(result.rows):
                    self.assertAlmostEqual(row.force_residual, 200.0 * abs(1.0 - H1_W[k]), delta=1e-6)
                    self.assertFalse(row.force_balanced)

    def test_f1_wrong_time(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind, case="C2"):
                frames = frames_c2(layout)
                frames[3] = layout.frame(*c2_hand(2))
                result = run(layout, case_c2(), frames)
                self.assert_fails_at(result, [0.625])
                row = result.rows[3]
                self.assertAlmostEqual(row.force_residual, 467.57, delta=0.01)
                self.assertFalse(row.moment_balanced)
                self.assertIn("failed: force and moment", row.line)
            with self.subTest(layout=layout.kind, case="C1"):
                frames = frames_c1(layout)
                frames[3] = layout.frame(*c1_hand(2))
                result = run(layout, case_c1(), frames)
                self.assert_fails_at(result, [0.625])
                self.assertAlmostEqual(result.rows[3].force_residual, 314.19, delta=0.01)
            with self.subTest(layout=layout.kind, case="C3"):
                frames = frames_c3(layout)
                applied, moment = c3_hand(1)
                frames[2] = layout.frame(applied, moment, held_extra=layout.gravity_on_held(H2_F[1]))
                result = run(layout, case_c3(layout), frames)
                self.assert_fails_at(result, [1.5])                     # verdict and time (A5)
            with self.subTest(layout=layout.kind, case="C0"):
                frames = frames_c0(layout)
                frames[2] = layout.frame(*c0_hand(1))
                result = run(layout, case_c0(), frames)
                self.assert_fails_at(result, [0.75])
                self.assertAlmostEqual(result.rows[2].force_residual, 1500.0, delta=1e-6)

    def test_f2_one_curve_ignored(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind, case="C2 a"):
                frames = frames_c2(layout, hand=lambda k: c2_hand(k, a_factor=1.0))
                self.assert_fails_at(run(layout, case_c2(), frames), H1_TIMES)
            with self.subTest(layout=layout.kind, case="C1 wave"):
                frames = frames_c1(layout, hand=lambda k: (np.array([-1000.0, -500.0 * H1_P[k] - 800.0, 0.0]),
                                                           np.zeros(3)))
                result = run(layout, case_c1(), frames)
                self.assert_fails_at(result, H1_TIMES)
                self.assertAlmostEqual(result.rows[1].force_residual, 45.46, delta=0.01)
            with self.subTest(layout=layout.kind, case="C1 pulse"):
                frames = frames_c1(layout, hand=lambda k: (np.array([-1000.0 * H1_W[k], -1300.0, 0.0]),
                                                           np.zeros(3)))
                result = run(layout, case_c1(), frames)
                self.assert_fails_at(result, H1_TIMES)
                self.assertAlmostEqual(result.rows[5].force_residual, 376.98, delta=0.01)
            with self.subTest(layout=layout.kind, case="C3 gravity"):
                frames = frames_c3(layout, hand=lambda k: c3_hand(k, gravity_factor=1.0), printed_gravity=1.0)
                result = run(layout, case_c3(layout), frames)
                self.assert_fails_at(result, [0.5, 1.0, 1.5])
                for k, expected in enumerate([9.29988, 6.19992, 3.09996, 0.0]):
                    self.assertAlmostEqual(result.rows[k].force_residual, expected, delta=1e-6)

    def test_f3_floor_rows_at_a_zero_time_of_c0(self):
        for layout in LAYOUTS:
            for label, delta, c_y, force_ok, moment_ok in (
                    ("N1", 0.010, 4.0, True, True), ("N2", 0.020, 4.0, False, True),
                    ("N3", 0.010, 8.0, True, False)):
                with self.subTest(layout=layout.kind, row=label):
                    extra = {2: layout.couple(delta, c_y)}
                    result = run(layout, case_c0(), frames_c0(layout, extra=extra))
                    row = result.rows[2]                                     # t = 0.75
                    self.assertAlmostEqual(row.force_residual, delta, delta=1e-9)
                    self.assertAlmostEqual(row.moment_residual, float(np.hypot(10.0 * delta, c_y)),
                                           delta=1e-9)
                    self.assertEqual(row.force_balanced, force_ok)
                    self.assertEqual(row.moment_balanced, moment_ok)
                    self.assertEqual(failing_times(result), [] if force_ok and moment_ok else [0.75])
                    if not force_ok:
                        self.assertIn("failed: force)", row.line)
                    if not moment_ok:
                        self.assertIn("failed: moment)", row.line)
                    if label == "N1":
                        # the fixed 1e-3 N floor of a run without a history would fail the same state
                        plain = eq.check_equilibrium(
                            frames_c0(layout, extra=extra)[2], layout.node_sets, [FIXED],
                            [meta_force((0.0, 0.0, 0.0), (400, 10, 20), offset=(0, 0, 10))], {})
                        self.assertIn("DOES NOT BALANCE", plain)
                    if not (force_ok and moment_ok):
                        self.assertIn("above the floor", result.text)        # N, never 0.00 %
                        self.assertNotIn("0.00% of the applied", result.text)

    def test_f4_driven_faults(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind, row="D1"):
                frames = frames_c4(layout)
                frames[4] = frame_c4(layout, 0.0, reaction_factor=-1.0)     # at 8 the reactions of 3.5
                result = run(layout, case_c4(), frames)
                self.assert_fails_at(result, [8.0])
                self.assertFalse(eq.driven_value_failed(result.text))
                self.assertIn("so no reaction is expected", result.rows[4].line)
            with self.subTest(layout=layout.kind, row="D2"):
                frames = frames_c4(layout)
                frames[2] = frame_c4(layout, H3_F[2], reaction_factor=0.0)  # at 4 every reaction 0
                result = run(layout, case_c4(), frames)
                self.assert_fails_at(result, [4.0])
                self.assertIn("drives no reaction", result.rows[2].line)
            with self.subTest(layout=layout.kind, row="D3"):
                frames = [frame_c4(layout, f, uy=0.5) for f in H3_F]
                result = run(layout, case_c4(), frames)
                self.assertEqual(failing_times(result), [])
                self.assertFalse(eq.equilibrium_failed(result.text))
                self.assertEqual(eq.equilibrium_banner(result.text), "")    # never the reaction words
                self.assertTrue(eq.driven_value_failed(result.text))
                self.assertTrue(result.value_failed)
                for row, expected in zip(result.rows, [0.5, 1.0, 0.944444, 0.722222, 0.5, 0.5]):
                    self.assertFalse(row.value_ok)
                    self.assertAlmostEqual(row.value_difference, expected, delta=1e-6)
                    self.assertTrue(row.value_line.startswith(
                        f"*** DRIVEN VALUE WRONG *** at t = {format(row.time, '.10g')}: node "))
                    self.assertNotIn("DOES NOT BALANCE", row.value_line)
            with self.subTest(layout=layout.kind, row="D4"):
                frames = frames_c4(layout)
                frames[1]["displacement"][layout.n, 1] = -0.51
                frames[1]["displacement"][layout.n + 1, 1] = -0.49
                result = run(layout, case_c4(), frames)
                self.assertEqual([row.time for row in result.rows if not row.value_ok], [3.5])
                self.assertFalse(eq.equilibrium_failed(result.text))
                self.assertAlmostEqual(result.rows[1].value_difference, 0.01, delta=1e-9)
                self.assertIn(result.rows[1].value_node, layout.loaded[:2])
                self.assertEqual(result.rows[1].value_dof, 2)
            with self.subTest(layout=layout.kind, row="D5"):
                frames = frames_c4(layout)
                frames[3]["displacement"] = frames_c4(layout)[2]["displacement"]  # at 6 those of 4
                result = run(layout, case_c4(), frames)
                self.assertEqual([row.time for row in result.rows if not row.value_ok], [6.0])
                self.assertFalse(eq.equilibrium_failed(result.text))
                self.assertAlmostEqual(result.rows[3].value_difference, 0.222222, delta=1e-6)


class GravityMomentFloorTests(unittest.TestCase):
    """A2: the moment floor of a history reaches the gravity block. Hand sums first: gravity and the
    force (0, -500, 0) at (400, 10, 10) on the curve g0 = table (0, 1), (1, 0), (2, 1); duration 2,
    output_count 2 -> times 1 and 2, factors 0 and 1. Peak at t = 2: |A| = 512.5568 N, so the force
    floor is max(1e-3, 5.125568e-3) = 5.125568e-3 N; M = (5125.568, 0, -202511.36), |M| = 202576.21
    N*mm, so the moment floor is max(1, 2.0257621) = 2.0257621 N*mm. At t = 1 the load is 0, so the
    tolerances are the floors; a couple C_y on the held face leaves a moment residual of C_y and no
    force: C_y = 1.5 N*mm balances (above the fixed 1.0 N*mm), C_y = 2.5 N*mm does not."""

    def run_with(self, layout, c_y):
        case = dict(case_c3(layout))
        case["curves"] = {"g0": {"shape": "table", "points": [[0.0, 1.0], [1.0, 0.0], [2.0, 1.0]]}}
        case["history"] = {"duration": 2.0, "output_count": 2}
        case["loads"] = [dict(case["loads"][0], curve="g0")]
        case["gravity_spec"] = dict(case["gravity_spec"], curve="g0")
        frames = [layout.frame((0.0, 0.0, 0.0), held_extra=layout.couple(0.0, c_y)),
                  layout.frame(F_A + W, M_A + M_W, held_extra=layout.gravity_on_held(1.0))]
        return run(layout, case, frames), frames

    def test_the_gravity_moment_floor_governs_at_a_time_of_factor_zero(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout.kind):
                passing, frames = self.run_with(layout, 1.5)
                self.assertEqual(passing.times, (1.0, 2.0))
                self.assertAlmostEqual(passing.floor_force, 5.125568e-3, delta=1e-12)
                self.assertAlmostEqual(passing.floor_moment, 2.0257621, delta=1e-6)
                row = passing.rows[0]
                self.assertEqual(row.gravity_factor, 0.0)
                self.assertAlmostEqual(row.moment_residual, 1.5, delta=1e-9)
                self.assertEqual(row.moment_tolerance, passing.floor_moment)
                self.assertTrue(row.moment_balanced)
                self.assertFalse(passing.balance_failed)
                # the same state with the fixed floor of a run without a history fails
                plain = eq.check_equilibrium(frames[0], layout.node_sets, [FIXED],
                                             [meta_force((0.0, 0.0, 0.0), (400, 10, 10))], {},
                                             gravity=dict(layout.gravity_metadata(),
                                                          weight=[0.0, 0.0, 0.0],
                                                          constrained_node_loads={}))
                self.assertIn("MOMENT DOES NOT BALANCE", plain)
                failing, _ = self.run_with(layout, 2.5)
                self.assertEqual(failing_times(failing), [1.0])
                self.assertTrue(failing.rows[0].force_balanced)
                self.assertFalse(failing.rows[0].moment_balanced)
                self.assertIn("N*mm, above the floor", failing.text)


class TextFormTests(unittest.TestCase):
    """A4: one head, one line per time, the full block for the first failing time only; at 200
    output times the text stays within about 200 to 400 lines."""

    def ramp_case(self):
        return dict(curves={"r": {"shape": "ramp", "start": 0.0, "end": 1.0}},
                    history={"duration": 1.0, "output_count": 200},
                    loads=[{"target": "load_face", "vector": [0, -100, 0], "curve": "r"}],
                    metadata_loads=[meta_force((0.0, -100.0, 0.0), (400, 10, 10))], constraints=[FIXED])

    def test_two_hundred_output_times(self):
        layout = LAYOUTS[1]
        times = [k / 200 for k in range(1, 201)]
        exact = [layout.frame((0.0, -100.0 * t, 0.0)) for t in times]
        result = run(layout, self.ramp_case(), exact)
        self.assertEqual(len(result.rows), 200)
        self.assertFalse(result.balance_failed)
        self.assertLessEqual(len(result.text.splitlines()), 260)
        short = [layout.frame((0.0, -90.0 * t, 0.0)) for t in times]       # 10 % short at every time
        failing = run(layout, self.ramp_case(), short)
        self.assertEqual(len(failing_times(failing)), 200)
        self.assertLessEqual(len(failing.text.splitlines()), 400)
        self.assertEqual(failing.text.count("\nEQUILIBRIUM\n"), 1)

    def test_the_head_names_the_floors_and_their_basis_once(self):
        layout = LAYOUTS[0]
        result = run(layout, case_c2(), frames_c2(layout))
        text = result.text
        self.assertEqual(text.count("Basis of the floors (PROVISIONAL"), 1)
        self.assertIn("= 0.0150013 N (PROVISIONAL)", text)
        self.assertIn("= 6.00256 N*mm (PROVISIONAL)", text)
        self.assertIn("(INFERRED)", text)
        self.assertNotIn("never tighter than the solver", text)
        self.assertLess(text.index("Basis of the floors"), text.index("\nt = 0.25: "))


class RefusalTests(unittest.TestCase):
    """Rule 13: every input the check cannot read is refused with its own branch and words."""

    def refused(self, branch, layout, case, frames):
        with self.assertRaises(eq.HistoryEquilibriumError) as raised:
            run(layout, case, frames)
        self.assertEqual(raised.exception.branch, branch)
        self.assertIn(branch, eq.HISTORY_REFUSALS)
        self.assertIsInstance(raised.exception, PipelineError)
        return str(raised.exception)

    def test_a_frame_count_that_differs_is_refused_never_paired_by_position(self):
        layout = LAYOUTS[0]
        for frames in (frames_c0(layout, count=3), frames_c0(layout) + [frames_c0(layout)[0]]):
            message = self.refused("frame_count", layout, case_c0(), frames)
            self.assertIn("4 output times", message)

    def test_a_frame_that_is_not_a_result_is_refused(self):
        layout = LAYOUTS[0]
        frames = frames_c0(layout)
        del frames[1]["node_ids"]
        self.refused("frame_invalid", layout, case_c0(), frames)

    def test_the_index_join_is_refused_on_another_length_kind_or_target(self):
        layout = LAYOUTS[0]
        case = case_c2()
        case["metadata_loads"] = case["metadata_loads"] + [meta_pressure("SIDES", 0.1)]
        self.refused("load_count", layout, case, frames_c2(layout))
        case = case_c2()
        case["metadata_loads"] = [dict(case["metadata_loads"][0], target="SIDES"), case["metadata_loads"][1]]
        self.assertIn("Load 1", self.refused("load_mismatch", layout, case, frames_c2(layout)))
        case = case_c1()
        case["loads"] = [case["loads"][1], case["loads"][0], case["loads"][2]]
        self.refused("load_mismatch", layout, case, frames_c1(layout))

    def test_the_index_join_takes_the_builders_own_shape(self):
        # raw force without "type", target in lower case; metadata as the builder writes it
        layout = LAYOUTS[1]
        case = case_c2()
        case["loads"] = [{k: v for k, v in entry.items() if k != "type"} for entry in case["loads"]]
        self.assertFalse(run(layout, case, frames_c2(layout)).balance_failed)

    def test_a_curve_name_not_in_the_curves_is_refused_never_factor_one(self):
        layout = LAYOUTS[0]
        case = case_c2()
        case["loads"] = [case["loads"][0], dict(case["loads"][1], curve="nope")]
        self.assertIn("nope", self.refused("unknown_curve", layout, case, frames_c2(layout)))
        case = case_c3(layout)
        case["gravity_spec"] = dict(case["gravity_spec"], curve="nope")
        self.refused("unknown_curve", layout, case, frames_c3(layout))
        case = case_c4()
        case["constraints"] = [FIXED, dict(case["constraints"][1], curve="nope")]
        self.refused("unknown_curve", layout, case, frames_c4(layout))

    def test_a_driven_frame_without_displacements_is_refused_never_a_skipped_value_check(self):
        layout = LAYOUTS[0]
        frames = frames_c4(layout)
        del frames[2]["displacement"]
        self.assertIn("t = 4", self.refused("no_displacement", layout, case_c4(), frames))
        frames = frames_c4(layout)
        frames[0]["displacement"] = frames[0]["displacement"][:3]
        self.refused("no_displacement", layout, case_c4(), frames)

    def test_gravity_needs_both_its_spec_and_its_metadata(self):
        layout = LAYOUTS[0]
        case = case_c3(layout)
        case["gravity_metadata"] = None
        self.refused("gravity_mismatch", layout, case, frames_c3(layout))
        case = case_c3(layout)
        case["gravity_spec"] = None
        self.refused("gravity_mismatch", layout, case, frames_c3(layout))

    def test_a_history_without_its_keys_is_refused(self):
        layout = LAYOUTS[0]
        case = case_c0()
        case["history"] = {"duration": 1.0}
        self.refused("history_invalid", layout, case, frames_c0(layout))
        case = case_c0()
        case["curves"] = [PULSE]
        self.refused("history_invalid", layout, case, frames_c0(layout))

    def test_an_applied_load_that_cannot_be_formed_is_refused(self):
        layout = LAYOUTS[0]
        case = case_c1()
        case["manifest_tags"] = {"LOAD_FACE": TAGS["LOAD_FACE"]}            # SIDES is missing
        self.refused("applied_unknown", layout, case, frames_c1(layout))

    def test_a_time_without_nodal_forces_is_refused_never_left_out(self):
        layout = LAYOUTS[0]
        frames = frames_c0(layout)
        del frames[3]["nodal_force"]
        self.assertIn("t = 1", self.refused("not_checked", layout, case_c0(), frames))


class CheckEquilibriumInputTests(unittest.TestCase):
    """A2: the new inputs of check_equilibrium; off by default (the golden texts of
    tests/test_equilibrium_golden.py hold the default texts byte for byte)."""

    def driven_zero_state(self, layout):
        return frame_c4(layout, 0.0), [FIXED, {"target": "load_face", "dof": [2], "value": 0.5}]

    def test_the_zero_factor_rule_applies_only_when_asked(self):
        layout = LAYOUTS[0]
        frame, constraints = self.driven_zero_state(layout)
        today = eq.check_equilibrium(frame, layout.node_sets, constraints, [], {})
        self.assertIn("*** DOES NOT BALANCE ***", today)                   # as without a history
        self.assertIn("drives no reaction", today)
        zero = eq.check_equilibrium(frame, layout.node_sets, constraints, [], {},
                                    driven_zero_time=True, driven_zero_floor=0.001)
        self.assertNotIn("DOES NOT BALANCE", zero)
        self.assertIn("every driven factor is zero at this time", zero)
        self.assertTrue(eq.is_displacement_report(zero))
        self.assertIn("cannot see a wrong prescribed value", zero)

    def test_a_reaction_at_a_zero_time_fails(self):
        layout = LAYOUTS[1]
        _, constraints = self.driven_zero_state(layout)
        frame = frame_c4(layout, 0.0, reaction_factor=-1.0)
        text = eq.check_equilibrium(frame, layout.node_sets, constraints, [], {},
                                    driven_zero_time=True, driven_zero_floor=0.001)
        self.assertIn("*** DOES NOT BALANCE ***", text)
        self.assertNotIn("BALANCED", text)
        self.assertIn("so no reaction is expected", text)
        self.assertIn("prescribed displacement run", eq.equilibrium_banner(text))

    def test_a_floor_that_is_not_a_finite_number_of_at_least_zero_is_refused(self):
        layout = LAYOUTS[0]
        frame = layout.frame(F_A, M_A)
        loads = [meta_force(F_A, (400, 10, 10))]
        for bad in (float("nan"), float("inf"), -1.0, True, "1"):
            with self.subTest(bad=bad), self.assertRaises(PipelineError):
                eq.check_equilibrium(frame, layout.node_sets, [FIXED], loads, {}, floor_force=bad)
            with self.subTest(bad=bad, which="moment"), self.assertRaises(PipelineError):
                eq.check_equilibrium(frame, layout.node_sets, [FIXED], loads, {}, floor_moment=bad)

    def test_driven_zero_time_on_a_run_without_a_driven_entry_is_refused(self):
        layout = LAYOUTS[0]
        with self.assertRaises(PipelineError):
            eq.check_equilibrium(layout.frame(F_A, M_A), layout.node_sets, [FIXED],
                                 [meta_force(F_A, (400, 10, 10))], {}, driven_zero_time=True)

    def test_a_given_floor_that_governs_is_stated_in_newtons(self):
        layout = LAYOUTS[0]
        frame = layout.frame((0.0, 0.0, 0.0), held_extra=layout.couple(0.02, 0.0))
        loads = [meta_force((0.0, 0.0, 0.0), (400, 10, 10))]
        text = eq.check_equilibrium(frame, layout.node_sets, [FIXED], loads, {}, floor_force=0.015)
        self.assertIn("Residual is 0.02 N, above the floor 0.015 N", text)
        self.assertNotIn("0.00%", text)
        text = eq.check_equilibrium(frame, layout.node_sets, [FIXED], loads, {}, floor_force=0.03)
        self.assertIn("BALANCED - residual is 0.02 N, within the floor 0.03 N.", text)


class WordsTests(unittest.TestCase):
    def test_the_value_predicate_and_reason(self):
        self.assertEqual(eq.DRIVEN_VALUE_REASON,
                         "the driven nodes did not follow the prescribed value times its curve factor")
        self.assertTrue(eq.driven_value_failed("x\n*** DRIVEN VALUE WRONG *** at t = 1: node 1"))
        self.assertFalse(eq.driven_value_failed("Driven value at t = 1: every driven node"))
        self.assertNotIn("DOES NOT BALANCE", eq.DRIVEN_VALUE_WRONG)
        self.assertFalse(eq.equilibrium_failed(eq.DRIVEN_VALUE_WRONG))


if __name__ == "__main__":
    unittest.main()
