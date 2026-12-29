"""
G7.1.2.h: the judging core of the known-answer case `spinning_rod` in postprocessing/validation.py
(spinning_rod_expected, measure_spinning_rod, judge_spinning_rod, SpinningRodFrame). No mesh, no solve.

The expected values here are computed in the tests from the slender-rod formulas (K = rho*omega^2), never
by calling the code under test. omega^2 is taken from the one conversion of a speed,
solving/centrifugal_options.omega_squared, and rho and E from the material library file ss304. The
"results" are hand-built node sets of the 400 x 20 x 20 beam with the formula fields sampled at the
nodes. A pass here shows that the check computes and judges what it says on data of a known answer; it
is not evidence about a solver result.

Run with:
    python -m unittest tests.test_spinning_rod_validation_g712h -v
"""

import ast
import inspect
import json
import math
import textwrap
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from core.materials import material_loader
from postprocessing import validation
from solving import centrifugal_options
from viewing import report_writer

SS304 = material_loader.load_material("ss304")
RHO = float(SS304["density"])
E = float(SS304["youngs_modulus"])
L = 400.0
W = 20.0
H = 20.0
AREA = W * H
P = (0.0, 10.0, 10.0)                       # the centre of the clamped face x = 0 of the beam
OMEGA2 = centrifugal_options.omega_squared(3000, "rpm")
OMEGA2_RPM_AS_RAD_S = centrifugal_options.omega_squared(3000, "rad/s")

ROOT_Q = "root axial reaction"
TIP_Q = "tip axial displacement"
MID_Q = "mid-length axial stress"


def formulas(omega_squared=OMEGA2):
    """(root reaction on the body N, tip displacement mm, mid-length stress MPa), slender rod."""
    k = RHO * omega_squared
    return -k * AREA * L * L / 2.0, k * L ** 3 / (3.0 * E), 3.0 * k * L * L / 8.0


ROOT, TIP, MID = formulas()
LATERAL_BOUND = 1e-3 * abs(ROOT)
MOMENT_BOUND = 1e-4 * abs(ROOT) * L


def axial_displacement(x, omega_squared=OMEGA2):
    k = RHO * omega_squared
    return k * (L * L * x - x ** 3 / 3.0) / (2.0 * E)


def axial_stress(x, omega_squared=OMEGA2):
    k = RHO * omega_squared
    return k * (L * L - x * x) / 2.0


def rel(a, b):
    return abs(a - b) / abs(b)


def expected():
    return validation.spinning_rod_expected(RHO, E, OMEGA2, L, AREA)


def measured(root=ROOT, tip=TIP, mid=MID, lateral=(0.0, 0.0), moment=(0.0, 0.0, 0.0), reasons=(), length=L):
    """A SpinningRodMeasured made directly from numbers (for the judge alone)."""
    return validation.SpinningRodMeasured(
        root_axial_reaction=root, lateral_reaction=tuple(lateral), moment_about_p=tuple(moment),
        tip_axial_displacement=tip, mid_axial_stress=mid, tip_nodes=9, mid_nodes=9, length=length,
        not_established=tuple(reasons))


def judge(**kwargs):
    return validation.judge_spinning_rod(measured(**kwargs), expected())


def check(result, prefix):
    """The one check whose quantity starts with `prefix`."""
    found = [c for c in result.checks if c.quantity.startswith(prefix)]
    assert len(found) == 1, (prefix, [c.quantity for c in result.checks])
    return found[0]


def grid(xs=None, ys=(0.0, 10.0, 20.0), zs=(0.0, 10.0, 20.0)):
    """Nodes of the beam on a regular grid (x every 10 mm unless `xs` is given)."""
    xs = np.arange(0.0, L + 1e-9, 10.0) if xs is None else np.asarray(xs, dtype=float)
    return np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)


def fields(coords, omega_squared=OMEGA2):
    """The slender-rod displacement and stress at the nodes (rod along global x). The other components
    are not zero on purpose: the measure must read u_x and S_xx only."""
    x = coords[:, 0]
    disp = np.zeros((len(coords), 3))
    disp[:, 0] = axial_displacement(x, omega_squared)
    disp[:, 1] = -1e-4 * (coords[:, 1] - 10.0)
    disp[:, 2] = -1e-4 * (coords[:, 2] - 10.0)
    stress = np.zeros((len(coords), 6))
    stress[:, 0] = axial_stress(x, omega_squared)
    stress[:, 1:] = (0.5, -0.25, 0.125, 0.75, -0.5)
    return disp, stress


def measure(coords, disp=None, stress=None, frame=None, force=(ROOT, 0.0, 0.0), moment=(0.0, 0.0, 0.0),
            length=L):
    made_disp, made_stress = fields(coords)
    disp = made_disp if disp is None else disp
    stress = made_stress if stress is None else stress
    frame = validation.SpinningRodFrame(P) if frame is None else frame
    return validation.measure_spinning_rod(coords, disp, stress, length, frame, force, moment)


class ExpectedTests(unittest.TestCase):

    def test_formula_values_and_signs(self):
        e = expected()
        self.assertLess(rel(e.root_axial_reaction, ROOT), 1e-12)
        self.assertLess(rel(e.tip_axial_displacement, TIP), 1e-12)
        self.assertLess(rel(e.mid_axial_stress, MID), 1e-12)
        self.assertLess(e.root_axial_reaction, 0.0)          # on the body, toward the axis
        self.assertGreater(e.tip_axial_displacement, 0.0)    # outward
        self.assertGreater(e.mid_axial_stress, 0.0)          # tension
        self.assertEqual((e.lateral_reaction, e.moment_about_p), (0.0, 0.0))
        self.assertEqual((e.rho, e.youngs_modulus, e.omega_squared, e.length, e.area), (RHO, E, OMEGA2, L, AREA))
        data = json.loads(json.dumps(e.as_data(), allow_nan=False))
        self.assertEqual(data["root_axial_reaction_n"], e.root_axial_reaction)

    def test_numpy_numbers_accepted(self):
        e = validation.spinning_rod_expected(np.float64(RHO), np.int64(193000), np.float64(OMEGA2), np.int64(400),
                                             np.float32(400.0))
        self.assertLess(rel(e.root_axial_reaction, ROOT), 1e-12)

    def test_each_input_refused_with_its_own_message(self):
        good = [RHO, E, OMEGA2, L, AREA]
        labels = ["the density rho", "Young's modulus E", "omega^2", "the rod length L", "the cross-section area A"]
        bad_values = [0, 0.0, -1.0, float("nan"), float("inf"), -float("inf"), True, np.bool_(True), "400", None,
                      [1.0], 10 ** 400]
        first_messages = set()
        for index, label in enumerate(labels):
            for bad in bad_values:
                arguments = list(good)
                arguments[index] = bad
                with self.subTest(input=label, value=repr(bad)):
                    with self.assertRaises(PipelineError) as caught:
                        validation.spinning_rod_expected(*arguments)
                    text = str(caught.exception)
                    self.assertTrue(text.startswith(validation.SPINNING_ROD_REFUSAL_PREFIX), text)
                    self.assertIn(label, text)
                    self.assertIn("must be a finite number greater than zero", text)
                    for other in labels:
                        if other != label:
                            self.assertNotIn(other, text)
                    if bad == 0 and not isinstance(bad, float):
                        first_messages.add(text)
        self.assertEqual(len(first_messages), 5)

    def test_expected_values_out_of_range_refused(self):
        for arguments in ((1e300, E, 1e300, L, AREA), (1e-200, E, 1e-200, L, AREA)):
            with self.subTest(arguments=arguments):
                with self.assertRaises(PipelineError) as caught:
                    validation.spinning_rod_expected(*arguments)
                self.assertIn("the expected values are not finite numbers other than zero", str(caught.exception))


class JudgeTests(unittest.TestCase):

    def test_formula_numbers_pass(self):
        result = judge()
        self.assertEqual((result.status, result.passed, result.state), ("PASS", True, "pass"))
        self.assertEqual(len(result.checks), 8)
        self.assertEqual([c.state for c in result.checks], ["PASS"] * 8)
        self.assertEqual(result.gating, result.checks)
        self.assertEqual((result.failed_checks, result.not_established), ([], []))
        data = json.loads(json.dumps(result.as_data(), allow_nan=False))
        self.assertEqual((data["case"], data["status"], data["passed"]), ("spinning_rod", "PASS", True))
        self.assertTrue(all(c["gates"] for c in data["checks"]))
        self.assertEqual([c["quantity"] for c in data["checks"]], [c.quantity for c in result.checks])
        self.assertEqual([c["state"] for c in data["checks"]], ["PASS"] * 8)
        text = result.report()
        self.assertIn("Result             : PASS\n", text)
        self.assertEqual(text.count("Result "), 1)
        parsed = report_writer._parse_validation(text)["data"]
        self.assertEqual((parsed["case"], parsed["passed"]), ("spinning_rod", True))

    def test_omega_squared_ten_percent_off_fails_on_each_quantity(self):
        for factor in (1.1, 0.9):
            root, tip, mid = formulas(OMEGA2 * factor)
            result = judge(root=root, tip=tip, mid=mid)
            with self.subTest(factor=factor):
                self.assertEqual(result.status, "FAIL")
                self.assertFalse(result.passed)
                for prefix in (ROOT_Q, TIP_Q, MID_Q):
                    self.assertEqual(check(result, prefix).state, "FAIL", prefix)
                    self.assertAlmostEqual(check(result, prefix).difference, factor - 1.0, delta=1e-9)
                self.assertIs(report_writer._parse_validation(result.report())["data"]["passed"], False)

    def test_each_quantity_off_alone_fails_the_whole(self):
        for name, prefix in (("root", ROOT_Q), ("tip", TIP_Q), ("mid", MID_Q)):
            value = {"root": ROOT, "tip": TIP, "mid": MID}[name] * 1.1
            result = judge(**{name: value})
            with self.subTest(quantity=name):
                self.assertEqual(result.status, "FAIL")
                self.assertEqual(len(result.failed_checks), 1)
                self.assertTrue(result.failed_checks[0].startswith(prefix))

    def test_rpm_read_as_rad_s_fails(self):
        root, tip, mid = formulas(OMEGA2_RPM_AS_RAD_S)
        result = judge(root=root, tip=tip, mid=mid)
        self.assertEqual(result.status, "FAIL")
        for prefix in (ROOT_Q, TIP_Q, MID_Q):
            self.assertEqual(check(result, prefix).state, "FAIL", prefix)

    def test_sign_flipped_fails(self):
        for name, prefix in (("root", ROOT_Q), ("tip", TIP_Q), ("mid", MID_Q)):
            value = -{"root": ROOT, "tip": TIP, "mid": MID}[name]
            result = judge(**{name: value})
            with self.subTest(quantity=name):
                self.assertEqual(result.status, "FAIL")
                self.assertEqual(check(result, prefix).state, "FAIL")
                self.assertAlmostEqual(check(result, prefix).difference, -2.0, delta=1e-12)

    def test_lateral_reaction_of_124_75_newton_fails(self):
        for component in (0, 1):
            for value in (124.75, -124.75):
                lateral = [0.0, 0.0]
                lateral[component] = value
                result = judge(lateral=lateral)
                with self.subTest(component="yz"[component], value=value):
                    self.assertEqual(result.status, "FAIL")
                    self.assertEqual(result.failed_checks, [f"lateral reaction, frame {'yz'[component]}"])

    def test_moment_of_24950_newton_mm_about_p_fails(self):
        for component in (0, 1, 2):
            for value in (24950.0, -24950.0):
                moment = [0.0, 0.0, 0.0]
                moment[component] = value
                result = judge(moment=moment)
                with self.subTest(component="xyz"[component], value=value):
                    self.assertEqual(result.status, "FAIL")
                    self.assertEqual(result.failed_checks,
                                     [f"moment of the reaction about p, frame {'xyz'[component]}"])

    def test_lateral_and_moment_bounds_scale_with_the_expected_reaction(self):
        # The measured root reaction is 0.2 % larger (it passes): a bound scaled by the MEASURED reaction
        # would pass 1.001 x the expected bound, the planned one fails it.
        result = judge(root=ROOT * 1.002)
        self.assertLess(rel(check(result, "lateral reaction, frame y").bound, LATERAL_BOUND), 1e-12)
        self.assertLess(rel(check(result, "moment of the reaction about p, frame z").bound, MOMENT_BOUND), 1e-12)
        for factor, status in ((1.001, "FAIL"), (0.999, "PASS")):
            with self.subTest(factor=factor):
                self.assertEqual(judge(root=ROOT * 1.002, lateral=(factor * LATERAL_BOUND, 0.0)).status, status)
                self.assertEqual(judge(root=ROOT * 1.002, lateral=(0.0, -factor * LATERAL_BOUND)).status, status)
                self.assertEqual(judge(root=ROOT * 1.002, moment=(0.0, factor * MOMENT_BOUND, 0.0)).status, status)
                self.assertEqual(judge(root=ROOT * 1.002, moment=(-factor * MOMENT_BOUND, 0.0, 0.0)).status, status)

    def test_tolerances_are_the_planned_ones_on_both_sides(self):
        for name, value, inside, outside in (("root", ROOT, 0.0024, 0.0026), ("tip", TIP, 0.029, 0.031),
                                             ("mid", MID, 0.029, 0.031)):
            for sign in (1.0, -1.0):
                with self.subTest(quantity=name, sign=sign):
                    self.assertEqual(judge(**{name: value * (1.0 + sign * inside)}).status, "PASS")
                    self.assertEqual(judge(**{name: value * (1.0 + sign * outside)}).status, "FAIL")

    def test_tolerance_constants_as_planned(self):
        self.assertEqual(validation.SPINNING_ROD_REACTION_REL_TOL, 0.0025)
        self.assertEqual(validation.SPINNING_ROD_TIP_REL_TOL, 0.03)
        self.assertEqual(validation.SPINNING_ROD_STRESS_REL_TOL, 0.03)
        self.assertEqual(validation.SPINNING_ROD_LATERAL_REL_TOL, 1e-3)
        self.assertEqual(validation.SPINNING_ROD_MOMENT_REL_TOL, 1e-4)
        self.assertEqual(validation.SPINNING_ROD_TIP_BAND_MM, 1e-3)
        self.assertEqual(validation.SPINNING_ROD_MID_BAND_MM, 2.5)
        self.assertEqual(validation.SPINNING_ROD_TIP_MIN_NODES, 3)
        self.assertEqual(validation.SPINNING_ROD_MID_MIN_NODES, 4)
        self.assertEqual(validation.SPINNING_ROD_CASE, "spinning_rod")

    def test_failing_block_comes_first_in_the_report(self):
        text = judge(mid=MID * 1.1).report()
        first = text.index("Quantity           : ")
        self.assertTrue(text[first:].startswith(f"Quantity           : {MID_Q}"))
        self.assertIn("Result             : FAIL\n", text)
        self.assertIn("Check              : FAIL", text)

    def test_one_length_for_both(self):
        with self.assertRaises(PipelineError) as caught:
            validation.judge_spinning_rod(measured(length=399.0), expected())
        self.assertIn("one length is used for both", str(caught.exception))

    def test_wrong_arguments_refused(self):
        with self.assertRaises(PipelineError):
            validation.judge_spinning_rod(expected(), measured())
        e = expected()
        for field in ("root_axial_reaction", "tip_axial_displacement", "mid_axial_stress"):
            for bad in (0.0, float("nan"), "1"):
                values = {**e.__dict__, field: bad}
                with self.subTest(field=field, value=bad):
                    with self.assertRaises(PipelineError) as caught:
                        validation.judge_spinning_rod(measured(), validation.SpinningRodExpected(**values))
                    self.assertIn("make them with spinning_rod_expected", str(caught.exception))


class NotEstablishedTests(unittest.TestCase):

    def test_a_quantity_not_established_is_never_a_pass(self):
        result = judge(tip=None, reasons=("the tip face holds 2 node(s).",))
        self.assertEqual((result.status, result.passed, result.state), ("NOT ESTABLISHED", False, "not_established"))
        self.assertEqual(check(result, TIP_Q).state, "NOT ESTABLISHED")
        self.assertEqual(result.not_established, ["the tip face holds 2 node(s)."])
        data = json.loads(json.dumps(result.as_data(), allow_nan=False))
        self.assertEqual(data["status"], "NOT ESTABLISHED")
        self.assertIsNone([c for c in data["checks"] if c["quantity"].startswith(TIP_Q)][0]["measured"])
        text = result.report()
        self.assertIn("Result             : NOT ESTABLISHED\n", text)
        self.assertNotIn("Result             : PASS", text)
        self.assertIn("Not established    : the tip face holds 2 node(s).", text)
        self.assertIsNone(report_writer._parse_validation(text)["data"]["passed"])

    def test_a_failure_beside_it_is_named(self):
        result = judge(tip=None, root=ROOT * 1.1, reasons=("the tip face holds 2 node(s).",))
        self.assertEqual(result.status, "NOT ESTABLISHED")
        self.assertEqual(len(result.failed_checks), 1)
        self.assertTrue(result.failed_checks[0].startswith(ROOT_Q))
        self.assertIn("1 of 8 could not be measured; 1 of the others FAIL", result.report())
        self.assertEqual(result.as_data()["failed_checks"], result.failed_checks)

    def test_a_value_that_is_not_finite_is_not_established(self):
        for bad in (float("nan"), float("inf")):
            result = judge(mid=bad)
            with self.subTest(value=bad):
                self.assertEqual(result.status, "NOT ESTABLISHED")
                self.assertEqual(check(result, MID_Q).state, "NOT ESTABLISHED")
                self.assertTrue(result.not_established[0].startswith(f"no measured value for the {MID_Q}"))
                json.dumps(result.as_data(), allow_nan=False)


class MeasureTests(unittest.TestCase):

    def test_formula_field_gives_formula_values(self):
        m = measure(grid())
        self.assertEqual(m.not_established, ())
        self.assertEqual((m.tip_nodes, m.mid_nodes), (9, 9))
        self.assertLess(rel(m.tip_axial_displacement, TIP), 1e-12)
        self.assertLess(rel(m.mid_axial_stress, MID), 1e-12)
        self.assertEqual((m.root_axial_reaction, m.lateral_reaction, m.moment_about_p), (ROOT, (0.0, 0.0), (0.0, 0.0, 0.0)))
        result = validation.judge_spinning_rod(m, expected())
        self.assertEqual(result.status, "PASS")

    def test_measured_ten_percent_field_fails(self):
        coords = grid()
        for factor in (1.1, 0.9):
            disp, stress = fields(coords, OMEGA2 * factor)
            m = measure(coords, disp, stress, force=(formulas(OMEGA2 * factor)[0], 0.0, 0.0))
            result = validation.judge_spinning_rod(m, expected())
            with self.subTest(factor=factor):
                self.assertEqual(result.status, "FAIL")
                for prefix in (ROOT_Q, TIP_Q, MID_Q):
                    self.assertEqual(check(result, prefix).state, "FAIL", prefix)

    def test_mid_band_of_three_nodes_is_not_established(self):
        stations = [x for x in np.arange(0.0, L + 1e-9, 10.0) if x != 200.0]
        band = [(200.0, 0.0, 0.0), (200.0, 20.0, 20.0), (200.0, 10.0, 10.0), (200.0, 0.0, 20.0)]
        for count, established in ((3, False), (4, True)):
            coords = np.vstack([grid(stations), np.array(band[:count])])
            m = measure(coords)
            with self.subTest(nodes=count):
                self.assertEqual(m.mid_nodes, count)
                if established:
                    self.assertLess(rel(m.mid_axial_stress, MID), 1e-12)
                    self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "PASS")
                else:
                    self.assertIsNone(m.mid_axial_stress)
                    self.assertIn("holds 3 node(s); at least 4 are needed", m.not_established[0])
                    self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "NOT ESTABLISHED")

    def test_tip_face_of_two_nodes_is_not_established(self):
        stations = np.arange(0.0, L - 10.0 + 1e-9, 10.0)
        face = [(L, 0.0, 0.0), (L, 20.0, 20.0), (L, 10.0, 10.0)]
        for count, established in ((2, False), (3, True)):
            coords = np.vstack([grid(stations), np.array(face[:count])])
            m = measure(coords)
            with self.subTest(nodes=count):
                self.assertEqual(m.tip_nodes, count)
                if established:
                    self.assertLess(rel(m.tip_axial_displacement, TIP), 1e-12)
                    self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "PASS")
                else:
                    self.assertIsNone(m.tip_axial_displacement)
                    self.assertIn("holds 2 node(s); at least 3 are needed", m.not_established[0])
                    self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "NOT ESTABLISHED")

    def test_scattered_band_is_the_node_mean_of_the_formula(self):
        # A tet-like band: nodes scattered along and across the rod, the band edges included, and two
        # nodes just outside it that carry a stress no band mean could hide.
        stations = [x for x in np.arange(0.0, L + 1e-9, 10.0) if x != 200.0]
        inside = np.array([(197.5, 3.1, 17.0), (198.1, 17.2, 2.4), (199.3, 9.9, 11.8), (200.0, 0.0, 6.5),
                           (200.9, 20.0, 14.2), (201.6, 12.4, 0.0), (202.5, 6.6, 20.0)])
        outside = np.array([(197.49, 10.0, 10.0), (202.51, 5.0, 15.0)])
        coords = np.vstack([grid(stations), inside, outside])
        disp, stress = fields(coords)
        stress[-2:, 0] = 1.0e6
        m = measure(coords, disp, stress)
        self.assertEqual(m.mid_nodes, 7)
        node_mean = float(np.mean(axial_stress(inside[:, 0])))
        self.assertLess(rel(m.mid_axial_stress, node_mean), 1e-12)
        self.assertGreater(rel(m.mid_axial_stress, MID), 1e-6)       # the node mean, not sigma(L/2)

    def test_tip_band_edges(self):
        stations = np.arange(0.0, L - 10.0 + 1e-9, 10.0)
        face = np.array([(L, 0.0, 0.0), (L, 20.0, 20.0), (L, 10.0, 10.0), (L - 5e-4, 5.0, 5.0)])
        near = np.array([(L - 2e-3, 15.0, 15.0)])
        coords = np.vstack([grid(stations), face, near])
        disp, stress = fields(coords)
        disp[-1, 0] = 1.0e3
        m = measure(coords, disp, stress)
        self.assertEqual(m.tip_nodes, 4)
        self.assertLess(rel(m.tip_axial_displacement, float(np.mean(axial_displacement(face[:, 0])))), 1e-12)

    def test_reaction_and_moment_resolved_into_the_frame(self):
        m = measure(grid(), force=(ROOT, 3.0, -4.0), moment=(5.0, 6.0, -7.0))
        self.assertEqual((m.root_axial_reaction, m.lateral_reaction, m.moment_about_p), (ROOT, (3.0, -4.0), (5.0, 6.0, -7.0)))

    def test_a_rotated_and_moved_rod_gives_the_same_values(self):
        axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
        angle = math.radians(40.0)
        cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        q = np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross
        new_p = np.array([5.0, -7.0, 11.0])
        coords = grid()
        disp, stress = fields(coords)
        force, moment = np.array([ROOT, 3.0, -4.0]), np.array([5.0, 6.0, -7.0])
        plain = measure(coords, disp, stress, force=force, moment=moment)

        def tensor(row):
            xx, yy, zz, xy, yz, zx = row
            return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])

        turned_stress = np.array([(lambda t: [t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[1, 2], t[2, 0]])(
            q @ tensor(row) @ q.T) for row in stress])
        frame = validation.SpinningRodFrame(tuple(new_p), tuple(q @ [1.0, 0.0, 0.0]), tuple(q @ [0.0, 1.0, 0.0]))
        turned = validation.measure_spinning_rod((coords - P) @ q.T + new_p, disp @ q.T, turned_stress, L, frame,
                                                 q @ force, q @ moment)
        self.assertEqual(turned.not_established, ())
        self.assertEqual((turned.tip_nodes, turned.mid_nodes), (9, 9))
        self.assertLess(rel(turned.tip_axial_displacement, plain.tip_axial_displacement), 1e-9)
        self.assertLess(rel(turned.mid_axial_stress, plain.mid_axial_stress), 1e-9)
        self.assertLess(rel(turned.root_axial_reaction, plain.root_axial_reaction), 1e-12)
        for a, b in zip(turned.lateral_reaction + turned.moment_about_p, plain.lateral_reaction + plain.moment_about_p):
            self.assertAlmostEqual(a, b, delta=1e-9)

    def test_a_field_value_that_is_not_finite_is_not_established(self):
        coords = grid()
        disp, stress = fields(coords)
        disp[int(np.argmax(coords[:, 0])), 0] = float("nan")
        m = measure(coords, disp, stress)
        self.assertIsNone(m.tip_axial_displacement)
        self.assertIn("the tip axial displacement is not a finite number", m.not_established[0])
        self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "NOT ESTABLISHED")

    def test_a_reaction_that_is_not_finite_is_not_established(self):
        m = measure(grid(), force=(ROOT, float("nan"), 0.0))
        self.assertEqual((m.root_axial_reaction, m.lateral_reaction), (None, (None, None)))
        self.assertEqual(m.moment_about_p, (0.0, 0.0, 0.0))
        self.assertEqual(len(m.not_established), 1)
        self.assertIn("the reaction force", m.not_established[0])
        m = measure(grid(), moment=(0.0, 0.0, float("inf")))
        self.assertEqual(m.moment_about_p, (None, None, None))
        self.assertEqual(m.root_axial_reaction, ROOT)
        self.assertEqual(validation.judge_spinning_rod(m, expected()).status, "NOT ESTABLISHED")

    def test_refusals(self):
        coords = grid()
        disp, stress = fields(coords)
        frame = validation.SpinningRodFrame(P)
        cases = [
            ((coords[:, :2], disp, stress, L, frame, (ROOT, 0, 0), (0, 0, 0)), "the node coordinates (mm) must be"),
            ((coords, disp[:-1], stress, L, frame, (ROOT, 0, 0), (0, 0, 0)), "the node displacements (mm) must be"),
            ((coords, disp, stress[:, :3], L, frame, (ROOT, 0, 0), (0, 0, 0)), "the node stresses"),
            ((coords, disp, stress, 0.0, frame, (ROOT, 0, 0), (0, 0, 0)), "the rod length L (mm) must be"),
            ((coords, disp, stress, L, P, (ROOT, 0, 0), (0, 0, 0)), "the frame must be a SpinningRodFrame"),
            ((coords, disp, stress, 300.0, frame, (ROOT, 0, 0), (0, 0, 0)), "does not fit the part"),
            ((coords, disp, stress, L, validation.SpinningRodFrame((10.0, 10.0, 10.0)), (ROOT, 0, 0), (0, 0, 0)),
             "does not fit the part"),
            ((coords, disp, stress, L, validation.SpinningRodFrame(P, (-1.0, 0.0, 0.0)), (ROOT, 0, 0), (0, 0, 0)),
             "does not fit the part"),
            ((np.vstack([coords[:-1], [[np.nan, 0.0, 0.0]]]), disp, stress, L, frame, (ROOT, 0, 0), (0, 0, 0)),
             "the node coordinates hold a value that is not a finite number"),
            ((coords, disp, stress, L, frame, (ROOT, 0.0), (0, 0, 0)), "the reaction force (N) must be three numbers"),
            ((coords, disp, stress, L, frame, (ROOT, 0, 0), "abc"), "the reaction moment about p (N mm) must be"),
        ]
        for arguments, fragment in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaises(PipelineError) as caught:
                    validation.measure_spinning_rod(*arguments)
                text = str(caught.exception)
                self.assertTrue(text.startswith(validation.SPINNING_ROD_REFUSAL_PREFIX), text)
                self.assertIn(fragment, text)

    def test_frame_refusals_and_form(self):
        cases = [((0.0, float("nan"), 0.0),), ((0.0, 10.0),), (P, (0.0, 0.0, 0.0)), (P, (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))]
        fragments = ["the frame origin p (mm) must be three finite numbers", "the frame origin p (mm) must be",
                     "the rod direction is the zero vector", "are not perpendicular"]
        for arguments, fragment in zip(cases, fragments):
            with self.subTest(arguments=arguments):
                with self.assertRaises(PipelineError) as caught:
                    validation.SpinningRodFrame(*arguments)
                self.assertIn(fragment, str(caught.exception))
        frame = validation.SpinningRodFrame([0, 10, 10], [2, 0, 0], [0, 0, -3])
        self.assertEqual(frame.origin, (0.0, 10.0, 10.0))
        self.assertEqual(frame.axes.tolist(), [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class IndependenceTests(unittest.TestCase):

    def test_the_core_imports_nothing_and_the_module_imports_nothing_from_solving(self):
        for item in (validation.spinning_rod_expected, validation.measure_spinning_rod, validation.judge_spinning_rod,
                     validation.SpinningRodFrame, validation.SpinningRodExpected, validation.SpinningRodMeasured,
                     validation.SpinningRodCheck, validation.SpinningRodValidationResult):
            tree = ast.parse(textwrap.dedent(inspect.getsource(item)))
            with self.subTest(item=item.__name__):
                self.assertEqual([n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))], [])
        module = ast.parse(Path(validation.__file__).read_text(encoding="utf-8"))
        top = [n for n in module.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
        names += [alias.name for n in top if isinstance(n, ast.Import) for alias in n.names]
        self.assertFalse([name for name in names if name.split(".")[0] == "solving"], names)


if __name__ == "__main__":
    unittest.main()
