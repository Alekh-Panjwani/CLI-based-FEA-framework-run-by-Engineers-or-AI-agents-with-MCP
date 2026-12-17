"""
Unit tests for the first-principles reference of the plasticity + large-deflection
cantilever validation (postprocessing/plastic_ld_reference.py).

Run with:
    python -m unittest tests.test_plastic_ld_reference -v

No finite-element number is used anywhere. The known answers are (a) closed forms and
independent quadratures computed in the tests, (b) the classical elastica values, and
(c) the numbers the Tester's independent numpy reference wrote into PREREG_1 before any FE
result existed (shear-free from-clamp tip pose, reference-only effect sizes). PROVISIONAL.
"""

import json
import math
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import plastic_ld_reference as ref

REPO = Path(__file__).resolve().parent.parent
MATERIAL = json.loads((REPO / "core/materials/library/benchmark_plastic_finite_strain.json")
                      .read_text(encoding="utf-8"))
B = H_SEC = 20.0
L = 400.0
KGA = ref.shear_stiffness(21000.0, 0.3, B, H_SEC)
HUGE_KGA = 1.0e30


def law():
    return ref.SectionLaw.from_material(MATERIAL, B, H_SEC)


class SectionLawTests(unittest.TestCase):
    def test_the_hardening_convention_is_total_strain_tangent_4200(self):
        lw = law()
        self.assertAlmostEqual(lw.Et, 4200.0, places=9)        # not 5250: a 20 percent error
        self.assertAlmostEqual(lw.My, 32000.0, places=6)
        self.assertAlmostEqual(lw.Mp, 48000.0, places=6)
        self.assertAlmostEqual(lw.moment(2.0 * lw.ky), 48000.0, places=6)

    def test_moment_against_independent_fibre_quadrature(self):
        lw = law()
        z = np.linspace(-lw.d, lw.d, 400001)
        for ratio in (0.3, 0.9999, 1.0, 1.0001, 2.0, 5.0, 20.0, 100.0):
            k = ratio * lw.ky
            eps = np.abs(k * z)
            sig = np.where(eps <= lw.ey, lw.E * eps, lw.sy + lw.Et * (eps - lw.ey)) * np.sign(z)
            m = float(np.trapezoid(sig * z * B, z))
            self.assertAlmostEqual(lw.moment(k) / m, 1.0, delta=2e-9, msg=f"kappa/ky={ratio}")

    def test_the_table_reading_reproduces_the_table_rows(self):
        lw = law()
        for eps_p, sigma in ((0.01, 76.5), (0.05, 286.5), (0.4, 2124.0)):
            eps_total = lw.ey + eps_p + (sigma - lw.sy) / lw.E - (eps_p * 0)   # eps = ey + (sigma - sy)/Et
            eps_total = lw.ey + (sigma - lw.sy) / lw.Et
            self.assertAlmostEqual(lw.sy + lw.H * (eps_total - sigma / lw.E), sigma, places=9)

    def test_slope_is_continuous_and_the_moment_strictly_increasing(self):
        lw = law()
        below, above = lw.slope(lw.ky * (1 - 1e-9)), lw.slope(lw.ky * (1 + 1e-9))
        self.assertAlmostEqual(above / below, 1.0, delta=1e-8)
        ks = np.linspace(0.0, 0.01, 800)
        ms = np.array([lw.moment(k) for k in ks])
        self.assertTrue(np.all(np.diff(ms) > 0.0))

    def test_inverse_round_trip(self):
        lw = law()
        for k in (1e-5, lw.ky, 2e-4, 7e-4, 2.2e-3, 6e-3):
            self.assertAlmostEqual(lw.kappa_of_moment(lw.moment(k)) / k, 1.0, delta=1e-12)

    def test_a_moment_past_the_table_is_refused_not_a_number(self):
        with self.assertRaises(ref.ReferenceRefused):
            law().kappa_of_moment(1.0e7)

    def test_a_table_that_is_not_linear_is_refused(self):
        bad = json.loads(json.dumps(MATERIAL))
        bad["plasticity"]["hardening_curve"][3]["true_stress"] = 300.0
        with self.assertRaises(ref.ReferenceRefused) as ctx:
            ref.SectionLaw.from_material(bad, B, H_SEC)
        self.assertIn("not linear", str(ctx.exception))
        wrong_start = json.loads(json.dumps(MATERIAL))
        wrong_start["plasticity"]["hardening_curve"][0]["true_stress"] = 30.0
        with self.assertRaises(ref.ReferenceRefused):
            ref.SectionLaw.from_material(wrong_start, B, H_SEC)

    def test_perfectly_plastic_limit_reproduces_the_closed_form(self):
        epp = ref.SectionLaw(21000.0, 24.0, 0.0, B, H_SEC)
        for ratio in (1.5, 4.0):
            k = ratio * epp.ky
            exact = 1.5 * epp.My - 0.5 * epp.My / ratio ** 2
            self.assertAlmostEqual(epp.moment(k) / exact, 1.0, delta=1e-12)
        with self.assertRaises(ref.ReferenceRefused):
            epp.kappa_of_moment(epp.Mp * (1.0 - 1e-7))


class ReferenceLimitsTests(unittest.TestCase):
    def test_elastic_limit_is_the_elastica(self):
        el = ref.SectionLaw.purely_elastic(21000.0, B, H_SEC)
        ei = 21000.0 * B * H_SEC ** 3 / 12.0
        # PREREG 1.5 S4 values (independent Gauss-Legendre quadrature of the elastica first integral)
        for alpha, y_over_l, advance_over_l, phi_tip in ((1.0, 0.301721, 0.056433, 0.461352),
                                                         (0.1, 0.033295, None, None)):
            r = ref.large_deflection_from_station(alpha * ei / L ** 2, L, 0.0, el, HUGE_KGA)
            self.assertAlmostEqual(r["dy"] / L, y_over_l, delta=2e-6, msg=f"alpha={alpha}")
            if advance_over_l is not None:
                self.assertAlmostEqual((L - r["x_advance"]) / L, advance_over_l, delta=2e-6)
                self.assertAlmostEqual(r["phi_tip"], phi_tip, delta=2e-6)

    def test_small_deflection_limit(self):
        el = ref.SectionLaw.purely_elastic(21000.0, B, H_SEC)
        ei = 21000.0 * B * H_SEC ** 3 / 12.0
        p = 1e-4 * ei / L ** 2
        r = ref.large_deflection_from_station(p, L, 0.0, el, HUGE_KGA)
        self.assertAlmostEqual(r["dy"] / (p * L ** 3 / (3 * ei)), 1.0, delta=5e-6)
        twin = ref.linear_twin_from_station(p, L, 0.0, el, HUGE_KGA)
        self.assertAlmostEqual(twin["dy"] / (p * L ** 3 / (3 * ei)), 1.0, delta=1e-12)

    def test_the_linear_twin_matches_a_virtual_work_trapezoid(self):
        lw = law()
        p = 300.0
        x = np.linspace(0.0, L, 4001)
        kappa = np.array([lw.kappa_of_moment(p * (L - xi)) for xi in x])
        d_virtual = float(np.trapezoid(kappa * (L - x), x))
        twin = ref.linear_twin_from_station(p, L, 0.0, lw, HUGE_KGA)
        self.assertAlmostEqual(twin["dy"] / d_virtual, 1.0, delta=2e-5)

    def test_integration_step_convergence(self):
        lw = law()
        coarse = ref.large_deflection_from_station(350.0, 380.0, 0.03, lw, KGA, 400)
        fine = ref.large_deflection_from_station(350.0, 380.0, 0.03, lw, KGA, 3200)
        self.assertAlmostEqual(coarse["dy"] / fine["dy"], 1.0, delta=1e-8)
        cheap = ref.large_deflection_from_station(350.0, 380.0, 0.03, lw, KGA, ref.N_STEPS_SENSITIVITY)
        self.assertAlmostEqual(cheap["dy"] / fine["dy"], 1.0, delta=1e-6)

    def test_restart_from_the_station_reproduces_the_clamp_start_tip(self):
        lw = law()
        for p in (250.0, 350.0):
            pose = ref.large_deflection_from_clamp(p, L, 20.0, lw, KGA)
            restart = ref.large_deflection_from_station(p, L - 20.0, pose["phi_station"], lw, KGA)
            self.assertAlmostEqual(restart["dy"], pose["y_tip"] - pose["y_station"], delta=1e-6)

    def test_perfectly_plastic_dead_load_envelope(self):
        epp = ref.SectionLaw(21000.0, 24.0, 0.0, B, H_SEC)
        collapse = epp.Mp / L
        for fraction in (0.9, 0.99, 0.999):
            p = fraction * collapse
            r = ref.large_deflection_from_station(p, L, 0.0, epp, HUGE_KGA)
            m0 = p * r["x_advance"]
            # P L cos(phi_tip) <= P x_tip <= Mp (the first inequality is exact for monotone phi)
            self.assertLessEqual(p * L * math.cos(r["phi_tip"]), m0 * (1 + 1e-9))
            self.assertLessEqual(m0, epp.Mp * (1 + 1e-9))
        for fraction in (1.5, 3.0):
            with self.assertRaises(PipelineError):
                ref.large_deflection_from_station(fraction * collapse, L, 0.0, epp, HUGE_KGA)

    def test_a_load_past_the_table_is_refused_not_a_number(self):
        short_table = ref.SectionLaw(21000.0, 24.0, 5250.0, B, H_SEC, plastic_strain_limit=0.01)
        with self.assertRaises(PipelineError):
            ref.large_deflection_from_station(350.0, L, 0.0, short_table, KGA)


class Prereg2OracleTests(unittest.TestCase):
    """PREREG_2 section 8.1: the Tester's independent numpy reference (tref.py, oracle2_output.txt)
    for the twin rotation observable d_theta. Hard-coded digits; no FE number. PROVISIONAL."""

    # (function, force, start angle, d_theta, phi_tip, dy, d_sin)
    ORACLE = (
        ("lin", 350.0, 0.035, 0.240550998, 0.275550998, 80.79075422, 0.237084335),
        ("lin", 400.0, 0.04, 0.298822572, 0.338822572, 98.42626193, 0.292387501),
        ("lin", 250.0, 0.02, 0.131306448, 0.151306448, 44.82525043, 0.130731116),
        ("nl", 350.0, 0.03, 0.229505969, 0.259505969, 75.32543820, 0.226607594),
        ("nl", 400.0, 0.04, 0.279185617, 0.319185617, 92.11588250, 0.273804081),
    )

    def test_the_oracle_numbers(self):
        for kind, p, start, d_theta, phi_tip, dy, d_sin in self.ORACLE:
            fn = ref.linear_twin_from_station if kind == "lin" else ref.large_deflection_from_station
            r = fn(p, 380.0, start, law(), KGA)
            msg = f"{kind} {p} N"
            self.assertAlmostEqual(r["d_theta"] / d_theta, 1.0, delta=1e-6, msg=msg)
            self.assertAlmostEqual(r["phi_tip"] / phi_tip, 1.0, delta=1e-6, msg=msg)
            self.assertAlmostEqual(r["d_sin"] / d_sin, 1.0, delta=1e-6, msg=msg)
            self.assertAlmostEqual(r["dy"] / dy, 1.0, delta=5e-6, msg=msg)

    def test_d_theta_is_phi_tip_minus_the_start_angle(self):
        for fn in (ref.linear_twin_from_station, ref.large_deflection_from_station):
            r = fn(350.0, 380.0, 0.03, law(), KGA)
            self.assertAlmostEqual(r["d_theta"], r["phi_tip"] - 0.03, places=12)

    def test_the_twin_d_theta_does_not_depend_on_the_start_angle_but_its_dy_does(self):
        a = ref.linear_twin_from_station(350.0, 380.0, 0.0, law(), KGA)
        b = ref.linear_twin_from_station(350.0, 380.0, 0.05, law(), KGA)
        self.assertAlmostEqual(a["d_theta"], b["d_theta"], places=14)
        self.assertAlmostEqual(b["dy"] - a["dy"], 0.05 * 380.0, places=9)        # theta1 x Lrem, no asin

    def test_the_twin_start_angle_is_theta_not_a_sine(self):
        """Mutation guard: asin of the start angle would move dy by (asin(t) - t) x Lrem."""
        t = 0.035
        r = ref.linear_twin_from_station(350.0, 380.0, t, law(), KGA)
        wrong = ref.linear_twin_from_station(350.0, 380.0, math.asin(t), law(), KGA)
        self.assertGreater(abs(wrong["dy"] / r["dy"] - 1.0), 3e-5)
        self.assertAlmostEqual(r["dy"] / 80.79075422, 1.0, delta=5e-6)

    def test_the_status_note_is_in_the_twin_docstring_verbatim(self):
        note = ("STATUS: round-1 calibration ended INCONCLUSIVE (stop rule S8): the linear-twin d(sin) observable "
                "was wrong (sin versus theta); round 2 fixed the observable (theta); verification passed V1, V2, V3 "
                "on out-of-sample cells; tolerances are PROVISIONAL; the case is still without a menu path "
                "(INCOMPLETE, PENDING: menu path)")
        self.assertIn(note, ref.linear_twin_from_station.__doc__)
        current = ("CURRENT (2026-12-17): the 'PENDING: menu path' above is dated; the case now has a menu path "
                   "(guided setup, known-answer entry, tagging/setup_run.py). It stays tet-only with PROVISIONAL tolerances.")
        self.assertIn(note + "\n    " + current, ref.linear_twin_from_station.__doc__)   # G2.8.3.a
        self.assertIn("REFERENCE-ONLY", ref.linear_twin_from_station.__doc__)


class PreregCrossCheckTests(unittest.TestCase):
    """Numbers the Tester computed with an independent numpy reference BEFORE any FE result
    (PREREG_1 1.7 and 1.6, with PREREG_1_AMENDMENT_1)."""

    def test_shear_free_from_clamp_tip_pose(self):
        lw = law()
        table = {250.0: (397.15086307, 44.58104029, 0.1493440131),
                 300.0: (394.63435369, 60.89662084, 0.2046686602),
                 350.0: (391.33641443, 77.00979760, 0.2601144170),
                 400.0: (387.36873578, 92.54093193, 0.3139697084)}
        for p, (x_tip, y_tip, sin_tip) in table.items():
            r = ref.large_deflection_from_station(p, L, 0.0, lw, HUGE_KGA)
            self.assertAlmostEqual(r["x_advance"] / x_tip, 1.0, delta=1e-7, msg=f"x {p}")
            self.assertAlmostEqual(r["dy"] / y_tip, 1.0, delta=1e-7, msg=f"y {p}")
            self.assertAlmostEqual(r["sin_tip"] / sin_tip, 1.0, delta=1e-7, msg=f"sin {p}")

    def test_beyond_station_nominal_and_effects(self):
        lw = law()
        nominal = {250.0: 44.4038, 350.0: 76.7131, 400.0: 92.1869}
        same = {250.0: -1.697, 350.0: -4.587, 400.0: -6.415}
        own = {250.0: -1.905, 350.0: -5.072, 400.0: -7.062}
        for p in nominal:
            s = ref.discrimination_sizes(p, L, 20.0, lw, KGA)
            self.assertAlmostEqual(s["nominal"]["dy"], nominal[p], delta=6e-4)
            self.assertAlmostEqual(100 * s["sizes"]["LD_same"]["dy"], same[p], delta=1.5e-3)
            self.assertAlmostEqual(100 * s["sizes"]["LD_own"]["dy"], own[p], delta=1.5e-3)

    def test_break_sizes_at_350_and_400(self):
        lw = law()
        # (dy %, d(sin) %) from PREREG_1 section 6, at 350 N and 400 N
        expected = {350.0: {"B2": (-16.2, -19.3), "B3": (-12.6, -14.0), "B4": (-9.4, -11.8),
                            "B5": (-8.3, -9.3), "B6": (9.9, 13.1), "B7": (3.80, 4.85)},
                    400.0: {"B2": (-15.1, -18.0), "B3": (-12.7, -14.2), "B4": (-7.8, -10.1),
                            "B5": (-8.4, -9.4), "B6": (8.1, 10.9), "B7": (5.30, 6.80)}}
        for p, rows in expected.items():
            s = ref.discrimination_sizes(p, L, 20.0, lw, KGA)
            for name, (dy, ds) in rows.items():
                self.assertAlmostEqual(100 * s["sizes"][name]["dy"], dy, delta=0.06, msg=f"{name} dy {p}")
                self.assertAlmostEqual(100 * s["sizes"][name]["d_sin"], ds, delta=0.06, msg=f"{name} ds {p}")

    def test_ceilings_against_the_amended_table(self):
        lw = law()
        # PREREG_1 4.3 with AMENDMENT_1, percent. dy/R: the table rounds the B7 size (3.804) that
        # this code reproduces as 3.8006 (0.09 percent apart), hence the 1.5e-3 relative band.
        table = {250.0: (0.475, 0.581), 350.0: (1.268, 1.537), 400.0: (1.768, 2.110)}
        for p, (dy, ds) in table.items():
            c = ref.discrimination_ceilings(ref.discrimination_sizes(p, L, 20.0, lw, KGA))
            self.assertAlmostEqual(100 * c["dy"] / dy, 1.0, delta=1.5e-3, msg=f"dy {p}")
            self.assertAlmostEqual(100 * c["R"] / dy, 1.0, delta=1.5e-3, msg=f"R {p}")
            self.assertAlmostEqual(100 * c["d_sin"] / ds, 1.0, delta=1.5e-3, msg=f"ds {p}")
            self.assertEqual(c["limiting_dy"], "B7")

    def test_the_window_is_closed_at_250_and_open_at_350(self):
        lw = law()
        c250 = ref.discrimination_ceilings(ref.discrimination_sizes(250.0, L, 20.0, lw, KGA))
        c350 = ref.discrimination_ceilings(ref.discrimination_sizes(350.0, L, 20.0, lw, KGA))
        self.assertLess(c250["dy"], 0.006)     # below the 0.6 percent floor of the tolerance rule
        self.assertGreater(c350["dy"], 0.006)

    def test_c1_tolerance_is_a_third_of_the_lever_arm_effect(self):
        lw = law()
        tol, x_tip = ref.tolerance_c1(350.0, L, lw, KGA, 1.0 / 3.0)
        self.assertAlmostEqual(x_tip, 391.33641443, delta=1e-5)
        self.assertAlmostEqual(100 * tol, 0.738, delta=0.001)       # PREREG 2.5: 0.738 percent at 350 N

    def test_finite_strain_variant_is_a_tiny_sensitivity(self):
        lw = law()
        fs = ref.FiniteStrainLaw(lw)
        base = ref.large_deflection_from_station(350.0, 380.0, 0.034, lw, KGA, 200)
        var = ref.large_deflection_from_station(350.0, 380.0, 0.034, fs, KGA, 200)
        self.assertLess(abs(var["dy"] / base["dy"] - 1.0), 1e-4)    # PREREG 1.6: -0.0010 percent


if __name__ == "__main__":
    unittest.main()
