"""
Unit tests for the plastic uniaxial-bar validation case.

Run with:
    python -m unittest tests.test_plastic_bar_validation -v

All inputs are synthetic; the real solves are verified by the task's gates.
"""

import json
import unittest
from pathlib import Path

import numpy as np

from core import pipeline_config as cfg, run_layout
from core.logging_setup import PipelineError
from postprocessing import validation

REPO = Path(__file__).resolve().parent.parent

CURVE = [(0.0, 24.0), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5)]
E = 21000.0
LENGTH, WIDTH, HEIGHT = 400.0, 20.0, 20.0
AREA = WIDTH * HEIGHT


def material(points=CURVE):
    return {
        "name": "unit_plastic", "youngs_modulus": E, "poissons_ratio": 0.3,
        "yield_strength": points[0][1],
        "plasticity": {
            "model": "von_mises_isotropic", "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [{"plastic_strain": e, "true_stress": s} for e, s in points],
        },
    }


def curve_of(points=CURVE):
    return material(points)["plasticity"]["hardening_curve"]


def spec(stress, **extra):
    base = {"case": "bar_bilinear_plastic", "target": "load_face", "direction": 0,
            "force": stress * AREA, "length": LENGTH, "width": WIDTH, "height": HEIGHT}
    base.update(extra)
    return base


def make_parsed(face_displacement, peeq=0.0, axial_stress=0.0, extras=True):
    """Six nodes along x at 0, 100, 200, 300, 400, 400; the last two are the
    loaded face."""
    x = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 400.0])
    displacement = np.zeros((6, 3))
    displacement[4:, 0] = face_displacement
    parsed = {"node_ids": np.arange(1, 7), "displacement": displacement,
              "disp_magnitude": np.linalg.norm(displacement, axis=1)}
    if extras:
        parsed["coordinates"] = np.column_stack([x, np.zeros(6), np.zeros(6)])
        parsed["peeq"] = np.full(6, float(peeq))
        stress = np.zeros((6, 6))
        stress[:, 0] = axial_stress
        parsed["stress"] = stress
    return parsed


NODE_SETS = {"LOAD_FACE": [5, 6]}


def run(stress, scale=1.0, **kwargs):
    reference, plastic_strain = validation.plastic_bar_reference(material(), stress, LENGTH)
    parsed = make_parsed(reference * scale, peeq=plastic_strain, axial_stress=stress,
                         extras=kwargs.pop("extras", True))
    return validation.validate_bar_bilinear_plastic(
        parsed, NODE_SETS, spec(stress, **kwargs), material()
    )


class PlasticStrainInversionTests(unittest.TestCase):
    def test_at_or_below_yield_is_zero(self):
        for stress in (0.0, 10.0, 24.0):
            with self.subTest(stress=stress):
                self.assertEqual(validation.plastic_strain_at_stress(curve_of(), stress), 0.0)

    def test_matches_the_hand_values(self):
        for stress, expected in ((40.0, 16.0 / 5250.0), (76.5, 0.01),
                                 (129.0, 0.02), (286.5, 0.05)):
            with self.subTest(stress=stress):
                self.assertAlmostEqual(
                    validation.plastic_strain_at_stress(curve_of(), stress), expected,
                    places=12)

    def test_above_the_curve_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            validation.plastic_strain_at_stress(curve_of(), 286.6)
        self.assertIn("above what the material's hardening curve can carry",
                      str(ctx.exception))

    def test_perfectly_plastic_above_yield_refused(self):
        with self.assertRaises(PipelineError):
            validation.plastic_strain_at_stress(curve_of([(0.0, 24.0)]), 24.1)
        self.assertEqual(
            validation.plastic_strain_at_stress(curve_of([(0.0, 24.0)]), 24.0), 0.0)

    def test_flat_segment_level_refused_and_above_it_works(self):
        flat = [(0.0, 24.0), (0.01, 50.0), (0.02, 50.0), (0.05, 80.0)]
        with self.assertRaises(PipelineError) as ctx:
            validation.plastic_strain_at_stress(curve_of(flat), 50.0)
        self.assertIn("indeterminate", str(ctx.exception))
        self.assertAlmostEqual(
            validation.plastic_strain_at_stress(curve_of(flat), 65.0), 0.035, places=12)

    def test_negative_stress_refused(self):
        with self.assertRaises(PipelineError):
            validation.plastic_strain_at_stress(curve_of(), -1.0)


class ReferenceTests(unittest.TestCase):
    def test_design_record_hand_values(self):
        for stress, elongation, plastic_strain in (
            (20.0, 0.380952, 0.0), (40.0, 1.98095, 0.0030476),
            (76.5, 5.45714, 0.01), (129.0, 10.45714, 0.02),
        ):
            with self.subTest(stress=stress):
                got, got_plastic = validation.plastic_bar_reference(material(), stress, LENGTH)
                self.assertAlmostEqual(got, elongation, delta=elongation * 1e-5)
                self.assertAlmostEqual(got_plastic, plastic_strain, places=6)


class ValidatorTests(unittest.TestCase):
    def test_exact_answer_passes_in_both_regimes(self):
        for stress, regime in ((20.0, "elastic_control"), (40.0, "plastic"),
                               (129.0, "plastic")):
            with self.subTest(stress=stress):
                result = run(stress)
                self.assertTrue(result.passed)
                self.assertEqual(result.regime, regime)
                self.assertAlmostEqual(result.relative_error, 0.0, places=12)

    def test_regime_tolerances(self):
        self.assertEqual(run(20.0).tolerance, cfg.VALIDATION_PLASTIC_CONTROL_REL_TOL)
        self.assertEqual(run(40.0).tolerance, cfg.VALIDATION_PLASTIC_REL_TOL)
        self.assertLess(cfg.VALIDATION_PLASTIC_CONTROL_REL_TOL, cfg.VALIDATION_PLASTIC_REL_TOL)

    def test_elastic_control_uses_the_tighter_tolerance(self):
        # 0.07 percent off: outside the control tolerance (0.05 percent),
        # inside the plastic tolerance (0.1 percent).
        self.assertFalse(run(20.0, scale=1.0007).passed)
        self.assertTrue(run(40.0, scale=1.0007).passed)

    def test_scale_straddles_both_gates(self):
        # 0.03 percent off: inside both the control tolerance (0.05 percent)
        # and the plastic tolerance (0.1 percent).
        self.assertTrue(run(20.0, scale=1.0003).passed)
        self.assertTrue(run(40.0, scale=1.0003).passed)
        # 0.15 percent off: outside both.
        self.assertFalse(run(20.0, scale=1.0015).passed)
        self.assertFalse(run(40.0, scale=1.0015).passed)

    def test_provisional_tolerance_constants(self):
        self.assertEqual(cfg.VALIDATION_PLASTIC_CONTROL_REL_TOL, 0.0005)
        self.assertEqual(cfg.VALIDATION_PLASTIC_REL_TOL, 0.001)
        self.assertLess(cfg.VALIDATION_PLASTIC_CONTROL_REL_TOL,
                        cfg.VALIDATION_PLASTIC_REL_TOL)

    def test_plastic_case_fails_beyond_one_percent(self):
        self.assertFalse(run(40.0, scale=1.02).passed)
        self.assertFalse(run(40.0, scale=0.98).passed)

    def test_a_plastic_card_that_did_nothing_fails(self):
        # An elastic answer (no plastic strain) where plastic strain is expected.
        elastic_only = 40.0 / E * LENGTH
        parsed = make_parsed(elastic_only)
        result = validation.validate_bar_bilinear_plastic(
            parsed, NODE_SETS, spec(40.0), material())
        self.assertFalse(result.passed)

    def test_tolerance_override(self):
        self.assertTrue(run(40.0, scale=1.02, tolerance=0.05).passed)

    def test_sign_of_force_does_not_matter(self):
        reference, plastic_strain = validation.plastic_bar_reference(material(), 40.0, LENGTH)
        parsed = make_parsed(-reference, peeq=plastic_strain, axial_stress=-40.0)
        result = validation.validate_bar_bilinear_plastic(
            parsed, NODE_SETS, spec(40.0, force=-40.0 * AREA), material())
        self.assertTrue(result.passed)

    def test_material_without_a_curve_refused(self):
        plain = {"name": "p", "youngs_modulus": E, "poissons_ratio": 0.3}
        with self.assertRaises(PipelineError) as ctx:
            validation.validate_bar_bilinear_plastic(
                make_parsed(1.0), NODE_SETS, spec(40.0), plain)
        self.assertIn("needs a material with a plasticity curve", str(ctx.exception))

    def test_stress_beyond_the_curve_refused(self):
        with self.assertRaises(PipelineError):
            validation.validate_bar_bilinear_plastic(
                make_parsed(1.0), NODE_SETS, spec(300.0), material())

    def test_bad_dimensions_refused(self):
        with self.assertRaises(PipelineError):
            validation.validate_bar_bilinear_plastic(
                make_parsed(1.0), NODE_SETS, spec(40.0, width=0.0), material())

    def test_missing_face_nodes_refused(self):
        with self.assertRaises(PipelineError):
            validation.validate_bar_bilinear_plastic(
                make_parsed(1.0), {"LOAD_FACE": [99]}, spec(40.0), material())


class SecondaryEvidenceTests(unittest.TestCase):
    def test_central_region_values(self):
        result = run(40.0)
        self.assertEqual(result.central_region_nodes, 3)  # x = 100, 200, 300
        self.assertAlmostEqual(result.max_peeq, 16.0 / 5250.0, places=12)
        self.assertAlmostEqual(result.central_peeq_difference, 0.0, places=12)
        self.assertAlmostEqual(result.central_stress_relative_error, 0.0, places=12)

    def test_secondary_evidence_does_not_gate(self):
        reference, plastic_strain = validation.plastic_bar_reference(material(), 40.0, LENGTH)
        parsed = make_parsed(reference, peeq=plastic_strain * 5.0, axial_stress=99.0)
        result = validation.validate_bar_bilinear_plastic(
            parsed, NODE_SETS, spec(40.0), material())
        self.assertTrue(result.passed)
        self.assertGreater(abs(result.central_peeq_difference), 0.0)
        self.assertGreater(abs(result.central_stress_relative_error), 0.5)

    def test_absent_when_results_carry_nothing_extra(self):
        result = run(40.0, extras=False)
        self.assertTrue(result.passed)
        self.assertIsNone(result.max_peeq)
        self.assertIsNone(result.central_mean_peeq)
        self.assertIsNone(result.central_mean_axial_stress)
        self.assertEqual(result.central_region_nodes, 0)
        self.assertIn("not available", result.report())


class OutputTests(unittest.TestCase):
    def test_as_data_is_structured_and_serialisable(self):
        for scale in (1.0, 1.05):
            with self.subTest(scale=scale):
                data = run(40.0, scale=scale).as_data()
                json.dumps(data)
                self.assertIsInstance(data["passed"], bool)
                self.assertEqual(data["case"], "bar_bilinear_plastic")
                self.assertIn(data["regime"], ("elastic_control", "plastic"))
                self.assertIsInstance(data["relative_error"], float)

    def test_report_text(self):
        passed = run(40.0).report()
        failed = run(40.0, scale=1.05).report()
        self.assertIn("PLASTIC BAR VALIDATION", passed)
        self.assertIn("Result             : PASS", passed)
        self.assertIn("Result             : FAIL", failed)
        self.assertIn("plastic (applied stress above the initial yield)", passed)
        self.assertIn("elastic control", run(20.0).report())
        self.assertIn("checks the pipeline's solve", passed)


class RegistrationTests(unittest.TestCase):
    """Static checks that run.py dispatches the case and guards it. The wiring is
    exercised with a real solve in the task's gates."""

    def setUp(self):
        self.text = (REPO / "run.py").read_text(encoding="utf-8")

    def test_case_is_registered(self):
        self.assertIn('"bar_bilinear_plastic": validation.validate_bar_bilinear_plastic',
                      self.text)

    def test_case_needs_plasticity_on(self):
        self.assertIn("Validation case 'bar_bilinear_plastic' is only meaningful with",
                      self.text)

    def test_structured_report_is_written_only_for_results_that_provide_it(self):
        self.assertIn('hasattr(result, "as_data")', self.text)
        self.assertIn("run_layout.validation_report_file(", self.text)


if __name__ == "__main__":
    unittest.main()
