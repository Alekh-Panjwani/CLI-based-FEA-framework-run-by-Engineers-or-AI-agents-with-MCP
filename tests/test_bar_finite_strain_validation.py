"""
Unit tests for the finite-strain plastic bar validation case (D12).

Run with:
    python -m unittest tests.test_bar_finite_strain_validation -v

All inputs are synthetic; the real solves are verified by the task's gates
(see the plasticity_bar_finite_strain project's own acceptance report).
"""

import json
import unittest
from pathlib import Path

import numpy as np

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from postprocessing import validation

REPO = Path(__file__).resolve().parent.parent

E = 21000.0
NU = 0.3
LENGTH, WIDTH, HEIGHT = 400.0, 20.0, 20.0
AREA0 = WIDTH * HEIGHT

CURVE_POINTS = [
    (0.0, 24.0), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5),
    (0.10, 549.0), (0.20, 1074.0), (0.30, 1599.0), (0.40, 2124.0),
]


def curve():
    return [{"plastic_strain": e, "true_stress": s} for e, s in CURVE_POINTS]


def material():
    return {
        "name": "unit_finite_strain", "youngs_modulus": E, "poissons_ratio": NU,
        "yield_strength": 24.0,
        "plasticity": {
            "model": "von_mises_isotropic", "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": curve(),
        },
    }


# --------------------------------------------------------------------------- #
# Independently recomputed H1 known answers (closed form, Newton on sigma
# solved FORWARD from the target engineering strain - a different route from
# hencky_h1_strain_for_force's own fixed-point-on-force iteration, so this is
# a genuine cross-check, not a restatement of the same code path).
# --------------------------------------------------------------------------- #

def _independent_h1_force_for_strain(e):
    """Forward solve: given a target engineering strain e, find sigma from
    ln(1+e) = sigma/E + ep(sigma) by Newton's method, then F = sigma * A0 *
    area_ratio. Used only to build known-answer test fixtures."""
    import math
    ln1pe = math.log(1.0 + e)
    sigma = ln1pe * E
    for _ in range(200):
        ep = max(0.0, (sigma - 24.0) / 5250.0)
        residual = sigma / E + ep - ln1pe
        derivative = 1.0 / E + (1.0 / 5250.0 if sigma > 24.0 else 0.0)
        sigma -= residual / derivative
    ep = max(0.0, (sigma - 24.0) / 5250.0)
    lateral = -NU * sigma / E - ep / 2.0
    area_ratio = math.exp(2.0 * lateral)
    force = sigma * AREA0 * area_ratio
    return force, sigma, ep, area_ratio


class H1KnownAnswerTests(unittest.TestCase):
    """e=0.02 and e=0.10, independently recomputed (forward Newton on strain,
    not the validator's own fixed-point-on-force route), checked to 1e-6."""

    def test_e0p02(self):
        force, sigma, ep, area_ratio = _independent_h1_force_for_strain(0.02)
        self.assertAlmostEqual(force, 40223.861, delta=40223.861 * 1e-6)
        h1 = validation.hencky_h1_strain_for_force(
            force, LENGTH, WIDTH, HEIGHT, E, NU, curve()
        )
        self.assertAlmostEqual(h1["e"], 0.02, delta=1e-6)
        self.assertAlmostEqual(h1["sigma"], sigma, delta=sigma * 1e-6)
        self.assertAlmostEqual(h1["ep"], ep, delta=1e-6)
        self.assertAlmostEqual(h1["area_ratio"], area_ratio, delta=1e-6)

    def test_e0p10(self):
        force, sigma, ep, area_ratio = _independent_h1_force_for_strain(0.10)
        self.assertAlmostEqual(force, 153770.266, delta=153770.266 * 1e-6)
        h1 = validation.hencky_h1_strain_for_force(
            force, LENGTH, WIDTH, HEIGHT, E, NU, curve()
        )
        self.assertAlmostEqual(h1["e"], 0.10, delta=1e-6)
        self.assertAlmostEqual(h1["sigma"], sigma, delta=sigma * 1e-6)
        self.assertAlmostEqual(h1["ep"], ep, delta=1e-6)
        self.assertAlmostEqual(h1["area_ratio"], area_ratio, delta=1e-6)

    def test_elastic_form_matches_classical_uniaxial_elastic_law(self):
        # hardening_curve=None: ep fixed at 0, lambda = exp(sigma/E) exactly.
        force = 5000.0
        h1 = validation.hencky_h1_strain_for_force(
            force, LENGTH, WIDTH, HEIGHT, E, NU, None
        )
        sigma = h1["sigma"]
        import math
        self.assertAlmostEqual(h1["e"], math.exp(sigma / E) - 1.0, delta=1e-9)
        self.assertEqual(h1["ep"], 0.0)

    def test_refuses_nonpositive_inputs(self):
        with self.assertRaises(PipelineError):
            validation.hencky_h1_strain_for_force(-1.0, LENGTH, WIDTH, HEIGHT, E, NU, curve())
        with self.assertRaises(PipelineError):
            validation.hencky_h1_strain_for_force(1000.0, LENGTH, 0.0, HEIGHT, E, NU, curve())


# --------------------------------------------------------------------------- #
# Area/strain measurement on synthetic nodal fields with an exactly known
# area ratio.
# --------------------------------------------------------------------------- #

class AreaMeasurementTests(unittest.TestCase):
    def _make_fields(self, uy_at_face1, uz_at_face2):
        """Nodes at mid-span (x=200) on the two outer lateral faces (y=20
        plane, z=20 plane), each carrying a known displacement."""
        coords = np.array([
            [200.0, 20.0, 5.0],   # face1 (y=width)
            [200.0, 20.0, 15.0],  # face1 (y=width)
            [200.0, 5.0, 20.0],   # face2 (z=height)
            [200.0, 15.0, 20.0],  # face2 (z=height)
        ])
        disp = np.zeros((4, 3))
        disp[0:2, 1] = uy_at_face1
        disp[2:4, 2] = uz_at_face2
        return coords, disp

    def test_known_area_ratio(self):
        # uy/width = -0.01, uz/height = -0.02 -> area_ratio = 0.99 * 0.98
        coords, disp = self._make_fields(uy_at_face1=-0.2, uz_at_face2=-0.4)
        ratio = validation.bar_section_area_ratio(coords, disp, LENGTH, WIDTH, HEIGHT)
        self.assertAlmostEqual(ratio, 0.99 * 0.98, places=12)

    def test_zero_displacement_gives_unit_ratio(self):
        coords, disp = self._make_fields(uy_at_face1=0.0, uz_at_face2=0.0)
        ratio = validation.bar_section_area_ratio(coords, disp, LENGTH, WIDTH, HEIGHT)
        self.assertAlmostEqual(ratio, 1.0, places=12)

    def test_no_matching_nodes_refused(self):
        coords = np.array([[0.0, 0.0, 0.0]])
        disp = np.zeros((1, 3))
        with self.assertRaises(PipelineError):
            validation.bar_section_area_ratio(coords, disp, LENGTH, WIDTH, HEIGHT)


# --------------------------------------------------------------------------- #
# Full validator on synthetic results.
# --------------------------------------------------------------------------- #

BODY_IDS = list(range(1, 14))  # 13 body nodes, uniform fields
LOAD_FACE_IDS = [20, 21]


def _synthetic_parsed(force, target_e, scale_e=1.0,
                      scale_force_identity=1.0, scale_table_identity=1.0,
                      scale_volume_identity=1.0, nonuniform=False):
    """
    Build a parsed-results dict whose fields are internally consistent with
    H1 at the material's own curve (so an unperturbed call passes every
    gate), with independent scale knobs that perturb exactly ONE identity at
    a time (each knob leaves the other three gated identities at their
    unperturbed, exactly-zero residual):

      scale_force_identity: scales the APPLIED FORCE value passed to the
          validator's analytical_spec only (not the force the fields
          themselves were built from) - identity (i) divides by this value
          (|F_applied - mean(S11)*A_current| / F_applied), while identity
          (iii) never references F_applied at all (only e_FE and the
          geometry-derived S11/area), so this perturbs (i) only.
      scale_table_identity: scales PEEQ alone, leaving S11 (and so (i) and
          (iii), which both depend on S11 but not PEEQ) untouched - perturbs
          (ii) only.
      scale_volume_identity: scales mean S11 alone (via the lateral log
          strain used for (iii)'s elastic-law check), while
          bar_section_area_ratio's own area_current is compensated (by
          adjusting the SAME lateral displacement nodes) so that identity
          (i) (which uses the UNSCALED force returned alongside, see
          force_identity_spec below) still reads exactly zero - perturbs
          (iii) only.
      scale_e: scales the loaded-face mean displacement alone - perturbs (v)
          only. e_FE does not otherwise appear in (i) (which compares
          F_applied against mean(S11)*A_current, with A_current from
          independent node geometry) or (iv) (S11/PEEQ spread) at all;
          identity (iii) DOES use e_FE directly (J_kinematic =
          (1+e_FE)*area_ratio), so the geometry's area_ratio is compensated
          here (inverse factor) to hold J_kinematic fixed at its
          unperturbed value, isolating (v) exactly.

    Returns (parsed, node_sets, force_for_spec) - force_for_spec is the force
    value the CALLER must pass as analytical_spec["force"] (equal to `force`
    unless scale_force_identity != 1.0, in which case it is scaled).
    """
    h1 = validation.hencky_h1_strain_for_force(force, LENGTH, WIDTH, HEIGHT, E, NU, curve())
    sigma, ep, area_ratio = h1["sigma"], h1["ep"], h1["area_ratio"]

    e_fe = h1["e"] * scale_e
    mean_ux = e_fe * LENGTH

    s11 = sigma
    peeq = ep * scale_table_identity if ep else 0.0

    # The area ratio the node geometry encodes. scale_volume_identity moves
    # s11 (identity iii's own input) while compensating the geometry so that
    # identity (i), measured against the ORIGINAL force, still reads exactly
    # zero. scale_force_identity leaves the geometry and S11 alone entirely -
    # see force_for_spec above, which carries that perturbation instead.
    # scale_e moves e_FE, which (iii) also depends on directly - compensate
    # the geometry's area_ratio by the inverse lambda factor so J_kinematic
    # stays fixed at its unperturbed value (identity (i) is unaffected by
    # this compensation, since (i) depends on area_ratio only through
    # A_current = area0*area_ratio, and force_for_spec below is adjusted to
    # match so (i) still reads exactly zero against the new A_current).
    geometry_area_ratio = area_ratio
    if scale_e != 1.0:
        lam_unperturbed = 1.0 + h1["e"]
        lam_perturbed = 1.0 + e_fe
        geometry_area_ratio = area_ratio * lam_unperturbed / lam_perturbed
    if scale_volume_identity != 1.0:
        s11 = sigma * scale_volume_identity
        geometry_area_ratio = force / (s11 * AREA0)
    # force_for_spec keeps identity (i) exactly zero against whatever
    # geometry_area_ratio and s11 ended up as (the scale_e compensation
    # above changes geometry_area_ratio; scale_force_identity is the only
    # knob that deliberately wants (i) to move, so it is applied last).
    force_for_spec = s11 * AREA0 * geometry_area_ratio * scale_force_identity

    n_body = len(BODY_IDS)
    n_face = len(LOAD_FACE_IDS)
    all_ids = BODY_IDS + LOAD_FACE_IDS
    n_total = len(all_ids)

    # Body nodes sit at an INTERIOR cross-section position (not on either
    # outer lateral face), so they never contaminate the mid-span area-ratio
    # measurement, which reads only the outer-face nodes added below.
    x = np.linspace(0.0, LENGTH, n_body)
    coords_body = np.column_stack(
        [x, np.full(n_body, WIDTH / 2.0), np.full(n_body, HEIGHT / 2.0)]
    )
    coords_face = np.column_stack(
        [np.full(n_face, LENGTH), np.full(n_face, WIDTH / 2.0), np.full(n_face, HEIGHT / 2.0)]
    )
    coordinates = np.vstack([coords_body, coords_face])

    disp = np.zeros((n_total, 3))
    disp[:n_body, 0] = mean_ux  # irrelevant for body nodes, kept 0 (not used)
    disp[n_body:, 0] = mean_ux  # loaded face carries the measured elongation

    # Mid-span lateral-face displacement nodes for bar_section_area_ratio:
    # add two extra nodes exactly at mid-span on each outer face.
    mid_coords = np.array([
        [LENGTH / 2.0, WIDTH, HEIGHT / 2.0],
        [LENGTH / 2.0, WIDTH / 2.0, HEIGHT],
    ])
    lateral_disp = (geometry_area_ratio ** 0.5) - 1.0  # symmetric split, see below
    # area_ratio = (1+u1/W)*(1+u2/H); use equal factors for simplicity.
    mid_disp = np.array([
        [0.0, lateral_disp * WIDTH, 0.0],
        [0.0, 0.0, lateral_disp * HEIGHT],
    ])
    coordinates = np.vstack([coordinates, mid_coords])
    disp = np.vstack([disp, mid_disp])
    mid_ids = [max(all_ids) + 1, max(all_ids) + 2]

    node_ids = np.array(all_ids + mid_ids)

    s11_field = np.full(n_total + 2, s11)
    peeq_field = np.full(n_total + 2, peeq)
    if nonuniform:
        s11_field[0] *= 1.5
        peeq_field[0] = peeq_field[0] * 1.5 if peeq_field[0] else 0.01

    stress = np.zeros((n_total + 2, 6))
    stress[:, 0] = s11_field

    parsed = {
        "node_ids": node_ids,
        "coordinates": coordinates,
        "displacement": disp,
        "stress": stress,
        "peeq": peeq_field,
    }
    node_sets = {"LOAD_FACE": LOAD_FACE_IDS, "BODY": BODY_IDS}
    return parsed, node_sets, force_for_spec


def _spec(force, nlgeom=True, plasticity=True, **extra):
    base = {
        "target": "LOAD_FACE", "direction": 0, "force": force,
        "length": LENGTH, "width": WIDTH, "height": HEIGHT,
        "nlgeom": nlgeom, "plasticity": plasticity,
    }
    base.update(extra)
    return base


class InconclusiveTests(unittest.TestCase):
    def test_not_nlgeom(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f, nlgeom=False), material()
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)
        self.assertIn("nlgeom", result.reason.lower())

    def test_not_plastic(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f, plasticity=False), material()
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)

    def test_neither_flag(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f, nlgeom=False, plasticity=False), material()
        )
        self.assertEqual(result.state, "inconclusive")

    def test_inconclusive_report_text(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f, nlgeom=False), material()
        )
        self.assertIn("INCONCLUSIVE", result.report())

    def test_material_without_curve_refused(self):
        plain = {"name": "p", "youngs_modulus": E, "poissons_ratio": NU}
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        with self.assertRaises(PipelineError):
            validation.validate_bar_plastic_finite_strain(
                parsed, node_sets, _spec(_f), plain
            )


class StrainDeviationBoundaryTests(unittest.TestCase):
    """strain scaled 1.00 and 1.04 PASS, 1.06 and 0.94 FAIL (tolerance 5%)."""

    def test_unperturbed_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, scale_e=1.00)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertTrue(result.passed)

    def test_scale_1p04_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, scale_e=1.04)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertTrue(result.passed)

    def test_scale_1p06_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, scale_e=1.06)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertFalse(result.passed)

    def test_scale_0p94_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, scale_e=0.94)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertFalse(result.passed)


class ForceIdentityBoundaryTests(unittest.TestCase):
    """force identity perturbed by 5e-5 PASS and 5e-4 FAIL (tolerance 1e-4)."""

    def test_perturb_5e_minus_5_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_force_identity=1.00005
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertTrue(result.passed)

    def test_perturb_5e_minus_4_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_force_identity=1.0005
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertFalse(result.passed)


class TableIdentityBoundaryTests(unittest.TestCase):
    """table identity perturbed by 2e-5 PASS and 2e-4 FAIL (tolerance 5e-5)."""

    def test_perturb_2e_minus_5_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_table_identity=1.00002
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertTrue(result.passed)

    def test_perturb_2e_minus_4_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_table_identity=1.0002
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertFalse(result.passed)


class VolumeIdentityBoundaryTests(unittest.TestCase):
    """volume identity perturbed by 5e-6 PASS and 5e-5 FAIL (tolerance 1e-5)."""

    def test_perturb_5e_minus_6_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_volume_identity=1.000005
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertTrue(result.passed)

    def test_perturb_5e_minus_5_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(
            153770.266, 0.10, scale_volume_identity=1.00005
        )
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertFalse(result.passed)


class UniformityTests(unittest.TestCase):
    def test_uniform_field_passes(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, nonuniform=False)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertEqual(result.s11_spread_rel, 0.0)
        self.assertTrue(result.passed)

    def test_nonuniform_field_fails(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10, nonuniform=True)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        self.assertGreater(result.s11_spread_rel, cfg.VALIDATION_FINITE_STRAIN_UNIFORMITY_REL_TOL)
        self.assertFalse(result.passed)


class ElasticControlTests(unittest.TestCase):
    def test_elastic_control_skips_table_identity(self):
        force = 5000.0
        parsed, node_sets, _f = _synthetic_parsed(force, 0.0)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(force), material()
        )
        self.assertEqual(result.regime, "elastic_control")
        self.assertIsNone(result.table_identity_rel)
        self.assertIn("skipped", result.report())


class ConstantsTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(cfg.VALIDATION_FINITE_STRAIN_FORCE_REL_TOL, 1e-4)
        self.assertEqual(cfg.VALIDATION_FINITE_STRAIN_TABLE_REL_TOL, 5e-5)
        self.assertEqual(cfg.VALIDATION_FINITE_STRAIN_VOLUME_REL_TOL, 1e-5)
        self.assertEqual(cfg.VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL, 0.05)
        self.assertEqual(
            cfg.VALIDATION_FINITE_STRAIN_UNYIELDED_DEVIATION_REL_TOL,
            cfg.VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL,
        )

    def test_ordering(self):
        self.assertLess(cfg.VALIDATION_FINITE_STRAIN_VOLUME_REL_TOL,
                        cfg.VALIDATION_FINITE_STRAIN_TABLE_REL_TOL)
        self.assertLess(cfg.VALIDATION_FINITE_STRAIN_TABLE_REL_TOL,
                        cfg.VALIDATION_FINITE_STRAIN_FORCE_REL_TOL)
        self.assertLess(cfg.VALIDATION_FINITE_STRAIN_FORCE_REL_TOL,
                        cfg.VALIDATION_FINITE_STRAIN_DEVIATION_REL_TOL)

    def test_nl_plastic_schedule_constants(self):
        self.assertEqual(cfg.NL_PLASTIC_INITIAL_INCREMENT, 0.05)
        self.assertEqual(cfg.NL_PLASTIC_MAX_INCREMENT, 0.05)
        self.assertEqual(cfg.NL_PLASTIC_INITIAL_INCREMENT, cfg.NL_PLASTIC_MAX_INCREMENT)
        # 1.0 / 0.05 = 20 increments.
        self.assertEqual(round(cfg.STEP_TIME_PERIOD / cfg.NL_PLASTIC_MAX_INCREMENT), 20)

    def test_other_schedule_constants_unchanged(self):
        self.assertEqual(cfg.NL_INITIAL_INCREMENT, 0.1)
        self.assertEqual(cfg.NL_MIN_INCREMENT, 1e-5)
        self.assertEqual(cfg.NL_MAX_INCREMENT, 1.0)


class OutputTests(unittest.TestCase):
    def test_as_data_is_structured_and_serialisable(self):
        parsed, node_sets, _f = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(_f), material()
        )
        data = result.as_data()
        json.dumps(data)
        self.assertIsInstance(data["passed"], bool)
        self.assertEqual(data["case"], "bar_plastic_finite_strain")

    def test_report_text_pass_fail(self):
        parsed_pass, node_sets, _f1 = _synthetic_parsed(153770.266, 0.10, scale_e=1.00)
        passed = validation.validate_bar_plastic_finite_strain(
            parsed_pass, node_sets, _spec(_f1), material()
        ).report()
        parsed_fail, node_sets2, _f2 = _synthetic_parsed(153770.266, 0.10, scale_e=1.06)
        failed = validation.validate_bar_plastic_finite_strain(
            parsed_fail, node_sets2, _spec(_f2), material()
        ).report()
        self.assertIn("FINITE-STRAIN BAR VALIDATION", passed)
        self.assertIn("Result             : PASS", passed)
        self.assertIn("Result             : FAIL", failed)


class RegistrationTests(unittest.TestCase):
    """Static checks that run.py dispatches the case and guards it."""

    def setUp(self):
        self.text = (REPO / "run.py").read_text(encoding="utf-8")

    def test_case_is_registered(self):
        self.assertIn(
            '"bar_plastic_finite_strain": validation.validate_bar_plastic_finite_strain',
            self.text,
        )

    def test_case_needs_both_flags(self):
        self.assertIn("Validation case 'bar_plastic_finite_strain' is only meaningful",
                      self.text)

    def test_nlgeom_injected_for_existing_plastic_validators(self):
        self.assertIn('spec["nlgeom"] = bool(analysis_options.nlgeom)', self.text)


# --------------------------------------------------------------------------- #
# A6: the two EXISTING plastic validators return INCONCLUSIVE under nlgeom.
# --------------------------------------------------------------------------- #

class ExistingValidatorsIncompatibleWithNlgeomTests(unittest.TestCase):
    def test_bar_bilinear_plastic_inconclusive_under_nlgeom(self):
        from tests.test_plastic_bar_validation import (
            material as bilinear_material, make_parsed, spec, NODE_SETS,
        )
        parsed = make_parsed(1.98095, peeq=0.0, axial_stress=40.0)
        result = validation.validate_bar_bilinear_plastic(
            parsed, NODE_SETS, spec(40.0, nlgeom=True), bilinear_material()
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)
        self.assertIn("nlgeom", result.reason.lower())
        self.assertIn("INCONCLUSIVE", result.report())

    def test_bar_bilinear_plastic_unaffected_without_nlgeom(self):
        from tests.test_plastic_bar_validation import (
            material as bilinear_material, make_parsed, spec, NODE_SETS,
        )
        parsed = make_parsed(1.98095, peeq=0.0, axial_stress=40.0)
        result = validation.validate_bar_bilinear_plastic(
            parsed, NODE_SETS, spec(40.0), bilinear_material()
        )
        self.assertNotEqual(result.state, "inconclusive")

    def test_cantilever_plastic_increment_inconclusive_under_nlgeom(self):
        # Minimal synthetic spec exercising only the nlgeom short-circuit,
        # which fires before any mesh/control-run access.
        mat = {
            "name": "pp", "youngs_modulus": E, "poissons_ratio": NU,
            "yield_strength": 24.0,
            "plasticity": {
                "model": "von_mises_isotropic", "stress_measure": "true",
                "strain_measure": "equivalent_plastic_logarithmic",
                "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0}],
            },
        }
        spec = {
            "target": "TIP", "length": 300.0, "width": 10.0, "height": 20.0,
            "station": 20.0, "slab_half_width": 3.5, "role": "control",
            "nlgeom": True,
        }
        result = validation.validate_cantilever_plastic_increment(
            parsed={}, node_sets={}, analytical_spec=spec, material=mat,
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)
        self.assertIn("nlgeom", result.reason.lower())


if __name__ == "__main__":
    unittest.main()
