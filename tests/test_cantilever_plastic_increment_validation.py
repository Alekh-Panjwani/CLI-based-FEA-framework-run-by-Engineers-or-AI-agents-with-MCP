"""
Unit tests for the cantilever plastic-increment validation case (decision
D11): a cantilever under a transverse tip load, perfectly plastic, validated
on the plastic increment of tip deflection BEYOND a station x1, excluding the
clamp's own boundary layer.

Run with:
    python -m unittest tests.test_cantilever_plastic_increment_validation -v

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

E = 21000.0
NU = 0.3
SIGMA_Y = 24.0
LENGTH, WIDTH, HEIGHT = 400.0, 20.0, 20.0
YC, ZC = HEIGHT / 2.0, WIDTH / 2.0


def material():
    return {
        "name": "unit_perfect_plastic", "youngs_modulus": E, "poissons_ratio": NU,
        "yield_strength": SIGMA_Y,
        "plasticity": {
            "model": "von_mises_isotropic", "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [{"plastic_strain": 0.0, "true_stress": SIGMA_Y}],
        },
    }


# --------------------------------------------------------------------------- #
# Reference-module known answers (recomputed independently, step 0 of D11)
# --------------------------------------------------------------------------- #

class BeamTheoryReferenceTests(unittest.TestCase):
    def test_whole_tip_plastic_increment_hand_values(self):
        # Independently recomputed via Simpson's rule (n=400000) outside this
        # module; agrees with the D11 design record's own cited values
        # (0.0791 / 0.3009 / 0.8964 mm) to better than 1e-3 relative.
        for force, expected in ((96.0, 0.07912800), (104.0, 0.30094323), (112.0, 0.89643593)):
            with self.subTest(force=force):
                got = validation.cantilever_plastic_increment_beyond_station(
                    0.0, force, LENGTH, WIDTH, HEIGHT, E, SIGMA_Y
                )
                self.assertAlmostEqual(got, expected, delta=abs(expected) * 1e-3)

    def test_increment_beyond_20mm_hand_values(self):
        # From this task's own step 0 recomputation (reproduces Phase 1c's
        # printed beam_increment values for the 3.5mm mesh exactly).
        for force, expected in ((104.0, 0.11981502), (112.0, 0.38114155)):
            with self.subTest(force=force):
                got = validation.cantilever_plastic_increment_beyond_station(
                    20.0, force, LENGTH, WIDTH, HEIGHT, E, SIGMA_Y
                )
                self.assertAlmostEqual(got, expected, delta=abs(expected) * 1e-3)

    def test_zero_beyond_the_tip(self):
        self.assertEqual(
            validation.cantilever_plastic_increment_beyond_station(
                LENGTH, 104.0, LENGTH, WIDTH, HEIGHT, E, SIGMA_Y),
            0.0,
        )

    def test_curvature_matches_elastic_at_or_below_yield(self):
        second_moment = WIDTH * HEIGHT ** 3 / 12.0
        moment = 100.0  # well below My for this section
        got = validation.cantilever_plastic_curvature(moment, E, SIGMA_Y, WIDTH, HEIGHT)
        self.assertAlmostEqual(got, moment / (E * second_moment), places=12)

    def test_curvature_raises_at_fully_plastic_moment(self):
        second_moment = WIDTH * HEIGHT ** 3 / 12.0
        half_depth = HEIGHT / 2.0
        my = SIGMA_Y * second_moment / half_depth
        mp = 1.5 * my
        with self.assertRaises(PipelineError):
            validation.cantilever_plastic_curvature(mp, E, SIGMA_Y, WIDTH, HEIGHT)
        with self.assertRaises(PipelineError):
            validation.cantilever_plastic_curvature(mp * 1.01, E, SIGMA_Y, WIDTH, HEIGHT)

    def test_elastic_deflection_beyond_station_matches_cantilever_tip_deflection(self):
        # At x1=0, the "beyond station" elastic+shear formula must match the
        # existing cantilever_tip_deflection's own Timoshenko value exactly -
        # same physics, independently written.
        force = 40.0
        _, timoshenko = validation.cantilever_tip_deflection(
            force, LENGTH, WIDTH, HEIGHT, E, NU
        )
        got = validation.cantilever_elastic_deflection_beyond_station(
            0.0, force, LENGTH, WIDTH, HEIGHT, E, NU
        )
        self.assertAlmostEqual(got, timoshenko, delta=timoshenko * 1e-9)


# --------------------------------------------------------------------------- #
# Slab-kinematics known-answer tests on synthetic nodal fields
# --------------------------------------------------------------------------- #

def _slab_nodes(x1, half_width=3.5, n_y=5, n_z=3):
    xs = np.linspace(x1 - half_width, x1 + half_width, 4)
    ys = np.linspace(0.0, HEIGHT, n_y)
    zs = np.linspace(0.0, WIDTH, n_z)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def _parsed(coords, ux, uy):
    n = coords.shape[0]
    displacement = np.zeros((n, 3))
    displacement[:, 0] = ux
    displacement[:, 1] = uy
    return {"coordinates": coords, "displacement": displacement, "node_ids": np.arange(n)}


class SlabKinematicsTests(unittest.TestCase):
    def test_rigid_translation(self):
        coords = _slab_nodes(20.0)
        parsed = _parsed(coords, np.zeros(len(coords)), -np.ones(len(coords)))
        kin = validation.slab_station_kinematics(parsed, 20.0, 3.5, YC, ZC)
        self.assertAlmostEqual(kin["w"], 1.0, places=9)
        self.assertAlmostEqual(kin["theta"], 0.0, places=9)

    def test_rigid_rotation(self):
        coords = _slab_nodes(20.0)
        y = coords[:, 1]
        ux = (y - YC) * 0.01
        uy = np.zeros(len(coords))
        parsed = _parsed(coords, ux, uy)
        kin = validation.slab_station_kinematics(parsed, 20.0, 3.5, YC, ZC)
        self.assertAlmostEqual(kin["theta"], 0.01, places=9)
        self.assertAlmostEqual(kin["w"], 0.0, places=9)

    def test_plane_section_bending(self):
        # A linear theta(x) = k*x field, with w built as its own integral,
        # should be recovered at the slab centre to the dense-node limit.
        coords = _slab_nodes(20.0, n_y=9, n_z=5)
        x, y = coords[:, 0], coords[:, 1]
        k = 2.0e-4
        theta_of_x = k * x
        w_of_x = k * x ** 2 / 2.0
        uy = -w_of_x
        ux = (y - YC) * theta_of_x
        parsed = _parsed(coords, ux, uy)
        kin = validation.slab_station_kinematics(parsed, 20.0, 3.5, YC, ZC)
        self.assertAlmostEqual(kin["theta"], k * 20.0, delta=abs(k * 20.0) * 1e-2)
        self.assertAlmostEqual(kin["w"], k * 20.0 ** 2 / 2.0, delta=abs(k * 20.0 ** 2 / 2.0) * 0.02)

    def test_too_few_nodes_refused(self):
        coords = np.array([[20.0, 0.0, 0.0], [20.0, 1.0, 1.0]])
        parsed = _parsed(coords, np.zeros(2), np.zeros(2))
        with self.assertRaises(PipelineError):
            validation.slab_station_kinematics(parsed, 20.0, 3.5, YC, ZC)


# --------------------------------------------------------------------------- #
# Validator tests on synthetic results
# --------------------------------------------------------------------------- #

def _dense_slab_parsed(x1, force, half_width=3.5, yield_strength=SIGMA_Y, n_y=9, n_z=5,
                        tip_face_x=LENGTH, n_face=6):
    """A synthetic field exactly following the plastic-increment beam theory,
    on a slab at x1 and a loaded 'face' at tip_face_x, so D_FE(x1) reproduces
    the beam-theory increment to the numerical-integration limit."""
    xs_table = np.linspace(0.0, LENGTH, 20001)
    from postprocessing.validation import cantilever_plastic_curvature
    second_moment = WIDTH * HEIGHT ** 3 / 12.0
    force_magnitude = abs(force)  # matches D_FE's own sign convention (w, theta
    # positive in the tip-deflection direction), not the raw signed LOADS value

    def curvature_increment(x):
        moment = force_magnitude * (LENGTH - x)
        kappa = cantilever_plastic_curvature(moment, E, yield_strength, WIDTH, HEIGHT)
        kappa_elastic = moment / (E * second_moment)
        return kappa - kappa_elastic

    kappa_inc = np.array([curvature_increment(x) for x in xs_table])
    theta_table = np.concatenate([[0.0], np.cumsum(
        (kappa_inc[1:] + kappa_inc[:-1]) / 2.0 * (xs_table[1:] - xs_table[:-1])
    )])
    w_table = np.concatenate([[0.0], np.cumsum(
        (theta_table[1:] + theta_table[:-1]) / 2.0 * (xs_table[1:] - xs_table[:-1])
    )])

    slab_coords = _slab_nodes(x1, half_width, n_y=n_y, n_z=n_z)
    face_x = np.full(n_face, tip_face_x)
    face_y = np.linspace(0.0, HEIGHT, n_face)
    face_coords = np.column_stack([face_x, face_y, np.full(n_face, ZC)])
    coords = np.vstack([slab_coords, face_coords])

    theta_of_x = np.interp(coords[:, 0], xs_table, theta_table)
    w_of_x = np.interp(coords[:, 0], xs_table, w_table)
    ux = (coords[:, 1] - YC) * theta_of_x
    uy = -w_of_x
    parsed = _parsed(coords, ux, uy)
    face_ids = list(range(len(slab_coords) + 1, len(coords) + 1))
    return parsed, face_ids


def _spec(role, control_force_n=None, plastic_force_n=None, control_run="control_40N",
          station=20.0, slab_half_width=3.5, **extra):
    base = {
        "case": "cantilever_plastic_increment", "role": role, "target": "LOAD_FACE",
        "length": LENGTH, "width": WIDTH, "height": HEIGHT,
        "station": station, "slab_half_width": slab_half_width,
    }
    if role == "plastic":
        base["control_run"] = control_run
    if control_force_n is not None:
        base["control_force_n"] = control_force_n
    if plastic_force_n is not None:
        base["plastic_force_n"] = plastic_force_n
    base.update(extra)
    return base


class ValidatorControlGateTests(unittest.TestCase):
    def test_exact_control_passes(self):
        parsed, face_ids = _dense_slab_parsed(20.0, 0.0, yield_strength=SIGMA_Y)
        # the control is elastic: force 40N is below yield for this section,
        # so curvature_increment() is exactly zero everywhere and the
        # synthetic field above is purely elastic+shear-free; use the actual
        # closed form directly to build a control-only exact synthetic field.
        force = 40.0
        _, timoshenko_beyond = (
            validation.cantilever_elastic_deflection_beyond_station(20.0, force, LENGTH, WIDTH, HEIGHT, E, NU),
            None,
        )
        # Build an elastic-only synthetic field: w(x) and theta(x) from the
        # elastic (no-shear) beam curvature, which is what slab_station_kinematics
        # measures; the shear term is a separate addition the beam-theory
        # reference includes but a pure bending displacement field does not
        # generate, so compare against the no-shear reference for an exact test.
        second_moment = WIDTH * HEIGHT ** 3 / 12.0

        def theta_elastic(x):
            return force * (2 * LENGTH * x - x ** 2) / (2 * E * second_moment)

        def w_elastic(x):
            return force * (3 * LENGTH * x ** 2 - x ** 3) / (6 * E * second_moment)

        slab_coords = _slab_nodes(20.0, 3.5, n_y=9, n_z=5)
        face_x = np.full(6, LENGTH)
        face_y = np.linspace(0.0, HEIGHT, 6)
        face_coords = np.column_stack([face_x, face_y, np.full(6, ZC)])
        coords = np.vstack([slab_coords, face_coords])
        theta_of_x = theta_elastic(coords[:, 0])
        w_of_x = w_elastic(coords[:, 0])
        ux = (coords[:, 1] - YC) * theta_of_x
        uy = -w_of_x
        parsed = _parsed(coords, ux, uy)
        face_ids = list(range(len(slab_coords) + 1, len(coords) + 1))
        node_sets = {"LOAD_FACE": face_ids}

        d_elastic_with_shear = validation.cantilever_elastic_deflection_beyond_station(
            20.0, force, LENGTH, WIDTH, HEIGHT, E, NU
        )
        d_elastic_no_shear = w_elastic(LENGTH) - w_elastic(20.0) - theta_elastic(20.0) * (LENGTH - 20.0)
        # The no-shear synthetic D_FE should equal d_elastic_with_shear scaled
        # by (no_shear/with_shear) exactly zero-shear-error; instead directly
        # check the gate passes at a tolerance wide enough for the dense-but-
        # finite synthetic slab (no infinite-density self-check needed here -
        # that is covered by slab_station_kinematics's own tests above).
        tol_wide = abs((d_elastic_no_shear - d_elastic_with_shear) / d_elastic_with_shear) + 0.02
        result = validation.validate_cantilever_plastic_increment(
            parsed, node_sets, _spec("control", control_force_n=-force), material(),
            tolerance=tol_wide,
        )
        self.assertEqual(result.state, "pass")
        self.assertTrue(result.passed)

    def test_control_scaled_1_005_passes_1_02_fails(self):
        parsed, face_ids = _dense_slab_parsed(20.0, 0.0)
        force = 40.0
        second_moment = WIDTH * HEIGHT ** 3 / 12.0

        def theta_elastic(x):
            return force * (2 * LENGTH * x - x ** 2) / (2 * E * second_moment)

        def w_elastic(x):
            return force * (3 * LENGTH * x ** 2 - x ** 3) / (6 * E * second_moment)

        for scale, expect_pass in ((1.005, True), (1.02, False)):
            with self.subTest(scale=scale):
                slab_coords = _slab_nodes(20.0, 3.5, n_y=9, n_z=5)
                face_x = np.full(6, LENGTH)
                face_y = np.linspace(0.0, HEIGHT, 6)
                face_coords = np.column_stack([face_x, face_y, np.full(6, ZC)])
                coords = np.vstack([slab_coords, face_coords])
                theta_of_x = theta_elastic(coords[:, 0]) * scale
                w_of_x = w_elastic(coords[:, 0]) * scale
                ux = (coords[:, 1] - YC) * theta_of_x
                uy = -w_of_x
                parsed = _parsed(coords, ux, uy)
                face_ids = list(range(len(slab_coords) + 1, len(coords) + 1))
                node_sets = {"LOAD_FACE": face_ids}
                result = validation.validate_cantilever_plastic_increment(
                    parsed, node_sets, _spec("control", control_force_n=-force), material(),
                    tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL,
                )
                self.assertEqual(result.passed, expect_pass)


class ValidatorPlasticGateTests(unittest.TestCase):
    def _make(self, x1, control_force, plastic_force, scale=1.0, tolerance=None):
        parsed_control, control_face_ids = _dense_slab_parsed(x1, control_force)
        parsed_plastic, plastic_face_ids = _dense_slab_parsed(x1, plastic_force)
        parsed_plastic["displacement"] = parsed_plastic["displacement"] * scale
        node_sets = {"LOAD_FACE": plastic_face_ids}

        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        run_layout.results_dir(run_layout.run_root(project_dir, "control_40N")).mkdir(parents=True)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(run_layout.run_root(project_dir, "control_40N"))),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        spec = _spec("plastic", control_force_n=control_force, plastic_force_n=plastic_force,
                      station=x1)
        return validation.validate_cantilever_plastic_increment(
            parsed_plastic, node_sets, spec, material(),
            tolerance=tolerance, project_dir=project_dir,
        )

    def test_increment_scaled_1_00_and_1_03_pass(self):
        for scale in (1.0, 1.03):
            with self.subTest(scale=scale):
                result = self._make(20.0, -40.0, -104.0, scale=scale,
                                    tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL)
                self.assertEqual(result.state, "pass")

    def test_increment_scaled_1_06_and_0_94_fail(self):
        for scale in (1.06, 0.94):
            with self.subTest(scale=scale):
                result = self._make(20.0, -40.0, -104.0, scale=scale,
                                    tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL)
                self.assertEqual(result.state, "fail")
                self.assertFalse(result.passed)

    def test_missing_control_results_inconclusive(self):
        parsed_plastic, plastic_face_ids = _dense_slab_parsed(20.0, -104.0)
        node_sets = {"LOAD_FACE": plastic_face_ids}
        spec = _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0,
                      control_run="does_not_exist")
        result = validation.validate_cantilever_plastic_increment(
            parsed_plastic, node_sets, spec, material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=Path("/nonexistent/project"),
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)

    def test_mismatched_load_direction_inconclusive(self):
        result = self._make(20.0, -40.0, 104.0,
                             tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL)
        self.assertEqual(result.state, "inconclusive")
        self.assertIn("do not share a sign", result.reason)

    def test_slab_half_width_not_equal_to_element_size_inconclusive(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        run_dir = run_layout.run_root(project_dir, "p104N")
        run_layout.results_dir(run_layout.run_root(project_dir, "control_40N")).mkdir(parents=True)
        run_dir.mkdir(parents=True)
        parsed_control, _ = _dense_slab_parsed(20.0, -40.0)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(run_layout.run_root(project_dir, "control_40N"))),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        run_layout.ensure_parent(run_layout.mesh_state_file(run_dir)).write_text(
            json.dumps({"state_version": 1, "element_size": 3.5}), encoding="utf-8"
        )
        parsed_plastic, plastic_face_ids = _dense_slab_parsed(20.0, -104.0)
        node_sets = {"LOAD_FACE": plastic_face_ids}
        spec = _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0,
                      slab_half_width=7.0)  # mismatched on purpose
        result = validation.validate_cantilever_plastic_increment(
            parsed_plastic, node_sets, spec, material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=project_dir, run_dir=run_dir,
        )
        self.assertEqual(result.state, "inconclusive")
        self.assertFalse(result.passed)

    def test_mismatched_mesh_inconclusive(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        control_run_dir = run_layout.run_root(project_dir, "control_40N")
        plastic_run_dir = run_layout.run_root(project_dir, "p104N")
        run_layout.results_dir(control_run_dir).mkdir(parents=True)
        plastic_run_dir.mkdir(parents=True)
        parsed_control, _ = _dense_slab_parsed(20.0, -40.0)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(control_run_dir)),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        run_layout.ensure_parent(run_layout.mesh_state_file(control_run_dir)).write_text(
            json.dumps({"state_version": 1, "element_size": 3.5}), encoding="utf-8"
        )
        run_layout.ensure_parent(run_layout.mesh_state_file(plastic_run_dir)).write_text(
            json.dumps({"state_version": 1, "element_size": 4.0}), encoding="utf-8"
        )
        parsed_plastic, plastic_face_ids = _dense_slab_parsed(20.0, -104.0)
        node_sets = {"LOAD_FACE": plastic_face_ids}
        spec = _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0,
                      slab_half_width=4.0)
        result = validation.validate_cantilever_plastic_increment(
            parsed_plastic, node_sets, spec, material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=project_dir, run_dir=plastic_run_dir,
        )
        self.assertEqual(result.state, "inconclusive")


class ValidatorGuardTests(unittest.TestCase):
    def test_material_without_a_curve_refused(self):
        plain = {"name": "p", "youngs_modulus": E, "poissons_ratio": NU, "yield_strength": SIGMA_Y}
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        with self.assertRaises(PipelineError):
            validation.validate_cantilever_plastic_increment(
                parsed, {"LOAD_FACE": face_ids}, _spec("plastic", control_force_n=-40.0,
                                                          plastic_force_n=-104.0),
                plain,
            )

    def test_bad_role_refused(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        with self.assertRaises(PipelineError):
            validation.validate_cantilever_plastic_increment(
                parsed, {"LOAD_FACE": face_ids}, _spec("not_a_role"), material(),
            )

    def test_bad_dimensions_refused(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -40.0)
        with self.assertRaises(PipelineError):
            validation.validate_cantilever_plastic_increment(
                parsed, {"LOAD_FACE": face_ids},
                _spec("control", control_force_n=-40.0, width=0.0), material(),
            )


class ConstantsTests(unittest.TestCase):
    def test_provisional_tolerance_constants(self):
        self.assertEqual(cfg.VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL, 0.01)
        self.assertEqual(cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL, 0.05)
        self.assertLess(cfg.VALIDATION_PLASTIC_CANTILEVER_CONTROL_REL_TOL,
                         cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL)


class OutputTests(unittest.TestCase):
    def test_as_data_is_structured_and_serialisable(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        run_layout.results_dir(run_layout.run_root(project_dir, "control_40N")).mkdir(parents=True)
        parsed_control, _ = _dense_slab_parsed(20.0, -40.0)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(run_layout.run_root(project_dir, "control_40N"))),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        result = validation.validate_cantilever_plastic_increment(
            parsed, {"LOAD_FACE": face_ids},
            _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0), material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=project_dir,
        )
        data = result.as_data()
        json.dumps(data)
        self.assertIsInstance(data["passed"], bool)
        self.assertEqual(data["case"], "cantilever_plastic_increment")

    def test_report_text(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        run_layout.results_dir(run_layout.run_root(project_dir, "control_40N")).mkdir(parents=True)
        parsed_control, _ = _dense_slab_parsed(20.0, -40.0)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(run_layout.run_root(project_dir, "control_40N"))),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        result = validation.validate_cantilever_plastic_increment(
            parsed, {"LOAD_FACE": face_ids},
            _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0), material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=project_dir,
        )
        self.assertIn("CANTILEVER PLASTIC INCREMENT VALIDATION", result.report())

    def test_report_states_the_slab_averaging_bias(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        project_dir = tmp / "proj"
        run_layout.results_dir(run_layout.run_root(project_dir, "control_40N")).mkdir(parents=True)
        parsed_control, _ = _dense_slab_parsed(20.0, -40.0)
        np.savez_compressed(
            run_layout.parsed_results_file(run_layout.results_dir(run_layout.run_root(project_dir, "control_40N"))),
            **{k: v for k, v in parsed_control.items() if isinstance(v, np.ndarray)}
        )
        result = validation.validate_cantilever_plastic_increment(
            parsed, {"LOAD_FACE": face_ids},
            _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0), material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=project_dir,
        )
        report = result.report()
        self.assertIn("slab half-width is pinned to the mesh element size", report.lower())
        self.assertIn("slab-averaging bias", report)

    def test_inconclusive_report_text(self):
        parsed, face_ids = _dense_slab_parsed(20.0, -104.0)
        result = validation.validate_cantilever_plastic_increment(
            parsed, {"LOAD_FACE": face_ids},
            _spec("plastic", control_force_n=-40.0, plastic_force_n=-104.0,
                  control_run="missing"), material(),
            tolerance=cfg.VALIDATION_PLASTIC_CANTILEVER_INCREMENT_REL_TOL,
            project_dir=Path("/nonexistent"),
        )
        self.assertIn("INCONCLUSIVE", result.report())
        self.assertNotIn("Result             : PASS", result.report())


class RegistrationTests(unittest.TestCase):
    """Static checks that run.py dispatches the case and guards it. The wiring is
    exercised with a real solve in the task's gates."""

    def setUp(self):
        self.text = (REPO / "run.py").read_text(encoding="utf-8")

    def test_case_is_registered(self):
        self.assertIn(
            '"cantilever_plastic_increment": validation.validate_cantilever_plastic_increment',
            self.text,
        )

    def test_case_needs_plasticity_on(self):
        self.assertIn(
            "Validation case 'cantilever_plastic_increment' is only",
            self.text,
        )

    def test_project_dir_and_run_dir_passed_to_every_validator(self):
        self.assertIn("project_dir=project_dir,", self.text)
        self.assertIn("run_dir=run_dir,", self.text)


if __name__ == "__main__":
    unittest.main()
