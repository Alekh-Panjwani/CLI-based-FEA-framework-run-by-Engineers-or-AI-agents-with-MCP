"""
Unit tests for build_model's gravity guards (L1.2 chunk C1): the optional
gravity parameter, the refusals that fire there, and the shared no-load rule.
The body force itself is written by chunk C3 (tests/test_gravity_builder.py).

Run with:
    python -m unittest tests.test_gravity_builder_guards -v
"""

import unittest
from unittest import mock

from core.logging_setup import PipelineError
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions
from solving.gravity_options import parse_gravity

GRAVITY = parse_gravity({"direction": [0, 0, -1]})
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -5.0, 0]}]
PRESSURE = [{"target": "TOP", "type": "pressure", "magnitude": 2.0}]


def material(density=7.9e-9, **extra):
    data = {"name": "unit_plain", "unit_system": "mm-N-MPa-t",
            "youngs_modulus": 210000.0, "poissons_ratio": 0.3}
    if density is not None:
        data["density"] = density
    data.update(extra)
    return data


def build(loads, analysis=None, gravity=None, mat=None):
    with mock.patch.object(pygccx_builder, "mk"), mock.patch.object(pygccx_builder, "sk"):
        return pygccx_builder.build_model(
            mock.MagicMock(), mat or material(), CONSTRAINTS, loads,
            face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]}, analysis=analysis, gravity=gravity)


class BuilderGravityGuardTests(unittest.TestCase):
    def test_gravity_with_only_nlgeom_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            build(FORCE, AnalysisOptions(nlgeom=True), GRAVITY)
        self.assertIn("GRAVITY", str(ctx.exception))
        self.assertIn("large deflection", str(ctx.exception))

    def test_gravity_with_plasticity_refused(self):
        plastic = material(plasticity={
            "model": "von_mises_isotropic", "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0}]})
        with self.assertRaises(PipelineError) as ctx:
            build(FORCE, AnalysisOptions(plasticity=True), GRAVITY, plastic)
        self.assertIn("GRAVITY", str(ctx.exception))

    def test_gravity_with_pressure_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            build(PRESSURE, None, GRAVITY)
        self.assertIn("GRAVITY", str(ctx.exception))
        self.assertIn("pressure", str(ctx.exception))

    def test_gravity_without_density_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            build(FORCE, None, GRAVITY, material(density=None))
        self.assertIn("density", str(ctx.exception))

    def test_gravity_only_is_built_not_refused_as_no_load_and_not_stopped(self):
        # C3 removed the TEMPORARY stop: a valid gravity-only run builds on a real
        # (two-cube) mesh and carries the gravity record.
        from tests.test_gravity_builder import build as real_build
        meta, text = real_build(GRAVITY)
        self.assertEqual(meta["loads"], [])
        self.assertIn("gravity", meta)
        self.assertIn("GRAV", text)

    def test_no_gravity_and_no_loads_refused_with_the_old_message(self):
        with self.assertRaises(PipelineError) as ctx:
            build([], None, None)
        self.assertEqual(str(ctx.exception), "The run configuration defines no loads.")

    def test_no_gravity_with_a_load_builds_as_before(self):
        build(FORCE, None, None)    # must not raise (deliberate-failure twin)

    def test_nlgeom_without_gravity_not_refused_by_the_gravity_path(self):
        build(FORCE, AnalysisOptions(nlgeom=True), None)


if __name__ == "__main__":
    unittest.main()
