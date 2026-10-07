"""
Unit tests for the sign of the cantilever end-load validation force. run.py's
pre-solve check (config_patch.check_validation_matches_loads) requires the
VALIDATION force to carry the sign of the applied load, so the closed-form
check must accept a negative force and use its magnitude, as the UDL check
does for pressure.

Run with:
    python -m unittest tests.test_cantilever_end_load_sign -v

All inputs are synthetic.
"""

import unittest

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import validation
from tagging import config_patch

E = 193000.0
NU = 0.29
LENGTH, WIDTH, HEIGHT = 400.0, 20.0, 20.0
MATERIAL = {"name": "unit_steel", "youngs_modulus": E, "poissons_ratio": NU}


def tip(force, length=LENGTH, width=WIDTH, height=HEIGHT, modulus=E):
    return validation.cantilever_tip_deflection(
        force=force, length=length, width=width, height=height,
        youngs_modulus=modulus, poissons_ratio=NU,
    )


class EndLoadSignTests(unittest.TestCase):

    def test_negative_and_positive_force_give_the_same_deflection(self):
        self.assertEqual(tip(-500.0), tip(500.0))

    def test_zero_force_still_rejected(self):
        with self.assertRaisesRegex(PipelineError, "must all be positive"):
            tip(0.0)

    def test_non_positive_geometry_or_modulus_still_rejected(self):
        for bad in ({"length": 0.0}, {"length": -400.0}, {"width": 0.0},
                    {"width": -20.0}, {"height": 0.0}, {"height": -20.0},
                    {"modulus": 0.0}, {"modulus": -E}):
            for force in (500.0, -500.0):
                with self.subTest(bad=bad, force=force):
                    with self.assertRaisesRegex(PipelineError, "must all be positive"):
                        tip(force, **bad)

    def test_downward_load_passes_pre_solve_and_closed_form_checks(self):
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]
        spec = {"case": "cantilever_end_load", "target": "LOAD_FACE", "force": -500.0,
                "length": LENGTH, "width": WIDTH, "height": HEIGHT, "direction": 1}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, spec))

        euler, _ = tip(500.0)
        node_ids = np.arange(1, 5)
        displacement = np.zeros((4, 3))
        displacement[:, 1] = -euler
        parsed = {"node_ids": node_ids, "displacement": displacement}
        result = validation.validate_cantilever(
            parsed, {"LOAD_FACE": [1, 2, 3, 4]}, spec, MATERIAL)
        self.assertTrue(result.passed)
        self.assertAlmostEqual(result.analytical_euler, euler)
        self.assertAlmostEqual(result.simulated, euler)


if __name__ == "__main__":
    unittest.main()
