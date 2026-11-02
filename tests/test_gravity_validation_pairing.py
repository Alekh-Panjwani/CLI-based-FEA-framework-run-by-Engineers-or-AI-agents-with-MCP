"""
Direct tests of solving.gravity_options.gravity_validation_refusal, the one pairing rule
between GRAVITY and the VALIDATION block that run.py and the headless setup both use
(L1.2 Session B, BN-8). Each refusal has its allowed twin.

Run with:
    python -m unittest tests.test_gravity_validation_pairing -v
"""

import unittest

from solving.gravity_options import (
    GRAVITY_VALIDATION_CASES, GravityOptions, gravity_validation_refusal)

GRAVITY = GravityOptions(direction=(0.0, -1.0, 0.0))
FORCE = [{"target": "T", "type": "force", "vector": [0, 1, 0]}]
HANGING = {"case": "hanging_bar_self_weight"}
CANTILEVER = {"case": "cantilever_self_weight", "target": "TIP"}
OLD = {"case": "cantilever_end_load", "target": "TIP", "direction": 1, "force": 1.0}


class PairingTests(unittest.TestCase):
    def test_no_validation_is_never_refused(self):
        for validation in (None, {}):
            self.assertIsNone(gravity_validation_refusal(validation, GRAVITY, FORCE))
            self.assertIsNone(gravity_validation_refusal(validation, None, FORCE))

    def test_gravity_cases_allowed_with_gravity_and_no_loads(self):
        self.assertIsNone(gravity_validation_refusal(HANGING, GRAVITY, []))
        self.assertIsNone(gravity_validation_refusal(CANTILEVER, GRAVITY, []))
        self.assertIsNone(gravity_validation_refusal({"case": "Hanging_Bar_Self_Weight"}, GRAVITY, None))

    def test_gravity_case_without_gravity_refused(self):
        for validation in (HANGING, CANTILEVER):
            self.assertIn("needs a GRAVITY block", gravity_validation_refusal(validation, None, []))

    def test_gravity_case_with_any_load_refused(self):
        for validation in (HANGING, CANTILEVER):
            self.assertIn("LOADS must be empty", gravity_validation_refusal(validation, GRAVITY, FORCE))

    def test_other_case_with_gravity_refused_naming_the_reason(self):
        text = gravity_validation_refusal(OLD, GRAVITY, FORCE)
        self.assertIn("cantilever_end_load", text)
        self.assertIn("knows nothing of self-weight", text)
        for case in GRAVITY_VALIDATION_CASES:
            self.assertIn(case, text)
        self.assertIsNone(gravity_validation_refusal(OLD, None, FORCE))              # twin

    def test_spec_shape_refusals(self):
        for key in ("force", "direction", "pressure", "length"):
            self.assertIn("takes only the keys",
                          gravity_validation_refusal(dict(HANGING, **{key: 1}), GRAVITY, []))
        self.assertIn("needs \"target\"", gravity_validation_refusal(
            {"case": "cantilever_self_weight"}, GRAVITY, []))
        self.assertIn("non-empty tag name", gravity_validation_refusal(
            {"case": "hanging_bar_self_weight", "target": 3}, GRAVITY, []))

    def test_gravity_key_present_but_refused_does_not_repeat_the_no_gravity_message(self):
        self.assertIsNone(gravity_validation_refusal(HANGING, None, [], gravity_key_present=True))
        self.assertIn("needs a GRAVITY block",
                      gravity_validation_refusal(HANGING, None, [], gravity_key_present=False))


if __name__ == "__main__":
    unittest.main()
