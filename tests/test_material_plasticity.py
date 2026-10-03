"""
Unit tests for the material loader's plasticity-curve validation.

Run with:
    python -m unittest tests.test_material_plasticity -v
or, from the repository root:
    python -m unittest discover tests

Every test uses a temporary material library. No file in the real library is
read or written.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from core.materials import material_loader


def _valid_material() -> dict:
    return {
        "name": "plastic_unit_test",
        "unit_system": cfg.UNIT_SYSTEM,
        "youngs_modulus": 21000.0,
        "poissons_ratio": 0.3,
        "yield_strength": 24.0,
        "plasticity": {
            "model": "von_mises_isotropic",
            "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [
                {"plastic_strain": 0.0, "true_stress": 24.0},
                {"plastic_strain": 0.01, "true_stress": 76.5},
                {"plastic_strain": 0.02, "true_stress": 129.0},
                {"plastic_strain": 0.05, "true_stress": 286.5},
            ],
        },
    }


class _TempLibraryCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.object(
            material_loader, "LIBRARY_DIR", Path(self._tmp.name)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def load(self, data: dict) -> dict:
        path = Path(self._tmp.name) / f"{data['name']}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return material_loader.load_material(data["name"])

    def assert_refused(self, mutate, fragment: str) -> None:
        data = _valid_material()
        mutate(data)
        with self.assertRaises(PipelineError) as ctx:
            self.load(data)
        self.assertIn(fragment, str(ctx.exception))


class AcceptedMaterialTests(_TempLibraryCase):
    def test_valid_plastic_material_loads(self):
        material = self.load(_valid_material())
        self.assertTrue(material_loader.has_plasticity(material))
        self.assertEqual(len(material["plasticity"]["hardening_curve"]), 4)

    def test_material_without_plasticity_unchanged(self):
        data = _valid_material()
        del data["plasticity"]
        material = self.load(data)
        self.assertFalse(material_loader.has_plasticity(material))
        self.assertEqual(material, data)

    def test_one_point_curve_is_perfect_plasticity(self):
        data = _valid_material()
        data["plasticity"]["hardening_curve"] = [
            {"plastic_strain": 0.0, "true_stress": 24.0}
        ]
        self.assertTrue(material_loader.has_plasticity(self.load(data)))

    def test_yield_strength_absent_is_allowed(self):
        data = _valid_material()
        del data["yield_strength"]
        self.load(data)

    def test_flat_segment_is_allowed(self):
        # Non-decreasing stress: a flat segment (perfect plasticity over a
        # strain range) is legal; only a decrease is refused.
        data = _valid_material()
        data["plasticity"]["hardening_curve"][2]["true_stress"] = 76.5
        self.load(data)


class RefusedMaterialTests(_TempLibraryCase):
    def test_block_not_an_object(self):
        self.assert_refused(
            lambda d: d.__setitem__("plasticity", [1, 2]), "must be a JSON object"
        )

    def test_unknown_block_key(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("hardning_curve", []),
            "unknown key(s)",
        )

    def test_missing_block_key(self):
        self.assert_refused(
            lambda d: d["plasticity"].pop("strain_measure"), "missing key(s)"
        )

    def test_wrong_model(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("model", "kinematic"),
            "'model' must be",
        )

    def test_wrong_stress_measure(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("stress_measure", "engineering"),
            "'stress_measure' must be",
        )

    def test_wrong_strain_measure(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("strain_measure", "total"),
            "'strain_measure' must be",
        )

    def test_curve_empty(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("hardening_curve", []),
            "non-empty list",
        )

    def test_curve_not_a_list(self):
        self.assert_refused(
            lambda d: d["plasticity"].__setitem__("hardening_curve", {"a": 1}),
            "non-empty list",
        )

    def test_point_not_an_object(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"].__setitem__(1, [0.01, 76.5]),
            "must be an object",
        )

    def test_point_extra_key(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__("temp", 294.0),
            "exactly the keys",
        )

    def test_point_missing_key(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].pop("true_stress"),
            "exactly the keys",
        )

    def test_point_value_is_a_string(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__(
                "true_stress", "76.5"
            ),
            "finite number",
        )

    def test_point_value_is_a_bool(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__(
                "true_stress", True
            ),
            "finite number",
        )

    def test_point_value_is_nan(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__(
                "true_stress", float("nan")
            ),
            "finite number",
        )

    def test_point_value_is_infinite(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__(
                "plastic_strain", float("inf")
            ),
            "finite number",
        )

    def test_first_strain_not_zero(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][0].__setitem__(
                "plastic_strain", 0.001
            ),
            "exactly 0.0",
        )

    def test_columns_swapped(self):
        def swap(d):
            for point in d["plasticity"]["hardening_curve"]:
                point["plastic_strain"], point["true_stress"] = (
                    point["true_stress"],
                    point["plastic_strain"],
                )

        self.assert_refused(swap, "exactly 0.0")

    def test_strain_repeated(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][1].__setitem__(
                "plastic_strain", 0.0
            ),
            "strictly increasing",
        )

    def test_strain_decreasing(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][2].__setitem__(
                "plastic_strain", 0.005
            ),
            "strictly increasing",
        )

    def test_stress_decreasing(self):
        self.assert_refused(
            lambda d: d["plasticity"]["hardening_curve"][2].__setitem__(
                "true_stress", 60.0
            ),
            "must not decrease",
        )

    def test_stress_not_positive(self):
        def zero_stress(d):
            d["plasticity"]["hardening_curve"] = [
                {"plastic_strain": 0.0, "true_stress": 0.0}
            ]
            del d["yield_strength"]

        self.assert_refused(zero_stress, "must be positive")

    def test_yield_strength_disagrees(self):
        self.assert_refused(
            lambda d: d.__setitem__("yield_strength", 215.0),
            "does not equal the first hardening_curve point",
        )

    def test_yield_strength_wrong_type(self):
        self.assert_refused(
            lambda d: d.__setitem__("yield_strength", "24.0"),
            "does not equal the first hardening_curve point",
        )

    def test_other_validations_still_apply(self):
        # A plastic block does not relax the existing checks.
        data = _valid_material()
        data["poissons_ratio"] = 0.5
        with self.assertRaises(PipelineError):
            self.load(data)


class InputNotMutatedTests(_TempLibraryCase):
    def test_validation_does_not_mutate_the_curve(self):
        data = _valid_material()
        before = copy.deepcopy(data)
        material = self.load(data)
        self.assertEqual(material, before)


if __name__ == "__main__":
    unittest.main()
