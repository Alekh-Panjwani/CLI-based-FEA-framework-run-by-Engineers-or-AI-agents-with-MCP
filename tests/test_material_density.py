"""
Unit tests for the optional material density (tonne/mm^3): validation whenever
present (PROVISIONAL range 1e-12 < rho < 1e-7) and require_density (gravity runs).

Run with:
    python -m unittest tests.test_material_density -v
"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from core.materials import material_loader


def _material(**extra):
    data = {"name": "tmpmat", "unit_system": cfg.UNIT_SYSTEM,
            "youngs_modulus": 200000.0, "poissons_ratio": 0.3}
    data.update(extra)
    return data


class DensityValidationTests(unittest.TestCase):
    def _load(self, data):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "tmpmat.json").write_text(json.dumps(data), encoding="utf-8")
            with mock.patch.object(material_loader, "LIBRARY_DIR", Path(folder)):
                return material_loader.load_material("tmpmat")

    def test_all_library_materials_still_load(self):
        names = material_loader.available_materials()
        self.assertEqual(len(names), 6)
        for name in names:
            with self.subTest(name=name):
                material = material_loader.load_material(name)
                rho = material_loader.require_density(material)
                self.assertTrue(1e-12 < rho < 1e-7)

    def test_good_density_loads(self):
        self.assertEqual(self._load(_material(density=7.85e-9))["density"], 7.85e-9)

    def test_absent_density_loads(self):
        self.assertNotIn("density", self._load(_material()))

    def test_kg_per_m3_value_refused_with_hint(self):
        with self.assertRaises(PipelineError) as ctx:
            self._load(_material(density=7850))
        text = str(ctx.exception)
        self.assertIn("tonne/mm^3", text)
        self.assertIn("kg/m^3", text)
        self.assertIn("tmpmat", text)

    def test_bad_densities_refused(self):
        for bad in (0, -7.85e-9, 1e-12, 1e-7, 1e-13, 1e-6, math.nan, math.inf,
                    "7.85e-9", None, True, [7.85e-9]):
            with self.subTest(bad=bad):
                with self.assertRaises(PipelineError):
                    self._load(_material(density=bad))


class RequireDensityTests(unittest.TestCase):
    def test_present_returns_value(self):
        self.assertEqual(material_loader.require_density(_material(density=7.9e-9)), 7.9e-9)

    def test_invalid_values_refused_like_load_material(self):
        # F1: the same range check as load_material (one shared function)
        for bad in (math.nan, 0, -7.85e-9, 7850, 1e-13, math.inf, "7.85e-9", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(PipelineError) as ctx:
                    material_loader.require_density(_material(density=bad))
                self.assertIn("tonne/mm^3", str(ctx.exception))
        with self.assertRaises(PipelineError) as ctx:
            material_loader.require_density(_material(density=7850))
        self.assertIn("kg/m^3", str(ctx.exception))
        self.assertIn("tmpmat", str(ctx.exception))

    def test_good_value_accepted(self):
        self.assertEqual(material_loader.require_density(_material(density=7.85e-9)), 7.85e-9)

    def test_absent_refused_naming_material_and_gravity(self):
        with self.assertRaises(PipelineError) as ctx:
            material_loader.require_density(_material())
        text = str(ctx.exception)
        self.assertIn("tmpmat", text)
        self.assertIn("gravity", text)
        self.assertIn("density", text)


if __name__ == "__main__":
    unittest.main()
