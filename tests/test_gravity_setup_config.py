"""
Tests for the "gravity" key of the headless configuration (tagging/setup_config.py):
validation, the optional "loads" rule, and the refusals. Writing a gravity run is
refused by a TEMPORARY stop until chunk C5 renders GRAVITY into run_config.py.

Run with:
    python -m unittest tests.test_gravity_setup_config -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from core.materials import material_loader
from tagging import setup_config

from tests import _project_builder as beam

FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]
PRESSURE = [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}]
GRAVITY = {"direction": [0, -1, 0]}
VALIDATION = {"case": "cantilever_end_load", "target": "LOAD_FACE", "direction": 1,
              "force": -500.0, "length": 400.0, "width": 20.0, "height": 20.0}


def config(**extra):
    base = {"material": "ss304", "constraints": FIXED}
    base.update(extra)
    return base


class GravityConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def tearDown(self):
        self._tmp.cleanup()

    def problems(self, cfg):
        return setup_config.validate_config(self.project, "r1", cfg)

    def text(self, cfg):
        return "\n".join(self.problems(cfg))

    def test_gravity_is_an_optional_key(self):
        self.assertIn("gravity", setup_config.OPTIONAL_KEYS)
        self.assertNotIn("gravity", setup_config.REQUIRED_KEYS)

    def test_gravity_with_loads_absent_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY)), [])

    def test_gravity_with_loads_empty_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY, loads=[])), [])

    def test_gravity_with_a_force_load_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY, loads=FORCE)), [])
        self.assertEqual(self.problems(config(gravity={"direction": [1, 1, 0], "g": 1000}, loads=FORCE)), [])

    def test_neither_loads_nor_gravity_refused_as_before(self):
        self.assertIn("Missing required field(s): loads.", self.text(config()))
        self.assertIn("loads is empty", self.text(config(loads=[])))

    def test_bad_gravity_refused_with_the_parser_reason(self):
        for bad in ({"direction": [0, 0, 0]}, {"g": 9810}, {"direction": [0, 0, -1], "g": 0},
                    {"direction": [0, 0, -1], "x": 1}, [0, 0, -1], "down"):
            with self.subTest(bad=bad):
                self.assertIn("gravity:", self.text(config(gravity=bad, loads=FORCE)))

    def test_null_gravity_refused(self):
        self.assertIn("gravity is null", self.text(config(gravity=None, loads=FORCE)))

    def test_gravity_without_density_refused(self):
        plain = {k: v for k, v in material_loader.load_material("ss304").items() if k != "density"}
        with mock.patch.object(material_loader, "load_material", return_value=plain):
            text = self.text(config(gravity=GRAVITY, loads=FORCE))
            self.assertIn("density", text)
            self.assertEqual(self.problems(config(loads=FORCE)), [])    # twin: not needed without gravity

    def test_gravity_with_pressure_refused(self):
        self.assertIn("pressure", self.text(config(gravity=GRAVITY, loads=PRESSURE)))
        self.assertEqual(self.problems(config(loads=PRESSURE)), [])    # twin

    def test_gravity_with_nlgeom_or_plasticity_refused(self):
        self.assertIn("GRAVITY is not supported together with",
                      self.text(config(gravity=GRAVITY, loads=FORCE, analysis={"nlgeom": True})))
        self.assertIn("GRAVITY is not supported together with",
                      self.text(config(gravity=GRAVITY, loads=[], analysis={"nlgeom": True})))
        self.assertEqual(self.problems(config(loads=FORCE, analysis={"nlgeom": True})), [])    # twin

    def test_gravity_with_validation_has_the_temporary_stop(self):
        text = self.text(config(gravity=GRAVITY, loads=FORCE, validation=VALIDATION))
        self.assertIn("TEMPORARY (L1.2 Session A)", text)
        self.assertEqual(self.problems(config(loads=FORCE, validation=VALIDATION)), [])    # twin

    def test_unknown_top_level_key_still_refused(self):
        self.assertIn("Unknown top-level key(s): gravitee", self.text(config(loads=FORCE, gravitee=1)))

    def test_writing_a_gravity_run_is_stopped_until_c5_and_writes_nothing(self):
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            setup_config.write_run_from_config(self.project, "r1", config(gravity=GRAVITY, loads=FORCE))
        self.assertIn("TEMPORARY (L1.2 Session A)", str(ctx.exception))
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


if __name__ == "__main__":
    unittest.main()
