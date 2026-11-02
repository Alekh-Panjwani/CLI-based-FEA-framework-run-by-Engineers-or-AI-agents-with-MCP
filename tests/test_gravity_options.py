"""
Unit tests for the GRAVITY block parser and the shared "any load" predicate (L1.2).

Run with:
    python -m unittest tests.test_gravity_options -v
"""

import math
import unittest

from core.logging_setup import PipelineError
from solving.gravity_options import (
    GravityOptions,
    has_any_load,
    parse_gravity,
)


class ParseGravityTests(unittest.TestCase):
    def test_absent_is_none(self):
        self.assertIsNone(parse_gravity(None))

    def test_good_block_with_default_g(self):
        gravity = parse_gravity({"direction": [0, 0, -1]})
        self.assertIsInstance(gravity, GravityOptions)
        self.assertEqual(gravity.g, 9810.0)
        self.assertEqual(gravity.direction, (0.0, 0.0, -1.0))

    def test_good_block_with_explicit_g(self):
        gravity = parse_gravity({"direction": (1, 0, 0), "g": 1000})
        self.assertEqual(gravity.g, 1000.0)

    def test_unit_direction_is_normalised(self):
        gravity = parse_gravity({"direction": [3, 0, -4]})
        ux, uy, uz = gravity.unit_direction
        self.assertAlmostEqual(ux, 0.6)
        self.assertAlmostEqual(uy, 0.0)
        self.assertAlmostEqual(uz, -0.8)
        self.assertAlmostEqual(math.sqrt(ux * ux + uy * uy + uz * uz), 1.0)

    def test_vector_is_g_times_unit_direction(self):
        gravity = parse_gravity({"direction": [0, 5, 0], "g": 2000})
        self.assertEqual(gravity.vector, (0.0, 2000.0, 0.0))

    def test_is_frozen(self):
        gravity = parse_gravity({"direction": [0, 0, -1]})
        with self.assertRaises(Exception):
            gravity.g = 1.0

    def _refused(self, spec):
        with self.assertRaises(PipelineError) as ctx:
            parse_gravity(spec)
        return str(ctx.exception)

    def test_zero_vector_refused(self):
        self.assertIn("zero vector", self._refused({"direction": [0, 0, 0]}))
        self.assertIn("zero vector", self._refused({"direction": [0.0, -0.0, 0]}))

    def test_non_finite_direction_refused(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                self._refused({"direction": [0, 0, bad]})

    def test_missing_direction_refused_never_defaulted(self):
        self.assertIn("never defaulted", self._refused({}))
        self.assertIn("never defaulted", self._refused({"g": 9810.0}))

    def test_bad_direction_shapes_refused(self):
        for bad in ([0, 0], [0, 0, 1, 0], "down", None, 5, [0, "a", 1], [True, 0, 0]):
            with self.subTest(bad=bad):
                self._refused({"direction": bad})

    def test_g_must_be_positive_finite_number(self):
        for bad in (0, -9810, math.nan, math.inf, "9810", None, True):
            with self.subTest(bad=bad):
                text = self._refused({"direction": [0, 0, -1], "g": bad})
                self.assertIn("mm/s^2", text)

    def test_unknown_key_refused(self):
        text = self._refused({"direction": [0, 0, -1], "gee": 9810})
        self.assertIn("gee", text)

    def test_non_dictionary_refused(self):
        for bad in ([0, 0, -1], "gravity", 9810, True):
            with self.subTest(bad=bad):
                self._refused(bad)


class HasAnyLoadTests(unittest.TestCase):
    FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0]}]

    def test_loads_only(self):
        self.assertTrue(has_any_load(self.FORCE))
        self.assertTrue(has_any_load(self.FORCE, None))

    def test_gravity_only(self):
        gravity = parse_gravity({"direction": [0, 0, -1]})
        self.assertTrue(has_any_load([], gravity))
        self.assertTrue(has_any_load(None, gravity))

    def test_both(self):
        gravity = parse_gravity({"direction": [0, 0, -1]})
        self.assertTrue(has_any_load(self.FORCE, gravity))

    def test_neither_is_refused_state(self):
        self.assertFalse(has_any_load([]))
        self.assertFalse(has_any_load([], None))
        self.assertFalse(has_any_load(None, None))


if __name__ == "__main__":
    unittest.main()
