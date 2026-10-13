"""Copy a run writes a typed number exactly (08 item 23, 06 D16): the old ":g" format kept six
significant digits, so a typed force of -153770.266 N was written as -153770.

Run with:
    python -m unittest tests.test_copy_run_exact_numbers -v
"""

import unittest

from core.logging_setup import PipelineError
from tagging import config_patch
from tests import _project_builder as builder

FORCE = -153770.266123


def _loads(text):
    namespace = {}
    exec(text, namespace)
    return namespace["LOADS"]


class CopyRunExactNumberTests(unittest.TestCase):
    def setUp(self):
        self.source = builder.run_config_text("large_deflection")

    def test_a_force_with_many_digits_is_written_exactly(self):
        result = config_patch.patch_load_force(self.source, "LOAD", FORCE, 1)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(_loads(result.new_text)[0]["vector"], [0.0, FORCE, 0.0])

    def test_a_value_that_formatted_exactly_before_is_byte_identical(self):
        result = config_patch.patch_load_force(self.source, "LOAD", -100.0, 1)
        self.assertIn('"vector": [0, -100, 0]', result.new_text)

    def test_an_offset_is_carried_exactly(self):
        text = self.source.replace('"vector": [0, -250, 0]',
                                   '"vector": [0, -250, 0], "offset": [0, 0, 12.3456789]')
        self.assertIn("12.3456789", text)
        result = config_patch.patch_load_force(text, "LOAD", FORCE, 1)
        self.assertTrue(result.ok, result.reason)
        entry = _loads(result.new_text)[0]
        self.assertEqual(entry["vector"], [0.0, FORCE, 0.0])
        self.assertEqual(entry["offset"], [0, 0, 12.3456789])

    def test_a_validation_number_is_written_exactly(self):
        result = config_patch.patch_validation_literal(self.source, "force", FORCE)
        self.assertTrue(result.ok, result.reason)
        namespace = {}
        exec(result.new_text, namespace)
        self.assertEqual(namespace["VALIDATION"]["force"], FORCE)

    def test_not_a_number_is_refused(self):
        for bad in (float("nan"), float("inf")):
            with self.subTest(value=bad), self.assertRaises(PipelineError):
                config_patch.patch_load_force(self.source, "LOAD", bad, 1)


if __name__ == "__main__":
    unittest.main()
