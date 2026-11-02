"""
config_patch.patch_setup_values and the GRAVITY block (L1.2 Session B, chunk B2a): insert, replace
and remove next to SYMMETRY_PLANE, the verification that goes through parse_gravity (a block with
no "g" or a hand-written direction is not a false 'Internal error'), byte-identical all-defaults
edit of a gravity run, and the refusals.

Run with:
    python -m unittest tests.test_gravity_edit_patch -v
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from tagging import config_patch
from tagging.setup_run import render_config
from tests.fixtures import specs

FIXED = specs.BEAM_FIXED
LOAD = specs.BEAM_LOAD
G_DOWN = {"direction": [0, -1, 0], "g": 9810.0}


def _module(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_config.py"
        path.write_text(text, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_t_gravity_patch", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def render(**kw):
    kw.setdefault("loads", LOAD)
    return render_config("ss304", FIXED, kw.pop("loads"), "proj", "r1", **kw)


def patch(text, loads=LOAD, plane=None, analysis=None, **kw):
    return config_patch.patch_setup_values(text, "ss304", FIXED, loads, plane, analysis, **kw)


class InsertReplaceRemoveTests(unittest.TestCase):
    def test_insert_gives_exactly_what_render_config_writes(self):
        result = patch(render(), gravity=G_DOWN)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(gravity=G_DOWN))
        self.assertEqual(_module(result.new_text).GRAVITY, G_DOWN)

    def test_insert_goes_after_symmetry_plane_like_render_config(self):
        base = render(symmetry_plane="XY")
        result = patch(base, plane="XY", gravity=G_DOWN)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(symmetry_plane="XY", gravity=G_DOWN))

    def test_insert_into_a_gravity_only_run_with_empty_loads(self):
        base = render(loads=[])
        result = patch(base, loads=[], gravity=G_DOWN)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(loads=[], gravity=G_DOWN))

    def test_remove_gives_back_the_plain_render(self):
        for kw in ({}, {"symmetry_plane": "YZ"}):
            plane = kw.get("symmetry_plane")
            result = patch(render(gravity=G_DOWN, **kw), plane=plane, gravity=None)
            self.assertTrue(result.ok, result.reason)
            self.assertEqual(result.new_text, render(**kw))
            self.assertIsNone(getattr(_module(result.new_text), "GRAVITY", None))

    def test_remove_takes_the_generated_docstring_with_it(self):
        result = patch(render(gravity=G_DOWN), gravity=None)
        self.assertNotIn("Self-weight", result.new_text)
        self.assertNotIn("GRAVITY", result.new_text)

    def test_remove_keeps_a_hand_written_docstring_that_is_not_the_generated_one(self):
        text = render(gravity=G_DOWN).replace("Self-weight: a body load", "My own note: a body load")
        result = patch(text, gravity=None)
        self.assertTrue(result.ok, result.reason)
        self.assertIn("My own note", result.new_text)
        self.assertNotIn("GRAVITY", result.new_text)

    def test_replace_changes_only_the_assignment(self):
        text = render(gravity=G_DOWN)
        new = {"direction": [0, 0, -1], "g": 9000.0}
        result = patch(text, gravity=new)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(gravity=new))
        self.assertEqual(_module(result.new_text).GRAVITY, new)
        # the comment a person wrote above the block survives a replace
        commented = text.replace("GRAVITY = ", "# my note about gravity\nGRAVITY = ")
        again = patch(commented, gravity=new)
        self.assertIn("# my note about gravity", again.new_text)

    def test_replace_g_only(self):
        result = patch(render(gravity=G_DOWN), gravity={"direction": [0, -1, 0], "g": 1635.0})
        self.assertEqual(_module(result.new_text).GRAVITY["g"], 1635.0)

    def test_round_trip_insert_then_remove_is_byte_identical(self):
        original = render(symmetry_plane="XZ")
        there = patch(original, plane="XZ", gravity=G_DOWN)
        back = patch(there.new_text, plane="XZ", gravity=None)
        self.assertEqual(back.new_text, original)


class ByteIdenticalTests(unittest.TestCase):
    def test_all_defaults_edit_of_a_gravity_run_is_byte_identical(self):
        text = render(gravity=G_DOWN)
        result = patch(text, gravity=dict(G_DOWN))
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, text)

    def test_gravity_not_given_leaves_the_block_alone(self):
        text = render(gravity=G_DOWN)
        result = patch(text)
        self.assertEqual(result.new_text, text)
        # even when another value changes
        changed = patch(text, loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0, -5.0, 0]}])
        self.assertIn('"g": 9810', changed.new_text)
        self.assertEqual(_module(changed.new_text).GRAVITY, G_DOWN)

    def test_block_without_g_is_not_a_false_internal_error(self):
        text = render(gravity=G_DOWN).replace('GRAVITY = {"direction": [0, -1, 0], "g": 9810}',
                                              'GRAVITY = {"direction": [0, -1, 0]}')
        self.assertIn('{"direction": [0, -1, 0]}', text)
        result = patch(text, gravity={"direction": [0, -1, 0], "g": 9810.0})
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, text)           # nothing rewritten
        # and a change in another value alongside it still verifies
        edited = patch(text, loads=[], gravity={"direction": [0, -1, 0], "g": 9810.0})
        self.assertTrue(edited.ok, edited.reason)

    def test_hand_written_oblique_direction_kept_byte_identical(self):
        oblique = {"direction": [0.3, -0.9, 0.1], "g": 9810.0}
        text = render(gravity=oblique)
        result = patch(text, gravity={"direction": [0.3, -0.9, 0.1], "g": 9810.0})
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, text)

    def test_a_hand_written_direction_of_another_length_is_the_same_direction(self):
        text = render(gravity={"direction": [0, -2, 0], "g": 9810.0})
        result = patch(text, gravity={"direction": [0, -1, 0], "g": 9810.0})
        self.assertEqual(result.new_text, text)

    def test_oblique_to_axis_is_a_real_change(self):
        text = render(gravity={"direction": [0.3, -0.9, 0.1], "g": 9810.0})
        result = patch(text, gravity=G_DOWN)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(_module(result.new_text).GRAVITY, G_DOWN)


class RefusalTests(unittest.TestCase):
    def test_invalid_new_gravity_is_refused_nothing_to_write(self):
        for bad in ({"direction": [0, 0, 0]}, {"direction": [0, -1, 0], "g": -1},
                    {"direction": [0, -1, 0], "g": 9810, "extra": 1}, {"g": 9810}, "down"):
            result = patch(render(), gravity=bad)
            self.assertFalse(result.ok, bad)
            self.assertIn("GRAVITY is not valid", result.reason)

    def test_an_existing_malformed_gravity_is_refused_not_crashed(self):
        text = render(gravity=G_DOWN).replace('"direction": [0, -1, 0]', '"direction": [0, 0, 0]')
        result = patch(text, gravity=G_DOWN)
        self.assertFalse(result.ok)
        self.assertIn("GRAVITY is not valid", result.reason)

    def test_gravity_that_is_not_a_literal_dict_is_refused_when_it_must_change(self):
        text = render().rstrip("\n") + '\n\nGRAVITY = dict(direction=[0, -1, 0])\n'
        result = patch(text, gravity={"direction": [0, 0, -1], "g": 9810.0})
        self.assertFalse(result.ok)
        self.assertIn("edit it by hand", result.reason)
        # unchanged, it is not touched
        self.assertTrue(patch(text, gravity={"direction": [0, -1, 0], "g": 9810.0}).ok)

    def test_the_verification_catches_a_patch_that_did_not_take(self):
        original = config_patch._patch_gravity
        try:
            config_patch._patch_gravity = lambda text, gravity: config_patch.PatchResult(True, new_text=text)
            result = patch(render(), gravity=G_DOWN)
        finally:
            config_patch._patch_gravity = original
        self.assertFalse(result.ok)
        self.assertIn("patched GRAVITY does not equal the intended value", result.reason)

    def test_same_gravity_through_parse_gravity(self):
        self.assertTrue(config_patch.same_gravity(None, None))
        self.assertFalse(config_patch.same_gravity(None, G_DOWN))
        self.assertTrue(config_patch.same_gravity({"direction": [0, -1, 0]}, G_DOWN))
        self.assertFalse(config_patch.same_gravity(G_DOWN, {"direction": [0, -1, 0], "g": 9000}))


if __name__ == "__main__":
    unittest.main()
