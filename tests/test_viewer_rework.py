"""
Unit tests for the viewer/report rework: field catalogue, scale resolution,
increment selection, jobname-aware find_vtu, view_settings persistence, and
the menu's comma-separated multi-selection parsing.

Run with:
    python -m unittest tests.test_viewer_rework -v
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from viewing import fields as field_catalogue
from viewing import view_settings
from viewing.quick_view import resolve_scale
from viewing.vtu_export import find_vtu


# --------------------------------------------------------------------------- #
# Scale argument parsing / default-scale rule
# --------------------------------------------------------------------------- #

class ResolveScaleTests(unittest.TestCase):
    def test_true_is_one(self):
        factor, mode, shrinks = resolve_scale("true", max_displacement=10.0, diagonal=100.0, nlgeom=False)
        self.assertEqual(factor, 1.0)
        self.assertEqual(mode, "true")
        self.assertIsNone(shrinks)

    def test_auto_matches_original_rule(self):
        # DEFAULT_TARGET_FRACTION * diagonal / max_displacement
        factor, mode, shrinks = resolve_scale("auto", max_displacement=20.0, diagonal=400.0, nlgeom=False)
        self.assertAlmostEqual(factor, 0.05 * 400.0 / 20.0)
        self.assertEqual(mode, "auto")

    def test_auto_can_shrink(self):
        # A genuinely huge displacement: auto factor < 1.0, and shrinks=True.
        factor, mode, shrinks = resolve_scale("auto", max_displacement=263.7, diagonal=400.999, nlgeom=False)
        self.assertLess(factor, 1.0)
        self.assertTrue(shrinks)

    def test_auto_can_enlarge(self):
        factor, mode, shrinks = resolve_scale("auto", max_displacement=0.1, diagonal=400.0, nlgeom=False)
        self.assertGreater(factor, 1.0)
        self.assertFalse(shrinks)

    def test_default_nlgeom_run_is_true_scale(self):
        # Even with a huge displacement that would otherwise auto-shrink.
        factor, mode, shrinks = resolve_scale("default", max_displacement=263.7, diagonal=400.999, nlgeom=True)
        self.assertEqual(factor, 1.0)
        self.assertIn("default", mode)

    def test_default_linear_run_never_shrinks(self):
        # auto factor here would be < 1.0 - default must floor it at 1.0.
        factor, mode, shrinks = resolve_scale("default", max_displacement=263.7, diagonal=400.999, nlgeom=False)
        auto_factor = 0.05 * 400.999 / 263.7
        self.assertLess(auto_factor, 1.0)
        self.assertEqual(factor, 1.0)

    def test_default_linear_run_can_still_enlarge(self):
        # auto factor here is > 1.0 - default must use it (max(1.0, auto)).
        factor, mode, shrinks = resolve_scale("default", max_displacement=0.1, diagonal=400.0, nlgeom=False)
        auto_factor = 0.05 * 400.0 / 0.1
        self.assertGreater(auto_factor, 1.0)
        self.assertAlmostEqual(factor, auto_factor)

    def test_bare_number_keeps_working(self):
        factor, mode, shrinks = resolve_scale(2.5, max_displacement=10.0, diagonal=100.0, nlgeom=False)
        self.assertEqual(factor, 2.5)
        self.assertEqual(mode, "number")

    def test_numeric_string_accepted(self):
        factor, mode, shrinks = resolve_scale("3.0", max_displacement=10.0, diagonal=100.0, nlgeom=False)
        self.assertEqual(factor, 3.0)

    def test_unrecognised_string_raises(self):
        with self.assertRaises(PipelineError):
            resolve_scale("nonsense", max_displacement=10.0, diagonal=100.0, nlgeom=False)

    def test_zero_displacement_true_is_still_one(self):
        factor, mode, shrinks = resolve_scale("auto", max_displacement=0.0, diagonal=100.0, nlgeom=False)
        self.assertEqual(factor, 1.0)


# --------------------------------------------------------------------------- #
# Field catalogue
# --------------------------------------------------------------------------- #

class _FakeMesh:
    """Minimal stand-in for a pyvista mesh's point_data mapping behaviour,
    enough for field_catalogue.extract_scalar()."""
    def __init__(self, point_data):
        self.point_data = point_data


class FieldCatalogueTests(unittest.TestCase):
    def setUp(self):
        self.point_data = {
            "U": np.array([[1.0, -2.0, 0.5], [3.0, 4.0, 0.0]]),
            "S_Mises": np.array([10.0, 20.0]),
            "RF": np.array([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0]]),
            "S_Principal": np.array([[-5.0, 0.0, 5.0, 5.0], [-1.0, 1.0, 9.0, 9.0]]),
        }
        self.mesh = _FakeMesh(dict(self.point_data))

    def test_available_fields_excludes_missing_source(self):
        specs = field_catalogue.available_fields(self.point_data.keys())
        keys = {s.key for s in specs}
        self.assertIn("S_Mises", keys)
        self.assertIn("U", keys)
        self.assertIn("U_x", keys)
        self.assertNotIn("ERROR", keys)  # not present in this synthetic set

    def test_u_magnitude(self):
        spec = field_catalogue.get_field("U")
        values, name = field_catalogue.extract_scalar(self.mesh, spec)
        expected = np.linalg.norm(self.point_data["U"], axis=1)
        np.testing.assert_allclose(values, expected)

    def test_u_x_sign_preserved(self):
        spec = field_catalogue.get_field("U_x")
        values, name = field_catalogue.extract_scalar(self.mesh, spec)
        np.testing.assert_array_equal(values, [1.0, 3.0])

    def test_u_y_sign_preserved_negative(self):
        spec = field_catalogue.get_field("U_y")
        values, name = field_catalogue.extract_scalar(self.mesh, spec)
        np.testing.assert_array_equal(values, [-2.0, 4.0])

    def test_u_z_sign_preserved(self):
        spec = field_catalogue.get_field("U_z")
        values, name = field_catalogue.extract_scalar(self.mesh, spec)
        np.testing.assert_array_equal(values, [0.5, 0.0])

    def test_s_mises_is_plain_scalar(self):
        spec = field_catalogue.get_field("S_Mises")
        values, name = field_catalogue.extract_scalar(self.mesh, spec)
        np.testing.assert_array_equal(values, [10.0, 20.0])
        self.assertEqual(name, "S_Mises")

    def test_principal_components_signed_not_normed(self):
        for key, column in (("S_min", 0), ("S_mid", 1), ("S_max", 2), ("S_worst", 3)):
            spec = field_catalogue.get_field(key)
            values, _ = field_catalogue.extract_scalar(self.mesh, spec)
            np.testing.assert_array_equal(values, self.point_data["S_Principal"][:, column])

    def test_principal_stress_mapping_pinned_by_value(self):
        # S_Principal columns, known values: [Min, Mid, Max, Worst] = [-10, 0, 5, -10].
        # Pins the mapping by VALUE, not just by column index, so a future
        # accidental column swap would be caught even if the test above's
        # column-index assertions were somehow also swapped to match.
        mesh = _FakeMesh({"S_Principal": np.array([[-10.0, 0.0, 5.0, -10.0]])})
        s_max, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_max"))
        s_mid, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_mid"))
        s_min, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_min"))
        s_worst, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_worst"))
        self.assertEqual(s_max[0], 5.0)
        self.assertEqual(s_mid[0], 0.0)
        self.assertEqual(s_min[0], -10.0)
        self.assertEqual(s_worst[0], -10.0)

    def test_s_max_never_maps_to_column_0_s_min_never_to_column_2(self):
        # Guards directly against the exact mistake this field catalogue
        # once made (S_1 on column 0 - the smallest value - named as if it
        # were the largest).
        s_max_spec = field_catalogue.get_field("S_max")
        s_min_spec = field_catalogue.get_field("S_min")
        self.assertNotEqual(s_max_spec.component, 0)
        self.assertEqual(s_max_spec.component, 2)
        self.assertNotEqual(s_min_spec.component, 2)
        self.assertEqual(s_min_spec.component, 0)

    def test_no_s1_or_s3_key_remains(self):
        keys = {spec.key for spec in field_catalogue.FIELD_CATALOGUE}
        self.assertNotIn("S_1", keys)
        self.assertNotIn("S_3", keys)

    def test_missing_field_raises(self):
        spec = field_catalogue.get_field("ERROR")
        with self.assertRaises(KeyError):
            field_catalogue.extract_scalar(self.mesh, spec)

    def test_unknown_key_raises(self):
        with self.assertRaises(KeyError):
            field_catalogue.get_field("NOT_A_FIELD")

    def test_no_strain_field_in_catalogue(self):
        keys = {spec.key for spec in field_catalogue.FIELD_CATALOGUE}
        for bad in ("E", "EE", "ME", "STRAIN"):
            self.assertNotIn(bad, keys)


# --------------------------------------------------------------------------- #
# find_vtu with mixed jobnames
# --------------------------------------------------------------------------- #

class FindVtuJobnameTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.results_dir = Path(self._tmp.name)

    def _touch(self, name: str):
        (self.results_dir / name).write_text("x", encoding="utf-8")

    def test_picks_correct_file_and_ignores_others(self):
        self._touch("proj_0_1.1.vtu")
        self._touch("proj_0_1.2.vtu")
        self._touch("proj_3.1.vtu")
        self._touch("proj_3.2.vtu")
        result = find_vtu(self.results_dir, jobname="proj_3")
        self.assertEqual(result.name, "proj_3.2.vtu")

    def test_no_deletion_of_other_jobname_files(self):
        self._touch("proj_0_1.6.vtu")
        self._touch("proj_3.1.vtu")
        before = sorted(p.name for p in self.results_dir.glob("*.vtu"))
        find_vtu(self.results_dir, jobname="proj_3")
        after = sorted(p.name for p in self.results_dir.glob("*.vtu"))
        self.assertEqual(before, after)

    def test_raises_when_no_match(self):
        self._touch("proj_0_1.1.vtu")
        with self.assertRaises(PipelineError):
            find_vtu(self.results_dir, jobname="proj_3")

    def test_single_increment_file_without_number(self):
        self._touch("proj_linear.vtu")
        result = find_vtu(self.results_dir, jobname="proj_linear")
        self.assertEqual(result.name, "proj_linear.vtu")

    def test_none_jobname_behaves_as_before(self):
        self._touch("proj_3.1.vtu")
        self._touch("proj_3.2.vtu")
        result = find_vtu(self.results_dir, jobname=None)
        self.assertEqual(result.name, "proj_3.2.vtu")

    def test_jobname_with_underscore_does_not_falsely_match_prefix(self):
        # "proj_0_1" and "proj_0_11" must not cross-match each other.
        self._touch("proj_0_1.1.vtu")
        self._touch("proj_0_11.1.vtu")
        result = find_vtu(self.results_dir, jobname="proj_0_1")
        self.assertEqual(result.name, "proj_0_1.1.vtu")


# --------------------------------------------------------------------------- #
# view_settings: read, write, stale hash, malformed file, atomic write
# --------------------------------------------------------------------------- #

class ViewSettingsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.run_dir = Path(self._tmp.name)
        self.frd_path = self.run_dir / "job.frd"
        self.frd_path.write_bytes(b"some frd content")

    def test_no_file_means_no_settings(self):
        self.assertIsNone(view_settings.load_settings(self.run_dir))
        self.assertIsNone(view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises"))

    def test_save_then_read_back(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        got = view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises")
        self.assertEqual(got, {"scale": "true", "increment": "last", "show_undeformed": True})

    def test_save_one_field_keeps_other_fields(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "U",
            scale=2.0, increment=3, show_undeformed=False,
        )
        mises = view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises")
        u = view_settings.field_settings(self.run_dir, self.frd_path, "U")
        self.assertEqual(mises["scale"], "true")
        self.assertEqual(u["scale"], 2.0)

    def test_stale_hash_means_no_settings(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        self.frd_path.write_bytes(b"a completely different result")
        self.assertIsNone(view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises"))

    def test_stale_status_distinguishes_never_saved_from_stale(self):
        # Never saved at all.
        settings, was_stale = view_settings.field_settings_status(self.run_dir, self.frd_path, "U")
        self.assertIsNone(settings)
        self.assertFalse(was_stale)

        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "U", scale="true", increment="last", show_undeformed=True,
        )
        self.frd_path.write_bytes(b"different now")
        settings, was_stale = view_settings.field_settings_status(self.run_dir, self.frd_path, "U")
        self.assertIsNone(settings)
        self.assertTrue(was_stale)

    def test_malformed_json_means_no_settings(self):
        (self.run_dir / view_settings.SETTINGS_FILENAME).write_text("{not json", encoding="utf-8")
        self.assertIsNone(view_settings.load_settings(self.run_dir))

    def test_wrong_structure_means_no_settings(self):
        (self.run_dir / view_settings.SETTINGS_FILENAME).write_text(
            json.dumps({"nothing": "relevant"}), encoding="utf-8"
        )
        self.assertIsNone(view_settings.load_settings(self.run_dir))

    def test_stale_file_is_not_deleted(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        self.frd_path.write_bytes(b"different")
        path = self.run_dir / view_settings.SETTINGS_FILENAME
        self.assertTrue(path.is_file())
        view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises")
        self.assertTrue(path.is_file(), "a stale file must never be silently deleted")

    def test_atomic_write_leaves_no_tmp_file(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        tmp_files = list(self.run_dir.glob("*.tmp"))
        self.assertEqual(tmp_files, [])

    def test_second_save_after_stale_discards_old_fields(self):
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_Mises",
            scale="true", increment="last", show_undeformed=True,
        )
        self.frd_path.write_bytes(b"re-solved result")
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "U",
            scale="auto", increment="last", show_undeformed=False,
        )
        self.assertIsNone(view_settings.field_settings(self.run_dir, self.frd_path, "S_Mises"))
        self.assertIsNotNone(view_settings.field_settings(self.run_dir, self.frd_path, "U"))

    def test_retired_field_key_ignored_without_error(self):
        # A saved entry under a field key that no longer exists in the
        # catalogue (e.g. "S_1", retired when the principal-stress fields
        # were renamed to S_max/S_mid/S_min) must never raise or warn when
        # looked up, saved alongside, or read back - it is just inert data
        # that field_settings()'s plain dict lookup silently returns None
        # for, exactly like any other field key nobody asked about.
        path = self.run_dir / view_settings.SETTINGS_FILENAME
        frd_hash, frd_size = view_settings.frd_fingerprint(self.frd_path)
        path.write_text(json.dumps({
            "version": 1, "frd_sha256": frd_hash, "frd_size": frd_size,
            "fields": {"S_1": {"scale": "true", "increment": "last", "show_undeformed": True}},
        }), encoding="utf-8")

        # Looking up the retired key itself: returns its own stale-but-not-
        # removed entry, no crash (it is simply never dereferenced by any
        # current caller, since no caller ever looks up a key the menu
        # itself did not just offer).
        got = view_settings.field_settings(self.run_dir, self.frd_path, "S_1")
        self.assertEqual(got, {"scale": "true", "increment": "last", "show_undeformed": True})

        # Looking up a CURRENT key: no crash, correctly reports "none saved"
        # for it, entirely unaffected by the retired key's presence.
        self.assertIsNone(view_settings.field_settings(self.run_dir, self.frd_path, "S_max"))

        # Saving a new field alongside it must not crash or drop the file -
        # the retired entry is carried forward untouched (never deleted
        # silently), exactly like any other field this run never re-saved.
        view_settings.save_field_settings(
            self.run_dir, self.frd_path, "S_max",
            scale="true", increment="last", show_undeformed=True,
        )
        data = view_settings.load_settings(self.run_dir)
        self.assertIn("S_1", data["fields"])
        self.assertIn("S_max", data["fields"])


# --------------------------------------------------------------------------- #
# Multi-selection parsing ("1,3", "all", "1,1", "9", "a")
#
# cli.py's generate_report_menu() parses interactively via input(); this
# exercises the exact same validation rules as a pure function so they are
# unit-testable without driving stdin.
# --------------------------------------------------------------------------- #

def _parse_multiselect(raw: str, n_choices: int) -> list[int]:
    """
    Mirrors cli.py's generate_report_menu() validation exactly: parse a
    comma-separated list of 1-based indices, rejecting anything that is not
    a clean integer list, any index out of 1..n_choices, and any repeated
    index. Raises ValueError with a message on the first problem found,
    matching the menu's own reprompt conditions.
    """
    try:
        indices = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise ValueError(f"Could not parse '{raw}' as a comma-separated list of numbers")
    if not indices:
        raise ValueError("Enter at least one number, or 'all'")
    out_of_range = [i for i in indices if not (1 <= i <= n_choices)]
    if out_of_range:
        raise ValueError(f"{out_of_range} is out of range (1 to {n_choices})")
    if len(set(indices)) != len(indices):
        raise ValueError("The same number was entered more than once")
    return indices


class MultiSelectParsingTests(unittest.TestCase):
    N = 5

    def test_simple_list(self):
        self.assertEqual(_parse_multiselect("1,3", self.N), [1, 3])

    def test_single_value(self):
        self.assertEqual(_parse_multiselect("2", self.N), [2])

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            _parse_multiselect("9", self.N)

    def test_repeated_index_raises(self):
        with self.assertRaises(ValueError):
            _parse_multiselect("1,1", self.N)

    def test_non_numeric_raises(self):
        with self.assertRaises(ValueError):
            _parse_multiselect("a", self.N)

    def test_whitespace_tolerant(self):
        self.assertEqual(_parse_multiselect(" 1 , 2 ", self.N), [1, 2])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            _parse_multiselect("", self.N)


if __name__ == "__main__":
    unittest.main()
