"""
Unit tests for the "Copy a run" feature: tagging/config_patch.py's
span-precise edits and tagging/copy_run.py's whitelist copy/cleanup.

Run with:
    python -m unittest tests.test_copy_run -v
"""

import difflib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from core.names import check_directory_name
from tagging import config_patch, copy_run
from tagging import run_record
from tests import _project_builder as builder



def _diff(old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True), lineterm=""))


def _changed_line_count(old: str, new: str) -> int:
    """Number of SOURCE lines that differ between old and new (one
    one-line replacement counts as 1, not 2, unlike a raw count of unified
    diff +/- markers) - used to assert a patch changed ONLY the intended
    line(s). Implemented via SequenceMatcher so insert/delete/replace are
    each counted by the number of OLD lines they touch, which is exactly
    "how many lines of the original were altered"."""
    matcher = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines())
    changed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed


class PatchLoadForceTests(unittest.TestCase):
    def setUp(self):
        self.source = builder.run_config_text("large_deflection")

    def test_change_force_value(self):
        result = config_patch.patch_load_force(self.source, "LOAD", -100.0, 1)
        self.assertTrue(result.ok, result.reason)
        self.assertIn('"vector": [0, -100, 0]', result.new_text)
        self.assertEqual(_changed_line_count(self.source, result.new_text), 1,
                         _diff(self.source, result.new_text))

    def test_change_axis(self):
        result = config_patch.patch_load_force(self.source, "LOAD", -250.0, 0)
        self.assertTrue(result.ok, result.reason)
        self.assertIn('"vector": [-250, 0, 0]', result.new_text)
        self.assertEqual(_changed_line_count(self.source, result.new_text), 1,
                         _diff(self.source, result.new_text))

    def test_unpatchable_computed_vector_refused(self):
        bad = (
            'MATERIAL = "ss304"\nCONSTRAINTS = []\n'
            'LOADS = [\n'
            '    {"target": "LOAD", "type": "force", "vector": [0, -1*250, 0]},\n'
            ']\n'
        )
        result = config_patch.patch_load_force(bad, "LOAD", -100.0, 1)
        self.assertFalse(result.ok)
        self.assertIn("edit the force value by hand", result.reason)

    def test_wrong_target_refused(self):
        result = config_patch.patch_load_force(self.source, "NO_SUCH_TARGET", -100.0, 1)
        self.assertFalse(result.ok)

    def test_pressure_load_refused(self):
        source = (
            'MATERIAL = "ss304"\nCONSTRAINTS = []\n'
            'LOADS = [\n'
            '    {"target": "LOAD", "type": "pressure", "magnitude": 5},\n'
            ']\n'
        )
        result = config_patch.patch_load_force(source, "LOAD", -100.0, 1)
        self.assertFalse(result.ok)
        self.assertIn("not a force load", result.reason)


class PatchMaterialTests(unittest.TestCase):
    def setUp(self):
        self.source = builder.run_config_text("large_deflection")

    def test_change_material(self):
        result = config_patch.patch_material(self.source, "ss304")
        self.assertTrue(result.ok, result.reason)
        self.assertIn('MATERIAL = "ss304"', result.new_text)
        self.assertEqual(_changed_line_count(self.source, result.new_text), 1,
                         _diff(self.source, result.new_text))


class PatchValidationTests(unittest.TestCase):
    def setUp(self):
        self.source = builder.run_config_text("large_deflection")

    def test_change_force(self):
        result = config_patch.patch_validation_literal(self.source, "force", -100)
        self.assertTrue(result.ok, result.reason)
        self.assertIn('"force": -100,', result.new_text)
        self.assertEqual(_changed_line_count(self.source, result.new_text), 1,
                         _diff(self.source, result.new_text))

    def test_change_direction(self):
        result = config_patch.patch_validation_literal(self.source, "direction", 0)
        self.assertTrue(result.ok, result.reason)
        self.assertIn('"direction": 0,', result.new_text)
        self.assertEqual(_changed_line_count(self.source, result.new_text), 1,
                         _diff(self.source, result.new_text))

    def test_missing_key_refused(self):
        result = config_patch.patch_validation_literal(self.source, "no_such_key", 1)
        self.assertFalse(result.ok)

    def test_computed_value_refused(self):
        source = (
            'MATERIAL = "ss304"\nCONSTRAINTS = []\nLOADS = []\n'
            'VALIDATION = {"force": 250 * -1}\n'
        )
        result = config_patch.patch_validation_literal(source, "force", -100)
        self.assertFalse(result.ok)
        self.assertIn("not a plain literal", result.reason)


class PatchAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.nlgeom_source = builder.run_config_text("large_deflection")
        self.linear_source = builder.run_config_text("linear_beam")

    def test_remove_analysis(self):
        result = config_patch.patch_analysis(self.nlgeom_source, None)
        self.assertTrue(result.ok, result.reason)
        self.assertNotIn("ANALYSIS", result.new_text)
        self.assertIn("VALIDATION = {", result.new_text)
        # Spacing must stay sane: no triple-blank, and VALIDATION's own
        # preceding blank line (not render_config()'s own output, since it
        # never writes VALIDATION - a hand-added block) must be preserved.
        self.assertNotIn("\n\n\n", result.new_text)

    def test_add_analysis(self):
        result = config_patch.patch_analysis(
            self.linear_source, {"nlgeom": True, "max_increments": 100},
        )
        self.assertTrue(result.ok, result.reason)
        self.assertIn('ANALYSIS = {"nlgeom": True, "max_increments": 100}', result.new_text)
        self.assertIn("# ANALYSIS (above) switches on large deflection", result.new_text)

    def test_change_max_increments(self):
        result = config_patch.patch_analysis(
            self.nlgeom_source, {"nlgeom": True, "max_increments": 50},
        )
        self.assertTrue(result.ok, result.reason)
        self.assertIn('"max_increments": 50', result.new_text)
        self.assertEqual(_changed_line_count(self.nlgeom_source, result.new_text), 1,
                         _diff(self.nlgeom_source, result.new_text))

    def test_add_then_remove_round_trips_to_no_analysis(self):
        added = config_patch.patch_analysis(self.linear_source, {"nlgeom": True, "max_increments": 100})
        self.assertTrue(added.ok)
        removed = config_patch.patch_analysis(added.new_text, None)
        self.assertTrue(removed.ok)
        self.assertNotIn("ANALYSIS", removed.new_text)
        # Loading it must still work and produce the same values either way.
        import ast
        tree = ast.parse(removed.new_text)
        names = {s.targets[0].id for s in tree.body if isinstance(s, ast.Assign)}
        self.assertNotIn("ANALYSIS", names)


class ConsistencyCheckTests(unittest.TestCase):
    def test_consistent_no_warning(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"target": "LOAD", "direction": 1, "force": -250}
        self.assertIsNone(config_patch.check_validation_consistency(loads, validation))

    def test_sign_mismatch_warns(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"target": "LOAD", "direction": 1, "force": 250}
        warning = config_patch.check_validation_consistency(loads, validation)
        self.assertIsNotNone(warning)
        self.assertIn("disagrees", warning)

    def test_magnitude_mismatch_warns(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"target": "LOAD", "direction": 1, "force": -100}
        self.assertIsNotNone(config_patch.check_validation_consistency(loads, validation))

    def test_axis_mismatch_warns(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"target": "LOAD", "direction": 0, "force": -250}
        self.assertIsNotNone(config_patch.check_validation_consistency(loads, validation))

    def test_no_validation_no_warning(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        self.assertIsNone(config_patch.check_validation_consistency(loads, None))

    def test_validation_without_force_key_no_warning(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        self.assertIsNone(config_patch.check_validation_consistency(loads, {"case": "x"}))


# --------------------------------------------------------------------------- #
# Whitelist copy
# --------------------------------------------------------------------------- #

class CopyRunFilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project_dir = Path(self._tmp.name)
        self.runs_dir = run_layout.runs_dir(self.project_dir)
        self.src_dir = self.runs_dir / "source_run"
        self.src_dir.mkdir(parents=True)
        run_layout.config_file(self.src_dir).write_text(
            'MATERIAL = "ss304"\nCONSTRAINTS = []\nLOADS = []\n', encoding="utf-8",
        )
        builder.install_tags(self.src_dir)

    def _add_mesh_files(self):
        run_layout.ensure_parent(run_layout.mesh_file(self.src_dir)).write_text("mesh data", encoding="utf-8")
        run_layout.ensure_parent(run_layout.mesh_inputs_file(self.src_dir)).write_text("{}", encoding="utf-8")
        run_layout.ensure_parent(run_layout.mesh_state_file(self.src_dir)).write_text('{"built": true}', encoding="utf-8")

    def _add_unwanted_files(self):
        run_layout.results_dir(self.src_dir).mkdir(exist_ok=True)
        run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(self.src_dir), "job")).write_text("frd", encoding="utf-8")
        run_layout.ensure_parent(run_layout.render_whole_file(self.src_dir, "source_run")).write_bytes(b"\x89PNG")
        run_layout.ensure_parent(run_layout.report_file(self.src_dir, "source_run")).write_text("<html></html>", encoding="utf-8")
        run_layout.ensure_parent(run_layout.report_data_file(self.src_dir, "source_run")).write_text("{}", encoding="utf-8")
        run_layout.ensure_parent(run_layout.pipeline_log_file(self.src_dir, "source_run")).write_text("log", encoding="utf-8")
        run_layout.ensure_parent(run_layout.view_settings_file(self.src_dir)).write_text("{}", encoding="utf-8")
        (self.src_dir / "run_log.txt").write_text("log", encoding="utf-8")
        (self.src_dir / "__pycache__").mkdir()
        (self.src_dir / "__pycache__" / "run_config.cpython-312.pyc").write_bytes(b"\x00")
        (self.src_dir / "some_unknown_file.xyz").write_text("?", encoding="utf-8")

    def test_whitelist_copy_excludes_everything_else(self):
        self._add_mesh_files()
        self._add_unwanted_files()
        result = copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=True)
        self.assertTrue(result.ok, result.reason)
        new_files = {p.name for p in result.new_run_dir.iterdir()}
        new = result.new_run_dir
        expected = {run_layout.config_file(new), run_layout.record_file(new), run_layout.manifest_file(new),
                    *run_layout.mesh_files(new)}
        self.assertEqual(new_files, {p.relative_to(new).parts[0] for p in expected})

    def test_new_mesh_copies_no_mesh_files(self):
        self._add_mesh_files()
        result = copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=False)
        self.assertTrue(result.ok, result.reason)
        new_files = {p.name for p in result.new_run_dir.iterdir()}
        new = result.new_run_dir
        expected = {run_layout.config_file(new), run_layout.record_file(new), run_layout.manifest_file(new)}
        self.assertEqual(new_files, {p.relative_to(new).parts[0] for p in expected})

    def test_keep_mesh_without_built_mesh_refused(self):
        result = copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=True)
        self.assertFalse(result.ok)
        self.assertIn("no built mesh", result.reason)

    def test_source_never_modified(self):
        self._add_mesh_files()
        self._add_unwanted_files()
        before = sorted(p.relative_to(self.src_dir) for p in self.src_dir.rglob("*"))
        copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=True)
        after = sorted(p.relative_to(self.src_dir) for p in self.src_dir.rglob("*"))
        self.assertEqual(before, after)

    def test_destination_already_exists_refused(self):
        self._add_mesh_files()
        (self.runs_dir / "new_run").mkdir()
        result = copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=False)
        self.assertFalse(result.ok)

    def test_failure_mid_copy_removes_only_new_folder(self):
        self._add_mesh_files()
        calls = []

        def flaky_copy2(src, dst, *, orig=copy_run.shutil.copy2):
            calls.append(Path(dst).name)
            if Path(dst).name == run_layout.mesh_inputs_file(self.src_dir).name:
                raise OSError("simulated disk failure")
            return orig(src, dst)

        with mock.patch.object(copy_run.shutil, "copy2", side_effect=flaky_copy2):
            result = copy_run.copy_run_files(self.project_dir, "source_run", "new_run", keep_mesh=True)

        self.assertFalse(result.ok)
        self.assertFalse((self.runs_dir / "new_run").exists())
        self.assertTrue(self.src_dir.is_dir())
        self.assertTrue(run_layout.mesh_file(self.src_dir).is_file())


# --------------------------------------------------------------------------- #
# Name validation reuse (same rules as a new run)
# --------------------------------------------------------------------------- #

class NameValidationReuseTests(unittest.TestCase):
    def test_duplicate_name_ignoring_case_refused(self):
        problem = check_directory_name("Run_3", existing=["run_3"])
        self.assertIsNotNone(problem)
        self.assertIn("already exists", problem)

    def test_bad_characters_refused(self):
        problem = check_directory_name("run 3!")
        self.assertIsNotNone(problem)

    def test_reserved_windows_name_refused(self):
        problem = check_directory_name("CON")
        self.assertIsNotNone(problem)
        self.assertIn("reserved Windows device name", problem)

    def test_valid_unique_name_accepted(self):
        problem = check_directory_name("3_copy", existing=["3", "0_1"])
        self.assertIsNone(problem)


if __name__ == "__main__":
    unittest.main()
