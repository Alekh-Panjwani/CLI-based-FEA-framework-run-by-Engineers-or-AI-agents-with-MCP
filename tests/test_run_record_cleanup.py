"""Leftovers of step 3: a visible warning for an unreadable run record, a boolean is not a
sequence number, one text for the missing-manifest message, and two checks about a project
that has no runs/ folder.

Run with:
    python -m unittest tests.test_run_record_cleanup -v
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import project_files, run_layout
from core.logging_setup import PipelineError
from tagging import run_record, setup_config, setup_run
from tests import _windows_skips
from tests import _project_builder as builder
from tests._scripted import typed

WARNING = ("Note: run 'bad' has an unreadable or invalid run record and is not offered as a tag "
           "source.")
CONFIG = {"material": "ss304",
          "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
          "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}]}
ROLES = ["1", "3", "2", "-300", "1", "1", "6", "1", "1", "1", "1"]   # ... through, gravity (no), material, symmetry, large deflection, strain (D2), write
BAD_RECORDS = {"garbage": "{not json", "empty": "", "list": "[1, 2]", "true": '{"sequence": true}',
               "false": '{"sequence": false}', "missing": '{"kind": "normal"}'}


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def project_with_bad_record(self, body, name="p"):
        project = builder.make_project(self.root, name, previous_run="good")
        builder.write_run(project, "bad")
        run_layout.ensure_parent(run_layout.record_file(run_layout.run_root(project, "bad"))).write_text(body)
        return project


class WarningTests(_Base):
    def test_every_invalid_record_is_reported_and_skipped(self):
        for label, body in BAD_RECORDS.items():
            project = self.project_with_bad_record(body, name=label)
            lines = []
            self.assertEqual(run_record.previous_run(project, warn=lines.append), "good", label)
            self.assertEqual(lines, [WARNING], label)

    @_windows_skips.skip_without_posix_modes
    def test_an_unreadable_file_is_reported(self):
        project = self.project_with_bad_record("{}")
        record = run_layout.record_file(run_layout.run_root(project, "bad"))
        os.chmod(record, 0)
        self.addCleanup(os.chmod, record, 0o644)
        lines = []
        self.assertEqual(run_record.previous_run(project, warn=lines.append), "good")
        self.assertEqual(lines, [WARNING])

    def test_a_run_without_a_record_and_valid_records_print_nothing(self):
        project = builder.make_project(self.root, "q", previous_run="good")
        builder.write_run(project, "norecord", tags="beam")
        run_layout.record_file(run_layout.run_root(project, "norecord")).unlink()
        lines = []
        self.assertEqual(run_record.previous_run(project, warn=lines.append), "good")
        self.assertEqual(lines, [])

    def test_the_new_run_flow_shows_it_once_before_the_tag_question(self):
        project = self.project_with_bad_record("{nope")
        with mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed("second", "", "", *ROLES) as (_, out):
            setup_run.setup_run(project)
        text = out.getvalue()
        self.assertEqual(text.count(WARNING), 1)
        self.assertLess(text.index(WARNING), text.index("Where do this run's tags come from?"))
        self.assertIn("Replicate the tags of good", text)

    def test_the_headless_route_shows_it_on_stderr_once(self):
        project = self.project_with_bad_record("[]")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            setup_config.write_run_from_config(project, "next", CONFIG)
        self.assertEqual(err.getvalue(), WARNING + "\n")


class SequenceRuleTests(_Base):
    def sequence_of(self, value):
        self.count = getattr(self, "count", 0) + 1
        project = builder.make_project(self.root, f"s{self.count}")
        builder.write_run(project, "r")
        run_layout.ensure_parent(run_layout.record_file(run_layout.run_root(project, "r"))).write_text(json.dumps({"sequence": value, "kind": "normal"}))
        return run_record.read_record(run_layout.run_root(project, "r"))

    def test_booleans_are_invalid(self):
        self.assertIsNone(self.sequence_of(True))
        self.assertIsNone(self.sequence_of(False))

    def test_integers_still_pass(self):
        for value in (0, 1, 10 ** 12):
            self.assertEqual(self.sequence_of(value)["sequence"], value)


class MissingManifestMessageTests(_Base):
    def test_one_text_for_an_old_layout_run_and_a_deleted_manifest(self):
        old = builder.make_project(self.root, "old")
        builder.write_run(old, "r1", tags=None)
        new = builder.make_project(self.root, "new", previous_run="r1")
        run_layout.manifest_file(run_layout.run_root(new, "r1")).unlink()
        texts = []
        for run_dir in (run_layout.run_root(old, "r1"), run_layout.run_root(new, "r1")):
            with self.assertRaises(PipelineError) as ctx:
                run_layout.require_manifest(run_dir)
            texts.append(str(ctx.exception).replace(str(run_layout.manifest_file(run_dir)), "PATH"))
        self.assertEqual(texts[0], texts[1])
        self.assertNotIn("before that change", texts[0])
        self.assertIn("Create a new run", texts[0])


class ProjectWithoutRunsFolderTests(_Base):
    def test_ensure_project_files_creates_runs(self):
        project = builder.geometry_only(self.root, "bare")
        self.assertFalse(run_layout.runs_dir(project).exists())
        self.assertEqual(project_files.ensure_project_files(project),
                         ["runs/", "project_config.py"])
        self.assertTrue(run_layout.runs_dir(project).is_dir())

    def test_a_refused_configuration_creates_no_runs_folder(self):
        project = builder.geometry_only(self.root, "bare2")
        with self.assertRaises(setup_config.ConfigRefused):
            setup_config.write_run_from_config(project, "t1", {})
        self.assertFalse(run_layout.runs_dir(project).exists())
        self.assertFalse((project / "project_config.py").exists())


if __name__ == "__main__":
    unittest.main()
