"""The run-oriented layout: stage folders, the one old-layout message, the config loader.

Run with:
    python -m unittest tests.test_run_layout_move -v
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.config_loader import load_config_module
from core.logging_setup import PipelineError
from tagging import copy_run, run_record
from tests import _project_builder as builder
from tests._scripted import typed
from tools import mesh_menu


def _old_layout_run(root: Path):
    """A run folder made with the OLD layout: tags in tagging/, everything else at the run root."""
    project = builder.make_project(root, "proj")
    run_dir = project / "runs" / "old"
    (run_dir / "tagging").mkdir(parents=True)
    (run_dir / "run_config.py").write_text("MATERIAL = 'ss304'\n")
    (run_dir / "tagging" / "tag_manifest.json").write_text("{}")
    (run_dir / "mesh.msh").write_text("mesh")
    (run_dir / "run_meta.json").write_text("{}")
    return project, run_dir


class StageFolderTests(unittest.TestCase):
    def test_a_built_run_keeps_only_three_files_and_stage_folders_at_its_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp), "proj", previous_run="r1")
            root = run_layout.run_root(project, "r1")
            self.assertEqual(run_layout.manifest_file(root), root / "setup" / "tag_manifest.json")
            self.assertEqual(run_layout.record_file(root), root / "setup" / "run_meta.json")
            self.assertTrue(run_layout.manifest_file(root).is_file())
            self.assertTrue(run_layout.record_file(root).is_file())
            self.assertEqual(sorted(p.name for p in root.iterdir() if p.is_file()), ["run_config.py"])
            self.assertEqual(sorted(p.name for p in root.iterdir() if p.is_dir()), ["mesh", "results", "setup"])

    def test_the_mesh_files_are_in_the_mesh_folder(self):
        root = Path("/w/projects/p/runs/r")
        self.assertEqual({p.parent for p in run_layout.mesh_files(root)}, {root / "mesh"})


class OldLayoutTests(unittest.TestCase):
    def _message(self, run_dir):
        return run_layout.old_layout_message(run_dir)

    def test_the_marker_names_an_old_run_and_not_a_new_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, old = _old_layout_run(Path(tmp))
            self.assertTrue(run_layout.is_old_layout(old))
            new = builder.write_run(project, "new")
            self.assertFalse(run_layout.is_old_layout(new))

    def test_every_entry_point_gives_the_same_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, old = _old_layout_run(Path(tmp).resolve())
            expected = self._message(old)
            texts = []
            for call in (lambda: run_module.run(project_dir=project, run_name="old", quiet=True),
                         lambda: mesh_menu.build_run_mesh(project, "old", "tet", 10.0),
                         lambda: run_record.target_run_dir(project, "old")):
                with self.assertRaises(PipelineError) as ctx:
                    call()
                texts.append(str(ctx.exception))
            self.assertEqual(texts, [expected] * 3)
            self.assertIn("old folder layout", expected)
            result = copy_run.copy_run_files(project, "old", "copy", keep_mesh=False)
            self.assertFalse(result.ok)
            self.assertEqual(result.reason, expected)

    def test_the_run_screen_prints_it_and_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, old = _old_layout_run(Path(tmp))
            with mock.patch.object(cli, "PROJECTS_DIR", project.parent), typed() as (_, out):
                cli.run_menu("proj", "old")
            self.assertIn(self._message(old), out.getvalue())

    def test_the_message_is_defined_once(self):
        source = Path(run_layout.__file__).read_text()
        self.assertEqual(source.count("old folder layout"), 1)
        for name in ("cli.py", "run.py", "view.py"):
            self.assertNotIn("old folder layout", (Path(run_layout.__file__).parent.parent / name).read_text())


class ConfigLoaderTests(unittest.TestCase):
    def test_no_pycache_and_the_flag_is_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "run_config.py"
            config.write_text("MATERIAL = 'x'\n")
            for previous in (False, True):
                sys.dont_write_bytecode = previous
                try:
                    module = load_config_module(config, "_t_loader")
                    self.assertEqual(module.MATERIAL, "x")
                    self.assertEqual(sys.dont_write_bytecode, previous)
                finally:
                    sys.dont_write_bytecode = False
            self.assertFalse((Path(tmp) / "__pycache__").exists())

    def test_the_flag_is_restored_when_the_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "run_config.py"
            config.write_text("raise RuntimeError('boom')\n")
            sys.dont_write_bytecode = False
            with self.assertRaises(RuntimeError):
                load_config_module(config, "_t_loader2")
            self.assertFalse(sys.dont_write_bytecode)

    def test_a_missing_file_is_a_pipeline_error(self):
        with self.assertRaises(PipelineError):
            load_config_module(Path("/nonexistent/run_config.py"), "_t")


if __name__ == "__main__":
    unittest.main()
