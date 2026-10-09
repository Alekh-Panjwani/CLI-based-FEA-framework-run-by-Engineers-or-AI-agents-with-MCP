"""A command that reads or acts on an existing run never creates a run folder or study folder for a
reference that does not exist: it refuses first, with the one message of run_layout.require_existing_run.
Only the creators (setup, convergence) create folders.

Run with:
    python -m unittest tests.test_missing_runs -v
"""

import contextlib
import re
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
import view
from core import run_layout
from core.logging_setup import PipelineError
from tagging import copy_run, run_record, setup_run
from tests import _project_builder as builder
from tests.test_convergence_exit_code import BASE_RUN, _study
from tools import check_solver_determinism, convergence, mesh_cli, mesh_menu


def _tree(project: Path):
    return sorted(str(p.relative_to(project)) for p in project.rglob("*"))


class MissingRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name), "proj", previous_run=BASE_RUN)
        with contextlib.redirect_stdout(io.StringIO()):
            _study(self.project, [5.0, 4.0], {})
        self.before = _tree(self.project)

    def refused(self, call, *needles):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(PipelineError) as ctx:
            call()
        for needle in needles:
            self.assertIn(needle, str(ctx.exception))
        self.assertEqual(_tree(self.project), self.before, "a folder or file was created")

    COMMANDS = {
        "fea run": lambda p, ref: run_module.run(p, ref, export_vtu=False, quiet=True),
        "fea mesh": lambda p, ref: mesh_cli.run([str(p), ref, "--size", "10"]),
        "mesh build": lambda p, ref: mesh_menu.build_run_mesh(p, ref, "tet", 10.0),
        "view results": lambda p, ref: view.main([str(p), ref, "--results", "--no-open"]),
        "view report": lambda p, ref: view.main([str(p), ref, "--report", "--no-open"]),
        "view mesh": lambda p, ref: view.main([str(p), ref, "--mesh"]),
        "determinism": lambda p, ref: check_solver_determinism.main([str(p), ref, "--sweep"]),
        "convergence": lambda p, ref: convergence.run_convergence_study(p, ref, [5.0]),
        "edit setup": lambda p, ref: setup_run.setup_run(p, ref, edit=True),
        "untag": lambda p, ref: run_record.target_run_dir(p, ref),
    }

    def test_a_missing_run_is_refused_before_anything_is_created(self):
        for name, command in self.COMMANDS.items():
            with self.subTest(name):
                self.refused(lambda: command(self.project, "nosuch"),
                             "'nosuch' does not exist as a complete run", f"Runs of proj: {BASE_RUN}")

    def test_a_missing_study_size_names_the_size_and_lists_the_existing_ones(self):
        ref = f"{BASE_RUN}/3mm"
        for name, command in self.COMMANDS.items():
            if name in ("convergence", "edit setup", "untag"):
                continue                      # these take a base run, not a child reference
            with self.subTest(name):
                self.refused(lambda: command(self.project, ref), "'3mm'",
                             f"Sizes of {BASE_RUN}: {BASE_RUN}/4mm, {BASE_RUN}/5mm")

    def test_a_missing_child_of_a_run_without_a_study(self):
        other = builder.write_run(self.project, "other")
        self.before = _tree(self.project)
        self.refused(lambda: run_module.run(self.project, "other/3mm", quiet=True), "has no convergence study")

    def test_the_menu_functions_that_read_a_run_create_nothing(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent), contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(cli.show_run_summary("proj", "nosuch"))
            self.assertIsNone(cli.open_saved_report("proj", "nosuch", opener=lambda *_: None))
            self.assertEqual(cli.untag("proj", ["X"], run="nosuch"), 1)
        self.assertEqual(_tree(self.project), self.before)

    def test_copy_of_a_missing_run_creates_nothing(self):
        result = copy_run.copy_run_files(self.project, "nosuch", "copy", keep_mesh=False)
        self.assertFalse(result.ok)
        self.assertEqual(_tree(self.project), self.before)

    def test_existing_runs_and_sizes_are_accepted(self):
        self.assertEqual(run_layout.require_existing_run(self.project, BASE_RUN),
                         run_layout.run_root(self.project, BASE_RUN))
        self.assertEqual(run_layout.require_existing_run(self.project, f"{BASE_RUN}/5mm"),
                         run_layout.run_root(self.project, f"{BASE_RUN}/5mm"))
        self.assertEqual(run_layout.study_sizes(run_layout.run_root(self.project, BASE_RUN)), ["4mm", "5mm"])


if __name__ == "__main__":
    unittest.main()


class OldLayoutOnTheProjectScreenTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name), "proj", previous_run="new")
        builder.write_run(self.project, "old")
        old = run_layout.run_root(self.project, "old")
        # an old-layout run: the files at the run root, the tags in a folder called "tagging"
        (old / "mesh.msh").write_text("x")
        (old / "tagging").mkdir()
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.project.parent)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_old_layout_run_shows_the_hint_instead_of_not_built(self):
        line = cli._run_line("proj", "old")
        self.assertIn(run_layout.OLD_LAYOUT_LABEL, line)
        self.assertNotIn("NOT BUILT", line)
        self.assertNotIn("meshed", line)

    def test_a_current_run_keeps_its_status(self):
        self.assertNotIn(run_layout.OLD_LAYOUT_LABEL, cli._run_line("proj", "new"))

    def test_the_screen_prints_the_hint_beside_the_old_run_only(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, mock.patch("builtins.input", side_effect=["/b"]):
            cli.project_menu("proj")
        text = out.getvalue()
        self.assertEqual(text.count(run_layout.OLD_LAYOUT_LABEL), 1)
        self.assertRegex(text, r"old +" + re.escape(run_layout.OLD_LAYOUT_LABEL))
