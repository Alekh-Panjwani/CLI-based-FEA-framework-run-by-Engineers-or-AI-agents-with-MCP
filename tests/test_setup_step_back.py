"""
Stepping back with /b through the guided setup and edit-run questions.

setup_run() is driven for real against a temporary project (no STEP file, so
no Gmsh is started). The checks that matter:

  * a setup that steps back across a sub-question and across a tag boundary
    and then finishes writes, byte for byte, the same run_config.py as an
    uninterrupted setup with the same final answers;
  * a setup cancelled at any depth ("/q", or "/b" at the first question)
    leaves nothing on disk.

Run with:
    python -m unittest tests.test_setup_step_back -v
"""

import tempfile
import unittest
from pathlib import Path

from core import prompts, run_layout
from core.logging_setup import PipelineError
from tagging import setup_run
from tests._scripted import typed
from tests import _project_builder as builder
from tests.test_edit_run_validation import BASE_CONFIG, VALIDATION_TEXT

# A new run is asked its name first, then the analysis type (Enter = static, G5.1.3.a), then where
# its tags come from (Enter = replicate the previous run's tags). Then FIXED_END role, then LOAD_FACE: role,
# axis, force, through, offset axis, offset distance; then the gravity question (1 = no);
# then material (ss304 is number 6), symmetry, large deflection, "Write this configuration?".
# This run has an OFFSET force, so the strain question (D2) is not asked: see
# tests/test_strain_question.py for the runs that are asked it.
PRELUDE = ["my_run", "", ""]
STRAIGHT = PRELUDE + ["1", "3", "2", "-300", "2", "1", "5", "1", "6", "1", "1", "1"]

# The same final answers, reached with detours: a wrong answer corrected by
# stepping back across a sub-question, and a step back across the boundary
# between the two tags (from LOAD_FACE's first question into FIXED_END's).
STEPPED = PRELUDE + [
    "1",                # FIXED_END role: fixed
    "/b",               # LOAD_FACE role -> back across the tag boundary
    "",                 # FIXED_END role again; Enter keeps the earlier answer
    "3",                # LOAD_FACE role: force
    "1", "-100", "2",   # wrong axis, wrong force, offset chosen
    "3",                # wrong offset axis
    "/b",               # offset distance -> back to offset axis
    "/b",               # offset axis -> back to through-centroid-or-offset
    "/b",               # -> back to force value
    "/b",               # -> back to force axis
    "2", "-300",        # corrected axis and force
    "",                 # through: Enter keeps the earlier answer (offset)
    "1", "5",           # offset axis x, distance 5
    "1",                # gravity: no
    "6", "1", "1",      # material, symmetry, large deflection
    "/b", "/b",         # large deflection -> symmetry -> material
    "6", "1", "1",      # material again (ss304 shown as default), symmetry, nlgeom
    "/b",               # confirmation -> back to the large-deflection question
    "1",                # large deflection: no (the earlier answer)
    "1",                # write it
]


class SetupFixture(unittest.TestCase):
    def make_project(self):
        """A project with one earlier, tagged run ("prev"): the source a new run replicates
        its tags from. No STEP file, so no reference window is ever opened."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.bare_project(Path(tmp.name), "proj")
        builder.write_run(project, "prev")
        self._before = self.tree(project)
        return project

    @staticmethod
    def tree(project):
        return sorted(str(p.relative_to(project)) for p in Path(project).rglob("*"))

    def assert_nothing_written(self, project):
        self.assertEqual(self.tree(project), self._before, "something was written or left behind")
        self.assertEqual(list(project.rglob("setup.log")), [])


class NewSetupStepBackTests(SetupFixture):
    def run_setup(self, answers):
        project = self.make_project()
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(project)
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def test_the_large_deflection_question_names_geometric_nonlinearity(self):
        yes = PRELUDE + ["1", "3", "2", "-300", "1", "1", "6", "1", "2", "1", "1"]
        path, text = self.run_setup(yes)
        self.assertIn("2. Yes - Geometric Nonlinearity - the part bends or rotates enough "
                      "that its shape changes noticeably", text)
        self.assertIn("1. No - small deflections only (the standard analysis)", text)
        # only the shown text changed: the answer is stored as before
        self.assertIn('ANALYSIS = {"nlgeom": True, "max_increments": 100}', path.read_text())

    def test_stepping_back_writes_the_identical_file(self):
        straight_path, _ = self.run_setup(STRAIGHT)
        stepped_path, text = self.run_setup(STEPPED)
        self.assertEqual(stepped_path.read_bytes(), straight_path.read_bytes())
        self.assertEqual(stepped_path.parent.name, "my_run")
        self.assertIn("-300", stepped_path.read_text())

    def test_the_earlier_answer_is_the_default_after_stepping_back(self):
        project = self.make_project()
        with typed(*STEPPED) as (scripted, _):
            setup_run.setup_run(project)
        # The prompt after the first "/b" is FIXED_END's role question again,
        # with its earlier answer (1, "Fully fixed") as the default. The prompts of
        # PRELUDE (the run name, the analysis type, where the tags come from) come before it.
        first = len(PRELUDE)
        self.assertEqual(scripted.prompts[first], "  > [5] ")   # first time: no earlier answer
        self.assertEqual(scripted.prompts[first + 2], "  > [1] ")
        # Stepping back from the first offset question: the wrong axis typed
        # earlier (3) is the default shown.
        offset_axis_prompts = [p for p in scripted.prompts if p == "  > [3] "]
        self.assertTrue(offset_axis_prompts)

    def test_hint_is_shown_on_every_question(self):
        _, text = self.run_setup(STRAIGHT)
        self.assertGreaterEqual(text.count("/b back      /q quit"), len(STRAIGHT))

    def test_slash_b_at_the_first_question_cancels(self):
        project = self.make_project()
        with typed("/b"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    def test_slash_q_at_any_depth_cancels_and_leaves_nothing(self):
        for depth in range(len(STRAIGHT)):
            project = self.make_project()
            with typed(*STRAIGHT[:depth], "/q"), self.assertRaises(prompts.ChainCancelled):
                setup_run.setup_run(project)
            self.assert_nothing_written(project)

    def test_slash_q_after_a_big_offset_leaves_no_setup_log(self):
        project = self.make_project()
        answers = PRELUDE + ["1", "3", "2", "-300", "2", "1", "5000", "/q"]
        with typed(*answers), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    def test_the_offset_note_is_logged_once_the_run_is_written(self):
        project = self.make_project()
        answers = ["big", "", ""] + ["1", "3", "2", "-300", "2", "1", "5000", "1", "6", "1", "1", "1"]
        with typed(*answers):
            setup_run.setup_run(project)
        self.assertIn("NOTE:", run_layout.setup_log_file(run_layout.run_root(project, "big")).read_text())

    def test_hard_abort_by_end_of_input_still_writes_nothing(self):
        project = self.make_project()
        with typed(*STRAIGHT[:5]), self.assertRaises(PipelineError):
            setup_run.setup_run(project)
        self.assert_nothing_written(project)

    def test_a_role_changed_by_stepping_back_leaks_no_stale_answer(self):
        project = self.make_project()
        # LOAD_FACE: force with an offset, then step back and make it fixed.
        answers = ["x", "", ""] + ["1", "3", "2", "-300", "2", "1", "5",
                   "/b", "/b", "/b", "/b", "/b", "/b",      # back to LOAD_FACE role
                   "1",                                       # fixed instead
                   "1", "6", "1", "1", "1"]
        with typed(*answers):
            try:
                setup_run.setup_run(project)
            except PipelineError as exc:
                # No load remains, so setup refuses - and writes nothing.
                self.assertIn("No loads were set", str(exc))
                self.assertIn("defines no loads and no prescribed displacement", str(exc))
        self.assert_nothing_written(project)


class CancelledSetupIsNotAnErrorTests(SetupFixture):
    """The menu starts setup as a child process and then simply redraws the
    project menu; a cancelled setup must be a normal exit (code 0)."""

    def run_child(self, project, typed_text):
        import subprocess
        import sys
        return subprocess.run(
            [sys.executable, "-m", "tagging.setup_run", str(project)],
            input=typed_text, capture_output=True, text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )

    def test_slash_q_and_slash_b_exit_with_code_zero_and_write_nothing(self):
        for typed_text in ("/q\n", "/b\n", "1\n/q\n"):
            project = self.make_project()
            result = self.run_child(project, typed_text)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Cancelled", result.stdout)
            self.assert_nothing_written(project)


class EditStepBackTests(SetupFixture):
    def make_edit_project(self):
        project = self.make_project()
        run_dir = run_layout.run_root(project, "r1")
        run_dir.mkdir(parents=True)
        builder.install_tags(run_dir)
        run_layout.config_file(run_dir).write_text(
            BASE_CONFIG + "\n" + VALIDATION_TEXT + "\n", encoding="utf-8")
        return project, run_layout.config_file(run_dir)

    # FIXED_END role, LOAD_FACE role, axis, force, through, gravity (yes/no), material,
    # symmetry, large deflection, "Overwrite it?" (2 = yes), write (1). (BASE_CONFIG has an offset
    # force, so the strain question of D2 is not asked here.)
    PLAIN = ["", "", "", "", "", "", "", "", "", "2", ""]
    # the "/b" at the material question steps back across the gravity question (not over it)
    DETOUR = ["", "/b", "", "", "/b", "", "", "", "/b", "", "", "", "/b", "", "", "", "", "2", "/b", "2", ""]

    def edit(self, answers):
        project, config = self.make_edit_project()
        with typed(*answers) as (scripted, out):
            setup_run.setup_run(project, "r1", edit=True)
        self.assertEqual(scripted.remaining, [])
        return config.read_bytes(), out.getvalue()

    def test_edit_with_step_back_equals_edit_without(self):
        plain, _ = self.edit(self.PLAIN)
        detour, text = self.edit(self.DETOUR)
        self.assertEqual(detour, plain)
        self.assertIn(VALIDATION_TEXT, detour.decode())
        self.assertIn("VALIDATION block kept unchanged", text)

    def test_cancelled_edit_leaves_the_run_untouched(self):
        for depth in range(len(self.PLAIN)):
            project, config = self.make_edit_project()
            before = config.read_bytes()
            with typed(*self.PLAIN[:depth], "/q"), self.assertRaises(prompts.ChainCancelled):
                setup_run.setup_run(project, "r1", edit=True)
            self.assertEqual(config.read_bytes(), before)
            self.assertEqual(list(project.rglob("setup.log")), [])

    def test_slash_b_at_the_first_edit_question_cancels(self):
        project, config = self.make_edit_project()
        before = config.read_bytes()
        with typed("/b"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project, "r1", edit=True)
        self.assertEqual(config.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
