"""
D3 (L2.2 follow-up): small wording and loud-refusal fixes. No change to any result.

  * run.py: the "equilibrium check failed" reason of an untrusted result names the right cause for a
    prescribed-displacement run (it has no applied load). Chosen by the same text test the banner uses
    (equilibrium.is_displacement_report). Stored in rec["untrusted"], printed in the "EXIT CODE 2" line
    and in run_summary.txt ("Not trusted :"); tested for BOTH run types. Exit codes unchanged.
  * the guided "no loads and no prescribed displacement" refusal ends with "Nothing was written."; the
    shared NO_LOADS_TEXT constant is NOT changed (it is raised at run time too and asserted verbatim).
  * closed stdin inside the Copy-a-run name question ends the action with a message, no traceback.

Run with:
    python -m unittest tests.test_followup_wording -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import equilibrium
from solving.gravity_options import NO_LOADS_TEXT
from tagging import setup_run
from tests import _project_builder as beam
from tests import equilibrium_cases as ec
from tests._scripted import typed
from tests.test_displacement_equilibrium import ANALYTIC, check, parsed_for
from tests.test_exit_codes import GENTLE
from tests.test_setup_step_back import PRELUDE, SetupFixture
from tools import mesh_menu

OLD_WORDS = "the equilibrium check failed (the applied load is not reacted at the constraints)"
DISPLACEMENT_WORDS = "the equilibrium check failed (the reactions at the held DOFs do not add up to zero)"


class TextTestTests(unittest.TestCase):
    def test_the_text_test_tells_the_two_run_types_apart(self):
        displacement = check(parsed_for(fixed_total=-0.9 * ANALYTIC))
        plain = equilibrium.check_equilibrium(
            ec.parsed_with_forces(ec.spread((0.0, 5.0, 0.0))), ec.NODE_SETS, ec.CONSTRAINTS,
            [ec.force_load((0.0, -10.0, 0.0))], ec.TAGS)
        self.assertTrue(equilibrium.is_displacement_report(displacement))
        self.assertFalse(equilibrium.is_displacement_report(plain))
        # the banner still follows the same test (unchanged wording)
        self.assertIn("prescribed displacement run", equilibrium.equilibrium_banner(displacement))
        self.assertIn("The applied load is not being fully reacted", equilibrium.equilibrium_banner(plain))


class UntrustedReasonTests(unittest.TestCase):
    """A real run.py run on a coarse beam with the equilibrium report forced to a failing text of each
    type, so only the words differ."""

    def _run(self, report, constraints=None, loads=None):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", constraints=constraints, loads=loads or GENTLE)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            out = io.StringIO()
            with redirect_stdout(out), \
                    mock.patch("postprocessing.equilibrium.check_equilibrium", return_value=report):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            summary = run_layout.summary_file(run_layout.run_root(project, "r1")).read_text(encoding="utf-8")
            return code, out.getvalue(), summary

    def test_a_displacement_run_names_the_right_cause_in_the_exit_line_and_the_summary(self):
        code, out, summary = self._run(check(parsed_for(fixed_total=-0.9 * ANALYTIC)))
        self.assertEqual(code, 2)
        self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {DISPLACEMENT_WORDS}", out)
        self.assertIn(f"Not trusted : {DISPLACEMENT_WORDS}", summary)
        self.assertNotIn("applied load is not reacted", out + summary)

    def test_a_plain_run_keeps_the_old_words_exactly(self):
        failing = equilibrium.check_equilibrium(
            ec.parsed_with_forces(ec.spread((0.0, 5.0, 0.0))), ec.NODE_SETS, ec.CONSTRAINTS,
            [ec.force_load((0.0, -10.0, 0.0))], ec.TAGS)
        code, out, summary = self._run(failing)
        self.assertEqual(code, 2)
        self.assertIn(f"EXIT CODE 2 - RESULT NOT TRUSTED: {OLD_WORDS}", out)
        self.assertIn(f"Not trusted : {OLD_WORDS}", summary)
        self.assertNotIn("add up to zero", summary.split("Not trusted")[1].split("\n")[0])

    def test_a_passing_run_has_no_untrusted_line_and_exit_code_zero(self):
        code, out, summary = self._run(check(parsed_for(noise=0.003)))
        self.assertEqual(code, 0)
        self.assertNotIn("Not trusted", summary)
        self.assertNotIn("EXIT CODE 2", out)


class NothingWasWrittenTests(SetupFixture):
    ROLES = ["1"]                    # FIXED_END: fully fixed
    NO_LOAD = ["5"]                  # LOAD_FACE: "Nothing"

    def refused(self):
        project = self.make_project()
        with typed(*(PRELUDE + self.ROLES + self.NO_LOAD + ["1"])), self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        self.assert_nothing_written(project)
        return str(raised.exception)

    def test_the_guided_refusal_ends_with_nothing_was_written_and_keeps_its_old_substrings(self):
        message = self.refused()
        self.assertTrue(message.endswith("Nothing was written."), message)
        self.assertIn(NO_LOADS_TEXT, message)
        self.assertIn("No loads were set", message)

    def test_the_shared_constant_is_unchanged(self):
        self.assertEqual(NO_LOADS_TEXT, "The run configuration defines no loads and no prescribed displacement.")
        self.assertNotIn("Nothing was written", NO_LOADS_TEXT)


class ClosedStdinCopyRunTests(SetupFixture):
    def test_closed_stdin_at_the_name_question_prints_a_message_and_writes_nothing(self):
        project = self.make_project()
        before = self.tree(project)
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent), \
                mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None):
            with typed() as (_, out):            # no answers at all: input() raises EOFError at once
                cli.copy_run_menu(project.name)
        self.assertIn("Cancelled. Nothing was written.", out.getvalue())
        self.assertEqual(self.tree(project), before)

    def test_closed_stdin_through_the_real_input_function_is_no_traceback(self):
        project = self.make_project()
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent), \
                mock.patch("builtins.input", side_effect=EOFError):
            out = io.StringIO()
            with redirect_stdout(out):
                cli.copy_run_menu(project.name)            # must return, not raise
        self.assertIn("Cancelled. Nothing was written.", out.getvalue())

    def test_the_new_class_is_still_a_pipeline_error_so_other_handlers_are_unchanged(self):
        self.assertTrue(issubclass(setup_run.InputClosed, PipelineError))
        with mock.patch("builtins.input", side_effect=EOFError), redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                setup_run._input("x")
        self.assertIsInstance(raised.exception, setup_run.InputClosed)
        self.assertEqual(str(raised.exception), "Cancelled. Nothing was written.")

    def test_a_copy_that_gets_its_answers_still_works(self):
        # allowed twin: the menu is only changed for closed input
        project = self.make_project()
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent), \
                mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None):
            with typed("my_copy", "5", "1"):
                cli.copy_run_menu(project.name)
        self.assertTrue(run_layout.config_file(run_layout.run_root(project, "my_copy")).is_file())


if __name__ == "__main__":
    unittest.main()
