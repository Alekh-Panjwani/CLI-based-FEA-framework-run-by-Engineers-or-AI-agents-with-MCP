"""The run screen's one "Edit setup" entry and the screen it opens.

The run screen shows SETUP (one entry), MESH, SOLVE, RESULTS, CHECKS AND STUDIES, numbered
continuously. "Edit setup" opens a screen with the five entries the run screen used to list
(tag by clicking, tag from a coordinate table, check tagged faces, remove a tag, edit this run's
values) under their old wording. "/b" there returns to the run screen; after an action the
screen shown again is the one the action was started from (the Edit setup screen), not the run
screen. The edit block is unchanged: on a solved run the entries stay and refuse with the old
message.

Run with:
    python -m unittest tests.test_setup_submenu -v
"""

import io
import re
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest import mock

import cli
from core import prompts, run_layout
from tests._scripted import typed
from tests.test_menu_workflow import RUN_ORDER, SETUP_ORDER, _Screens

SETUP_LABELS = {
    "tag": "Tag faces and edges  -  click them in Gmsh",
    "taglist": "Tag from a coordinate table instead",
    "tags": "Check tagged faces - confirm the BCs are right",
    "untag": "Remove a tag",
    "edit_run": "Edit this run's values",
    "presolve_check": ("Pre-solve check of this run's values  -  "
                       "does NOT check mesh, tags, element types or solver"),
}
RUN_SCREEN_STATUS = "proj / run1  -  mesh state:"
SETUP_SCREEN_STATUS = "proj / run1  -  edit setup"


class _Drive(_Screens):
    def drive(self, *answers, run="run1", patch_execute=True):
        """Run the run screen with typed answers; returns (printed text, recorded calls)."""
        calls = []
        with ExitStack() as stack:
            if patch_execute:
                stack.enter_context(mock.patch.object(
                    cli, "execute", side_effect=lambda s, a: calls.append(("execute", s, a)) or 0))
                stack.enter_context(mock.patch.object(
                    cli, "execute_module",
                    side_effect=lambda m, a: calls.append(("execute_module", m, a)) or 0))
            out = stack.enter_context(typed(*answers))[1]
            cli.run_menu("proj", run)
        return out.getvalue(), calls


class RunScreenTests(_Drive):
    def test_the_run_screen_has_one_setup_entry_first_and_numbers_continue(self):
        text, _ = self.drive("/b")
        lines = text.splitlines()
        headings = [line.strip() for line in lines if line.strip() in
                    ("SETUP", "MESH", "SOLVE", "RESULTS", "CHECKS AND STUDIES")]
        self.assertEqual(headings, ["SETUP", "MESH", "SOLVE", "RESULTS", "CHECKS AND STUDIES"])
        entries = [m.groups() for line in lines if (m := re.match(r"\s+(\d+)\. (.*)", line))]
        self.assertEqual([int(n) for n, _ in entries], list(range(1, len(RUN_ORDER) + 1)))
        self.assertEqual(entries[0], ("1", "Edit setup  -  tags and values of this run"))
        self.assertEqual(entries[1][1], "Mesh (Create/Edit)")
        self.assertEqual(entries[2][1], "View the mesh")
        self.assertEqual(entries[3][1], "Run an analysis")
        # SETUP is the only group with one entry and directly followed by MESH
        setup_at = lines.index("  SETUP")
        self.assertEqual(lines[setup_at + 1].strip(), "1. Edit setup  -  tags and values of this run")
        self.assertEqual(lines[setup_at + 2], "")
        self.assertEqual(lines[setup_at + 3].strip(), "MESH")

    def test_none_of_the_five_entries_is_on_the_run_screen_any_more(self):
        text, _ = self.drive("/b")
        for label in SETUP_LABELS.values():
            self.assertNotIn(label, text)

    def test_the_results_and_checks_entries_are_what_they_were(self):
        _, options, headings, _ = self.screen(cli.run_menu, "proj", "run1")
        labels = dict(options)
        self.assertEqual(labels["summary"], "Run Summary  -  what a run did and found")
        self.assertEqual(labels["results"], "View results")
        self.assertEqual(labels["report"], "Generate report")
        self.assertEqual(labels["open_report"], "Open a saved report")
        self.assertEqual(labels["paraview"], "Open results in ParaView")
        self.assertEqual(labels["converge"], "Check mesh convergence  -  is the mesh fine enough?")
        self.assertEqual(labels["check"], "Check solver determinism")
        self.assertEqual(headings["summary"], "RESULTS")
        self.assertEqual(headings["converge"], "CHECKS AND STUDIES")


class SetupScreenTests(_Drive):
    def test_it_holds_exactly_the_five_entries_in_their_old_wording(self):
        _, options, headings, text = self.screen(cli.setup_menu, "proj", "run1")
        self.assertEqual([key for key, _ in options], SETUP_ORDER)
        self.assertEqual(dict(options), SETUP_LABELS)
        self.assertIsNone(headings)
        self.assertIn(SETUP_SCREEN_STATUS, text)

    def test_a_slash_b_returns_to_the_run_screen(self):
        text, calls = self.drive("1", "/b", "/b")
        self.assertEqual(text.count(SETUP_SCREEN_STATUS), 1)
        self.assertEqual(text.count(RUN_SCREEN_STATUS), 2)       # before and after the submenu
        self.assertEqual(calls, [])

    def test_the_hint_lines_are_the_usual_ones(self):
        text, _ = self.drive("1", "/b", "/b")
        self.assertNotIn("/g", text)
        self.assertEqual(text.count("/b back      /q quit"), 3)

    def test_after_an_action_the_screen_shown_is_the_setup_screen_not_the_run_screen(self):
        # Edit setup, "Tag from a coordinate table", then back, back
        text, calls = self.drive("1", "2", "/b", "/b")
        self.assertEqual(calls, [("execute_module", "tagging.pick",
                                  ["projects/proj", "--run", "run1"])])
        self.assertEqual(text.count(SETUP_SCREEN_STATUS), 2)     # shown again after the action
        self.assertEqual(text.count(RUN_SCREEN_STATUS), 2)       # not again until "/b"
        after_action = text.index("Listing every face and edge")
        again = text.index(SETUP_SCREEN_STATUS, after_action)
        self.assertNotIn(RUN_SCREEN_STATUS, text[after_action:again])

    def test_each_entry_returns_to_the_setup_screen(self):
        for number, key in enumerate(SETUP_ORDER, start=1):
            with self.subTest(key=key):
                text, calls = self.drive("1", str(number), "/b", "/b")
                self.assertEqual(text.count(SETUP_SCREEN_STATUS), 2)
                self.assertEqual(text.count(RUN_SCREEN_STATUS), 2)

    def test_a_cancel_inside_an_action_returns_to_the_setup_screen(self):
        with mock.patch.object(cli, "untag_menu", side_effect=prompts.ChainCancelled):
            text, _ = self.drive("1", "4", "/b", "/b", patch_execute=False)
        self.assertIn("Cancelled - nothing was changed.", text)
        self.assertEqual(text.count(SETUP_SCREEN_STATUS), 2)
        self.assertEqual(text.count(RUN_SCREEN_STATUS), 2)

    def test_slash_q_leaves_the_program_like_every_menu(self):
        with self.assertRaises(SystemExit) as stopped:
            self.drive("1", "/q")
        self.assertEqual(stopped.exception.code, 0)

    def test_the_screen_closes_when_the_run_is_gone(self):
        run_layout.config_file(run_layout.run_root(self.proj.project_dir, "run1")).unlink()
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(cli, "choose") as chooser:
            cli.setup_menu("proj", "run1")
        chooser.assert_not_called()


class EditBlockTests(unittest.TestCase):
    def test_on_a_solved_run_the_entries_stay_and_the_removal_refuses_on_the_setup_screen(self):
        import tempfile
        from pathlib import Path

        from tests import _project_builder as builder
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp), "proj", previous_run="run1")
            run_dir = run_layout.run_root(project, "run1")
            run_layout.results_dir(run_dir).mkdir(exist_ok=True)
            run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(run_dir), "proj_run1")).write_text("frd")
            before = run_layout.manifest_file(run_dir).read_bytes()
            # Edit setup, "Remove a tag" (refused), then back, back
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                    typed("1", "4", "/b", "/b") as (_, out):
                cli.run_menu("proj", "run1")
            text = out.getvalue()
            self.assertEqual(
                text.count("This run has results. Create a new run to change its tags."), 1)
            self.assertEqual(text.count(SETUP_SCREEN_STATUS), 2)     # and the screen is shown again
            for label in SETUP_LABELS.values():
                self.assertEqual(text.count(label), 2, label)        # every entry visible both times
            self.assertEqual(run_layout.manifest_file(run_dir).read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
