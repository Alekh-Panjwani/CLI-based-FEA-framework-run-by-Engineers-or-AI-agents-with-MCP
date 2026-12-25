"""The workflow-ordered, run-oriented menu (step 4 of the per-run tags work).

Main menu = Project; project screen = Run (the runs, "Set up a new run") and Others (project
level things); run screen = Setup, Mesh, Solve, Results, Checks and studies. No Export group:
Export is not built. Setup is ONE entry, "Edit setup", which opens a screen with the tag, tag from
a coordinate table, check tags, remove a tag and edit values entries; they act on that run, the
project level has none. The capability map below lists every capability the menu offered before
step 4 and where it lives now; a test walks the three screens and calls each entry.

Run with:
    python -m unittest tests.test_menu_workflow -v
"""

import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import prompts, run_layout
from meshing import mesh_run_state
from tests._scripted import typed
from tests.test_menu_unreadable_config import _two_run_project

# The capabilities of the old project menu (Phase A, A2), and where each one is now:
# capability -> (screen, key).  "main" capabilities (pick a project, create one) are the main menu.
# Screens: "project", "run" and "setup" (the Edit setup screen opened by the run screen's one Setup
# entry).
CAPABILITIES = {
    "View geometry": ("project", "geometry"),
    "Set up a new run": ("project", "setup"),
    "Copy a run": ("project", "copy_run"),
    "Delete a run": ("project", "delete_run"),
    "Rename project": ("project", "rename_project"),
    "Delete a project": ("project", "delete_project"),
    "Tag by clicking": ("setup", "tag"),
    "Tag from a coordinate table": ("setup", "taglist"),
    "Check tagged faces": ("setup", "tags"),
    "Remove a tag": ("setup", "untag"),
    "Edit this run's values": ("setup", "edit_run"),
    "Pre-solve check of this run's values": ("setup", "presolve_check"),
    "Mesh": ("run", "mesh_state"),
    "View the mesh": ("run", "mesh"),
    "Run an analysis": ("run", "run"),
    "Run in the background": ("run", "run_background"),
    "Run Summary": ("run", "summary"),
    "View results": ("run", "results"),
    "Generate report": ("run", "report"),
    "Open a saved report": ("run", "open_report"),
    "Open results in ParaView": ("run", "paraview"),
    "Reaction at a tagged face": ("run", "reaction"),
    "Check mesh convergence": ("run", "converge"),
    "Check solver determinism": ("run", "check"),
    "Rename run": ("run", "rename_run"),
}
PROJECT_ORDER = ["run:run1", "run:run2", "setup", "geometry", "copy_run", "delete_run",
                 "rename_project", "delete_project"]
SETUP_ORDER = ["tag", "taglist", "tags", "untag", "edit_run", "presolve_check"]
RUN_ORDER = ["edit_setup", "mesh_state", "mesh", "run", "run_background",
             "summary", "results", "report", "open_report", "paraview", "reaction", "converge", "check",
             "rename_run"]


def full_project(root: Path):
    """run1: tagged, meshed (current), solved, with a summary and a saved report; run2: tagged,
    meshed. The project has a STEP file."""
    proj = _two_run_project(root)
    run1 = run_layout.run_root(proj.project_dir, "run1")
    run_layout.results_dir(run1).mkdir(exist_ok=True)
    run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(run1), "proj_run1")).write_text("frd")
    run_layout.ensure_parent(run_layout.summary_file(run1)).write_text("summary\n")
    run_layout.ensure_parent(run_layout.report_file(run1, "run1")).write_text("<html></html>")
    return proj


class _Screens(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.proj = full_project(Path(tmp.name))
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.proj.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def screen(self, function, *args):
        """Draw a screen once: (prompt, options, headings, printed text)."""
        seen = []

        def fake_choose(prompt, options, **kwargs):
            seen.append((prompt, list(options), kwargs.get("headings")))
            return None

        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(cli, "choose", side_effect=fake_choose):
            function(*args)
        return (*seen[0], out.getvalue())


class OrderAndHeadingsTests(_Screens):
    def test_the_project_screen_order_and_headings(self):
        prompt, options, headings, _ = self.screen(cli.project_menu, "proj")
        self.assertEqual([key for key, _ in options], PROJECT_ORDER)
        self.assertEqual(headings, {"run:run1": "RUN", "geometry": "OTHERS"})
        self.assertIn("which run?", prompt)

    def test_the_run_screen_order_and_headings(self):
        prompt, options, headings, text = self.screen(cli.run_menu, "proj", "run1")
        self.assertEqual([key for key, _ in options], RUN_ORDER)
        self.assertEqual(headings, {"edit_setup": "SETUP", "mesh_state": "MESH", "run": "SOLVE",
                                    "summary": "RESULTS", "converge": "CHECKS AND STUDIES",
                                    "rename_run": "OTHERS"})
        self.assertNotIn("EXPORT", "".join(headings.values()))
        self.assertIn("proj / run1  -  mesh state: BUILT (tet, 5 mm)", text)

    def test_the_printed_screens_show_headings_without_numbers(self):
        with typed("/q") as (_, out), self.assertRaises(SystemExit):
            cli.run_menu("proj", "run1")
        lines = out.getvalue().splitlines()
        order = [line.strip() for line in lines if line.strip() in
                 ("SETUP", "MESH", "SOLVE", "RESULTS", "CHECKS AND STUDIES", "OTHERS")]
        self.assertEqual(order, ["SETUP", "MESH", "SOLVE", "RESULTS", "CHECKS AND STUDIES", "OTHERS"])
        numbers = [int(m.group(1)) for line in lines if (m := re.match(r"\s+(\d+)\. ", line))]
        self.assertEqual(numbers, list(range(1, len(RUN_ORDER) + 1)))

    def test_a_group_with_no_entry_leaves_its_heading_out(self):
        # run2: no results, no summary, no report (and its mesh is built, so Solve stays)
        _, options, headings, _ = self.screen(cli.run_menu, "proj", "run2")
        self.assertEqual([key for key, _ in options],
                         ["edit_setup", "mesh_state", "mesh", "run", "run_background", "rename_run"])
        self.assertEqual(set(headings.values()), {"SETUP", "MESH", "SOLVE", "OTHERS"})

    def test_a_run_without_a_mesh_has_no_solve_group(self):
        run_layout.mesh_file(run_layout.run_root(self.proj.project_dir, "run2")).unlink()
        _, options, headings, _ = self.screen(cli.run_menu, "proj", "run2")
        self.assertNotIn("run", [key for key, _ in options])
        self.assertNotIn("mesh", [key for key, _ in options])
        self.assertNotIn("SOLVE", headings.values())

    def test_a_project_without_runs(self):
        for run in ("run1", "run2"):
            run_layout.config_file(run_layout.run_root(self.proj.project_dir, run)).unlink()
        _, options, headings, _ = self.screen(cli.project_menu, "proj")
        self.assertEqual([key for key, _ in options], ["setup", "geometry", "rename_project", "delete_project"])
        self.assertEqual(headings, {"setup": "RUN", "geometry": "OTHERS"})

    def test_a_project_without_a_step_file_offers_no_setup_and_no_geometry(self):
        (self.proj.project_dir / "geometry" / "part.step").unlink()
        _, options, _, _ = self.screen(cli.project_menu, "proj")
        self.assertEqual([key for key, _ in options],
                         ["run:run1", "run:run2", "copy_run", "delete_run", "rename_project",
                          "delete_project"])
        _, options, _, _ = self.screen(cli.setup_menu, "proj", "run1")
        self.assertNotIn("tag", [key for key, _ in options])
        self.assertNotIn("taglist", [key for key, _ in options])

    def test_the_run_line_carries_the_mesh_status_and_what_the_run_holds(self):
        _, options, _, _ = self.screen(cli.project_menu, "proj")
        lines = dict(options)
        self.assertEqual(lines["run:run1"],
                         "run1                     BUILT (tet, 5 mm)   (solved, summary, report)")
        self.assertEqual(lines["run:run2"], "run2                     BUILT (tet, 5 mm)")

    def test_a_run_without_tags_offers_to_tag_but_not_to_check_or_remove(self):
        import shutil
        shutil.rmtree(run_layout.setup_dir(run_layout.run_root(self.proj.project_dir, "run2")))
        _, options, _, _ = self.screen(cli.setup_menu, "proj", "run2")
        keys = [key for key, _ in options]
        self.assertIn("tag", keys)
        self.assertNotIn("tags", keys)
        self.assertNotIn("untag", keys)


class RemovedFromTheProjectLevelTests(_Screens):
    def test_the_project_screen_has_no_tag_untag_or_check_entry(self):
        _, options, _, _ = self.screen(cli.project_menu, "proj")
        labels = " | ".join(label for _, label in options)
        for word in ("Tag faces", "Tag from a coordinate", "Check tagged", "Remove a tag",
                     "Edit an existing", "Mesh (Create", "Run an analysis", "View the mesh"):
            self.assertNotIn(word, labels)
        self.assertEqual(sum("View geometry" in label for _, label in options), 1)

    def test_view_geometry_is_not_on_the_run_screen(self):
        _, options, _, _ = self.screen(cli.run_menu, "proj", "run1")
        self.assertFalse(any("View geometry" in label for _, label in options))

    def test_the_step_3_retargeting_is_gone_from_the_code(self):
        source = Path(cli.__file__).read_text(encoding="utf-8")
        for needle in ("_choose_tag_run", "Which run's tags?", "mesh_menu_project",
                       "TEMPORARY (step 3"):
            self.assertNotIn(needle, source)
        view = (Path(cli.__file__).parent / "view.py").read_text(encoding="utf-8")
        self.assertNotIn("TEMPORARY", view)

    def test_the_old_wording_changed_only_where_decided(self):
        _, options, _, _ = self.screen(cli.setup_menu, "proj", "run1")
        labels = dict(options)
        self.assertEqual(labels["edit_run"], "Edit this run's values")
        self.assertEqual(labels["tags"], "Check tagged faces - confirm the BCs are right")
        self.assertEqual(labels["tag"], "Tag faces and edges  -  click them in Gmsh")


class CapabilityMapTests(_Screens):
    """Every capability of the old menu is reachable at its new place, once, through a real
    handler; each entry is driven through the real menu function and its call is recorded."""

    HANDLERS = ("copy_run_menu", "delete_run_menu", "rename_project_menu", "delete_project_menu", "untag_menu", "setup_menu",
                "mesh_menu_run", "view_run_mesh", "show_run_summary", "view_results_menu",
                "generate_report_menu", "open_saved_report", "convergence_menu", "rename_run_menu",
                "start_background_run")      # patched in every drive: no job is ever started here

    def drive(self, function, args, key, *answers):
        """Choose `key` on the screen, then go back; returns the calls the entry made."""
        from contextlib import ExitStack
        calls = []
        choices = iter([key, None])
        with ExitStack() as stack:
            for name in self.HANDLERS:
                stack.enter_context(mock.patch.object(
                    cli, name, side_effect=lambda *a, _n=name, **k: calls.append((_n, a))))
            stack.enter_context(mock.patch.object(
                cli, "execute", side_effect=lambda s, a: calls.append(("execute", s, a)) or 0))
            stack.enter_context(mock.patch.object(
                cli, "execute_module",
                side_effect=lambda m, a: calls.append(("execute_module", m, a)) or 0))
            stack.enter_context(mock.patch.object(
                cli, "choose", side_effect=lambda *a, **k: next(choices)))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(typed(*answers))
            function(*args)
        return calls

    def test_every_handler_resolves(self):
        for name in self.HANDLERS + ("new_project", "untag", "pick_and_copy_step_file"):
            self.assertTrue(callable(getattr(cli, name)), name)

    def test_the_two_screens_hold_every_capability_once(self):
        _, project_options, _, _ = self.screen(cli.project_menu, "proj")
        _, run_options, _, _ = self.screen(cli.run_menu, "proj", "run1")
        _, setup_options, _, _ = self.screen(cli.setup_menu, "proj", "run1")
        # "run:<name>" (open a run) and "edit_setup" (open the Edit setup screen) are ways to a
        # screen, not capabilities
        found = ([("project", key) for key, _ in project_options if not key.startswith("run:")]
                 + [("setup", key) for key, _ in setup_options]
                 + [("run", key) for key, _ in run_options if key != "edit_setup"])
        self.assertEqual(sorted(found), sorted(CAPABILITIES.values()))
        self.assertEqual(len(found), len(set(found)))
        labels = [label for _, label in project_options + run_options + setup_options]
        self.assertEqual(len(labels), len(set(labels)))

    def test_each_project_screen_entry_calls_its_handler(self):
        expected = {
            "geometry": [("execute", "view.py", [cli.project_path("proj"), "--geometry"])],
            "setup": [("execute_module", "tagging.setup_run", [cli.project_path("proj")])],
            "copy_run": [("copy_run_menu", ("proj",))],
            "delete_run": [("delete_run_menu", ("proj",))],
            "rename_project": [("rename_project_menu", ("proj",))],
            "delete_project": [("delete_project_menu", ("proj",))],
        }
        for key, calls in expected.items():
            with self.subTest(key=key):
                self.assertEqual(self.drive(cli.project_menu, ("proj",), key), calls)

    def test_choosing_a_run_opens_the_run_screen(self):
        opened = []
        choices = iter(["run:run2", None])
        with mock.patch.object(cli, "run_menu", side_effect=lambda p, r: opened.append((p, r))), \
                mock.patch.object(cli, "choose", side_effect=lambda *a, **k: next(choices)), \
                redirect_stdout(io.StringIO()):
            cli.project_menu("proj")
        self.assertEqual(opened, [("proj", "run2")])

    def test_each_run_screen_entry_acts_on_the_chosen_run(self):
        from meshing import mesh_run_state as state
        expected = {
            "edit_setup": [("setup_menu", ("proj", "run1"))],
            "mesh_state": [("mesh_menu_run", ("proj", "run1", state))],
            "mesh": [("view_run_mesh", ("proj", "run1"))],
            "run_background": [("start_background_run", ("proj", "run1"))],
            "summary": [("show_run_summary", ("proj", "run1"))],
            "results": [("view_results_menu", ("proj", "run1"))],
            "report": [("generate_report_menu", ("proj", "run1"))],
            "open_report": [("open_saved_report", ("proj", "run1"))],
            "paraview": [("execute", "view.py", [cli.project_path("proj"), "run1", "--paraview"])],
            "converge": [("convergence_menu", ("proj", "run1"))],
            "check": [("execute_module", "tools.check_solver_determinism",
                       [cli.project_path("proj"), "run1", "--sweep"])],
            "rename_run": [("rename_run_menu", ("proj", "run1"))],
        }
        for key, calls in expected.items():
            with self.subTest(key=key):
                self.assertEqual(self.drive(cli.run_menu, ("proj", "run1"), key), calls)

    def test_each_setup_screen_entry_acts_on_the_chosen_run(self):
        expected = {
            "tag": [("execute_module", "tagging.interactive", [cli.project_path("proj"), "--run", "run1"])],
            "taglist": [("execute_module", "tagging.pick", [cli.project_path("proj"), "--run", "run1"])],
            "tags": [("execute", "view.py", [cli.project_path("proj"), "run1", "--tags"])],
            "untag": [("untag_menu", ("proj", "run1"))],
            "edit_run": [("execute_module", "tagging.setup_run",
                          [cli.project_path("proj"), "run1", "--edit"])],
            "presolve_check": [("execute_module", "tools.presolve_check",
                                [cli.project_path("proj"), "run1"])],
        }
        self.assertEqual(list(expected), SETUP_ORDER)
        for key, calls in expected.items():
            with self.subTest(key=key):
                self.assertEqual(self.drive(cli.setup_menu, ("proj", "run1"), key), calls)

    def test_run_an_analysis_asks_the_terminal_output_question_for_this_run(self):
        self.assertEqual(self.drive(cli.run_menu, ("proj", "run1"), "run", ""),
                         [("execute", "run.py", [cli.project_path("proj"), "run1"])])
        self.assertEqual(self.drive(cli.run_menu, ("proj", "run1"), "run", "2"),
                         [("execute", "run.py", [cli.project_path("proj"), "run1", "--verbose"])])

    def test_the_mesh_entry_replaces_the_all_runs_mesh_list(self):
        # The old screen listed every run's mesh status; the same statuses are on the run lines of
        # the project screen, and the old function is gone.
        self.assertFalse(hasattr(cli, "mesh_menu_project"))
        _, options, _, _ = self.screen(cli.project_menu, "proj")
        for key, label in options:
            if key.startswith("run:"):
                self.assertIn("BUILT (tet, 5 mm)", label)

    def test_the_main_menu_is_unchanged(self):
        with typed("/q") as (_, out), self.assertRaises(SystemExit):
            cli.interactive()
        text = out.getvalue()
        self.assertIn(f"1. {'proj':<24} 2 run(s), 1 solved", text)
        self.assertIn("2. Create a new project", text)
        self.assertNotIn("RUN", text)


class EditBlockOnTheSetupScreenTests(unittest.TestCase):
    def test_the_editing_entries_stay_visible_on_a_solved_run_and_refuse(self):
        from tests import _project_builder as builder
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp), "beamcopy", previous_run="r1")
            run_dir = run_layout.run_root(project, "r1")
            run_layout.results_dir(run_dir).mkdir(exist_ok=True)
            run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(run_dir), "beamcopy_r1")).write_text("frd")
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
                seen = []
                with redirect_stdout(io.StringIO()), mock.patch.object(
                        cli, "choose", side_effect=lambda p, o, **k: seen.append(o)):
                    cli.run_menu("beamcopy", "r1")
                    cli.setup_menu("beamcopy", "r1")
                self.assertEqual([key for key, _ in seen[0]][0], "edit_setup")
                self.assertEqual([key for key, _ in seen[1]], SETUP_ORDER)
                before = run_layout.manifest_file(run_dir).read_bytes()
                out = io.StringIO()
                with redirect_stdout(out):
                    cli.untag_menu("beamcopy", "r1")
                self.assertIn("This run has results. Create a new run to change its tags.",
                              out.getvalue())
                self.assertEqual(run_layout.manifest_file(run_dir).read_bytes(), before)


class HeadingsOfTheChooserTests(unittest.TestCase):
    OPTIONS = [("a", "First"), ("b", "Second"), ("c", "Third")]

    def printed(self, **kwargs):
        with typed("/b") as (_, out):
            prompts.choose("What?", self.OPTIONS, **kwargs)
        return out.getvalue()

    def test_off_by_default_the_output_is_what_it_always_was(self):
        expected = ("\nWhat?\n----------------------------------------\n"
                    "   1. First\n   2. Second\n   3. Third\n\n  /b back      /q quit\n\n")
        self.assertEqual(self.printed(), expected)
        self.assertEqual(self.printed(headings=None), expected)
        self.assertEqual(self.printed(headings={}), expected)

    def test_headings_are_printed_above_their_option_and_the_numbering_continues(self):
        text = self.printed(headings={"a": "ONE", "c": "TWO"})
        self.assertEqual(text, "\nWhat?\n----------------------------------------\n"
                               "  ONE\n   1. First\n   2. Second\n\n  TWO\n   3. Third\n"
                               "\n  /b back      /q quit\n\n")

    def test_exactly_one_blank_line_before_the_hint_and_between_groups(self):
        text = self.printed(headings={"a": "ONE", "c": "TWO"})
        lines = text.split("\n")
        hint_at = lines.index("  /b back      /q quit")
        self.assertEqual(lines[hint_at - 1], "")
        self.assertNotEqual(lines[hint_at - 2], "")
        self.assertEqual(lines[lines.index("  TWO") - 1], "")
        self.assertNotEqual(lines[lines.index("  TWO") - 2], "")
        self.assertNotEqual(lines[lines.index("  ONE") - 1], "")  # none before the first
        self.assertNotIn("\n\n\n", text.lstrip("\n"))

    def test_the_default_chooser_has_the_gap_before_its_hint_too(self):
        with typed("") as (_, out):
            prompts.choose_with_default("What?", self.OPTIONS)
        self.assertIn("   3. Third\n\n  /b back      /q quit\n\n", out.getvalue())

    def test_a_heading_cannot_be_chosen(self):
        with typed("4", "2") as (_, out):
            key = prompts.choose("What?", self.OPTIONS, headings={"a": "ONE"})
        self.assertEqual(key, "b")
        self.assertIn("Enter 1 to 3", out.getvalue())

    def test_the_cli_wrapper_passes_headings_only_when_given(self):
        with mock.patch.object(prompts, "choose", return_value="a") as chooser:
            cli.choose("What?", self.OPTIONS)
            cli.choose("What?", self.OPTIONS, headings={"a": "ONE"})
        self.assertNotIn("headings", chooser.call_args_list[0].kwargs)
        self.assertEqual(chooser.call_args_list[1].kwargs["headings"], {"a": "ONE"})


if __name__ == "__main__":
    unittest.main()
