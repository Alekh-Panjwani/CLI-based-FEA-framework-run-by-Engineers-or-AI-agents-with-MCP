"""
Scripted-typing tests of the real menus in cli.py: the delete menus, the
results/report/convergence menus and the project menu's main-menu hint.
execute() and execute_module() are replaced by recorders so nothing runs.

Run with:
    python -m unittest tests.test_menu_prompts -v
"""

import contextlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import prompts, run_layout
from tests import _project_builder as builder
from tests._scripted import typed

HINT = "/b back      /q quit"


class MenuTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project_dir = self.projects / "proj"
        (self.project_dir / "geometry").mkdir(parents=True)
        (self.project_dir / "project_config.py").write_text("PROJECT_NAME='proj'\n")
        for run in ("r1", "r2"):
            run_dir = run_layout.run_root(self.project_dir, run)
            run_layout.results_dir(run_dir).mkdir(parents=True)
            run_layout.config_file(run_dir).write_text("MATERIAL='x'\n")
            run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(run_dir), f"proj_{run}")).write_text("frd")
            builder.install_tags(run_dir)
        self.calls = []

        def record(script, arguments):
            self.calls.append((script, list(arguments)))
            return 0

        patches = [
            mock.patch.object(cli, "PROJECTS_DIR", self.projects),
            # these tests are about the menus' own flow: the mesh viewer that opens by itself
            # after a build (a terminal only) is tested in tests/test_mesh_auto_view.py
            mock.patch.object(prompts, "stdin_is_terminal", lambda: False),
            mock.patch.object(cli, "execute", record),
            mock.patch.object(cli, "execute_module", record),
            mock.patch.object(cli, "_vtu_field_choices", lambda p, r: [
                ("U", "Displacement (U)"), ("S_Mises", "von Mises stress (S_Mises)"),
                ("RF", "Reaction force (RF)")]),
            mock.patch.object(cli, "_increment_choices", lambda p, r: [
                ("last", "Last"), ("1", "Increment 1")]),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_dir(self, run):
        return run_layout.run_root(self.project_dir, run)


class DeleteRunMenuTests(MenuTestCase):
    def test_yes_deletes_the_chosen_run(self):
        with typed("1", "y") as (_, out):
            cli.delete_run_menu("proj")
        self.assertFalse(self.run_dir("r1").exists())
        self.assertTrue(self.run_dir("r2").exists())
        self.assertIn(HINT, out.getvalue())

    def test_default_answer_keeps_the_run(self):
        with typed("1", ""):
            cli.delete_run_menu("proj")
        self.assertTrue(self.run_dir("r1").exists())

    def test_plain_words_at_the_confirmation_do_not_delete(self):
        for word in ("b", "q", "quit", "yep"):
            with typed("1", word, "n"):
                cli.delete_run_menu("proj")
            self.assertTrue(self.run_dir("r1").exists(), word)

    def test_slash_b_at_the_list_returns_and_slash_q_leaves_the_program(self):
        with typed("/b"):
            cli.delete_run_menu("proj")
        with typed("/q"), self.assertRaises(SystemExit) as caught:
            cli.delete_run_menu("proj")
        self.assertEqual(caught.exception.code, 0)
        self.assertTrue(self.run_dir("r1").exists())

    def test_plain_back_at_the_list_returns(self):
        with typed("b"):
            cli.delete_run_menu("proj")
        self.assertTrue(self.run_dir("r1").exists())

    def test_slash_commands_at_the_confirmation_cancel_without_deleting(self):
        for command, exc in (("/b", prompts.GoBack), ("/q", prompts.ChainCancelled)):
            with typed("1", command), self.assertRaises(exc):
                cli.delete_run_menu("proj")
            self.assertTrue(self.run_dir("r1").exists())

    def test_closed_input_at_the_confirmation_does_not_delete(self):
        with typed("1"), self.assertRaises(SystemExit):
            cli.delete_run_menu("proj")
        self.assertTrue(self.run_dir("r1").exists())


class DeleteProjectMenuTests(MenuTestCase):
    def test_typing_the_name_deletes(self):
        with typed("proj") as (_, out):
            self.assertTrue(cli.delete_project_menu("proj"))
        self.assertFalse(self.project_dir.exists())
        self.assertIn(HINT, out.getvalue())

    def test_wrong_text_including_plain_words_does_not_delete(self):
        for word in ("", "q", "quit", "b", "PROJ"):
            with typed(word):
                self.assertFalse(cli.delete_project_menu("proj"))
            self.assertTrue(self.project_dir.exists(), word)

    def test_slash_commands_cancel_without_deleting(self):
        for command, exc in (("/b", prompts.GoBack), ("/q", prompts.ChainCancelled)):
            with typed(command), self.assertRaises(exc):
                cli.delete_project_menu("proj")
            self.assertTrue(self.project_dir.exists())


class ViewResultsMenuTests(MenuTestCase):
    def test_full_run_builds_the_viewer_command(self):
        with typed("", "", "", ""):
            cli.view_results_menu("proj", "r1")
        script, args = self.calls[-1]
        self.assertEqual(script, "view.py")
        self.assertEqual(args[:3], [cli.project_path("proj"), "r1", "--results"])
        self.assertIn("S_Mises", args)

    def test_custom_scale_is_read_as_a_number(self):
        with typed("2", "4", "oops", "2.5", "", ""):
            cli.view_results_menu("proj", "r1")
        args = self.calls[-1][1]
        self.assertEqual(args[args.index("--scale") + 1], "2.5")

    def test_closed_input_at_the_custom_scale_leaves_cleanly(self):
        with typed("2", "4"), self.assertRaises(SystemExit):
            cli.view_results_menu("proj", "r1")
        self.assertEqual(self.calls, [])

    def test_commands_cancel_without_running_the_viewer(self):
        for command in ("/b", "/q"):
            with typed(command), self.assertRaises((prompts.GoBack, prompts.ChainCancelled)):
                cli.view_results_menu("proj", "r1")
        self.assertEqual(self.calls, [])

    def test_hint_on_every_question(self):
        with typed("", "", "", "") as (_, out):
            cli.view_results_menu("proj", "r1")
        self.assertGreaterEqual(out.getvalue().count(HINT), 4)


class GenerateReportMenuTests(MenuTestCase):
    def test_default_fields(self):
        with typed(""):
            cli.generate_report_menu("proj", "r1")
        args = self.calls[-1][1]
        self.assertEqual(args[args.index("--fields") + 1], "U,S_Mises")

    def test_all_and_list(self):
        with typed("all"):
            cli.generate_report_menu("proj", "r1")
        self.assertEqual(self.calls[-1][1][-1], "U,S_Mises,RF")
        with typed("3, 1"):
            cli.generate_report_menu("proj", "r1")
        self.assertEqual(self.calls[-1][1][-1], "RF,U")

    def test_bad_input_reasks(self):
        with typed("9", "1,1", "x", "2") as (scripted, out):
            cli.generate_report_menu("proj", "r1")
        self.assertEqual(self.calls[-1][1][-1], "S_Mises")
        self.assertEqual(len(scripted.prompts), 4)

    def test_commands_cancel_and_plain_words_are_just_bad_input(self):
        with typed("/b"), self.assertRaises(prompts.GoBack):
            cli.generate_report_menu("proj", "r1")
        with typed("/q"), self.assertRaises(prompts.ChainCancelled):
            cli.generate_report_menu("proj", "r1")
        with typed("q", "1") as (scripted, out):
            cli.generate_report_menu("proj", "r1")
        self.assertEqual(len(scripted.prompts), 2)
        self.assertEqual(len(self.calls), 1)  # only the last, valid answer ran

    def test_closed_input_does_not_loop(self):
        with typed(), self.assertRaises(SystemExit):
            cli.generate_report_menu("proj", "r1")
        self.assertEqual(self.calls, [])


class ConvergenceMenuTests(MenuTestCase):
    def setUp(self):
        super().setUp()
        from tools import convergence
        self.studies = []
        patches = [
            mock.patch.object(convergence, "run_convergence_study",
                              lambda **kw: self.studies.append(kw) or {"failed": []}),
            mock.patch.object(convergence, "existing_study_sizes", lambda *a: []),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_sizes_are_read_and_solved(self):
        # G6.5.3.c: Enter at the limits question and at the watch question after the sizes
        with typed("1", "5,4", "", "", "b") as (_, out):
            cli.convergence_menu("proj", "r1")
        self.assertEqual(self.studies[0]["sizes"], [5.0, 4.0])
        self.assertIn(HINT, out.getvalue())

    def test_slash_b_at_the_sizes_prompt_returns_to_the_convergence_menu(self):
        with typed("1", "/b", "b") as (_, out):
            cli.convergence_menu("proj", "r1")
        self.assertEqual(self.studies, [])
        self.assertIn("Cancelled", out.getvalue())

    def test_plain_back_at_the_sizes_prompt_is_not_a_command(self):
        with typed("1", "b", "b") as (_, out):
            cli.convergence_menu("proj", "r1")
        self.assertEqual(self.studies, [])
        self.assertIn("Could not parse 'b'", out.getvalue())

    def test_slash_q_at_the_menu_leaves_the_program(self):
        with typed("/q"), self.assertRaises(SystemExit) as caught:
            cli.convergence_menu("proj", "r1")
        self.assertEqual(caught.exception.code, 0)

    def test_view_runs_the_report_only_command(self):
        manifest = {"sizes": [{"run_name": run_layout.child_ref("r1", 5), "size": 5}]}
        with mock.patch.object(cli, "_convergence_manifest", lambda p, r: manifest):
            with typed("4", "b"):      # "View results": one lower since GM.20.3.b1
                cli.convergence_menu("proj", "r1")
        self.assertIn("--report-only", self.calls[-1][1])


class MainMenuHintTests(MenuTestCase):
    def test_main_menu_shows_only_quit(self):
        (self.project_dir / "geometry" / "p.step").write_text("x")
        with typed("b") as (_, out):
            self.assertEqual(cli.interactive(), 0)
        text = out.getvalue()
        self.assertIn("/q quit", text)
        self.assertNotIn("/b back", text)

    def test_project_menu_shows_both_commands_and_slash_q_exits(self):
        with typed("/q") as (_, out), self.assertRaises(SystemExit):
            cli.project_menu("proj")
        self.assertIn(HINT, out.getvalue())

    def test_cancelled_action_returns_to_the_project_menu(self):
        # "Delete a run" then /q at the list: a menu screen, so the program
        # leaves; but a chain command inside an action returns to the menu.
        with mock.patch.object(cli, "delete_run_menu", side_effect=prompts.ChainCancelled), \
                typed("/b") as (scripted, out):
            actions = None
            # find the number of "Delete a run" in the printed menu is fragile;
            # drive _project_action through the guard directly instead.
            result = prompts.cancelled_guard(lambda: cli._project_action("proj", "delete_run"))
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()


class TerminalOutputQuestionTests(MenuTestCase):
    """4.1: Enter takes the labelled default (Clean); /b and /q cancel the
    solve and return to the project menu instead of starting it."""

    def setUp(self):
        super().setUp()
        from meshing import mesh_run_state
        current = mesh_run_state.MeshStatus(mesh_run_state.CURRENT, previous="tet, 5 mm")
        for patcher in (
            mock.patch.object(mesh_run_state, "mesh_status", lambda run_dir: current),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_action(self, *answers):
        with typed(*answers) as (scripted, out):
            prompts.cancelled_guard(lambda: cli._run_action("proj", "r1", "run"))
        return out.getvalue()

    def test_enter_runs_clean(self):
        self.run_action("")
        self.assertEqual(self.calls, [("run.py", [cli.project_path("proj"), "r1"])])

    def test_option_two_runs_verbose(self):
        self.run_action("2")
        self.assertEqual(self.calls, [("run.py", [cli.project_path("proj"), "r1", "--verbose"])])

    def test_slash_b_and_slash_q_cancel_without_solving(self):
        for command in ("/b", "/q", "b", "q"):
            text = self.run_action(command)
            self.assertEqual(self.calls, [], command)
            self.assertIn("Cancelled", text)

    def test_the_question_shows_the_hint_and_no_back_menu_word(self):
        text = self.run_action("")
        self.assertIn("/b back      /q quit", text)


class ClosedInputDoesNotLoopTests(MenuTestCase):
    """4.3: end of input cancels the prompt (leaves the program) instead of
    re-asking forever or crashing with a traceback."""

    def test_positive_number_prompts(self):
        for ask in (cli._ask_positive_float, cli._ask_positive_int):
            with typed() as (scripted, _), self.assertRaises(SystemExit):
                ask("How many")
            self.assertEqual(len(scripted.prompts), 1)

    def test_invalid_then_closed_input_asks_once_more_then_leaves(self):
        with typed("abc") as (scripted, _), self.assertRaises(SystemExit):
            cli._ask_positive_float("Size")
        self.assertEqual(len(scripted.prompts), 2)

    def test_tet_element_size_prompt(self):
        with typed() as (scripted, _), self.assertRaises(SystemExit):
            cli._mesh_menu_build_tet("proj", "r1", None)
        self.assertEqual(len(scripted.prompts), 1)

    def test_custom_scale_prompt_has_no_traceback(self):
        with typed("2", "4"), self.assertRaises(SystemExit) as caught:
            cli.view_results_menu("proj", "r1")
        self.assertEqual(caught.exception.code, 0)

    def test_a_real_closed_stdin_ends_the_program(self):
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, "-c",
             "import cli; cli._ask_positive_float('Size')"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
            cwd=str(Path(cli.__file__).resolve().parent),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class BuiltMeshRuleTests(MenuTestCase):
    """4.4: a tracked mesh state without its mesh.msh is not a built mesh, so
    the project menu does not offer 'Run an analysis' for it (run.py would
    refuse it with 'mesh state exists but mesh.msh is missing')."""

    def setUp(self):
        super().setUp()
        (self.project_dir / "geometry" / "p.step").write_text("x")
        self.state = run_layout.ensure_parent(run_layout.mesh_state_file(self.run_dir("r1")))
        self.state.write_text('{"state_version": 1, "built": true, "mesher_type": "tet", '
                              '"element_size": 5.0, "stats": {}}', encoding="utf-8")

    def menu_text(self):
        # "Run an analysis" is on the run screen
        with typed("/q") as (_, out), self.assertRaises(SystemExit):
            cli.run_menu("proj", "r1")
        return out.getvalue()

    def test_state_without_mesh_file_is_not_built(self):
        self.assertFalse(cli.has_built_mesh("proj", "r1"))
        self.assertNotIn("Run an analysis", self.menu_text())

    def test_state_with_mesh_file_is_built_and_offered(self):
        run_layout.ensure_parent(run_layout.mesh_file(self.run_dir("r1"))).write_text("mesh")
        self.assertTrue(cli.has_built_mesh("proj", "r1"))
        self.assertIn("Run an analysis", self.menu_text())

    def test_mesh_file_without_state_is_not_built(self):
        self.state.unlink()
        run_layout.ensure_parent(run_layout.mesh_file(self.run_dir("r1"))).write_text("mesh")
        self.assertFalse(cli.has_built_mesh("proj", "r1"))
