"""
Stepping back with /b through the other question chains: Copy a run, View
results, the mesh questions (tet and hex). The menus are driven for real with
scripted typing; execute(), mesh builders and Gmsh are replaced by recorders.

Run with:
    python -m unittest tests.test_chain_step_back -v
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cli
from core import prompts, run_layout
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_edit_run_validation import BASE_CONFIG
from tests.test_menu_prompts import MenuTestCase


class CopyRunStepBackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project_dir = self.projects / "proj"
        run_layout.run_root(self.project_dir, "r1").mkdir(parents=True)
        (self.projects / "proj" / "project_config.py").write_text("PROJECT_NAME='proj'\n")
        self.source = run_layout.config_file(run_layout.run_root(self.project_dir, "r1"))
        self.source.write_text(BASE_CONFIG, encoding="utf-8")
        builder.install_tags(run_layout.run_root(self.project_dir, "r1"))
        self.mesh_menu_calls = []
        for patcher in (
            mock.patch.object(cli, "PROJECTS_DIR", self.projects),
            mock.patch.object(cli, "mesh_menu_run",
                              lambda *a, **k: self.mesh_menu_calls.append(a)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def copy(self, *answers):
        with typed(*answers) as (scripted, out):
            cli.copy_run_menu("proj")
        return scripted, out.getvalue()

    def folders(self):
        return [p.name for p in run_layout.run_folders(self.project_dir)]

    # name, edit menu (1 = change a force; 5 = Done), value, create (1 = yes)
    STRAIGHT = ["my_copy", "1", "-200", "5", "1"]

    def test_stepping_back_gives_the_same_bytes(self):
        self.copy(*self.STRAIGHT)
        straight = run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_bytes()
        run_layout.run_root(self.project_dir, "my_copy").rename(self.project_dir / "moved")
        detour = ["first_try",
                  "1", "/b",            # start an edit, /b undoes just that edit
                  "1", "-200",          # make the real edit
                  "/b",                 # edit menu -> back to the name question
                  "my_copy",            # name asked again; the edit is kept
                  "5", "/b",            # Done; create -> back to the edit menu
                  "5", "1"]
        scripted, _ = self.copy(*detour)
        self.assertEqual(scripted.remaining, [])
        self.assertEqual(run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_bytes(), straight)

    def test_the_earlier_name_is_the_default_after_stepping_back(self):
        scripted, _ = self.copy("my_copy", "/b", "", "5", "1")
        self.assertIn("[my_copy]", scripted.prompts[2])
        self.assertIn("my_copy", self.folders())

    def test_slash_b_inside_one_edit_changes_nothing(self):
        scripted, out = self.copy("my_copy", "1", "/b", "5", "1")
        self.assertIn("No setting changes", out)
        self.assertEqual(run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_text(),
                         self.source.read_text())

    def test_g2212_menu_yes_and_no_never_say_no_changes_made(self):
        _, out = self.copy("my_copy", "5", "1")                 # Done, create: yes
        self.assertNotIn("No changes made", out)
        self.assertIn("No setting changes.", out)
        self.assertIn("my_copy", self.folders())
        _, out = self.copy("other_copy", "5", "2")              # Done, create: no
        self.assertNotIn("No changes made", out)
        self.assertIn("Cancelled. Nothing was written.", out)
        self.assertNotIn("other_copy", self.folders())

    def test_edits_survive_stepping_back_out_of_the_edit_menu(self):
        self.copy("my_copy", "1", "-200", "/b", "", "5", "1")
        self.assertIn("-200", run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_text())

    def test_nothing_is_created_when_cancelled_at_any_point(self):
        scripts = [
            ["/q"], ["/b"],
            ["my_copy", "/q"], ["my_copy", "/b", "/b"],
            ["my_copy", "1", "-200", "/q"],
            ["my_copy", "5", "/q"],
            ["my_copy", "5", "2"],          # "No, cancel"
        ]
        for script in scripts:
            try:
                self.copy(*script)
            except prompts.ChainCancelled:
                pass
            self.assertEqual(self.folders(), ["r1"], script)
        self.assertEqual(self.mesh_menu_calls, [])

    def test_a_valid_copy_still_builds_the_mesh_menu_for_the_new_run(self):
        self.copy(*self.STRAIGHT)
        self.assertEqual(self.mesh_menu_calls[0][:2], ("proj", "my_copy"))


class ViewResultsStepBackTests(MenuTestCase):
    def test_back_returns_to_the_previous_question_with_its_earlier_answer(self):
        # field, scale (2 = true), increment -> back, scale again, increment, outline
        with typed("", "2", "/b", "3", "2", "2") as (scripted, _):
            cli.view_results_menu("proj", "r1")
        args = self.calls[-1][1]
        self.assertEqual(args[args.index("--scale") + 1], "auto")
        self.assertEqual(args[args.index("--increment") + 1], "1")
        self.assertIn("--no-undeformed", args)
        # the scale question came back with the earlier answer (2) as default
        self.assertEqual(scripted.prompts[3], "  > [2] ")
        self.assertEqual(len(self.calls), 1)

    def test_custom_scale_is_a_step_of_its_own(self):
        with typed("", "4", "7", "/b", "/b", "1", "", "") as (scripted, _):
            cli.view_results_menu("proj", "r1")
        args = self.calls[-1][1]
        self.assertEqual(args[args.index("--scale") + 1], "default")

    def test_back_over_the_saved_view_question(self):
        saved = {"scale": "true", "increment": "last", "show_undeformed": False}
        with mock.patch("viewing.view_settings.field_settings", lambda *a: saved):
            with typed("", "/b", "", "1") as (scripted, out):
                cli.view_results_menu("proj", "r1")
        args = self.calls[-1][1]
        self.assertEqual(args[args.index("--scale") + 1], "true")
        self.assertIn("--no-undeformed", args)
        self.assertEqual(len(self.calls), 1)

    def test_cancel_at_any_question_runs_nothing(self):
        for script in (["/b"], ["/q"], ["", "/q"], ["", "1", "/q"],
                       ["", "1", "", "/q"], ["", "/b", "/b"]):
            with typed(*script), self.assertRaises(prompts.ChainCancelled):
                cli.view_results_menu("proj", "r1")
        self.assertEqual(self.calls, [])


class MeshQuestionsStepBackTests(MenuTestCase):
    def setUp(self):
        super().setUp()
        from tools import mesh_menu
        self.built = []

        def build(project_dir, run, mesher, size):
            self.built.append((run, mesher, size))
            return {"nodes": 1, "tet10_elements": 1, "mesher_type": mesher,
                    "element_size": size}

        patcher = mock.patch.object(mesh_menu, "build_run_mesh", build)
        patcher.start()
        self.addCleanup(patcher.stop)

    def mesh(self, *answers):
        from meshing import mesh_run_state
        with typed(*answers) as (scripted, out):
            cli.mesh_menu_run("proj", "r1", mesh_run_state)
        return scripted, out.getvalue()

    def test_back_from_the_size_returns_to_the_mesher_type(self):
        # build, tet, size /b -> type again (default tet), tet, size 5, then leave
        scripted, _ = self.mesh("1", "", "/b", "", "5", "b")
        self.assertEqual(self.built, [("r1", "tet", 5.0)])
        self.assertEqual(scripted.prompts[3], "  > [1] ")

    def test_back_from_the_mesher_type_returns_to_the_run_mesh_menu(self):
        self.mesh("1", "/b", "b")
        self.assertEqual(self.built, [])

    def test_slash_q_leaves_to_the_project_menu_without_building(self):
        with self.assertRaises(prompts.ChainCancelled):
            self.mesh("1", "", "/q")
        self.assertEqual(self.built, [])


class HexQuestionsStepBackTests(unittest.TestCase):
    LENGTHS = (400.0, 20.0, 20.0)

    def test_divisions_mode_steps_back_one_count(self):
        with typed("10", "4", "/b", "6", "2") as (scripted, _):
            result = cli._ask_hex_divisions("divisions", *self.LENGTHS)
        self.assertEqual(result, {"axial": 10, "cross-A": 6, "cross-B": 2})
        self.assertIn("[4]", scripted.prompts[3])

    def test_back_at_the_first_count_is_back_at_start(self):
        with typed("/b"), self.assertRaises(prompts.BackAtStart):
            cli._ask_hex_divisions("divisions", *self.LENGTHS)

    def test_size_mode_exact_match_asks_only_the_target(self):
        with typed("4") as (scripted, _):
            result = cli._ask_hex_divisions("size", *self.LENGTHS)
        self.assertEqual(result, {"axial": 100, "cross-A": 5, "cross-B": 5})
        self.assertEqual(len(scripted.prompts), 1)

    def test_size_mode_back_from_a_pick_returns_to_the_target(self):
        with typed("3", "/b", "4") as (scripted, _):
            result = cli._ask_hex_divisions("size", *self.LENGTHS)
        self.assertEqual(result["cross-A"], 5)
        self.assertIn("[3]", scripted.prompts[2])

    def test_quit_cancels(self):
        with typed("/q"), self.assertRaises(prompts.ChainCancelled):
            cli._ask_hex_divisions("divisions", *self.LENGTHS)


class HexBarrierTests(MenuTestCase):
    """Back after the Gmsh tagging step returns to the last question before
    it and says what is already on disk; the tagging is repeated on continue."""

    def test_back_over_the_gmsh_step(self):
        (self.project_dir / "geometry" / "p.step").write_text("x")
        tag_calls, built = [], []
        rect = SimpleNamespace(side_a_tags=[1], side_a_length=20.0, side_b_length=20.0)
        verdict = SimpleNamespace(status="SWEEPABLE", cap_faces=[1, 2], axis=[1, 0, 0],
                                  reason="")
        patches = [
            mock.patch("tools.sweep_classifier.classify_sweepability", lambda p: verdict),
            mock.patch("meshing.gmsh_import.import_step", lambda p: None),
            mock.patch("meshing.gmsh_import.finalize_gmsh", lambda: None),
            mock.patch("meshing.rectangular_cross_section.detect_rectangle", lambda f: rect),
            mock.patch("meshing.rectangular_cross_section.axial_length_of", lambda f: 400.0),
            mock.patch("meshing.hex_edge_tagging.tag_cross_sections",
                       lambda *a: tag_calls.append(a) or (1, 2)),
            mock.patch("tools.mesh_menu.build_run_hex_mesh",
                       lambda *a: built.append(a) or {"nodes": 1, "hex20_elements": 1}),
            mock.patch("viewing.gmsh_viewer.view_mesh", lambda p: None),
            mock.patch("time.sleep", lambda s: None),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        # mode: divisions; Gmsh; axial count /b -> back to the mode question
        # (default divisions), Gmsh again, then 10, 4, 4.
        with typed("2", "/b", "", "10", "4", "4") as (scripted, out):
            cli._mesh_menu_build_hex("proj", "r1")
        self.assertEqual(len(tag_calls), 2)
        self.assertEqual(len(built), 1)
        self.assertEqual(built[0][2:5], (10, 4, 4))
        self.assertIn("cannot be undone", out.getvalue())
        self.assertIn("_hex_cross_section.geo", out.getvalue())
        self.assertIn("[2]", scripted.prompts[2])


if __name__ == "__main__":
    unittest.main()
