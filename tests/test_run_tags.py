"""Tags live inside each run (step 3 of the per-run tags work).

A new run replicates the tags of the previous run, or starts blank and gets its own;
the previous run is decided by the creation sequence in each run's record (never by
name or folder time); a run that has results never has its tags edited; editing the tags
of one run never touches another run. Gmsh cannot run in a test: where a tag pick would
open a window the coordinate route (tagging/pick.py) stands in for it, and the reference
window is replaced by a stub.

Run with:
    python -m unittest tests.test_run_tags -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_state, tag_resolution
from tagging import copy_run, interactive, pick, resolve, run_record, setup_config, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_convergence_exit_code import BASE_RUN, _study
from tests.test_stale_mesh import _SyntheticProject

# After the run name and the "where do the tags come from" question (Enter =
# replicate): the role questions (FIXED_END fixed; LOAD_FACE force along y, -300 N,
# through the centroid), material (ss304), symmetry (none), large deflection (no), write.
ROLES = ["1", "3", "2", "-300", "1", "1", "6", "1", "1", "1", "1"]   # ... through, gravity (no), material, symmetry, large deflection, strain (D2), write


def _bytes(run_dir):
    return run_layout.manifest_file(run_dir).read_bytes()


def _pick_stand_in(seen):
    """Stands in for the Gmsh pick of a new run: records what the run folder held when the
    pick started, then writes the run's own manifest through the coordinate route."""
    def stand_in(project_dir, run_dir):
        seen.append(run_layout.manifest_exists(run_dir))
        with redirect_stdout(io.StringIO()):
            pick.record_tags(project_dir, run_dir, ["FIXED_END=1", "LOAD_FACE=2"], [])
    return stand_in


class PreviousRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.bare_project(Path(self._tmp.name), "proj")

    def test_a_project_without_runs_has_no_previous_run(self):
        self.assertIsNone(run_record.previous_run(self.project))

    def test_the_newest_normal_run_wins(self):
        builder.write_run(self.project, "a")
        builder.write_run(self.project, "b")
        self.assertEqual(run_record.previous_run(self.project), "b")

    def test_neither_the_name_nor_the_folder_time_decides(self):
        builder.write_run(self.project, "zzz")
        builder.write_run(self.project, "aaa")           # created last, sorts first
        os.utime(run_layout.run_root(self.project, "zzz"), (4_000_000_000, 4_000_000_000))
        self.assertEqual(run_record.previous_run(self.project), "aaa")

    def test_convergence_children_never_qualify(self):
        builder.write_run(self.project, "base")
        builder.write_run(self.project, run_layout.child_ref("base", 5),
                          kind=run_record.KIND_CONVERGENCE_CHILD, parent="base",
                          tags_source="base")
        self.assertEqual(run_record.previous_run(self.project), "base")

    def test_a_copied_run_qualifies(self):
        builder.write_run(self.project, "a")
        builder.write_run(self.project, "a_copy", kind=run_record.KIND_COPY,
                          tags_source="a", parent="a")
        self.assertEqual(run_record.previous_run(self.project), "a_copy")

    def test_a_run_without_a_manifest_is_skipped(self):
        builder.write_run(self.project, "a")
        builder.write_run(self.project, "b")
        run_layout.manifest_file(run_layout.run_root(self.project, "b")).unlink()
        self.assertEqual(run_record.previous_run(self.project), "a")

    def test_a_run_without_a_record_is_skipped(self):
        builder.write_run(self.project, "a")
        builder.write_run(self.project, "b")
        run_layout.record_file(run_layout.run_root(self.project, "b")).unlink()
        self.assertEqual(run_record.previous_run(self.project), "a")

    def test_a_deleted_newest_run_falls_back_to_the_next(self):
        builder.write_run(self.project, "a")
        builder.write_run(self.project, "b")
        builder.write_run(self.project, "c")
        import shutil
        shutil.rmtree(run_layout.run_root(self.project, "c"))
        self.assertEqual(run_record.previous_run(self.project), "b")

    def test_the_sequence_never_ties(self):
        for name in ("a", "b", "c"):
            builder.write_run(self.project, name)
        sequences = [run_record.read_record(run_layout.run_root(self.project, n))["sequence"] for n in "abc"]
        self.assertEqual(sequences, [1, 2, 3])


class NewRunFlowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name), previous_run="prev")
        patcher = mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def setup(self, *answers):
        with typed(*answers) as (scripted, out):
            path = setup_run.setup_run(self.project)
        return path, out.getvalue()

    def test_enter_replicates_the_previous_run_byte_for_byte(self):
        path, text = self.setup("second", "", "", *ROLES)
        run_dir = path.parent
        self.assertIn("Replicate the tags of prev", text)
        self.assertEqual(_bytes(run_dir), _bytes(run_layout.run_root(self.project, "prev")))
        record = run_record.read_record(run_dir)
        self.assertEqual((record["kind"], record["tags_source"]), ("normal", "prev"))

    def test_replicating_keeps_the_mesh_fingerprint_input_identical(self):
        path, _ = self.setup("second", "", "", *ROLES)
        manifest_a = run_layout.manifest_file(run_layout.run_root(self.project, "prev"))
        manifest_b = run_layout.manifest_file(path.parent)
        self.assertEqual(mesh_state._hash_file(manifest_a), mesh_state._hash_file(manifest_b))

    def test_the_run_record_is_not_an_input_of_the_mesh(self):
        path, _ = self.setup("second", "", "", *ROLES)
        step = next((self.project / "geometry").glob("*.step"))
        args = dict(step_path=step, element_size=5.0, curvature_elements=12,
                    required_tags={"FIXED_END", "LOAD_FACE"})
        first = mesh_state.compute_fingerprint(
            manifest_path=run_layout.manifest_file(run_layout.run_root(self.project, "prev")), **args)
        run_layout.ensure_parent(run_layout.record_file(path.parent)).write_text(json.dumps({"sequence": 99}))
        second = mesh_state.compute_fingerprint(manifest_path=run_layout.manifest_file(path.parent),
                                                **args)
        self.assertEqual(first, second)

    def test_new_tags_start_blank_and_the_new_run_becomes_the_default(self):
        seen = []
        with mock.patch.object(interactive, "tag_interactively", _pick_stand_in(seen)):
            path, text = self.setup("third", "", "2", *ROLES)
        run_dir = path.parent
        self.assertEqual(seen, [False])                     # the pick started with no manifest
        self.assertTrue(run_layout.manifest_exists(run_dir))
        self.assertEqual(run_record.read_record(run_dir)["tags_source"], run_record.TAGS_NEW)
        self.assertEqual(run_record.previous_run(self.project), "third")

        # The next run replicates the run made with new tags, not "prev".
        path4, text4 = self.setup("fourth", "", "", *ROLES)
        self.assertIn("Replicate the tags of third", text4)
        self.assertEqual(run_record.read_record(path4.parent)["tags_source"], "third")
        self.assertEqual(_bytes(path4.parent), _bytes(run_dir))

    def test_the_first_run_goes_straight_to_new_tags(self):
        bare = builder.make_project(Path(self._tmp.name), "empty")
        seen = []
        with mock.patch.object(interactive, "tag_interactively", _pick_stand_in(seen)), \
                typed("first", "", *ROLES) as (scripted, out):
            # no tags question: the answers after the name are the role questions
            path = setup_run.setup_run(bare)
        self.assertIn("starts with new tags", out.getvalue())
        self.assertEqual(seen, [False])
        self.assertEqual(run_record.read_record(path.parent)["tags_source"], run_record.TAGS_NEW)

    def test_stepping_back_from_the_tag_question_asks_the_name_again(self):
        path, _ = self.setup("first_try", "/b", "second", "", "", *ROLES)
        self.assertEqual(path.parent.name, "second")
        self.assertFalse(run_layout.run_root(self.project, "first_try").exists())

    def test_cancel_before_the_pick_leaves_nothing(self):
        before = sorted(os.listdir(run_layout.runs_dir(self.project)))
        for answers in (("x", "/q"), ("/q",), ("x", "")):
            with self.assertRaises(Exception):
                self.setup(*answers)
            self.assertEqual(sorted(os.listdir(run_layout.runs_dir(self.project))), before, answers)

    def test_cancel_after_the_pick_removes_the_half_made_run(self):
        before = sorted(os.listdir(run_layout.runs_dir(self.project)))
        seen = []
        for answers in (["third", "", "2", "/q"], ["third", "", "2", "1"], ["third", "", "2"]):
            with mock.patch.object(interactive, "tag_interactively", _pick_stand_in(seen)):
                with self.assertRaises(Exception):
                    self.setup(*answers)
            self.assertEqual(sorted(os.listdir(run_layout.runs_dir(self.project))), before, answers)
        self.assertEqual(len(seen), 3)        # the stand-in pick ran once per answer list
        self.assertEqual(cli_runs(self.project), ["prev"])


def cli_runs(project):
    with mock.patch.object(cli, "PROJECTS_DIR", Path(project).parent):
        return cli.list_runs(Path(project).name)


class EditBlockTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name), previous_run="r1")
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.before = _bytes(self.run_dir)

    def give_results(self):
        results = run_layout.results_dir(self.run_dir)
        results.mkdir(exist_ok=True)
        run_layout.ensure_parent(run_layout.frd_file(results, "proj_r1")).write_text("frd")

    def assertRefused(self, call):
        with self.assertRaises(PipelineError) as ctx:
            call()
        self.assertIn("This run has results. Create a new run", str(ctx.exception))
        self.assertEqual(_bytes(self.run_dir), self.before)

    def test_the_interactive_route(self):
        self.give_results()
        # No Gmsh window can ever open here: if the guard were missing, the call would reach
        # this stand-in and fail with a different message instead of waiting on a window.
        with mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: None):
            self.assertRefused(lambda: interactive.tag_interactively(self.project, self.run_dir))

    def test_the_interactive_route_goes_on_before_a_solve(self):
        with mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: None):
            with self.assertRaises(PipelineError) as ctx:
                interactive.tag_interactively(self.project, self.run_dir)
        self.assertNotIn("has results", str(ctx.exception))

    def test_the_coordinate_route(self):
        self.give_results()
        self.assertRefused(lambda: pick.main([str(self.project), "--run", "r1",
                                              "--tag", "FIXED_END=1", "--tag", "LOAD_FACE=2"]))
        os.remove(run_layout.frd_file(run_layout.results_dir(self.run_dir), "proj_r1"))
        run_layout.raw_dir(self.run_dir).rmdir()
        run_layout.results_dir(self.run_dir).rmdir()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pick.main([str(self.project), "--run", "r1",
                                        "--tag", "FIXED_END=1", "--tag", "LOAD_FACE=2"]), 0)

    def test_the_criteria_route(self):
        self.give_results()
        top = {"normal": [0, 0, 1], "tolerance_deg": 5}
        self.assertRefused(lambda: resolve.tag_by_criteria(
            self.project, self.run_dir, "TOP", 2, top))
        os.remove(run_layout.frd_file(run_layout.results_dir(self.run_dir), "proj_r1"))
        run_layout.raw_dir(self.run_dir).rmdir()
        run_layout.results_dir(self.run_dir).rmdir()
        resolve.tag_by_criteria(self.project, self.run_dir, "TOP", 2, top)
        self.assertIn(b'"TOP"', _bytes(self.run_dir))

    def test_untag(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent):
            self.give_results()
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli.untag("beamcopy", ["LOAD_FACE"], run="r1")
            self.assertEqual(code, 1)
            self.assertIn("This run has results. Create a new run", out.getvalue())
            self.assertEqual(_bytes(self.run_dir), self.before)
            os.remove(run_layout.frd_file(run_layout.results_dir(self.run_dir), "proj_r1"))
            run_layout.raw_dir(self.run_dir).rmdir()
            run_layout.results_dir(self.run_dir).rmdir()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.untag("beamcopy", ["LOAD_FACE"], run="r1"), 0)
            self.assertNotIn(b"LOAD_FACE", _bytes(self.run_dir))

    def test_listing_tags_is_allowed_with_results(self):
        self.give_results()
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(cli.untag("beamcopy", [], run="r1"), 0)


class PerRunStalenessTests(unittest.TestCase):
    def test_editing_the_tags_of_one_run_leaves_the_other_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.copy_run_to("run2")
            self.assertTrue(mesh_state.check_mesh_current(proj.project_dir, "run1")[0])
            self.assertTrue(mesh_state.check_mesh_current(proj.project_dir, "run2")[0])
            proj.manifest_tags["EXTRA"] = {"dim": 2, "members": []}
            proj._write_manifest()                          # an edit of run1's tags only
            ok1, reason = mesh_state.check_mesh_current(proj.project_dir, "run1")
            self.assertFalse(ok1)
            self.assertIn("tagged faces and edges changed", reason)
            self.assertTrue(mesh_state.check_mesh_current(proj.project_dir, "run2")[0])


class OtherRunCreatorsTests(unittest.TestCase):
    def test_convergence_children_copy_the_manifest_and_are_not_previous_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            from tests.test_convergence_exit_code import _make_project
            project = _make_project(Path(tmp))
            run_record.write_record(run_layout.run_root(project, BASE_RUN), run_record.KIND_NORMAL,
                                    tags_source=run_record.TAGS_NEW)
            _study(project, [5.0, 4.0], {})
            parent = run_layout.run_root(project, BASE_RUN)
            for size in ("5", "4"):
                child = run_layout.run_root(project, run_layout.child_ref(BASE_RUN, float(size)))
                self.assertEqual(_bytes(child), _bytes(parent))
                record = run_record.read_record(child)
                self.assertEqual((record["kind"], record["parent"], record["tags_source"]),
                                 ("convergence_child", BASE_RUN, BASE_RUN))
            self.assertEqual(run_record.previous_run(project), BASE_RUN)

    def test_copy_a_run_copies_the_manifest_and_records_its_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp), previous_run="src")
            result = copy_run.copy_run_files(project, "src", "dup", keep_mesh=False)
            self.assertTrue(result.ok, result.reason)
            self.assertEqual(_bytes(result.new_run_dir), _bytes(run_layout.run_root(project, "src")))
            record = run_record.read_record(result.new_run_dir)
            self.assertEqual((record["kind"], record["parent"], record["tags_source"]),
                             ("copy", "src", "src"))
            self.assertEqual(run_record.previous_run(project), "dup")

    def test_copy_a_run_without_tags_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp))
            builder.write_run(project, "old", tags=None)
            result = copy_run.copy_run_files(project, "old", "dup", keep_mesh=False)
            self.assertFalse(result.ok)
            self.assertIn("no tag manifest", result.reason)
            self.assertFalse(run_layout.run_root(project, "dup").exists())

    def test_a_validation_control_run_reads_no_tags(self):
        import inspect
        from postprocessing import validation
        source = inspect.getsource(validation._load_control_run_results)
        source += inspect.getsource(validation._load_control_run_element_size)
        self.assertNotIn("manifest", source)
        self.assertNotIn("tag_paths", source)


class HeadlessTests(unittest.TestCase):
    CONFIG = {"material": "ss304",
              "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
              "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}]}

    def test_setup_config_replicates_the_previous_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp), previous_run="prev")
            path = setup_config.write_run_from_config(project, "next", self.CONFIG)
            self.assertEqual(_bytes(path.parent), _bytes(run_layout.run_root(project, "prev")))
            record = run_record.read_record(path.parent)
            self.assertEqual((record["kind"], record["tags_source"]), ("normal", "prev"))

    def test_setup_config_without_a_previous_run_names_what_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp))
            with self.assertRaises(setup_config.ConfigRefused) as ctx:
                setup_config.write_run_from_config(project, "first", self.CONFIG)
            self.assertIn("no earlier run whose tags could be replicated", str(ctx.exception))
            self.assertFalse(run_layout.run_root(project, "first").exists())

    def test_the_command_line_exits_with_one(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            project = builder.make_project(Path(tmp))
            config = Path(tmp) / "c.json"
            config.write_text(json.dumps(self.CONFIG))
            done = subprocess.run(
                [sys.executable, "-m", "tagging.setup_run", str(project), "first",
                 "--config", str(config)],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
                cwd=str(builder.REPO), env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(done.returncode, 1)
            self.assertIn("no earlier run", done.stdout + done.stderr)


class MissingManifestTests(unittest.TestCase):
    """A run without its own manifest, or a project made in the old layout, stops with a
    clear message; no project-level file is ever read in its place."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = builder.make_project(Path(self._tmp.name))
        self.run_dir = builder.write_run(self.project, "old", tags=None)
        # the old layout: one manifest at the project level
        old = run_layout.setup_dir(self.project)                  # the OLD, project-level names: literal on purpose
        old.mkdir()
        (old / "tag_manifest.json").write_bytes(
            run_layout.manifest_file(builder.write_run(self.project, "donor")).read_bytes())

    def test_the_helper_names_the_problem(self):
        with self.assertRaises(PipelineError) as ctx:
            run_layout.require_manifest(self.run_dir)
        self.assertIn("has no tag manifest", str(ctx.exception))
        self.assertIn("Create a new run", str(ctx.exception))

    def test_a_solve_stops_clearly_and_does_not_use_the_project_file(self):
        with self.assertRaises(PipelineError) as ctx:
            run_module.run(self.project, "old", export_vtu=False, quiet=True)
        self.assertIn("no tag manifest", str(ctx.exception))

    def test_the_mesh_build_stops_clearly(self):
        with self.assertRaises(PipelineError) as ctx:
            tag_resolution.resolve_project_tags(None, self.run_dir, {"FIXED_END"})
        self.assertIn("no tag manifest", str(ctx.exception))

    def test_the_mesh_status_says_why(self):
        from meshing import mesh_run_state
        mesh_run_state.save_state(self.run_dir, "tet", 5.0, {"nodes": 1})
        run_layout.ensure_parent(run_layout.mesh_file(self.run_dir)).write_bytes(b"x")
        mesh_state.save_fingerprint(run_layout.mesh_file(self.run_dir), {"fingerprint_version": 1})
        ok, reason = mesh_state.check_mesh_current(self.project, "old")
        self.assertFalse(ok)
        self.assertIn("no tag manifest", reason)

    def test_the_menu_does_not_count_the_project_level_file(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.project.parent):
            self.assertTrue(cli.has_manifest("beamcopy"))      # the donor run has tags
            builder_run = run_layout.run_root(self.project, "donor")
            run_layout.manifest_file(builder_run).unlink()
            self.assertFalse(cli.has_manifest("beamcopy"))     # the project-level file is ignored

    def test_the_tag_commands_say_how_to_create_a_run_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = builder.make_project(Path(tmp))
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(cli.untag("beamcopy", []), 1)
                self.assertIn("has no runs yet", out.getvalue())
                self.assertIn("fea setup <project> <run> --config", out.getvalue())

    def test_a_new_project_gets_no_project_level_tag_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                    mock.patch.object(cli, "pick_and_copy_step_file", lambda folder: None), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(cli.new_project("fresh"), 0)
            self.assertEqual(sorted(p.name for p in (Path(tmp) / "fresh").iterdir()),
                             builder.project_entries())


if __name__ == "__main__":
    unittest.main()
