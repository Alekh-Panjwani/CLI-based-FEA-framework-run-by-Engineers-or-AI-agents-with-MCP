"""Step 4 of the per-run tags work: the explicit headless tag setting, no orphan run folders,
no Gmsh window without a terminal, the leftover-folder rule, the run named explicitly, and the
record's kind.

Gmsh cannot open a window in a test: the pick is replaced by a stand-in where a flow would reach
it, and the one test of the real launch path replaces find_native_gmsh and the process launcher.

Run with:
    python -m unittest tests.test_step4_headless -v
"""

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import view as view_module
from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_state
from tagging import interactive, pick, resolve, run_record, setup_config, setup_run
from tests import _windows_skips
from tests import _project_builder as builder
from tests._scripted import typed

ROLES = ["1", "3", "2", "-300", "1", "1", "6", "1", "1", "1", "1"]   # ... through, gravity (no), material, symmetry, large deflection, strain (D2), write
BASE = {"material": "ss304",
        "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
        "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -200, 0]}]}
NEW = {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}}}


def tree(root: Path) -> list:
    """Everything under root as (relative path, kind), links not followed."""
    out = []
    for path in sorted(Path(root).rglob("*")):
        kind = "link" if path.is_symlink() else ("dir" if path.is_dir() else "file")
        out.append((str(path.relative_to(root)), kind))
    return out


def config(**extra):
    return dict(copy.deepcopy(BASE), **extra)


class _Tmp(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, project, run, cfg):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return setup_config.write_run_from_config(project, run, cfg)


class HeadlessTagSettingTests(_Tmp):
    def test_new_tags_create_a_complete_run_in_one_step(self):
        project = builder.geometry_only(self.root, "g")
        path = self.write(project, "first", config(tags=NEW))
        run_dir = path.parent
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()), builder.new_run_entries(run_dir))
        record = run_record.read_record(run_dir)
        self.assertEqual((record["kind"], record["tags_source"], record["sequence"]),
                         ("normal", "new", 1))
        self.assertEqual(run_record.previous_run(project), "first")
        self.assertEqual(sorted(p.name for p in project.iterdir()),
                         builder.project_entries())      # no staging folder left

    def test_the_manifest_equals_what_the_coordinate_route_builds(self):
        project = builder.geometry_only(self.root, "g")
        path = self.write(project, "first", config(tags=NEW))
        self.assertEqual(run_layout.manifest_file(path.parent).read_bytes(),
                         builder._built_manifest("beam").read_bytes())
        # and through the real command route on a run that exists
        other = builder.make_project(self.root, "h", previous_run="r1")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pick.main([str(other), "--run", "r1", "--tag", "FIXED_END=1",
                                        "--tag", "LOAD_FACE=2"]), 0)
        self.assertEqual(run_layout.manifest_file(run_layout.run_root(other, "r1")).read_bytes(),
                         run_layout.manifest_file(path.parent).read_bytes())

    def test_edge_tags_and_a_name_over_several_faces(self):
        project = builder.geometry_only(self.root, "g")
        tags = {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2], "SIDES": [3, 4]},
                        "edges": {"EDGE_A": [1]}}}
        path = self.write(project, "first", config(tags=tags))
        manifest = json.loads(run_layout.manifest_file(path.parent).read_text())
        self.assertEqual(sorted(manifest["tags"]), ["EDGE_A", "FIXED_END", "LOAD_FACE", "SIDES"])
        self.assertEqual(len(manifest["tags"]["SIDES"]["members"]), 2)
        self.assertEqual(manifest["tags"]["EDGE_A"]["dim"], 1)
        with redirect_stdout(io.StringIO()):                 # the same through the command
            other = builder.make_project(self.root, "h", previous_run="r1")
            pick.main([str(other), "--run", "r1", "--tag", "FIXED_END=1", "--tag", "LOAD_FACE=2",
                       "--tag", "SIDES=3,4", "--tag-edge", "EDGE_A=1"])
        self.assertEqual(run_layout.manifest_file(run_layout.run_root(other, "r1")).read_bytes(),
                         run_layout.manifest_file(path.parent).read_bytes())

    def test_explicit_new_beats_the_replicate_default_when_a_previous_run_exists(self):
        project = builder.make_project(self.root, "g", previous_run="prev")
        path = self.write(project, "second", config(tags=NEW))
        self.assertEqual(run_record.read_record(path.parent)["tags_source"], "new")

    def test_replicate_with_a_previous_run_succeeds_and_copies_the_bytes(self):
        project = builder.make_project(self.root, "g", previous_run="prev")
        for index, cfg in enumerate((config(tags="replicate"), config())):      # explicit, absent
            path = self.write(project, f"r{index}", cfg)
            self.assertEqual(run_record.read_record(path.parent)["tags_source"],
                             "prev" if index == 0 else "r0")
            self.assertEqual(run_layout.manifest_file(path.parent).read_bytes(),
                             run_layout.manifest_file(run_layout.run_root(project, "prev")).read_bytes())

    def test_replicate_with_none_refuses_and_names_the_headless_route(self):
        for cfg in (config(tags="replicate"), config()):
            project = builder.geometry_only(self.root, "g%d" % len(cfg))
            before = tree(project)
            with self.assertRaises(setup_config.ConfigRefused) as ctx:
                self.write(project, "first", cfg)
            self.assertIn("no earlier run whose tags could be replicated", str(ctx.exception))
            self.assertIn('"tags": {"new"', str(ctx.exception))
            self.assertEqual(tree(project), before)

    def test_invalid_settings_are_refused_all_at_once_and_write_nothing(self):
        cases = {
            "not replicate or new": ("other", 'must be "replicate" or'),
            "wrong key": ({"old": {}}, 'must be "replicate" or'),
            "empty new": ({"new": {}}, "at least one tag"),
            "empty faces": ({"new": {"faces": {}}}, "at least one tag"),
            "unknown key": ({"new": {"faces": {"A": [1]}, "solids": {}}}, "unknown key"),
            "faces not an object": ({"new": {"faces": [1]}}, "must be an object"),
            "a face that does not exist": (
                {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [99]}}}, "does not exist"),
            "an edge that does not exist": (
                {"new": {"faces": {"FIXED_END": [1], "LOAD_FACE": [2]}, "edges": {"E": [999]}}},
                "does not exist"),
            "a boolean is not a number": ({"new": {"faces": {"FIXED_END": [True]}}},
                                          "whole numbers from 1"),
            "a string is not a number": ({"new": {"faces": {"FIXED_END": ["1"]}}},
                                         "whole numbers from 1"),
            "zero": ({"new": {"faces": {"FIXED_END": [0]}}}, "whole numbers from 1"),
            "an empty list": ({"new": {"faces": {"FIXED_END": []}}}, "non-empty list"),
            "the same number twice": ({"new": {"faces": {"FIXED_END": [1, 1]}}},
                                      "more than once"),
            "the reserved name": ({"new": {"faces": {"body": [1]}}}, "reserved"),
            "one name for a face and an edge": (
                {"new": {"faces": {"A": [1]}, "edges": {"a": [1]}}}, "given more than once"),
            "a name with nothing usable": ({"new": {"faces": {"!!": [1]}}}, "cannot be used"),
        }
        for label, (tags, fragment) in cases.items():
            with self.subTest(label):
                project = builder.geometry_only(self.root, "g%d" % abs(hash(label)))
                before = tree(project)
                with self.assertRaises(setup_config.ConfigRefused) as ctx:
                    self.write(project, "first", config(tags=tags))
                self.assertIn(fragment, str(ctx.exception))
                self.assertEqual(tree(project), before)         # no run, no runs/, no staging

    def test_a_constraint_on_a_tag_that_is_not_among_the_new_tags_is_refused(self):
        project = builder.geometry_only(self.root, "g")
        cfg = config(tags={"new": {"faces": {"FIXED_END": [1]}}})
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            self.write(project, "first", cfg)
        self.assertIn("LOAD_FACE", str(ctx.exception))
        self.assertFalse(run_layout.runs_dir(project).exists())

    def test_every_problem_is_listed_at_once(self):
        project = builder.geometry_only(self.root, "g")
        cfg = config(tags={"new": {"faces": {"FIXED_END": [99]}}})
        cfg["material"] = "no_such_material"
        with self.assertRaises(setup_config.ConfigRefused) as ctx:
            self.write(project, "first", cfg)
        self.assertGreaterEqual(len(ctx.exception.problems), 2)

    def test_a_failure_at_any_point_of_the_creation_leaves_no_folder(self):
        for target in ("write_record", "remove_leftover_run_folder"):
            with self.subTest(target=target):
                project = builder.geometry_only(self.root, "g_" + target)
                with mock.patch.object(run_record, target, side_effect=RuntimeError("boom")), \
                        self.assertRaises(RuntimeError):
                    self.write(project, "first", config(tags=NEW))
                self.assertEqual(os.listdir(run_layout.runs_dir(project)), [])
                self.assertEqual(sorted(p.name for p in project.iterdir()),
                                 builder.project_entries())

    def test_a_failure_while_replicating_leaves_no_folder(self):
        project = builder.make_project(self.root, "g", previous_run="prev")
        with mock.patch.object(run_record, "replicate_manifest", side_effect=OSError("disk")), \
                self.assertRaises(OSError):
            self.write(project, "second", config())
        self.assertEqual(os.listdir(run_layout.runs_dir(project)), ["prev"])
        self.assertEqual(sorted(p.name for p in project.iterdir()),
                         builder.project_entries())

    def test_a_stale_staging_folder_of_an_interrupted_attempt_is_cleared(self):
        project = builder.geometry_only(self.root, "g")
        (project / ".creating_first").mkdir()
        (project / ".creating_first" / "junk.txt").write_text("x")
        self.write(project, "first", config(tags=NEW))
        self.assertFalse((project / ".creating_first").exists())

    def test_the_created_run_meshes_and_its_manifest_hash_matches(self):
        from tools import mesh_menu
        project = builder.geometry_only(self.root, "g")
        self.write(project, "first", config(tags=NEW))
        with redirect_stdout(io.StringIO()):
            mesh_menu.build_run_mesh(project, "first", "tet", 10.0)
        run_dir = run_layout.run_root(project, "first")
        inputs = json.loads(run_layout.mesh_inputs_file(run_dir).read_text())
        self.assertEqual(inputs["manifest_hash"],
                         mesh_state._hash_file(builder._built_manifest("beam")))
        self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.CURRENT)

    def test_exit_codes_and_messages_of_the_command(self):
        project = builder.geometry_only(self.root, "g")
        good = self.root / "good.json"
        good.write_text(json.dumps(config(tags=NEW)))
        bad = self.root / "bad.json"
        bad.write_text(json.dumps(config(tags={"new": {"faces": {"FIXED_END": [99]}}})))

        def command(name, file):
            return subprocess.run(
                [sys.executable, "-m", "tagging.setup_run", str(project), name, "--config", str(file)],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120,
                cwd=str(builder.REPO), env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

        refused = command("first", bad)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("REFUSED", refused.stdout + refused.stderr)
        self.assertFalse(run_layout.run_root(project, "first").exists())
        done = command("first", good)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("Written:", done.stdout)
        self.assertTrue(run_layout.config_file(run_layout.run_root(project, "first")).is_file())


class NoOrphanTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.project = builder.make_project(self.root, "p", previous_run="r1")
        self.runs_before = sorted(os.listdir(run_layout.runs_dir(self.project)))

    def assertRefusedWithoutAFolder(self, call, name="NEW"):
        with self.assertRaises(PipelineError) as ctx:
            call()
        text = str(ctx.exception)
        self.assertIn("does not exist as a complete run", text)
        self.assertIn("fea setup <project> <run> --config FILE.json", text)
        self.assertIn('"tags" setting', text)
        self.assertEqual(sorted(os.listdir(run_layout.runs_dir(self.project))), self.runs_before)
        self.assertFalse(run_layout.run_root(self.project, name).exists())

    def test_pick_refuses_a_run_that_does_not_exist(self):
        self.assertRefusedWithoutAFolder(lambda: pick.main(
            [str(self.project), "--run", "NEW", "--tag", "FIXED_END=1", "--tag", "LOAD_FACE=2"]))

    def test_resolve_refuses_a_run_that_does_not_exist(self):
        self.assertRefusedWithoutAFolder(lambda: resolve.main(
            [str(self.project), "--dim", "face", "--criteria",
             '{"normal": [1, 0, 0], "tolerance_deg": 5}', "--tag", "X", "--run", "NEW"]))

    def test_the_interactive_command_refuses_a_run_that_does_not_exist(self):
        self.assertRefusedWithoutAFolder(
            lambda: interactive.main([str(self.project), "--run", "NEW"]))

    def test_a_folder_that_is_only_a_leftover_is_not_a_run_either(self):
        run_layout.setup_dir(run_layout.run_root(self.project, "NEW")).mkdir(parents=True)
        before = tree(self.project)
        with self.assertRaises(PipelineError) as ctx:
            pick.main([str(self.project), "--run", "NEW", "--tag", "FIXED_END=1"])
        self.assertIn("does not exist as a complete run", str(ctx.exception))
        self.assertEqual(tree(self.project), before)

    def test_the_internal_call_behind_the_pick_still_works_on_a_new_folder(self):
        new = run_layout.run_root(self.project, "NEW")
        new.mkdir()
        with redirect_stdout(io.StringIO()):
            pick.record_tags(self.project, new, ["FIXED_END=1", "LOAD_FACE=2"], [])
        self.assertTrue(run_layout.manifest_exists(new))

    def test_list_stays_runnable_without_a_run_and_writes_nothing(self):
        before = tree(self.project)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(pick.main([str(self.project), "--list"]), 0)
        self.assertIn("FACE(S)", out.getvalue())
        self.assertEqual(tree(self.project), before)
        out = io.StringIO()
        with redirect_stdout(out):                           # and the plain listing, as the menu runs it
            self.assertEqual(pick.main([str(self.project), "--run", "r1"]), 0)
        self.assertIn("--run r1", out.getvalue())
        self.assertEqual(tree(self.project), before)

    def test_an_existing_run_is_still_taggable(self):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pick.main([str(self.project), "--run", "r1", "--tag", "FIXED_END=1",
                                        "--tag", "LOAD_FACE=2"]), 0)


class RunNamedExplicitlyTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.project = builder.make_project(self.root, "p", previous_run="r1")
        builder.write_run(self.project, "r2")

    def assertNamesTheRuns(self, text):
        self.assertIn("Name the run", text)
        self.assertIn("Runs of p: r1, r2.", text)

    def test_every_tag_command_requires_the_run(self):
        for label, call in (
            ("pick", lambda: pick.main([str(self.project), "--tag", "A=1"])),
            ("resolve", lambda: resolve.main([str(self.project), "--dim", "face", "--criteria",
                                              '{"size_min": 1}', "--tag", "X"])),
            ("interactive", lambda: interactive.main([str(self.project)])),
            ("view --tags", lambda: view_module.main([str(self.project), "--tags"])),
        ):
            with self.subTest(label), self.assertRaises(PipelineError) as ctx:
                call()
            self.assertNamesTheRuns(str(ctx.exception))

    def test_untag_requires_the_run_and_exits_non_zero(self):
        with mock.patch.object(cli, "PROJECTS_DIR", self.root):
            for names in (["X"], []):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(cli.untag("p", names), 1)
                self.assertNamesTheRuns(out.getvalue())

    def test_a_project_with_no_runs_says_how_to_create_one(self):
        empty = builder.geometry_only(self.root, "empty")
        with self.assertRaises(PipelineError) as ctx:
            interactive.main([str(empty)])
        self.assertIn("has no runs yet", str(ctx.exception))
        self.assertIn("fea setup <project> <run> --config FILE.json", str(ctx.exception))

    def test_the_command_line_sends_the_tag_command_to_the_right_tool(self):
        calls = []
        with mock.patch.object(cli, "PROJECTS_DIR", self.root), \
                mock.patch.object(cli, "execute_module",
                                  side_effect=lambda m, a: calls.append((m, a)) or 0):
            cli.main(["tag", "p"])
            cli.main(["tag", "p", "--run", "r1"])
            cli.main(["tag", "p", "--list"])
            cli.main(["tag", "p", "--run", "r1", "--tag", "A=1"])
            cli.main(["tag", "p", "--tag-edge", "E=1", "--run", "r1"])
        self.assertEqual(calls, [
            ("tagging.interactive", [str(self.root / "p")]),
            ("tagging.interactive", [str(self.root / "p"), "--run", "r1"]),
            ("tagging.pick", [str(self.root / "p"), "--list"]),
            ("tagging.pick", [str(self.root / "p"), "--run", "r1", "--tag", "A=1"]),
            ("tagging.pick", [str(self.root / "p"), "--tag-edge", "E=1", "--run", "r1"]),
        ])


class NonTerminalTests(_Tmp):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises the launch path
        # (Gmsh itself is stubbed), which FEA_NO_GUI now skips (G2.36.2.a).
        import os
        from unittest import mock as _mock
        _patch = _mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def test_the_pick_is_not_launched_without_a_terminal(self):
        project = builder.make_project(self.root, "p", previous_run="r1")
        run_dir = run_layout.run_root(project, "r1")
        before = tree(project)
        launched = []
        with mock.patch.object(interactive, "_stdin_is_terminal", lambda: False), \
                mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: Path("/x/gmsh")), \
                mock.patch("viewing.native_gmsh.launch", lambda *a: launched.append(a)), \
                self.assertRaises(PipelineError) as ctx:
            interactive.tag_interactively(project, run_dir)
        self.assertEqual(launched, [])
        self.assertIn("needs a terminal", str(ctx.exception))
        self.assertIn("fea setup <project> <run> --config FILE.json", str(ctx.exception))
        self.assertEqual(tree(project), before)

    def test_a_new_run_flow_without_a_terminal_leaves_no_folder(self):
        project = builder.geometry_only(self.root, "empty")
        from core import project_files
        project_files.ensure_project_files(project)
        launched = []
        with mock.patch.object(interactive, "_stdin_is_terminal", lambda: False), \
                mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: Path("/x/gmsh")), \
                mock.patch("viewing.native_gmsh.launch", lambda *a: launched.append(a)), \
                mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed("first") as (_, out), self.assertRaises(PipelineError) as ctx:
            setup_run.setup_run(project)
        self.assertEqual(launched, [])
        self.assertIn("needs a terminal", str(ctx.exception))
        self.assertEqual(os.listdir(run_layout.runs_dir(project)), [])

    def test_a_real_process_with_closed_input_launches_nothing(self):
        project = builder.geometry_only(self.root, "empty")
        from core import project_files
        project_files.ensure_project_files(project)
        code = textwrap.dedent(f"""
            import runpy, subprocess, sys
            from pathlib import Path
            launched = []
            class Spy:
                def __init__(self, *a, **k):
                    launched.append(a)
                    raise SystemExit(99)
            subprocess.Popen = Spy
            from viewing import native_gmsh
            native_gmsh.find_native_gmsh = lambda: Path("/x/gmsh")
            sys.argv = ["tagging.setup_run", {str(project)!r}, "first"]
            runpy.run_module("tagging.setup_run", run_name="__main__")
        """)
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=120, cwd=str(builder.REPO),
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("needs a terminal", done.stdout + done.stderr)
        self.assertNotEqual(done.returncode, 99)
        self.assertEqual(os.listdir(run_layout.runs_dir(project)), [])

    def test_the_check_is_only_a_terminal_test(self):
        class Closed:
            def isatty(self):
                raise ValueError("closed")
        for stdin, expected in ((None, False), (Closed(), False), (io.StringIO(), False)):
            with mock.patch.object(sys, "stdin", stdin):
                self.assertEqual(interactive._stdin_is_terminal(), expected)

        class Tty:
            def isatty(self):
                return True
        with mock.patch.object(sys, "stdin", Tty()):
            self.assertTrue(interactive._stdin_is_terminal())

    def test_no_platform_branch_in_the_check(self):
        source = Path(interactive.__file__).read_text(encoding="utf-8")
        body = source[source.index("def _stdin_is_terminal"):source.index("def tag_interactively")]
        self.assertNotIn("platform", body)


class LeftoverRuleTests(_Tmp):
    """A new run's name may be that of a folder holding nothing, or only a tagging folder: it is
    removed (one printed line), then the name is used. Anything else keeps the name taken."""

    REMOVABLE = {
        "an empty folder": lambda d: d.mkdir(),
        "an empty tagging folder": lambda d: run_layout.setup_dir(d).mkdir(parents=True),
        "a tagging folder with a manifest": lambda d: (
            run_layout.setup_dir(d).mkdir(parents=True),
            run_layout.ensure_parent(run_layout.manifest_file(d)).write_text("{}"),
            run_layout.ensure_parent(run_layout.tagging_geo_file(d)).write_text("x")),
    }
    KEPT = {
        "a run_config.py": lambda d: (d.mkdir(), run_layout.config_file(d).write_text("x")),
        "a run_meta.json": lambda d: (run_layout.setup_dir(d).mkdir(parents=True),
                                      run_layout.ensure_parent(run_layout.record_file(d)).write_text("{}")),
        "an empty results folder": lambda d: (run_layout.setup_dir(d).mkdir(parents=True),
                                              run_layout.results_dir(d).mkdir(exist_ok=True)),
        "a result file": lambda d: (run_layout.results_dir(d).mkdir(parents=True),
                                    run_layout.ensure_parent(run_layout.frd_file(run_layout.results_dir(d), "x")).write_text("x")),
        "an extra file next to tagging": lambda d: (run_layout.setup_dir(d).mkdir(parents=True),
                                                    (d / "notes.txt").write_text("x")),
        "a file named tagging": lambda d: (d.mkdir(), run_layout.setup_dir(d).write_text("x")),
        "a mesh file": lambda d: (run_layout.setup_dir(d).mkdir(parents=True),
                                  run_layout.ensure_parent(run_layout.mesh_file(d)).write_text("x")),
    }

    def project(self):
        self.count = getattr(self, "count", 0) + 1
        return builder.make_project(self.root, f"p{self.count}", previous_run="prev")

    def new_run(self, project, name):
        with mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed(name, "", "", *ROLES) as (_, out):
            setup_run.setup_run(project)
        return out.getvalue()

    def refused_run(self, project, name):
        with mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed(name, "/q") as (_, out), self.assertRaises(Exception):
            setup_run.setup_run(project)
        return out.getvalue()

    # ---- the interactive flow
    def test_interactive_removable(self):
        for label, make in self.REMOVABLE.items():
            with self.subTest(label):
                project = self.project()
                make(run_layout.run_root(project, "first"))
                text = self.new_run(project, "first")
                self.assertEqual(text.count("Removed the leftover folder runs/first"), 1)
                self.assertTrue(run_layout.config_file(run_layout.run_root(project, "first")).is_file())
                first = run_layout.run_root(project, "first")
                self.assertEqual(sorted(p.name for p in first.iterdir()), builder.new_run_entries(first))

    def test_interactive_kept(self):
        for label, make in self.KEPT.items():
            with self.subTest(label):
                project = self.project()
                make(run_layout.run_root(project, "first"))
                before = tree(project)
                text = self.refused_run(project, "first")
                self.assertIn("already exists", text)
                self.assertNotIn("Removed the leftover", text)
                self.assertEqual(tree(project), before)

    @_windows_skips.skip_without_symlinks
    def test_interactive_a_symbolic_link_is_never_removed(self):
        project = self.project()
        elsewhere = self.root / "elsewhere"
        run_layout.setup_dir(elsewhere).mkdir(parents=True)
        (run_layout.setup_dir(elsewhere) / "keep.txt").write_text("x")
        run_layout.run_root(project, "first").symlink_to(elsewhere, target_is_directory=True)
        before, outside = tree(project), tree(elsewhere)
        text = self.refused_run(project, "first")
        self.assertNotIn("Removed the leftover", text)
        self.assertEqual(tree(project), before)
        self.assertEqual(tree(elsewhere), outside)
        self.assertTrue(run_layout.run_root(project, "first").is_symlink())

    def test_a_cancel_before_the_folder_is_made_deletes_nothing(self):
        project = self.project()
        run_layout.setup_dir(run_layout.run_root(project, "first")).mkdir(parents=True)
        before = tree(project)
        for answers in (("first", "/q"), ("first", "", "", "/q"), ("first",)):
            with mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                    typed(*answers), self.assertRaises(Exception):
                setup_run.setup_run(project)
            self.assertEqual(tree(project), before, answers)

    def test_a_leftover_name_is_offered_by_no_existing_name_check(self):
        project = self.project()
        run_layout.run_root(project, "first").mkdir()
        run_layout.setup_dir(run_layout.run_root(project, "taken")).mkdir(parents=True)
        run_layout.config_file(run_layout.run_root(project, "taken")).write_text("x")
        self.assertEqual(sorted(run_record.taken_run_names(project)), ["prev", "taken"])

    def test_a_new_tags_pick_removes_the_leftover_before_the_folder_is_made(self):
        project = self.project()
        run_layout.setup_dir(run_layout.run_root(project, "third")).mkdir(parents=True)
        (run_layout.setup_dir(run_layout.run_root(project, "third")) / "old.json").write_text("{}")
        seen = []

        def stand_in(project_dir, run_dir):
            seen.append(sorted(p.name for p in Path(run_dir).iterdir()))
            with redirect_stdout(io.StringIO()):
                pick.record_tags(project_dir, run_dir, ["FIXED_END=1", "LOAD_FACE=2"], [])

        with mock.patch.object(interactive, "tag_interactively", stand_in), \
                mock.patch("viewing.gmsh_viewer.view_geometry", lambda *a, **k: None), \
                typed("third", "", "2", *ROLES) as (_, out):
            setup_run.setup_run(project)
        self.assertEqual(seen, [[]])                        # the old tagging folder is gone
        self.assertIn("Removed the leftover folder runs/third", out.getvalue())
        self.assertFalse((run_layout.setup_dir(run_layout.run_root(project, "third")) / "old.json").exists())

    # ---- the headless route
    def test_headless_removable(self):
        for label, make in self.REMOVABLE.items():
            with self.subTest(label):
                project = self.project()
                make(run_layout.run_root(project, "first"))
                out = io.StringIO()
                with redirect_stdout(out):
                    setup_config.write_run_from_config(project, "first", config())
                self.assertEqual(out.getvalue().count("Removed the leftover folder runs/first"), 1)
                first = run_layout.run_root(project, "first")
                self.assertEqual(sorted(p.name for p in first.iterdir()), builder.new_run_entries(first))

    def test_headless_kept(self):
        for label, make in self.KEPT.items():
            with self.subTest(label):
                project = self.project()
                make(run_layout.run_root(project, "first"))
                before = tree(project)
                with self.assertRaises(setup_config.ConfigRefused) as ctx:
                    self.write(project, "first", config())
                self.assertIn("already exists", str(ctx.exception))
                self.assertEqual(tree(project), before)

    @_windows_skips.skip_without_symlinks
    def test_headless_a_symbolic_link_is_never_removed(self):
        project = self.project()
        elsewhere = self.root / "elsewhere"
        run_layout.setup_dir(elsewhere).mkdir(parents=True)
        run_layout.run_root(project, "first").symlink_to(elsewhere, target_is_directory=True)
        before, outside = tree(project), tree(elsewhere)
        with self.assertRaises(setup_config.ConfigRefused):
            self.write(project, "first", config())
        self.assertEqual(tree(project), before)
        self.assertEqual(tree(elsewhere), outside)

    def test_headless_a_refused_configuration_leaves_the_leftover_alone(self):
        project = self.project()
        run_layout.setup_dir(run_layout.run_root(project, "first")).mkdir(parents=True)
        before = tree(project)
        with self.assertRaises(setup_config.ConfigRefused):
            self.write(project, "first", config(material="no_such_material"))
        self.assertEqual(tree(project), before)

    def test_the_removal_stays_inside_the_runs_folder(self):
        project = self.project()
        with mock.patch.object(run_record, "remove_tree") as remover:
            run_layout.run_root(project, "first").mkdir()
            run_record.remove_leftover_run_folder(project, "first", say=lambda line: None)
        args, kwargs = remover.call_args
        self.assertEqual(Path(kwargs["allowed_root"]), run_layout.runs_dir(project))

    def test_the_shared_function_is_the_only_copy(self):
        for module in (setup_run, setup_config):
            source = Path(module.__file__).read_text(encoding="utf-8")
            self.assertIn("remove_leftover_run_folder", source)
            self.assertNotIn('"tagging"', source)      # no second copy of the rule


class KindRuleTests(_Tmp):
    WARNING = ("Note: run 'bad' has an unreadable or invalid run record and is not offered as a tag "
               "source.")

    def project_with(self, body):
        self.count = getattr(self, "count", 0) + 1
        project = builder.make_project(self.root, f"p{self.count}", previous_run="good")
        builder.write_run(project, "bad")
        run_layout.ensure_parent(run_layout.record_file(run_layout.run_root(project, "bad"))).write_text(body)
        return project

    def test_a_kind_that_is_not_a_string_is_invalid_and_warned_about_once(self):
        for label, kind in (("number", "5"), ("list", '["normal"]'), ("null", "null"),
                            ("object", "{}"), ("true", "true")):
            with self.subTest(label):
                project = self.project_with('{"sequence": 9, "kind": %s}' % kind)
                lines = []
                self.assertEqual(run_record.previous_run(project, warn=lines.append), "good")
                self.assertEqual(lines, [self.WARNING])
                self.assertIsNone(run_record.read_record(run_layout.run_root(project, "bad")))

    def test_a_record_without_a_kind_is_invalid(self):
        project = self.project_with('{"sequence": 9}')
        lines = []
        self.assertEqual(run_record.previous_run(project, warn=lines.append), "good")
        self.assertEqual(lines, [self.WARNING])

    def test_valid_records_are_unchanged_and_print_nothing(self):
        project = builder.make_project(self.root, "ok", previous_run="good")
        builder.write_run(project, "later")
        lines = []
        self.assertEqual(run_record.previous_run(project, warn=lines.append), "later")
        self.assertEqual(lines, [])

    def test_an_unknown_string_kind_is_an_invalid_record(self):
        # Like every other invalid record: one warning line, the run is skipped and not offered
        # as a tag source. (Before 2026-10-09 it was a valid record that was silently skipped.)
        project = self.project_with('{"sequence": 9, "kind": "banana"}')
        lines = []
        self.assertEqual(run_record.previous_run(project, warn=lines.append), "good")
        self.assertEqual(lines, [self.WARNING])
        self.assertIsNone(run_record.read_record(run_layout.run_root(project, "bad")))

    def test_the_known_kinds_are_listed_in_one_place_and_all_are_valid(self):
        self.assertEqual(set(run_record.KNOWN_KINDS), {"normal", "copy", "convergence_child"})
        self.assertEqual(len(run_record.KNOWN_KINDS), 3)
        for kind in run_record.KNOWN_KINDS:
            with self.subTest(kind):
                project = self.project_with('{"sequence": 9, "kind": "%s"}' % kind)
                lines = []
                run_record.previous_run(project, warn=lines.append)
                self.assertEqual(lines, [])
                self.assertEqual(run_record.read_record(run_layout.run_root(project, "bad"))["kind"], kind)

    def test_only_normal_and_copy_runs_are_tag_sources_the_child_kind_is_valid_but_skipped(self):
        for kind, expected in (("normal", "bad"), ("copy", "bad"), ("convergence_child", "good")):
            with self.subTest(kind):
                project = self.project_with('{"sequence": 9, "kind": "%s"}' % kind)
                lines = []
                self.assertEqual(run_record.previous_run(project, warn=lines.append), expected)
                self.assertEqual(lines, [])

    def test_no_second_list_of_kinds_exists_in_production_code(self):
        root = Path(run_record.__file__).resolve().parent.parent
        sources = list(root.glob("*.py"))
        for package in ("core", "tagging", "meshing", "solving", "postprocessing", "tools",
                        "viewing"):
            sources += (root / package).rglob("*.py")
        offenders = [str(path.relative_to(root)) for path in sources
                     if path.name != "run_record.py"
                     and '"convergence_child"' in path.read_text(encoding="utf-8")
                     and '"copy"' in path.read_text(encoding="utf-8")]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
