"""Every command a message prints works as printed: the hints name the run (tags live inside each run).

Run with:
    python -m unittest tests.test_hint_commands -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cli
from core import run_layout
from tagging import interactive, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_setup_step_back import STRAIGHT, SetupFixture


class UntagHintTests(unittest.TestCase):
    def untag(self, names):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        builder.make_project(Path(tmp.name), "proj", previous_run="r1")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp.name)), redirect_stdout(out):
            code = cli.untag("proj", names, "r1")
        return code, out.getvalue()

    def test_the_listing_names_the_run_in_the_remove_command(self):
        code, text = self.untag([])
        self.assertEqual(code, 0)
        self.assertIn("Remove one with:  fea untag proj <NAME> --run r1", text)

    def test_a_removal_names_the_run_in_the_check_command(self):
        code, text = self.untag(["LOAD_FACE"])
        self.assertEqual(code, 0)
        self.assertIn("Check them:  fea view proj r1 --tags", text)

    def test_removing_every_tag_names_the_run_in_the_retag_command(self):
        code, text = self.untag(["FIXED_END", "LOAD_FACE"])
        self.assertEqual(code, 1)
        self.assertIn("      fea tag proj --run r1\n", text)


class OtherHintTests(SetupFixture):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises the launch path
        # (Gmsh itself is stubbed), which FEA_NO_GUI now skips (G2.36.2.a).
        import os
        from unittest import mock as _mock
        _patch = _mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def test_the_usage_example_names_a_run(self):
        self.assertIn("  fea view le10 run_01 --tags\n", cli.USAGE)
        self.assertNotIn("fea view le10 --tags", cli.USAGE)

    def test_the_setup_summary_names_the_run_in_the_check_command(self):
        project = self.make_project()
        with typed(*STRAIGHT) as (scripted, out):
            setup_run.setup_run(project)
        self.assertIn("      fea view proj my_run --tags\n", out.getvalue())

    def test_the_tag_session_names_the_run_in_the_check_command(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name) / "proj"
        (project / "geometry").mkdir(parents=True)
        run_dir = run_layout.run_root(project, "r1")
        run_layout.setup_dir(run_dir).mkdir(parents=True)
        (project / "geometry" / "p.step").write_text("x")
        fake_model = SimpleNamespace(model=SimpleNamespace(getEntities=lambda dim: [(2, 1)]))
        with mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: "gmsh"), \
                mock.patch.object(interactive, "_stdin_is_terminal", lambda: True), \
                mock.patch("viewing.native_gmsh.launch", lambda *a: None), \
                mock.patch.object(interactive, "_write_tagging_geo", lambda *a, **k: None), \
                mock.patch.object(interactive, "_existing_group_lines", lambda *a: []), \
                mock.patch.object(interactive, "parse_physical_groups", lambda p: {"A": (2, [1])}), \
                mock.patch.object(interactive, "_describe", lambda n, e: n), \
                mock.patch("meshing.gmsh_import.import_step", lambda p: fake_model), \
                mock.patch("meshing.gmsh_import.finalize_gmsh", lambda: None), \
                mock.patch("tagging.fingerprint.compute_fingerprint", lambda *a: {"m": 1}), \
                mock.patch("tagging.fingerprint.make_entry", lambda dim, members: {"dim": dim}), \
                mock.patch("tagging.fingerprint.save_manifest", lambda *a, **k: None), \
                typed("") as (scripted, out):
            interactive.tag_interactively(project, run_dir)
        self.assertIn("      fea view proj r1 --tags\n", out.getvalue())


if __name__ == "__main__":
    unittest.main()
