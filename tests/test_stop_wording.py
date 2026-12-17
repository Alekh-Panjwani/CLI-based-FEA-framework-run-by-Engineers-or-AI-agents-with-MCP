"""
G2.14.2.a: what a resource stop tells the user. The summary shows what the stop knows
(C1), option (c) names the real command or none (C4-C6), the footer claims no question
(C3), the node stop states its risk (C4). Everything is mocked: no solve is run.

Run with:
    python -m unittest tests.test_stop_wording -v
"""

import contextlib
import io
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import prompts, resource_policy as policy, run_layout, workspace
from tools import mesh_menu

from tests import _project_builder as beam
from tests._scripted import typed

GIB = 1024 ** 3
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]


def stop_text(reason, project_dir=None, run_name=None, mesher="tet"):
    try:
        if reason == "node_ceiling":
            policy.check_nodes(500_000, mesher, "linear", 64 * GIB, project_dir=project_dir,
                               run_name=run_name)
        else:
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10_000_000):   # memory stop alone
                policy.check_nodes(250_000, mesher, "linear", 8 * GIB, project_dir=project_dir,
                                   run_name=run_name)
    except policy.ResourceStop as exc:
        assert exc.reason == reason, exc.reason
        return str(exc), exc
    raise AssertionError("no stop")


class SummaryOnStopTests(unittest.TestCase):
    def _summary_after_stop(self, stop, mesher="tet"):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "preflight_for_run", side_effect=stop), \
                 mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop):
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            return run_layout.summary_file(run_layout.run_root(project, "r1")).read_text(
                encoding="utf-8")

    def test_c1_stop_shows_node_count_and_resource_check_tet(self):
        _, exc = stop_text("node_ceiling")
        text = self._summary_after_stop(exc)
        self.assertIn("Node count    : 500,000", text)
        self.assertIn("STOPPED (node_ceiling)", text)
        self.assertNotIn("Node count    : not reached", text)
        self.assertNotIn("Resource check:", text)                 # not the pass text of Preflight.summary()

    def test_c1_synthetic_hex_record(self):
        _, exc = stop_text("memory_budget", mesher="hex")
        text = self._summary_after_stop(exc)
        self.assertIn("Node count    : 250,000", text)
        self.assertIn("STOPPED (memory_budget): 250,000 nodes (hex)", text)

    def test_guard_stop_before_meshing_still_says_not_reached(self):
        exc = policy.ResourceStop("RAM BELOW THE REGISTERED MINIMUM.", reason="ram_minimum")
        text = self._summary_after_stop(exc)
        self.assertIn("Node count    : not reached", text)
        self.assertNotIn("STOPPED (", text)


class FooterTests(unittest.TestCase):
    def test_c3_footer_is_one_fixed_line_and_claims_no_question(self):
        for reason in ("node_ceiling", "memory_budget"):
            text, _ = stop_text(reason)
            self.assertIn("Exit code 3: NOT SOLVED. The decision is the user's.", text)
            self.assertIn("must not retry, change a limit or add an override until the user "
                          "has decided", text)
            self.assertNotIn("STOP AND ASK", text)
            self.assertNotIn("answers", text)
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(1, "tet", "linear", 1 * GIB)           # ram_minimum
        self.assertIn("NOT SOLVED. The decision is the user's.", str(ctx.exception))

    def test_guard_interactive_menu_still_asks(self):
        stop = {"reason": "node_ceiling", "detail": {"nodes": 500_000, "mesher": "tet",
                "kind": "linear", "ceiling": 120_000}}
        with mock.patch.object(cli, "execute", return_value=3), \
             mock.patch.object(cli, "read_resource_stop", return_value=stop), \
             mock.patch.object(prompts, "stdin_is_terminal", return_value=True), \
             typed("n") as (scripted, out):
            code = cli.run_with_resource_question("proj", "r1", ["a", "b"])
        self.assertEqual(code, 3)
        self.assertIn("Solve anyway?", scripted.prompts[0])
        self.assertIn("(provisional)", out.getvalue())               # C-8, cli.py Limit line


class OptionTests(unittest.TestCase):
    def test_c4_node_stop_risk_and_no_edit_advice(self):
        text, _ = stop_text("node_ceiling")
        for needed in ("swapping", "slowly", "crashing", "(provisional)"):
            self.assertIn(needed, text)
        self.assertNotIn("core/resource_policy.py", text)
        self.assertNotIn("python run.py", text)
        self.assertNotIn("PROJECT RUN", text)

    def test_c5_no_command_without_a_known_project(self):
        for reason in ("node_ceiling", "memory_budget"):
            text, _ = stop_text(reason)
            self.assertNotIn("--accept-resource-risk", text)
            self.assertIn("the override is recorded", text)

    def test_c5_no_command_outside_the_projects_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            elsewhere = Path(tmp) / "p"
            self.assertIsNone(policy.override_command(elsewhere, "r1", "node_ceiling"))

    def test_c5_command_quotes_names_with_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(workspace, "projects_dir", return_value=Path(tmp)):
                project = Path(tmp) / "My Proj"
                text, _ = stop_text("memory_budget", project, "run 1")
                self.assertIn('./fea run "My Proj" "run 1" --accept-resource-risk memory_budget',
                              text)
                self.assertIsNone(policy.override_command(project, "", "node_ceiling"))

    def test_c6_printed_command_parses_in_the_real_fea_and_run_parsers(self):
        with tempfile.TemporaryDirectory() as tmp:
            projects = Path(tmp)
            (projects / "My Proj").mkdir()
            (projects / "My Proj" / "project_config.py").write_text("", encoding="utf-8")
            mock.patch.object(run_layout, "list_runs", return_value=["run_01"]).start()
            self.addCleanup(mock.patch.stopall)
            for reason in ("node_ceiling", "memory_budget"):
                with mock.patch.object(workspace, "projects_dir", return_value=projects):
                    command = policy.override_command(projects / "My Proj", "run_01", reason)
                words = shlex.split(command)
                self.assertEqual(words[0], "./fea")
                captured = []
                with mock.patch.object(cli, "PROJECTS_DIR", projects), \
                     mock.patch.object(cli, "execute",
                                       side_effect=lambda s, a: captured.append((s, a)) or 0):
                    self.assertEqual(cli.main(words[1:]), 0)
                script, arguments = captured[0]
                self.assertEqual(script, "run.py")
                with mock.patch.object(run_module, "run", return_value=0) as run_mock:
                    run_module.main(arguments)
                kwargs = run_mock.call_args.kwargs
                self.assertEqual(kwargs["accept_resource_risk"], (reason,))
                self.assertEqual(kwargs["run_name"], "run_01")

    def test_run_py_passes_its_project_and_run_to_the_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(workspace, "projects_dir", return_value=project.parent), \
                 mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000), \
                 mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertIn(f"./fea run {project.name} r1 --accept-resource-risk node_ceiling",
                          str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
