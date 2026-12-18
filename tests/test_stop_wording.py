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
                               run_name=run_name, offer_override=True)
        else:
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10_000_000):   # memory stop alone
                policy.check_nodes(250_000, mesher, "linear", 8 * GIB, project_dir=project_dir,
                                   run_name=run_name, offer_override=True)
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
            self.assertIn("Exit code 3: NOT SOLVED. Report this stop and the options above to "
                          "the user.", text)                      # G2.26.2.a neutral footer
            self.assertIn("Do not retry or change a limit; choosing an option is the user's "
                          "step.", text)
            self.assertNotIn("STOP AND ASK", text)
            self.assertNotIn("answers", text)
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(1, "tet", "linear", 1 * GIB)           # ram_minimum
        self.assertIn("NOT SOLVED. Report this stop and the options above to the user.", str(ctx.exception))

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


# ---- G2.15.2.a: leftovers. No stop names a mechanism that does not exist; predicted-size
# stops (no caller can accept an override) offer no solve-anyway option. Text only: hex is a
# label (the wording does not depend on the mesher). ----
import io as _io
import subprocess as _subprocess
from contextlib import redirect_stderr, redirect_stdout

from tests.test_exit_three import mesh_cli_code
from tools import make_plastic_ld_benchmark as bench

BAD_ADVICE = ("resource_policy.py", ".py", "edit ", "in the code", "approve a")
NO_SETTING = "no setting or flag"


def _no_false_mechanism(case, text, scoped=None):
    """scoped None: other stops (RAM, time limit) keep the plain phrase; True: a check_nodes
    caller names its command (G2.14.2.a); False: check_nodes with no command, no claim."""
    for bad in BAD_ADVICE:
        case.assertNotIn(bad, text)
    if scoped is None:
        case.assertIn(NO_SETTING, text)
    elif scoped:
        case.assertIn(NO_SETTING + " of `fea ", text)
    else:
        case.assertNotIn(NO_SETTING, text)


def _solver_stop(reason):
    from solving import solve_runner

    class Model:
        ccx_path = "ccx"

        def __init__(self, folder):
            self.folder = folder

        def write_ccx_input_file(self):
            run_layout.ensure_parent(run_layout.inp_file(self.folder, "job")).write_text(
                "*HEADING\n", encoding="utf-8")

    stopped = _subprocess.CompletedProcess(args=[], returncode=-15, stdout="", stderr="")
    stopped.total_elapsed = 301.0
    stopped.stopped_reason = reason
    stopped.peak_rss_bytes = 5 * GIB
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
             mock.patch.object(solve_runner, "_run_with_elapsed_indicator", return_value=stopped):
            with mock.patch("sys.stdout"), unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
                solve_runner.solve(Model(folder), folder, "job", time_limit_s=300,
                                   memory_limit_bytes=4 * GIB)
    return str(ctx.exception), ctx.exception


class NoFalseMechanismTests(unittest.TestCase):
    def test_reasons_are_not_overridable_or_are_run_path_only(self):
        for reason in ("ram_minimum", "time_limit", "memory_exceeded"):
            self.assertNotIn(reason, policy.OVERRIDABLE_REASONS)     # C-4: text ties to this

    def test_ram_minimum(self):
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(1, "tet", "linear", 1 * GIB)
        text = str(ctx.exception)
        _no_false_mechanism(self, text)
        self.assertEqual(ctx.exception.reason, "ram_minimum")
        self.assertNotIn("override", text.split("Exit code 3")[0])

    def test_time_limit_and_memory_exceeded(self):
        text, exc = _solver_stop("time_limit")
        self.assertEqual(exc.reason, "time_limit")
        _no_false_mechanism(self, text)
        self.assertNotIn("approve", text)
        text, exc = _solver_stop("memory")
        self.assertEqual(exc.reason, "memory_exceeded")
        _no_false_mechanism(self, text)
        self.assertNotIn("larger fraction", text)

    def test_node_ceiling_and_memory_budget_run_path_tet_and_hex(self):
        for mesher in ("tet", "hex"):
            for reason in ("node_ceiling", "memory_budget"):
                text, exc = stop_text(reason, mesher=mesher)
                for bad in BAD_ADVICE + ("larger fraction",):
                    self.assertNotIn(bad, text)
                self.assertIn("no setting of `fea run` changes the", text)       # G2.17.2.a (G2.26.2.a wording): run path offers (c)
                self.assertNotIn(NO_SETTING, text)
                self.assertIn(f"({mesher}" if reason == "node_ceiling" else f"({mesher})", text)
                self.assertIn("solve anyway", text)               # run path keeps option (c)
                self.assertEqual(exc.reason, reason)


class PredictedStopsOfferNoOverrideTests(unittest.TestCase):
    def _assert_no_override(self, text, scoped=True):
        text = text.split("=\n")[-1]                  # drop the CLI banner and any warning noise
        self.assertNotIn("solve anyway", text)
        self.assertNotIn("override is recorded", text)
        self.assertNotIn("--accept-resource-risk", text)
        _no_false_mechanism(self, text, scoped)
        self.assertIn("(a)", text)
        self.assertIn("(b)", text)
        self.assertNotIn("(c)", text)

    def test_check_nodes_default_as_convergence_calls_it(self):
        for kwargs in ({"nodes": 500_000, "ram": 64 * GIB}, {"nodes": 250_000, "ram": 8 * GIB}):
            for mesher in ("tet", "hex"):
                with mock.patch.object(policy, "NODE_CEILING_LINEAR",
                                       100_000 if kwargs["nodes"] == 500_000 else 10_000_000):
                    with self.assertRaises(policy.ResourceStop) as ctx:
                        policy.check_nodes(kwargs["nodes"], mesher, "linear", kwargs["ram"],
                                           what="A mesh of 2 mm (predicted)")
                self._assert_no_override(str(ctx.exception), scoped=False)   # no command passed

    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_mesh_sizing_tet_check_nodes_after_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB), \
                 mock.patch.object(policy, "KIB_PER_NODE_TET", 1_000_000):
                code, err = mesh_cli_code([str(project), "r1", "--size", "10"])
            self.assertEqual(code, 3, err)
            self.assertIn("MEMORY BUDGET", err)
            self._assert_no_override(err)

    def test_mesh_sizing_tet_predicted_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10):
                code, err = mesh_cli_code([str(project), "r1", "--size", "10"])
            self.assertEqual(code, 3, err)
            self.assertIn("predicted", err)
            self._assert_no_override(err)

    def test_mesh_sizing_hex_predicted_refusal_and_guard(self):
        from meshing import mesh_sizing as sizing
        for patch in (mock.patch.object(policy, "NODE_CEILING_LINEAR", 10),
                      mock.patch.object(policy, "KIB_PER_NODE_HEX", 100_000_000)):
            with tempfile.TemporaryDirectory() as tmp:
                project = self._project(tmp)
                with patch, mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB):
                    code, err = mesh_cli_code([str(project), "r1", "--hex", "--size", "10"])
                self.assertEqual(code, 3, err)
                self._assert_no_override(err)

    def test_run_py_preflight_still_offers_override_with_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(workspace, "projects_dir", return_value=project.parent), \
                 mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000), mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            text = str(ctx.exception)
            self.assertIn("solve anyway", text)
            self.assertIn("--accept-resource-risk node_ceiling", text)
            self.assertIn("no setting of `fea run` changes the", text)       # G2.17.2.a (G2.26.2.a wording)
            self.assertNotIn(NO_SETTING, text)

    def test_run_py_preflight_outside_projects_folder_keeps_option_c_without_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 1000), mock.patch("sys.stdout"):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
            text = str(ctx.exception)
            self.assertIn("solve anyway", text)
            self.assertIn("the override is recorded", text)
            self.assertNotIn("--accept-resource-risk", text)


class BenchmarkToolLinesTests(unittest.TestCase):
    def test_mesh_stop_lines_say_no_user_is_asked(self):
        lines = []
        done = _subprocess.CompletedProcess(args=[], returncode=3,
                                            stdout="NODE CEILING EXCEEDED. x\n", stderr="")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(bench.subprocess, "run", return_value=done):
                stopped = bench.mesh_runs(Path(tmp), None, echo=lines.append)
        self.assertTrue(stopped)
        self.assertTrue(all(code == 3 for code in stopped.values()))
        joined = "\n".join(lines)
        self.assertIn("exit 3 (resource stop; NOT meshed)", joined)
        self.assertNotIn("user decides", joined)
        self.assertNotIn("asks the user", joined)

    def test_main_final_line_and_exit_code(self):
        out = _io.StringIO()
        with mock.patch.object(bench, "build_project"), \
             mock.patch.object(bench, "mesh_runs", return_value={"run_a": 3}), \
             mock.patch("core.workspace.projects_dir", return_value=Path("/nonexistent")), \
             redirect_stdout(out):
            code = bench.main(["--mesh"])
        self.assertEqual(code, 3)
        self.assertIn("NOT MESHED, stopped by the resource policy (exit 3): run_a", out.getvalue())
        self.assertNotIn("asks the user", out.getvalue())


if __name__ == "__main__":
    unittest.main()
