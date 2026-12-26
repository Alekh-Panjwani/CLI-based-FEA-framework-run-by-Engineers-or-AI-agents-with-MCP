"""
GM.1.2.a: pure --json on `fea list`, `fea summary` and `fea check`.

No real solve runs: the solver is faked (_solve_once / check_solver_available) or is a tiny shell
script that exits non-zero. Every --json case must give ONE JSON object and nothing else on stdout.
The human output of the same commands is compared by sha256 with tests/golden_gm12a_human.json,
captured at commit 55abf1d before any --json code existed.

Run with:
    python -m unittest tests.test_json_surface_gm12a -v
"""

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import run_layout
from core.logging_setup import PipelineError
from tools import check_solver_determinism as tool

from tests import _gm12a_cases as cases

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = json.loads((Path(__file__).parent / "golden_gm12a_human.json").read_text(encoding="utf-8"))


def child_body(code):
    """The stdout of a fake check child that ended with `code`: one body of command check."""
    status = {0: "deterministic", 1: "error", 2: "non_deterministic"}[code]
    return (json.dumps({"command": "check", "status": status, "exit_code": code}) + "\n").encode()


def cli_call(root, argv, child_returncode=0, child_stdout=b""):
    out = io.StringIO()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(list(command[1:]))
        return mock.Mock(returncode=child_returncode, stdout=child_stdout)

    with mock.patch.object(cli, "PROJECTS_DIR", Path(root)), \
            mock.patch.object(cli.subprocess, "run", side_effect=fake_run), \
            contextlib.redirect_stdout(out):
        code = cli.main(argv)
    return code, out.getvalue(), calls


def only_json(testcase, text):
    """json.loads of the WHOLE text: nothing before, nothing after."""
    body = json.loads(text)
    testcase.assertIsInstance(body, dict)
    return body


class FixtureMixin:
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = cases.build_fixture(Path(self._tmp.name) / "projects")


class HumanOutputUnchangedTests(unittest.TestCase):
    """Byte-identical to the outputs captured at 55abf1d (sha256 of stdout and stderr, exit code)."""

    def test_every_saved_human_case(self):
        got = cases.human_cases()
        self.assertEqual(sorted(got), sorted(GOLDEN))
        for name, case in got.items():
            with self.subTest(name):
                self.assertEqual(case["code"], GOLDEN[name]["code"])
                self.assertEqual(cases.digest(case["stdout"]), GOLDEN[name]["stdout_sha256"], case["stdout"])
                self.assertEqual(cases.digest(case["stderr"]), GOLDEN[name]["stderr_sha256"], case["stderr"])

    def test_banner_kept_for_check_without_json_and_for_other_modules(self):
        for module in ("tools.check_solver_determinism", "tools.convergence", "tools.mesh_cli"):
            out = io.StringIO()
            with mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                    contextlib.redirect_stdout(out):
                cli.execute_module(module, ["projects/p", "r1"])
            self.assertIn(f"$ python -m {module} projects/p r1", out.getvalue())

    def test_banner_dropped_only_for_check_with_json(self):
        out = io.StringIO()
        done = mock.Mock(returncode=0, stdout=child_body(0))
        with mock.patch.object(cli.subprocess, "run", return_value=done), \
                contextlib.redirect_stdout(out):
            cli.execute_module("tools.check_solver_determinism", ["projects/p", "r1", "--json"])
            cli.execute_module("tools.presolve_check", ["projects/p", "r1"])
        self.assertNotIn("check_solver_determinism", out.getvalue())
        self.assertIn("tools.presolve_check", out.getvalue())

    def test_banner_dropped_for_convergence_with_json(self):
        # GM.20.2.b: the converge command with --json goes through the safety net and prints no banner
        # (until then tools.convergence with --json kept its banner, and this file pinned that).
        out = io.StringIO()
        done = subprocess.CompletedProcess(["x"], 0, stdout=b"")
        with mock.patch.object(cli.subprocess, "run", return_value=done), \
                contextlib.redirect_stdout(out):
            cli.execute_module("tools.convergence", ["projects/p", "r1", "--json"])
        self.assertNotIn("$ python", out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["command"], "converge")

    def test_child_argv_without_json_is_exactly_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = cases.build_fixture(Path(tmp) / "projects")
            _, _, calls = cli_call(root, ["check", "alpha", "r1"])
        self.assertEqual(calls, [["-m", "tools.check_solver_determinism", str(root / "alpha"), "r1"]])


class ListJsonTests(FixtureMixin, unittest.TestCase):
    def test_ok_body_and_marks_equal_the_human_helpers(self):
        code, out, _ = cli_call(self.root, ["list", "--json"])
        body = only_json(self, out)
        self.assertEqual(code, 0)
        self.assertEqual((body["command"], body["status"], body["exit_code"]), ("list", "ok", 0))
        self.assertEqual(body["projects_dir"], str(self.root))
        names = [p["name"] for p in body["projects"]]
        self.assertEqual(names, ["alpha", "beta", "gamma"])      # delta has no project_config.py
        alpha, beta, gamma = body["projects"]
        # G5.1.2.d3: each run also carries analysis_type and analysis_type_error; the fixture's
        # run_config.py files (tests/_project_builder.py) hold no ANALYSIS, so every run is static.
        static = {"analysis_type": "static", "analysis_type_error": None}
        self.assertEqual(alpha["runs"], [{"name": "r1", "marks": ["solved", "summary", "report"], **static},
                                         {"name": "r2", "marks": [], **static}])
        self.assertEqual((beta["has_geometry"], beta["has_manifest"], beta["runs"]), (False, False, []))
        self.assertEqual((alpha["has_geometry"], alpha["has_manifest"]), (True, True))
        self.assertEqual(gamma["runs"], [{"name": "only", "marks": [], **static}])
        self.assertEqual([list(run) for run in alpha["runs"]],
                         [["name", "marks", "analysis_type", "analysis_type_error"]] * 2)

    def test_no_projects_exit_1_status_no_projects(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = cli_call(tmp, ["list", "--json"])
        body = only_json(self, out)
        self.assertEqual((code, body["status"], body["exit_code"], body["projects"]),
                         (1, "no_projects", 1, []))

    def test_typo_flag_stays_human(self):
        code, out, _ = cli_call(self.root, ["list", "--josn"])
        self.assertEqual(code, 0)
        self.assertIn("alpha", out)
        with self.assertRaises(ValueError):
            json.loads(out)


class SummaryJsonTests(FixtureMixin, unittest.TestCase):
    def call(self, *argv):
        code, out, _ = cli_call(self.root, ["summary", *argv])
        return code, only_json(self, out)

    def test_ok_text_is_verbatim_file_bytes(self):
        code, body = self.call("alpha", "r1", "--json")
        path = run_layout.summary_file(run_layout.run_root(self.root / "alpha", "r1"))
        self.assertEqual((code, body["status"], body["exit_code"]), (0, "ok", 0))
        self.assertEqual(body["summary_text"], path.read_bytes().decode("utf-8"))
        self.assertTrue(body["summary_text"].endswith("\n\n\n"))     # nothing stripped
        self.assertEqual((body["project"], body["run"], body["summary_path"]), ("alpha", "r1", str(path)))

    def test_json_flag_position_does_not_matter(self):
        self.assertEqual(self.call("--json", "alpha", "r1")[1], self.call("alpha", "--json", "r1")[1])

    def test_failures_have_distinct_statuses(self):
        cases_ = {
            ("alpha", "--json"): ("ambiguous_run", 1),             # two runs, none named
            ("alpha", "nosuch", "--json"): ("unknown_run", 1),
            ("gamma", "--json"): ("no_summary", 1),                # one run, no summary file
            ("nosuchproj", "--json"): ("unknown_project", 1),
            ("alpha", "r1", "extra", "--json"): ("usage_error", 2),
            ("--json",): ("unknown_project", 1),
        }
        for argv, (status, exit_code) in cases_.items():
            with self.subTest(argv):
                code, body = self.call(*argv)
                self.assertEqual((body["status"], body["exit_code"], code), (status, exit_code, exit_code))
                self.assertIsNone(body["summary_text"])
                self.assertTrue(body["message"])

    def test_ambiguous_and_unknown_share_exit_1_but_not_status(self):
        a = self.call("alpha", "--json")[1]
        b = self.call("alpha", "nosuch", "--json")[1]
        self.assertEqual((a["exit_code"], b["exit_code"]), (1, 1))
        self.assertNotEqual(a["status"], b["status"])
        self.assertEqual(a["runs"], ["r1", "r2"])


class CheckWrapperJsonTests(FixtureMixin, unittest.TestCase):
    def test_json_is_forwarded_and_banner_is_quiet(self):
        code, out, calls = cli_call(self.root, ["check", "alpha", "r1", "--json", "--trials", "2"], 2,
                                    child_body(2))
        self.assertEqual((code, out), (2, child_body(2).decode()))   # child's body and code kept, no banner
        self.assertEqual(calls, [["-m", "tools.check_solver_determinism", str(self.root / "alpha"), "r1",
                                  "--json", "--trials", "2"]])

    def test_run_derived_when_exactly_one_solved_run(self):
        _, out, calls = cli_call(self.root, ["check", "alpha", "--json"], child_stdout=child_body(0))
        self.assertEqual(out, child_body(0).decode())
        self.assertEqual(calls[0][-2:], ["r1", "--json"])

    def test_no_solved_run_and_several_solved_runs_are_json(self):
        code, out, calls = cli_call(self.root, ["check", "gamma", "--json"])
        body = only_json(self, out)
        self.assertEqual((code, body["status"], body["exit_code"], body["read_only"], body["solves_run"]),
                         (1, "no_solved_run", 1, False, 0))
        self.assertEqual(calls, [])
        with mock.patch.object(cli, "has_results", return_value=True):
            code, out, calls = cli_call(self.root, ["check", "alpha", "--json"])
        body = only_json(self, out)
        self.assertEqual((code, body["status"], body["runs"]), (1, "ambiguous_run", ["r1", "r2"]))
        self.assertEqual(calls, [])

    def test_unknown_and_missing_project_are_json_and_start_nothing(self):
        for argv in (["check", "nosuchproj", "--json"], ["check", "--json"]):
            with self.subTest(argv):
                code, out, calls = cli_call(self.root, argv)
                body = only_json(self, out)
                self.assertEqual((code, body["status"], body["solves_run"], body["trial_folders_left"]),
                                 (1, "unknown_project", 0, []))
                self.assertEqual(calls, [])

    def test_exit_code_of_the_check_is_the_exit_code_of_the_wrapper(self):
        for child in (0, 1, 2):
            self.assertEqual(cli_call(self.root, ["check", "alpha", "r1", "--json"], child,
                                      child_body(child))[0], child)


def _displacement(scale=1.0, n=4):
    return np.arange(n * 3, dtype=float).reshape(n, 3) * scale


class ToolJsonTests(FixtureMixin, unittest.TestCase):
    """tools.check_solver_determinism.main(--json) in process; only the solver is faked."""

    def setUp(self):
        super().setUp()
        self.run_root = run_layout.run_root(self.root / "alpha", "r1")
        self.inp = run_layout.inp_file(run_layout.results_dir(self.run_root), "job")
        self.inp.write_text("*NODE\n", encoding="utf-8")

    def run_tool(self, argv, solve=None, available=True):
        out, err = io.StringIO(), io.StringIO()
        fake_available = mock.Mock(return_value="/fake/ccx") if available else \
            mock.Mock(side_effect=PipelineError("CalculiX executable 'ccx' was not found."))
        patches = [mock.patch.object(tool, "check_solver_available", fake_available)]
        if solve is not None:
            patches.append(mock.patch.object(tool, "_solve_once", side_effect=solve))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(sys, "stdout", out))
            stack.enter_context(mock.patch.object(sys, "stderr", err))
            code = tool.main([str(self.root / "alpha"), "r1", *argv])
        return code, only_json(self, out.getvalue()), err.getvalue()

    @staticmethod
    def same(inp, threads, trial, pin_solver=True):
        print("SENTINEL-STDOUT-FROM-SOLVER")
        import logging
        logging.getLogger("x").critical("SENTINEL-LOG-LINE")
        return {"displacement": _displacement(), "max_magnitude": 1.0}

    def test_deterministic_is_one_object_and_all_noise_goes_to_stderr(self):
        code, body, err = self.run_tool(["--json", "--threads", "2", "--trials", "3"], solve=self.same)
        self.assertEqual((code, body["status"], body["exit_code"]), (0, "deterministic", 0))
        self.assertIs(body["read_only"], False)
        self.assertEqual((body["mode"], body["solves_run"], body["trials"]), ("pinned", 3, 3))
        self.assertEqual(body["results"][0]["threads"], 2)
        self.assertIs(body["results"][0]["deterministic"], True)
        self.assertEqual(body["trial_folders_left"], [])
        self.assertEqual(body["solver"], "/fake/ccx")
        self.assertNotIn("describes_real_runs", body)
        self.assertIn("SENTINEL-STDOUT-FROM-SOLVER", err)   # went to stderr, not lost
        self.assertIn("SENTINEL-LOG-LINE", err)
        self.assertIn("thread(s)", err)             # the ticker

    def test_non_deterministic_exit_2(self):
        calls = []

        def solve(inp, threads, trial, pin_solver=True):
            calls.append(trial)
            return {"displacement": _displacement(1.0 + 0.001 * trial), "max_magnitude": 1.0 + trial}

        code, body, _ = self.run_tool(["--json", "--threads", "2", "--trials", "3"], solve=solve)
        self.assertEqual((code, body["status"], body["exit_code"]), (2, "non_deterministic", 2))
        self.assertEqual((body["unsafe_threads"], body["safe_threads"], body["solves_run"]), ([2], [], 3))
        self.assertGreater(body["results"][0]["max_deviation"], 0)

    def test_sweep_mixed_results_one_entry_per_thread_count(self):
        def solve(inp, threads, trial, pin_solver=True):
            wobble = 0.01 * trial if threads == 4 else 0.0
            return {"displacement": _displacement(1.0 + wobble), "max_magnitude": 1.0}

        code, body, _ = self.run_tool(["--json", "--sweep", "--trials", "2"], solve=solve)
        self.assertEqual((code, body["status"], body["mode"]), (2, "non_deterministic", "sweep"))
        self.assertEqual([r["threads"] for r in body["results"]], [1, 2, 4, 8])
        self.assertEqual([r["deterministic"] for r in body["results"]], [True, True, False, True])
        self.assertEqual((body["safe_threads"], body["unsafe_threads"], body["solves_run"]),
                         ([1, 2, 8], [4], 8))

    def test_unpinned_says_it_does_not_describe_real_runs(self):
        seen = []

        def solve(inp, threads, trial, pin_solver=True):
            seen.append(pin_solver)
            return self.same(inp, threads, trial)

        _, body, _ = self.run_tool(["--json", "--unpinned", "--trials", "1"], solve=solve)
        self.assertEqual((body["mode"], body["describes_real_runs"], body["pinned"]), ("unpinned", False, False))
        self.assertEqual(seen, [False])

    def test_usage_error_exit_2_differs_from_non_deterministic_by_status(self):
        code, body, _ = self.run_tool(["--json", "--trials", "many"])
        self.assertEqual((code, body["status"], body["solves_run"], body["results"]), (2, "usage_error", 0, []))
        self.assertTrue(body["message"])
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main(["--json"])                  # project and run missing
        self.assertEqual((code, only_json(self, out.getvalue())["status"]), (2, "usage_error"))

    def test_help_is_json_too(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main(["--json", "--help"])
        self.assertEqual((code, only_json(self, out.getvalue())["status"]), (0, "help"))
        self.assertIn("usage", err.getvalue().lower())

    def test_error_mid_trial_reports_the_folder_that_exists_on_disk(self):
        def solve(inp, threads, trial, pin_solver=True):
            if trial == 1:
                (inp.parent / f"_determinism_trial_{trial}").mkdir()
                raise PipelineError("Trial 1 exited with status 3.")
            return {"displacement": _displacement(), "max_magnitude": 1.0}

        code, body, _ = self.run_tool(["--json", "--threads", "1", "--trials", "3"], solve=solve)
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1))
        self.assertEqual(body["solves_run"], 2)
        self.assertEqual(body["trial_folders_left"], [str(self.inp.parent.resolve() / "_determinism_trial_1")])
        self.assertTrue(Path(body["trial_folders_left"][0]).is_dir())
        self.assertIn("exited with status 3", body["message"])
        self.assertEqual(body["results"], [])               # the unfinished thread count is not claimed

    def test_error_without_any_solve_claims_no_folder(self):
        for label, kwargs in (("no solver", dict(available=False)),):
            with self.subTest(label):
                code, body, _ = self.run_tool(["--json"], **kwargs)
                self.assertEqual((code, body["status"], body["solves_run"], body["trial_folders_left"]),
                                 (1, "error", 0, []))
                self.assertIn("not found", body["message"])

    def test_no_inp_and_unknown_run_are_errors_with_json(self):
        self.inp.unlink()
        code, body, _ = self.run_tool(["--json"])
        self.assertEqual((code, body["status"], body["solves_run"]), (1, "error", 0))
        self.assertIn("No CalculiX input file", body["message"])
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main([str(self.root / "alpha"), "nosuchrun", "--json"])
        body = only_json(self, out.getvalue())
        self.assertEqual((code, body["status"]), (1, "error"))
        self.assertIn("does not exist", body["message"])

    def test_unexpected_exception_still_gives_json(self):
        def solve(*args, **kwargs):
            raise RuntimeError("boom")
        code, body, _ = self.run_tool(["--json", "--trials", "1"], solve=solve)
        self.assertEqual((code, body["status"]), (1, "error"))
        self.assertIn("boom", body["message"])

    def test_non_finite_becomes_a_string_so_the_json_is_strict(self):
        def solve(inp, threads, trial, pin_solver=True):
            return {"displacement": np.full((2, 3), np.inf if trial else 1.0), "max_magnitude": 1.0}
        code, body, _ = self.run_tool(["--json", "--trials", "2"], solve=solve)
        self.assertEqual((code, body["status"]), (2, "non_deterministic"))
        self.assertEqual(body["results"][0]["max_deviation"], "inf")

    def test_human_mode_is_still_text(self):
        out = io.StringIO()
        with mock.patch.object(tool, "check_solver_available", return_value="/fake/ccx"), \
                mock.patch.object(tool, "_solve_once", side_effect=self.same), \
                mock.patch.object(sys, "stdout", out):
            code = tool.main([str(self.root / "alpha"), "r1", "--trials", "1"])
        self.assertEqual(code, 0)
        self.assertIn("SOLVER DETERMINISM SELF-TEST", out.getvalue())
        self.assertIn("RESULT: not compared", out.getvalue())

    def test_one_trial_is_not_compared_exit_code_unchanged(self):
        code, body, _ = self.run_tool(["--json", "--threads", "2", "--trials", "1"], solve=self.same)
        self.assertEqual((code, body["status"], body["exit_code"]), (0, "not_compared", 0))
        self.assertIn("--trials 2", body["message"])
        self.assertNotIn("error", body)

    def test_two_trials_are_still_deterministic(self):
        code, body, _ = self.run_tool(["--json", "--threads", "2", "--trials", "2"], solve=self.same)
        self.assertEqual((code, body["status"]), (0, "deterministic"))

    def test_tool_error_and_usage_bodies_carry_error(self):
        code, body, _ = self.run_tool(["--json", "--trials", "many"])
        self.assertEqual(body["error"], body["message"])
        self.assertTrue(body["error"])


class RealProcessJsonTests(FixtureMixin, unittest.TestCase):
    """Real subprocesses through the real print sites; the 'solver' is a shell script that fails."""

    def setUp(self):
        super().setUp()
        run_root = run_layout.run_root(self.root / "alpha", "r1")
        self.inp = run_layout.inp_file(run_layout.results_dir(run_root), "job")
        self.inp.write_text("*NODE\n", encoding="utf-8")
        self.ccx = Path(self._tmp.name) / "fake_ccx"
        self.ccx.write_text("#!/bin/sh\necho solver-noise\nexit 3\n", encoding="utf-8")
        self.ccx.chmod(self.ccx.stat().st_mode | stat.S_IXUSR)

    def env(self, ccx):
        env = dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=self._tmp.name, CCX_PATH=str(ccx))
        return env

    def run_cmd(self, args, ccx):
        done = subprocess.run([sys.executable, *args], cwd=str(ROOT), env=self.env(ccx),
                              capture_output=True, text=True, timeout=120)
        return done

    def test_failing_solver_via_fea_check_gives_one_json_object(self):
        done = self.run_cmd(["cli.py", "check", "alpha", "r1", "--json", "--trials", "2"], self.ccx)
        body = only_json(self, done.stdout)
        self.assertEqual((done.returncode, body["status"], body["exit_code"]), (1, "error", 1))
        self.assertEqual(body["solves_run"], 1)
        left = self.inp.parent.resolve() / "_determinism_trial_0"
        self.assertEqual(body["trial_folders_left"], [str(left)])
        self.assertTrue(left.is_dir())
        self.assertIn("exited with status 3", body["message"])
        self.assertIn("thread(s)", done.stderr)

    def test_missing_solver_gives_one_json_object(self):
        done = self.run_cmd(["cli.py", "check", "alpha", "r1", "--json"], Path(self._tmp.name) / "nope")
        body = only_json(self, done.stdout)
        self.assertEqual((done.returncode, body["status"], body["solves_run"], body["trial_folders_left"]),
                         (1, "error", 0, []))
        self.assertIn("not found", body["message"])

    def test_without_json_the_failure_is_still_text_on_stderr(self):
        done = self.run_cmd(["cli.py", "check", "alpha", "r1", "--trials", "1"], self.ccx)
        self.assertEqual(done.returncode, 1)
        self.assertIn("$ python -m tools.check_solver_determinism", done.stdout)
        self.assertIn("PIPELINE ERROR", done.stderr)

    def test_usage_error_through_cli_is_json_exit_2(self):
        done = self.run_cmd(["cli.py", "check", "alpha", "r1", "--json", "--trials", "x"], self.ccx)
        body = only_json(self, done.stdout)
        self.assertEqual((done.returncode, body["status"]), (2, "usage_error"))


class Round2SchemaTests(FixtureMixin, unittest.TestCase):
    """Round 2: read_only on list/summary, the "error" key on error bodies, usage block byte-identical."""

    def test_list_and_summary_ok_are_read_only_true(self):
        _, out, _ = cli_call(self.root, ["list", "--json"])
        self.assertIs(only_json(self, out)["read_only"], True)
        _, out, _ = cli_call(self.root, ["summary", "alpha", "r1", "--json"])
        body = only_json(self, out)
        self.assertIs(body["read_only"], True)
        self.assertNotIn("error", body)

    def test_every_error_body_carries_error_equal_to_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, _ = cli_call(tmp, ["list", "--json"])
        body = only_json(self, out)
        self.assertEqual(body["status"], "no_projects")
        self.assertTrue(body["error"])
        for argv in (["summary", "nosuch", "--json"], ["summary", "alpha", "--json"],
                     ["summary", "alpha", "zz", "--json"], ["summary", "gamma", "--json"],
                     ["summary", "alpha", "r1", "x", "--json"], ["check", "nosuch", "--json"],
                     ["check", "gamma", "--json"] ):
            with self.subTest(argv):
                _, out, _ = cli_call(self.root, argv)
                body = only_json(self, out)
                if body["status"] in ("ok", "deterministic"):
                    continue
                self.assertTrue(body["error"])
                self.assertEqual(body["error"], body["message"])
                if body["command"] == "summary":
                    self.assertIs(body["read_only"], True)

    def test_usage_block_text_is_the_one_of_55abf1d(self):
        # bare summary / check / --help print cli.USAGE; the golden holds their sha256 from 55abf1d
        for name in ("summary_bare_usage", "check_bare_usage", "help_flag", "help_word"):
            self.assertIn(name, GOLDEN)
        self.assertIn("  fea check <project> [run]    solver determinism self-test\n  fea summary <project> [run]"
                      "  print the run's run_summary.txt", cli.USAGE)
        self.assertIn("  fea list                     show projects and runs\n  fea new", cli.USAGE)


if __name__ == "__main__":
    unittest.main()
