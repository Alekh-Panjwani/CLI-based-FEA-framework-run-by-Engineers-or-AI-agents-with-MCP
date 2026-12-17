"""
`fea presolve-check <project> <run> [--json]` (O3.1 "check only", tools/presolve_check.py).

What is pinned here:
  * the four statuses and their distinct exit codes (0 passed, 1 failed, 3 config could not be loaded,
    4 internal error; 2 is the usage exit);
  * the JSON schema: exactly the keys command, project, run, status, exit_code, failed_checks (a list of
    {id, message, owner_feature}, in the order check_presolve returns), note;
  * pure JSON on stdout with --json (no banner), and the cli dispatch;
  * the command writes NOTHING (the project tree is hashed before and after);
  * a differential: for several bad configs the first failed id and message the command reports are the ones
    run.py refuses with. run.run() is called ONLY in a throw-away copy of a project, with the STEP lookup and
    the logging set-up replaced, so that it stops at the pre-solve refusal (or, for a passing config, at the
    "no mesh has been built" refusal, which is a different error): no mesh, no solver. Its writes (a raw
    folder, run_summary.txt) land in the throw-away project only.
  * `fea check` is untouched (still the solver determinism command).

Run with:
    python -m unittest tests.test_presolve_check_command -v
"""

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from solving import presolve_checks
from tests import _project_builder as builder
from tools import presolve_check

GOOD = '''MATERIAL = "ss304"
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -40, 0]}]
'''

# name -> (config text, the check id the FIRST failed check must have)
BAD = {
    "no_constraints_or_loads": ('MATERIAL = "ss304"\nCONSTRAINTS = []\nLOADS = []\n',
                                "NO_CONSTRAINTS_OR_LOADS"),
    "lower_case_plane": (GOOD + 'SYMMETRY_PLANE = "xy"\n', "SYMMETRY_PLANE_INVALID"),
    "no_material": ('CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                    'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -40, 0]}]\n',
                    "MATERIAL_NOT_NAMED"),
    "unknown_material": (GOOD.replace("ss304", "no_such_material_xyz"), "MATERIAL_UNUSABLE"),
    "unknown_analysis_key": (GOOD + 'ANALYSIS = {"bogus": 1}\n', "ANALYSIS_UNKNOWN_KEY"),
    "plastic_material_elastic_analysis": (GOOD.replace("ss304", "benchmark_perfect_plastic"),
                                          "MATERIAL_PLASTIC_ANALYSIS_ELASTIC"),
    "bad_gravity": (GOOD + 'GRAVITY = {"direction": [0, 0, 0]}\n', "GRAVITY_DIRECTION_ZERO"),
    "several_faults": ('SYMMETRY_PLANE = "qq"\nCONSTRAINTS = []\nLOADS = []\n',
                       "SYMMETRY_PLANE_INVALID"),
}

KEYS = ["command", "project", "run", "status", "exit_code", "failed_checks", "note"]


def make_project(root: Path, config_text: str, run: str = "r1") -> Path:
    project = Path(root) / "proj"
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.config_file(run_dir).write_text(config_text, encoding="utf-8")
    builder.install_tags(run_dir)
    return project


def tree_hash(root: Path) -> dict:
    out = {}
    for path in sorted(Path(root).rglob("*")):
        rel = str(path.relative_to(root))
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "<dir>"
    return out


class StatusAndExitCodeTests(unittest.TestCase):
    def check(self, text, run="r1"):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, text)
            return presolve_check.check_run(project, run)

    def test_passed(self):
        r = self.check(GOOD)
        self.assertEqual((r["status"], r["exit_code"], r["failed_checks"]),
                         ("PRESOLVE_CHECKS_PASSED", 0, []))
        self.assertEqual(r["note"], "pre-solve checks passed; mesh, tags, element types and solver "
                                    "were NOT checked")
        self.assertNotIn("OK", presolve_check.format_text(r).replace("NOT checked", ""))
        self.assertNotIn("valid", presolve_check.format_text(r).lower())

    def test_failed_lists_every_failed_check_with_id(self):
        r = self.check(BAD["several_faults"][0])
        self.assertEqual((r["status"], r["exit_code"]), ("PRESOLVE_CHECKS_FAILED", 1))
        ids = [c["id"] for c in r["failed_checks"]]
        self.assertEqual(ids[:2], ["SYMMETRY_PLANE_INVALID", "NO_CONSTRAINTS_OR_LOADS"])
        self.assertIn("MATERIAL_NOT_NAMED", ids)
        text = presolve_check.format_text(r)
        for check in r["failed_checks"]:
            self.assertIn(f"FAILED {check['id']}: {check['message']}", text)

    def test_config_load_errors(self):
        for label, text in (("syntax", "MATERIAL = \n"), ("name", "X = undefined_name\n"),
                            ("not_a_list", "CONSTRAINTS = 5\n")):
            with self.subTest(label):
                r = self.check(text)
                self.assertEqual((r["status"], r["exit_code"], r["failed_checks"]),
                                 ("CONFIG_LOAD_ERROR", 3, []))
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, GOOD)
            r = presolve_check.check_run(project, "nonesuch")
        self.assertEqual((r["status"], r["exit_code"]), ("CONFIG_LOAD_ERROR", 3))

    def test_internal_error_is_never_a_failed_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, GOOD)
            with mock.patch.object(presolve_checks, "check_presolve", side_effect=RuntimeError("boom")):
                r = presolve_check.check_run(project, "r1")
        self.assertEqual((r["status"], r["exit_code"], r["failed_checks"]),
                         ("INTERNAL_ERROR", 4, []))
        self.assertIn("Traceback", r["note"])
        self.assertIn("RuntimeError: boom", r["note"])

    def test_a_crash_after_a_first_failure_is_internal_error_and_keeps_the_real_failure(self):
        real = presolve_checks.FailedCheck("NO_CONSTRAINTS_OR_LOADS", "msg", "x")
        crash = presolve_checks.FailedCheck(presolve_checks.INTERNAL_ERROR_ID, "KeyError: 'k'", "presolve_checks")
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, GOOD)
            with mock.patch.object(presolve_checks, "check_presolve", return_value=[real, crash]):
                r = presolve_check.check_run(project, "r1")
        self.assertEqual((r["status"], r["exit_code"]), ("INTERNAL_ERROR", 4))
        self.assertEqual([c["id"] for c in r["failed_checks"]], ["NO_CONSTRAINTS_OR_LOADS"])
        self.assertIn("KeyError", r["note"])

    def test_four_exit_codes_are_distinct_and_only_pass_is_zero(self):
        codes = presolve_check.EXIT_CODES
        self.assertEqual(len(set(codes.values())), 4)
        self.assertEqual([s for s, c in codes.items() if c == 0], ["PRESOLVE_CHECKS_PASSED"])
        self.assertNotIn(2, codes.values())      # 2 stays the usage exit


class JsonSchemaTests(unittest.TestCase):
    def test_schema_for_every_status(self):
        cases = {"PRESOLVE_CHECKS_PASSED": GOOD, "PRESOLVE_CHECKS_FAILED": BAD["no_material"][0],
                 "CONFIG_LOAD_ERROR": "MATERIAL = \n"}
        for status, text in cases.items():
            with self.subTest(status), tempfile.TemporaryDirectory() as tmp:
                project = make_project(tmp, text)
                r = json.loads(json.dumps(presolve_check.check_run(project, "r1")))
                self.assertEqual(list(r), KEYS)
                self.assertEqual(r["command"], "presolve-check")
                self.assertEqual((r["project"], r["run"], r["status"]), ("proj", "r1", status))
                self.assertEqual(r["exit_code"], presolve_check.EXIT_CODES[status])
                self.assertIsInstance(r["note"], str)
                for check in r["failed_checks"]:
                    self.assertEqual(list(check), ["id", "message", "owner_feature"])

    def test_failed_checks_in_the_order_check_presolve_returns(self):
        text = BAD["several_faults"][0]
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, text)
            r = presolve_check.check_run(project, "r1")
        direct = presolve_checks.check_presolve(constraints=[], loads=[], symmetry_plane="qq")
        self.assertEqual([(c["id"], c["message"], c["owner_feature"]) for c in r["failed_checks"]],
                         [(c.id, c.message, c.owner_feature) for c in direct])


class ModuleProcessTests(unittest.TestCase):
    """The real process: exit code, pure JSON on stdout, usage exit 2."""

    def run_module(self, *args):
        return subprocess.run([sys.executable, "-m", "tools.presolve_check", *args],
                              cwd=str(Path(cli.PROJECT_ROOT)), capture_output=True, text=True)

    def test_json_stdout_is_pure_and_exit_code_matches(self):
        for text, status in ((GOOD, "PRESOLVE_CHECKS_PASSED"), (BAD["no_material"][0], "PRESOLVE_CHECKS_FAILED"),
                             ("MATERIAL = \n", "CONFIG_LOAD_ERROR")):
            with self.subTest(status), tempfile.TemporaryDirectory() as tmp:
                project = make_project(tmp, text)
                done = self.run_module(str(project), "r1", "--json")
                payload = json.loads(done.stdout)          # the WHOLE stdout parses: no banner
                self.assertEqual(payload["status"], status)
                self.assertEqual(done.returncode, payload["exit_code"])

    def test_usage_error_exit_2(self):
        self.assertEqual(self.run_module().returncode, 2)


class WritesNothingTests(unittest.TestCase):
    def test_project_tree_is_unchanged_for_every_status(self):
        cases = [GOOD, BAD["no_material"][0], "MATERIAL = \n", BAD["several_faults"][0]]
        for text in cases:
            with self.subTest(text[:25]), tempfile.TemporaryDirectory() as tmp:
                project = make_project(tmp, text)
                before = tree_hash(tmp)
                presolve_check.check_run(project, "r1")
                presolve_check.check_run(project, "missing_run")
                done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(project), "r1",
                                       "--json"], cwd=str(cli.PROJECT_ROOT), capture_output=True, text=True)
                self.assertTrue(done.stdout.startswith("{"))
                self.assertEqual(tree_hash(tmp), before)
                self.assertFalse(any("__pycache__" in k for k in tree_hash(tmp)))

    def test_source_never_names_a_writer(self):
        source = Path(presolve_check.__file__).read_text(encoding="utf-8")
        for word in ("_run_core", "mkdir", "write_text", "write_bytes", "open(", "setup_logging", "run.run"):
            self.assertNotIn(word, source.split('"""', 2)[2], word)


class DifferentialWithRunPyTests(unittest.TestCase):
    """The ids the command reports equal the ones run.py refuses with."""

    def run_py_refusal(self, text):
        """What run.run() raises for this config in a throw-away project, with no mesh and no solver."""
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, text)
            with mock.patch.object(run_module, "find_step_file", return_value=Path("x.step")), \
                    mock.patch.object(run_module, "log_sweep_classification"), \
                    mock.patch.object(run_module, "setup_logging"), \
                    contextlib.redirect_stdout(io.StringIO()):
                try:
                    run_module.run(project, "r1")
                except Exception as exc:  # noqa: BLE001
                    return exc
        return None

    def test_first_failed_check_equals_what_run_py_refuses_with(self):
        for name, (text, first_id) in BAD.items():
            with self.subTest(name):
                with tempfile.TemporaryDirectory() as tmp:
                    project = make_project(tmp, text)
                    result = presolve_check.check_run(project, "r1")
                refusal = self.run_py_refusal(text)
                self.assertIsInstance(refusal, presolve_checks.PresolveRefusal)
                self.assertEqual(result["failed_checks"][0]["id"], first_id)
                self.assertEqual(result["failed_checks"][0]["id"], refusal.check_id)
                self.assertEqual([c["id"] for c in result["failed_checks"]],
                                 [c.id for c in refusal.failed_checks])
                self.assertEqual(result["failed_checks"][0]["message"], str(refusal))

    def test_a_passing_config_gets_past_the_presolve_refusal_in_run_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = make_project(tmp, GOOD)
            self.assertEqual(presolve_check.check_run(project, "r1")["status"], "PRESOLVE_CHECKS_PASSED")
        refusal = self.run_py_refusal(GOOD)
        self.assertNotIsInstance(refusal, presolve_checks.PresolveRefusal)
        self.assertIn("No mesh has been built", str(refusal))     # stops after the pre-solve checks

    def test_run_py_reads_the_same_values_as_the_command(self):
        """The command duplicates run.py's reads; pin the keyword wiring of both."""
        run_text = Path(run_module.__file__).read_text(encoding="utf-8")
        for needle in ('getattr(run_config, "CONSTRAINTS", [])', 'getattr(run_config, "LOADS", [])',
                       'getattr(run_config, "SYMMETRY_PLANE", None)', 'getattr(run_config, "VALIDATION", None)',
                       'getattr(run_config, "GRAVITY", None)', 'getattr(run_config, "MATERIAL", None)',
                       'getattr(run_config, "ANALYSIS", None)'):
            self.assertIn(needle, run_text)
        tool_text = Path(presolve_check.__file__).read_text(encoding="utf-8")
        for key in ("CONSTRAINTS", "LOADS", "SYMMETRY_PLANE", "VALIDATION", "GRAVITY", "MATERIAL", "ANALYSIS"):
            self.assertIn(f'getattr(config, "{key}"', tool_text)


class CliDispatchTests(unittest.TestCase):
    def dispatch(self, argv):
        out = io.StringIO()
        with mock.patch.object(cli, "list_projects", return_value=["proj"]), \
                mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)) as sub, \
                contextlib.redirect_stdout(out):
            code = cli.main(argv)
        return code, out.getvalue(), sub

    def test_json_prints_no_banner_and_passes_the_arguments(self):
        code, out, sub = self.dispatch(["presolve-check", "proj", "r1", "--json"])
        self.assertEqual((code, out), (0, ""))
        args = sub.call_args[0][0]
        self.assertEqual(args[1:], ["-m", "tools.presolve_check", cli.project_path("proj"), "r1", "--json"])

    def test_text_mode_keeps_the_usual_banner(self):
        code, out, sub = self.dispatch(["presolve-check", "proj", "r1"])
        self.assertEqual(code, 0)
        self.assertIn(f"python -m tools.presolve_check {cli._shown(cli.project_path('proj'))} r1", out)

    def test_usage_errors_exit_2(self):
        for argv in (["presolve-check", "proj"], ["presolve-check", "proj", "--json"],
                     ["presolve-check", "proj", "r1", "--other"]):
            with self.subTest(argv):
                code, out, sub = self.dispatch(argv)
                self.assertEqual(code, 2)
                self.assertIn("Usage:  fea presolve-check <project> <run> [--json]", out)
                sub.assert_not_called()

    def test_usage_block_lists_the_command(self):
        self.assertIn("fea presolve-check <project> <run> [--json]", cli.USAGE)

    def test_fea_check_is_unchanged(self):
        with mock.patch.object(cli, "list_projects", return_value=["proj"]), \
                mock.patch.object(cli, "list_runs", return_value=["r1"]), \
                mock.patch.object(cli, "has_results", return_value=True), \
                mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)) as sub, \
                contextlib.redirect_stdout(io.StringIO()):
            cli.main(["check", "proj", "r1"])
        self.assertEqual(sub.call_args[0][0][1:], ["-m", "tools.check_solver_determinism", cli.project_path("proj"), "r1"])


class ProjectResolutionTests(unittest.TestCase):
    """PK-N1: an unknown, ambiguous or left-out project is CONFIG_LOAD_ERROR, exit 3."""

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(Path(cli.__file__)), *args], cwd=str(Path(cli.__file__).parent),
                              capture_output=True, text=True)

    def test_unknown_project_json(self):
        done = self.run_cli("presolve-check", "zz_no_such_project_zz", "r1", "--json")
        self.assertEqual(done.returncode, 3)
        result = json.loads(done.stdout)  # one object, no banner
        self.assertEqual(sorted(result), sorted(["command", "project", "run", "status", "exit_code",
                                                 "failed_checks", "note"]))
        self.assertEqual((result["command"], result["project"], result["run"], result["status"],
                          result["exit_code"], result["failed_checks"]),
                         ("presolve-check", "zz_no_such_project_zz", "r1", "CONFIG_LOAD_ERROR", 3, []))
        self.assertIn("No project named 'zz_no_such_project_zz'", result["note"])

    def test_unknown_project_text(self):
        done = self.run_cli("presolve-check", "zz_no_such_project_zz", "r1")
        self.assertEqual(done.returncode, 3)
        self.assertIn("status: CONFIG_LOAD_ERROR", done.stdout)
        self.assertIn("No project named 'zz_no_such_project_zz'", done.stdout)

    def test_unknown_project_text_has_no_banner_and_one_status_line(self):
        done = self.run_cli("presolve-check", "zz_no_such_project_zz", "run_01")
        self.assertEqual(done.returncode, 3)
        self.assertNotIn("$ python", done.stdout)
        self.assertEqual(done.stdout.count("status: CONFIG_LOAD_ERROR"), 1)
        self.assertEqual(done.stdout.count("No project named"), 1)

    def test_omitted_project_text_has_no_banner_and_the_reason_once(self):
        done = self.run_cli("presolve-check")
        self.assertEqual(done.returncode, 3)
        self.assertNotIn("$ python", done.stdout)
        self.assertEqual(done.stdout.count("no project was given"), 1)

    def test_banner_absent_with_project_error_in_text_and_json_present_otherwise(self):
        def banner(module, args):
            out = io.StringIO()
            with mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=3)), \
                    contextlib.redirect_stdout(out):
                cli.execute_module(module, args)
            return out.getvalue()
        err = ["zz", "r1", "--project-error", "No project named 'zz'.\nAvailable: a"]
        self.assertEqual(banner("tools.presolve_check", err), "")
        self.assertEqual(banner("tools.presolve_check", [*err, "--json"]), "")
        self.assertIn("$ python -m tools.presolve_check projects/p r1", banner("tools.presolve_check", ["projects/p", "r1"]))
        # scoped to this tool: another module keeps its banner
        self.assertIn("$ python", banner("tools.other", ["x", "--project-error", "y"]))

    def dispatch(self, argv, projects=("proj_a", "proj_b")):
        out = io.StringIO()
        with mock.patch.object(cli, "list_projects", return_value=list(projects)), \
                mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=3)) as sub, \
                contextlib.redirect_stdout(out):
            code = cli.main(argv)
        return code, out.getvalue(), sub

    def test_ambiguous_project_goes_to_the_tool_as_config_error(self):
        code, out, sub = self.dispatch(["presolve-check", "proj", "r1", "--json"])
        self.assertEqual((code, out), (3, ""))  # --json: no banner
        args = sub.call_args[0][0][1:]
        self.assertEqual(args[:5], ["-m", "tools.presolve_check", "proj", "r1", "--project-error"])
        self.assertIn("matches several projects: proj_a, proj_b", args[5])
        self.assertEqual(args[6:], ["--json"])

    def test_ambiguous_project_end_to_end(self):
        with mock.patch.object(cli, "list_projects", return_value=["proj_a", "proj_b"]):
            reason = None
            try:
                cli.resolve_project("proj")
            except SystemExit as exc:
                reason = str(exc.code)
        done = subprocess.run([sys.executable, "-m", "tools.presolve_check", "proj", "r1", "--json",
                               "--project-error", reason], cwd=str(Path(cli.__file__).parent),
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 3)
        self.assertEqual(json.loads(done.stdout)["status"], "CONFIG_LOAD_ERROR")
        self.assertIn("matches several projects", json.loads(done.stdout)["note"])

    def test_omitted_project(self):
        for argv in (["presolve-check"], ["presolve-check", "--json"]):
            with self.subTest(argv):
                code, out, sub = self.dispatch(argv)
                self.assertEqual(code, 3)
                args = sub.call_args[0][0][1:]
                self.assertIn("--project-error", args)
                self.assertEqual("--json" in args, "--json" in argv)
        done = self.run_cli("presolve-check", "--json")
        self.assertEqual(done.returncode, 3)
        self.assertEqual(json.loads(done.stdout)["status"], "CONFIG_LOAD_ERROR")

    def test_run_left_out_is_still_usage_exit_2(self):
        code, out, sub = self.dispatch(["presolve-check", "proj_a"])
        self.assertEqual(code, 2)
        self.assertIn("Usage:  fea presolve-check <project> <run> [--json]", out)
        sub.assert_not_called()

    def test_a_resolved_project_is_passed_unchanged(self):
        code, out, sub = self.dispatch(["presolve-check", "proj_a", "r1", "--json"])
        self.assertEqual(sub.call_args[0][0][1:], ["-m", "tools.presolve_check", cli.project_path("proj_a"), "r1", "--json"])
        self.assertNotIn("--project-error", sub.call_args[0][0])

    def test_other_commands_keep_the_resolver_exit(self):
        with mock.patch.object(cli, "list_projects", return_value=["proj_a"]):
            with self.assertRaises(SystemExit) as caught:
                cli.main(["run", "nope", "r1"])
        self.assertIn("No project named 'nope'", str(caught.exception.code))


if __name__ == "__main__":
    unittest.main()
