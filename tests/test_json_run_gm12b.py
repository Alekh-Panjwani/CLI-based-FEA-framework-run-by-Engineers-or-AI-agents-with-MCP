"""
GM.1.2.b: pure --json on `fea run`.

`fea run <project> [run] --json` must write exactly ONE JSON object (schema: the docstring of
core.run_json.build_body) on stdout and keep all human text on stderr, on every way the command ends
that is tested here.

Three kinds of test:
  - REAL processes: `cli.py run ... --json` started as a process on a throw-away workspace, stdout and
    stderr captured on separate pipes at the descriptor. The solves are real (a coarse beam, about a
    second each), on a tet and on a hex mesh;
  - cli.py in process with the child faked: the refusals cli.py makes itself and the safety net;
  - run.py and core/run_json.py in process: the record hand-over and the body function.
The human output of `fea run` without --json is compared with tests/golden_gm12b_human.json, captured
at commit 4a88400 with real child processes before any of this code existed.

The U numbers are the leaf's case names where the plan text states them (U1 default command, U4 no
mesh, U7 unknown run, U9 safety net, U10 --verbose, U11 flag position, U12 failed summary write,
U13 pre-solve check id, U15 project prefix).

Run with:
    python -m unittest tests.test_json_run_gm12b -v
"""

import contextlib
import inspect
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import resource_policy as policy, run_json, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_sizing as sizing
from postprocessing import run_summary
from tools import mesh_menu

from tests import _gm12b_cases as cases
from tests import _project_builder as beam

ROOT = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3
GOLDEN = json.loads(cases.GOLDEN_FILE.read_text(encoding="utf-8"))

GENTLE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]      # below yield
OVERLOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -5000.0, 0.0]}]   # far above yield
PRESOLVE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                 'LOADS = []\nSYMMETRY_PLANE = "ab"\n')
BOOM_TEXT = 'MATERIAL = "ss304"\nCONSTRAINTS = 5\nLOADS = []\n'       # list(5): a TypeError inside run.py

# Written out here on purpose (not read from the code under test).
BASE_KEYS = {"command", "status", "exit_code", "read_only", "project", "run", "run_folder",
             "summary_path", "message", "error"}
EXIT_OF = {"ok": 0, "untrusted": 2, "resource_stop": 3, "error": 1, "unknown_run": 1,
           "usage_error": 2, "unknown_project": 1, "ambiguous_run": 1, "locked": 1}
EXTRA_KEYS = {"untrusted": {"untrusted_reasons"}, "resource_stop": {"stop_reason"}}
MODAL_KEYS = {"modes"}      # G5.1.2.f: only on an ok or untrusted body of a modal run whose mode table was saved
PHRASE_WORD = {"COMPLETED - result trusted": "ok", "COMPLETED - RESULT NOT TRUSTED": "untrusted",
               "RESOURCE STOP - run NOT completed": "resource_stop", "ERROR - run NOT completed": "error",
               # G5.1.2.e: a completed modal run; no new status word
               "COMPLETED - modal result (no check of a modal result is built yet)": "ok",
               # G5.2.2.f: a completed buckling run; no new status word
               "COMPLETED - buckling factors not checked yet": "ok"}
STATUS_PREFIX = "Status      : "
EXIT_PREFIX = "Exit code   : "
TRUSTED = "COMPLETED - result trusted"
ERROR_BLOCK = "\n" + "=" * 70 + "\nPIPELINE ERROR\n" + "=" * 70 + "\n"


def one_body(case, data: bytes) -> dict:
    """The WHOLE of stdout is one JSON object and one newline: parsed, then compared byte for byte
    with the text of what was parsed (so nothing stands before, after or inside it)."""
    text = data.decode("utf-8")
    body = json.loads(text)
    case.assertIsInstance(body, dict)
    case.assertEqual(text, json.dumps(body, indent=2) + "\n")
    return body


def check_schema(case, body: dict, returncode: int, extra=()) -> None:
    """The whole key set (no key missing, none surplus) and the rules that hold for every body."""
    status = body["status"]
    case.assertIn(status, EXIT_OF)
    case.assertEqual(set(body), BASE_KEYS | EXTRA_KEYS.get(status, set()) | set(extra))
    case.assertEqual(body["command"], "run")
    case.assertIs(body["read_only"], False)
    case.assertIs(type(body["exit_code"]), int)
    case.assertEqual(body["exit_code"], returncode)
    case.assertEqual(body["exit_code"], EXIT_OF[status])
    if status == "ok":
        case.assertEqual(body["message"], "")
        case.assertIsNone(body["error"])
    else:
        case.assertTrue(body["message"])
        case.assertEqual(body["error"], body["message"])


def summary_line(path, prefix: str) -> str:
    """What stands after a label of a run_summary.txt (the file itself is read; the label stands once)."""
    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith(prefix)]
    if len(lines) != 1:
        raise AssertionError(f"{path}: {len(lines)} lines start with {prefix!r}")
    return lines[0][len(prefix):]


def summary_status_word(path) -> str:
    """The status word of the Status line of a run_summary.txt."""
    return PHRASE_WORD[summary_line(path, STATUS_PREFIX)]


def assert_trusted_summary(path) -> None:
    """The file on disk is the summary of a TRUSTED result with exit code 0: the record that a later
    command of the stale-record cases could wrongly report as its own."""
    found = (summary_line(path, STATUS_PREFIX), summary_line(path, EXIT_PREFIX))
    if found != (TRUSTED, "0"):
        raise AssertionError(f"{path}: expected a trusted summary with exit code 0, found {found}")


def solve_once(workspace: Path, project: str, run: str) -> bytes:
    """The run is REALLY solved once, by the command itself as a real process with the real solver, so
    that the real summary of a trusted result (exit code 0) is on disk. Returns the bytes of that
    summary: what a later command that does not finish this run must neither report nor touch."""
    done = cases.fea(workspace, ["run", project, run, "--json", "--no-report", "--no-vtu"])
    body = json.loads(done.stdout.decode("utf-8"))
    if (body["status"], body["exit_code"], done.returncode) != ("ok", 0, 0):
        raise AssertionError(f"fixture: {project}/{run} was not solved: {body}\n{done.stderr.decode('utf-8', 'replace')}")
    assert_trusted_summary(body["summary_path"])
    return Path(body["summary_path"]).read_bytes()


class HumanOutputUnchangedTests(unittest.TestCase):
    """Without --json: stdout, stderr and exit code byte-identical to the captures of 4a88400. The
    golden file is a fixed record of that commit (the helper cannot write it again)."""

    def test_the_golden_file_is_consistent_with_itself(self):
        self.assertEqual(GOLDEN["captured_at_commit"], "4a88400")
        self.assertEqual(sorted(GOLDEN["cases"]), sorted(cases.CASES))
        self.assertLess(set(cases.ARGPARSE_CASES), set(cases.CASES))
        for name, case in GOLDEN["cases"].items():
            self.assertEqual(cases.digest(case["stdout"]), case["stdout_sha256"], name)
            self.assertEqual(cases.digest(case["stderr"]), case["stderr_sha256"], name)

    def test_every_saved_human_case_of_fea_run(self):
        got = cases.human_cases()
        self.assertEqual(sorted(got), sorted(GOLDEN["cases"]))
        for name, case in got.items():
            with self.subTest(name):
                saved = GOLDEN["cases"][name]
                self.assertEqual(case["code"], saved["code"])
                if name in cases.ARGPARSE_CASES and not cases.same_python(GOLDEN):
                    self.skipTest(f"{name}: its text is argparse's own; the golden was taken with Python "
                                  f"{GOLDEN['python']}, this is {platform.python_version()} (exit code compared)")
                if name == "run_no_project":
                    # The usage text is taken from cli.USAGE (pinned by the goldens of GM.1.2.a), not from
                    # the copy of 4a88400 in this golden: a later edit of USAGE needs no new capture here.
                    self.assertTrue(saved["stdout"].startswith("Which project? Try:  fea list\n"))
                    self.assertEqual(case["stdout"], f"Which project? Try:  fea list\n{cli.USAGE}\n")
                else:
                    self.assertEqual(case["stdout"], saved["stdout"])
                self.assertEqual(case["stderr"], saved["stderr"])

    def test_the_flag_is_in_no_usage_line_and_no_help_of_run_py(self):
        with_flag, without = run_module.build_parser(), run_module.build_parser(json_flag=False)
        self.assertEqual(with_flag.format_usage(), without.format_usage())
        self.assertEqual(with_flag.format_help(), without.format_help())
        self.assertNotIn("json", with_flag.format_help())
        # ... and a reader of the parser still finds it
        self.assertIn("--json", [word for action in with_flag._actions for word in action.option_strings])
        self.assertNotIn("--json", [word for action in without._actions for word in action.option_strings])


class BodyFunctionTests(unittest.TestCase):
    """core/run_json.py: the one body function, its table and its text form."""

    def test_the_tables_are_the_ones_written_out_here(self):
        self.assertEqual(run_json.EXIT_CODES, EXIT_OF)
        self.assertEqual(sorted(run_json.STATUS_WORDS), sorted(EXIT_OF))
        self.assertEqual(run_summary.STATUS_WORD, PHRASE_WORD)

    def test_the_docstring_of_the_body_function_is_the_schema(self):
        """The schema stands in the docstring of the FUNCTION that builds the body: the flag, the 9
        status words (each with its exit code) and the 15 key names (14 before G5.1.2.f: modes), each
        as an entry of its table."""
        doc = run_json.build_body.__doc__
        self.assertIn("--json", doc)
        self.assertIn("NOT read-only", doc)
        self.assertEqual(len(EXIT_OF), 9)
        for word, code in EXIT_OF.items():
            with self.subTest(word):
                self.assertEqual(len(re.findall(rf"^ +{word} +\({code}\) ", doc, re.MULTILINE)), 1)
        keys = [*sorted(BASE_KEYS), "untrusted_reasons", "stop_reason", "check_id", "child_exit_code", "modes"]
        self.assertEqual(len(keys), 15)
        for key in keys:
            with self.subTest(key):
                self.assertEqual(len(re.findall(rf"^ +{key}  +[^\s(]", doc, re.MULTILINE)), 1)
        # one copy: the module docstring points to the function and holds no second table
        self.assertIn("build_body()", run_json.__doc__)
        for word in ("untrusted_reasons", "summary_path", "ambiguous_run"):
            self.assertNotIn(word, run_json.__doc__)
        # the limits stand there too: the endings with no body, and what a body does not say
        for limit in ("No body is written", "Ctrl-C", "FEA_WORKSPACE", "virtual environment",
                      "says nothing about the HTML report", "POSIX only",
                      "Read the summary of THIS command only at the body's summary_path"):
            self.assertIn(limit, doc)

    def test_every_status_gives_the_whole_key_set(self):
        extra = {"untrusted": dict(untrusted_reasons=["r"]), "resource_stop": dict(stop_reason="node_ceiling")}
        for status, code in EXIT_OF.items():
            with self.subTest(status):
                body = run_json.build_body(status, code, "" if status == "ok" else "why", **extra.get(status, {}))
                check_schema(self, body, code)
        check_schema(self, run_json.build_body("error", 1, "why", check_id="X"), 1, extra={"check_id"})
        check_schema(self, run_json.build_body("error", 1, "why", child_exit_code=-9), 1, extra={"child_exit_code"})
        check_schema(self, run_json.build_body("ok", 0, "", modes={"rows": []}), 0, extra=MODAL_KEYS)
        check_schema(self, run_json.build_body("untrusted", 2, "why", untrusted_reasons=["r"], modes={"rows": []}),
                     2, extra=MODAL_KEYS)

    def test_a_body_that_contradicts_itself_is_refused(self):
        refused = [
            dict(status="fine", exit_code=0, message=""),                        # unknown word
            dict(status="ok", exit_code=2, message=""),                          # ok with exit 2
            dict(status="untrusted", exit_code=0, message="m", untrusted_reasons=["r"]),
            dict(status="resource_stop", exit_code=1, message="m", stop_reason="x"),
            dict(status="error", exit_code=3, message="m"),
            dict(status="ok", exit_code=True, message=""),                       # a bool is not an exit code
            dict(status="ok", exit_code=0, message="text"),                      # ok carries no message
            dict(status="error", exit_code=1, message=""),                       # an error must say why
            dict(status="untrusted", exit_code=2, message="m"),                  # reasons missing
            dict(status="ok", exit_code=0, message="", untrusted_reasons=[]),    # reasons with ok
            dict(status="resource_stop", exit_code=3, message="m"),              # stop reason missing
            dict(status="error", exit_code=1, message="m", stop_reason="x"),
            dict(status="unknown_run", exit_code=1, message="m", check_id="X"),
            dict(status="ok", exit_code=0, message="", child_exit_code=0),
            dict(status="error", exit_code=1, message="m", child_exit_code="9"),
            dict(status="error", exit_code=1, message="m", modes={"rows": []}),       # G5.1.2.f: ok/untrusted only
            dict(status="resource_stop", exit_code=3, message="m", stop_reason="x", modes={"rows": []}),
            dict(status="ok", exit_code=0, message="", modes=[]),                     # an object, not a list
        ]
        for kwargs in refused:
            with self.subTest(kwargs):
                with self.assertRaises(ValueError):
                    run_json.build_body(**kwargs)

    def test_text_form_is_strict_ascii_and_ends_with_one_newline(self):
        body = run_json.build_body("error", 1, "caf\u00e9 \u2603", project="p")
        text = run_json.dumps(body)
        self.assertTrue(text.endswith("}\n") and not text.endswith("\n\n"))
        text.encode("ascii")                                         # raises when not ASCII
        self.assertEqual(json.loads(text), body)
        with self.assertRaises(ValueError):
            run_json.dumps({"x": float("nan")})

    def test_read_child_body_accepts_one_matching_body_only(self):
        good = run_json.dumps(run_json.build_body("resource_stop", 3, "m", stop_reason="x")).encode()
        self.assertEqual(run_json.read_child_body(good, 3)["status"], "resource_stop")
        ok = run_json.dumps(run_json.build_body("ok", 0, "")).encode()
        rejected = {
            "empty": (b"", 0),
            "return code differs": (good, 1),
            "ok body, child failed": (ok, 1),
            "text before": (b"noise\n" + good, 3),
            "text after": (good + b"noise\n", 3),
            "two objects": (good + good, 3),
            "a list": (b"[1]\n", 0),
            "another command": (json.dumps({"command": "check", "status": "ok", "exit_code": 0}).encode(), 0),
            "unknown status": (json.dumps({"command": "run", "status": "fine", "exit_code": 0}).encode(), 0),
            "status and code do not belong together": (
                json.dumps({"command": "run", "status": "ok", "exit_code": 2}).encode(), 2),
            "bool exit code": (json.dumps({"command": "run", "status": "error", "exit_code": True}).encode(), 1),
            "not utf-8": (b"\xff\xfe", 0),
        }
        for label, (data, returncode) in rejected.items():
            with self.subTest(label):
                self.assertIsNone(run_json.read_child_body(data, returncode))


class CliFixtureMixin:
    """cli.py in process on the golden fixture (alpha: r1 and r2, no mesh); the child is faked."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.projects = cases.build_fixture(cases.new_workspace(self._tmp.name))

    def call(self, argv, child=(0, b"")):
        """cli.main(argv) with stdout as a real byte stream. Returns (code, stdout bytes, stderr text,
        [(child argv, keywords of subprocess.run)])."""
        raw = io.BytesIO()
        out, err = io.TextIOWrapper(raw, encoding="utf-8"), io.StringIO()
        calls = []

        def fake_run(command, **kwargs):
            calls.append((list(command[1:]), kwargs))
            return subprocess.CompletedProcess(command, child[0], stdout=child[1] if "stdout" in kwargs else None)

        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = cli.main(argv)
            out.flush()
        return code, raw.getvalue(), err.getvalue(), calls


class CliRefusalTests(CliFixtureMixin, unittest.TestCase):
    """What cli.py answers itself, before a child exists: one body, nothing started."""

    def refusal(self, argv):
        code, out, err, calls = self.call(argv)
        body = one_body(self, out)
        check_schema(self, body, code)
        self.assertEqual((calls, err), ([], ""))
        return body

    def test_unknown_missing_and_ambiguous_project(self):
        (self.projects / "alpine").mkdir()
        (self.projects / "alpine" / "project_config.py").write_text("", encoding="utf-8")
        for argv, words in ((["run", "nosuch", "r1", "--json"], "No project named 'nosuch'"),
                            (["run", "--json"], "no project was given"),
                            (["run", "--json", "--verbose"], "no project was given"),
                            (["run", "alp", "r1", "--json"], "matches several projects")):
            with self.subTest(argv):
                body = self.refusal(argv)
                self.assertEqual(body["status"], "unknown_project")
                self.assertIn(words, body["message"])
                self.assertEqual([body[k] for k in ("project", "run", "run_folder", "summary_path")], [None] * 4)

    def test_run_left_out_with_several_runs_is_ambiguous_run(self):
        body = self.refusal(["run", "alpha", "--json"])
        self.assertEqual((body["status"], body["project"], body["run"]), ("ambiguous_run", "alpha", None))
        self.assertEqual(body["message"], "Which run? alpha has: r1, r2")
        self.assertEqual((body["run_folder"], body["summary_path"]), (None, None))

    def test_the_summary_and_check_refusals_keep_their_own_keys(self):
        for command in ("summary", "check"):
            _, out, _, _ = self.call([command, "nosuch", "--json"])
            body = json.loads(out.decode("utf-8"))
            self.assertEqual(body["command"], command)
            self.assertNotIn("run_folder", body)


class CliChildArgumentTests(CliFixtureMixin, unittest.TestCase):
    """What cli.py hands to run.py, and when the banner is printed."""

    def body_bytes(self, status="error", code=1, message="No mesh"):
        return run_json.dumps(run_json.build_body(status, code, message, project="alpha", run="r1")).encode()

    def test_u11_the_flag_may_stand_anywhere_after_run(self):
        expected = [str(ROOT / "run.py"), str(self.projects / "alpha"), "r1", "--verbose", "--json"]
        for argv in (["run", "alpha", "r1", "--verbose", "--json"], ["run", "alpha", "--json", "r1", "--verbose"],
                     ["run", "--json", "alpha", "r1", "--verbose"], ["run", "alpha", "r1", "--json", "--verbose"],
                     ["run", "--json", "alpha", "--json", "r1", "--verbose"]):
            with self.subTest(argv):
                code, out, _, calls = self.call(argv, child=(1, self.body_bytes()))
                self.assertEqual([c[0] for c in calls], [expected])
                self.assertEqual((code, out), (1, self.body_bytes()))

    def test_the_run_is_derived_when_the_project_has_exactly_one(self):
        r2 = run_layout.run_root(self.projects / "alpha", "r2")
        run_layout.config_file(r2).unlink()                          # alpha now has one run
        _, _, _, calls = self.call(["run", "alpha", "--json"], child=(1, self.body_bytes()))
        self.assertEqual(calls[0][0][1:], [str(self.projects / "alpha"), "r1", "--json"])

    def test_with_json_no_banner_stdout_captured_stderr_left_alone(self):
        _, out, _, calls = self.call(["run", "alpha", "r1", "--json"], child=(1, self.body_bytes()))
        self.assertNotIn(b"$ python", out)
        self.assertEqual(calls[0][1], {"cwd": str(ROOT), "stdout": subprocess.PIPE})

    def test_without_json_banner_and_child_call_are_the_ones_of_before(self):
        code, out, _, calls = self.call(["run", "alpha", "r1", "--verbose"], child=(3, b""))
        self.assertEqual(code, 3)                                    # the child's code, untouched
        self.assertEqual(out.decode(), f"\n  $ python run.py {self.projects / 'alpha'} r1 --verbose\n\n")
        self.assertEqual(calls, [([str(ROOT / "run.py"), str(self.projects / "alpha"), "r1", "--verbose"],
                                  {"cwd": str(ROOT)})])

    def test_execute_keeps_two_arguments_and_the_banner_of_every_other_script(self):
        self.assertEqual(list(inspect.signature(cli.execute).parameters), ["script", "arguments"])
        out = io.StringIO()
        with mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=0)) as fake, \
                contextlib.redirect_stdout(out):
            cli.execute("view.py", ["p", "r1", "--json"])
            cli.execute("run.py", ["p", "r1", "--jsonx"])            # not the exact word
        self.assertIn("$ python view.py p r1 --json", out.getvalue())
        self.assertIn("$ python run.py p r1 --jsonx", out.getvalue())
        self.assertTrue(all("stdout" not in call.kwargs for call in fake.call_args_list))


class SafetyNetTests(CliFixtureMixin, unittest.TestCase):
    """U9: the child is faked. Whatever it does, cli.py writes ONE body, and a body of its own is
    always status error with exit code 1 and the child's raw return code beside it.

    The run the command names was REALLY solved once before (setUpClass): the real summary of a trusted
    result, exit code 0, is on disk in that run folder. A net that read the record on disk when the
    child delivers nothing would find "ok" there; it must answer error and leave the file alone."""

    ARGV = ["run", "solved", "r1", "--json"]

    @classmethod
    def setUpClass(cls):
        cls._class_tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._class_tmp.cleanup)
        cls.workspace = cases.new_workspace(cls._class_tmp.name)
        cls.solved = beam.make_project(cls.workspace / "projects", "solved")
        with contextlib.redirect_stdout(io.StringIO()):
            beam.write_run(cls.solved, "r1", loads=GENTLE)
            mesh_menu.build_run_mesh(cls.solved, "r1", "tet", 10.0)
        cls.summary = run_layout.summary_file(run_layout.run_root(cls.solved, "r1"))
        cls.summary_bytes = solve_once(cls.workspace, "solved", "r1")

    def setUp(self):
        # not the alpha fixture of the mixin: the workspace with the solved run, shared by the class
        # (the child is faked in every test here, so nothing writes into it)
        self.projects = self.workspace / "projects"

    def net(self, returncode, stdout=b""):
        assert_trusted_summary(self.summary)             # the ok record is on disk before the faked child
        code, out, err, calls = self.call(self.ARGV, child=(returncode, stdout))
        self.assertEqual([c[0][1:] for c in calls], [[str(self.solved), "r1", "--json"]])    # that very run
        body = one_body(self, out)
        check_schema(self, body, code, extra={"child_exit_code"})
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1))
        self.assertEqual(body["child_exit_code"], returncode)
        self.assertIn(f"child_exit_code {returncode}", body["message"])
        self.assertEqual([body[k] for k in ("project", "run", "run_folder", "summary_path")], [None] * 4)
        self.assertEqual(self.summary.read_bytes(), self.summary_bytes)      # and it is left as it was
        return body, err

    def test_a_child_without_a_body_for_return_codes_2_3_0_and_a_signal(self):
        for returncode in (2, 3, 0, -9, 1):
            with self.subTest(returncode):
                body, err = self.net(returncode)
                self.assertEqual(err, "")
        self.assertIn("ended by signal 9", self.net(-9)[0]["message"])
        self.assertIn("exit code 3", self.net(3)[0]["message"])

    def test_the_check_of_this_class_fails_on_a_net_that_reads_the_record_on_disk(self):
        """Proof that the cases of this class can fail. A net that answers from the run_summary.txt on
        disk when the child delivers nothing (put in place in memory, for this test only) finds the
        trusted record of the earlier solve and says ok, exit 0; the check of net() refuses that."""
        def reading_net(command, printable):
            subprocess.run(command, cwd=str(ROOT), stdout=subprocess.PIPE)
            summary = run_layout.summary_file(run_layout.run_root(Path(command[2]), command[3]))
            word = summary_status_word(summary)
            return cli._emit_run_json(run_json.build_body(
                word, EXIT_OF[word], "", project=Path(command[2]).name, run=command[3],
                run_folder=str(summary.parent), summary_path=str(summary)))

        with mock.patch.object(cli, "_relay_run_json", reading_net):
            code, out, _, _ = self.call(self.ARGV, child=(2, b""))
            self.assertEqual((code, json.loads(out)["status"]), (0, "ok"))
            with self.assertRaises(AssertionError):
                self.net(2)
        self.net(2)                                      # the real net: error, exit 1

    def test_stray_text_around_a_body_goes_to_stderr_and_the_net_answers(self):
        good = run_json.dumps(run_json.build_body("ok", 0, "", project="solved", run="r1")).encode()
        for label, data in (("before", b"Solving...\n" + good), ("after", good + b"late line\n"),
                            ("only text", b"no json at all\n"), ("two bodies", good + good)):
            with self.subTest(label):
                body, err = self.net(0, data)
                self.assertEqual(err, data.decode())                # nothing the child wrote is lost

    def test_a_body_that_does_not_match_the_return_code_is_never_passed_on(self):
        ok = run_json.dumps(run_json.build_body("ok", 0, "", project="solved", run="r1")).encode()
        untrusted = run_json.dumps(run_json.build_body("untrusted", 2, "m", untrusted_reasons=["r"])).encode()
        stop = run_json.dumps(run_json.build_body("resource_stop", 3, "m", stop_reason="x")).encode()
        for label, returncode, data in (("ok body, killed child", -9, ok), ("ok body, exit 1", 1, ok),
                                        ("untrusted body, exit 0", 0, untrusted), ("stop body, exit 2", 2, stop),
                                        ("ok word with code 2", 2, ok.replace(b'"exit_code": 0', b'"exit_code": 2'))):
            with self.subTest(label):
                self.net(returncode, data)

    def test_a_matching_body_is_passed_on_byte_for_byte_with_the_childs_code(self):
        for status, code, extra in (("ok", 0, {}), ("untrusted", 2, dict(untrusted_reasons=["yield"])),
                                    ("resource_stop", 3, dict(stop_reason="node_ceiling")),
                                    ("error", 1, dict(check_id="X")), ("unknown_run", 1, {}),
                                    ("usage_error", 2, {})):
            with self.subTest(status):
                data = run_json.dumps(run_json.build_body(status, code, "" if status == "ok" else "caf\u00e9",
                                                          project="solved", **extra)).encode()
                got_code, out, err, _ = self.call(self.ARGV, child=(code, data))
                self.assertEqual((got_code, out, err), (code, data, ""))
        self.assertEqual(self.summary.read_bytes(), self.summary_bytes)


class RunRecordTests(unittest.TestCase):
    """run.py in process: the record hand-over of run() and the body of json_body()."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.make_project(Path(self._tmp.name).resolve())
        self.run_dir = beam.write_run(self.project, "r1", loads=GENTLE)        # no mesh: run() raises early
        self.summary = run_layout.summary_file(self.run_dir)

    def body(self, argv, **patches):
        """json_body(argv) with the human text caught; patches replace attributes of run.py."""
        err = io.StringIO()
        with contextlib.ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(run_module, name, value))
            stack.enter_context(contextlib.redirect_stderr(err))
            stack.enter_context(contextlib.redirect_stdout(err))
            body = run_module.json_body(argv)
        check_schema(self, body, body["exit_code"], extra=set(body) & {"check_id"})
        return body, err.getvalue()

    def argv(self, *more):
        return [str(self.project), "r1", "--json", *more]

    def test_main_calls_run_with_exactly_the_keywords_of_before(self):
        with mock.patch.object(run_module, "run", return_value=0) as fake:
            self.assertEqual(run_module.main([str(self.project), "r1", "--no-vtu"]), 0)
        self.assertEqual(fake.call_args.args, ())
        self.assertEqual(fake.call_args.kwargs, dict(
            project_dir=self.project, run_name="r1", export_vtu=False, verbose=False, report=True,
            accept_resource_risk=()))

    def test_main_in_process_refuses_json_and_starts_nothing(self):
        with mock.patch.object(run_module, "run") as fake:
            with self.assertRaises(PipelineError) as ctx:
                run_module.main(self.argv())
        self.assertIn("--json", str(ctx.exception))
        fake.assert_not_called()

    def test_the_record_is_emptied_then_filled_by_this_call(self):
        record = {"status": "COMPLETED - result trusted", "_summary_path": "/old/run_summary.txt", "stale": 1}
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(PipelineError):
            run_module.run(self.project, "r1", export_vtu=False, quiet=True, record=record)
        self.assertNotIn("stale", record)
        self.assertEqual(record["status"], "ERROR - run NOT completed")
        self.assertEqual((record["project"], record["run"]), (self.project.name, "r1"))
        self.assertEqual(record["_run_folder"], str(self.run_dir))
        self.assertEqual(record["_summary_path"], str(self.summary))
        self.assertTrue(self.summary.is_file())

    def test_a_missing_run_leaves_the_record_empty(self):
        # one dict reused by a caller: it holds the facts of an earlier, trusted call
        record = {"status": "COMPLETED - result trusted", "_summary_path": "/old/run_summary.txt", "stale": 1}
        with self.assertRaises(PipelineError):
            run_module.run(self.project, "nosuch", record=record)
        self.assertEqual(record, {})                 # emptied first, also when the call is refused
        self.assertFalse(run_layout.run_root(self.project, "nosuch").exists())

    def test_u12_a_failed_summary_write_is_never_reported_as_written(self):
        # The run is REALLY solved once (here in process): a real trusted summary, exit code 0, is on disk.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mesh_menu.build_run_mesh(self.project, "r1", "tet", 10.0)
            self.assertEqual(run_module.run(self.project, "r1", export_vtu=False, quiet=True), 0)
        assert_trusted_summary(self.summary)
        old = self.summary.read_bytes()
        # Then its configuration is changed so that the next command ends in an error of its own (a
        # pre-solve refusal), and the summary of THAT command cannot be written. G-H.14.2.a CHANGED
        # THIS ON PURPOSE: the earlier summary used to stay on disk (bytes equal); run.run now removes
        # it when the run starts, so a failed write leaves NO summary.
        run_layout.config_file(self.run_dir).write_text(PRESOLVE_TEXT, encoding="utf-8")
        with mock.patch.object(run_summary, "write_run_summary", side_effect=OSError("disk full")):
            body, err = self.body(self.argv())
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIsNone(body["summary_path"])                      # no summary of this command
        self.assertEqual(body["run_folder"], str(self.run_dir))
        self.assertIn(ERROR_BLOCK + body["message"] + "\n\n", err)   # the message is this run's own error text
        self.assertEqual(body["check_id"], "SYMMETRY_PLANE_INVALID")
        self.assertTrue(old)                                         # there WAS a trusted summary before
        self.assertFalse(self.summary.exists())                      # and it is gone: removed at the start
        self.assertIn("run_summary.txt could not be written: disk full", err)

    def test_unknown_run_is_decided_by_the_existence_test_not_by_the_message(self):
        body, err = self.body([str(self.project), "nosuch", "--json"])
        self.assertEqual((body["status"], body["project"], body["run"]), ("unknown_run", self.project.name, None))
        self.assertIn("PIPELINE ERROR", err)
        # the same words from a LATER PipelineError of an EXISTING run are an error, not unknown_run
        words = body["message"]
        body, _ = self.body(self.argv(), run=mock.Mock(side_effect=PipelineError(words)))
        self.assertEqual((body["status"], body["message"]), ("error", words))
        # a project folder that is not there is not an unknown RUN of a project: no project is named
        missing = self.project.parent / "nosuchfolder"
        body, err = self.body([str(missing), "r1", "--json"])
        self.assertEqual((body["status"], body["exit_code"], body["project"], body["run"]),
                         ("unknown_project", 1, None, None))
        self.assertIn("PIPELINE ERROR", err)
        self.assertFalse(missing.exists())

    def test_an_unexpected_exception_is_an_error_body(self):
        body, err = self.body(self.argv(), run=mock.Mock(side_effect=RuntimeError("boom")))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertEqual(body["message"], "UNEXPECTED ERROR: RuntimeError: boom")
        self.assertIn("UNEXPECTED ERROR", err)

    def test_a_system_exit_inside_the_run_is_an_error_body(self):
        body, _ = self.body(self.argv(), run=mock.Mock(side_effect=SystemExit(7)))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("SystemExit(7)", body["message"])

    def test_a_stop_before_any_phrase_is_set_is_a_resource_stop(self):
        stop = policy.ResourceStop("RAM too small", reason="ram_minimum")
        body, err = self.body(self.argv(), run=mock.Mock(side_effect=stop))
        self.assertEqual((body["status"], body["exit_code"], body["stop_reason"]), ("resource_stop", 3, "ram_minimum"))
        self.assertIn("RESOURCE STOP - the run was NOT completed", err)

    def test_the_status_is_never_worked_out_from_the_exit_number(self):
        def returns(code, phrase):
            def fake(**kwargs):
                kwargs["record"].update(status=phrase, project="p", run="r1", untrusted=["a reason"])
                return code
            return fake

        # exit 2 with the phrase of a trusted result: NOT "untrusted"; the pair is refused loudly
        body, _ = self.body(self.argv(), run=returns(2, "COMPLETED - result trusted"))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        self.assertIn("INTERNAL ERROR", body["message"])
        # exit 0 with the phrase of an untrusted result: NOT "ok"
        body, _ = self.body(self.argv(), run=returns(0, "COMPLETED - RESULT NOT TRUSTED"))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        # a phrase the table does not know: an error, never a guess
        body, _ = self.body(self.argv(), run=returns(0, "SOMETHING NEW"))
        self.assertEqual((body["status"], body["exit_code"]), ("error", 1))
        # the two pairs that belong together
        body, _ = self.body(self.argv(), run=returns(0, "COMPLETED - result trusted"))
        self.assertEqual(body["status"], "ok")
        body, _ = self.body(self.argv(), run=returns(2, "COMPLETED - RESULT NOT TRUSTED"))
        self.assertEqual((body["status"], body["untrusted_reasons"]), ("untrusted", ["a reason"]))

    def test_usage_error_and_help_are_usage_error_exit_2(self):
        body, err = self.body(self.argv("--accept-resource-risk", "bogus"))
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("invalid choice: 'bogus'", body["message"])
        self.assertIn("usage: ", err)
        body, err = self.body(self.argv("--help"))
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertIn("--help", body["message"])
        self.assertIn("show this help message", err)


class RealProcessTests(unittest.TestCase):
    """`cli.py run ... --json` as a REAL process; stdout and stderr on separate pipes."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.workspace = cases.new_workspace(cls._tmp.name)
        cls.project = beam.make_project(cls.workspace / "projects")              # named "beamcopy"
        with contextlib.redirect_stdout(io.StringIO()):
            for run, loads in (("ok_default", GENTLE), ("ok_verbose", GENTLE), ("over", OVERLOAD),
                               ("human", GENTLE), ("usage", GENTLE), ("nowrite", GENTLE)):
                beam.write_run(cls.project, run, loads=loads)
                mesh_menu.build_run_mesh(cls.project, run, "tet", 10.0)
            beam.write_run(cls.project, "ok_hex", loads=GENTLE)
            sizing.size_hex_mesh(cls.project, "ok_hex", target_nodes=7_000, ram_bytes=8 * GIB)
            beam.write_run(cls.project, "stopped", loads=GENTLE)
            try:
                sizing.size_tet_mesh(cls.project, "stopped", size=15.0, ram_bytes=8 * GIB)
            except policy.ResourceStop:
                pass                                   # the rejected 15 mm mesh stays as the run's mesh
            else:
                raise AssertionError("fixture: the 15 mm tet mesh was not stopped")
        beam.write_run(cls.project, "nomesh", loads=GENTLE)
        beam.write_run_text(cls.project, "presolve", PRESOLVE_TEXT)
        beam.write_run_text(cls.project, "boom", BOOM_TEXT)

    def run_dir(self, run):
        return run_layout.run_root(self.project, run)

    def fea_json(self, *argv, extra=()):
        self.started_ns = time.time_ns()                 # taken before the process is started
        done = cases.fea(self.workspace, ["run", *argv])
        body = one_body(self, done.stdout)
        check_schema(self, body, done.returncode, extra)
        return done, body, done.stderr.decode("utf-8")

    def assert_started(self, body, run):
        """The facts of a run THIS command (the last fea_json) started and whose summary it wrote. The
        file at summary_path is opened here: its Status line maps to the body's status, its Exit code
        line equals the body's exit_code, and it was written after the command was started (several
        commands start the same run in this class: the file must not be an earlier command's)."""
        self.assertEqual((body["project"], body["run"]), ("beamcopy", run))
        self.assertEqual(body["run_folder"], str(self.run_dir(run)))
        self.assertEqual(body["summary_path"], str(run_layout.summary_file(self.run_dir(run))))
        self.assertEqual(summary_status_word(body["summary_path"]), body["status"])
        self.assertEqual(summary_line(body["summary_path"], EXIT_PREFIX), str(body["exit_code"]))
        # WINDOWS-UNTESTED [W-057]: a file's modification time has sub-second resolution and is never earlier than a time.time_ns() read before the write | RISK: LOW | VERIFY: a Windows run of RealProcessTests passes this comparison on every case (a file system with 1 or 2 second stamps would fail it wrongly)
        self.assertGreaterEqual(os.stat(body["summary_path"]).st_mtime_ns, self.started_ns)

    def test_u1_the_default_command_on_a_tet_mesh_is_ok(self):
        done, body, err = self.fea_json("beamcopy", "ok_default", "--json")
        self.assertEqual((body["status"], done.returncode), ("ok", 0))
        self.assert_started(body, "ok_default")
        run_dir = self.run_dir("ok_default")
        # the default command: the report and the VTU were written, and the human text is on stderr
        self.assertTrue(run_layout.report_file(run_dir, "ok_default").is_file())
        self.assertTrue([p for p in run_layout.raw_dir(run_dir).iterdir() if p.suffix == ".vtu"])
        for needed in ("RESULT SUMMARY", "BALANCED", "View the results:", "Report saved:"):
            self.assertIn(needed, err)
        self.assertEqual(sorted(p.name for p in run_dir.iterdir()),
                         ["mesh", "report", "results", "run_config.py", "run_summary.txt", "setup"])

    def test_u10_verbose_keeps_stdout_pure_and_gmsh_text_on_stderr(self):
        done, body, err = self.fea_json("beamcopy", "ok_verbose", "--json", "--verbose")
        self.assertEqual((body["status"], done.returncode), ("ok", 0))
        self.assert_started(body, "ok_verbose")
        self.assertIn("Info    : Reading", err)                     # Gmsh's own output, written at C level
        self.assertIn("FEA PIPELINE - beamcopy / ok_verbose", err)   # the logging console handler

    def test_a_hex_mesh_gives_the_same_body_shape(self):
        done, body, err = self.fea_json("beamcopy", "ok_hex", "--json", "--no-report", "--no-vtu")
        self.assertEqual((body["status"], done.returncode), ("ok", 0))
        self.assert_started(body, "ok_hex")
        self.assertIn("Mesh type     : hex", Path(body["summary_path"]).read_text(encoding="utf-8"))
        self.assertEqual(sorted(p.name for p in self.run_dir("ok_hex").iterdir()),
                         ["mesh", "results", "run_config.py", "run_summary.txt", "setup"])   # no new file

    def test_an_overloaded_run_is_untrusted_with_the_pipelines_own_reasons(self):
        done, body, err = self.fea_json("beamcopy", "over", "--json", "--no-report", "--no-vtu")
        self.assertEqual((body["status"], done.returncode), ("untrusted", 2))
        self.assert_started(body, "over")
        self.assertEqual(len(body["untrusted_reasons"]), 1, body["untrusted_reasons"])     # exactly one reason
        self.assertIn("yield", body["untrusted_reasons"][0].lower())
        summary = Path(body["summary_path"]).read_text(encoding="utf-8")
        written = [line[len("Not trusted : "):] for line in summary.splitlines() if line.startswith("Not trusted : ")]
        self.assertEqual(body["untrusted_reasons"], written)        # as the pipeline wrote them
        self.assertIn("EXIT CODE 2 - RESULT NOT TRUSTED", err)
        # the same command without --json ends with the same exit code, and its text is on stdout
        human = cases.fea(self.workspace, ["run", "beamcopy", "over", "--no-report", "--no-vtu"])
        self.assertEqual(human.returncode, done.returncode)
        self.assertIn("EXIT CODE 2 - RESULT NOT TRUSTED", human.stdout.decode("utf-8"))

    def test_a_rejected_mesh_is_a_resource_stop_with_the_token_of_the_stop_record(self):
        done, body, err = self.fea_json("beamcopy", "stopped", "--json")
        self.assertEqual((body["status"], done.returncode), ("resource_stop", 3))
        self.assert_started(body, "stopped")
        record = json.loads(run_layout.resource_stop_file(self.run_dir("stopped")).read_text(encoding="utf-8"))
        self.assertEqual(body["stop_reason"], record["reason"])
        self.assertEqual(body["stop_reason"], "mesh_stopped")
        self.assertIn("RESOURCE STOP - the run was NOT completed", err)
        self.assertIn("MESH STOPPED", body["message"])
        # the same command without --json ends with the same exit code and the same stop block
        human = cases.fea(self.workspace, ["run", "beamcopy", "stopped"])
        self.assertEqual(human.returncode, done.returncode)
        stop_block = "\n" + "=" * 70 + "\nRESOURCE STOP - the run was NOT completed\n" + "=" * 70 + "\n"
        self.assertEqual(human.stderr.decode("utf-8"), stop_block + body["message"] + "\n\n")
        self.assertTrue(err.endswith(human.stderr.decode("utf-8")))

    def test_u4_no_mesh_is_an_error_and_stderr_is_the_human_block(self):
        done, body, err = self.fea_json("beamcopy", "nomesh", "--json")
        self.assertEqual((body["status"], done.returncode), ("error", 1))
        self.assert_started(body, "nomesh")
        message = "No mesh has been built for beamcopy/nomesh. Build one first via the 'Mesh (Create/Edit)' menu."
        self.assertEqual(body["message"], message)
        self.assertEqual(err, ERROR_BLOCK + message + "\n\n")       # byte for byte the text without --json

    def test_run_py_itself_started_directly_gives_the_same_body(self):
        direct = subprocess.run([sys.executable, str(ROOT / "run.py"), str(self.project), "nomesh", "--json"],
                                cwd=str(ROOT), env=dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(self.workspace)),
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
        body = one_body(self, direct.stdout)
        check_schema(self, body, direct.returncode)
        _, through_cli, _ = self.fea_json("beamcopy", "nomesh", "--json")
        self.assertEqual(body, through_cli)

    def test_run_py_started_directly_on_a_folder_that_is_not_there_is_unknown_project(self):
        missing = self.workspace / "projects" / "nosuchfolder"

        def direct(*flags):
            return subprocess.run([sys.executable, str(ROOT / "run.py"), str(missing), "r1", *flags],
                                  cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, timeout=600,
                                  env=dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(self.workspace)))

        done = direct("--json")
        body = one_body(self, done.stdout)
        check_schema(self, body, done.returncode)
        self.assertEqual((body["status"], done.returncode), ("unknown_project", 1))
        # no project was established: the body does not name a folder that is not there as the project
        self.assertEqual([body[k] for k in ("project", "run", "run_folder", "summary_path")], [None] * 4)
        self.assertIn(f"No project folder at {missing} (not a directory).", body["message"])
        self.assertFalse(missing.exists())               # nothing was created
        # the human text and the exit code are the ones of the same command without --json
        human = direct()
        self.assertEqual((human.returncode, human.stdout), (1, b""))
        self.assertEqual(done.stderr, human.stderr)
        self.assertTrue(human.stderr.decode("utf-8").startswith(ERROR_BLOCK + "Run 'r1' does not exist"))

    def test_a_bad_flag_value_is_usage_error_not_untrusted_and_touches_no_summary(self):
        # The run was REALLY solved once: its real summary (trusted, exit code 0) is on disk before the
        # command that is not accepted. That command must report neither that record nor its path.
        old = solve_once(self.workspace, "beamcopy", "usage")
        summary = run_layout.summary_file(self.run_dir("usage"))
        done, body, err = self.fea_json("beamcopy", "usage", "--accept-resource-risk", "bogus", "--json")
        self.assertEqual((body["status"], done.returncode), ("usage_error", 2))     # exit 2: not untrusted, not ok
        self.assertEqual([body[k] for k in ("project", "run", "run_folder", "summary_path")], [None] * 4)
        self.assertEqual(summary.read_bytes(), old)
        if cases.same_python(GOLDEN):
            self.assertEqual(err, GOLDEN["cases"]["run_bad_flag_value"]["stderr"])   # argparse's own text
        else:
            self.assertIn("usage: ", err)                # worded by another Python: not compared as text
        # an abbreviation of the flag is a usage error as before, and --help runs nothing
        done, body, err = self.fea_json("beamcopy", "usage", "--json", "--js")
        self.assertEqual((body["status"], body["message"]), ("usage_error", "unrecognized arguments: --js"))
        done, body, err = self.fea_json("beamcopy", "usage", "--json", "--help")
        self.assertEqual((body["status"], done.returncode), ("usage_error", 2))
        self.assertIn("show this help message", err)
        self.assertEqual(summary.read_bytes(), old)
        assert_trusted_summary(summary)

    def test_unknown_project_and_run_left_out_are_answered_by_cli_alone(self):
        for argv, status in ((["nosuch", "r1", "--json"], "unknown_project"), (["--json"], "unknown_project"),
                             (["beamcopy", "--json"], "ambiguous_run")):
            with self.subTest(argv):
                done, body, err = self.fea_json(*argv)
                self.assertEqual((body["status"], done.returncode, err), (status, 1, ""))
                self.assertEqual((body["run"], body["run_folder"], body["summary_path"]), (None, None, None))

    def test_u7_an_unknown_run_is_unknown_run_and_creates_nothing(self):
        done, body, err = self.fea_json("beamcopy", "nosuchrun", "--json")
        self.assertEqual((body["status"], done.returncode), ("unknown_run", 1))
        self.assertEqual([body[k] for k in ("project", "run", "run_folder", "summary_path")],
                         ["beamcopy", None, None, None])
        self.assertFalse(self.run_dir("nosuchrun").exists())
        self.assertIn("Run 'nosuchrun' does not exist as a complete run", body["message"])
        self.assertTrue(err.startswith(ERROR_BLOCK))

    def test_u11_both_positions_of_the_flag_give_the_same_body(self):
        bodies = [self.fea_json(*argv)[1] for argv in (("beamcopy", "nomesh", "--json"),
                                                       ("beamcopy", "--json", "nomesh"),
                                                       ("--json", "beamcopy", "nomesh"))]
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(bodies[0], bodies[2])
        self.assertEqual((bodies[0]["status"], bodies[0]["run"]), ("error", "nomesh"))

    @unittest.skipIf(not hasattr(os, "geteuid"),
                     "POSIX only: there the folder's rights decide whether a read-only file is removed")
    def test_u12_a_read_only_earlier_summary_is_removed_and_the_run_writes_its_own(self):
        # The run was REALLY solved once: its real summary (trusted, exit code 0) is on disk and is
        # made read-only. Then its configuration is changed so that the next command ends in an
        # error of its own (a pre-solve refusal). G-H.14.2.a CHANGED THIS ON PURPOSE: the read-only
        # file used to refuse the write and stay as the earlier run's trusted record; run.run now
        # removes the earlier file when the run starts, so the command writes its OWN summary.
        old = solve_once(self.workspace, "beamcopy", "nowrite")
        summary = run_layout.summary_file(self.run_dir("nowrite"))
        run_layout.config_file(self.run_dir("nowrite")).write_text(PRESOLVE_TEXT, encoding="utf-8")
        summary.chmod(0o444)
        done, body, err = self.fea_json("beamcopy", "nowrite", "--json", extra={"check_id"})
        self.assertEqual((body["status"], done.returncode), ("error", 1))
        self.assertEqual(body["summary_path"], str(summary))
        self.assertEqual(body["run_folder"], str(self.run_dir("nowrite")))
        self.assertIn(ERROR_BLOCK + body["message"] + "\n\n", err)   # the message is this run's own error text
        self.assertEqual(body["check_id"], "SYMMETRY_PLANE_INVALID")
        self.assertNotEqual(summary.read_bytes(), old)
        self.assertEqual(summary_line(summary, STATUS_PREFIX), "ERROR - run NOT completed")   # this command's own
        self.assertNotIn("(run_summary.txt could not be written:", err)

    def test_u13_a_presolve_refusal_carries_the_check_id_of_the_stderr_line(self):
        done, body, err = self.fea_json("beamcopy", "presolve", "--json", extra={"check_id"})
        self.assertEqual((body["status"], done.returncode), ("error", 1))
        ids = [line[len("Check id: "):] for line in err.splitlines() if line.startswith("Check id: ")]
        self.assertEqual(ids, [body["check_id"]])
        self.assertEqual(body["check_id"], "SYMMETRY_PLANE_INVALID")
        self.assert_started(body, "presolve")

    def test_an_unexpected_exception_in_a_real_process_is_an_error_body(self):
        done, body, err = self.fea_json("beamcopy", "boom", "--json")
        self.assertEqual((body["status"], done.returncode), ("error", 1))
        self.assertTrue(body["message"].startswith("UNEXPECTED ERROR: TypeError"), body["message"])
        self.assertIn("UNEXPECTED ERROR", err)
        self.assert_started(body, "boom")

    def test_u15_a_typed_prefix_gives_the_full_project_name(self):
        done, body, err = self.fea_json("beamc", "nomesh", "--json")
        self.assertEqual((body["status"], body["project"], body["run"]), ("error", "beamcopy", "nomesh"))

    def test_status_ok_says_nothing_about_a_report_that_was_not_written(self):
        # The report is asked for (the default) but its input, the VTU, is switched off: no report.
        done, body, err = self.fea_json("beamcopy", "human", "--json", "--no-vtu")
        self.assertEqual((body["status"], done.returncode, body["message"]), ("ok", 0, ""))
        self.assert_started(body, "human")
        self.assertFalse(run_layout.report_file(self.run_dir("human"), "human").exists())
        last = Path(body["summary_path"]).read_text(encoding="utf-8").splitlines()[-1]
        self.assertTrue(last.startswith("HTML report NOT written: "), last)

    def test_a_workspace_that_is_not_absolute_ends_cli_with_no_body(self):
        """One of the endings with NO body named in the schema: stdout is empty, the text is on stderr."""
        done = cases.fea(self.workspace, ["run", "beamcopy", "nomesh", "--json"],
                         extra_env={"FEA_WORKSPACE": "not/absolute"})
        self.assertEqual((done.returncode, done.stdout), (1, b""))
        self.assertIn("FEA_WORKSPACE must be an absolute path", done.stderr.decode("utf-8"))

    def test_without_json_a_solved_run_still_prints_on_stdout(self):
        done = cases.fea(self.workspace, ["run", "beamcopy", "human", "--no-report", "--no-vtu"])
        out, err = done.stdout.decode("utf-8"), done.stderr.decode("utf-8")
        self.assertEqual(done.returncode, 0, err)
        self.assertTrue(out.startswith(f"\n  $ python run.py {self.project} human --no-report --no-vtu\n\n"))
        for needed in ("RESULT SUMMARY", "BALANCED", "View the results:"):
            self.assertIn(needed, out)
            self.assertNotIn(needed, err)
        with self.assertRaises(ValueError):
            json.loads(out)


if __name__ == "__main__":
    unittest.main()
