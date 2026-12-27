"""GM.2.2.a: result envelope, coverage table, name guard and subprocess runner of the MCP door.

One test class per table of the leaf's case list: TableA (body word -> envelope status), TableN
(what is NOT a body), TableI (imports, malformed coverage file), TableG (the guard: no process),
TableP (the process: stdin, environment, pipes, time limit), TableR (the real pipeline, tet and hex).

Run with:
    python -m unittest tests.test_mcp_runner_gm22a -v
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import coverage, envelope, runner

ROOT = Path(__file__).resolve().parent.parent

# The fake child: a script the test writes as <fake root>/cli.py and <fake root>/tagging/resolve.py.
# It does what the plan file (env GM22A_PLAN) says and writes a marker with its argv, its
# environment, the bytes it read from stdin and its pid. Every fake child is a REAL process.
FAKE_CHILD = r'''
import json, os, signal, subprocess, sys, time
plan = json.loads(open(os.environ["GM22A_PLAN"], encoding="utf-8").read())
seen = {"argv": sys.argv, "env": dict(os.environ), "pid": os.getpid(), "cwd": os.getcwd()}
if plan.get("read_stdin"):
    seen["stdin_bytes"] = len(sys.stdin.buffer.read())
if plan.get("grandchild"):
    grandchild = subprocess.Popen([sys.executable, "-c", plan["grandchild"]])
    seen["grandchild_pid"] = grandchild.pid
    if plan.get("wait_grandchild"):
        grandchild.wait()
with open(plan["marker"], "w", encoding="utf-8") as handle:
    json.dump(seen, handle)
sys.stdout.buffer.write(plan.get("stdout", "").encode("utf-8") * plan.get("stdout_times", 1))
sys.stdout.buffer.write(plan.get("stdout_end", "").encode("utf-8"))
sys.stdout.flush()
sys.stderr.buffer.write(plan.get("stderr", "").encode("utf-8") * plan.get("stderr_times", 1))
sys.stderr.buffer.write(plan.get("stderr_end", "").encode("utf-8"))
sys.stderr.flush()
if plan.get("sleep"):
    time.sleep(plan["sleep"])
if plan.get("kill_self"):
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(plan.get("code", 0))
'''

PARAMS = {
    "list": {},
    "summary": {"project": "mbeam", "run": "r1"},
    "run": {"project": "mbeam", "run": "r1"},
    "mesh": {"project": "mbeam", "run": "r1", "hex": False},
    "tag": {"project": "mbeam"},
    "reaction": {"project": "mbeam", "run": "r1", "tag": "FIXED"},
    "presolve-check": {"project": "mbeam", "run": "r1"},
    "tagging.resolve": {"project": "mbeam", "dim": "face", "criteria": {"size_min": 1}},
    "status": {"project": "mbeam"},
    "materials": {},
    "view": {"project": "mbeam", "run": "r1"},
    "start-run": {"project": "mbeam", "run": "r1"},        # the three job commands (GM.4.2.b)
    "run-status": {"project": "mbeam", "run": "r1"},
    "stop-run": {"project": "mbeam", "run": "r1"},
}
# The two WRITING commands (GM.3.2.a), for the rows that only need a call the checks let pass (the
# fake child reads no standard input). Kept out of PARAMS: the G rows there hold the rules of an
# EXISTING project and run name; the rules of a new name, of a STEP path and of a configuration
# stand in tests/test_mcp_write_tools_gm32a.py.
STEP_FIXTURE = sorted(path for path in (Path(__file__).resolve().parent / "fixtures" / "step").iterdir()
                      if path.suffix.lower() in (".step", ".stp"))[0]
WRITING_PARAMS = {
    "new": {"name": "pnew", "step_path": str(STEP_FIXTURE)},
    "setup": {"project": "mbeam", "run": "rnew", "config": {"material": "ss304"}},
    # GM.20.2.a: copy-run and the two renames (their own rows: tests/test_mcp_copy_rename_gm202a.py)
    "copy-run": {"project": "mbeam", "run": "r1", "new_run": "rcopy"},
    "rename-run": {"project": "mbeam", "run": "r1", "new_run": "rnamed"},
    "rename-project": {"project": "mbeam", "new_project": "mbeam2"},
    # GM.20.2.b1: edit-run and untag (their own rows: tests/test_mcp_edit_untag_gm202b1.py)
    "edit-run": {"project": "mbeam", "run": "r1", "force": {"tag": "LOAD", "value": -250.5}},
    "untag": {"project": "mbeam", "run": "r1", "tag": "LOAD"},
    # GM.20.2.b3: start-study (its own rows: tests/test_mcp_study_tool_gm202b3.py)
    "start-study": {"project": "mbeam", "run": "r1", "sizes": [5, 4]},
    # GM.20.2.c1: the picture door (its own rows: tests/test_picture_door_gm202c1.py)
    "view-picture": {"project": "mbeam", "run": "r1", "field": "U"},
    # GM.20.2.c: the determinism check's door (its own rows: tests/test_mcp_check_tool_gm202c.py)
    "start-check": {"project": "mbeam", "run": "r1"},
}


class FX:
    """The module's fixture (setUpModule): the fake root and the name-only workspace."""
    count = 0


def setUpModule():
    FX.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(FX.tmp.cleanup)
    FX.base = Path(FX.tmp.name).resolve()
    FX.root = FX.base / "root"
    (FX.root / "tagging").mkdir(parents=True)
    (FX.root / "cli.py").write_text(FAKE_CHILD, encoding="utf-8")
    (FX.root / "tagging" / "__init__.py").write_text("", encoding="utf-8")
    (FX.root / "tagging" / "resolve.py").write_text(FAKE_CHILD, encoding="utf-8")
    FX.workspace = fake_workspace(FX.base / "fake")
    FX.env = {k: v for k, v in os.environ.items() if k != "FEA_WORKSPACE"}
    FX.env["FEA_WORKSPACE"] = str(FX.workspace)


def call(command, params, plan=None, env=None, started=None, **options):
    """runner.run_command on the fake root. Returns (envelope, the launch calls a spy saw, what the
    fake child wrote to its marker or None when no child ran). started(process) is called with
    each process the runner started, before the runner waits for it."""
    FX.count += 1
    marker = FX.base / f"marker_{FX.count}.json"
    plan_file = FX.base / f"plan_{FX.count}.json"
    plan_file.write_text(json.dumps(dict(plan or {}, marker=str(marker))), encoding="utf-8")
    child_env = dict(FX.env if env is None else env, GM22A_PLAN=str(plan_file))
    real_popen = subprocess.Popen
    launches = []

    def spy(*args, **kwargs):
        launches.append((args, kwargs))
        process = real_popen(*args, **kwargs)
        if started is not None:
            started(process)
        return process

    options.setdefault("root", FX.root)
    with mock.patch.object(runner.subprocess, "Popen", spy):
        result = runner.run_command(command, params, environ=child_env, **options)
    seen = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
    return result, launches, seen

PASSED, FAILED = "PRESOLVE_CHECKS_PASSED", "PRESOLVE_CHECKS_FAILED"
CONFIG_LOAD_ERROR, INTERNAL_ERROR = "CONFIG_LOAD_ERROR", "INTERNAL_ERROR"

# Table A, written here independently of coverage.json: command -> (the body's command key,
# {status word: (exit code, envelope status)}).
A_ROWS = {
    "list": ("list", {"ok": (0, "ok"), "no_projects": (1, "error")}),
    "summary": ("summary", {"ok": (0, "ok"), "no_summary": (1, "error"), "unknown_run": (1, "error"),
                            "ambiguous_run": (1, "error"), "unknown_project": (1, "error"),
                            "error": (1, "error"), "usage_error": (2, "error")}),
    "run": ("run", {"ok": (0, "ok"), "untrusted": (2, "untrusted"), "resource_stop": (3, "resource_stop"),
                    "error": (1, "error"), "unknown_run": (1, "error"), "unknown_project": (1, "error"),
                    "ambiguous_run": (1, "error"), "usage_error": (2, "error"), "locked": (1, "error")}),
    "mesh": ("mesh", {"ok": (0, "ok"), "resource_stop": (3, "resource_stop"), "error": (1, "error"),
                      "unknown_project": (1, "error"), "unknown_run": (1, "error"),
                      "ambiguous_run": (1, "error"), "usage_error": (2, "error"), "locked": (1, "error"),
                      "target_undecided": (3, "error")}),     # GM.3.2.b1: exit 3, and NOT a resource stop
    "tag": ("tagging.pick", {"ok": (0, "ok"), "unknown_project": (1, "error"), "error": (1, "error"),
                             "usage_error": (2, "error")}),
    "reaction": (None, {"ok": (0, "ok"), "refused": (1, "error")}),
    "presolve-check": ("presolve-check", {PASSED: (0, "ok"), FAILED: (1, "error"),
                                          CONFIG_LOAD_ERROR: (3, "error"), INTERNAL_ERROR: (4, "error")}),
    "tagging.resolve": ("tagging.resolve", {"ok": (0, "ok"), "ambiguous": (1, "error"), "no_match": (1, "error"),
                                            "unknown_project": (1, "error"), "error": (1, "error"),
                                            "usage_error": (2, "error")}),
    "status": ("status", {"ok": (0, "ok"), "unknown_project": (1, "error"), "usage_error": (2, "error"),
                          "error": (1, "error")}),
    "materials": ("materials", {"ok": (0, "ok"), "library_error": (1, "error"), "usage_error": (2, "error"),
                                "error": (1, "error")}),
    "new": ("new", {"created": (0, "ok"), "error": (1, "error"), "step_missing": (4, "error"),
                    "not_a_step_file": (5, "error"), "step_is_folder": (6, "error"), "name_taken": (7, "error"),
                    "usage_error": (9, "error"), "bad_name": (10, "error"), "copy_failed": (11, "error")}),
    "setup": ("setup", {"written": (0, "ok"), "refused": (1, "error"), "resource_stop": (3, "resource_stop"),
                        "error": (1, "error"), "usage_error": (2, "error")}),
    "view": ("view", {"ok": (0, "ok"), "no_results": (1, "error"), "solve_failed": (1, "error"),
                      "unknown_project": (1, "error"), "unknown_run": (1, "error"), "error": (1, "error"),
                      "usage_error": (2, "error"), "locked": (1, "error"),
                      "not_static": (1, "error"),         # G5.1.2.d: a run whose ANALYSIS is not static
                      "load_history": (1, "error")}),     # G8.2.2.c: a run with a load history
    # GM.4.2.b: `running` is envelope ok with exit code 4; 0 is only "ended and trusted".
    "start-run": ("start-run", {"started": (0, "ok"), "locked": (1, "error"), "busy": (1, "error"),
                                "study_child": (1, "error"),
                                "error": (1, "error"), "unknown_project": (1, "error"),
                                "unknown_run": (1, "error"), "usage_error": (2, "error")}),
    "run-status": ("run-status", {"ok": (0, "ok"), "running": (4, "ok"), "untrusted": (2, "untrusted"),
                                  "resource_stop": (3, "resource_stop"), "error": (1, "error"),
                                  "lost": (1, "error"), "stopped": (1, "error"), "no_job": (1, "error"),
                                  "other_job": (1, "error"), "unknown_project": (1, "error"),
                                  "unknown_run": (1, "error"), "usage_error": (2, "error"),
                                  "size_failed": (2, "error"), "refused": (1, "error"),      # GM.20.2.b2: a study job
                                  "deterministic": (0, "ok"), "not_compared": (0, "ok"),      # GM.20.2.c4: a check job
                                  "non_deterministic": (2, "untrusted")}),
    "stop-run": ("stop-run", {"stopped": (0, "ok"), "not_running": (1, "error"), "no_job": (1, "error"),
                              "other_job": (1, "error"), "error": (1, "error"),
                              "unknown_project": (1, "error"), "unknown_run": (1, "error"),
                              "usage_error": (2, "error")}),
    # GM.20.2.a: every word but the first is envelope error; `failed` is a rename that broke off.
    "copy-run": ("copy-run", {"created": (0, "ok"), "refused": (1, "error"), "error": (1, "error"),
                              "unknown_project": (1, "error"), "usage_error": (2, "error")}),
    "rename-run": ("rename-run", {"renamed": (0, "ok"), "locked": (1, "error"), "refused": (1, "error"),
                                  "failed": (1, "error"), "unknown_project": (1, "error"),
                                  "usage_error": (2, "error")}),
    "rename-project": ("rename-project", {"renamed": (0, "ok"), "locked": (1, "error"), "refused": (1, "error"),
                                          "failed": (1, "error"), "unknown_project": (1, "error"),
                                          "usage_error": (2, "error")}),
    # GM.20.2.b1: two words of exit 0 each; untag has no exit code 2.
    "edit-run": ("edit-run", {"edited": (0, "ok"), "unchanged": (0, "ok"), "has_results": (1, "error"),
                              "locked": (1, "error"), "refused": (1, "error"), "error": (1, "error"),
                              "unknown_project": (1, "error"), "usage_error": (2, "error")}),
    "untag": ("untag", {"removed": (0, "ok"), "listed": (0, "ok"), "has_results": (1, "error"),
                        "unknown_tag": (1, "error"), "locked": (1, "error"), "refused": (1, "error"),
                        "unknown_project": (1, "error"), "usage_error": (1, "error")}),
    # GM.20.2.b3: the door of a study job, word for word the words of start-run.
    "start-study": ("start-study", {"started": (0, "ok"), "locked": (1, "error"), "busy": (1, "error"),
                                    "study_child": (1, "error"),
                                    "error": (1, "error"), "unknown_project": (1, "error"),
                                    "unknown_run": (1, "error"), "usage_error": (2, "error")}),
    # GM.20.2.c1: the picture door, its own command word (its body says "view-picture").
    "view-picture": ("view-picture", {"ok": (0, "ok"), "no_results": (1, "error"), "solve_failed": (1, "error"),
                              "unknown_field": (1, "error"), "no_picture_route": (1, "error"),
                              "locked": (1, "error"), "unknown_project": (1, "error"),
                              "unknown_run": (1, "error"), "usage_error": (2, "error"), "error": (1, "error"),
                              "not_static": (1, "error"),         # G5.1.2.d
                              "load_history": (1, "error")}),     # G8.2.2.c
    # GM.20.2.c: the door of a check job, word for word the words of start-run.
    "start-check": ("start-check", {"started": (0, "ok"), "locked": (1, "error"), "busy": (1, "error"),
                                    "study_child": (1, "error"),
                                    "error": (1, "error"), "unknown_project": (1, "error"),
                                    "unknown_run": (1, "error"), "usage_error": (2, "error")}),
}
OK_WORD = {command: next(word for word, (_, status) in words.items() if status == "ok")
           for command, (_, words) in A_ROWS.items()}


def body_of(command: str, word: str, code=None) -> dict:
    """The body a command prints for a status word (the keys Table A names)."""
    key, words = A_ROWS[command]
    if key is None:
        return {"status": word, "reason": "no_results" if word == "refused" else None}
    return {"command": key, "status": word, "exit_code": words[word][0] if code is None else code}


def text_of(body) -> str:
    return json.dumps(body) + "\n"


class _Rows(unittest.TestCase):
    """What holds on EVERY row, and the one way a row gets its envelope."""

    def outcome(self, command, stdout, code, stderr="", kill_self=False) -> dict:
        """The envelope of a child of `command` that printed stdout / stderr and ended with code
        (kill_self: it then ended itself with SIGKILL)."""
        result, launches, seen = call(command, {**PARAMS, **WRITING_PARAMS}[command],
                                      {"stdout": stdout, "stderr": stderr, "code": code, "kill_self": kill_self})
        self.assertEqual(len(launches), 1)
        self.assertIsNotNone(seen, "the fake child did not run")
        self.check_shape(result)
        return result

    def assert_refused(self, command, params, env=None, plan=None, setup=None, **options) -> dict:
        """Refused, and NO process: the launch spy counts 0 and the child's marker is absent. A raise
        is a FAILED row (nothing may be raised). setup = the class name expected in data.reason when
        the server's set-up is at fault (round 2), None for a fault of the request."""
        try:
            result, launches, seen = call(command, params, plan or {"stdout": "{}"}, env=env, **options)
        except Exception as error:
            self.fail(f"run_command raised {type(error).__name__}: {str(error)[:200]}")
        self.check_shape(result)
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("refused", False, None), result)
        self.assertEqual(launches, [])
        self.assertIsNone(seen)
        self.assertEqual((result["paths"], result["stdout_tail"]), ({}, ""))
        self.assertIn("no process was started", result["next"])
        if setup is None:
            self.assertEqual(result["data"], {})
            self.assertEqual(result["next"], envelope.NEXT["refused"])
        else:
            self.assertEqual(result["data"], {"reason": setup})
            self.assertEqual(result["next"], envelope.NEXT_SERVER_SETUP)
        return result

    def check_shape(self, result) -> None:
        self.assertEqual(tuple(result), envelope.KEYS)
        self.assertIs(result["ok"], result["status"] == "ok")
        self.assertIn(result["status"], envelope.STATUSES)
        self.assertNotIn("Traceback", json.dumps(result))
        self.assertLessEqual(len(result["stdout_tail"]), 4000)

    def assert_error(self, result, code) -> None:
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("error", False, code), result)


class TableA(_Rows):
    def test_every_word_of_every_command_gets_its_envelope_status(self):
        count = 0
        for command, (_, words) in A_ROWS.items():
            for word, (code, status) in words.items():
                with self.subTest(command=command, word=word):
                    body = body_of(command, word)
                    result = self.outcome(command, text_of(body), code)
                    self.assertEqual(result["status"], status)
                    self.assertEqual(result["exit_code"], code)
                    self.assertEqual(result["data"], body)
                    count += 1
        self.assertEqual(count, 169)         # 167 before G8.2.2.c (view, view-picture: load_history); 165 before G5.1.2.d (view, view-picture: not_static); 157 before GM.20.2.c (start-check: 8 words);154 before GM.20.2.c4 (run-status: 3 check words); 144 before GM.20.2.c1 (view-picture: 10 words); 136 before GM.20.2.b3 (start-study: 8 words); 134 before GM.20.2.b2 (run-status: size_failed, refused); 133 before GM.3.2.b1 (mesh: target_undecided); 117 before GM.20.2.b1 (edit-run 8, untag 8); 100 before GM.20.2.a (copy-run 5, the two renames 6 each); 72 before GM.4.2.b: the 28 words of the three job commands

    def test_the_table_as_built_holds_these_words_and_no_other(self):
        table = coverage.load()
        self.assertEqual(sorted(table), sorted(A_ROWS))
        split = {}
        for command, (key, words) in A_ROWS.items():
            entry = table[command]
            self.assertEqual(entry["body"]["command"], key, command)
            built = {word: (spec["exit_code"], spec["envelope"]) for word, spec in entry["statuses"].items()}
            self.assertEqual(built, words, command)
            self.assertEqual(entry["tool"], {"list": "list_projects", "summary": "run_summary", "tag": "list_geometry",
                                             "reaction": "reaction", "presolve-check": "presolve_check",
                                             "tagging.resolve": "find_entity",
                                             "status": "project_status",
                                             "materials": "list_materials",
                                             "new": "new_project", "setup": "setup_run",
                                             "mesh": "mesh_run", "view": "render_report",
                                             "start-run": "start_run", "run-status": "run_status",
                                             "stop-run": "stop_run", "copy-run": "copy_run",
                                             "rename-run": "rename_run",
                                             "rename-project": "rename_project", "edit-run": "edit_run",
                                             "untag": "untag",
                                             "start-study": "start_convergence_study",
                                             "view-picture": "render_picture",
                                             "start-check": "start_determinism_check"}.get(command), command)
            for _, status in words.values():
                split[status] = split.get(status, 0) + 1
        self.assertEqual(split, {"ok": 29, "untrusted": 3, "resource_stop": 4, "error": 133})     # G8.2.2.c: error 131 before (load_history twice); G5.1.2.d: error 129 before (not_static twice); GM.20.2.c: ok 28, error 122 before (start-check);GM.20.2.c4: ok 26, untrusted 2 before; ok 25 and error 113 before GM.20.2.c1 (view-picture); ok 24 and error 106 before GM.20.2.b3 (start-study); 104 before GM.20.2.b2 (run-status: size_failed, refused)

    def test_one_source_the_five_code_tables_equal_the_coverage_file(self):
        from core import mesh_json, run_json, tagging_json
        from tools import presolve_check
        code_tables = {"run": run_json.EXIT_CODES, "mesh": mesh_json.EXIT_CODES,
                       "tag": tagging_json.PICK_EXIT_CODES, "tagging.resolve": tagging_json.RESOLVE_EXIT_CODES,
                       "presolve-check": presolve_check.EXIT_CODES}
        table = coverage.load()
        for command, codes in code_tables.items():
            with self.subTest(command=command):
                built = {word: spec["exit_code"] for word, spec in table[command]["statuses"].items()}
                self.assertEqual(built, dict(codes))

    def test_untrusted_and_resource_stop_say_do_not_retry_and_usage_is_not_untrusted(self):
        for command, word in (("run", "untrusted"), ("run", "resource_stop"), ("mesh", "resource_stop")):
            result = self.outcome(command, text_of(body_of(command, word)), A_ROWS[command][1][word][0])
            self.assertEqual(result["status"], word)
            self.assertFalse(result["ok"])
            self.assertIn("do not retry", result["next"].lower())
        for command in ("summary", "run", "mesh", "tag", "tagging.resolve"):
            result = self.outcome(command, text_of(body_of(command, "usage_error")), 2)
            self.assert_error(result, 2)
        result = self.outcome("presolve-check", text_of(body_of("presolve-check", CONFIG_LOAD_ERROR)), 3)
        self.assert_error(result, 3)

    def test_ok_next_says_that_ok_is_not_a_clean_result(self):
        result = self.outcome("summary", text_of(body_of("summary", "ok")), 0)
        self.assertIn("banners", result["next"])
        self.assertIn("never", result["next"])

    def test_reaction_refused_is_error_and_keeps_its_reason(self):
        result = self.outcome("reaction", text_of(body_of("reaction", "refused")), 1)
        self.assert_error(result, 1)
        self.assertEqual(result["data"]["reason"], "no_results")

    def test_usage_endings_without_a_body_are_error_exit_2(self):
        for command in ("reaction", "presolve-check"):
            for stdout, stderr in (("Usage:  fea " + command + " <project> <run>\n", ""),
                                   ("", "usage: x [-h]\nx: error: unrecognized arguments: --y\n")):
                with self.subTest(command=command, stdout=stdout):
                    result = self.outcome(command, stdout, 2, stderr=stderr)
                    self.assert_error(result, 2)
                    self.assertEqual(result["data"], {})
                    self.assertEqual(result["paths"], {})
                    self.assertIn((stdout or stderr).strip(), result["stdout_tail"])

    def test_a_net_body_is_error_and_keeps_child_exit_code(self):
        for command in ("run", "mesh", "tag"):
            body = dict(body_of(command, "error"), child_exit_code=-9)
            result = self.outcome(command, text_of(body), 1)
            self.assert_error(result, 1)
            self.assertEqual(result["data"]["child_exit_code"], -9)

    def test_paths_holds_the_non_null_path_keys_of_the_body(self):
        body = dict(body_of("mesh", "ok"), run_folder="/w/r1", mesh_path="/w/r1/m.msh", mesh_state_path=None)
        result = self.outcome("mesh", text_of(body), 0)
        self.assertEqual(result["paths"], {"run_folder": "/w/r1", "mesh_path": "/w/r1/m.msh"})

    def test_the_schema_is_the_docstring_of_build(self):
        doc = envelope.build.__doc__
        for key in envelope.KEYS:
            self.assertIn(key, doc)
        for status in ("ok", "error", "untrusted", "resource_stop", "refused"):
            self.assertIn(f'"{status}"', doc)
        self.assertEqual(envelope.KEYS, ("ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"))
        self.assertEqual(envelope.build("refused", None, "x")["exit_code"], None)
        with self.assertRaises(ValueError):
            envelope.build("fine", 0, "x")
        with self.assertRaises(ValueError):
            envelope.build("ok", True, "x")


class TableN(_Rows):
    def test_n1_exit_0_without_exactly_one_object_is_error(self):
        for command in A_ROWS:
            ok_text = text_of(body_of(command, OK_WORD[command]))
            for label, stdout in (("empty", ""), ("empty line", "\n"), ("text", "done\n"), ("list", "[1]\n"),
                                  ("twice", ok_text + ok_text), ("text then body", "Note: x\n" + ok_text)):
                with self.subTest(command=command, stdout=label):
                    result = self.outcome(command, stdout, 0)
                    self.assert_error(result, 0)
                    self.assertEqual(result["data"], {})

    def test_n2_a_word_outside_the_commands_table_is_error(self):
        rows = (("mesh", {"command": "mesh", "status": "untrusted", "exit_code": 2}, 2),
                ("run", {"command": "run", "status": PASSED, "exit_code": 0}, 0),
                ("run", {"command": "run", "status": "OK", "exit_code": 0}, 0),
                ("run", {"command": "run", "exit_code": 0}, 0),
                ("run", {"command": "run", "status": True, "exit_code": 0}, 0))
        for command, body, code in rows:
            with self.subTest(body=body):
                result = self.outcome(command, text_of(body), code)
                self.assert_error(result, code)
                self.assertEqual(result["data"], body)

    def test_n3_body_code_return_code_and_table_code_must_agree(self):
        rows = (("run", {"command": "run", "status": "ok", "exit_code": 0}, 1),
                ("run", {"command": "run", "status": "untrusted", "exit_code": 2}, 0),
                ("presolve-check", {"command": "presolve-check", "status": PASSED, "exit_code": 0}, 3),
                ("mesh", {"command": "mesh", "status": "resource_stop", "exit_code": 1}, 1),
                ("reaction", {"status": "ok", "reason": None}, 1))
        for command, body, code in rows:
            with self.subTest(body=body, code=code):
                self.assert_error(self.outcome(command, text_of(body), code), code)

    def test_n4_the_body_of_another_command_is_error(self):
        rows = (("run", body_of("summary", "ok")), ("reaction", body_of("mesh", "ok")),
                ("list", body_of("reaction", "ok")))
        for command, body in rows:
            with self.subTest(command=command):
                self.assert_error(self.outcome(command, text_of(body), 0), 0)

    def test_n5_a_body_followed_by_a_signal_or_another_exit_code_is_error(self):
        ok_text = text_of(body_of("run", "ok"))
        result = self.outcome("run", ok_text, 0, kill_self=True)
        self.assert_error(result, -9)
        self.assertIn("run folder may hold", result["next"])
        for code in (4, 130, 137):
            with self.subTest(code=code):
                self.assert_error(self.outcome("run", ok_text, code), code)
        result = self.outcome("summary", text_of(body_of("summary", "ok")), 0, kill_self=True)
        self.assert_error(result, -9)
        self.assertNotIn("run folder may hold", result["next"])

    def test_n5c_a_launch_failure_is_an_envelope_and_raises_nothing(self):
        result, launches, seen = call("run", PARAMS["run"], {}, python=str(FX.base / "no_such_python"))
        self.check_shape(result)
        self.assert_error(result, None)
        self.assertEqual(len(launches), 1)
        self.assertIsNone(seen)
        self.assertIn("could not be started", result["summary"])
        self.assertEqual(result["data"], {})

    def test_n6_the_types_of_exit_code_and_status_are_exact(self):
        rows = (("run", {"command": "run", "status": "ok", "exit_code": False}),
                ("run", {"command": "run", "status": "ok", "exit_code": 0.0}),
                ("run", {"command": "run", "status": "ok"}),
                ("run", {"command": "run", "status": ["ok"], "exit_code": 0}),
                ("reaction", {"status": "ok", "reason": None, "exit_code": 0}))
        for command, body in rows:
            with self.subTest(body=body):
                self.assert_error(self.outcome(command, text_of(body), 0), 0)


MODULES = ("envelope", "coverage", "names_guard", "runner")


class TableI(unittest.TestCase):
    def test_i1_the_new_modules_import_alone_silently_and_without_the_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "mcp_server", Path(tmp) / "mcp_server",
                            ignore=shutil.ignore_patterns("__pycache__"))
            imports = "".join(f"import mcp_server.{name}; " for name in MODULES)
            code = ("import sys; " + imports
                    + "bad = [m for m in ('core', 'cli', 'run', 'mcp', 'tagging', 'tools') if m in sys.modules]; "
                    + "sys.exit(7 if bad else 0)")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            done = subprocess.run([sys.executable, "-c", code], cwd=tmp, env=env, stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))

    def _written(self, tmp, document) -> Path:
        path = Path(tmp) / "c.json"
        path.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
        return path

    def test_i2_a_malformed_coverage_file_raises_the_distinct_error(self):
        good = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(coverage.CoverageError):
                coverage.load(self._written(tmp, "{not json"))
            for field in coverage.REQUIRED_FIELDS:
                broken = json.loads(json.dumps(good))
                del broken["runner"]["commands"]["mesh"][field]
                with self.subTest(missing=field), self.assertRaises(coverage.CoverageError):
                    coverage.load(self._written(tmp, broken))
            broken = json.loads(json.dumps(good))
            del broken["runner"]
            with self.assertRaises(coverage.CoverageError):
                coverage.load(self._written(tmp, broken))
            with self.assertRaises(coverage.CoverageError):
                coverage.load(Path(tmp) / "absent.json")
            extended = dict(json.loads(json.dumps(good)), commands_without_tool={"view": {"excluded": "a window"}})
            self.assertEqual(coverage.load(self._written(tmp, extended)), coverage.load())


def _touch_run(project: Path, ref: str) -> Path:
    """A run-shaped folder (it holds the run configuration file) at the layout's own place."""
    from core import run_layout
    folder = run_layout.run_root(project, ref)
    folder.mkdir(parents=True)
    run_layout.config_file(folder).write_text("# fake\n", encoding="utf-8")
    return folder


def _touch_project(folder: Path) -> Path:
    from core import project_files
    folder.mkdir(parents=True)
    (folder / project_files.PROJECT_CONFIG_NAME).write_text("# fake\n", encoding="utf-8")
    return folder


def fake_workspace(tmp) -> Path:
    """A workspace of name-only projects (no geometry): mbeam with runs r1, t2, h1, h2, s1 and the
    study child r1/5mm; zeta with run x; "mbe" WITHOUT a project configuration; and three links that
    point outside: project "lnk", run "lnkrun", study child "r1/9mm". <tmp>/wslink links to it."""
    from core import run_layout
    base = Path(tmp).resolve()
    workspace = base / "ws"
    projects = workspace / "projects"
    mbeam = _touch_project(projects / "mbeam")
    zeta = _touch_project(projects / "zeta")
    (projects / "mbe").mkdir()
    for ref in ("r1", "t2", "h1", "h2", "s1", "r1/5mm"):
        _touch_run(mbeam, ref)
    _touch_run(zeta, "x")
    outside = base / "outside"
    _touch_run(_touch_project(outside / "proj"), "r1")
    os.symlink(outside / "proj", projects / "lnk")
    for name, link in (("run", run_layout.runs_dir(mbeam) / "lnkrun"),
                       ("child", run_layout.run_root(mbeam, "r1/9mm"))):
        (outside / name).mkdir()
        run_layout.config_file(outside / name).write_text("# fake\n", encoding="utf-8")
        os.symlink(outside / name, link)
    os.symlink(workspace, base / "wslink")
    return workspace


G3_WORDS = ("<ABS>", "../mbeam", "a/b", "..", ".", "", "-x", "--json", "zet", "et", "MBEAM", "nosuch", "lnk", "mbe")
G4_WORDS = ("r1//abs/dir", "r1/../h1", "r1/../../../zeta/runs/x", "..", "", "/abs/run", "-x", "--hex", "nope",
            "R1", "r1/7mm", "r1/5mm/x", "lnkrun", "r1/9mm")


class _Fake(_Rows):
    """The name-only workspace of the module's fixture."""

    @classmethod
    def setUpClass(cls):
        cls.base = FX.base / "fake"
        cls.workspace = FX.workspace
        cls.projects = cls.workspace / "projects"
        cls.env = dict(FX.env)

    def project_word(self, word: str) -> str:
        return str(self.projects / "mbeam") if word == "<ABS>" else word


class TableG(_Fake):
    def test_g3_the_guard_itself_refuses_every_project_word(self):
        from mcp_server import names_guard
        for word in G3_WORDS:
            with self.subTest(word=word), self.assertRaises(names_guard.Refusal):
                names_guard.project_folder(self.project_word(word), self.env)
        for word in (5, None, ["mbeam"], True):
            with self.subTest(word=word), self.assertRaises(names_guard.Refusal):
                names_guard.project_folder(word, self.env)

    def test_g3_the_links_and_the_bare_folder_exist_and_only_the_guard_stops_them(self):
        from core import run_layout
        from mcp_server import names_guard
        self.assertEqual(names_guard.listed_projects(self.projects), ["lnk", "mbeam", "zeta"])
        self.assertTrue((self.projects / "mbe").is_dir())
        mbeam = self.projects / "mbeam"
        self.assertIn("lnkrun", run_layout.list_runs(mbeam))
        self.assertEqual(run_layout.study_sizes(run_layout.run_root(mbeam, "r1")), ["5mm", "9mm"])

    def test_g4_the_guard_itself_refuses_every_run_word(self):
        from mcp_server import names_guard
        mbeam = names_guard.project_folder("mbeam", self.env)
        for word in G4_WORDS + (7, None):
            with self.subTest(word=word), self.assertRaises(names_guard.Refusal):
                names_guard.run_folder(mbeam, word)

    def test_g5_the_guard_itself_accepts_listed_names(self):
        from core import run_layout
        from mcp_server import names_guard
        mbeam = names_guard.project_folder("mbeam", self.env)
        self.assertEqual(mbeam, self.projects / "mbeam")
        for ref in ("r1", "t2", "h1", "h2", "s1", "r1/5mm"):
            self.assertEqual(names_guard.run_folder(mbeam, ref), run_layout.run_root(mbeam, ref))
        linked = dict(self.env, FEA_WORKSPACE=str(self.base / "wslink"))
        through_link = names_guard.project_folder("mbeam", linked)
        self.assertEqual(through_link, self.base / "wslink" / "projects" / "mbeam")
        self.assertEqual(names_guard.run_folder(through_link, "r1/5mm"), run_layout.run_root(through_link, "r1/5mm"))

    def test_g6_the_guard_itself_refuses_a_relative_or_empty_workspace(self):
        from mcp_server import names_guard
        (self.base / "noprojects").mkdir(exist_ok=True)
        for value in ("rel/ws", str(self.base / "noprojects"), str(self.base / "absent")):
            env = dict(self.env, FEA_WORKSPACE=value)
            with self.subTest(value=value):
                with self.assertRaises(names_guard.Refusal):
                    names_guard.workspace_folder(env)
                with self.assertRaises(names_guard.Refusal):
                    names_guard.project_folder("mbeam", env)

    # ---- the same rows through the runner: refused, exit_code null, NO process
    def test_g1_unknown_commands_and_parameters_outside_the_set_are_refused(self):
        for command in ("frobnicate", "check", "converge", "delete-run", "", None, 5):
            with self.subTest(command=command):
                self.assert_refused(command, {})
        rows = (("run", {"accept_resource_risk": "node_ceiling"}), ("mesh", {"extra": ["--accept-resource-risk"]}),
                ("tag", {"tag": "A=1"}), ("summary", {"args": "--json"}))
        for command, extra in rows:
            with self.subTest(command=command, extra=extra):
                self.assert_refused(command, dict(PARAMS[command], **extra))
        for command in PARAMS:
            for name in ("workspace", "cwd"):
                with self.subTest(command=command, name=name):
                    self.assert_refused(command, dict(PARAMS[command], **{name: str(self.base)}))
        self.assert_refused("run", ["mbeam", "r1"])
        self.assert_refused("run", "mbeam r1 --accept-resource-risk node_ceiling")

    def test_g2_a_wrong_type_or_a_missing_parameter_is_refused(self):
        nan, inf = float("nan"), float("inf")
        rows = (("run", {"project": 5}),
                ("mesh", {"size": "10"}), ("mesh", {"size": True}), ("mesh", {"target_nodes": 9000.5}),
                ("mesh", {"hex": "yes"}), ("mesh", {"size": nan}), ("mesh", {"size": inf}), ("mesh", {"size": 0}),
                ("mesh", {"size": -5}), ("mesh", {"target_nodes": 0}), ("mesh", {"target_nodes": True}),
                ("mesh", {"hex": 1}), ("mesh", {"size": 10, "target_nodes": 9000}),
                ("tag", {"list_edges": "true"}),
                ("tagging.resolve", {"dim": "volume"}), ("tagging.resolve", {"criteria": "{}"}),
                ("tagging.resolve", {"criteria": {"size_min": nan}}),
                ("reaction", {"about": [1, 2]}), ("reaction", {"about": "1,2,3"}), ("reaction", {"about": [1, 2, nan]}),
                ("reaction", {"about": [1, 2, True]}), ("reaction", {"tag": "--about"}), ("reaction", {"tag": "A=1"}),
                ("reaction", {"tag": ""}), ("reaction", {"tag": "-x"}), ("summary", {"run": None}))
        for command, change in rows:
            with self.subTest(command=command, change=change):
                self.assert_refused(command, dict(PARAMS[command], **change))
        for command, params in PARAMS.items():
            for name in params:
                if (command, name) == ("summary", "run"):
                    continue        # the one optional parameter of PARAMS
                with self.subTest(command=command, missing=name):
                    self.assert_refused(command, {k: v for k, v in params.items() if k != name})

    def test_g3_every_project_word_is_refused_on_every_command_that_takes_a_project(self):
        commands = [command for command, params in PARAMS.items() if "project" in params]
        self.assertEqual(len(commands), 12)      # 9 before GM.4.2.b (the three job commands)
        for command in commands:
            for word in G3_WORDS:
                with self.subTest(command=command, word=word):
                    self.assert_refused(command, dict(PARAMS[command], project=self.project_word(word)))

    def test_g4_every_run_word_is_refused_on_every_command_that_takes_a_run(self):
        commands = [command for command, params in PARAMS.items() if "run" in params]
        self.assertEqual(commands, ["summary", "run", "mesh", "reaction", "presolve-check", "view",
                                    "start-run", "run-status", "stop-run"])
        for command in commands:
            for word in G4_WORDS:
                with self.subTest(command=command, word=word):
                    self.assert_refused(command, dict(PARAMS[command], run=word))

    def ok_call(self, command, params, env=None):
        """An ok twin: exactly one process, started from a list of text words that holds --json."""
        plan = {"stdout": text_of(body_of(command, OK_WORD[command]))}
        result, launches, seen = call(command, params, plan, env=env)
        self.check_shape(result)
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("ok", True, 0), result)
        self.assertEqual(len(launches), 1)
        args, kwargs = launches[0]
        self.assertIs(type(args[0]), list)
        self.assertTrue(all(type(word) is str for word in args[0]))
        self.assertIn("--json", args[0])
        self.assertFalse(kwargs.get("shell", False))
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["cwd"], str(FX.root))
        return args[0], seen

    def test_g5_listed_names_run_exactly_one_process_with_the_tables_argv(self):
        mbeam = {"project": "mbeam"}
        rows = (
            ("list", {}, ["list", "--json"]),
            ("summary", mbeam, ["summary", "mbeam", "--json"]),
            ("summary", dict(mbeam, run="r1"), ["summary", "mbeam", "r1", "--json"]),
            ("run", dict(mbeam, run="r1"), ["run", "mbeam", "r1", "--json"]),
            ("run", dict(mbeam, run="r1/5mm"), ["run", "mbeam", "r1/5mm", "--json"]),
            ("mesh", dict(mbeam, run="h1", hex=True, size=10), ["mesh", "mbeam", "h1", "--hex", "--size", "10", "--json"]),
            ("mesh", dict(mbeam, run="r1", hex=False, size=2.5), ["mesh", "mbeam", "r1", "--size", "2.5", "--json"]),
            ("mesh", dict(mbeam, run="r1", hex=False, target_nodes=9000), ["mesh", "mbeam", "r1", "--target-nodes", "9000", "--json"]),
            ("tag", mbeam, ["tag", "mbeam", "--list", "--json"]),
            ("tag", dict(mbeam, list_edges=True), ["tag", "mbeam", "--list", "--list-edges", "--json"]),
            ("reaction", dict(mbeam, run="s1", tag="FIXED"), ["reaction", "mbeam", "s1", "FIXED", "--json"]),
            ("reaction", dict(mbeam, run="s1", tag="FIXED", about=[-1, 0, 0.5]),
             ["reaction", "mbeam", "s1", "FIXED", "--about=-1.0,0.0,0.5", "--json"]),
            ("presolve-check", dict(mbeam, run="r1"), ["presolve-check", "mbeam", "r1", "--json"]),
        )
        for command, params, words in rows:
            with self.subTest(words=words):
                argv, seen = self.ok_call(command, params)
                self.assertEqual(argv, [sys.executable, str(FX.root / "cli.py"), *words])
                self.assertEqual(seen["argv"][1:], words)
        criteria = {"normal": [1, 0, 0], "tolerance_deg": 1, "size_max": 500}
        argv, seen = self.ok_call("tagging.resolve", dict(mbeam, dim="face", criteria=criteria))
        self.assertEqual(argv[:7] + argv[8:], [sys.executable, "-m", "tagging.resolve", str(self.projects / "mbeam"),
                                               "--dim", "face", "--criteria", "--json"])
        self.assertEqual(json.loads(argv[7]), criteria)
        self.assertEqual(seen["argv"][1:], argv[3:])
        self.assertEqual(os.path.realpath(seen["cwd"]), os.path.realpath(FX.root))

    def test_g5_a_workspace_reached_through_a_link_is_accepted(self):
        linked = str(self.base / "wslink")
        self.assertNotEqual(os.path.realpath(linked), linked)
        argv, seen = self.ok_call("run", {"project": "mbeam", "run": "r1/5mm"}, env=dict(self.env, FEA_WORKSPACE=linked))
        self.assertEqual(seen["env"]["FEA_WORKSPACE"], linked)

    def test_g6_a_relative_or_empty_workspace_is_refused_on_every_command(self):
        (self.base / "noprojects2").mkdir(exist_ok=True)
        # Round 2: the workspace is the server's set-up, so data.reason names the class of the fault.
        for value, fault in (("rel/ws", "WorkspaceError"), (str(self.base / "noprojects2"), "SetupFault")):
            for command, params in PARAMS.items():
                with self.subTest(value=value, command=command):
                    self.assert_refused(command, params, env=dict(self.env, FEA_WORKSPACE=value), setup=fault)

    def test_a_malformed_coverage_file_is_refused_and_starts_nothing(self):
        broken = self.base / "broken_coverage.json"
        broken.write_text("{not json", encoding="utf-8")
        result, launches, seen = call("list", {}, {"stdout": "{}"}, coverage_file=broken)
        self.assertEqual((result["status"], result["exit_code"], launches, seen), ("refused", None, [], None))


def _running(pid: int) -> bool:
    """Whether the process still runs (a zombie that only waits to be reaped counts as ended)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _end_quietly(pids) -> None:
    for pid in pids:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _gone_within(pids, seconds: float) -> list:
    """The pids still running after polling for at most `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and any(_running(pid) for pid in pids):
        time.sleep(0.1)
    return [pid for pid in pids if _running(pid)]


@unittest.skipUnless(os.name == "posix", "process groups and descriptors: POSIX only (W-MCP-002)")
class TableP(_Fake):
    OK_LIST = text_of(body_of("list", "ok"))

    def test_p1_the_child_gets_no_stdin(self):
        read_end, write_end = os.pipe()
        os.write(write_end, b"12345678")
        os.close(write_end)
        saved = os.dup(0)
        os.dup2(read_end, 0)
        try:
            started = time.monotonic()
            result, _, seen = call("list", {}, {"stdout": self.OK_LIST, "read_stdin": True}, timeout_s=30)
            elapsed = time.monotonic() - started
        finally:
            os.dup2(saved, 0)
            os.close(saved)
        try:
            self.check_shape(result)
            self.assertEqual((result["status"], result["exit_code"]), ("ok", 0), result)
            self.assertEqual(seen["stdin_bytes"], 0)
            self.assertLess(elapsed, 5)
            self.assertEqual(os.read(read_end, 100), b"12345678")
        finally:
            os.close(read_end)

    def test_p2_fea_no_gui_is_forced_and_the_workspace_is_the_one_the_guard_checked(self):
        for label, value in (("unset", None), ("0", "0"), ("empty", "")):
            env = {k: v for k, v in self.env.items() if k != "FEA_NO_GUI"}
            if value is not None:
                env["FEA_NO_GUI"] = value
            before = dict(env)
            with self.subTest(caller=label):
                result, launches, seen = call("run", PARAMS["run"], {"stdout": text_of(body_of("run", "ok"))}, env=env)
                self.check_shape(result)
                self.assertEqual((result["status"], result["exit_code"]), ("ok", 0), result)
                self.assertEqual(seen["env"].get("FEA_NO_GUI"), "1")
                self.assertEqual(seen["env"].get("FEA_WORKSPACE"), str(self.workspace))
                self.assertEqual(seen["env"].get("PYTHONIOENCODING"), "utf-8")
                self.assertEqual(env, before, "the caller's mapping was changed")

    def test_p3_large_output_on_both_pipes_returns_and_never_reaches_descriptor_1(self):
        grandchild = "import sys; sys.stderr.write('grandchild-line\\n')"
        for label, plan, status in (
                ("text", {"stdout": "x" * 1024, "stdout_times": 1024, "stdout_end": "END-OF-STDOUT"}, "error"),
                ("body", {"stdout": self.OK_LIST}, "ok")):
            plan = dict(plan, stderr="e" * 1024, stderr_times=1024, stderr_end="END-OF-STDERR",
                        grandchild=grandchild, wait_grandchild=True)
            with self.subTest(stdout=label), tempfile.TemporaryFile() as sink:
                sys.stdout.flush()
                saved = os.dup(1)
                os.dup2(sink.fileno(), 1)
                try:
                    result, _, seen = call("list", {}, plan, timeout_s=60)
                finally:
                    sys.stdout.flush()
                    os.dup2(saved, 1)
                    os.close(saved)
                self.assertEqual(os.fstat(sink.fileno()).st_size, 0)
                self.check_shape(result)
                self.assertEqual((result["status"], result["exit_code"]), (status, 0), result["summary"])
                tail = result["stdout_tail"]
                self.assertLessEqual(len(tail), 4000)
                self.assertTrue(tail.endswith("END-OF-STDERR"), tail[-40:])
                if label == "text":
                    self.assertIn("xxxxEND-OF-STDOUT\neeee", tail)
                    self.assertEqual(result["data"], {})
                else:
                    self.assertEqual(len(tail), 4000)
                    self.assertEqual(result["data"], json.loads(self.OK_LIST))

    def test_p4_a_time_limit_ends_the_child_and_its_grandchild(self):
        plan = {"grandchild": "import time; time.sleep(60)", "sleep": 60}
        started = time.monotonic()
        result, _, seen = call("run", PARAMS["run"], plan, timeout_s=2)
        elapsed = time.monotonic() - started
        pids = [seen["pid"], seen["grandchild_pid"]]
        self.addCleanup(_end_quietly, pids)
        self.check_shape(result)
        self.assert_error(result, None)
        self.assertLess(elapsed, 10)
        self.assertIn("timed out after 2 s", result["summary"])
        self.assertIn("process group was ended", result["summary"])
        self.assertIn("run folder may hold", result["next"])
        self.assertEqual(_gone_within(pids, 5), [])

    def test_p4_a_reading_command_that_times_out_keeps_the_plain_error_text(self):
        result, _, seen = call("summary", PARAMS["summary"], {"sleep": 60}, timeout_s=1)
        self.addCleanup(_end_quietly, [seen["pid"]])
        self.assert_error(result, None)
        self.assertNotIn("run folder may hold", result["next"])

    def test_p5_the_group_is_ended_on_a_normal_return_too(self):
        grandchild = "import os, time; os.close(1); os.close(2); time.sleep(60)"
        result, _, seen = call("list", {}, {"stdout": self.OK_LIST, "grandchild": grandchild}, timeout_s=30)
        pids = [seen["pid"], seen["grandchild_pid"]]
        self.addCleanup(_end_quietly, pids)
        self.assertEqual((result["status"], result["exit_code"]), ("ok", 0), result)
        self.assertEqual(_gone_within(pids, 5), [])


E3_CODE = r'''
import json, sys
from mcp_server import runner
launches = []
def spy(*args, **kwargs):
    launches.append(1)
    raise OSError("no launch in this row")
runner.subprocess.Popen = spy
rows = {}
for name, params in (("summary", {"project": "mbeam"}), ("list", {})):
    try:
        rows[name] = runner.run_command(name, params, environ={"FEA_WORKSPACE": sys.argv[1]})
    except Exception as error:
        rows[name] = {"raised": type(error).__name__}
print(json.dumps({"rows": rows, "launches": len(launches), "core": "core" in sys.modules}))
'''


class TableE(_Fake):
    """Round 2 (rows E1-E7): no fault that comes before the launch is raised; timeout_s is checked
    before the launch; a wait that fails AFTER the start is an error that says so; the guard's
    project listing equals the listing of the real door."""

    REQUEST_NEXT = "Correct the command name or the parameters"

    def test_e1_a_whole_number_too_long_to_be_written_is_refused(self):
        result = self.assert_refused("mesh", dict(PARAMS["mesh"], target_nodes=10 ** 4301))
        self.assertIn(self.REQUEST_NEXT, result["next"])
        self.assertIn("ValueError", result["summary"])

    def test_e2_a_criteria_object_nested_5000_deep_raises_nothing(self):
        # Row E2 as planned expects "refused". MEASURED on this interpreter (Python 3.12.14): json.dumps
        # WRITES an object nested 5,000 deep (35,002 characters), so no exception arises and the request
        # is accepted. What holds on every interpreter is asserted here: nothing is raised, and
        # "refused" goes with no process. The net on a RecursionError: the next test.
        criteria = {}
        for _ in range(5000):
            criteria = {"a": criteria}
        try:
            result, launches, seen = call("tagging.resolve", dict(PARAMS["tagging.resolve"], criteria=criteria),
                                          {"stdout": "{}"})
        except Exception as error:
            self.fail(f"run_command raised {type(error).__name__}")
        self.check_shape(result)
        self.assertIs(result["ok"], False)
        self.assertEqual(result["status"] == "refused", launches == [], result["summary"][:200])
        self.assertEqual(result["status"] == "refused", seen is None)

    def test_e2n_a_recursion_error_while_the_criteria_is_written_is_refused(self):
        def too_deep(*args, **kwargs):
            raise RecursionError("maximum recursion depth exceeded while encoding a JSON object")

        with mock.patch.object(runner, "json", types.SimpleNamespace(dumps=too_deep)):
            result = self.assert_refused("tagging.resolve", PARAMS["tagging.resolve"])
        self.assertIn(self.REQUEST_NEXT, result["next"])
        self.assertIn("RecursionError", result["summary"])

    def test_e3_without_the_pipeline_modules_every_request_is_refused_and_nothing_is_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "mcp_server", Path(tmp) / "mcp_server",
                            ignore=shutil.ignore_patterns("__pycache__"))
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            done = subprocess.run([sys.executable, "-c", E3_CODE, str(self.workspace)], cwd=tmp, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        self.assertEqual((done.returncode, done.stderr), (0, b""))
        seen = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual((seen["launches"], seen["core"]), (0, False))
        for name in ("summary", "list"):
            row = seen["rows"][name]
            with self.subTest(command=name):
                self.assertNotIn("raised", row)
                self.assertEqual(tuple(row), envelope.KEYS)
                self.assertEqual((row["status"], row["ok"], row["exit_code"]), ("refused", False, None), row)
                self.assertEqual(row["next"], envelope.NEXT_SERVER_SETUP)
                self.assertIn("SERVER's set-up", row["next"])
                self.assertIn("cannot mend", row["next"])
                self.assertIn(row["data"]["reason"], ("ImportError", "ModuleNotFoundError"))

    @unittest.skipUnless(os.name == "posix", "permission bits: POSIX only")
    def test_e4_a_projects_folder_that_cannot_be_listed_is_refused(self):
        if os.geteuid() == 0:
            self.skipTest("root can list a folder without permission bits")
        workspace = self.base / "e4" / "ws"
        projects = workspace / "projects"
        _touch_run(_touch_project(projects / "mbeam"), "r1")
        os.chmod(projects, 0)
        self.addCleanup(os.chmod, projects, 0o700)
        result = self.assert_refused("summary", PARAMS["summary"],
                                     env=dict(self.env, FEA_WORKSPACE=str(workspace)), setup="PermissionError")
        self.assertIn("PermissionError", result["summary"])

    def test_e5_a_timeout_that_is_not_a_finite_number_above_0_is_refused_before_the_launch(self):
        for value in ("5", [5], float("nan"), 0, -1, True):
            with self.subTest(timeout_s=repr(value)):
                result = self.assert_refused("summary", PARAMS["summary"], plan={"sleep": 60}, timeout_s=value)
                self.assertIn("timeout_s", result["summary"])

    def test_e5_a_finite_timeout_above_0_is_accepted(self):
        for value in (30, 30.5):
            result, launches, _ = call("list", {}, {"stdout": text_of(body_of("list", "ok"))}, timeout_s=value)
            self.assertEqual((result["status"], len(launches)), ("ok", 1), result)

    @unittest.skipUnless(os.name == "posix", "process groups: POSIX only (W-MCP-002)")
    def test_e6_a_wait_that_fails_after_the_start_is_an_error_that_says_the_process_was_started(self):
        for command, writer in (("summary", False), ("mesh", True)):
            at_raise = {}

            def started(process, at_raise=at_raise):
                # Only the runner's own child (the first process): while the launch call is spied,
                # no helper of this test may start a process of its own (ps), so the child's state
                # is read with poll(), not with _running().
                if at_raise:
                    return
                at_raise["pid"] = process.pid
                real = process.communicate

                def communicate(*args, **kwargs):
                    process.communicate = real          # the wait raises ONCE
                    at_raise["running"] = process.poll() is None
                    raise OSError("the wait broke (made by the test)")

                process.communicate = communicate

            with self.subTest(command=command):
                try:
                    result, launches, _ = call(command, PARAMS[command], {"sleep": 60}, started=started,
                                               timeout_s=30)
                except Exception as error:
                    self.fail(f"run_command raised {type(error).__name__}: {str(error)[:200]}")
                self.addCleanup(_end_quietly, [at_raise["pid"]])
                self.check_shape(result)
                self.assert_error(result, None)
                self.assertEqual(len(launches), 1)
                self.assertIs(at_raise["running"], True, "the child did not run when the wait raised")
                self.assertIn("was started", result["summary"])
                self.assertIn("process group was ended", result["summary"])
                self.assertIn("OSError", result["summary"])
                self.assertNotIn("could not be started", result["summary"])
                self.assertEqual(_gone_within([at_raise["pid"]], 5), [])
                self.assertIs("run folder may hold" in result["next"], writer)

    def test_e7_the_real_door_lists_the_project_names_the_guard_lists(self):
        from mcp_server import names_guard
        env = dict(self.env, FEA_NO_GUI="1", PYTHONIOENCODING="utf-8")
        done = subprocess.run([sys.executable, str(ROOT / "cli.py"), "list", "--json"], cwd=str(ROOT), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-600:])
        door = sorted(project["name"] for project in json.loads(done.stdout.decode("utf-8"))["projects"])
        self.assertEqual(door, names_guard.listed_projects(self.projects))
        self.assertTrue((self.projects / "mbe").is_dir())
        self.assertTrue((self.projects / "lnk").is_symlink())
        self.assertNotIn("mbe", door)

    def test_a_malformed_coverage_file_is_a_fault_of_the_servers_set_up(self):
        broken = self.base / "broken_coverage_e.json"
        broken.write_text("{not json", encoding="utf-8")
        self.assert_refused("list", {}, coverage_file=broken, setup="CoverageError")


def _close(value, expected, relative=1e-6) -> bool:
    return abs(value - expected) <= relative * abs(expected)


class TableR(_Rows):
    """The REAL pipeline (the shipped cli.py and tagging.resolve of this tree), tet AND hex, no solve.
    Parity: the envelope's data against the body of the direct command on the same workspace."""

    TWIN_KEYS = ("run", "run_folder", "mesh_path", "mesh_state_path")
    RUNS = ("r1", "r1twin", "t2", "t2twin", "h1", "h1twin", "h2", "h2twin", "s1")

    @classmethod
    def setUpClass(cls):
        from tests import _gm12d_cases
        from tests import _project_builder as beam
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.workspace = _gm12d_cases.new_workspace(cls._tmp.name)
        cls.projects = cls.workspace / "projects"
        cls.mbeam = beam.make_project(cls.projects, "mbeam")
        for run in cls.RUNS + ("r1/5mm",):
            beam.write_run(cls.mbeam, run)
        beam.make_project(cls.projects, "zeta")
        cls.empty = Path(cls._tmp.name).resolve() / "empty" / "ws"
        (cls.empty / "projects").mkdir(parents=True)
        cls.env = {k: v for k, v in os.environ.items() if k != "FEA_WORKSPACE"}
        cls.env["FEA_WORKSPACE"] = str(cls.workspace)

    def through(self, command, params, status, code, env=None):
        """The envelope of the real command through the runner, and the argv it started."""
        real_popen = subprocess.Popen
        launches = []

        def spy(*args, **kwargs):
            launches.append(args[0])
            return real_popen(*args, **kwargs)

        with mock.patch.object(runner.subprocess, "Popen", spy):
            result = runner.run_command(command, params, environ=self.env if env is None else env)
        self.check_shape(result)
        self.assertEqual((result["status"], result["exit_code"]), (status, code),
                         result["summary"] + "\n" + result["stdout_tail"][-1500:])
        self.assertEqual(len(launches), 1)
        return result, launches[0]

    def direct(self, words, module=None, env=None):
        """(exit code, body) of the direct command: no runner, no envelope."""
        environ = dict(self.env if env is None else env, FEA_NO_GUI="1", PYTHONIOENCODING="utf-8")
        head = [sys.executable, "-m", module] if module else [sys.executable, str(ROOT / "cli.py")]
        done = subprocess.run([*head, *words], cwd=str(ROOT), env=environ, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=1800)
        return done.returncode, json.loads(done.stdout.decode("utf-8"))

    def assert_same(self, result, words, module=None, env=None):
        code, body = self.direct(words, module=module, env=env)
        self.assertEqual(result["exit_code"], code)
        self.assertEqual(result["data"], body)

    def assert_twin(self, result, words, run, twin):
        """Parity of a building command: the direct command on a twin run made alike; every key
        except TWIN_KEYS, texts after the twin's name is replaced by the run's."""
        code, body = self.direct(words)
        self.assertEqual(result["exit_code"], code)
        data = result["data"]
        self.assertEqual(sorted(data), sorted(body))
        self.assertEqual((data["run"], body["run"]), (run, twin))
        renamed = json.loads(json.dumps(body).replace(twin, run))
        for key in data:
            if key not in self.TWIN_KEYS:
                self.assertEqual(data[key], renamed[key], key)

    def test_r1_tet_mesh_is_ok_with_the_files_node_count(self):
        from tests._gm12e_cases import read_msh, solid_elements
        result, argv = self.through("mesh", {"project": "mbeam", "run": "r1", "hex": False, "size": 10}, "ok", 0)
        data = result["data"]
        read = read_msh(Path(data["mesh_path"]))
        self.assertEqual(data["nodes"], read["nodes"])
        self.assertEqual(data["mesher"], "tet")
        self.assertIsNone(data["divisions"])
        self.assertTrue(_close(data["elements_across"], 2.0), data["elements_across"])
        self.assertEqual(list(solid_elements(read)), [11])
        self.assertEqual(result["paths"], {key: data[key] for key in ("run_folder", "mesh_path", "mesh_state_path")})
        self.assertEqual(argv[2:], ["mesh", "mbeam", "r1", "--size", "10", "--json"])
        self.assert_twin(result, ["mesh", "mbeam", "r1twin", "--size", "10", "--json"], "r1", "r1twin")

    def test_r2_hex_mesh_is_ok_with_the_brick_formula_and_the_files_node_count(self):
        from tests._gm12e_cases import read_msh, solid_elements
        result, argv = self.through("mesh", {"project": "mbeam", "run": "h1", "hex": True, "size": 10}, "ok", 0)
        data = result["data"]
        self.assertEqual(data["mesher"], "hex")
        a, b, c = data["divisions"]
        self.assertGreaterEqual(b, 4)
        self.assertGreaterEqual(c, 4)
        formula = ((a + 1) * (b + 1) * (c + 1) + a * (b + 1) * (c + 1) + (a + 1) * b * (c + 1)
                   + (a + 1) * (b + 1) * c)
        read = read_msh(Path(data["mesh_path"]))
        self.assertEqual(data["nodes"], formula)
        self.assertEqual(data["nodes"], read["nodes"])
        self.assertEqual(solid_elements(read), {17: a * b * c})
        self.assertEqual(argv[2:], ["mesh", "mbeam", "h1", "--hex", "--size", "10", "--json"])
        self.assert_twin(result, ["mesh", "mbeam", "h1twin", "--hex", "--size", "10", "--json"], "h1", "h1twin")

    def test_r3_tet_thickness_stop_is_resource_stop(self):
        result, _ = self.through("mesh", {"project": "mbeam", "run": "t2", "hex": False, "size": 15},
                                 "resource_stop", 3)
        data = result["data"]
        self.assertFalse(result["ok"])
        self.assertIn("do not retry", result["next"].lower())
        self.assertEqual((data["status"], data["stop_reason"]), ("resource_stop", "thickness"))
        self.assertIs(data["stop"]["before_build"], False)
        self.assertTrue(_close(data["stop"]["detail"]["elements_across"], 20 / 15), data["stop"]["detail"])
        self.assertTrue(_close(data["stop"]["detail"]["needed_size"], 10, 1e-5), data["stop"]["detail"])
        self.assert_twin(result, ["mesh", "mbeam", "t2twin", "--size", "15", "--json"], "t2", "t2twin")

    def test_r4_hex_node_ceiling_stop_is_resource_stop_and_builds_nothing(self):
        result, _ = self.through("mesh", {"project": "mbeam", "run": "h2", "hex": True, "size": 1},
                                 "resource_stop", 3)
        data = result["data"]
        self.assertFalse(result["ok"])
        self.assertIn("do not retry", result["next"].lower())
        self.assertEqual(data["stop_reason"], "node_ceiling")
        self.assertIs(data["stop"]["before_build"], True)
        self.assertIsNone(data["mesh_path"])
        self.assertNotIn("mesh_path", result["paths"])
        self.assertGreater(data["stop"]["detail"]["nodes"], data["stop"]["detail"]["ceiling"])
        self.assert_twin(result, ["mesh", "mbeam", "h2twin", "--hex", "--size", "1", "--json"], "h2", "h2twin")

    def test_r5_tag_lists_six_faces_and_twelve_edges(self):
        result, _ = self.through("tag", {"project": "mbeam"}, "ok", 0)
        data = result["data"]
        sizes = sorted(face["size"] for face in data["faces"])
        self.assertEqual(len(sizes), 6)
        self.assertTrue(all(_close(got, want) for got, want in zip(sizes, [400, 400, 8000, 8000, 8000, 8000])), sizes)
        self.assertIsNone(data["edges"])
        self.assert_same(result, ["tag", "mbeam", "--list", "--json"])
        result, _ = self.through("tag", {"project": "mbeam", "list_edges": True}, "ok", 0)
        lengths = sorted(edge["size"] for edge in result["data"]["edges"])
        self.assertEqual(len(lengths), 12)
        self.assertTrue(all(_close(got, want) for got, want in zip(lengths, [20] * 8 + [400] * 4)), lengths)
        self.assert_same(result, ["tag", "mbeam", "--list", "--list-edges", "--json"])

    def test_r6_list_and_summary(self):
        result, _ = self.through("list", {}, "ok", 0)
        listed = {project["name"]: [run["name"] for run in project["runs"]] for project in result["data"]["projects"]}
        self.assertEqual(listed, {"mbeam": sorted(self.RUNS), "zeta": []})
        self.assertEqual(sorted(listed), sorted(p.name for p in self.projects.iterdir()))
        # The guard's listing is the door's listing (projects, runs; the study child is in neither).
        from core import run_layout
        from mcp_server import names_guard
        self.assertEqual(names_guard.listed_projects(self.projects), sorted(listed))
        self.assertEqual(run_layout.list_runs(self.mbeam), listed["mbeam"])
        self.assertEqual(result["paths"], {"projects_dir": str(self.projects)})
        self.assert_same(result, ["list", "--json"])
        empty = dict(self.env, FEA_WORKSPACE=str(self.empty))
        result, _ = self.through("list", {}, "error", 1, env=empty)
        self.assertEqual(result["data"]["status"], "no_projects")
        self.assert_same(result, ["list", "--json"], env=empty)
        result, _ = self.through("summary", {"project": "mbeam", "run": "s1"}, "error", 1)
        self.assertEqual(result["data"]["status"], "no_summary")
        self.assert_same(result, ["summary", "mbeam", "s1", "--json"])
        text = "Summary of s1: \u00e9tat \u2013 not a real run\n"
        target = Path(result["data"]["summary_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
        result, _ = self.through("summary", {"project": "mbeam", "run": "s1"}, "ok", 0)
        self.assertEqual(result["data"]["summary_text"], text)
        self.assertEqual(result["paths"], {"summary_path": str(target)})
        self.assert_same(result, ["summary", "mbeam", "s1", "--json"])

    def test_r7_resolve_one_several_and_no_face(self):
        rows = (({"normal": [1, 0, 0], "tolerance_deg": 1, "size_max": 500}, "ok", 0, "ok"),
                ({"size_min": 7000}, "error", 1, "ambiguous"),
                ({"size_min": 9000}, "error", 1, "no_match"))
        for criteria, status, code, word in rows:
            with self.subTest(criteria=criteria):
                result, argv = self.through("tagging.resolve",
                                            {"project": "mbeam", "dim": "face", "criteria": criteria}, status, code)
                data = result["data"]
                self.assertEqual((data["status"], data["checked"]), (word, 6))
                if word == "ok":
                    self.assertTrue(_close(data["match"]["size"], 400), data["match"])
                self.assertEqual(len(data["candidates"]), {"ok": 1, "ambiguous": 4, "no_match": 0}[word])
                self.assertEqual(argv[1:4], ["-m", "tagging.resolve", str(self.mbeam)])
                self.assert_same(result, [str(self.mbeam), "--dim", "face", "--criteria", json.dumps(criteria),
                                          "--json"], module="tagging.resolve")

    def test_r8_reaction_with_a_negative_reference_point_reaches_the_probe(self):
        params = {"project": "mbeam", "run": "s1", "tag": "FIXED_END", "about": [-1, 0, 0]}
        result, argv = self.through("reaction", params, "error", 1)
        self.assertEqual((result["data"]["status"], result["data"]["reason"]), ("refused", "no_results"))
        self.assertEqual(argv[2:], ["reaction", "mbeam", "s1", "FIXED_END", "--about=-1.0,0.0,0.0", "--json"])
        self.assert_same(result, argv[2:])

    def test_r9_presolve_check_on_a_tet_and_a_hex_run(self):
        for run in ("r1", "h1"):
            with self.subTest(run=run):
                result = runner.run_command("presolve-check", {"project": "mbeam", "run": run}, environ=self.env)
                self.check_shape(result)
                word = result["data"]["status"]
                code, status = A_ROWS["presolve-check"][1][word]
                self.assertEqual((result["status"], result["exit_code"]), (status, code), result["summary"])
                self.assert_same(result, ["presolve-check", "mbeam", run, "--json"])


if __name__ == "__main__":
    unittest.main()
