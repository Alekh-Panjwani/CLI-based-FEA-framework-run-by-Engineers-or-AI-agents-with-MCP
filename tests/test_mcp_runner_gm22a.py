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
import unittest
from pathlib import Path

from mcp_server import coverage, envelope

ROOT = Path(__file__).resolve().parent.parent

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
                    "ambiguous_run": (1, "error"), "usage_error": (2, "error")}),
    "mesh": ("mesh", {"ok": (0, "ok"), "resource_stop": (3, "resource_stop"), "error": (1, "error"),
                      "unknown_project": (1, "error"), "unknown_run": (1, "error"),
                      "ambiguous_run": (1, "error"), "usage_error": (2, "error")}),
    "tag": ("tagging.pick", {"ok": (0, "ok"), "unknown_project": (1, "error"), "error": (1, "error"),
                             "usage_error": (2, "error")}),
    "reaction": (None, {"ok": (0, "ok"), "refused": (1, "error")}),
    "presolve-check": ("presolve-check", {PASSED: (0, "ok"), FAILED: (1, "error"),
                                          CONFIG_LOAD_ERROR: (3, "error"), INTERNAL_ERROR: (4, "error")}),
    "tagging.resolve": ("tagging.resolve", {"ok": (0, "ok"), "ambiguous": (1, "error"), "no_match": (1, "error"),
                                            "unknown_project": (1, "error"), "error": (1, "error"),
                                            "usage_error": (2, "error")}),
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
        result = envelope.interpret(command, coverage.load()[command], -9 if kill_self else code, stdout, stderr)
        self.check_shape(result)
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
        self.assertEqual(count, 40)

    def test_the_table_as_built_holds_these_words_and_no_other(self):
        table = coverage.load()
        self.assertEqual(sorted(table), sorted(A_ROWS))
        split = {}
        for command, (key, words) in A_ROWS.items():
            entry = table[command]
            self.assertEqual(entry["body"]["command"], key, command)
            built = {word: (spec["exit_code"], spec["envelope"]) for word, spec in entry["statuses"].items()}
            self.assertEqual(built, words, command)
            self.assertIsNone(entry["tool"], command)
            for _, status in words.values():
                split[status] = split.get(status, 0) + 1
        self.assertEqual(split, {"ok": 8, "untrusted": 1, "resource_stop": 2, "error": 29})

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

    def test_n6_the_types_of_exit_code_and_status_are_exact(self):
        rows = (("run", {"command": "run", "status": "ok", "exit_code": False}),
                ("run", {"command": "run", "status": "ok", "exit_code": 0.0}),
                ("run", {"command": "run", "status": "ok"}),
                ("run", {"command": "run", "status": ["ok"], "exit_code": 0}),
                ("reaction", {"status": "ok", "reason": None, "exit_code": 0}))
        for command, body in rows:
            with self.subTest(body=body):
                self.assert_error(self.outcome(command, text_of(body), 0), 0)


MODULES = ("envelope", "coverage", "names_guard")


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


class _Fake(unittest.TestCase):
    """The name-only workspace, made once per class."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.base = Path(cls._tmp.name).resolve()
        cls.workspace = fake_workspace(cls.base)
        cls.projects = cls.workspace / "projects"
        cls.env = {k: v for k, v in os.environ.items() if k != "FEA_WORKSPACE"}
        cls.env["FEA_WORKSPACE"] = str(cls.workspace)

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


if __name__ == "__main__":
    unittest.main()
