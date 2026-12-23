"""GM.2.2.b: six read-only MCP tools over the runner (list_projects, list_geometry, find_entity,
presolve_check, run_summary, reaction).

Classes: ToolTable (rows T: the table, the schemas, the faults of the table, the result form, the
worker thread), DoorInProcess (rows S, K, F through the server object's own call_tool) and
DoorStdio (the same rows through a real `python -m mcp_server` stdio session). One test per row,
named test_<row id in lower case> (a row with two inputs: _a, _b).

Run with:
    python -m unittest tests.test_mcp_tools_gm22b -v
"""

import contextlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import coverage, envelope, runner, tools

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 60.0

# Written here independently of coverage.json: tool -> command, in the order of a listing.
TOOL_COMMANDS = (("list_projects", "list"), ("list_geometry", "tag"), ("find_entity", "tagging.resolve"),
                 ("presolve_check", "presolve-check"), ("run_summary", "summary"), ("reaction", "reaction"))
SIX = [tool for tool, _ in TOOL_COMMANDS]

STRING = {"type": "string"}
SCHEMAS = {
    "list_projects": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    "list_geometry": {"type": "object", "properties": {"project": STRING, "list_edges": {"type": "boolean"}},
                      "required": ["project"], "additionalProperties": False},
    "find_entity": {"type": "object",
                    "properties": {"project": STRING, "dim": {"type": "string", "enum": ["face", "edge"]},
                                   "criteria": {"type": "object"}},
                    "required": ["project", "dim", "criteria"], "additionalProperties": False},
    "presolve_check": {"type": "object", "properties": {"project": STRING, "run": STRING},
                       "required": ["project", "run"], "additionalProperties": False},
    "run_summary": {"type": "object", "properties": {"project": STRING, "run": STRING},
                    "required": ["project"], "additionalProperties": False},
    "reaction": {"type": "object",
                 "properties": {"project": STRING, "run": STRING, "tag": STRING,
                                "about": {"type": "array", "items": {"type": "number"},
                                          "minItems": 3, "maxItems": 3}},
                 "required": ["project", "run", "tag"], "additionalProperties": False},
}


@contextlib.contextmanager
def launch_spy():
    """Counts the launch calls of the runner (subprocess.Popen as mcp_server.runner sees it); the
    real call is still made."""
    real_popen = subprocess.Popen
    launches = []

    def spy(*args, **kwargs):
        launches.append(args[0] if args else kwargs.get("args"))
        return real_popen(*args, **kwargs)

    with mock.patch.object(runner.subprocess, "Popen", spy):
        yield launches


def _slot(command, value):
    def edit(commands):
        commands[command]["tool"] = value
    return edit


def _two_slots(commands):
    commands["summary"]["tool"] = "list_projects"


# Row T3: fault id -> (the edit of the commands of a copy of the shipped coverage file, the words
# the sentence of the fault must hold).
TABLE_FAULTS = {
    "a": (_slot("run", "run_analysis"), ("writes", "'run'", "'run_analysis'")),
    "b": (_slot("list", "all_projects"), ("no description", "'all_projects'")),
    "c": (_slot("list", None), ("'list_projects'", "tool slot")),
    "d": (_two_slots, ("two slots", "'list_projects'", "'summary'")),
}


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._scratch.cleanup)
        cls.scratch = Path(cls._scratch.name).resolve()

    def faulty_file(self, name, edit) -> Path:
        """A copy of the shipped coverage file with one edit of its commands."""
        document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
        edit(document["runner"]["commands"])
        target = self.scratch / f"coverage_{name}.json"
        target.write_text(json.dumps(document, indent=1), encoding="utf-8")
        return target

    def check_shape(self, result) -> None:
        self.assertEqual(tuple(result), envelope.KEYS)
        self.assertIs(result["ok"], result["status"] == "ok")
        self.assertNotIn("Traceback", json.dumps(result))

    def assert_refused_envelope(self, result, words=(), setup=None) -> None:
        """Refused, no exit code, data {} (or data.reason for a fault of the set-up) and a summary
        that holds every word of `words`."""
        self.check_shape(result)
        self.assertEqual((result["status"], result["ok"], result["exit_code"]), ("refused", False, None), result)
        self.assertEqual(result["data"], {} if setup is None else {"reason": setup}, result)
        self.assertEqual((result["paths"], result["stdout_tail"]), ({}, ""))
        for word in words:
            self.assertIn(word, result["summary"])


class ToolTable(_Base):
    def test_t1_table(self):
        table = tools.tool_table()
        self.assertEqual([(name, entry["command"]) for name, entry in table.items()], list(TOOL_COMMANDS))
        self.assertEqual(len(table), 6)
        commands = coverage.load()
        slots = {command: entry["tool"] for command, entry in commands.items()}
        self.assertEqual(slots, dict({command: tool for tool, command in TOOL_COMMANDS}, run=None, mesh=None))
        for tool, command in TOOL_COMMANDS:
            self.assertIs(commands[command]["writes"], False, command)
            self.assertEqual(table[tool]["name"], tool)
            self.assertEqual(table[tool]["description"], tools.DESCRIPTIONS[tool])
            self.assertGreater(len(table[tool]["description"]), 80, tool)
        self.assertEqual(sorted(tools.DESCRIPTIONS), sorted(SIX))

    def test_t2_input_schemas(self):
        table = tools.tool_table()
        for tool in SIX:
            with self.subTest(tool=tool):
                self.assertEqual(table[tool]["inputSchema"], SCHEMAS[tool])
        # the types this leaf's six commands do not use
        entry = {"parameters": {"n": {"type": "positive_int", "required": True},
                                "size": {"type": "positive_number", "required": False}}}
        self.assertEqual(tools.input_schema(entry),
                         {"type": "object", "properties": {"n": {"type": "integer"}, "size": {"type": "number"}},
                          "required": ["n"], "additionalProperties": False})

    def assert_table_fault(self, fault: str) -> None:
        edit, words = TABLE_FAULTS[fault]
        path = self.faulty_file(fault, edit)
        with self.assertRaises(tools.ToolTableError) as raised:
            tools.tool_table(coverage_file=path)
        sentence = str(raised.exception)
        for word in words:
            self.assertIn(word, sentence)
        self.assertNotIn("\n", sentence)
        self.assertNotIsInstance(raised.exception, coverage.CoverageError)
        for tool in SIX:
            with self.subTest(tool=tool), launch_spy() as launches:
                result = tools.call(tool, {}, coverage_file=path)
                self.assert_refused_envelope(result, words, setup="ToolTableError")
                self.assertEqual(result["next"], envelope.NEXT_SERVER_SETUP)
                self.assertEqual(launches, [])

    def test_t3_a(self):
        self.assert_table_fault("a")

    def test_t3_b(self):
        self.assert_table_fault("b")

    def test_t3_c(self):
        self.assert_table_fault("c")

    def test_t3_d(self):
        self.assert_table_fault("d")

    def test_t3_e(self):
        path = self.scratch / "coverage_e.json"
        path.write_text("{ this is not JSON", encoding="utf-8")
        with self.assertRaises(coverage.CoverageError) as raised:
            tools.tool_table(coverage_file=path)
        self.assertNotIsInstance(raised.exception, tools.ToolTableError)
        with launch_spy() as launches:
            result = tools.call("list_projects", {}, coverage_file=path)
        self.assert_refused_envelope(result, ("is not JSON",), setup="CoverageError")
        self.assertEqual(launches, [])

    def test_t6(self):
        for name in ("nosuch_tool", "list", "run", "mesh", "server_info", "", None, 7):
            with self.subTest(name=name), launch_spy() as launches:
                result = tools.call(name, {})
                self.assert_refused_envelope(result, ("unknown tool",))
                self.assertEqual(launches, [])

    def test_t7_import(self):
        code = ("import sys, mcp_server.tools; "
                "bad=[m for m in ('core','cli','run','mcp','anyio','tagging','tools') if m in sys.modules]; "
                "print('BAD', bad) if bad else None")
        done = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                              timeout=LIMIT)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))


if __name__ == "__main__":
    unittest.main()
