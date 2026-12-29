"""GM.2.2.b: six read-only MCP tools over the runner (list_projects, list_geometry, find_entity,
presolve_check, run_summary, reaction).

Classes: ToolTable (rows T: the table, the schemas, the faults of the table, the worker thread, one
call at a time), DoorInProcess (the rows through the server object's own call_tool, door (i)) and
DoorStdio (the same rows through a real `python -m mcp_server` stdio session, door (ii)). One test
per row, named test_<row id in lower case> (a row with two inputs: _a, _b). The rows both doors
run are written once, in _Rows.

On EVERY call of a row S, F, K and O: the walk of the WHOLE workspace folder is equal before and
after (manifest), and the protocol result has ONE text block that a STRICT JSON reader parses to
the structured content, the eight envelope keys, and isError true exactly when the status is not
"ok" (row T5). Rows N1-N4 (an answer that is not finite) run with run_command replaced by the
stand-in of tests/_gm22b_notfinite.py, at door (ii) inside a real stdio server.

Run with:
    python -m unittest tests.test_mcp_tools_gm22b -v
"""

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import coverage, envelope, runner, tools
from mcp_server.server import build_server
from tests import _gm22b_fixture as fixture
from tests import _gm22b_notfinite as notfinite

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose): seconds before a test gives up

# Written here independently of coverage.json: tool -> command, in the order of a listing.
TOOL_COMMANDS = (("list_projects", "list"), ("list_geometry", "tag"), ("find_entity", "tagging.resolve"),
                 ("presolve_check", "presolve-check"), ("run_summary", "summary"), ("reaction", "reaction"),
                 ("project_status", "status"), ("list_materials", "materials"))
SIX = [tool for tool, _ in TOOL_COMMANDS]
# The two WRITING tools (GM.3.2.a), after the read-only ones in a listing; their own rows stand in
# tests/test_mcp_write_tools_gm32a.py.
WRITING_COMMANDS = (("new_project", "new"), ("setup_run", "setup"), ("mesh_run", "mesh"),
                    ("render_report", "view"))     # the last two since GM.3.2.b (tests/test_mcp_mesh_report_gm32b.py)
WRITING = [tool for tool, _ in WRITING_COMMANDS]
# The three job tools (GM.4.2.b), last in a listing: start_run and stop_run WRITE, run_status is
# read-only; their own rows stand in tests/test_mcp_job_tools_gm42b.py.
JOB_COMMANDS = (("start_run", "start-run"), ("run_status", "run-status"), ("stop_run", "stop-run"))
JOB = [tool for tool, _ in JOB_COMMANDS]
JOB_WRITING = ["start_run", "stop_run"]
# The three tools of GM.20.2.a, last in a listing, all WRITING; their own rows stand in
# tests/test_mcp_copy_rename_gm202a.py.
COPY_RENAME_COMMANDS = (("copy_run", "copy-run"), ("rename_run", "rename-run"),
                        ("rename_project", "rename-project"),
                        ("edit_run", "edit-run"), ("untag", "untag"),      # GM.20.2.b1 (tests/test_mcp_edit_untag_gm202b1.py)
                        ("start_convergence_study", "start-study"),      # GM.20.2.b3 (tests/test_mcp_study_tool_gm202b3.py)
                        ("render_picture", "view-picture"),             # GM.20.2.c1 (tests/test_picture_door_gm202c1.py)
                        ("start_determinism_check", "start-check"))     # GM.20.2.c (tests/test_mcp_check_tool_gm202c.py)
COPY_RENAME = [tool for tool, _ in COPY_RENAME_COMMANDS]
LATER = [*WRITING, *JOB, *COPY_RENAME]          # every tool listed after the eight read-only ones
LISTED = ["server_info", *SIX, *LATER]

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
    "project_status": {"type": "object", "properties": {"project": STRING},
                       "required": ["project"], "additionalProperties": False},
    "list_materials": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    # The writing tools and the job tools, as they stand after GM.4.2.b (the table held the eight
    # read-only tools only, and test_t1 of both doors was red from the first writing tool on).
    "new_project": {"type": "object", "properties": {"name": STRING, "step_path": STRING},
                    "required": ["name", "step_path"], "additionalProperties": False},
    "setup_run": {"type": "object", "properties": {"project": STRING, "run": STRING, "config": {"type": "object"}},
                  "required": ["project", "run", "config"], "additionalProperties": False},
    "mesh_run": {"type": "object",
                 "properties": {"project": STRING, "run": STRING, "hex": {"type": "boolean"},
                                "size": {"type": "number"}, "target_nodes": {"type": "integer"}},
                 "required": ["project", "run", "hex"], "additionalProperties": False},
    "render_report": {"type": "object",
                      "properties": {"project": STRING, "run": STRING, "fields": STRING,
                                     "increment": {"type": "integer"}, "scale": {"type": ["string", "number"]},
                                     "no_undeformed": {"type": "boolean"}},
                      "required": ["project", "run"], "additionalProperties": False},
    "start_run": {"type": "object", "properties": {"project": STRING, "run": STRING},
                  "required": ["project", "run"], "additionalProperties": False},
    "run_status": {"type": "object", "properties": {"project": STRING, "run": STRING, "job": STRING},
                   "required": ["project", "run"], "additionalProperties": False},
    "stop_run": {"type": "object", "properties": {"project": STRING, "run": STRING, "job": STRING},
                 "required": ["project", "run"], "additionalProperties": False},
    "copy_run": {"type": "object",
                 "properties": {"project": STRING, "run": STRING, "new_run": STRING,
                                "keep_mesh": {"type": "boolean"}, "new_mesh": {"type": "boolean"}},
                 "required": ["project", "run", "new_run"], "additionalProperties": False},
    "rename_run": {"type": "object", "properties": {"project": STRING, "run": STRING, "new_run": STRING},
                   "required": ["project", "run", "new_run"], "additionalProperties": False},
    "rename_project": {"type": "object", "properties": {"project": STRING, "new_project": STRING},
                       "required": ["project", "new_project"], "additionalProperties": False},
    "edit_run": {"type": "object",
                 "properties": {"project": STRING, "run": STRING,
                                "force": {"type": "object", "properties": {"tag": STRING, "value": {"type": "number"}},
                                          "required": ["tag", "value"], "additionalProperties": False},
                                "axis": {"type": "object",
                                         "properties": {"tag": STRING, "axis": {"type": "string", "enum": ["x", "y", "z"]}},
                                         "required": ["tag", "axis"], "additionalProperties": False},
                                "material": STRING, "nlgeom": {"type": "string", "enum": ["on", "off"]},
                                "validation_force": {"type": "number"}},
                 "required": ["project", "run"], "additionalProperties": False},
    "untag": {"type": "object", "properties": {"project": STRING, "run": STRING, "tag": STRING},
              "required": ["project", "run", "tag"], "additionalProperties": False},
    "start_convergence_study": {"type": "object",
                                "properties": {"project": STRING, "run": STRING,
                                               "sizes": {"type": "array", "items": {"type": "number"},
                                                         "minItems": 1},
                                               "force": {"type": "boolean"},
                                               # G6.5.6.a: watch, change_limits, auto, ratio, max_steps
                                               "watch": {"type": "array", "items": {"type": "string"},
                                                         "minItems": 1},
                                               "change_limits": {"type": "object",
                                                                 "additionalProperties": {"type": "number"},
                                                                 "minProperties": 1},
                                               "auto": {"type": "boolean"}, "ratio": {"type": "number"},
                                               "max_steps": {"type": "integer"}},
                                "required": ["project", "run"], "additionalProperties": False},
    "render_picture": {"type": "object",
                       "properties": {"project": STRING, "run": STRING, "field": STRING,
                                      "increment": {"type": "integer"}, "scale": {"type": ["string", "number"]},
                                      "no_undeformed": {"type": "boolean"}},
                       "required": ["project", "run", "field"], "additionalProperties": False},
    "start_determinism_check": {"type": "object",
                                "properties": {"project": STRING, "run": STRING, "threads": {"type": "integer"},
                                               "trials": {"type": "integer"}},
                                "required": ["project", "run"], "additionalProperties": False},
}


class FX:
    """The module's fixture (setUpModule): fixture W and a scratch folder."""


def setUpModule():
    FX.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(FX.tmp.cleanup)
    built = fixture.build(FX.tmp.name)
    FX.workspace, FX.projects, FX.empty = built["workspace"], built["projects"], built["empty"]
    FX.mbeam = built["mbeam"]
    FX.scratch = Path(FX.tmp.name).resolve() / "scratch"
    FX.scratch.mkdir()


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


def _moved_onto_run(commands):
    """ONE fault: the DESCRIBED tool list_projects stands on the writing command `run` and the
    slot of `list` is null. Every description still has a slot and no name stands twice, so only
    the `writes` check can refuse this table."""
    commands["run"]["tool"] = "list_projects"
    commands["list"]["tool"] = None


# Row T3: fault id -> (the edit of the commands of a copy of the shipped coverage file, the words
# the sentence of the fault must hold).
TABLE_FAULTS = {
    "a": (_moved_onto_run, ("writes", "'run'", "'list_projects'")),
    "b": (_slot("list", "all_projects"), ("no description", "'all_projects'")),
    "c": (_slot("list", None), ("'list_projects'", "tool slot")),
    "d": (_two_slots, ("two slots", "'list_projects'", "'summary'")),
}


def faulty_document(edit) -> str:
    """The text of the shipped coverage file with one edit of its commands."""
    document = json.loads(coverage.default_file().read_text(encoding="utf-8"))
    edit(document["runner"]["commands"])
    return json.dumps(document, indent=1)


def strict_json(text: str):
    """The object of a text read as STRICT JSON: the words NaN, Infinity and -Infinity, which
    Python's reader accepts by default, raise a ValueError here."""
    def not_strict(word):
        raise ValueError(f"not strict JSON: the constant {word}")
    return json.loads(text, parse_constant=not_strict)


def info_of(result) -> dict:
    """The dict server_info returned, from FastMCP's own result form (in process: content blocks,
    or blocks and structured content; over the protocol: a CallToolResult)."""
    blocks = getattr(result, "content", None)
    if blocks is None:
        blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(list(blocks)[0].text)


class _Checks(unittest.TestCase):
    def check_shape(self, answer) -> None:
        self.assertEqual(tuple(answer), envelope.KEYS)
        self.assertIs(answer["ok"], answer["status"] == "ok")
        self.assertNotIn("Traceback", json.dumps(answer))

    def assert_refused_envelope(self, answer, words=(), setup=None) -> None:
        """Refused, no exit code, data {} (or data.reason for a fault of the set-up) and a summary
        that holds every word of `words`."""
        self.check_shape(answer)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("refused", False, None), answer)
        self.assertEqual(answer["data"], {} if setup is None else {"reason": setup}, answer)
        self.assertEqual((answer["paths"], answer["stdout_tail"]), ({}, ""))
        self.assertEqual(answer["next"], envelope.NEXT["refused"] if setup is None else envelope.NEXT_SERVER_SETUP)
        for word in words:
            self.assertIn(word, answer["summary"])


class ToolTable(_Checks):
    def faulty_file(self, name, edit) -> Path:
        target = FX.scratch / f"coverage_{name}.json"
        target.write_text(faulty_document(edit), encoding="utf-8")
        return target

    def test_t1_table(self):
        table = tools.tool_table()
        self.assertEqual([(name, entry["command"]) for name, entry in table.items()],
                         [*TOOL_COMMANDS, *WRITING_COMMANDS, *JOB_COMMANDS, *COPY_RENAME_COMMANDS])
        self.assertEqual(len(table), 23)     # 22 before GM.20.2.c; 21 before GM.20.2.c1; 20 before GM.20.2.b3
        commands = coverage.load()
        slots = {command: entry["tool"] for command, entry in commands.items()}
        self.assertEqual(slots, dict({command: tool for tool, command in (*TOOL_COMMANDS, *WRITING_COMMANDS,
                                                                          *JOB_COMMANDS, *COPY_RENAME_COMMANDS)},
                                     run=None))
        for tool, command in WRITING_COMMANDS:
            self.assertIs(commands[command]["writes"], True, command)
        for tool, command in JOB_COMMANDS:
            self.assertIs(commands[command]["writes"], tool in JOB_WRITING, command)
        for tool, command in COPY_RENAME_COMMANDS:
            self.assertIs(commands[command]["writes"], True, command)
        self.assertEqual(list(tools.WRITING_TOOLS), [*WRITING, *JOB_WRITING, *COPY_RENAME])
        for tool, command in TOOL_COMMANDS:
            self.assertIs(commands[command]["writes"], False, command)
            self.assertEqual(table[tool]["name"], tool)
            self.assertEqual(table[tool]["description"], tools.DESCRIPTIONS[tool])
            self.assertGreater(len(table[tool]["description"]), 80, tool)
        self.assertEqual(sorted(tools.DESCRIPTIONS), sorted([*SIX, *LATER]))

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
        for build in (tools.tool_table, build_server):
            with self.assertRaises(tools.ToolTableError) as raised:
                build(coverage_file=path)
            sentence = str(raised.exception)
            for word in words:
                self.assertIn(word, sentence)
            self.assertNotIn("\n", sentence)
            self.assertNotIsInstance(raised.exception, coverage.CoverageError)
        for tool in SIX:
            with self.subTest(tool=tool), launch_spy() as launches:
                answer = tools.call(tool, {}, coverage_file=path)
                self.assert_refused_envelope(answer, words, setup="ToolTableError")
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
        path = FX.scratch / "coverage_e.json"
        path.write_text("{ this is not JSON", encoding="utf-8")
        for build in (tools.tool_table, build_server):
            with self.assertRaises(coverage.CoverageError) as raised:
                build(coverage_file=path)
            self.assertNotIsInstance(raised.exception, tools.ToolTableError)
        with launch_spy() as launches:
            answer = tools.call("list_projects", {}, coverage_file=path)
        self.assert_refused_envelope(answer, ("is not JSON",), setup="CoverageError")
        self.assertEqual(launches, [])

    def test_t3_f(self):
        """The REAL door on a copy of mcp_server/ whose table has fault (a): no start."""
        copy = FX.scratch / "copy_fault_a"
        shutil.copytree(ROOT / "mcp_server", copy / "mcp_server", ignore=shutil.ignore_patterns("__pycache__"))
        table_file = copy / "mcp_server" / coverage.COVERAGE_FILE_NAME
        table_file.write_text(faulty_document(TABLE_FAULTS["a"][0]), encoding="utf-8")
        with self.assertRaises(tools.ToolTableError) as raised:
            tools.tool_table(coverage_file=table_file)
        sentence = str(raised.exception)
        self.assertIn("writes", sentence)
        done = subprocess.run([sys.executable, "-m", "mcp_server"], cwd=str(copy), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=LIMIT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(done.stdout, b"")
        lines = [line for line in done.stderr.decode("utf-8", "replace").splitlines() if line.strip()]
        self.assertTrue(lines, "nothing on stderr")
        self.assertIn(sentence, lines[-1])
        self.assertIn("ToolTableError", lines[-1])

    def test_t10(self):
        """A server that STARTED on a good table (a copy); the copy is THEN edited to the fault of
        T3 (a): every pipeline tool is answered refused with data.reason, no process is started,
        and the listing stays the one of the start."""
        path = FX.scratch / "coverage_t10.json"
        shutil.copyfile(coverage.default_file(), path)
        server = build_server(coverage_file=path)

        def send(name, arguments):
            with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(FX.workspace)}), launch_spy() as launches:
                result = asyncio.run(asyncio.wait_for(server.call_tool(name, arguments), fixture.CALL_LIMIT))
            return result, launches

        result, launches = send("list_projects", {})
        self.assertEqual(result.structuredContent["status"], "ok", result.structuredContent)
        self.assertEqual(len(launches), 1)
        edit, _ = TABLE_FAULTS["a"]
        path.write_text(faulty_document(edit), encoding="utf-8")
        calls = (("list_projects", {}),
                 ("list_geometry", {"project": "mbeam"}),
                 ("find_entity", {"project": "mbeam", "dim": "face", "criteria": {"normal": [1, 0, 0]}}),
                 ("presolve_check", {"project": "mbeam", "run": "rt"}),
                 ("run_summary", {"project": "mbeam", "run": "rt"}),
                 ("reaction", {"project": "mbeam", "run": "rt", "tag": "FIXED_END"}),
                 ("project_status", {"project": "mbeam"}),
                 ("list_materials", {}))
        self.assertEqual([name for name, _ in calls], SIX)
        for name, arguments in calls:
            with self.subTest(tool=name):
                result, launches = send(name, arguments)
                self.assertEqual(launches, [])
                self.assert_refused_envelope(result.structuredContent, ("writes",), setup="ToolTableError")
                self.assertIs(result.isError, True)
        self.assertEqual([tool.name for tool in asyncio.run(server.list_tools())], LISTED)

    def slow_server(self, seconds: float):
        """(server, state): run_command is replaced by a function that waits and counts."""
        state = {"now": 0, "peak": 0, "calls": 0, "threads": []}
        lock = threading.Lock()

        def slow(command, params=None, **options):
            with lock:
                state["now"] += 1
                state["calls"] += 1
                state["peak"] = max(state["peak"], state["now"])
                state["threads"].append(threading.get_ident())
            time.sleep(seconds)
            with lock:
                state["now"] -= 1
            return envelope.build("ok", 0, f"slow {command}")

        return build_server(), state, mock.patch.object(runner, "run_command", slow)

    def test_t4(self):
        """Worker thread: server_info, started AFTER the tool call, answers BEFORE it. The wait
        of 1.0 s is the row's own; the 0.2 s before server_info starts is PROVISIONAL (it only
        has to lie inside that wait)."""
        server, state, patch = self.slow_server(1.0)
        order = []

        async def tool_call():
            result = await server.call_tool("list_projects", {})
            order.append("tool")
            return result

        async def info_call():
            await asyncio.sleep(0.2)
            result = await server.call_tool("server_info", {})
            order.append("info")
            return result

        async def scenario():
            return threading.get_ident(), await asyncio.gather(tool_call(), info_call())

        with patch:
            loop_thread, (tool_result, info) = asyncio.run(asyncio.wait_for(scenario(), LIMIT))
        self.assertEqual(order, ["info", "tool"])
        self.assertEqual(len(state["threads"]), 1)
        self.assertNotEqual(state["threads"][0], loop_thread)
        self.assertEqual(info_of(info)["status"], "ok")
        self.assertEqual(tool_result.structuredContent["summary"], "slow list")

    def test_t8(self):
        """One pipeline call at a time: three calls started together never overlap. The waits
        (0.4 s per call, 0.1 s before server_info starts) are PROVISIONAL test timings: the row
        is asserted by the count in flight and by the order, not by a duration threshold."""
        server, state, patch = self.slow_server(0.4)

        async def info_call():
            await asyncio.sleep(0.1)
            result = await server.call_tool("server_info", {})
            return result, state["calls"]

        async def scenario():
            return await asyncio.gather(server.call_tool("list_projects", {}),
                                        server.call_tool("list_geometry", {"project": "mbeam"}),
                                        server.call_tool("run_summary", {"project": "mbeam"}), info_call())

        with patch:
            first, second, third, (info, calls_then) = asyncio.run(asyncio.wait_for(scenario(), LIMIT))
        self.assertEqual((state["peak"], state["calls"], state["now"]), (1, 3, 0))
        self.assertEqual([r.structuredContent["summary"] for r in (first, second, third)],
                         ["slow list", "slow tag", "slow summary"])
        self.assertLess(calls_then, 3)           # server_info answered before the third call began
        self.assertEqual(info_of(info)["status"], "ok")

    def test_t9(self):
        """A tool added with FastMCP's own decorator is still listed (first) and callable."""
        server = build_server()

        @server.tool()
        def noisy() -> dict:
            """Test-only tool."""
            return {"status": "ok", "noisy": 7}

        names = [tool.name for tool in asyncio.run(server.list_tools())]
        self.assertEqual(names, ["server_info", "noisy", *SIX, *LATER])
        self.assertEqual(info_of(asyncio.run(server.call_tool("noisy", {})))["noisy"], 7)

    def test_t9_same_name_twice(self):
        """A FastMCP tool with the name of a pipeline tool: no silent winner."""
        server = build_server()

        @server.tool(name="list_projects")
        def other() -> dict:
            """Test-only tool."""
            return {"status": "ok", "other": 1}

        with self.assertRaises(tools.ToolTableError) as raised:
            asyncio.run(server.list_tools())
        self.assertIn("'list_projects'", str(raised.exception))
        with launch_spy() as launches:
            result = asyncio.run(server.call_tool("list_projects", {}))
        self.assertIs(result.isError, True)
        self.assert_refused_envelope(result.structuredContent, ("'list_projects'", "registered twice"),
                                     setup="ToolTableError")
        self.assertEqual(launches, [])

    def test_t6(self):
        for name in ("nosuch_tool", "list", "run", "mesh", "server_info", "", None, 7):
            with self.subTest(name=name), launch_spy() as launches:
                answer = tools.call(name, {})
                self.assert_refused_envelope(answer, ("unknown tool",))
                self.assertEqual(launches, [])

    def test_t7_import(self):
        code = ("import sys, mcp_server.tools; "
                "bad=[m for m in ('core','cli','run','mcp','anyio','tagging','tools') if m in sys.modules]; "
                "print('BAD', bad) if bad else None")
        done = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                              timeout=LIMIT)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))

    def test_t7_copy_alone(self):
        """`python -m mcp_server` from a copy of mcp_server/ ALONE starts and lists the tools of LISTED."""
        copy = FX.scratch / "copy_alone"
        shutil.copytree(ROOT / "mcp_server", copy / "mcp_server", ignore=shutil.ignore_patterns("__pycache__"))
        session = fixture.StdioSession(FX.workspace, FX.scratch / "copy_alone_stderr.txt", cwd=copy)
        try:
            names = [tool.name for tool in session.list_tools()]
        finally:
            session.close()
        self.assertEqual(names, LISTED)


class _Rows(_Checks):
    """The rows both doors run. A door gives send(name, arguments, empty) -> (the protocol result,
    the launch calls a spy saw or None when the door cannot count them), listing() -> the tools as
    (name, description, input schema), server_info() -> its dict, and server_stderr() -> text."""

    def tool(self, name, arguments, empty=False):
        """(envelope, launches) of one call, with the manifest and the result form checked."""
        workspace = FX.empty if empty else FX.workspace      # the WHOLE folder, not only projects/
        before = fixture.manifest(workspace)
        result, launches = self.send(name, arguments, empty)
        after = fixture.manifest(workspace)
        self.assertEqual(before, after, f"{name}: the workspace folder changed")
        return self.whole(result), launches

    def whole(self, result) -> dict:
        """The envelope of a protocol result (row T5 on every call)."""
        self.assertEqual(len(result.content), 1)
        self.assertEqual(result.content[0].type, "text")
        answer = result.structuredContent
        try:
            read = strict_json(result.content[0].text)
        except ValueError as error:
            self.fail(f"the text block is not strict JSON: {error}")
        self.assertEqual(read, answer)
        self.check_shape(answer)
        self.assertIs(result.isError, answer["status"] != "ok")
        return answer

    def refused(self, name, arguments, *words) -> dict:
        """Refused before any process, data {} exactly, the summary names the row's own word."""
        answer, launches = self.tool(name, arguments)
        self.assert_refused_envelope(answer, words)
        if launches is not None:
            self.assertEqual(launches, [])
        self.assertNotIn("Traceback", self.server_stderr())
        return answer

    def delivered(self, name, arguments) -> dict:
        """The body of a call that must answer ok / exit 0 from ONE process."""
        answer, launches = self.tool(name, arguments)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("ok", True, 0),
                         answer["summary"] + "\n" + answer["stdout_tail"][-1500:])
        if launches is not None:
            self.assertEqual(len(launches), 1)
        return answer["data"]

    def failed(self, name, arguments, empty=False) -> dict:
        """The body of a call whose process RAN and did not deliver: error (never refused, never
        ok), the child's exit code 1."""
        answer, launches = self.tool(name, arguments, empty)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("error", False, 1),
                         answer["summary"] + "\n" + answer["stdout_tail"][-1500:])
        if launches is not None:
            self.assertEqual(len(launches), 1)
        return answer["data"]

    def assert_near(self, got, expected) -> None:
        """Areas, lengths, centroids: |got - expected| <= 1e-6 x max(1, |expected|)."""
        self.assertLessEqual(abs(got - expected), 1e-6 * max(1.0, abs(expected)), (got, expected))

    def assert_point(self, got, expected) -> None:
        self.assertEqual(len(got), 3)
        for value, wanted in zip(got, expected):
            self.assert_near(value, wanted)

    def is_point(self, got, expected) -> bool:
        return len(got) == 3 and all(abs(v - w) <= 1e-6 * max(1.0, abs(w)) for v, w in zip(got, expected))

    # ---- rows S: status ok ----
    def test_s1(self):
        data = self.delivered("list_projects", {})
        self.assertEqual(len(data["projects"]), 2)
        marks = {project["name"]: {run["name"]: run["marks"] for run in project["runs"]}
                 for project in data["projects"]}
        self.assertEqual(set(marks), {"mbeam", "zeta"})
        self.assertEqual(set(marks["mbeam"]), {"rt", "rh", "rm", "r0", "rbad"})
        self.assertEqual(len(next(p for p in data["projects"] if p["name"] == "mbeam")["runs"]), 5)
        for run in ("rt", "rh"):
            self.assertIn("meshed", marks["mbeam"][run])
            self.assertIn("solved", marks["mbeam"][run])
        self.assertIn("meshed", marks["mbeam"]["rm"])
        self.assertNotIn("solved", marks["mbeam"]["rm"])
        self.assertEqual(marks["mbeam"]["r0"], [])

    def test_s3(self):
        data = self.delivered("list_geometry", {"project": "mbeam", "list_edges": True})
        faces, edges = data["faces"], data["edges"]
        self.assertEqual(len(faces), 6)
        for got, wanted in zip(sorted(face["size"] for face in faces), [400, 400, 8000, 8000, 8000, 8000]):
            self.assert_near(got, wanted)
        self.assert_near(sum(face["size"] for face in faces), 32800)
        self.assertEqual(len(edges), 12)
        for got, wanted in zip(sorted(edge["size"] for edge in edges), [20] * 8 + [400] * 4):
            self.assert_near(got, wanted)
        self.assert_near(sum(edge["size"] for edge in edges), 1760)
        for point in ((0, 10, 10), (400, 10, 10), (200, 0, 10), (200, 20, 10), (200, 10, 0), (200, 10, 20)):
            self.assertEqual(sum(1 for face in faces if self.is_point(face["centroid"], point)), 1, point)

    def test_s4_a(self):
        data = self.delivered("find_entity", {"project": "mbeam", "dim": "face",
                                              "criteria": {"normal": [1, 0, 0], "tolerance_deg": 5}})
        self.assertEqual(len(data["candidates"]), 1)
        self.assertEqual(data["match"], data["candidates"][0])
        self.assert_point(data["match"]["centroid"], (400, 10, 10))
        self.assert_near(data["match"]["size"], 400)
        self.assertEqual(data["checked"], 6)

    def test_s4_b(self):
        criteria = {"direction": [1, 0, 0], "tolerance_deg": 5, "centroid_near": [200, 20, 20], "radius": 1}
        data = self.delivered("find_entity", {"project": "mbeam", "dim": "edge", "criteria": criteria})
        self.assertEqual(len(data["candidates"]), 1)
        self.assertEqual(data["match"], data["candidates"][0])
        self.assert_point(data["match"]["centroid"], (200, 20, 20))
        self.assert_near(data["match"]["size"], 400)
        self.assertEqual(data["checked"], 12)

    def presolve_row(self, run):
        data = self.delivered("presolve_check", {"project": "mbeam", "run": run})
        self.assertEqual(data["status"], "PRESOLVE_CHECKS_PASSED")
        self.assertEqual(data["failed_checks"], [])
        self.assertEqual((data["project"], data["run"]), ("mbeam", run))

    def test_s5_a(self):
        self.presolve_row("rt")

    def test_s5_b(self):
        self.presolve_row("rh")

    def summary_row(self, run, mesher):
        from core import run_layout
        data = self.delivered("run_summary", {"project": "mbeam", "run": run})
        path = Path(data["summary_path"])
        self.assertEqual(path, run_layout.summary_file(run_layout.run_root(FX.mbeam, run)))
        text = data["summary_text"]
        self.assertEqual(text, path.read_bytes().decode("utf-8"))
        self.assertEqual((data["project"], data["run"]), ("mbeam", run))
        self.assertEqual(re.findall(r"(?m)^Run\s*:\s*(\S+)\s*$", text), [run])
        self.assertEqual(re.findall(r"(?m)^Mesh type\s*:\s*(\S+)\s*$", text), [mesher])
        peaks = re.findall(r"(?m)^Peak displacement\s*:\s*([0-9.eE+-]+) mm", text)
        self.assertEqual(len(peaks), 1, text)
        self.assertGreaterEqual(float(peaks[0]), 1.612)      # 1.662 mm within 3 %
        self.assertLessEqual(float(peaks[0]), 1.712)

    def test_s6_a(self):
        self.summary_row("rt", "tet")

    def test_s6_b(self):
        self.summary_row("rh", "hex")

    def reaction_row(self, run):
        for about, moment in (([0, 10, 10], (0, 0, 80000)), ([400, 10, 10], (0, 0, 0))):
            with self.subTest(about=about):
                data = self.delivered("reaction", {"project": "mbeam", "run": run, "tag": "FIXED_END",
                                                   "about": about})
                self.assertEqual(len(data["force"]), 3)
                for got, wanted in zip(data["force"], (0, 200, 0)):
                    self.assertLessEqual(abs(got - wanted), 0.2, data["force"])
                self.assertLessEqual(abs(data["force_magnitude"] - 200), 0.2)
                self.assertEqual(len(data["moment"]), 3)
                for got, wanted in zip(data["moment"], moment):
                    self.assertLessEqual(abs(got - wanted), 80, data["moment"])
                self.assertEqual(data["node_count"], data["nodes_in_set"])
                self.assertGreater(data["node_count"], 0)
                self.assert_point(data["reference_point"], about)
                self.assertEqual((data["tag"], data["run"]), ("FIXED_END", f"mbeam/{run}"))

    def test_s7_a(self):
        self.reaction_row("rt")

    def test_s7_b(self):
        self.reaction_row("rh")

    # ---- rows K: a process ran and did not deliver ----
    def test_k1(self):
        data = self.failed("reaction", {"project": "mbeam", "run": "rt", "tag": "LOAD_FACE"})
        code, body = fixture.direct(FX.workspace, ["reaction", "mbeam", "rt", "LOAD_FACE", "--json"])
        self.assertEqual(code, 1)
        self.assertEqual(data["status"], "refused")
        self.assertEqual(data["reason"], body["reason"])      # parity with the direct command
        self.assertEqual(data, body)
        self.assertEqual(data["reason"], "loaded_tag")

    def test_k2(self):
        data = self.failed("reaction", {"project": "mbeam", "run": "rm", "tag": "FIXED_END"})
        self.assertEqual((data["status"], data["reason"]), ("refused", "no_results"))

    def test_k3(self):
        data = self.failed("presolve_check", {"project": "mbeam", "run": "rbad"})
        self.assertEqual(data["status"], "PRESOLVE_CHECKS_FAILED")
        self.assertGreaterEqual(len(data["failed_checks"]), 1)

    def test_k4(self):
        data = self.failed("run_summary", {"project": "mbeam", "run": "rm"})
        self.assertEqual(data["status"], "no_summary")

    def test_k5(self):
        data = self.failed("find_entity", {"project": "mbeam", "dim": "face",
                                           "criteria": {"size_min": 7999, "size_max": 8001}})
        self.assertEqual(data["status"], "ambiguous")
        self.assertEqual(len(data["candidates"]), 4)

    def test_k6(self):
        data = self.failed("list_projects", {}, empty=True)
        self.assertEqual(data["status"], "no_projects")

    # ---- rows O: a tool WITHOUT its optional argument, a real process ----
    def test_o1(self):
        data = self.delivered("list_geometry", {"project": "mbeam"})
        self.assertEqual(len(data["faces"]), 6)
        self.assertIn("edges", data)
        self.assertIsNone(data["edges"])

    def test_o2(self):
        data = self.failed("run_summary", {"project": "zeta"})
        self.assertEqual(data["status"], "no_summary")
        self.assertEqual(data["run"], "z1")

    def test_o3(self):
        data = self.failed("run_summary", {"project": "mbeam"})
        self.assertEqual(data["status"], "ambiguous_run")
        self.assertEqual(len(data["runs"]), 5)
        self.assertEqual(set(data["runs"]), set(fixture.RUNS))

    def reaction_without_about(self, run):
        """Statics about the point p the answer itself names: the reaction (0, +200, 0) N acts at
        the centroid c = (0, 10, 10) with the moment (0, 0, 80,000) N mm about c, so about p it is
        (-200 x (10 - pz), 0, 80,000 - 200 x px)."""
        data = self.delivered("reaction", {"project": "mbeam", "run": run, "tag": "FIXED_END"})
        self.assertEqual(len(data["force"]), 3)
        for got, wanted in zip(data["force"], (0, 200, 0)):
            self.assertLessEqual(abs(got - wanted), 0.2, data["force"])
        point = data["reference_point"]
        self.assertEqual(len(point), 3)
        for value in point:
            self.assertIn(type(value), (int, float), point)
        px, _, pz = point
        expected = (-200.0 * (10.0 - pz), 0.0, 80000.0 - 200.0 * px)
        self.assertEqual(len(data["moment"]), 3)
        for got, wanted in zip(data["moment"], expected):
            self.assertLessEqual(abs(got - wanted), 80, (data["moment"], expected))

    def test_o4_a(self):
        self.reaction_without_about("rt")

    def test_o4_b(self):
        self.reaction_without_about("rh")

    # ---- rows N: an answer that is not finite is not passed on (run_command = the stand-in) ----
    def not_finite_row(self, name, arguments):
        """The assertions stand in THIS order, so that a server that passes the answer on gives a
        failed assertion (on the status), never an error of the test."""
        try:
            result = self.send_stand_in(name, arguments)
        except Exception as error:      # noqa: BLE001  (a raise out of the door is a red row)
            self.fail(f"{name}: the call returned no answer: {error!r}")
        self.assertIsNotNone(result)
        answer = result.structuredContent
        self.assertIsInstance(answer, dict, result)
        self.assertEqual(answer.get("status"), "error", answer)
        self.assertIs(answer.get("ok"), False)
        self.assertEqual(answer.get("exit_code"), 0)
        self.assertEqual(answer.get("data"), {})
        self.assertEqual(answer.get("paths"), {})
        self.assertIn("not finite", answer.get("summary"))
        self.assertIs(result.isError, True)
        self.assertEqual(len(result.content), 1)
        self.assertEqual(result.content[0].type, "text")
        try:
            read = strict_json(result.content[0].text)
        except ValueError as error:
            self.fail(f"{name}: the text block is not strict JSON: {error}")
        self.assertEqual(read, answer)
        self.assertEqual(tuple(answer), envelope.KEYS)
        self.assertIn(name, answer["summary"])
        self.assertEqual(answer["stdout_tail"], notfinite.TAIL)
        self.assertEqual(answer["next"], tools.NEXT_NOT_PASSED_ON)
        self.assertIn("not passed on", answer["next"])

    def test_n1(self):
        self.not_finite_row("list_projects", {})

    def test_n2(self):
        self.not_finite_row("list_geometry", {"project": "mbeam"})

    def test_n3(self):
        self.not_finite_row("run_summary", {"project": "mbeam"})

    def test_n4(self):
        """A finite envelope is returned unchanged."""
        result = self.send_stand_in("presolve_check", {"project": "mbeam", "run": "rt"})
        answer = self.whole(result)
        self.assertEqual(answer, notfinite.run_command("presolve-check"))
        self.assertEqual((answer["status"], answer["exit_code"]), ("ok", 0))
        self.assertEqual(answer["data"]["outer"], {"inner": 1.5, "beside": 1.5})
        self.assertEqual(answer["paths"], notfinite.PATHS)
        self.assertEqual(answer["next"], envelope.NEXT["ok"])

    # ---- rows T (the ones both doors run) ----
    def test_t1(self):
        listed = self.listing()
        self.assertEqual([name for name, _, _ in listed], LISTED)
        for name, description, schema in listed[1:]:
            with self.subTest(tool=name):
                self.assertEqual(description, tools.DESCRIPTIONS[name])
                self.assertEqual(schema, SCHEMAS[name])

    def test_t5(self):
        rows = (("list_projects", {}, "ok", False),
                ("list_projects", {"workspace": str(FX.workspace)}, "refused", True),
                ("run_summary", {"project": "mbeam", "run": "r0"}, "error", True))
        for name, arguments, status, is_error in rows:
            with self.subTest(status=status):
                result, _ = self.send(name, arguments, False)
                self.assertIs(result.isError, is_error)
                self.assertEqual(len(result.content), 1)
                whole = json.loads(result.content[0].text)
                self.assertEqual(whole, result.structuredContent)
                self.assertEqual(tuple(whole), envelope.KEYS)
                self.assertEqual(whole["status"], status)
        self.assertEqual(self.server_info()["status"], "ok")

    # ---- rows F: refused, no process ----
    def test_f1_a(self):
        self.refused("list_projects", {"workspace": str(FX.workspace)}, "unknown parameter", "'workspace'")

    def test_f1_b(self):
        self.refused("list_projects", {"timeout_s": 1}, "unknown parameter", "'timeout_s'")

    def test_f3_a(self):
        self.refused("list_geometry", {"project": "../mbeam"}, "'../mbeam'")

    def test_f3_b(self):
        self.refused("list_geometry", {"project": "nosuch"}, "'nosuch'")

    def test_f4_a(self):
        self.refused("find_entity", {"project": "mbeam", "dim": "volume", "criteria": {"size_min": 1}},
                     "'dim'", "must be one of")

    def test_f4_b(self):
        self.refused("find_entity", {"project": "mbeam", "dim": "face", "criteria": {"normal": [[1, 0, 0]]}},
                     "the criteria is nested too deep")

    def test_f5(self):
        self.refused("presolve_check", {"project": "mbeam", "run": "nope"}, "'nope'")

    def test_f6_a(self):
        self.refused("run_summary", {"project": "mbeam", "run": "r1/../h1"}, "'r1'", "is not a run")

    def test_f6_b(self):
        self.refused("run_summary", {"project": "mbeam", "run": "nope"}, "'nope'")

    def test_f6_c(self):
        self.refused("run_summary", {"project": "mbeam", "run": "rt/../rh"}, "'rt/../rh'")

    def test_f7_a(self):
        self.refused("reaction", {"project": "mbeam", "run": "rt", "tag": "--about"}, "'tag'", "tag name")

    def test_f7_b(self):
        self.refused("reaction", {"project": "mbeam", "run": "rt", "tag": "FIXED_END", "about": [0, 10]},
                     "'about'", "three finite numbers")

    def test_f9(self):
        self.refused("list_geometry", {"project": "mbeam", "list_edges": "true"}, "'list_edges'", "true or false")

    def test_f10(self):
        self.refused("reaction", {"project": "mbeam", "run": "rt", "tag": "FIXED_END", "about": "[0,10,10]"},
                     "'about'", "three finite numbers")

    def test_f11(self):
        self.refused("find_entity", {"project": "mbeam", "dim": "face", "criteria": '{"normal":[1,0,0]}'},
                     "'criteria'", "JSON object")

    def test_f12(self):
        self.refused("presolve_check", {"project": "mbeam"}, "'run'", "missing")


class DoorInProcess(_Rows):
    """Door (i): the server object's own call_tool and list_tools; the runner's launch call is
    counted by a spy."""

    @classmethod
    def setUpClass(cls):
        cls.server = build_server()

    def send(self, name, arguments, empty):
        workspace = FX.empty if empty else FX.workspace
        as_sent = json.loads(json.dumps(arguments))      # what the protocol would hand over
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(workspace)}), launch_spy() as launches:
            result = asyncio.run(asyncio.wait_for(self.server.call_tool(name, as_sent), fixture.CALL_LIMIT))
        return result, launches

    def listing(self):
        return [(tool.name, tool.description, tool.inputSchema) for tool in asyncio.run(self.server.list_tools())]

    def server_info(self) -> dict:
        return info_of(asyncio.run(self.server.call_tool("server_info", {})))

    def server_stderr(self) -> str:
        return ""

    def send_stand_in(self, name, arguments):
        as_sent = json.loads(json.dumps(arguments))
        with mock.patch.object(runner, "run_command", notfinite.run_command):
            return asyncio.run(asyncio.wait_for(self.server.call_tool(name, as_sent), fixture.CALL_LIMIT))

    def test_f13_a(self):
        with launch_spy() as launches:
            answer = tools.call("list_projects", ["mbeam"])
        self.assert_refused_envelope(answer, ("arguments", "JSON object", "list"))
        self.assertEqual(launches, [])

    def test_f13_b(self):
        for arguments in ('{"project": "mbeam"}', None, 7, ("mbeam",)):
            with self.subTest(arguments=arguments), launch_spy() as launches:
                answer = tools.call("list_geometry", arguments)
                self.assert_refused_envelope(answer, ("arguments", "JSON object", type(arguments).__name__))
                self.assertEqual(launches, [])


class DoorStdio(_Rows):
    """Door (ii): a real `python -m mcp_server` process and the SDK client, FEA_WORKSPACE = the
    fixture workspace. The launch count cannot be seen here: a refused row asserts the status, the
    null exit code and the manifest."""

    @classmethod
    def setUpClass(cls):
        cls.session = fixture.StdioSession(FX.workspace, FX.scratch / "door_stdio_stderr.txt")
        cls.addClassCleanup(cls.session.close)
        # rows N: a real stdio server in which run_command is the stand-in (the test's own launcher)
        cls.stand_in = fixture.StdioSession(FX.workspace, FX.scratch / "door_stdio_stand_in_stderr.txt",
                                            args=("-c", notfinite.LAUNCHER.format(root=str(ROOT))))
        cls.addClassCleanup(cls.stand_in.close)

    def send_stand_in(self, name, arguments):
        return self.stand_in.call(name, arguments)

    def send(self, name, arguments, empty):
        if not empty:
            return self.session.call(name, arguments), None
        session = fixture.StdioSession(FX.empty, FX.scratch / "door_stdio_empty_stderr.txt")
        try:
            return session.call(name, arguments), None
        finally:
            self.assertNotIn("Traceback", session.close())

    def listing(self):
        return [(tool.name, tool.description, tool.inputSchema) for tool in self.session.list_tools()]

    def server_info(self) -> dict:
        result = self.session.call("server_info", {})
        self.assertFalse(result.isError)
        return info_of(result)

    def server_stderr(self) -> str:
        return self.session.stderr()


del _Rows       # the rows run only through a door


if __name__ == "__main__":
    unittest.main()
