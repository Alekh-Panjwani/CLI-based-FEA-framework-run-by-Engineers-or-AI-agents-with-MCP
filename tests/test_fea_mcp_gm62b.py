"""Leaf GM.6.2.b: `fea mcp` (the MCP server through the launcher, from any folder) and
`fea mcp --print-config` (the block a client program needs).

Every case is a REAL child process, started through the shipped `fea` launcher from an EMPTY folder;
the protocol is spoken by hand (JSON lines on the child's standard input and output, no SDK client),
so the first byte the child writes is seen as it is. No solver and no mesher is started: the server
is asked for initialize and tools/list only.

    T1  `fea mcp`, TERM=xterm-256color and TERM absent: the first byte on standard output is `{`,
        every line is JSON, the answers to initialize and tools/list equal those of
        `python -m mcp_server` from the pipeline folder, exit code 0 when the input is closed.
    T2  `fea mcp --print-config`: standard output is ONE JSON document of the fixed shape, one line
        on standard error; a process started from the printed command, args and env in an empty
        folder (TERM set and absent) lists the same tools.
    T3  an unknown option (and a further word, the option twice, --help): exit 2, 0 bytes on
        standard output, the word on standard error.
    T4  a relative FEA_WORKSPACE: exit 1, 0 bytes on standard output, one line on standard error.
    T5  the manual's row `mcp` holds the USAGE synopsis word for word; coverage.json lists the word.
    G   one child `fea mesh` with no further word equals the case `no_project_word` of
        tests/golden_gm12e_human.json byte for byte (the USAGE text; nothing is meshed).

Run with:
    python -m unittest tests.test_fea_mcp_gm62b -v
"""

import contextlib
import io
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "fea"
LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose): seconds one answer or one end may take
TERMS = ("xterm-256color", None)      # None: TERM absent from the child's environment
SYNOPSIS = "fea mcp [--print-config]"

INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                         "clientInfo": {"name": "test_fea_mcp_gm62b", "version": "0"}}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
TOOLS_LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def _strict(text: str):
    """The text as ONE strict JSON document (NaN and Infinity are refused)."""
    def refuse(word):
        raise ValueError(f"not strict JSON: {word}")
    return json.loads(text, parse_constant=refuse)


def child_env(workspace=None, term=None, **more) -> dict:
    """The environment of a child: this process's, without TERM, FEA_WORKSPACE and CCX_PATH unless
    they are given here."""
    env = {key: value for key, value in os.environ.items() if key not in ("TERM", "FEA_WORKSPACE", "CCX_PATH")}
    env.update(FEA_NO_GUI="1", PYTHONDONTWRITEBYTECODE="1")
    if term is not None:
        env["TERM"] = term
    if workspace is not None:
        env["FEA_WORKSPACE"] = str(workspace)
    env.update(more)
    return env


def serve(command: list, cwd: Path, env: dict) -> dict:
    """One server process: initialize, the initialized note, tools/list, then its input is closed.
    Returns every byte of its standard output, the two answers, its standard error and exit code."""
    process = subprocess.Popen([str(word) for word in command], cwd=str(cwd), env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines, raw, errors = queue.Queue(), [], []

    def read_out():
        for line in process.stdout:
            raw.append(line)
            lines.put(line)
        lines.put(None)

    def read_err():
        errors.append(process.stderr.read())

    readers = [threading.Thread(target=read_out, daemon=True), threading.Thread(target=read_err, daemon=True)]
    for reader in readers:
        reader.start()

    def tell(message):
        process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
        process.stdin.flush()

    def answer(what):
        try:
            line = lines.get(timeout=LIMIT)
        except queue.Empty:
            raise AssertionError(f"{command}: no answer to {what} within {LIMIT:.0f} s") from None
        if line is None:
            raise AssertionError(f"{command}: standard output ended before the answer to {what}; "
                                 f"exit {process.wait(LIMIT)}; stderr: {errors}")
        return line

    try:
        tell(INITIALIZE)
        first = answer("initialize")
        tell(INITIALIZED)
        tell(TOOLS_LIST)
        second = answer("tools/list")
        process.stdin.close()
        code = process.wait(LIMIT)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(LIMIT)
        for reader in readers:
            reader.join(LIMIT)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
    return {"stdout": b"".join(raw), "first": first, "second": second, "code": code,
            "stderr": (errors[0] if errors else b"").decode("utf-8", "replace")}


def once(command: list, cwd: Path, env: dict):
    """A command that must END by itself: its input is the null device."""
    return subprocess.run([str(word) for word in command], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=LIMIT)


class _Folders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name).resolve()
        cls.empty = base / "an empty folder"            # a blank in the path, as the owner's folders have
        cls.other = base / "another"
        cls.workspace = base / "ws"
        for folder in (cls.empty, cls.other, cls.workspace / "projects"):
            folder.mkdir(parents=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def assert_empty(self, folder: Path):
        self.assertEqual(sorted(p.name for p in folder.iterdir()), [], f"{folder} is no longer empty")


@unittest.skipIf(sys.platform == "win32", "the launcher fea.bat is not tested (W-081)")
class ServerThroughTheLauncher(_Folders):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # The reference: the module door, from the pipeline folder.
        cls.reference = serve([sys.executable, "-m", "mcp_server"], ROOT, child_env(cls.workspace))

    def assert_same_server(self, got: dict):
        self.assertEqual(got["stdout"][:1], b"{", f"first bytes on standard output: {got['stdout'][:40]!r}")
        for line in got["stdout"].splitlines():
            self.assertIsInstance(_strict(line.decode("utf-8")), dict)
        self.assertEqual(got["stdout"], got["first"] + got["second"], "more than the two answers on standard output")
        self.assertEqual(_strict(got["first"].decode("utf-8")), _strict(self.reference["first"].decode("utf-8")))
        self.assertEqual(_strict(got["second"].decode("utf-8")), _strict(self.reference["second"].decode("utf-8")))
        self.assertEqual(got["code"], 0, got["stderr"])

    def test_reference_is_a_server_with_tools(self):
        self.assertEqual(self.reference["code"], 0, self.reference["stderr"])
        first = _strict(self.reference["first"].decode("utf-8"))
        self.assertEqual(first["id"], 1)
        self.assertIn("serverInfo", first["result"])
        tools = _strict(self.reference["second"].decode("utf-8"))["result"]["tools"]
        self.assertEqual(len(tools), 24)     # 23 before GM.20.2.c (start_determinism_check); 22 before GM.20.2.c1 (render_picture); 21 before GM.20.2.b3 (start_convergence_study)

    def test_t1_fea_mcp_from_an_empty_folder(self):
        for term in TERMS:
            with self.subTest(TERM=term):
                got = serve([LAUNCHER, "mcp"], self.empty, child_env(self.workspace, term))
                self.assert_same_server(got)
        self.assert_empty(self.empty)

    def test_t1_the_command_word_in_capitals(self):
        """cli.main reads the command word in lower case: `fea MCP` is the same door."""
        self.assert_same_server(serve([LAUNCHER, "MCP"], self.empty, child_env(self.workspace, TERMS[0])))

    def test_t2_print_config_is_one_json_document(self):
        done = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env(self.workspace, TERMS[0]))
        self.assertEqual(done.returncode, 0, done.stderr)
        block = _strict(done.stdout.decode("utf-8"))
        self.assertEqual(block, {"mcpServers": {"fea": {"command": str(LAUNCHER), "args": ["mcp"],
                                                        "env": {"FEA_WORKSPACE": str(self.workspace)}}}})
        self.assertTrue(Path(block["mcpServers"]["fea"]["command"]).is_absolute())
        errors = done.stderr.decode("utf-8").splitlines()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("client program", errors[0])
        self.assertNotIn("claude", done.stderr.decode("utf-8").lower())      # no command of any client program
        self.assert_empty(self.empty)

    def test_t2_ccx_path_only_when_it_is_set(self):
        solver = str(self.other / "ccx_of_the_test")
        with_it = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env(self.workspace, CCX_PATH=solver))
        self.assertEqual(with_it.returncode, 0, with_it.stderr)
        env = _strict(with_it.stdout.decode("utf-8"))["mcpServers"]["fea"]["env"]
        self.assertEqual(env, {"FEA_WORKSPACE": str(self.workspace), "CCX_PATH": solver})
        self.assertEqual(len(with_it.stderr.decode("utf-8").splitlines()), 1)
        empty = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env(self.workspace, CCX_PATH=""))
        self.assertEqual(sorted(_strict(empty.stdout.decode("utf-8"))["mcpServers"]["fea"]["env"]), ["FEA_WORKSPACE"])
        relative = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env(self.workspace, CCX_PATH="ccx"))
        self.assertEqual(relative.returncode, 0)
        self.assertEqual(_strict(relative.stdout.decode("utf-8"))["mcpServers"]["fea"]["env"]["CCX_PATH"], "ccx")
        said = relative.stderr.decode("utf-8").splitlines()
        self.assertEqual(len(said), 1, said)
        self.assertIn("no absolute path", said[0])

    def test_t2_default_workspace_when_the_variable_is_unset(self):
        from core import workspace
        done = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env())
        self.assertEqual(done.returncode, 0, done.stderr)
        env = _strict(done.stdout.decode("utf-8"))["mcpServers"]["fea"]["env"]
        self.assertEqual(env, {"FEA_WORKSPACE": str(workspace.DEFAULT_WORKSPACE)})
        self.assertTrue(Path(env["FEA_WORKSPACE"]).is_absolute())

    def test_t2_a_process_started_from_the_printed_block_lists_the_same_tools(self):
        done = once([LAUNCHER, "mcp", "--print-config"], self.empty, child_env(self.workspace))
        entry = _strict(done.stdout.decode("utf-8"))["mcpServers"]["fea"]
        self.assertEqual(sorted(entry), ["args", "command", "env"])
        for term in TERMS:
            with self.subTest(TERM=term):
                env = child_env(term=term)          # holds neither FEA_WORKSPACE nor CCX_PATH
                env.update(entry["env"])
                got = serve([entry["command"], *entry["args"]], self.other, env)
                self.assert_same_server(got)
        self.assert_empty(self.other)

    def test_t3_anything_else_after_mcp_is_a_usage_error(self):
        for words, named in ((["--frobnicate"], "--frobnicate"), (["anyword"], "anyword"),
                             (["--print-config", "--print-config"], "--print-config"),
                             (["--print-config", "extra"], "extra"), (["--help"], "--help"),
                             (["--print-config=1"], "--print-config=1"), (["--PRINT-CONFIG"], "--PRINT-CONFIG")):
            with self.subTest(words=words):
                done = once([LAUNCHER, "mcp", *words], self.empty, child_env(self.workspace, TERMS[0]))
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertEqual(done.stdout, b"")
                said = done.stderr.decode("utf-8")
                self.assertIn(named, said)
                self.assertIn(SYNOPSIS, said)
                self.assertEqual(len(said.splitlines()), 1, said)

    def test_t4_a_relative_workspace_starts_nothing(self):
        for words in ([], ["--print-config"]):
            with self.subTest(words=words):
                done = once([LAUNCHER, "mcp", *words], self.empty, child_env("relative/ws", TERMS[0]))
                self.assertEqual(done.returncode, 1, done.stderr)
                self.assertEqual(done.stdout, b"")
                said = done.stderr.decode("utf-8").splitlines()
                self.assertEqual(len(said), 1, said)
                self.assertIn("FEA_WORKSPACE must be an absolute path", said[0])
        self.assert_empty(self.empty)


class TheBlockInProcess(unittest.TestCase):
    """cli.mcp_client_config and the `--print-config` path of cli.mcp_command, called in this process.
    The serving path (no word after `mcp`) is NEVER called here: its guard diverts the standard
    streams of the whole process and cannot be undone."""

    def test_one_function_gives_what_the_command_prints(self):
        import cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.mcp_command(["--print-config"])
        self.assertEqual(code, 0)
        self.assertEqual(_strict(out.getvalue()), cli.mcp_client_config())
        self.assertEqual(len(err.getvalue().splitlines()), 1)

    def test_an_absent_launcher_is_refused_and_nothing_is_printed(self):
        import cli
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cli, "PROJECT_ROOT", Path(tmp)):
            with self.assertRaises(cli.McpConfigError) as caught:
                cli.mcp_client_config()
            self.assertIn(str(Path(tmp) / "fea"), str(caught.exception))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.mcp_command(["--print-config"])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(err.getvalue().splitlines()), 1)
        self.assertIn("absent", err.getvalue())

    def test_a_usage_error_through_main_prints_nothing_on_stdout(self):
        import cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["mcp", "--nope"])
        self.assertEqual((code, out.getvalue()), (2, ""))
        self.assertIn("--nope", err.getvalue())


class ManualAndCoverage(unittest.TestCase):
    def test_t5_the_manual_row_holds_the_usage_synopsis(self):
        from tests import test_operator_manual_g312a as manual_guard
        self.assertIn(SYNOPSIS, manual_guard.usage_entries(manual_guard.usage_text()))
        rows = [row for row in manual_guard.command_rows() if manual_guard._norm(row["command"]) == "mcp"]
        self.assertEqual(len(rows), 1, "exactly one row `mcp` in section 2")
        self.assertEqual(manual_guard._norm(rows[0]["synopsis"]), SYNOPSIS)
        self.assertIn("mcp", manual_guard.dispatched_words())
        manual = (ROOT / "OPERATOR_MANUAL_FOR_AI.md").read_text(encoding="utf-8")
        self.assertNotIn("[[BUILDER", manual)

    def test_t5_coverage_lists_the_word_without_a_tool(self):
        document = json.loads((ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(document["manifest_commands"]["excluded"]["mcp"], "It can start the MCP server.")
        self.assertNotIn("mcp", document["runner"]["commands"])
        self.assertEqual(document["manifest_hand_options"]["pairs"]["cli.py"]["mcp_command"],
                         {"--print-config": {"parsed": ["mcp"]}})


class UsageGoldenOfTheMeshDoor(unittest.TestCase):
    def test_g_fea_mesh_without_a_project_word_equals_the_golden(self):
        """`fea mesh` with no further word prints "Which project?" and cli.USAGE and meshes nothing:
        the case `no_project_word` of tests/golden_gm12e_human.json, byte for byte."""
        from tests import _gm12e_cases as cases
        saved = json.loads(cases.GOLDEN_FILE.read_text(encoding="utf-8"))["cases"]["no_project_word"]
        with tempfile.TemporaryDirectory() as tmp:
            workspace = cases.new_workspace(tmp)
            done = cases.start(workspace, cases.FEA, ["mesh"])
            self.assertEqual(sorted(p.name for p in (workspace / "projects").iterdir()), [])
            self.assertEqual(done.returncode, 1)
            self.assertEqual(saved["code"], 1)
            self.assertEqual(cases.normalised(done.stdout, workspace / "projects"), saved["stdout"])
            self.assertEqual(cases.normalised(done.stderr, workspace / "projects"), saved["stderr"])
            self.assertEqual(saved["stdout_sha256"], cases.digest(saved["stdout"]))


if __name__ == "__main__":
    unittest.main()
