"""GM.1.2.c: MCP server skeleton (mcp==1.30.0, stdio, one tool `server_info`).

T1 client round trip, T2 stdout hygiene per noise path, T3 clean exit on stdin EOF.
mcp is a pinned requirement: a missing SDK makes these tests fail, never skip.

MCP_SERVER_TEST_ROOT (env) is read ONLY by this test module (never by mcp_server/):
it selects the folder used as cwd/import root for the launched processes, so a
scratch copy of fea_pipeline (mutant) can be tested.
"""
import shutil
import asyncio
import json
import os
import queue
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest

import mcp  # noqa: F401  (fails loudly when the pinned SDK is missing)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MCP_SERVER_TEST_ROOT") or os.path.dirname(HERE)
LIMIT = 20.0

LAUNCHER = textwrap.dedent('''
    import os, subprocess, sys
    sys.path.insert(0, {root!r})
    from mcp_server.guard import install_stdout_guard
    streams = install_stdout_guard()
    print("MARK_STARTUP")
    import anyio
    from mcp_server.server import build_server, serve
    mcp = build_server()

    @mcp.tool()
    def noisy() -> dict:
        """Test-only tool: writes to stdout by four paths."""
        print("MARK_PRINT")
        sys.stdout.write("MARK_SYSWRITE\\n"); sys.stdout.flush()
        os.write(1, b"MARK_OSWRITE\\n")
        p = subprocess.run([sys.executable, "-c", "print('MARK_CHILD')"])
        return {{"status": "ok", "child_rc": p.returncode}}

    anyio.run(serve, mcp, streams)
''')

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {},
    "clientInfo": {"name": "gm12c-test", "version": "0"}}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


class _Server:
    """Raw JSON-RPC driver around a server subprocess (all waits bounded)."""

    def __init__(self, args, cwd=None):
        self.proc = subprocess.Popen(
            args, cwd=cwd or ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        self.out_lines, self.err_lines = [], []
        self._q = queue.Queue()
        self._t = [threading.Thread(target=self._pump, args=(self.proc.stdout, self.out_lines, True), daemon=True),
                   threading.Thread(target=self._pump, args=(self.proc.stderr, self.err_lines, False), daemon=True)]
        for t in self._t:
            t.start()

    def _pump(self, f, store, is_out):
        for raw in f:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            store.append(line)
            if is_out:
                self._q.put(line)

    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()

    def recv(self):
        """Next stdout line that is JSON. Non-JSON lines are skipped here (they stay in
        out_lines; the tests assert on them per marker). AssertionError on timeout."""
        while True:
            try:
                line = self._q.get(timeout=LIMIT)
            except queue.Empty:
                raise AssertionError("no response within %.0f s; stdout=%r stderr=%r"
                                     % (LIMIT, self.out_lines, self.err_lines))
            try:
                return json.loads(line)
            except ValueError:
                continue

    def handshake(self):
        self.send(INIT)
        r = self.recv()
        assert r.get("id") == 1 and "result" in r, r
        self.send(INITIALIZED)

    def finish(self):
        """Close stdin, wait up to 10 s (kill on expiry = FAIL); return rc."""
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            rc = self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise AssertionError("server did not exit within 10 s of stdin EOF (killed)")
        self._close()
        return rc

    def _close(self):
        for t in self._t:
            t.join(timeout=5)
        for f in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
            try:
                f.close()
            except OSError:
                pass

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._close()


def _nonjsonrpc(lines):
    """Stdout lines that do not decode as a JSON-RPC 2.0 object (safe decode, no raise)."""
    bad = []
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            bad.append(line)
            continue
        if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":
            bad.append(line)
    return bad


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class T1ClientRoundTrip(unittest.TestCase):
    def test_list_and_call_server_info(self):
        async def run():
            params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server"], cwd=ROOT)
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    tools = [t.name for t in (await s.list_tools()).tools]
                    res = await s.call_tool("server_info", {})
                    return tools, res
        tools, res = asyncio.run(asyncio.wait_for(run(), LIMIT * 2))
        self.assertIn("server_info", tools)
        self.assertEqual(tools, ["server_info", "list_projects", "list_geometry", "find_entity", "presolve_check",
                                 "run_summary", "reaction", "project_status",
                                 "list_materials", "new_project",
                                 "setup_run", "mesh_run",
                                 "render_report", "start_run", "run_status", "stop_run",
                                 "copy_run", "rename_run", "rename_project",
                                 "edit_run", "untag", "start_convergence_study",
                                 "render_picture", "start_determinism_check"])  # server_info and the twenty-three tools of the pipeline
        self.assertFalse(res.isError)
        info = json.loads(res.content[0].text)
        self.assertEqual(info["status"], "ok")
        self.assertEqual(info["transport"], "stdio")
        self.assertEqual(info["mcp_sdk_version"], "1.30.0")


class T2StdoutHygiene(unittest.TestCase):
    MARKERS = ["MARK_STARTUP", "MARK_PRINT", "MARK_SYSWRITE", "MARK_OSWRITE", "MARK_CHILD"]

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = os.path.join(cls._tmp.name, "noisy_launcher.py")
        with open(path, "w") as f:
            f.write(LAUNCHER.format(root=ROOT))
        srv = _Server([sys.executable, path])
        cls.pid = srv.proc.pid
        try:
            srv.handshake()
            srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            cls.listing = srv.recv()
            srv.send({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                      "params": {"name": "noisy", "arguments": {}}})
            cls.call = srv.recv()
            cls.rc = srv.finish()
        finally:
            srv.kill()
        cls.out, cls.err = srv.out_lines, srv.err_lines

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_responses_arrive(self):
        names = [t["name"] for t in self.listing["result"]["tools"]]
        self.assertEqual(sorted(names), sorted(["noisy", "server_info", "list_projects", "list_geometry",
                                                "find_entity", "presolve_check", "run_summary", "reaction",
                                                "project_status", "list_materials", "new_project",
                                                "setup_run", "mesh_run", "render_report",
                                                "start_run", "run_status", "stop_run",
                                                "copy_run", "rename_run", "rename_project", "edit_run", "untag",
                                                "start_convergence_study", "render_picture", "start_determinism_check"]))
        self.assertFalse(self.call["result"].get("isError"), self.call)
        self.assertEqual(json.loads(self.call["result"]["content"][0]["text"])["child_rc"], 0)

    def test_stdout_is_only_jsonrpc(self):
        self.assertEqual(_nonjsonrpc(self.out), [])

    def test_each_marker_on_stderr_not_stdout(self):
        for m in self.MARKERS:
            with self.subTest(marker=m):
                self.assertFalse(any(m in l for l in self.out), "%s leaked to stdout" % m)
                self.assertTrue(any(m in l for l in self.err), "%s not found on stderr" % m)

    def test_exit_clean_and_no_orphan(self):
        self.assertEqual(self.rc, 0)
        self.assertFalse(_alive(self.pid))

    def test_import_prints_nothing_and_loads_no_pipeline(self):
        code = ("import sys, mcp_server; "
                "bad=[m for m in ('cli','run','mcp') if m in sys.modules]; "
                "print('BAD', bad) if bad else None")
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=LIMIT)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "")
        self.assertEqual(p.stderr, "")


class T3CleanExit(unittest.TestCase):
    def test_exit_zero_on_stdin_eof(self):
        srv = _Server([sys.executable, "-m", "mcp_server"])
        try:
            srv.handshake()
            rc = srv.finish()
        finally:
            srv.kill()
        self.assertEqual(rc, 0, srv.err_lines)
        self.assertFalse(_alive(srv.proc.pid))
        self.assertEqual(_nonjsonrpc(srv.out_lines), [])


NOISE = textwrap.dedent('''

    # --- P8 test noise (import time, scratch copy only) ---
    import os as _os, subprocess as _sp, sys as _sys
    print("P8_PRINT")
    _os.write(1, b"P8_OSWRITE\\n")
    _sp.run([_sys.executable, "-c", "print('P8_CHILD')"])
''')


class P8ShippedMain(unittest.TestCase):
    """POST-HOC P8: the real `python -m mcp_server` (shipped __main__) on a scratch copy of the
    package whose server module is noisy at import time. Guard must be installed before that import."""
    MARKERS = ["P8_PRINT", "P8_OSWRITE", "P8_CHILD"]

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        shutil.copytree(os.path.join(ROOT, "mcp_server"), os.path.join(cls._tmp.name, "mcp_server"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(cls._tmp.name, "mcp_server", "server.py"), "a") as f:
            f.write(NOISE)
        srv = _Server([sys.executable, "-m", "mcp_server"], cwd=cls._tmp.name)
        try:
            srv.handshake()
            srv.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            cls.listing = srv.recv()
            cls.rc = srv.finish()
        finally:
            srv.kill()
        cls.out, cls.err = srv.out_lines, srv.err_lines

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_each_marker_on_stderr_not_stdout(self):
        for m in self.MARKERS:
            with self.subTest(marker=m):
                self.assertFalse(any(m in l for l in self.out), "%s leaked to stdout: %r" % (m, self.out))
                self.assertTrue(any(m in l for l in self.err), "%s not found on stderr: %r" % (m, self.err))

    def test_stdout_only_jsonrpc_and_clean_exit(self):
        self.assertEqual(_nonjsonrpc(self.out), [])
        self.assertEqual([t["name"] for t in self.listing["result"]["tools"]],
                         ["server_info", "list_projects", "list_geometry", "find_entity", "presolve_check",
                          "run_summary", "reaction", "project_status", "list_materials", "new_project",
                          "setup_run", "mesh_run", "render_report", "start_run", "run_status", "stop_run",
                          "copy_run", "rename_run", "rename_project", "edit_run", "untag",
                                                "start_convergence_study", "render_picture", "start_determinism_check"])
        self.assertEqual(self.rc, 0)


if __name__ == "__main__":
    unittest.main()
