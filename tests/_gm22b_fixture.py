"""Shared fixture of leaf GM.2.2.b (tests/test_mcp_tools_gm22b.py): fixture W, the manifest walk
and the stdio session.

Fixture W is built ONCE per test module from REAL child processes of the direct commands (no mock):
a workspace with the project `mbeam` (the beam 400 x 20 x 20 mm; tags FIXED_END at x = 0 and
LOAD_FACE at x = 400) and the project `zeta`, plus a second, EMPTY workspace. Every run: material
ss304, FIXED_END dof [1, 2, 3], ONE force (0, -200, 0) N on LOAD_FACE, linear static.
    rt    tet 10 mm, meshed and solved        rh    hex 10 mm, meshed and solved
    rm    tet 10 mm, meshed, never solved     r0    configured, never meshed
    rbad  a configuration without MATERIAL    zeta/z1  configured, never meshed
A mesh or a solve that does not answer status "ok" fails the fixture loudly (no skip).
"""

import asyncio
import hashlib
import json
import os
import re
import sys
import threading
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tests import _gm12d_cases
from tests import _project_builder as beam

ROOT = Path(__file__).resolve().parent.parent
LOAD = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}]
RUNS = ("rt", "rh", "rm", "r0", "rbad")
# PROVISIONAL (no measured basis; generous on purpose): seconds a test waits before it gives up.
CALL_LIMIT = 300.0       # one protocol call
START_LIMIT = 60.0       # the start of a server process, and its end


class FixtureError(AssertionError):
    """Fixture W could not be built as written (a mesher or solver that did not deliver)."""


def direct(workspace: Path, words: list) -> tuple:
    """(exit code, body) of the direct `fea <words>` command: a real process, no runner."""
    done = _gm12d_cases.start(workspace, _gm12d_cases.FEA, words, timeout=1800)
    try:
        body = json.loads(done.stdout.decode("utf-8"))
    except ValueError:
        raise FixtureError(f"fea {' '.join(words)}: stdout is not one JSON object (exit {done.returncode}):\n"
                           f"{done.stdout.decode('utf-8', 'replace')[-1500:]}\n"
                           f"{done.stderr.decode('utf-8', 'replace')[-1500:]}") from None
    return done.returncode, body


def _must_be_ok(workspace: Path, words: list) -> dict:
    code, body = direct(workspace, words)
    if code != 0 or body.get("status") != "ok":
        raise FixtureError(f"fea {' '.join(words)}: exit {code}, status {body.get('status')!r}: "
                           f"{json.dumps(body)[:1500]}")
    return body


def build(tmp, solve: bool = True) -> dict:
    """Fixture W inside the folder tmp. Returns {"workspace", "projects", "mbeam", "empty"}.
    solve=False leaves every run configured only (no mesh, no solve): enough for the rows that
    are refused before any process."""
    from tagging.setup_run import render_config
    workspace = _gm12d_cases.new_workspace(tmp)
    projects = workspace / "projects"
    mbeam = beam.make_project(projects, "mbeam")
    for run in ("rt", "rh", "rm", "r0"):
        beam.write_run(mbeam, run, loads=LOAD)
    text = render_config(material="ss304", constraints=beam.FIXED, loads=LOAD, project="mbeam", run_name="rbad")
    without_material = re.sub(r"(?m)^MATERIAL = .*\n", "", text)
    if without_material == text or "MATERIAL =" in without_material:
        raise FixtureError("the rendered run configuration has no single MATERIAL line to take out")
    beam.write_run_text(mbeam, "rbad", without_material)
    zeta = beam.make_project(projects, "zeta")
    beam.write_run(zeta, "z1", loads=LOAD)
    if solve:
        _must_be_ok(workspace, ["mesh", "mbeam", "rt", "--size", "10", "--json"])
        _must_be_ok(workspace, ["run", "mbeam", "rt", "--json"])
        _must_be_ok(workspace, ["mesh", "mbeam", "rh", "--hex", "--size", "10", "--json"])
        _must_be_ok(workspace, ["run", "mbeam", "rh", "--json"])
        _must_be_ok(workspace, ["mesh", "mbeam", "rm", "--size", "10", "--json"])
    empty = _gm12d_cases.new_workspace(Path(tmp) / "empty")
    return {"workspace": workspace, "projects": projects, "mbeam": mbeam, "empty": empty}


def manifest(projects: Path) -> dict:
    """The walk of a folder (the rows hand over the WHOLE workspace folder, not only its projects
    folder): every entry (hidden files and __pycache__ included) with its relative path, size,
    sha256 and mtime_ns (a folder: its mtime_ns; a link: its target)."""
    entries = {}
    for folder, dirs, files in os.walk(projects):
        for name in dirs + files:
            path = Path(folder) / name
            info = path.lstat()
            key = str(path.relative_to(projects))
            if path.is_symlink():
                entries[key] = ("link", os.readlink(path), info.st_mtime_ns)
            elif path.is_dir():
                entries[key] = ("dir", info.st_mtime_ns)
            else:
                entries[key] = ("file", info.st_size, hashlib.sha256(path.read_bytes()).hexdigest(),
                                info.st_mtime_ns)
    return entries


class StdioSession:
    """One real `python -m mcp_server` process (or `python <args>`: a launcher of the test's own)
    and one SDK client session, kept open by a thread that owns its event loop; call() and
    list_tools() are plain blocking calls. The server's stderr is appended to the file errlog_path
    (the caller's scratch folder)."""

    def __init__(self, workspace: Path, errlog_path: Path, cwd: Path = ROOT, args=("-m", "mcp_server")):
        self.workspace, self.cwd = Path(workspace), Path(cwd)
        self.args = list(args)
        self.errlog_path = Path(errlog_path)
        self.errlog = open(self.errlog_path, "a", encoding="utf-8")
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        self.failure = None
        self.session = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        if not self.ready.wait(START_LIMIT):
            raise AssertionError(f"the server did not answer initialize within {START_LIMIT:.0f} s:\n{self.stderr()}")
        if self.failure is not None:
            raise AssertionError(f"the stdio session could not be opened: {self.failure!r}\n{self.stderr()}")

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._hold())

    async def _hold(self):
        self.stop = asyncio.Event()
        env = dict(os.environ, FEA_WORKSPACE=str(self.workspace), FEA_NO_GUI="1")
        params = StdioServerParameters(command=sys.executable, args=self.args, cwd=str(self.cwd), env=env)
        try:
            async with stdio_client(params, errlog=self.errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self.session = session
                    self.ready.set()
                    await self.stop.wait()
        except BaseException as error:      # noqa: BLE001  (reported by the constructor or by close)
            self.failure = error
            self.ready.set()

    def _wait(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(CALL_LIMIT)

    def call(self, name: str, arguments: dict):
        """The protocol result (CallToolResult) of one tools/call."""
        return self._wait(self.session.call_tool(name, arguments))

    def list_tools(self) -> list:
        return self._wait(self.session.list_tools()).tools

    def stderr(self) -> str:
        """Everything the server process wrote to its stderr so far."""
        return self.errlog_path.read_text(encoding="utf-8", errors="replace")

    def close(self) -> str:
        """End the session and the server process; returns the server's whole stderr text."""
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.stop.set)
        self.thread.join(START_LIMIT)
        self.errlog.close()
        if not self.loop.is_running():
            self.loop.close()
        return self.stderr()
