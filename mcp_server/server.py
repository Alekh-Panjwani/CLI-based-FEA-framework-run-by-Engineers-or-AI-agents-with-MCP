"""FastMCP server object and the stdio serving loop (mcp==1.30.0 only).

PRIVATE-API NOTE: FastMCP.run("stdio") calls stdio_server() with no streams,
so it cannot use the guard's private descriptors. serve() therefore does what
FastMCP.run_stdio_async does in 1.30.0 (mcp/server/fastmcp/server.py
run_stdio_async), with explicit streams:
    stdio_server(stdin=..., stdout=...)
    mcp._mcp_server.run(read, write, mcp._mcp_server.create_initialization_options())
`_mcp_server` is private; this is safe only because the pin is exact (==1.30.0).
tests/test_mcp_server_gm12c.py T1 is the canary on any upgrade.

THE PIPELINE TOOLS (GM.2.2.b) do not go through FastMCP's own argument model: that model reads a
text as JSON for every parameter not annotated str, converts types and drops an unknown argument
name without a word (mcp/server/fastmcp/utilities/func_metadata.py in 1.30.0). FeaServer overrides
the two PUBLIC methods FastMCP registers as the protocol handlers, list_tools() and
call_tool(name, arguments) (fastmcp/server.py _setup_handlers binds them through `self`, input
validation off; the low-level handler passes `req.params.arguments or {}` on unchanged). For a
tool of mcp_server.tools the whole arguments object goes to tools.call, RAW; every other name
goes to FastMCP (server_info, and any tool added with the decorator). No private attribute of the
SDK is used for this. tests/test_mcp_tools_gm22b.py is the canary on any upgrade.
"""
import functools
import importlib.metadata
import io
import json

import anyio
from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.stdio import stdio_server

from mcp_server import envelope, tools

SERVER_NAME = "fea-pipeline"
# Pipeline calls in flight at a time PER SERVER PROCESS (the limiter is one object of one server;
# every host that starts its own server over stdio has its own: N servers, N calls). 1 on grounds
# of machine safety: each call is a child process that may load Gmsh and a STEP file. A higher
# value is a later decision that needs a measurement of that memory on the largest geometry.
# WHAT THIS LIMIT IS NOT, since GM.4.2.b (plan review C-8; reversible, logged with the leaf): it is
# not "one pipeline process at a time on this machine". start_run starts a SOLVE as a background
# job that is no call in flight: its call ends at once and the job goes on, also after this
# server has ended. So the limit of the machine is now ONE background solve (one per workspace,
# core/run_job.py) PLUS one tool call beside it; that call can be a mesh build of another run,
# beside a solver whose memory budget is a share of the RAM of its own. A foreground `fea run`
# at a terminal beside a job is not refused either. Not measured with a real solver yet.
# A call that is CANCELLED IN FLIGHT keeps its slot: the worker thread is waited for (anyio's
# to_thread.run_sync does not abandon it), so the next call waits until that call's child ends or
# its time limit of the coverage file passes (120 s to 3600 s by the command; mesh_run has 3600 s), with
# no word to the client meanwhile. A call cancelled while it still waits for the slot starts nothing.
CALLS_AT_A_TIME = 1


def tool_result(answer: dict) -> types.CallToolResult:
    """The protocol result of one envelope: ONE text block that holds the WHOLE envelope as JSON
    (a host that shows only `content` loses nothing), the envelope as structured content, and
    isError false for the status "ok" and true for every other status ("error" and "refused" for
    the read-only tools; the writing tool setup_run can give "resource_stop" too). It must be a CallToolResult: the only return form the
    low-level handler passes on unchanged (mcp/server/lowlevel/server.py call_tool in 1.30.0;
    every other form is sent with isError false, and a raise loses the structured content)."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(answer))],
        structuredContent=answer,
        isError=answer["status"] != envelope.OK,
    )


class FeaServer(FastMCP):
    """FastMCP plus the pipeline tools of mcp_server.tools (module docstring).

    The tool table is read and checked ONCE, here: a fault of the table (tools.ToolTableError) or
    a coverage file that cannot be used (coverage.CoverageError) leaves the constructor, so the
    server does not start. The names and schemas listed stay the ones read at the start; each
    call checks the table again (tools.call), so a later edit of the file is answered "refused".
    coverage_file is a seam for tests: it is never filled from a client's value."""

    def __init__(self, name: str, coverage_file=None):
        super().__init__(name)
        self.fea_coverage_file = coverage_file
        self.fea_tools = tools.tool_table(coverage_file)
        self.fea_limiter = None

    def fea_call_limiter(self) -> anyio.CapacityLimiter:
        """The ONE limiter of the worker-thread calls (made at the first call, inside the loop)."""
        if self.fea_limiter is None:
            self.fea_limiter = anyio.CapacityLimiter(CALLS_AT_A_TIME)
        return self.fea_limiter

    async def list_tools(self) -> list:
        """FastMCP's own tools first, then the pipeline tools in the order of tools.TOOL_ORDER.
        A FastMCP tool with the name of a pipeline tool is a fault (never a silent winner)."""
        own = await super().list_tools()
        clash = sorted(tool.name for tool in own if tool.name in self.fea_tools)
        if clash:
            raise tools.ToolTableError(f"tool table: {clash} are registered twice: as FastMCP tools and "
                                       f"as pipeline tools of the coverage file")
        return list(own) + [
            types.Tool(name=entry["name"], description=entry["description"], inputSchema=entry["inputSchema"])
            for entry in self.fea_tools.values()
        ]

    async def call_tool(self, name: str, arguments):
        """A pipeline tool: the arguments go to tools.call as the client sent them, in a worker
        thread (the call blocks until the command ends), one call at a time per server process; a
        call that is cancelled in flight still waits for its command and keeps its slot until the
        command ends or its time limit passes (CALLS_AT_A_TIME). Every other name: FastMCP's own
        call."""
        if name not in self.fea_tools:
            return await super().call_tool(name, arguments)
        if any(tool.name == name for tool in await super().list_tools()):
            return tool_result(envelope.refused(
                f"tool table: {name!r} is registered twice: as a FastMCP tool and as a pipeline tool "
                f"of the coverage file", tools.ToolTableError.__name__))
        call = functools.partial(tools.call, name, arguments, coverage_file=self.fea_coverage_file)
        answer = await anyio.to_thread.run_sync(call, limiter=self.fea_call_limiter())
        return tool_result(answer)


def build_server(coverage_file=None) -> FeaServer:
    """The server object: server_info (a FastMCP tool) and the pipeline tools of the coverage
    table. Raises when the table cannot be used (FeaServer). coverage_file: tests only."""
    mcp = FeaServer(SERVER_NAME, coverage_file=coverage_file)

    @mcp.tool()
    def server_info() -> dict:
        """Report server identity and transport. Read-only; calls no pipeline code."""
        return {
            "status": "ok",
            "server": SERVER_NAME,
            "mcp_sdk_version": importlib.metadata.version("mcp"),
            "transport": "stdio",
        }

    return mcp


async def serve(mcp: FastMCP, streams) -> None:
    """Serve `mcp` on the guard's protocol streams until stdin reaches EOF."""
    stdin = anyio.wrap_file(io.TextIOWrapper(streams.stdin, encoding="utf-8", errors="replace"))
    stdout = anyio.wrap_file(io.TextIOWrapper(streams.stdout, encoding="utf-8"))
    async with stdio_server(stdin=stdin, stdout=stdout) as (read_stream, write_stream):
        await mcp._mcp_server.run(
            read_stream, write_stream, mcp._mcp_server.create_initialization_options()
        )
