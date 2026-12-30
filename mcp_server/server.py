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

RESOURCES AND ONE PROMPT (GM.6.2.a) go through FastMCP's own resource and prompt doors, which
FeaServer does not override: eleven resources with FIXED addresses (no template: a client sees
every one in the listing) and the prompt run_analysis, registered in FeaServer.__init__ with their
addresses and fixed words alone. No file is read at the start: the manual's text is read from the
shipped OPERATOR_MANUAL_FOR_AI.md by each read (mcp_server.manual), and the material library is the
`data` of the tool list_materials, got by the tool door's own call under the tool door's own
limiter. A read that cannot be answered RAISES: the client gets a protocol error whose text says
why, never an empty or partial text. tests/test_mcp_resources_gm62a.py is the canary on any upgrade.
"""
import functools
import importlib.metadata
import io
import json

import anyio
from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.prompts import Prompt
from mcp.server.fastmcp.resources import FunctionResource
from mcp.server.stdio import stdio_server

from mcp_server import envelope, manual, tools

SERVER_NAME = "fea-pipeline"
# The fixed addresses of the resources: MANUAL_ADDRESS + "preamble", MANUAL_ADDRESS + "1" to "9"
# (one per section of the manual), and MATERIALS_ADDRESS. The prompt's name: PROMPT_NAME.
MANUAL_ADDRESS = "fea://manual/"
MATERIALS_ADDRESS = "fea://materials"
MATERIALS_TOOL = "list_materials"
PROMPT_NAME = "run_analysis"
_READ_NOW = (" Read from the shipped file OPERATOR_MANUAL_FOR_AI.md at the time of the read: an edit of the "
             "file shows in the next read. A read is answered with an error, never with another text, "
             "when the file is absent or this part's heading line is not found in it.")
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


class MaterialsNotRead(ValueError):
    """The read of the material library did not answer status "ok": nothing of its `data` is
    given as a library (an empty or a null one would read as an answer)."""


def _manual_reader(key):
    """A function WITH NO PARAMETER that reads one part of the manual at the time of its call (a
    function with any parameter would be registered as a template address and refused)."""
    def read() -> str:
        return manual.part(key)
    return read


def _run_analysis() -> str:
    return manual.run_analysis_text()


class FeaServer(FastMCP):
    """FastMCP plus the pipeline tools of mcp_server.tools (module docstring).

    The tool table is read and checked ONCE, here: a fault of the table (tools.ToolTableError) or
    a coverage file that cannot be used (coverage.CoverageError) leaves the constructor, so the
    server does not start. The names and schemas listed stay the ones read at the start; each
    call checks the table again (tools.call), so a later edit of the file is answered "refused".
    coverage_file is a seam for tests: it is never filled from a client's value.

    The eleven resources and the prompt are registered here too, by address and fixed words only:
    the manual and the material library are not read before a client asks (fea_register_reading)."""

    def __init__(self, name: str, coverage_file=None):
        super().__init__(name)
        self.fea_coverage_file = coverage_file
        self.fea_tools = tools.tool_table(coverage_file)
        self.fea_limiter = None
        self.fea_register_reading()

    def fea_call_limiter(self) -> anyio.CapacityLimiter:
        """The ONE limiter of the worker-thread calls (made at the first call, inside the loop)."""
        if self.fea_limiter is None:
            self.fea_limiter = anyio.CapacityLimiter(CALLS_AT_A_TIME)
        return self.fea_limiter

    def fea_register_reading(self) -> None:
        """Register the eleven resources and the prompt. Reads no file and starts no process."""
        self.add_resource(FunctionResource.from_function(
            fn=_manual_reader(manual.PREAMBLE), uri=MANUAL_ADDRESS + manual.PREAMBLE,
            name="Operator manual, preamble", title="Operator manual, preamble",
            description="The opening text of the operator manual of the fea pipeline, before its first "
                        "section: what the manual covers and what it does not." + _READ_NOW,
            mime_type="text/markdown"))
        for number, title in manual.SECTIONS:
            self.add_resource(FunctionResource.from_function(
                fn=_manual_reader(number), uri=f"{MANUAL_ADDRESS}{number}",
                name=f"Operator manual, section {number}: {title}",
                title=f"Operator manual, section {number}: {title}",
                description=f"Section {number} of the operator manual of the fea pipeline ({title}), "
                            f"whole, from its heading line to the next section." + _READ_NOW,
                mime_type="text/markdown"))

        async def read_materials() -> str:
            return await self.fea_materials_text()

        self.add_resource(FunctionResource.from_function(
            fn=read_materials, uri=MATERIALS_ADDRESS,
            name="Material library", title="Material library",
            description=f"The material library of the pipeline as JSON text: the `data` of the tool "
                        f"{MATERIALS_TOOL} (the same command, the same answer), read at the time of "
                        f"the read. One pipeline call at a time: this read waits while a tool call is "
                        f"in flight, and a tool call waits for this read. A library that the command "
                        f"does not deliver whole is answered with an error, never with a shorter or "
                        f"an empty list.",
            mime_type="application/json"))
        self.add_prompt(Prompt.from_function(
            _run_analysis, name=PROMPT_NAME, title="Run a whole analysis",
            description="How to run one whole analysis with the tools of this server, step by step ("
                        + ", ".join(manual.ANALYSIS_TOOLS) + "), what each answer must show before "
                        "the next step, and the checklist of what to ask the user and never guess. "
                        "No arguments. The checklist is read from the shipped OPERATOR_MANUAL_FOR_AI.md at "
                        "the time of the request; where it is not found the prompt is an error."))

    async def fea_materials_text(self) -> str:
        """The text of the resource MATERIALS_ADDRESS: the `data` of the tool list_materials as
        strict JSON, ONLY when the answer's status is "ok"; every other status raises
        MaterialsNotRead with the status word and the envelope's summary. The call is the tool
        door's own (tools.call), in a worker thread under the ONE limiter of call_tool: nothing
        of it runs on the protocol loop, and no second pipeline process stands beside a tool call."""
        call = functools.partial(tools.call, MATERIALS_TOOL, {}, coverage_file=self.fea_coverage_file)
        answer = await anyio.to_thread.run_sync(call, limiter=self.fea_call_limiter())
        if answer["status"] != envelope.OK:
            raise MaterialsNotRead(
                f"the material library was not read: the tool {MATERIALS_TOOL} answered status "
                f"{answer['status']!r} (exit code {answer['exit_code']}): {answer['summary']}")
        return json.dumps(answer["data"], allow_nan=False)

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
    """The server object: server_info (a FastMCP tool), the pipeline tools of the coverage
    table, and the eleven resources and the prompt that FeaServer registers. Raises when the
    table cannot be used (FeaServer). coverage_file: tests only."""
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
