"""FastMCP server object and the stdio serving loop (mcp==1.30.0 only).

PRIVATE-API NOTE: FastMCP.run("stdio") calls stdio_server() with no streams,
so it cannot use the guard's private descriptors. serve() therefore does what
FastMCP.run_stdio_async does in 1.30.0 (mcp/server/fastmcp/server.py
run_stdio_async), with explicit streams:
    stdio_server(stdin=..., stdout=...)
    mcp._mcp_server.run(read, write, mcp._mcp_server.create_initialization_options())
`_mcp_server` is private; this is safe only because the pin is exact (==1.30.0).
tests/test_mcp_server_gm12c.py T1 is the canary on any upgrade.
"""
import importlib.metadata
import io

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.stdio import stdio_server

SERVER_NAME = "fea-pipeline"


def build_server() -> FastMCP:
    mcp = FastMCP(SERVER_NAME)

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
