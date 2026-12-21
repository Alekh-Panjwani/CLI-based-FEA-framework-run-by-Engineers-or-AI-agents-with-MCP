"""MCP server for the fea pipeline (second door next to the menu).

Importing this package prints nothing, installs nothing and imports neither
the mcp SDK nor the pipeline. Start it with `python -m mcp_server` from the
fea_pipeline folder (stdio transport only).
"""
from mcp_server.guard import install_stdout_guard, ProtocolStreams

__all__ = ["install_stdout_guard", "ProtocolStreams"]
