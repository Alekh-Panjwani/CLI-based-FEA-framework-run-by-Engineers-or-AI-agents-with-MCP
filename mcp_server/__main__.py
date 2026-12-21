"""Entry point: `cd fea_pipeline && .venv/bin/python -m mcp_server` (stdio only)."""
from mcp_server.guard import install_stdout_guard


def main() -> int:
    streams = install_stdout_guard()   # FIRST action: before the SDK is imported
    import anyio
    from mcp_server.server import build_server, serve
    anyio.run(serve, build_server(), streams)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
