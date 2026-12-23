"""Rows N1-N4 of leaf GM.2.2.b (tests/test_mcp_tools_gm22b.py): a stand-in for
mcp_server.runner.run_command whose envelope is "ok" with exit code 0 and holds, two levels deep in
data, a value that is not finite.

    command `list`            NaN          (row N1, tool list_projects)
    command `tag`             +Infinity    (row N2, tool list_geometry)
    command `summary`         -Infinity    (row N3, tool run_summary)
    command `presolve-check`  1.5, finite  (row N4, tool presolve_check)

Door (i) puts run_command of this module in place of the runner's with a patch; door (ii) starts a
real stdio server through LAUNCHER (the guard first, then the SDK, as mcp_server/__main__.py does),
which makes the same replacement inside the server process. No process of the pipeline is started.
Standard library and mcp_server.envelope only: importing this module prints nothing.
"""
from mcp_server import envelope

VALUES = {"list": float("nan"), "tag": float("inf"), "summary": float("-inf"), "presolve-check": 1.5}
PATHS = {"summary_path": "the path word of the stand-in"}
TAIL = "tail of the stand-in"


def run_command(command, params=None, **options) -> dict:
    """An ok envelope with exit code 0; data.outer.inner holds the value of VALUES[command]."""
    data = {"status": "ok", "outer": {"inner": VALUES[command], "beside": 1.5}}
    return envelope.build(envelope.OK, 0, f"stand-in {command}", data, dict(PATHS), TAIL)


LAUNCHER = '''
import sys
sys.path.insert(0, {root!r})
from mcp_server.guard import install_stdout_guard
streams = install_stdout_guard()
import anyio
from mcp_server import runner
from mcp_server.server import build_server, serve
from tests import _gm22b_notfinite
runner.run_command = _gm22b_notfinite.run_command
anyio.run(serve, build_server(), streams)
'''
