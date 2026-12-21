"""Stdout guard for the stdio MCP server.

mcp 1.30.0 writes protocol frames to the process stdout and has no guard
against stray output (GM.1.1.a SDK.md). install_stdout_guard() must be the
FIRST action of the server process: it moves the real stdin and stdout file
descriptors to private duplicates (used only by the protocol), points fd 1 at
fd 2 (so print(), os.write(1, ...) and inherited child output go to stderr)
and points fd 0 at the null device (so no child inherits the protocol stdin).
Output written before the guard is installed is out of contract.

This module must not import the mcp SDK or any pipeline module.
"""
import os
import sys
from dataclasses import dataclass

_installed = False


@dataclass(frozen=True)
class ProtocolStreams:
    """Private binary file objects carrying the protocol (not inheritable)."""
    stdin: object
    stdout: object


def install_stdout_guard() -> ProtocolStreams:
    """Divert fd 1 to fd 2 and detach fd 0; return the protocol streams.

    Raises RuntimeError when called twice (the second call would save the
    already-diverted descriptors and silently break the protocol).
    """
    global _installed
    if _installed:
        raise RuntimeError("install_stdout_guard() was already called in this process")
    # WINDOWS-UNTESTED [W-MCP-001]: os.dup/os.dup2 on fds 0/1/2 and os.devnull behave as on POSIX | RISK: MEDIUM | VERIFY: a Windows run of tests/test_mcp_server_gm12c.py T1-T3 must pass, child output must land on stderr
    sys.stdout.flush()
    proto_out_fd = os.dup(1)          # os.dup results are non-inheritable
    proto_in_fd = os.dup(0)
    os.dup2(2, 1)
    null_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null_fd, 0)
    os.close(null_fd)
    sys.stdout = sys.stderr
    sys.stdin = open(os.devnull, "r")
    _installed = True
    return ProtocolStreams(
        stdin=os.fdopen(proto_in_fd, "rb", closefd=True),
        stdout=os.fdopen(proto_out_fd, "wb", closefd=True),
    )
