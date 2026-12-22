"""Pure stdout for a `--json` process (GM.1.2.d): the descriptor move, the argparse reading and the
last write, shared by the process entries of tagging.pick and tagging.resolve.

A `--json` command promises ONE JSON object on stdout and nothing else. Everything else a process
writes (Python prints, the logging console handler, argparse, Gmsh's own C-level output, child
processes) goes to descriptor 1 as well, so the move is made on the DESCRIPTOR, once, before anything
runs, and it holds for the rest of the process. That is why these functions are called only at a
process entry (`python -m ...`), never from a main() that a test or the menu calls in process.

run.py has its own copy of the descriptor move (run._take_stdout, GM.1.2.b); it is left as it is.
"""

import os
import sys
import traceback

FLAG = "--json"


def requested(argv: list[str]) -> bool:
    """Whether the exact word --json stands among the arguments (no prefix such as --js selects it)."""
    return FLAG in argv


def without_flag(argv: list[str]) -> list[str]:
    """The arguments with every exact word --json taken out: the parser never sees the word, so it
    stands in no usage line and no --help, and no abbreviation of it is accepted."""
    return [word for word in argv if word != FLAG]


def take_stdout():
    """Keep a private copy of the real stdout and point descriptor 1 at stderr for the rest of the
    process. Returns the private copy (binary); only the JSON body is written to it."""
    # WINDOWS-UNTESTED [W-058]: os.dup/os.dup2 on descriptors 1 and 2 behave as on POSIX, so Gmsh's C-level output and argparse's texts land on stderr | RISK: MEDIUM | VERIFY: a Windows run of the real-process cases of tests/test_json_mesh_tag_gm12d.py must show stdout == one JSON object for tagging.pick and tagging.resolve
    sys.stdout.flush()
    private = os.dup(1)                 # os.dup results are not inherited by child processes
    os.dup2(2, 1)
    sys.stdout = sys.stderr             # one Python stream, so the human text keeps its order
    return os.fdopen(private, "wb", closefd=True)


def deliver(real_stdout, data: bytes) -> None:
    """The last act of the process: the body's bytes to the real stdout, which is then closed."""
    sys.stderr.flush()
    real_stdout.write(data)
    real_stdout.flush()
    real_stdout.close()


def parse(parser, argv: list[str]):
    """Parse argv with an argparse parser WITHOUT letting it end the process.

    Returns (args, None) when the command line was accepted, else (None, text): text is argparse's
    own error message, or a fixed sentence when --help was given. argparse still writes its usage
    and error lines (or the help text) itself; after take_stdout() they land on stderr."""
    said: list[str] = []
    original = parser.error

    def error(message):
        said.append(str(message))
        original(message)

    parser.error = error
    try:
        return parser.parse_args(argv), None
    except SystemExit:
        if said:
            return None, said[0]
        return None, ("--help was given together with --json: the help text was printed on stderr "
                      "and nothing was run.")


def run_process(make_body, error_body, dumps) -> int:
    """The whole `--json` process: move stdout away first, build the body, and write the ONE object
    and a newline to the real stdout as the last act. Returns the exit code, which is the body's.

    make_body() returns the body; error_body(message) returns that command's status-error body;
    dumps(body) gives the strict JSON text. A failure nobody foresaw (its traceback goes to stderr)
    and a number that is not finite both end as a status-error body, never as a half-written or
    guessed one. An interrupt (Ctrl-C) is not caught: no body is written then."""
    real_stdout = take_stdout()
    try:
        body = make_body()
    except Exception as fault:  # noqa: BLE001 - one body on every ending; the traceback stays visible
        traceback.print_exc()
        body = error_body(f"INTERNAL ERROR while building the --json body "
                          f"({type(fault).__name__}: {fault}); nothing was established. The "
                          f"traceback is on stderr.")
    try:
        text = dumps(body)
    except ValueError as fault:
        body = error_body(f"The body holds a number that is not finite, so it was not written "
                          f"({fault}).")
        text = dumps(body)
    deliver(real_stdout, text.encode("ascii"))
    return body["exit_code"]
