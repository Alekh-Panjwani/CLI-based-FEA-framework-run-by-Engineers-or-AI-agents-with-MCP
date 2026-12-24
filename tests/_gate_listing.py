"""GM.5.2.i: the two doors that take the tool listing of a tree, the reader of the snapshot of a
tree, and the builder of a copy.

A TREE is a folder that holds the pipeline (a root). The LISTING of a tree is the array of tool
objects that a server started from the modules of THAT tree gives for `tools/list`.

listing(root)        the real door. ONE child process of `sys.executable`, working directory
                     `root`, PYTHONPATH `root` (as an absolute path), PYTHONDONTWRITEBYTECODE=1,
                     FEA_NO_GUI=1, stdin closed. The child imports mcp_server.server of that tree, builds the real
                     server object (`build_server()`), takes `list_tools()` and prints ONE JSON
                     object: the `__file__` of mcp_server.server, mcp_server.tools and
                     mcp_server.coverage, and each tool as
                     `model_dump(by_alias=True, mode="json", exclude_none=True)`.
table_listing(root, server_tools, server_sha256)
                     the table door, used for its cost alone: ONE child that imports
                     mcp_server.tools of that tree, WITHOUT the SDK, and prints the `__file__` of
                     mcp_server.tools and mcp_server.coverage and name, description and
                     inputSchema of each entry of `tools.tool_table(None)`, in its order. The door
                     returns a deep copy of `server_tools` followed by them. It starts no server:
                     it is allowed only on a tree whose mcp_server/server.py has the sha256
                     `server_sha256` (the bytes of the unchanged copy's), and it raises when the
                     file has other bytes. A leaf other than GM.5.2.i takes a listing from
                     `listing(root)` alone unless its own plan review allows this door for a
                     named row.
read_snapshot(root)  the array `tools` of the snapshot of that tree: the file whose path
                     surface.TOOLS_SNAPSHOT gives, joined to `root`, read as UTF-8 text and
                     parsed with `json`. Nothing of the tree is imported or run, and no child is
                     started.
build_copy(root, folder)
                     copies into `folder` every file surface.pipeline_files gives for `root`,
                     mcp_server/coverage.json and mcp_server/tools_snapshot.json, byte for byte.

WHAT CANNOT BE TAKEN is a surface.SurfaceError of the kind "tool listing" (surface.LISTING_KINDS),
with the root given to the door as its place, and not an empty or a shorter listing. A door
raises it when the child cannot be started, ends with an exit code other than 0, runs past
LIMIT, prints on stdout anything other than the ONE JSON object, or loaded one of the named
modules from outside the root (both sides of that comparison go through os.path.realpath). The
child catches every exception of its imports and calls, writes as the LAST line of its stderr
the class name of the error, a colon and its text (line breaks of the text made blanks) and ends
with the exit code CHILD_EXIT; the door puts the last line of the child's stderr that is not
empty into its message. What a child writes to stderr with exit code 0 is not judged. Children
run one at a time.

A SNAPSHOT THAT CANNOT BE USED is a surface.SurfaceError of the kind "tool snapshot", with the
path of the file as its place, and not a shorter or an empty array (the docstring of
read_snapshot).

CHILDREN counts the children each door started in this process.

Imports the standard library and mcp_server.surface; the pipeline and the SDK are loaded in the
children only.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys

from mcp_server import surface

LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose, as LIMIT of the built gate tests is): seconds ONE child may run
CHILD_EXIT = 9      # the ONE exit code of a child that caught an exception
COVERAGE = "mcp_server/coverage.json"
SERVER = "mcp_server/server.py"
KIND = surface.LISTING_KINDS[0]
SNAPSHOT_KIND = surface.LISTING_KINDS[1]
SNAPSHOT_TOOLS = "tools"    # the ONE key of the snapshot document
REAL_MODULES = ("mcp_server.server", "mcp_server.tools", "mcp_server.coverage")
TABLE_MODULES = ("mcp_server.tools", "mcp_server.coverage")
CHILDREN = {"listing": 0, "table_listing": 0}

_CAUGHT = (
    "except BaseException as error:\n"
    "    sys.stderr.write('\\n' + type(error).__name__ + ': ' + ' '.join(str(error).splitlines()) + '\\n')\n"
    "    sys.stderr.flush()\n"
    f"    sys.exit({CHILD_EXIT})\n"
    "sys.stdout.write(text)\n"
)
REAL_CHILD = (
    "import json, sys\n"
    "try:\n"
    "    import asyncio\n"
    "    from mcp_server import server\n"
    "    from mcp_server import coverage, tools\n"
    "    listed = asyncio.run(server.build_server().list_tools())\n"
    "    text = json.dumps({\n"
    "        'files': {'mcp_server.server': server.__file__, 'mcp_server.tools': tools.__file__,\n"
    "                  'mcp_server.coverage': coverage.__file__},\n"
    "        'tools': [tool.model_dump(by_alias=True, mode='json', exclude_none=True) for tool in listed]},\n"
    "        allow_nan=False)\n"
) + _CAUGHT
TABLE_CHILD = (
    "import json, sys\n"
    "try:\n"
    "    from mcp_server import coverage, tools\n"
    "    text = json.dumps({\n"
    "        'files': {'mcp_server.tools': tools.__file__, 'mcp_server.coverage': coverage.__file__},\n"
    "        'tools': [{'name': entry['name'], 'description': entry['description'],\n"
    "                   'inputSchema': entry['inputSchema']} for entry in tools.tool_table(None).values()]},\n"
    "        allow_nan=False)\n"
) + _CAUGHT


def _fail(root, detail: str):
    raise surface.SurfaceError(KIND, detail, where=os.fspath(root))


def _no_constant(word: str):
    raise ValueError(f"`{word}` is no JSON value")


def _inside(top: str, file) -> bool:
    """Whether `file` lies under the folder `top`, both read through os.path.realpath."""
    if type(file) is not str:
        return False
    # WINDOWS-UNTESTED [W-073]: os.path.realpath resolves links and the spelling of both paths the same way, and os.path.commonpath raises ValueError for two paths on different drives (taken as outside) | RISK: MEDIUM | VERIFY: on Windows listing(<a copy of the tree>) returns the tools, and a tree whose mcp_server folder is a link to another folder is refused with "outside the root"
    try:
        real = os.path.realpath(top)
        return os.path.commonpath([real, os.path.realpath(file)]) == real
    except ValueError:
        return False


def _child(root, code: str, modules: tuple, door: str) -> list:
    """The `tools` array that ONE child running `code` in the tree `root` printed, after the checks
    of the module docstring; raises SurfaceError ("tool listing") otherwise."""
    top = os.path.abspath(os.fspath(root))
    environment = dict(os.environ)
    environment.update(PYTHONPATH=top, PYTHONDONTWRITEBYTECODE="1", FEA_NO_GUI="1")
    CHILDREN[door] += 1
    # WINDOWS-UNTESTED [W-072]: a child of sys.executable started with `-c`, the working directory and PYTHONPATH set to the tree, finds mcp_server of THAT tree first and the SDK of the running interpreter's environment | RISK: MEDIUM | VERIFY: on Windows tests.test_gate_listing_gm52i passes, and its rows on the two guards (a linked mcp_server folder) are red for a door without the `__file__` check
    try:
        done = subprocess.run([sys.executable, "-c", code], cwd=top, env=environment, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        _fail(root, f"the child that lists the tools ran past its limit of {LIMIT} s and was ended")
    except OSError as error:
        _fail(root, f"the child that lists the tools could not be started ({error})")
    lines = [line for line in done.stderr.decode("utf-8", errors="replace").splitlines() if line.strip()]
    last = lines[-1] if lines else "(its stderr is empty)"
    if done.returncode != 0:
        _fail(root, f"the child that lists the tools ended with exit code {done.returncode}; the last line of "
                    f"its stderr: {last}")
    try:
        answer = json.loads(done.stdout.decode("utf-8"), parse_constant=_no_constant)
    except ValueError as error:
        _fail(root, f"the child that lists the tools printed something other than ONE JSON object ({error}); "
                    f"its stdout begins {done.stdout[:200]!r}")
    if type(answer) is not dict or sorted(answer) != ["files", "tools"] or type(answer["tools"]) is not list \
            or type(answer["files"]) is not dict or sorted(answer["files"]) != sorted(modules):
        _fail(root, f"the child that lists the tools printed a JSON value that is not the ONE object of the "
                    f"keys `files` and `tools`; its stdout begins {done.stdout[:200]!r}")
    for module in modules:
        if not _inside(top, answer["files"][module]):
            _fail(root, f"the child loaded {module} from {answer['files'][module]!r}, which is outside the root: "
                        f"what it lists is not the listing of this tree")
    return answer["tools"]


def listing(root) -> list:
    """The listing of the tree under `root`, through the real server object (module docstring)."""
    return _child(root, REAL_CHILD, REAL_MODULES, "listing")


def table_tools(root) -> list:
    """What the tool table of the tree under `root` gives, with no server tool before it: the
    part of table_listing that the child prints."""
    return _child(root, TABLE_CHILD, TABLE_MODULES, "table_listing")


def sha256_of_server(root) -> str:
    """The sha256 of the bytes of mcp_server/server.py of the tree under `root`."""
    path = os.path.join(os.fspath(root), *SERVER.split("/"))
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError as error:
        _fail(root, f"{SERVER} of the tree cannot be read ({error.strerror or error})")


def table_listing(root, server_tools, server_sha256) -> list:
    """The listing of the tree under `root` as its tool table gives it, behind `server_tools`
    (module docstring). Raises SurfaceError ("tool listing") when mcp_server/server.py of the tree
    has not the sha256 `server_sha256`; no child is started then."""
    found = sha256_of_server(root)
    if found != server_sha256:
        _fail(root, f"the table door is not allowed on this tree: {SERVER} has the sha256 {found} and not "
                    f"{server_sha256}, the one of the unchanged copy; take the listing through listing(root)")
    return copy.deepcopy(list(server_tools)) + table_tools(root)


def build_copy(root, folder) -> str:
    """Copies the tree under `root` into `folder` (module docstring) and returns `folder` as a
    text. `folder` exists and is empty."""
    source, target = os.fspath(root), os.fspath(folder)
    for name in surface.pipeline_files(source) + [COVERAGE, surface.TOOLS_SNAPSHOT]:
        parts = name.split("/")
        place = os.path.join(target, *parts)
        os.makedirs(os.path.dirname(place), exist_ok=True)
        shutil.copyfile(os.path.join(source, *parts), place)
    return target


class _FormFault(ValueError):
    """A text that json can parse and that is not of the fixed form of the snapshot."""


def _pairs_once(pairs) -> dict:
    """The object of one `{...}` of a JSON text. A key written twice in it is a _FormFault."""
    found = {}
    for key, value in pairs:
        if key in found:
            raise _FormFault(f"the key {key!r} is written twice in one object")
        found[key] = value
    return found


def _no_word(word: str):
    """Called by json for `NaN`, `Infinity` and `-Infinity`, which JSON does not have."""
    raise _FormFault(f"the text holds `{word}`, which is no JSON value")


def read_snapshot(root) -> list:
    """The array `tools` of the snapshot of the tree under `root` (module docstring).

    Raises surface.SurfaceError of the kind "tool snapshot", with the path of the file as its
    place, when the file cannot be opened, is not UTF-8 text, is not JSON, or is not of the FIXED
    FORM: ONE object with the ONE key `tools`, whose value meets the form rule of an array of tool
    objects (surface.tools_fault: objects, each with a `name` that is a non-empty text; no name
    on two items; no value that is no JSON value, so no number that is not finite, such as the
    one `1e999` is read as); no key written twice in one object of the text; none of the words
    `NaN`, `Infinity` and `-Infinity`. An empty array is of the form. A snapshot that cannot be
    used is this error and not a shorter or an empty array."""
    path = os.path.join(os.fspath(root), *surface.TOOLS_SNAPSHOT.split("/"))
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot cannot be opened ({error.strerror or error})",
                                   where=path) from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot is not UTF-8 text ({error})", where=path) from None
    try:
        document = json.loads(text, object_pairs_hook=_pairs_once, parse_constant=_no_word)
    except _FormFault as error:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot is not of the fixed form: {error}",
                                   where=path) from None
    except (ValueError, RecursionError) as error:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot is not JSON ({error})", where=path) from None
    if type(document) is not dict or list(document) != [SNAPSHOT_TOOLS]:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot is not of the fixed form: the text is not ONE "
                                                  f"object with the ONE key `{SNAPSHOT_TOOLS}`", where=path)
    fault = surface.tools_fault(document[SNAPSHOT_TOOLS], f"`{SNAPSHOT_TOOLS}`")
    if fault is not None:
        raise surface.SurfaceError(SNAPSHOT_KIND, f"the snapshot is not of the fixed form: {fault}", where=path)
    return document[SNAPSHOT_TOOLS]
