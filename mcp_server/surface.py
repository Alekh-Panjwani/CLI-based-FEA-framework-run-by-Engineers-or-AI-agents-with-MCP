"""Reader of the command words of the fea pipeline (the maintenance gate of the MCP door, part 1).

This module reads the command words of `fea` from the SOURCE of cli.py (command_compares,
command_words) and lists the Python files of a tree (pipeline_files). The gate tests call it. The
server never does: no module of mcp_server imports this one. It imports the standard library only
(no pipeline module, no other module of mcp_server) and reads a tree from a root path with `ast`:
nothing of the tree is imported or run, so a copy of the tree is read as the copy stands.

MANIFEST SECTIONS (SECTIONS): the names fixed for the top-level keys of mcp_server/coverage.json,
beside `runner`, that the parts of the maintenance gate add.
    manifest_commands
    manifest_parser_options
    manifest_hand_options
    manifest_run_config
    manifest_status

THE ONE SOURCE of the command words: every text literal that the name `command` is compared with
inside the top-level function `main` of cli.py, by `==`, `in` or `not in`. With `==` the name
stands on either side and the other side is ONE text literal. With `in` / `not in` the name stands
on the left and the other side is a tuple, list or set display that holds text literals only.
cli.USAGE, cli.__doc__ and OPERATOR_MANUAL.md are not read.

WHAT CANNOT BE READ is a SurfaceError, never a shorter list. Its message names its kind in square
brackets and, where the fault has one, the line of cli.py (`line N`). Kinds (KINDS):
    missing             cli.py cannot be opened, the root is not a folder, or a folder of the
                        tree cannot be listed
    not parseable       cli.py is not Python source that the running interpreter can parse
    no main             cli.py has no top-level function `main`
    main twice          cli.py has more than one top-level function `main`
    not text literals   a compare of `command` by `==`, `in` or `not in` whose other side is not
                        as said above (a name, a call, a mixed tuple, a starred item, a tuple
                        beside `==`, a text on the right of `in`)
    operator            a compare of `command` by any other operator (`!=`, `is`, `<`, ...)
    name on the right   `in` / `not in` with `command` on the right (a substring test)
    chained             a compare with more than one operator in which `command` is one of the
                        compared sides
    match               a `match` statement whose subject is `command` or contains it
    subscript           a subscript whose value or index is `command`
The faults of the last six kinds are looked for inside the top-level `main` only.

ACCEPTED limits: what this reader does not see, each a deliberate non-action. Line numbers are
those of cli.py at commit 11f3d2b.
  - A branch chosen without the name `command`: the bare `fea` with no word (cli.py:4475-4476,
    `if not argv: return interactive()`).
  - No control flow is followed. A word taken out of the tuple of `not in` (cli.py:4540-4544)
    whose `==` branch stays is still listed, and a word that stands only in that tuple is listed
    though no branch answers it.
  - A use of `command` that is no compare of the name itself, no `match` and no subscript is not
    read: a method call (`command.startswith(...)`), an argument (`TABLE.get(command)`;
    `_json_refusal(command, ...)` at cli.py:4603), a compare of an expression that only holds the
    name (`command.strip() == "x"`).
  - An alias of `command` or a second binding (`word = command`) is not followed. At that commit
    main binds the name once (cli.py:4478).
  - Compares outside the top-level `main` are not read: a parameter named `command` of another
    function (cli.py:832, :835, :837, :990) is not the command word. A compare inside a function
    nested in `main` is read.
  - Hand-kept, because no code marks them: the module doors (`python -m ...`), which words open a
    window, delete or rename, every route and every reason. They are literals written by hand,
    never read from code.
  - A route is a hand-kept label: the gate does not read which words a tool's argv sends, so the
    leaf that gives `view`, `new`, `setup` or `untag` a tool shows by its own test that its argv
    stays off the named route.

FOLDERS LEFT OUT by pipeline_files (EXCLUDED_FOLDERS, at any depth, compared letter for letter):
.venv, .git, tests, tests_windows, __pycache__.

RUN ON: Python 3.12.14 (the project's .venv, macOS arm64). A `match` statement needs Python 3.10
or later to parse at all: on an older interpreter a cli.py that holds one is `not parseable`.
Other versions and other systems: not run.
"""
import ast
import os

SECTIONS = ("manifest_commands", "manifest_parser_options", "manifest_hand_options",
            "manifest_run_config", "manifest_status")

CLI_FILE = "cli.py"
MAIN_FUNCTION = "main"
COMMAND_NAME = "command"
SOURCE_SUFFIX = ".py"
EXCLUDED_FOLDERS = (".venv", ".git", "tests", "tests_windows", "__pycache__")

KINDS = ("missing", "not parseable", "no main", "main twice", "not text literals", "operator",
         "name on the right", "chained", "match", "subscript")

_OPERATORS = {ast.Eq: "==", ast.In: "in", ast.NotIn: "not in"}
_MATCH = getattr(ast, "Match", None)     # absent below Python 3.10


class SurfaceError(Exception):
    """The surface cannot be read as the rules of this module require. `kind` is one of KINDS;
    `line` is the line of cli.py the fault stands on, or None when the fault has no line."""

    def __init__(self, kind: str, detail: str, line=None, where: str = CLI_FILE):
        self.kind = kind
        self.line = line
        place = where if line is None else f"{where} line {line}"
        super().__init__(f"surface reader: [{kind}] {place}: {detail}")


# ------------------------------------------------------------------------------ the files
def _walk_fault(error: OSError):
    raise SurfaceError("missing", f"a folder of the tree cannot be listed ({error})", where="the tree")


def pipeline_files(root) -> list:
    """The .py files of the tree under `root`, outside EXCLUDED_FOLDERS (at any depth), as sorted
    relative paths with forward slashes. A folder that is a symbolic link is not walked into.
    Raises SurfaceError (missing) when `root` is not a folder or a folder cannot be listed."""
    top = os.fspath(root)
    if not os.path.isdir(top):
        raise SurfaceError("missing", f"{top} is not a folder", where="the tree")
    found = []
    # WINDOWS-UNTESTED [W-061]: os.walk gives the names as the file system holds them and os.sep is the only separator that has to become a forward slash; folder names are compared with EXCLUDED_FOLDERS letter for letter, so a folder spelt `Tests` or `.VENV` is NOT left out (the same on a case-insensitive macOS volume) | RISK: LOW | VERIFY: on Windows pipeline_files(<the fea_pipeline folder>) returns forward-slash paths and none of them lies under .venv, .git, tests, tests_windows or __pycache__
    for folder, folders, files in os.walk(top, onerror=_walk_fault):
        folders[:] = [name for name in folders if name not in EXCLUDED_FOLDERS]
        for name in files:
            if name.endswith(SOURCE_SUFFIX):
                relative = os.path.relpath(os.path.join(folder, name), top)
                found.append(relative.replace(os.sep, "/"))
    return sorted(found)


# ------------------------------------------------------------------------------ the command words
def _parse_cli(root) -> ast.Module:
    path = os.path.join(os.fspath(root), CLI_FILE)
    try:
        # WINDOWS-UNTESTED [W-062]: the file is read as bytes and parsed as bytes, so a cli.py checked out with CRLF line endings is assumed to give the same line numbers as the LF file | RISK: LOW | VERIFY: on Windows command_compares(<the fea_pipeline folder>) returns the same (text, line, operator) records as on macOS for the same commit
        with open(path, "rb") as handle:
            source = handle.read()
    except OSError as error:
        raise SurfaceError("missing", f"{path} cannot be opened ({error})") from None
    try:
        return ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as error:
        raise SurfaceError("not parseable", f"{path} cannot be parsed by this interpreter ({error})",
                           getattr(error, "lineno", None)) from None


def _main_of(tree: ast.Module):
    found = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == MAIN_FUNCTION]
    if not found:
        raise SurfaceError("no main", f"no top-level function `{MAIN_FUNCTION}`")
    if len(found) > 1:
        raise SurfaceError("main twice", f"a second top-level function `{MAIN_FUNCTION}` "
                           f"(the first stands at line {found[0].lineno})", found[1].lineno)
    return found[0]


def _is_name(node) -> bool:
    return isinstance(node, ast.Name) and node.id == COMMAND_NAME


def _is_text(node) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) is str


def _read_compare(node: ast.Compare) -> list:
    """The text literals of ONE compare as (line, column, text, operator); [] when no side of the
    compare is the name itself; SurfaceError when the name is compared in a form that is not read."""
    sides = [node.left, *node.comparators]
    if not any(_is_name(side) for side in sides):
        return []
    if len(node.ops) != 1:
        raise SurfaceError("chained", f"`{COMMAND_NAME}` stands in a compare with more than one operator",
                           node.lineno)
    operator = _OPERATORS.get(type(node.ops[0]))
    if operator is None:
        raise SurfaceError("operator", f"`{COMMAND_NAME}` is compared by an operator other than "
                           "`==`, `in`, `not in`", node.lineno)
    left, right = sides
    if operator == "==":
        other = right if _is_name(left) else left
        if not _is_text(other):
            raise SurfaceError("not text literals", f"the other side of `{COMMAND_NAME} ==` is not one "
                               "text literal", node.lineno)
        items = [other]
    else:
        if not _is_name(left):
            raise SurfaceError("name on the right", f"`{COMMAND_NAME}` stands on the right of `{operator}` "
                               "(a substring test, not a list of words)", node.lineno)
        if not isinstance(right, (ast.Tuple, ast.List, ast.Set)) or not all(_is_text(item) for item in right.elts):
            raise SurfaceError("not text literals", f"the other side of `{COMMAND_NAME} {operator}` is not a "
                               "tuple, list or set display of text literals only", node.lineno)
        items = right.elts
    return [(item.lineno, item.col_offset, item.value, operator) for item in items]


def command_compares(root) -> list:
    """One record (text, line, operator) for every text literal that the name `command` is compared
    with inside the top-level function `main` of <root>/cli.py, in the order of the source. `line`
    is the line of the text literal; `operator` is "==", "in" or "not in". Raises SurfaceError for
    everything the head of this module names as not readable (the first fault in source order)."""
    main = _main_of(_parse_cli(root))
    nodes = [node for node in ast.walk(main) if hasattr(node, "lineno")]
    nodes.sort(key=lambda node: (node.lineno, node.col_offset))
    records = []
    for node in nodes:
        if _MATCH is not None and isinstance(node, _MATCH):
            if any(_is_name(part) for part in ast.walk(node.subject)):
                raise SurfaceError("match", f"a `match` statement on `{COMMAND_NAME}`", node.lineno)
        elif isinstance(node, ast.Subscript):
            index = node.slice
            if type(index).__name__ == "Index":      # the wrapper node of Python 3.8
                index = index.value
            if _is_name(node.value) or _is_name(index):
                raise SurfaceError("subscript", f"a subscript whose value or index is `{COMMAND_NAME}`",
                                   node.lineno)
        elif isinstance(node, ast.Compare):
            records.extend(_read_compare(node))
    return [(text, line, operator) for line, _, text, operator in sorted(records)]


def command_words(root) -> list:
    """The sorted distinct texts of command_compares(root)."""
    return sorted({text for text, _, _ in command_compares(root)})
