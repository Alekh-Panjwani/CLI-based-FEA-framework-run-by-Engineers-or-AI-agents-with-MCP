"""Reader of the command words and of the parser option words of the fea pipeline, and their
checks against the coverage manifest (the maintenance gate of the MCP door, part 1).

mcp_server/coverage.json says for each command word of `fea` which MCP tool carries it (an id of
`runner.commands` whose `tool` is a text) or why it has none (the section `manifest_commands`),
and for each file that holds an `.add_argument(` call under which id or command its option words
stand, or one reason for the file (the section `manifest_parser_options`).
This module reads the command words from the SOURCE of cli.py (command_compares, command_words)
and the option words from the SOURCE of every file that holds an `.add_argument(` call
(parser_options), compares them with that document (check_commands, check_parser_options) and
lists the Python files of a tree (pipeline_files). The gate tests call it. The server never does:
no module of mcp_server imports this one. It imports the standard library only (no pipeline
module, no other module of mcp_server) and reads a tree from a root path with `ast`: nothing of
the tree is imported or run, so a copy of the tree is read as the copy stands.

MANIFEST SECTIONS (SECTIONS): the names of the top-level keys of mcp_server/coverage.json, beside
`runner`, that belong to the gate. This module reads the first two. The other three names are
fixed here for the later parts of the gate; a key stands in the file only once its part is built.
    manifest_commands          {"excluded": {item: reason},
                                "excluded_routes": {word: {route: reason}}}
    manifest_parser_options    {file: entry}, the file named as pipeline_files names it; an entry
                               has exactly one of three forms:
                                 {"runner_id": id, "reasons": {word: reason}}
                                 {"command": word, "words": [word, ...]}
                                 {"reason": reason}
    manifest_hand_options
    manifest_run_config
    manifest_status

THE ONE SOURCE of the command words: every text literal that the name `command` is compared with
inside the top-level function `main` of cli.py, by `==`, `in` or `not in`. With `==` the name
stands on either side and the other side is ONE text literal. With `in` / `not in` the name stands
on the left and the other side is a tuple, list or set display that holds text literals only.
cli.USAGE, cli.__doc__ and OPERATOR_MANUAL.md are not read.

THE ONE SOURCE of the option words (parser_options): every call, in a file of pipeline_files,
whose function is an attribute named `add_argument`, whatever the receiver is (a parser, a group,
any name) and whatever built it. Only a file whose bytes hold the text `add_argument` is parsed.
A WORD is an argument given by position (never the value of a keyword) that is a text literal
beginning with a dash, or a NAME whose text begins with a dash. A name is read only when the file
holds exactly ONE binding of it and that one is a statement of the module body of the form
`NAME = "text"` with one target. A BINDING is every place of the file, in any scope, that gives
the name a value: a target of a plain, annotated or augmented assignment or of `:=`, of `for`,
`with ... as` or `except ... as`, an import alias, a `def` or `class` of that name, a parameter,
a `global` or `nonlocal` statement. Counted as bindings too: a `del` of the name, a name captured
by a `match` pattern, a type parameter; and in a file that holds `from ... import *` no name is
read. A positional text literal, or a name so bound, that does not begin with a dash is a
positional of the parser and no surface. A file with at least one such call is listed, with an
empty list when none of its calls gives a word. The line of a word is the line on which the name
`add_argument` of its call stands.

WHAT CANNOT BE READ is a SurfaceError, never a shorter list. Its message names its kind in square
brackets, then the file the fault stands in (`the tree` or `the coverage document` where it is no
file) and, where the fault has one, the line of that file (`line N`). Kinds of the two readers
and of the two checks (KINDS):
    missing             cli.py, or a file of the tree that parser_options reads, cannot be opened;
                        the root is not a folder; a folder of the tree cannot be listed
    not parseable       cli.py, or a file whose bytes hold the text `add_argument`, is not Python
                        source that the running interpreter can parse
    no main             cli.py has no top-level function `main`
    main twice          cli.py has more than one top-level function `main`
    manifest            the two checks only: the coverage document does not hold what the check
                        reads. check_commands: `runner.commands`, `manifest_commands`, its
                        `excluded` and its `excluded_routes`, each an object.
                        check_parser_options: `runner.commands`, `manifest_commands`, its
                        `excluded` and `manifest_parser_options`, each an object, and in every
                        entry of `runner.commands` an `argv` list whose items are texts or
                        objects, with a text under `word`, `option` or `joined` where an object
                        has that key
    not text literals   a compare of `command` by `==`, `in` or `not in` whose other side is not
                        as said above (a name, a call, a mixed tuple, a starred item, a tuple
                        beside `==`, a text on the right of `in`)
    operator            a compare of `command` by any other operator (`!=`, `is`, `<`, ...)
    name on the right   `in` / `not in` with `command` on the right (a substring test)
    chained             a compare with more than one operator in which `command` is one of the
                        compared sides
    match               a `match` statement whose subject is `command` or contains it
    subscript           a subscript whose value or index is `command`
The faults of the last six kinds of KINDS are looked for inside the top-level `main` of cli.py
only.
Kind of the option reader alone (OPTION_KINDS):
    option word         an argument given by position to an `.add_argument(` call that is neither
                        a text literal nor a name bound as said above: a name with no binding,
                        with more than one, or with one that is no `NAME = "text"` statement of
                        the module body; an expression; an f-string; a starred item; a literal
                        that is no text

THE CHECK (check_commands) returns problem texts; an empty list means the gate is green. Every
problem text begins with its word in single quotes and a colon (`'run': ...`). An ITEM is a word
of the reader, a spelling replaced by its item (the argument `spellings`; in the gate test `-h`
and `--help` are spellings of `help`). A TOOL WORD is an id of `runner.commands` whose `tool` is
a text. A problem is:
    R-a  an item that is neither a tool word nor a key of `excluded`
    R-b  an item, or an exempt item, that is both
    R-c  a key of `excluded`, or an id of `runner.commands`, that is neither an item nor an exempt
         item; an exempt item that is an item, or that is neither a tool word nor a key of
         `excluded`
    R-d  a reason, of `excluded` or of a route, that is not a text with at least one character
         that is not white space; an entry of `excluded_routes` that is not an object of routes
    R-e  a never-a-tool word that is a tool word
    R-f  a never-a-tool route whose word is a tool word and which `excluded_routes` does not hold
         under that word
    R-g  a key of `excluded_routes` that is no tool word, or a route there that the never-a-tool
         routes do not name

THE CHECK OF THE OPTION WORDS (check_parser_options) returns problem texts; an empty list means
the gate is green. Every problem text begins with its file in single quotes and a colon
(`'tools/mesh_cli.py': ...`), or with `'runner.commands.<id>':` where the fault belongs to no
file; a problem that is about a word names it in single quotes. A WORD OF A TEMPLATE of an id is:
an item of its `argv` that is a text beginning with a dash; the `word` of a flag form; the
`option` of an option form; the `joined` of a joined form; each cut at its first `=`. A WORD OF A
FILE is a word the reader gives for it. A problem is:
    Q-a  a file of the reader that is no key of the section; a key of the section that is no
         file of the reader
    Q-b  an entry that has not exactly one of the three forms (its keys are not those of one
         form; `reasons` is no object; `words` is no list of texts); a `runner_id` that is no id
         of `runner.commands`; a `command` that is no key of `manifest_commands.excluded`, or
         that is an id of `runner.commands`. Such an entry is left out of Q-c to Q-e
    Q-c  a reason, of a word or of a file, that is not a text with at least one character that is
         not white space
    Q-d  form runner_id: a word of the file that is neither a word of the template of that id nor
         a key of `reasons`; a word of the file that is both; a key of `reasons` that is no word
         of the file; a word of the template that no file under this id holds and that is no
         pair of the argument `template_words_no_parser` (one problem for each file under the
         id); a pair of that argument whose id no file stands under, whose word is no word of
         the template of its id, or whose word a file under its id holds
    Q-e  form command: a word of the file that `words` does not hold; a word of `words` that is
         no word of the file
    Q-f  a word of the argument `never_parameters` that is a word of the template of any entry
         of `runner.commands`
Form reason: the words of the file are not compared with anything.

ACCEPTED limits of the command reader: what it does not see, each a deliberate non-action. Line
numbers are those of cli.py at commit 11f3d2b.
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
    window, delete or rename, every route and every reason. The exempt items, the never-a-tool
    words and routes and the spellings are ARGUMENTS of check_commands, written as literals in
    the gate test; the reasons are texts of coverage.json.
  - A route is a hand-kept label: the gate does not read which words a tool's argv sends, so the
    leaf that gives `view`, `new`, `setup` or `untag` a tool shows by its own test that its argv
    stays off the named route.

ACCEPTED limits of the option reader and of its check, each a deliberate non-action. Line numbers
are those of commit e29799c.
  - `-h` and `--help`, which argparse adds itself, are not listed, and neither are the
    abbreviations argparse accepts for a long option.
  - A call inside a branch is listed whether or not the branch runs (run.py:950-951).
  - An option added through another name than `.add_argument(` is not seen: an alias of the
    method, `getattr`, another method that adds an action (none found at that commit). A file
    whose bytes do not hold the text `add_argument` is not parsed, so it is not reported when it
    cannot be parsed.
  - A binding that is written in none of the forms named above is not seen
    (`globals()[...] = ...`, `setattr`, an assignment made from another module).
  - The words of a file are ONE list: which parser of the file a call adds to is not read.
  - Which command reaches which parser is hand-kept. The id a file stands under is hand-kept:
    that the first word of the id's argv, or its `module`, starts this file is not read.
  - A parser that the code of another command starts with a FIXED word list is classed by the
    command whose typed words reach it, or has one reason when none does:
    tools/sweep_classifier.py from run.py:127-128 (a child, the STEP path alone) and view.py from
    run.py:273-274 (in process, three fixed option words). A file has ONE place in the section,
    so a file that two ids reach with typed words cannot be written (none found in cli.main at
    that commit).
  - The words of a file whose entry is one reason are not compared: a new option of such a file
    leaves the gate green.
  - The built parser is a second method for seven files only: the gate test
    (tests/test_gate_parser_options_gm52f.py, row E2) builds them in child processes from a
    hand-kept list of module-level builder functions, so another such function is not found by
    that row.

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

KINDS = ("missing", "not parseable", "no main", "main twice", "manifest", "not text literals",
         "operator", "name on the right", "chained", "match", "subscript")
OPTION_KINDS = ("option word",)

RUNNER_SECTION = "runner"
RUNNER_COMMANDS = "commands"
TOOL_FIELD = "tool"
EXCLUDED = "excluded"
EXCLUDED_ROUTES = "excluded_routes"

OPTION_CALL = "add_argument"
OPTION_PREFIX = "-"
ARGV = "argv"
TEMPLATE_WORD_KEYS = ("word", "option", "joined")     # the keys of a template form that hold a word
RUNNER_ID = "runner_id"
REASONS = "reasons"
COMMAND = "command"
WORDS = "words"
REASON = "reason"

_OPERATORS = {ast.Eq: "==", ast.In: "in", ast.NotIn: "not in"}
_MATCH = getattr(ast, "Match", None)     # absent below Python 3.10
_OPTION_CALL_BYTES = OPTION_CALL.encode("ascii")
_NAME_FIELDS = ("name", "rest")          # def, class, `except ... as`, a match capture, a type parameter
_ARGUMENT_FORMS = {ast.Starred: "a starred item", ast.JoinedStr: "an f-string",
                   ast.Constant: "a literal that is no text"}


class SurfaceError(Exception):
    """The surface cannot be read as the rules of this module require. `kind` is one of KINDS or
    OPTION_KINDS; `line` is a line of the file the message names, or None when the fault has no
    line."""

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


# ------------------------------------------------------------------------------ the check
def _object_of(holder, key: str, name: str) -> dict:
    value = holder.get(key) if type(holder) is dict else None
    if type(value) is not dict:
        raise SurfaceError("manifest", f"`{name}` is missing or is not an object", where="the coverage document")
    return value


def _is_reason(value) -> bool:
    """A text with at least one character that is not white space."""
    return type(value) is str and value.strip() != ""


def check_commands(words, document, exempt, never_words, never_routes, spellings) -> list:
    """The problems of the command words against the coverage document; [] = the gate is green.

    words         the texts of command_words
    document      the parsed coverage.json (`runner.commands` and `manifest_commands` are read)
    exempt        the items no reader lists (module doors, the bare `fea`): hand-kept
    never_words   the words that must never carry a tool, whatever their route: hand-kept
    never_routes  pairs (word, route): a route that must never carry a tool: hand-kept
    spellings     {text: item} for the texts that are spellings of one item

    Each problem text begins with its word in single quotes and a colon. The rules R-a to R-g
    stand at the head of this module; the problems come in the order of the rules, each rule's in
    sorted order. Raises SurfaceError (manifest) when the document does not hold the objects."""
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS,
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    section = _object_of(document, SECTIONS[0], SECTIONS[0])
    excluded = _object_of(section, EXCLUDED, f"{SECTIONS[0]}.{EXCLUDED}")
    routes = _object_of(section, EXCLUDED_ROUTES, f"{SECTIONS[0]}.{EXCLUDED_ROUTES}")

    items = {spellings.get(word, word) for word in words}
    exempt = sorted(set(exempt))
    tooled = {name for name, entry in commands.items()
              if type(entry) is dict and type(entry.get(TOOL_FIELD)) is str}
    named_routes = sorted({(word, route) for word, route in never_routes})
    problems = []

    def problem(word: str, text: str) -> None:
        problems.append(f"'{word}': {text}")

    for item in sorted(items):                                                      # R-a
        if item not in tooled and item not in excluded:
            problem(item, f"cli.main dispatches it, and it has neither a tool in {RUNNER_SECTION}."
                          f"{RUNNER_COMMANDS} nor a reason in {SECTIONS[0]}.{EXCLUDED}")
    for item in sorted(items | set(exempt)):                                        # R-b
        if item in tooled and item in excluded:
            problem(item, f"it has a tool in {RUNNER_SECTION}.{RUNNER_COMMANDS} and a reason in "
                          f"{SECTIONS[0]}.{EXCLUDED}: it stands in one of the two only")
    for key in sorted(excluded):                                                    # R-c
        if key not in items and key not in exempt:
            problem(key, f"a key of {SECTIONS[0]}.{EXCLUDED} that cli.main does not dispatch and "
                         "that is no exempt item")
    for name in sorted(commands):
        if name not in items and name not in exempt:
            problem(name, f"an id of {RUNNER_SECTION}.{RUNNER_COMMANDS} that cli.main does not "
                          "dispatch and that is no exempt item")
    for item in exempt:
        if item in items:
            problem(item, "an exempt item that cli.main dispatches")
        elif item not in tooled and item not in excluded:
            problem(item, f"an exempt item that has neither a tool in {RUNNER_SECTION}."
                          f"{RUNNER_COMMANDS} nor a reason in {SECTIONS[0]}.{EXCLUDED}")
    for key in sorted(excluded):                                                    # R-d
        if not _is_reason(excluded[key]):
            problem(key, f"its reason in {SECTIONS[0]}.{EXCLUDED} is not a non-empty text")
    for word in sorted(routes):
        if type(routes[word]) is not dict:
            problem(word, f"its entry in {SECTIONS[0]}.{EXCLUDED_ROUTES} is not an object of routes")
            continue
        for route in sorted(routes[word]):
            if not _is_reason(routes[word][route]):
                problem(word, f"the reason of its route '{route}' in {SECTIONS[0]}.{EXCLUDED_ROUTES} "
                              "is not a non-empty text")
    for word in sorted(set(never_words)):                                           # R-e
        if word in tooled:
            problem(word, f"a never-a-tool word that has a tool in {RUNNER_SECTION}.{RUNNER_COMMANDS}")
    for word, route in named_routes:                                                # R-f
        held = routes.get(word)
        if word in tooled and not (type(held) is dict and route in held):
            problem(word, f"it has a tool, and its never-a-tool route '{route}' is missing from "
                          f"{SECTIONS[0]}.{EXCLUDED_ROUTES}")
    for word in sorted(routes):                                                     # R-g
        if word not in tooled:
            problem(word, f"a key of {SECTIONS[0]}.{EXCLUDED_ROUTES} that has no tool in "
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
        if type(routes[word]) is dict:
            for route in sorted(routes[word]):
                if (word, route) not in named_routes:
                    problem(word, f"its route '{route}' in {SECTIONS[0]}.{EXCLUDED_ROUTES} is no "
                                  "never-a-tool route")
    return problems


# ------------------------------------------------------------------------------ the option words
def _parse_source(root, name: str):
    """The syntax tree of the file `name` of the tree, or None when its bytes do not hold the text
    OPTION_CALL (such a file is not parsed). Raises SurfaceError (missing, not parseable)."""
    path = os.path.join(os.fspath(root), *name.split("/"))
    try:
        # WINDOWS-UNTESTED [W-064]: the file is read as bytes, looked through for the ASCII text of OPTION_CALL and parsed as bytes, so a file checked out with CRLF line endings is assumed to give the same line numbers as the LF file, and the forward-slash name of pipeline_files is assumed to open the same file once it is joined to the root piece by piece | RISK: LOW | VERIFY: on Windows parser_options(<the fea_pipeline folder>) returns the same files, words and lines as on macOS for the same commit
        with open(path, "rb") as handle:
            source = handle.read()
    except OSError as error:
        raise SurfaceError("missing", f"the file cannot be opened ({error})", where=name) from None
    if _OPTION_CALL_BYTES not in source:
        return None
    try:
        return ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as error:
        raise SurfaceError("not parseable", f"the file cannot be parsed by this interpreter ({error})",
                           getattr(error, "lineno", None), where=name) from None


def _bindings(tree: ast.Module) -> tuple:
    """(counts, star). `counts` = {name: the number of places of the file, in any scope, that bind
    it}; `star` = whether the file holds `from ... import *`, which can bind any name."""
    counts = {}
    star = False

    def bind(name: str) -> None:
        counts[name] = counts.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):       # a target of any kind, or a `del`
                bind(node.id)
        elif isinstance(node, ast.alias):
            if node.name == "*":
                star = True
            else:
                bind(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.arg):
            bind(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                bind(name)
        else:
            for field in _NAME_FIELDS:
                value = getattr(node, field, None)
                if type(value) is str:
                    bind(value)
    return counts, star


def _module_texts(tree: ast.Module) -> dict:
    """{name: text} for the statements of the module body of the form `NAME = "text"` with one
    target."""
    texts = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and _is_text(node.value)):
            texts[node.targets[0].id] = node.value.value
    return texts


def _text_of_name(identifier: str, bindings: tuple, texts: dict, name: str, line: int) -> str:
    """The text of a name given by position to an option call: only when the file holds exactly
    ONE binding of the name and that one is a `NAME = "text"` statement of the module body.
    Anything else is a SurfaceError (option word)."""
    counts, star = bindings
    count = counts.get(identifier, 0)
    if star:
        fault = "the file holds `from ... import *`, which can bind any name"
    elif count == 0:
        fault = "the file does not bind it"
    elif count > 1:
        fault = "the file binds it in more than one place"
    elif identifier not in texts:
        fault = "its one binding is no statement of the module body of the form `NAME = \"text\"` with one target"
    else:
        return texts[identifier]
    raise SurfaceError("option word", f"the name `{identifier}` given by position to `.{OPTION_CALL}(` "
                       f"cannot be read: {fault}", line, where=name)


def parser_options(root) -> dict:
    """{file: sorted list of (word, line)} for every file of pipeline_files(root) that holds at
    least one call whose function is an attribute named `add_argument`. `word` is an option word
    (it begins with a dash) given by position, as a text literal or as a name the file binds once,
    at module level, to one text literal; `line` is the line on which the name `add_argument` of
    the call stands. A file whose calls give no word is listed with an empty list. Only a file
    whose bytes hold the text `add_argument` is parsed. Raises SurfaceError for everything the head
    of this module names as not readable (the first fault in the order of the files and of the
    source): never a shorter list."""
    found = {}
    for name in pipeline_files(root):
        tree = _parse_source(root, name)
        if tree is None:
            continue
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == OPTION_CALL]
        if not calls:
            continue
        calls.sort(key=lambda node: (node.lineno, node.col_offset))
        bindings = texts = None
        words = []
        for call in calls:
            line = getattr(call.func, "end_lineno", None) or call.lineno
            for argument in call.args:
                if _is_text(argument):
                    text = argument.value
                elif isinstance(argument, ast.Name):
                    if bindings is None:
                        bindings, texts = _bindings(tree), _module_texts(tree)
                    text = _text_of_name(argument.id, bindings, texts, name, line)
                else:
                    form = _ARGUMENT_FORMS.get(type(argument), "an expression")
                    raise SurfaceError("option word", f"an argument given by position to `.{OPTION_CALL}(` is "
                                       f"{form}, not a text literal or a name", line, where=name)
                if text.startswith(OPTION_PREFIX):
                    words.append((text, line))
        found[name] = sorted(words)
    return found


# ------------------------------------------------------------------------------ the check of the option words
def _template_words(name: str, entry) -> set:
    """The words of the argv template of ONE entry of runner.commands (the head of this module
    says what a word of a template is). Raises SurfaceError (manifest) when the entry holds no
    `argv` list of texts and of objects whose `word`, `option` or `joined` is a text."""
    place = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}.{name}.{ARGV}"
    argv = entry.get(ARGV) if type(entry) is dict else None
    if type(argv) is not list:
        raise SurfaceError("manifest", f"`{place}` is missing or is not a list", where="the coverage document")
    words = set()
    for item in argv:
        if type(item) is str:
            texts = [item] if item.startswith(OPTION_PREFIX) else []
        elif type(item) is dict:
            texts = [item[key] for key in TEMPLATE_WORD_KEYS if key in item]
        else:
            raise SurfaceError("manifest", f"an item of `{place}` is neither a text nor an object",
                               where="the coverage document")
        for text in texts:
            if type(text) is not str:
                raise SurfaceError("manifest", f"an item of `{place}` holds a word that is not a text",
                                   where="the coverage document")
            words.add(text.split("=", 1)[0])
    return words


def _entry_fault(entry, commands: dict, excluded: dict):
    """None when the entry of the section has exactly one of the three forms and names an id or a
    command it may name; else the text of the problem (rule Q-b)."""
    section = SECTIONS[1]
    keys = tuple(sorted(entry)) if type(entry) is dict else None
    if keys == tuple(sorted((RUNNER_ID, REASONS))):
        if type(entry[REASONS]) is not dict:
            return f"the `{REASONS}` of its entry in {section} is not an object"
        if type(entry[RUNNER_ID]) is not str or entry[RUNNER_ID] not in commands:
            return (f"the `{RUNNER_ID}` of its entry in {section} is no id of "
                    f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
        return None
    if keys == tuple(sorted((COMMAND, WORDS))):
        words = entry[WORDS]
        if type(words) is not list or any(type(word) is not str for word in words):
            return f"the `{WORDS}` of its entry in {section} is not a list of texts"
        if type(entry[COMMAND]) is not str or entry[COMMAND] not in excluded:
            return f"the `{COMMAND}` of its entry in {section} is no key of {SECTIONS[0]}.{EXCLUDED}"
        if entry[COMMAND] in commands:
            return (f"the `{COMMAND}` of its entry in {section} is an id of {RUNNER_SECTION}."
                    f"{RUNNER_COMMANDS}: a file under an id is written with `{RUNNER_ID}`")
        return None
    if keys == (REASON,):
        return None
    return (f"its entry in {section} has not exactly one of the three forms "
            f"{{{RUNNER_ID}, {REASONS}}}, {{{COMMAND}, {WORDS}}}, {{{REASON}}}")


def check_parser_options(options, document, never_parameters, template_words_no_parser) -> list:
    """The problems of the option words against the coverage document; [] = the gate is green.

    options                   what parser_options returned: {file: list of (word, line)}
    document                  the parsed coverage.json (`runner.commands`, the `excluded` of
                              `manifest_commands` and `manifest_parser_options` are read)
    never_parameters          the option words no argv template may hold: hand-kept
    template_words_no_parser  pairs (id, word): a word of the template of that id that no parser of
                              the files under the id holds: hand-kept

    Each problem text begins with its file in single quotes and a colon, or with
    `'runner.commands.<id>':` where the fault belongs to no file. The rules Q-a to Q-f stand at the
    head of this module; the problems come in the order of the rules, each rule's in sorted order.
    Raises SurfaceError (manifest) when the document does not hold what the check reads."""
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS,
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    excluded = _object_of(_object_of(document, SECTIONS[0], SECTIONS[0]), EXCLUDED,
                          f"{SECTIONS[0]}.{EXCLUDED}")
    section = _object_of(document, SECTIONS[1], SECTIONS[1])
    templates = {name: _template_words(name, entry) for name, entry in commands.items()}
    held = {name: {word for word, _ in records} for name, records in options.items()}
    pairs = sorted({(name, word) for name, word in template_words_no_parser})
    table = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}"
    problems = []

    def problem(place: str, text: str) -> None:
        problems.append(f"'{place}': {text}")

    for name in sorted(held):                                                        # Q-a
        if name not in section:
            problem(name, f"it holds a `.{OPTION_CALL}(` call and has no entry in {SECTIONS[1]}")
    for name in sorted(section):
        if name not in held:
            problem(name, f"an entry of {SECTIONS[1]} for a file in which the reader finds no "
                          f"`.{OPTION_CALL}(` call")
    under_id, under_command, one_reason = {}, {}, {}                                # Q-b
    for name in sorted(section):
        entry = section[name]
        fault = _entry_fault(entry, commands, excluded)
        if fault is not None:
            problem(name, fault)
        elif RUNNER_ID in entry:
            under_id[name] = entry
        elif COMMAND in entry:
            under_command[name] = entry
        else:
            one_reason[name] = entry
    for name in sorted(section):                                                    # Q-c
        if name in under_id:
            for word in sorted(under_id[name][REASONS]):
                if not _is_reason(under_id[name][REASONS][word]):
                    problem(name, f"the reason of its word '{word}' in {SECTIONS[1]} is not a non-empty text")
        elif name in one_reason and not _is_reason(one_reason[name][REASON]):
            problem(name, f"its reason in {SECTIONS[1]} is not a non-empty text")
    files_of = {}                                                                   # Q-d
    for name in sorted(under_id):
        files_of.setdefault(under_id[name][RUNNER_ID], []).append(name)
    for name in sorted(under_id):
        template, reasons = templates[under_id[name][RUNNER_ID]], under_id[name][REASONS]
        for word in sorted(held.get(name, ())):
            if word not in template and word not in reasons:
                problem(name, f"its option word '{word}' is neither a word of the argv template of "
                              f"{table}.{under_id[name][RUNNER_ID]} nor a key of its `{REASONS}`")
    for name in sorted(under_id):
        template, reasons = templates[under_id[name][RUNNER_ID]], under_id[name][REASONS]
        for word in sorted(held.get(name, ())):
            if word in template and word in reasons:
                problem(name, f"its option word '{word}' is a word of the argv template of "
                              f"{table}.{under_id[name][RUNNER_ID]} and a key of its `{REASONS}`: "
                              "it stands in one of the two only")
    for name in sorted(under_id):
        for word in sorted(under_id[name][REASONS]):
            if word not in held.get(name, ()):
                problem(name, f"'{word}' is a key of its `{REASONS}` and no `.{OPTION_CALL}(` call of the "
                              "file gives it")
    for identifier in sorted(files_of):
        holders = set().union(*(held.get(name, set()) for name in files_of[identifier]))
        for word in sorted(templates[identifier] - holders):
            if (identifier, word) not in pairs:
                for name in files_of[identifier]:
                    problem(name, f"'{word}' is a word of the argv template of {table}.{identifier} that "
                                  "no file under this id holds, and the pair is not among the template "
                                  "words no parser holds")
    for identifier, word in pairs:
        if identifier not in files_of:
            problem(f"{table}.{identifier}", f"the pair with '{word}' among the template words no parser "
                                             f"holds names an id that no file of {SECTIONS[1]} stands under")
        elif word not in templates[identifier]:
            for name in files_of[identifier]:
                problem(name, f"'{word}' stands among the template words no parser holds and is no word "
                              f"of the argv template of {table}.{identifier}")
        else:
            for name in files_of[identifier]:
                if word in held.get(name, ()):
                    problem(name, f"its option word '{word}' stands among the template words of "
                                  f"{table}.{identifier} that no parser holds")
    for name in sorted(under_command):                                              # Q-e
        listed = set(under_command[name][WORDS])
        for word in sorted(held.get(name, set()) - listed):
            problem(name, f"its option word '{word}' is not in its `{WORDS}` in {SECTIONS[1]}")
        for word in sorted(listed - held.get(name, set())):
            problem(name, f"'{word}' stands in its `{WORDS}` in {SECTIONS[1]} and no `.{OPTION_CALL}(` "
                          "call of the file gives it")
    for word in sorted(set(never_parameters)):                                      # Q-f
        for identifier in sorted(templates):
            if word in templates[identifier]:
                problem(f"{table}.{identifier}", f"its argv template holds '{word}', a word that must "
                                                 "never be a parameter")
    return problems
