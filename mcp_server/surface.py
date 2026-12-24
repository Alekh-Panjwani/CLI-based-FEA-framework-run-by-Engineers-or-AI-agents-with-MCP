"""Reader of the command words, of the parser option words and of the run_config key tables of
the fea pipeline, and their checks against the coverage manifest (the maintenance gate of the MCP
door, part 1).

mcp_server/coverage.json says for each command word of `fea` which MCP tool carries it (an id of
`runner.commands` whose `tool` is a text) or why it has none (the section `manifest_commands`),
and for each file that holds an `.add_argument(` call under which id or command its option words
stand, or one reason for the file (the section `manifest_parser_options`).
For each top-level key of the JSON run configuration (`fea setup --config`) the same file names
the key tables of the source that stand under the key, or gives one reason why it names none,
and it holds the names of each table so named (the section `manifest_run_config`).
This module reads the command words from the SOURCE of cli.py (command_compares, command_words),
the option words from the SOURCE of every file that holds an `.add_argument(` call
(parser_options) and the names of one key table from the SOURCE of the file that holds it
(key_table), compares them with that document (check_commands, check_parser_options,
check_run_config) and lists the Python files of a tree (pipeline_files). The gate tests call it.
The server never does: no module of mcp_server imports this one. It imports the standard library
only (no pipeline module, no other module of mcp_server) and reads a tree from a root path with
`ast`: nothing of the tree is imported or run, so a copy of the tree is read as the copy stands.

MANIFEST SECTIONS (SECTIONS): the names of the top-level keys of mcp_server/coverage.json, beside
`runner`, that belong to the gate. This module reads the first two and the fourth. The other two
names are fixed here for the later parts of the gate; a key stands in the file only once its part
is built.
    manifest_commands          {"excluded": {item: reason},
                                "excluded_routes": {word: {route: reason}}}
    manifest_parser_options    {file: entry}, the file named as pipeline_files names it; an entry
                               has exactly one of three forms:
                                 {"runner_id": id, "reasons": {word: reason}}
                                 {"command": word, "words": [word, ...]}
                                 {"reason": reason}
    manifest_hand_options
    manifest_run_config        {"tool": null,
                                "keys": {key: {"tables": [table id, ...]} or {"reason": reason}},
                                "tables": {table id: [name, ...] or {case: [name, ...]}}}
                               a key is a top-level key of the JSON run configuration; a table
                               id is `<file>:<NAME>`, the file named as pipeline_files names it
    manifest_status

THE ONE SOURCE of the command words: every text literal that the name `command` is compared with
inside the top-level function `main` of cli.py, by `==`, `in` or `not in`. With `==` the name
stands on either side and the other side is ONE text literal. With `in` / `not in` the name stands
on the left and the other side is a tuple, list or set display that holds text literals only.
cli.USAGE, cli.__doc__ and OPERATOR_MANUAL.md are not read.

THE ONE SOURCE of the option words (parser_options): every call, in a file of pipeline_files,
whose function is an attribute named `add_argument`, whatever the receiver is (a parser, a group,
any name) and whatever built it. parser_options parses only a file whose bytes hold the text
`add_argument`.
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

THE ONE SOURCE of a key table (key_table): the value that ONE statement of the module body of the
table's file gives the table's NAME. A table is addressed by its file and its NAME. The file holds
exactly ONE binding of the NAME (a BINDING as said above, in any scope), and that one is a
statement of the module body, `NAME = value` with one target or `NAME: annotation = value`; the
annotation is not read. A NAMES VALUE is a tuple, list or set display whose items are all text
literals, no text twice, or a call of the bare name `frozenset` with ONE positional argument that
is such a display and with no keyword. A FLAT table has a names value: key_table gives its texts
as a sorted list. A KEYED table has a dict display in which every key is a text literal, or a
name of which the file holds exactly ONE binding, a statement of the module body of the form
`NAME = "text"` with one target, in which no key text stands twice and in which every value is a
names value: key_table gives {key text: sorted list}. In a file that holds `from ... import *`,
or that binds the name `frozenset` in any scope, no table is read. key_table parses the file of
the table whether or not its bytes hold the text `add_argument`.

WHAT CANNOT BE READ is a SurfaceError, never a shorter list. Its message names its kind in square
brackets, then the file the fault stands in (`the tree` or `the coverage document` where it is no
file) and, where the fault has one, the line of that file (`line N`). Kinds of the three readers
and of the four checks (KINDS):
    missing             cli.py, a file of the tree that parser_options reads, or the file of a
                        key table, cannot be opened; the root is not a folder; a folder of the
                        tree cannot be listed
    not parseable       cli.py, a file whose bytes hold the text `add_argument`, or the file of a
                        key table, is not Python source that the running interpreter can parse
    no main             cli.py has no top-level function `main`
    main twice          cli.py has more than one top-level function `main`
    manifest            the four checks only: the coverage document does not hold what the check
                        reads. check_commands: `runner.commands`, `manifest_commands`, its
                        `excluded` and its `excluded_routes`, each an object.
                        check_parser_options: `runner.commands`, `manifest_commands`, its
                        `excluded` and `manifest_parser_options`, each an object, and in every
                        entry of `runner.commands` an `argv` list whose items are texts or
                        objects, with a text under `word`, `option` or `joined` where an object
                        has that key. check_run_config: `runner.commands` and
                        `manifest_run_config`, each an object. check_command_links: `runner`
                        and its `commands`, each an object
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
Kind of the key tables alone (TABLE_KINDS):
    key table           a table that is not written as said above: the file does not bind the
                        NAME, binds it in more than one place, or binds it once in a statement
                        that is not of the two forms; the file holds `from ... import *` or
                        binds `frozenset`; a value that is no names value and no dict display (a
                        name, a text, a sum, a comprehension, any other call); a value of a dict
                        display that is no names value; an item of a display that is no text
                        literal (a name, a number, an f-string, a starred item); a text twice in
                        one display; a dict entry written with `**`; a key that is no text
                        literal and no name bound as said above; a key twice in one dict; and,
                        raised by check_run_config, a table of RUN_CONFIG_TOP_LEVEL or of
                        RUN_CONFIG_TWINS that is keyed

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

THE CHECK OF THE COMMAND LINKS (check_command_links) returns problem texts; an empty list means
the gate is green. It reads `runner.commands` of the coverage document and its argument `exempt`,
and no source file. Every problem text begins with the id of its entry in single quotes and a
colon (`'list': ...`), and an id has at most one problem. A problem is:
    K-a  an entry whose `entry` is "cli" and whose `argv` is missing, is no list or is the empty
         list (the argv has no first item), or whose first `argv` item is no plain text, or is
         a text that differs from the id
    K-b  an entry whose `entry` is "module" and whose id is no item of `exempt`, or whose
         `module` is not a text equal to the id
    K-c  an entry that is no object, or whose `entry` is missing or is any value but "cli" and
         "module"
The line numbers of this paragraph are those of the files at commit 2e6b19d. For a "cli" entry
mcp_server/runner.py puts the words it makes from `argv` behind the path of the cli script
(:290, :297-298), and a text item of `argv` becomes a word as it stands, in the order of the
items (:159-162), so a first `argv` item that is a text is the first word behind that path, and
K-a holds it to the id. For a "module" entry mcp_server/runner.py puts the entry's `module`
behind `-m` (:295-296), and K-b holds that text to the id. mcp_server/coverage.py refuses, when
it loads the table, an entry whose `entry` is neither "cli" nor "module" (:17, :66-67): K-c is a
second check of that state. This check reads no other item of an `argv` and no other field of
an entry.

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

THE CHECK OF THE KEY TABLES (check_run_config) returns problem texts; an empty list means the
gate is green. A TABLE ID is a text `<file>:<NAME>`: the part after its last colon is a name that
`str.isidentifier` accepts, and the part before it is the file, named from the root by pieces
joined with `/`, no piece empty, `.` or `..` and none holding a colon or a backslash. The check
reads, by the rules of key_table, the two tables of RUN_CONFIG_TOP_LEVEL and the two of
RUN_CONFIG_TWINS and, where rule T-d is applied, every table whose id is a key of the section's
`tables`; a SurfaceError of that reading is not caught. Every problem text begins with
`'top-level key <key>':`, with a text of the section that stands for a table, in single quotes
and with a colon
(`'tagging/setup_config.py:FORCE_KEYS': ...`), with `'twin tables':`, with `'tool':`, or with
`'keys':` or `'tables':` where that part of the section is missing or is no object (the rules
T-a to T-d are then not applied). A problem of the rules T-c and T-d names in single quotes each
top-level key whose entry names the text the problem begins with; a problem of T-d names in
single quotes the case and the name it is about. A problem is:
    T-a  a name of one of the two tables of RUN_CONFIG_TOP_LEVEL (a TOP-LEVEL KEY OF THE CODE)
         that is no key of `keys`; a key of `keys` that is no top-level key of the code
    T-b  an entry of `keys` that is no object, or that does not hold exactly one of `tables` and
         `reason`; a `tables` of an entry that is not a non-empty list of texts (such an entry
         names no table); a `reason` that is not a text with at least one character that is not
         white space. Any other key of an entry is not read
    T-c  a text of the `tables` of an entry that is no table id, or that is no key of the
         section's `tables`; a key of the section's `tables` that is no table id, or that no
         entry names
    T-d  for every key of the section's `tables` that is a table id, what key_table gives
         against what the section holds: a flat table that the section writes as an object of
         cases; a keyed table that the section does not write as one; a case that only one of
         the two holds; a list of the section that is no list of texts, or that holds a name
         twice; a name that only one of the two holds (of a keyed table: in each case that both
         hold)
    T-e  the two tables of RUN_CONFIG_TWINS do not hold the same names: ONE problem, which
         names both table ids, the names of both and the names that differ
    T-f  the section has no `tool`; `tool` is null while `setup` is an id of `runner.commands`
         whose `tool` is a text; `tool` is anything but null, whatever `runner.commands` holds
A key of the section other than `tool`, `keys` and `tables` is not read.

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
    name (`command.strip() == "x"`). Not read either: a subscript whose index only holds the name
    (`TABLE[command.strip()]`, `TABLE[command, 0]`, `x[command:]`); the kind `subscript` is
    raised only where the value or the index of a subscript IS the name.
  - An alias of `command` or a second binding (`word = command`) is not followed. At that commit
    main binds the name once (cli.py:4478).
  - Compares outside the top-level `main` are not read: a parameter named `command` of another
    function (cli.py:832, :835, :837, :990) is not the command word. A compare inside a function
    nested in `main` is read.
  - Hand-kept, because no code marks them: the module doors (`python -m ...`), which words open a
    window, delete or rename, every route and every reason. The exempt items, the never-a-tool
    words and routes and the spellings are ARGUMENTS of check_commands, written as literals in
    the gate test; the reasons are texts of coverage.json. Sites of these hand-kept items, with
    the line numbers of the files at commit 2e6b19d: a module door at mcp_server/__main__.py:5-9
    (the `main` of the file that `python -m mcp_server` runs) and at tagging/resolve.py:621-625
    (where the `if __name__ == "__main__":` block of the file that `python -m tagging.resolve`
    runs begins); a word that opens a window at cli.py:909 (`opener(path.resolve().as_uri())`;
    for the word `open-report` the opener is the function of cli.py:955-958, which calls
    `webbrowser.open` and is handed over at cli.py:961) and at tagging/interactive.py:381
    (`native_gmsh.launch`; cli.py:4651 starts that module by `execute_module`); a deletion at
    cli.py:1687, :1837 and :2039 (`remove_tree` of a run folder, of a study folder, of a project
    folder); a rename at core/run_rename.py:158 and :230 (`os.rename`); the literal lists at
    tests/test_gate_commands_gm52e.py:56-62 (the exempt items at :56, the never-a-tool words at
    :59-60, the never-a-tool routes at :61-62), the spellings at :52.
  - A route is a hand-kept label: the leaf that gives `view`, `new`, `setup` or `untag` a tool
    shows by its own test that its argv stays off the named route.

ACCEPTED limits of the option reader and of its check, each a deliberate non-action. Line numbers
are those of commit e29799c.
  - `-h` and `--help`, which argparse adds itself, are not listed, and neither are the
    abbreviations argparse accepts for a long option.
  - A call inside a branch is listed whether or not the branch runs (run.py:950-951).
  - An option added through another name than `.add_argument(` is not seen: an alias of the
    method, `getattr`, another method that adds an action (none found at that commit).
    parser_options does not parse a file whose bytes do not hold the text `add_argument`, so it
    does not report such a file when it cannot be parsed.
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

ACCEPTED limits of the key tables and of their check, each a deliberate non-action. Line numbers
are those of commit a00a8db.
  - The form of `tags` is not read: it is written as literals inside one function
    (tagging/setup_config.py:254, :256, :260, :269).
  - The words of the `type` of a load are not read: they are literals of the code
    (tagging/setup_config.py:203, :218, :228).
  - The literal `case` by which the case of a validation block is taken
    (tagging/setup_config.py:468) and the literals of the required keys of a constraint entry
    (:153) are not read.
  - For six validation cases (cantilever_end_load, cantilever_udl, cantilever_large_deflection,
    bar_bilinear_plastic, bar_plastic_finite_strain, cantilever_plastic_large_deflection) the
    section names no table of the keys of the block, and those keys are not read. Their
    validators (run.py:721-735 names the validator of each case) take the keys one by one, as
    subscripts and `.get(` calls of `analytical_spec` (among the lines:
    postprocessing/validation.py:437, :508, :696, :1000, :2280;
    postprocessing/plastic_ld_validation.py:578).
  - The module names MATERIAL, CONSTRAINTS, LOADS, ANALYSIS, SYMMETRY_PLANE, VALIDATION and
    GRAVITY of the run_config.py form are text literals of `getattr` calls (run.py:355-388;
    tools/presolve_check.py:88-94) and are not read.
  - The names PROJECT_NAME, DEFAULT_ELEMENT_SIZE and CURVATURE_ELEMENTS of a project_config.py
    stand inside the text that core/project_files.py:34-40 writes and are not read.
  - Hand-kept: which table stands under which top-level key; which validation case a flat table
    under `validation` belongs to; that the two tables of RUN_CONFIG_TOP_LEVEL are the lists of
    the top-level keys (tagging/setup_config.py:351).
  - RUN_CONFIG_TABLES is a hand-kept tuple of 14 table ids, the four of RUN_CONFIG_TOP_LEVEL and
    RUN_CONFIG_TWINS among them; check_run_config does not use it.
  - Of the two tables of RUN_CONFIG_TOP_LEVEL only the union is compared: a key moved from one
    to the other leaves check_run_config green.
  - check_run_config reads the tables of RUN_CONFIG_TOP_LEVEL, of RUN_CONFIG_TWINS and those
    whose id is a key of the section's `tables`, and no other: a new key table of the code
    leaves it green. Not read at that commit, among others: STRESS_COMPONENTS and
    PLASTIC_ROLES, the value words of `component` and `role`
    (solving/validation_block_options.py:40, :44), CASES (:38) and KEYS_SET_BY_RUN (:56) of that
    file, CASE_ANALYSIS_REQUIREMENTS (solving/analysis_options.py:255), GRAVITY_VALIDATION_CASES
    (solving/gravity_options.py:151), BAR_VALIDATION_CASE (solving/displacement_options.py:270).
  - A table that is changed after its binding by a method call or through a subscript is read
    as its one binding gives it.
  - The rule "every top-level key stands with the parameter of the tool or with a reason" is
    not built. `tool` is held against the id `setup` of `runner.commands` only, and no value of
    it but null is green: a leaf that gives the id `setup` a tool meets a red gate.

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
TABLE_KINDS = ("key table",)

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

# The key tables of the JSON run configuration (hand-kept): a table id is `<file>:<NAME>`.
SETUP_CONFIG_FILE = "tagging/setup_config.py"
ANALYSIS_OPTIONS_FILE = "solving/analysis_options.py"
GRAVITY_OPTIONS_FILE = "solving/gravity_options.py"
DISPLACEMENT_OPTIONS_FILE = "solving/displacement_options.py"
VALIDATION_BLOCK_FILE = "solving/validation_block_options.py"
RUN_CONFIG_TOP_LEVEL = (f"{SETUP_CONFIG_FILE}:REQUIRED_KEYS", f"{SETUP_CONFIG_FILE}:OPTIONAL_KEYS")
RUN_CONFIG_TWINS = (f"{SETUP_CONFIG_FILE}:CONSTRAINT_KEYS", f"{DISPLACEMENT_OPTIONS_FILE}:ALLOWED_ENTRY_KEYS")
RUN_CONFIG_TABLES = (                # the two tuples above are parts of it
    *RUN_CONFIG_TOP_LEVEL,
    f"{SETUP_CONFIG_FILE}:SYMMETRY_PLANES", f"{SETUP_CONFIG_FILE}:VALIDATION_CASES",
    RUN_CONFIG_TWINS[0], f"{SETUP_CONFIG_FILE}:FORCE_KEYS", f"{SETUP_CONFIG_FILE}:PRESSURE_KEYS",
    f"{ANALYSIS_OPTIONS_FILE}:ALLOWED_KEYS",
    f"{GRAVITY_OPTIONS_FILE}:ALLOWED_KEYS", f"{GRAVITY_OPTIONS_FILE}:_GRAVITY_VALIDATION_KEYS",
    RUN_CONFIG_TWINS[1], f"{DISPLACEMENT_OPTIONS_FILE}:BAR_VALIDATION_KEYS",
    f"{VALIDATION_BLOCK_FILE}:KEYS_READ_BY_VALIDATOR", f"{VALIDATION_BLOCK_FILE}:REQUIRED_KEYS",
)
TABLE_ID_COLON = ":"
SETUP_ID = "setup"                   # the id of runner.commands the field `tool` is held against
KEYS = "keys"
TABLES = "tables"
FROZENSET = "frozenset"

_OPERATORS = {ast.Eq: "==", ast.In: "in", ast.NotIn: "not in"}
_MATCH = getattr(ast, "Match", None)     # absent below Python 3.10
_OPTION_CALL_BYTES = OPTION_CALL.encode("ascii")
_NAME_FIELDS = ("name", "rest")          # def, class, `except ... as`, a match capture, a type parameter
_ARGUMENT_FORMS = {ast.Starred: "a starred item", ast.JoinedStr: "an f-string",
                   ast.Constant: "a literal that is no text"}
_DISPLAYS = (ast.Tuple, ast.List, ast.Set)
_ITEM_FORMS = {ast.Starred: "a starred item", ast.JoinedStr: "an f-string", ast.Name: "a name",
               ast.Constant: "a literal that is no text"}


class SurfaceError(Exception):
    """The surface cannot be read as the rules of this module require. `kind` is one of KINDS,
    OPTION_KINDS or TABLE_KINDS; `line` is a line of the file the message names, or None when the
    fault has no line."""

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


# ------------------------------------------------------------------------------ the check of the command links
def check_command_links(document, exempt) -> list:
    """The problems of the link between each id of `runner.commands` and the first `argv` item or
    the `module` of its entry; [] = the gate is green.

    document  the parsed coverage.json (`runner.commands` alone is read)
    exempt    the items no reader lists (module doors, the bare `fea`): hand-kept

    Each problem text begins with the id of its entry in single quotes and a colon. The rules K-a
    to K-c stand at the head of this module; the problems come in the sorted order of the ids, at
    most one for an id. Raises SurfaceError (manifest) when the document does not hold `runner`
    and its `commands`, each an object. With a document that json.loads gave and with `exempt` a
    tuple, list or set of texts it raises nothing else."""
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS,
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    held = set(exempt)
    problems = []

    def problem(name: str, text: str) -> None:
        problems.append(f"'{name}': {text}")

    for name in sorted(commands):
        entry = commands[name]
        if type(entry) is not dict:                                                 # K-c
            problem(name, f"its entry in {RUNNER_SECTION}.{RUNNER_COMMANDS} is not an object")
            continue
        kind = entry.get("entry")
        if kind == "cli":                                                           # K-a
            argv = entry.get(ARGV)
            if type(argv) is not list or not argv:
                problem(name, f"its `entry` is \"cli\" and its `{ARGV}` is missing, is no list or is "
                              "empty: the argv has no first item")
            elif type(argv[0]) is not str:
                problem(name, f"its `entry` is \"cli\" and the first item of its `{ARGV}` is no plain "
                              f"text (found: {argv[0]!r})")
            elif argv[0] != name:
                problem(name, f"its `entry` is \"cli\" and the first item of its `{ARGV}` is the word "
                              f"'{argv[0]}', not the id")
        elif kind == "module":                                                      # K-b
            faults = []
            if name not in held:
                faults.append("the id is no exempt item")
            module = entry.get("module")
            if type(module) is not str or module != name:
                faults.append(f"its `module` is not a text equal to the id (found: {module!r})")
            if faults:
                problem(name, "its `entry` is \"module\" and " + " and ".join(faults))
        elif "entry" not in entry:                                                  # K-c
            problem(name, "its entry has no `entry`")
        else:
            problem(name, f"its `entry` is {kind!r}, neither \"cli\" nor \"module\"")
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


# ------------------------------------------------------------------------------ the key tables
def _table_source(root, file: str) -> tuple:
    """(tree, counts, star, texts) of the file of a key table: its syntax tree, the two values of
    _bindings for it and the value of _module_texts for it. The file is parsed whether or not its
    bytes hold the text OPTION_CALL. Raises SurfaceError (missing, not parseable) with the file as
    its place."""
    path = os.path.join(os.fspath(root), *file.split("/"))
    try:
        # WINDOWS-UNTESTED [W-066]: the file is read as bytes and parsed as bytes, so a file checked out with CRLF line endings is assumed to give the same line numbers as the LF file, and the forward-slash name of the file of a table is assumed to open the same file once it is joined to the root piece by piece | RISK: LOW | VERIFY: on Windows key_table(<the fea_pipeline folder>, "tagging/setup_config.py", "FORCE_KEYS") returns the same four names as on macOS for the same commit
        with open(path, "rb") as handle:
            source = handle.read()
    except OSError as error:
        raise SurfaceError("missing", f"the file cannot be opened ({error})", where=file) from None
    try:
        tree = ast.parse(source, filename=path)
    except (SyntaxError, ValueError) as error:
        raise SurfaceError("not parseable", f"the file cannot be parsed by this interpreter ({error})",
                           getattr(error, "lineno", None), where=file) from None
    counts, star = _bindings(tree)
    return tree, counts, star, _module_texts(tree)


def _table_fault(file: str, name: str, fault: str, line=None):
    raise SurfaceError(TABLE_KINDS[0], f"the table `{name}` cannot be read: {fault}", line, where=file)


def _names_of(node, file: str, name: str, line: int) -> list:
    """The texts of a NAMES VALUE as a sorted list; anything else is a SurfaceError (key table)."""
    display = node
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id == FROZENSET and len(node.args) == 1
                and not node.keywords and isinstance(node.args[0], _DISPLAYS)):
            _table_fault(file, name, f"a call that is not `{FROZENSET}(` around ONE tuple, list or set "
                                     "display, with no keyword", line)
        display = node.args[0]
    if not isinstance(display, _DISPLAYS):
        _table_fault(file, name, "a value that is no tuple, list or set display", line)
    texts = []
    for item in display.elts:
        if not _is_text(item):
            form = _ITEM_FORMS.get(type(item), "an expression")
            _table_fault(file, name, f"an item of a display is {form}, not a text literal", line)
        if item.value in texts:
            _table_fault(file, name, f"the text '{item.value}' stands twice in one display", line)
        texts.append(item.value)
    return sorted(texts)


def _key_text(key, source: tuple, file: str, name: str, line: int) -> str:
    """The text of ONE key of a keyed table: a text literal, or a name of which the file holds
    exactly ONE binding, a `NAME = "text"` statement of the module body with one target. Anything
    else is a SurfaceError (key table)."""
    _, counts, _, texts = source
    if key is None:
        _table_fault(file, name, "an entry of its dict display is written with `**`", line)
    if _is_text(key):
        return key.value
    if not isinstance(key, ast.Name):
        _table_fault(file, name, "a key of its dict display is neither a text literal nor a name", line)
    count = counts.get(key.id, 0)
    if count == 0:
        fault = "the file does not bind it"
    elif count > 1:
        fault = "the file binds it in more than one place"
    elif key.id not in texts:
        fault = "its one binding is no statement of the module body of the form `NAME = \"text\"` with one target"
    else:
        return texts[key.id]
    _table_fault(file, name, f"the name `{key.id}` that stands as a key cannot be read: {fault}", line)


def _read_table(source: tuple, file: str, name: str):
    """What key_table gives for the table `name` of the file `file`, from the _table_source of
    that file."""
    tree, counts, star, _ = source
    if star:
        _table_fault(file, name, "the file holds `from ... import *`, which can bind any name")
    if counts.get(FROZENSET, 0):
        _table_fault(file, name, f"the file binds the name `{FROZENSET}`")
    count = counts.get(name, 0)
    if count == 0:
        _table_fault(file, name, "the file does not bind the name")
    if count > 1:
        _table_fault(file, name, "the file binds the name in more than one place")
    statement = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            found = (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == name)
        elif isinstance(node, ast.AnnAssign):
            found = isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None
        else:
            found = False
        if found:
            statement = node
    if statement is None:
        _table_fault(file, name, "its one binding is no statement of the module body of the form "
                                 "`NAME = value` with one target or `NAME: annotation = value`")
    value, line = statement.value, statement.lineno
    if not isinstance(value, ast.Dict):
        return _names_of(value, file, name, line)
    table = {}
    for key, item in zip(value.keys, value.values):
        case = _key_text(key, source, file, name, line)
        if case in table:
            _table_fault(file, name, f"the key '{case}' stands twice in its dict display", line)
        table[case] = _names_of(item, file, name, line)
    return table


def key_table(root, file: str, name: str):
    """The names of ONE key table, read from the source: the table `name` of the file `file` of
    the tree under `root` (`file` as pipeline_files names it). A flat table gives a sorted list of
    texts, a keyed table {key text: sorted list of texts}. The forms that are read stand at the
    head of this module. Raises SurfaceError (missing, not parseable, key table) for everything
    else: a name that cannot be read is never left out."""
    return _read_table(_table_source(root, file), file, name)


# ------------------------------------------------------------------------------ the check of the key tables
def _table_id(identifier):
    """(file, NAME) of a TABLE ID, or None when `identifier` is none (the head of this module says
    what a table id is)."""
    if type(identifier) is not str:
        return None
    file, colon, name = identifier.rpartition(TABLE_ID_COLON)
    if not colon or not name.isidentifier():
        return None
    for piece in file.split("/"):
        if piece in ("", ".", "..") or TABLE_ID_COLON in piece or "\\" in piece:
            return None
    return file, name


def _quoted(names) -> str:
    return ", ".join(f"'{name}'" for name in names)


def _compare_names(identifier: str, where: str, read: list, held, problem) -> None:
    """Rule T-d for ONE list of names: `read` from the source, `held` by the section."""
    if type(held) is not list or any(type(item) is not str for item in held):
        problem(identifier, f"{where}: the section does not hold a list of texts for it")
        return
    for name in sorted({item for item in held if held.count(item) > 1}):
        problem(identifier, f"{where}: the section holds the name '{name}' twice")
    for name in sorted(set(read) - set(held)):
        problem(identifier, f"{where}: the code holds the name '{name}' and the section does not")
    for name in sorted(set(held) - set(read)):
        problem(identifier, f"{where}: the section holds the name '{name}' and the code does not")


def check_run_config(root, document) -> list:
    """The problems of the key tables of the JSON run configuration against the coverage document;
    [] = the gate is green.

    root      the tree whose tables are read, by the rules of key_table
    document  the parsed coverage.json (`runner.commands` and `manifest_run_config` are read)

    Each problem text begins as the head of this module says. The rules T-a to T-f stand there;
    the problems come in the order of the rules. Raises SurfaceError (manifest) when the document
    does not hold the two objects, and every SurfaceError of the reading of a table (missing, not
    parseable, key table)."""
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS,
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    place = SECTIONS[3]
    section = _object_of(document, place, place)
    sources = {}
    problems = []

    def problem(start: str, text: str) -> None:
        problems.append(f"'{start}': {text}")

    def read(identifier: str):
        file, name = _table_id(identifier)
        if file not in sources:
            sources[file] = _table_source(root, file)
        return _read_table(sources[file], file, name)

    def flat(identifier: str) -> list:
        names = read(identifier)
        if type(names) is not list:
            _table_fault(*_table_id(identifier), "it is a keyed table where the check reads a flat one")
        return names

    top_level = sorted({name for identifier in RUN_CONFIG_TOP_LEVEL for name in flat(identifier)})
    twins = [flat(identifier) for identifier in RUN_CONFIG_TWINS]
    keys, tables = section.get(KEYS), section.get(TABLES)
    for part, value in ((KEYS, keys), (TABLES, tables)):
        if type(value) is not dict:
            problem(part, f"the `{part}` of {place} is missing or is not an object")
    if type(keys) is dict and type(tables) is dict:
        for key in top_level:                                                        # T-a
            if key not in keys:
                problem(f"top-level key {key}", f"the code lists it and it has no entry in {place}.{KEYS}")
        for key in sorted(keys):
            if key not in top_level:
                problem(f"top-level key {key}", f"an entry of {place}.{KEYS} for a key that the code "
                                                "does not list")
        named = {}                                                                   # T-b
        for key in sorted(keys):
            entry = keys[key]
            parts = [part for part in (TABLES, REASON) if type(entry) is dict and part in entry]
            if len(parts) != 1:
                problem(f"top-level key {key}", f"its entry in {place}.{KEYS} does not hold exactly one "
                                                f"of `{TABLES}` and `{REASON}`")
            if TABLES in parts:
                listed = entry[TABLES]
                if type(listed) is not list or not listed or any(type(item) is not str for item in listed):
                    problem(f"top-level key {key}", f"the `{TABLES}` of its entry in {place}.{KEYS} is not a "
                                                    "non-empty list of texts")
                else:
                    for identifier in listed:
                        named.setdefault(identifier, set()).add(key)
            if REASON in parts and not _is_reason(entry[REASON]):
                problem(f"top-level key {key}", f"its reason in {place}.{KEYS} is not a non-empty text")

        def owners(identifier: str) -> str:
            held = sorted(named.get(identifier, ()))
            return f"named by the top-level key {_quoted(held)}" if held else "named by no top-level key"

        for identifier in sorted(named):                                             # T-c
            if _table_id(identifier) is None:
                problem(identifier, f"{owners(identifier)}: it is not of the form `<file>:<NAME>`")
            elif identifier not in tables:
                problem(identifier, f"{owners(identifier)}: it is no key of {place}.{TABLES}")
        for identifier in sorted(tables):
            if _table_id(identifier) is None:
                problem(identifier, f"a key of {place}.{TABLES}, {owners(identifier)}: it is not of the "
                                    "form `<file>:<NAME>`")
            elif identifier not in named:
                problem(identifier, f"a key of {place}.{TABLES} that no top-level key names")
        for identifier in sorted(tables):                                            # T-d
            if _table_id(identifier) is None:
                continue
            own, given, held = owners(identifier), read(identifier), tables[identifier]
            if type(given) is list:
                if type(held) is dict:
                    problem(identifier, f"{own}: the code holds a flat table and the section writes it as "
                                        "an object of cases")
                else:
                    _compare_names(identifier, own, given, held, problem)
            elif type(held) is not dict:
                problem(identifier, f"{own}: the code holds a keyed table and the section does not write "
                                    "it as an object of cases")
            else:
                for case in sorted(set(given) - set(held)):
                    problem(identifier, f"{own}: the code holds the case '{case}' and the section does not")
                for case in sorted(set(held) - set(given)):
                    problem(identifier, f"{own}: the section holds the case '{case}' and the code does not")
                for case in sorted(set(given) & set(held)):
                    _compare_names(identifier, f"{own}, case '{case}'", given[case], held[case], problem)
    if set(twins[0]) != set(twins[1]):                                               # T-e
        problem("twin tables", f"{RUN_CONFIG_TWINS[0]} holds {_quoted(twins[0])} and {RUN_CONFIG_TWINS[1]} "
                               f"holds {_quoted(twins[1])}: they differ in "
                               f"{_quoted(sorted(set(twins[0]) ^ set(twins[1])))}")
    setup = commands.get(SETUP_ID)                                                   # T-f
    setup_tool = setup.get(TOOL_FIELD) if type(setup) is dict else None
    table = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}"
    if TOOL_FIELD not in section:
        problem(TOOL_FIELD, f"{place} has no `{TOOL_FIELD}`")
    elif section[TOOL_FIELD] is None:
        if type(setup_tool) is str:
            problem(TOOL_FIELD, f"it is null while {table} holds the id '{SETUP_ID}' with the tool "
                                f"'{setup_tool}'")
    else:
        beside = (f"the id '{SETUP_ID}' with the tool {setup_tool!r}" if SETUP_ID in commands
                  else f"no id '{SETUP_ID}'")
        problem(TOOL_FIELD, f"it is {section[TOOL_FIELD]!r} and not null ({table} holds {beside}): the "
                            "rule that every top-level key stands with the parameter of the tool or "
                            "with a reason is not built in this gate, so no value but null is green")
    return problems
