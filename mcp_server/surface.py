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
For each option word that stands as a text literal outside an `.add_argument(` call the same file
holds one class, and for each file that takes `--json` out of argv by hand one entry (the section
`manifest_hand_options`).
For each status table of the source the same file names the id of `runner.commands` that the
table is tied to, or gives one reason why it names none, and it marks each id of
`runner.commands` that has no table, with its code site (the section `manifest_status`).
This module reads the command words from the SOURCE of cli.py (command_compares, command_words),
the option words from the SOURCE of every file that holds an `.add_argument(` call
(parser_options) and the names of one key table from the SOURCE of the file that holds it
(key_table), compares them with that document (check_commands, check_parser_options,
check_run_config) and lists the Python files of a tree (pipeline_files).
It also reads, from the SOURCE of every file of pipeline_files, the option words that stand as
text literals outside an `.add_argument(` call (hand_options) and the files that take `--json`
out of argv by hand (json_takers), and compares them with that document (check_hand_options).
It reads, from the SOURCE of every file of pipeline_files, the tables of status words and exit
codes whose name ends in `EXIT_CODES` (status_tables) and compares them with that document
(check_status), and it gives an object of five keys for a tree in ONE call (read_surface).
The gate tests call it.
The server never does: no module of mcp_server imports this one. It imports the standard library
only (no pipeline module, no other module of mcp_server) and reads a tree from a root path with
`ast`: nothing of the tree is imported or run, so a copy of the tree is read as the copy stands.

THE TOOL LISTING (the maintenance gate of the MCP door, part 2). mcp_server/tools_snapshot.json
(TOOLS_SNAPSHOT) is a file kept by hand that is to hold the `result` of the answer to
`tools/list`: ONE object with the ONE key `tools`, whose value is an array of tool objects; an
item is to hold every key the answer holds for that tool and no other. read_snapshot reads that
file of the tree under a root with `json` and gives the array. check_listing compares an array
of tool objects that its caller hands to it (a listing) with such an array and returns problem
texts; it opens no file. This module starts no server and takes no listing itself: the test
tests/test_gate_listing_gm52i.py takes a listing with `listing` or `table_listing` of
tests/_gate_listing.py and hands it to check_listing. The problem texts are written so that the
file can be brought up to date by hand from them: a listed value, a listed description and a
listed tool object stand in their problem text WHOLE, as JSON text (the forms: the docstring of
check_listing).

THE CHECK OF THE TOOL TIE (check_tie) returns problem texts and opens no file. Its arguments, its
rules Y-a to Y-g, the form of a problem and the kinds it raises stand in the docstring of
check_tie.

MANIFEST SECTIONS (SECTIONS): the names of the top-level keys of mcp_server/coverage.json, beside
`runner`, that belong to the gate. This module reads all five.
    manifest_commands          {"excluded": {item: reason},
                                "excluded_routes": {word: {route: reason}}}
    manifest_parser_options    {file: entry}, the file named as pipeline_files names it; an entry
                               has exactly one of three forms:
                                 {"runner_id": id, "reasons": {word: reason}}
                                 {"command": word, "words": [word, ...]}
                                 {"reason": reason}
    manifest_hand_options      {"pairs": {file: {function: {word: entry}}},
                                "json_takers": {file: {"for": [name, ...]} or {"reason": reason}},
                                "reasons": {id: {word: reason}}}
                               an entry of `pairs` has exactly ONE key, the class of the pair:
                                 {"parsed": [name, ...]}
                                 {"handed_on": text}
                                 {"text": text}
    manifest_run_config        {"tool": tool name or null,
                                "keys": {key: {"tables": [table id, ...]} or {"reason": reason}},
                                "tables": {table id: [name, ...] or {case: [name, ...]}}}
                               a key is a top-level key of the JSON run configuration; a table
                               id is `<file>:<NAME>`, the file named as pipeline_files names it
    manifest_status            {"tables": {table id: {"id": id} or {"reason": reason}},
                                "no_table": {id: code site}}
                               an id is an id of `runner.commands`; a code site is a text

THE ONE SOURCE of the command words: every text literal that the name `command` is compared with
inside the top-level function `main` of cli.py, by `==`, `in` or `not in`. With `==` the name
stands on either side and the other side is ONE text literal. With `in` / `not in` the name stands
on the left and the other side is a tuple, list or set display that holds text literals only.
cli.USAGE, cli.__doc__ and OPERATOR_MANUAL_FOR_AI.md are not read.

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

THE ONE SOURCE of the pairs that hand_options gives: every text node of a file of pipeline_files,
other than a text piece of an f-string, whose WHOLE text is an option word and that stands outside
an `.add_argument(` call. hand_options and json_takers read EVERY file of pipeline_files, whatever
its bytes hold: the reading of a file is made from the syntax tree of its bytes and is kept in the
process under those bytes.
A TEXT NODE is one `str` constant of the syntax tree; text literals that stand side by side are
the ONE node Python joins them into. The whole text of a text node is an OPTION WORD when it is
two dashes, one letter or digit (A to Z, a to z, 0 to 9), then letters, digits, `-` or `_` in any
number, then at most one closing `=`. Its WORD is that text without the closing `=`. A text
piece of an f-string is a `str` constant whose parent is a JoinedStr node, and hand_options does
not read such a constant. A bytes literal is no `str` constant and is not read. A text node
stands INSIDE an `.add_argument(` call when it is a part of the syntax subtree of a call whose
function is an attribute named `add_argument` (an argument given by position, the value of a
keyword, the receiver of the method); hand_options does not read such a node. This rule knows no
docstring: a text that is a statement of its own is read like any other text node. The FUNCTION
of a text node is the names of the `def`, `async def` and `class` statements it stands in,
outermost first, joined by a dot, or the text `module level` when it stands in none. A default
value, a decorator and an annotation of a `def` stand in that `def`. A lambda and a
comprehension have no name. A PAIR is (file, function, word), the file named as pipeline_files
names it; hand_options gives a pair once, however many text nodes give it.

RULE J (json_takers): the files that take `--json` out of argv by hand. A file of pipeline_files
is listed with the way `own` when hand_options gives a pair of the file whose word is `--json`.
A file other than core/json_stdout.py is listed with the way `helper` when it holds, at any
depth, an import statement of one of three forms: `import core.json_stdout`, with or without
`as`; `from core import json_stdout`, with or without `as`; `from core.json_stdout import ...`.

THE ONE SOURCE of a status table (status_tables): the value that ONE statement of the module body
of a file of pipeline_files gives a TABLE NAME. A table name is a name whose last ten characters
are `EXIT_CODES`, letter for letter. status_tables reads EVERY file of pipeline_files, whatever
its bytes hold: the reading of a file is made from the syntax tree of its bytes and is kept in the
process under those bytes. A file HOLDS a table name when it holds a BINDING of it (as said above,
in any scope). The table is read when the file holds exactly ONE binding of the name and that one
is a statement of the module body, `NAME = value` with one target or `NAME: annotation = value`;
the annotation is not read. Its value is a dict display with no entry written with `**`. Every key
is a text literal, or a name of which the file holds exactly ONE binding, a statement of the
module body of the form `NAME = "text"` with one target; no key text stands twice. Every code (the
value of a key) is a whole-number literal: an `int` constant that is no `bool`, written without a
sign. A dict display with no entry is a table of no word. In a file that holds `from ... import *`
no table is read. ONE exception is made before all of this: a file whose only binding of a table
name is an import alias holds no table of that name, and that is no error. A table is addressed by
its table id `<file>:<NAME>`, the file named as pipeline_files names it; status_tables gives
{table id: {status word: exit code}}.

WHAT CANNOT BE READ is a SurfaceError, never a shorter list. Its message names its kind in square
brackets, then the file the fault stands in (`the tree` or `the coverage document` where it is no
file) and, where the fault has one, the line of that file (`line N`). Kinds of the three readers
and of the four checks, of hand_options, json_takers and check_hand_options, and of
status_tables, check_status and read_surface (KINDS):
    missing             cli.py, a file of the tree that parser_options, hand_options, json_takers
                        or status_tables reads, or the file of a key table, cannot be opened; the
                        root is not a folder; a folder of the tree cannot be listed
    not parseable       cli.py, a file whose bytes hold the text `add_argument`, the file of a
                        key table, or any file of pipeline_files that hand_options, json_takers
                        or status_tables reads, is not Python source that the running interpreter
                        can parse
    no main             cli.py has no top-level function `main`
    main twice          cli.py has more than one top-level function `main`
    manifest            the six checks and check_tie only: the coverage document does not hold
                        what the check reads. check_commands: `runner.commands`,
                        `manifest_commands`, its `excluded` and its `excluded_routes`, each an
                        object. check_parser_options: `runner.commands`, `manifest_commands`, its
                        `excluded` and `manifest_parser_options`, each an object, and in every
                        entry of `runner.commands` an `argv` list whose items are texts or
                        objects, with a text under `word`, `option` or `joined` where an object
                        has that key. check_run_config: `runner.commands` and
                        `manifest_run_config`, each an object. check_command_links: `runner` and
                        its `commands`, each an object. check_hand_options: `runner.commands`,
                        `manifest_hand_options` and its `pairs`, its `json_takers` and its
                        `reasons`, each an object, and in every entry of `runner.commands` an
                        `argv` list as said for check_parser_options. check_status:
                        `runner.commands`, `manifest_status`, its `tables` and its `no_table`,
                        each an object. check_tie: `runner` and its `commands`, each an object,
                        and every entry of `commands` an object with a `tool` that is null or a
                        text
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
Kind of the status tables alone (STATUS_KINDS):
    status table        a table name whose table cannot be read as said above: the file binds the
                        name in more than one place, or once in a place that is no statement of
                        the two forms and no import alias (inside `if`, `try`, a `def` or a
                        `class`; a parameter; a `for` target; a `def` of that name); a statement
                        that gives the name no value; the file holds `from ... import *`; a
                        value that is no dict display (a call, a comprehension, a tuple, a name,
                        a sum); a dict entry written with `**`; a key that is no text literal
                        and no name bound as said above; a key text twice in the dict display; a
                        code that is a name, an expression, a signed number, a `bool`, a float
                        or a text. The message names the file and the NAME and, where the fault
                        lies in a key or in a code, that key or that code
Kinds of the tool listing alone (LISTING_KINDS). read_snapshot is no function of this module: it
stands in tests/_gate_listing.py, because it parses the snapshot with `json` and this module
imports `ast` and `os` alone, which tests/test_gate_parser_options_gm52f.py and
tests/test_gate_run_config_gm52h.py hold by literal. read_snapshot and check_listing give `where`
with each SurfaceError they raise, so the place in its message is the one said below and not the
default `cli.py`:
    tool listing        a listing could not be taken: raised by `listing` and `table_listing` of
                        tests/_gate_listing.py, with the root they were given as the place. Or
                        the array handed to check_listing as the listing is not an array of
                        objects each with a `name` that is a non-empty text, holds a name on two
                        items, or holds a value that is no JSON value, a number that is not
                        finite among them (the place: `the listing`)
    tool snapshot       read_snapshot: mcp_server/tools_snapshot.json of the root cannot be
                        opened, is not UTF-8 text, is not JSON or is not of the fixed form (the
                        docstring of read_snapshot); the place is the path of the file.
                        check_listing: the array handed to it as the snapshot fails the checks
                        it makes of the listing (the place: `the snapshot`). check_tie: the array
                        handed to it as `tools` fails the same checks, those of tools_fault (the
                        place: `the snapshot`)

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
    K-d  an entry whose `entry` is "cli", to which K-a gives no problem, and whose id is an item
         of `exempt`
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
    T-f  `tool` does not EQUAL the tool of the id `setup` in `runner.commands`: that tool where
         the id carries a text as its `tool`, null where it carries none or is absent. The
         section has no `tool`, null against a tool, a text against no tool, a text that is not
         that tool's name, a value that is neither: each ONE problem, which names both values.
         No rule per top-level key stands beside it: the whole run configuration is ONE
         parameter of the tool and the validator of the command is the one rule set, so there
         is no parameter per key to hold a key against
A key of the section other than `tool`, `keys` and `tables` is not read.

THE CHECK OF THE HAND OPTIONS (check_hand_options) returns problem texts; an empty list means the
gate is green. Every problem text begins with a place in single quotes and a colon: the file of
a pair or of an entry of `json_takers` (`'cli.py': ...`), `'runner.commands.<id>':` for a problem
of rule H-e about an id, or `'manifest_hand_options.reasons.<name>':` for a key of `reasons`
that is no id. A problem about a pair names its function between backticks and its word in
single quotes. A NAME is a text that command_words gives for the tree, or an id of
`runner.commands`. A WORD OF A TEMPLATE is as said for check_parser_options. A problem is:
    H-a  a pair of hand_options for which `pairs` holds no entry. Its text holds the two phrases
         `needs a class in manifest_hand_options` and `no command need have gained a word`: the
         check cannot tell a new test of a word from a word that moved into another function
    H-b  a file key of `pairs` whose value is no object or holds no function; a function key
         whose value is no object or holds no word; an entry of `pairs` for a pair that
         hand_options does not give
    H-c  an entry of `pairs` that is no object with exactly ONE key out of `parsed`,
         `handed_on` and `text`; a `parsed` that is not a non-empty list of names; a `handed_on`
         or a `text` that is not a text with at least one character that is not white space
    H-d  a file of json_takers that is no key of the section's `json_takers`; a key there that
         is no file of json_takers; an entry there that does not hold exactly one of `for` and
         `reason`; a `for` that is not a non-empty list of names; a `reason` that is not a text
         with at least one character that is not white space
    H-e  for an id of `runner.commands` and a word that a `parsed` entry gives for it (the entry
         names the id), or the word `--json` that a `for` entry gives for it (the entry names
         the id): the word is neither a word of the template of the id nor a key of the id in
         `reasons`; the word is both; the reason of the word is not a text with at least one
         character that is not white space. And: a key of `reasons` that is no id; an id of
         `reasons` whose value is no object; a word of an id in `reasons` that no `parsed` entry
         and no `for` entry gives for that id
A name of a `parsed` or of a `for` list that is no id of `runner.commands` is held to nothing by
H-e. An id of `reasons` that holds no word is no problem. A key of the section other than `pairs`,
`json_takers` and `reasons` is not read.

THE CHECK OF THE STATUS TABLES (check_status) returns problem texts; an empty list means the gate
is green. It reads the tables by the rules of status_tables; a SurfaceError of that reading is
not caught. Every problem text begins with ONE place in single quotes and a colon: the table id
for a problem of S-a or S-b (`'cli.py:STATUS_EXIT_CODES': ...`), the id of the command, or the
key of `no_table`, for a problem of S-c or S-d (`'status': ...`). A problem of S-d about a status
word holds the word in single quotes; a problem of S-b about an `id` holds the value found. A
TIE is an entry of the section's `tables` whose key is a table of status_tables, to which S-b
gives no problem and which holds an `id`: it ties the table to that id. A problem is:
    S-a  a table of status_tables that is no key of the section's `tables`; a key of the
         section's `tables` that is no table of status_tables
    S-b  an entry of the section's `tables` that is no object with exactly ONE key, `id` or
         `reason`; an `id` that is no text (a list, null, a number), or a text that is no id of
         `runner.commands`; a `reason` that is not a text with at least one character that is
         not white space
    S-c  an id of `runner.commands` that no tie names and that is no key of `no_table`; an id
         that a tie names and that is a key of `no_table`; an id that more than one tie names;
         a key of `no_table` that is no id of `runner.commands`; a value of `no_table` (the
         code site of its key) that is not a text with at least one character that is not white
         space
    S-d  for an id that a tie names: its entry in `runner.commands` is no object, or the
         `statuses` of the entry is missing or is no object (the id then has no other problem
         of S-d); a status of it that is no object or holds no `exit_code`; an `exit_code`
         that is no whole number (a `bool`, a float, a text, null); and, for each table tied
         to the id: a word of the table that the `statuses` do not hold; a word of the
         `statuses` that the table does not hold; a word of both whose `exit_code` is a whole
         number other than the code of the table
The `statuses` of an id that no tie names are not read.

THE ONE ENTRY (read_surface): ONE call with the root alone gives an object of five keys, each
what a reader of this module gives for that root: `commands` (command_words), `parser_options`
(parser_options), `hand_options` (an object of `pairs`, what hand_options gives, and
`json_takers`, what json_takers gives), `run_config` ({table id: what key_table gives} for every
id of RUN_CONFIG_TABLES) and `status` (status_tables). It reads no coverage document. A
SurfaceError of a reader is not caught: the call never gives an object of fewer keys.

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
  - The module names MATERIAL, CONSTRAINTS, LOADS, ANALYSIS, SYMMETRY_PLANE, VALIDATION,
    GRAVITY, (G7.1.2.a) CENTRIFUGAL and (G7.2.2.a) LOCAL_AXES of the run_config.py form are text
    literals of `getattr` calls (run.py:355-388; tools/presolve_check.py:88-94) and are not read.
  - The names PROJECT_NAME, DEFAULT_ELEMENT_SIZE and CURVATURE_ELEMENTS of a project_config.py
    stand inside the text that core/project_files.py:34-40 writes and are not read.
  - Hand-kept: which table stands under which top-level key; which validation case a flat table
    under `validation` belongs to; that the two tables of RUN_CONFIG_TOP_LEVEL are the lists of
    the top-level keys (tagging/setup_config.py:351).
  - RUN_CONFIG_TABLES is a hand-kept tuple of 18 table ids (16 before G7.2.2.a added the two of
    solving/local_axes_options.py; 14 before G7.1.2.a added the two of
    solving/centrifugal_options.py), the four of RUN_CONFIG_TOP_LEVEL and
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
  - A key of the section other than `tool`, `keys` and `tables`, or a key of an entry of `keys`
    other than `tables` and `reason`, gives no problem.
  - An entry of `keys` changed from `tables` to a `reason` that T-b accepts, with the table ids
    that it alone named taken out of the section's `tables`, leaves check_run_config green; so
    does such a `reason` under every top-level key together with an empty `tables`.
  - Which top-level key names a table id is held to nothing by check_run_config: an id added to the
    `tables` list of a second entry, or ids moved from one `tables` list to another so that no
    list is left empty, leave it green; this module holds no table of which key names which id.
  - A table id written twice in the `tables` list of one entry leaves check_run_config green.
  - In the suite, test_e3 of tests/test_gate_run_config_gm52h.py compares the section of the
    tree's coverage.json with literals of that file, among them the keys of the section, the keys
    of each entry of `keys`, the table ids of each entry and their count, and the keys of the
    section's `tables`; a caller of check_run_config that does not run that test has the rules
    T-a to T-f alone.
  - The gate holds the NAMES of a key table and not what a name is: the names of SYMMETRY_PLANES
    and of VALIDATION_CASES are value words of one key each (`symmetry_plane`; the `case` of a
    `validation` block), and so are those of UNITS of solving/centrifugal_options.py (the `unit`
    of a `centrifugal` block, written in that spelling; the block matches a unit without regard
    to letter case), and so are those of SYSTEM_TYPES of solving/local_axes_options.py (the `type`
    of one system of a `local_axes` block); those of ALLOWED_KEYS of that file are, for each type,
    the keys of one system of a `local_axes` block (whose own keys are the analyst's system names);
    those of KEYS_READ_BY_VALIDATOR are, for each of its cases, keys of the
    `validation` block that the validator of the case reads; those of REQUIRED_KEYS of
    solving/validation_block_options.py are, for each of its cases, keys without which that
    block is refused; those of the other tables of RUN_CONFIG_TABLES are keys that ONE object
    may hold without being refused as unknown: the top level, the block of `analysis`, of
    `gravity` or of `centrifugal`, one entry of `constraints`, one entry of `loads` of one `type`,
    or the `validation` block of some cases only.

ACCEPTED limits of hand_options, of json_takers and of check_hand_options, each a deliberate
non-action. Line numbers are those of commit de81db4.
  - L1. A word put together at run time is not seen: a text piece of an f-string (cli.py:1131,
    `f"--force {tag}"`), a sum of two texts.
  - L2. A second use of a word in a function that already holds it is not seen: a pair has no
    count of literals, of uses or of commands. The entry of the pair (cli.py, main, --json) names
    seven commands, and an eighth command that tests the word inside main leaves the gate green.
  - L3. Which words cli.py lets through to a child is not read: the `*remainder` that main puts
    into a word list (cli.py:4637, :4650, :4651, :4678, :4687, :4696, :4706, :4715, :4723, :4738)
    is a starred name and no text literal.
  - L4. The class of a pair is hand-kept: check_hand_options holds that an entry has its form,
    and the rule H-e, not that the class is true.
  - L5. Not seen: a word of one dash (`-h`, cli.py:4483); the bare `--`; a word joined to its
    value in one literal (`--scale=2`); a word tested by a beginning that is itself no option word
    (`startswith("-")`, among the lines cli.py:544, :1004, :1550, :1891; `startswith("--")`,
    cli.py:4462).
  - L6. A word bound to a name is a pair where the name is BOUND (run.py:908,
    core/json_stdout.py:17), not where the name is used; a name imported from another file is
    not followed.
  - L7. Rule J finds an import of core.json_stdout, not a use of it. It does not find
    `importlib`, a re-export, a literal taken from another module (`from run import JSON_FLAG`),
    a second helper module, a relative import, `from core import *`, or `import json_stdout`
    with core/ on the path.
  - L8. The scripts `fea` and `fea.bat` are no .py file and are not read. Two functions of one
    name in one file are one function.
  - L9. Hand-kept twice and held equal by nothing: the reasons of (run, --verbose), (tag, --tag)
    and (tag, --tag-edge) also stand under `manifest_parser_options` (coverage.json:261,
    :275-276), and the pairs (mesh, --json), (tag, --json) and (tagging.resolve, --json) also
    stand as TEMPLATE_WORDS_NO_PARSER of tests/test_gate_parser_options_gm52f.py:103.
  - L10. Which command or door a file of `json_takers` stands `for` is hand-kept, like a class.
  - L11. A key written twice in one object of coverage.json is not seen: json.loads keeps the
    last one.
  - The reading of a file is kept in the process under the bytes of the file, for as long as
    the process lives, and is never dropped.

ACCEPTED limits of status_tables and of check_status, each a deliberate non-action.
  - An exit code that stands only in prose is not read, and neither is a status word there. The
    docstrings at the head of run.py, of tools/mesh_cli.py, of tools/presolve_check.py and of
    tools/reaction_probe.py and the text `USAGE` of cli.py state exit codes as prose: a number or
    a word added there, changed or taken out is seen by no check of this module.
  - The status words of an id that the section marks in `no_table` are compared with nothing in
    the code. The section marks `list` (its words are written in `list_json` of cli.py), `summary`
    (in `summary_json` and `main` of cli.py) and `reaction` (in `_refused` and `probe` of
    tools/reaction_probe.py, the exit code in `main` of that file from the constants `EXIT_OK` and
    `EXIT_REFUSED`): a word or a code changed at one of these sites leaves check_status green.
  - The status words of `fea check --json` stand in no table that status_tables reads and in no
    entry of `runner.commands` (`check` is no id): they are written in `_main_json` and
    `_check_body` of tools/check_solver_determinism.py and, for the refusals made before that tool
    is started, in `main` of cli.py.
  - An exit code that is a constant or a return literal, and no pair of a table, is not read:
    among them `EXIT_OK`, `EXIT_REFUSED` and `EXIT_USAGE` of tools/reaction_probe.py,
    `EXIT_CODE_RESOURCE_STOP` of core/resource_policy.py, the constants of cli.py whose names
    begin with `STEP_EXIT_`, the code that `list_json` of cli.py works out, the numbers that
    `main` of cli.py returns, and the numbers written beside the status words in `_main_json` and
    `_check_body` of tools/check_solver_determinism.py.
  - A table or a list of status words or of exit codes whose name does not end in `EXIT_CODES` is
    not read by status_tables: among them `STATUS_WORD` of postprocessing/run_summary.py,
    `STATUS_WORDS` of core/run_json.py, `ENVELOPE_WORDS` of mcp_server/coverage.py and `STATUSES`
    of mcp_server/envelope.py. A new one under such a name leaves check_status green.
  - The `envelope` word of a status is not compared with the code: check_status reads the
    `exit_code` of a status and no other key of it, and a table that status_tables reads gives a
    status word one whole number and nothing else. `_check_command` of mcp_server/coverage.py
    refuses an envelope word that is no item of `ENVELOPE_WORDS`.
  - A table is read as its ONE binding gives it: a change made after the binding through a
    subscript or by a method call is not seen. Not seen either: a table bound in none of the forms
    of a BINDING (`globals()[...] = ...`, `setattr`, an attribute assigned from another module),
    and a table that reaches a file by an import: an import alias that is the file's only binding
    of such a name is no table of that file and no error, so a table imported from a file that
    pipeline_files does not give is read nowhere.
  - An ending of a command that writes no body has no status word and is not read: for example
    `main` of cli.py returns 2 with a usage line and no JSON object for `reaction` and for
    `presolve-check` when the run is left out, also when `--json` was typed.
  - Hand-kept: which table an id is tied to, the code site of an id of `no_table`, and every
    reason. check_status compares the `statuses` of a tied id with the table the section names for
    it; that the command of the id takes its codes from that table is not read, and a code site is
    held to be a non-empty text, not to exist.
  - check_status is green on two wrong states of the section: the ties of two ids exchanged
    between two tables that hold the same pairs (at commit 59c0534 `STATUS_EXIT_CODES` of cli.py
    and `PICK_EXIT_CODES` of core/tagging_json.py hold the same four pairs), and a table given a
    reason while its id is moved to `no_table` with a non-empty code site. In the suite
    tests/test_gate_status_gm52a.py holds the seven ties and the three ids of `no_table` by
    literals of its own, so a caller of check_status that does not run that test has the rules of
    the check alone.
  - A key of the section other than `tables` and `no_table` is not read.
  - The reading that status_tables makes of a file is kept in the process under the bytes of the
    file, for as long as the process lives, and is never dropped.

ACCEPTED limits of part 1 as a whole, each a deliberate non-action.
  - The interactive menu (the bare `fea`) is not read as a menu: what its screens offer stands as
    text literals in option lists and in compares of the name `action`, in cli.py among others in
    the functions `interactive`, `project_menu`, `run_menu`, `setup_menu`, `_project_action` and
    `_run_action`. No reader of this module gives the entries of a menu screen, and no check
    compares them with coverage.json.
  - What the code does with a word is not read: a change of the meaning of a command word, of an
    option word, of a key name or of a status word is seen by no check of this module as long as
    what the readers give stays as it is (for example another effect of a command, another default
    or another type of value of an option, another condition under which a status word is given).
  - The keys of a `--json` body (the output shape) are not read: they are written in the functions
    that build a body, among them `build_body` of core/run_json.py and of core/mesh_json.py,
    `build_pick_body` and `build_resolve_body` of core/tagging_json.py, `list_json`,
    `_status_body`, `_materials_body`, `_json_refusal` and `summary_json` of cli.py, `_result` of
    tools/presolve_check.py, `_refused` and `probe` of tools/reaction_probe.py and `_main_json` of
    tools/check_solver_determinism.py. Of a body coverage.json names, for an id, the status key,
    the exit-code key and the `path_keys`, and no check of this module compares these with the
    code.
  - The keys of the criteria object of `tagging.resolve` are not read: they are the texts of
    `_COMMON_CRITERIA_KEYS` and the two texts that `_direction_key` returns, which `criteria_keys`
    joins (all of tagging/resolve.py). coverage.json holds no list of them: the parameter
    `criteria` of that id has the type `json_object`.
  - read_surface gives, as the key tables, those whose id stands in `RUN_CONFIG_TABLES` and no
    other; no check of this module holds that this tuple names every table id of
    `manifest_run_config`.

ACCEPTED limits of the tool listing (read_snapshot, check_listing and the test that calls them),
each a deliberate non-action.
  - A tool that answers differently behind an unchanged listing is not seen: check_listing
    compares what `tools/list` shows and nothing of what `call` of mcp_server/tools.py,
    `call_tool` of `FeaServer` or the body of `server_info` in `build_server` (both of
    mcp_server/server.py) give as an answer.
  - A description that no longer says what its schema says is not seen: check_listing holds each
    text of `DESCRIPTIONS` of mcp_server/tools.py against the text of the snapshot and never
    against what `input_schema` of that file lists for the same tool.
  - check_listing sees ONE tree and not a change: when mcp_server/tools_snapshot.json
    (`TOOLS_SNAPSHOT`) is brought up to date from the message with no reading of what changed, the
    check is green, whatever the change was.
  - A value the SDK makes is held as the installed SDK made it: the `inputSchema` and the
    `description` of `server_info` (the decorated function of `build_server` in
    mcp_server/server.py) are made by mcp and pydantic (1.30.0 and 2.14.4 when this was written),
    Docs_README/How_to_setup/requirements.txt pins mcp and not pydantic, and with another pydantic, or with a start
    that drops docstrings (`python -OO`: not run), the same tree may list another object and the
    check is then red with no change of the tree.
  - Nothing of the answer to `initialize` (among it the server name, `SERVER_NAME` of
    mcp_server/server.py, the versions and the capabilities) and nothing of resources or prompts
    is held: the snapshot holds the `result` of `tools/list` alone.
  - The runner's own type of a parameter is not shown and so not held: `_SCHEMA_OF` of
    mcp_server/tools.py gives the types `project`, `run` and `tag_name` the same schema, and
    `input_schema` of that file reads the `parameters` of a command's entry of
    mcp_server/coverage.json alone, so `argv`, `exclusive`, `statuses` and `timeout_s` of the
    entry can change with the listing unchanged.
  - The key order inside an object and the white space of mcp_server/tools_snapshot.json are not
    held: read_snapshot parses the text and check_listing compares objects key by key in any
    order, while the order of `tools` and of every array IS held.
  - The tool names, a count of tools and the input schemas also stand by literal in tests that are
    hand copies and are not read here, among them `TOOL_COMMANDS`, `LISTED` and `SCHEMAS` of
    tests/test_mcp_tools_gm22b.py, `TOOLS_BEFORE` of tests/test_status_json_gm22d.py and of
    tests/test_materials_json_gm22e.py, and literals of tests/test_mcp_server_gm12c.py,
    tests/test_mcp_runner_gm22a.py and tests/test_gate_commands_gm52e.py: a leaf that adds or
    changes a tool brings up to date the snapshot AND these.
  - A row of tests/test_gate_listing_gm52i.py that takes its listing through `table_listing` of
    tests/_gate_listing.py starts no server: that a server SHOWS the pipeline tools as
    `tool_table` of mcp_server/tools.py gives them rests, for such a row, on the ONE test that
    holds `listing` equal to `table_listing` on an unchanged copy and on the unchanged bytes of
    mcp_server/server.py, and is not taken from a server of that row's copy.

ACCEPTED limits of the tool tie (check_tie and the test that calls it,
tests/test_gate_tie_gm52j.py), each a deliberate non-action.
  - Y1. The never-a-tool ROUTES are not held on the listed side: check_tie takes the never-a-tool
    words as its argument `never_words` and has no argument for a route, and a route is a pair
    (word, route) of `NEVER_ROUTES` of tests/test_gate_commands_gm52e.py, which is neither an id
    of `runner.commands` nor a tool name. The rules R-f and R-g of check_commands hold the routes
    against `manifest_commands.excluded_routes`.
  - Y2. check_tie sees ONE state of two parsed documents and not a change: that
    mcp_server/tools_snapshot.json and mcp_server/coverage.json were changed in the same commit is
    not held, and a tool added to the snapshot together with an id of `runner.commands` whose
    `tool` it is, the id no word of `never_words`, leaves the check green with no reading of what
    changed (row P5 of the test).
  - Y3. The never-a-tool words are hand-kept: rule Y-g applies the words handed to check_tie as
    `never_words` (row E1 of the test hands in `NEVER_WORDS` of
    tests/test_gate_commands_gm52e.py), and of an entry of `runner.commands` check_tie reads the
    `tool` and no other key, so not `writes`: an id that is no word of that list, whose command
    can delete, rename or open a window, is tied to a tool of the snapshot with no problem of rule
    Y-g (row L2 of the test leaves each entry its `tool` alone and is green).
  - Y4. The tool tie holds NAMES: check_tie compares the `name` of a tool object with the `tool`
    of an entry, and the other keys of a tool object are read by the form rule (tools_fault)
    alone. What a tool shows is held by check_listing; what a tool answers is not read by
    check_tie, and neither is that the tool runs the command of the id whose `tool` it is: that
    link is made in mcp_server/tools.py (`tool_table`, `call`) (row L1 of the test).
  - Y5. The server's own tools are hand-kept: check_tie applies the mapping handed to it as `own`
    (row E1 of the test hands in `OWN` of tests/test_gate_tie_gm52j.py) and holds of an item that
    it is a tool of the snapshot (Y-e), that, when it is one, it is the tool of no id (Y-b) and
    that its reason is a text with at least one character that is not white space (Y-f). That the
    item is a tool the server's own code makes (when this was written: `server_info`, the function
    that `build_server` of mcp_server/server.py registers with the decorator), and that its reason
    is true, is not read: a tool of the snapshot with no id that is written into the mapping with
    such a reason is green (row P5c of the test).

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
STATUS_KINDS = ("status table",)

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
CENTRIFUGAL_OPTIONS_FILE = "solving/centrifugal_options.py"     # G7.1.2.a
LOCAL_AXES_OPTIONS_FILE = "solving/local_axes_options.py"       # G7.2.2.a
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
    f"{CENTRIFUGAL_OPTIONS_FILE}:ALLOWED_KEYS", f"{CENTRIFUGAL_OPTIONS_FILE}:UNITS",
    f"{LOCAL_AXES_OPTIONS_FILE}:ALLOWED_KEYS", f"{LOCAL_AXES_OPTIONS_FILE}:SYSTEM_TYPES",
)
TABLE_ID_COLON = ":"
SETUP_ID = "setup"                   # the id of runner.commands the field `tool` is held against
KEYS = "keys"
TABLES = "tables"
FROZENSET = "frozenset"

# The hand options (hand_options, json_takers, check_hand_options).
HAND_PAIRS = "pairs"
HAND_TAKERS = "json_takers"
HAND_CLASSES = ("parsed", "handed_on", "text")       # the one key of an entry of `pairs`
TAKER_FOR = "for"
TAKER_WAYS = ("own", "helper")                       # the two ways of rule J
MODULE_LEVEL = "module level"                        # it holds a blank: no function name equals it
JSON_WORD = OPTION_PREFIX * 2 + "json"               # joined here, so that this file holds no pair of its own
JSON_HELPER_FILE = "core/json_stdout.py"
JSON_HELPER_MODULE = "core.json_stdout"
NEEDS_CLASS = f"needs a class in {SECTIONS[2]}"      # the two fixed phrases of rule H-a
NO_NEW_WORD = "no command need have gained a word"

# The status tables (status_tables, check_status) and the one entry (read_surface).
TABLE_NAME_END = "EXIT_CODES"                        # the last ten characters of a table name
NO_TABLE = "no_table"
TIE_ID = "id"
STATUSES = "statuses"
EXIT_CODE = "exit_code"
SURFACE_PARTS = ("commands", "parser_options", "hand_options", "run_config", "status")

# The tool listing and its snapshot.
TOOLS_SNAPSHOT = "mcp_server/tools_snapshot.json"
LISTING_KINDS = ("tool listing", "tool snapshot")
TOOL_NAME = "name"
TOOL_DESCRIPTION = "description"
LISTING_PLACE = "the listing"                        # `where` of a fault of an array handed to check_listing
SNAPSHOT_PLACE = "the snapshot"
ABSENT = "absent"                                    # the fixed word of a side that lacks a key
LISTED_ONLY = "listed and not in the snapshot"       # the fixed phrases of a tool that stands on one side
SNAPSHOT_ONLY = "in the snapshot and not listed"
ORDER_START = "order:"                               # the beginning of the one problem of order

_OPERATORS = {ast.Eq: "==", ast.In: "in", ast.NotIn: "not in"}
_MATCH = getattr(ast, "Match", None)     # absent below Python 3.10
_OPTION_CALL_BYTES = OPTION_CALL.encode("ascii")
_NAME_FIELDS = ("name", "rest")          # def, class, `except ... as`, a match capture, a type parameter
_ARGUMENT_FORMS = {ast.Starred: "a starred item", ast.JoinedStr: "an f-string",
                   ast.Constant: "a literal that is no text"}
_DISPLAYS = (ast.Tuple, ast.List, ast.Set)
_ITEM_FORMS = {ast.Starred: "a starred item", ast.JoinedStr: "an f-string", ast.Name: "a name",
               ast.Constant: "a literal that is no text"}
_WORD_FIRST = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
_WORD_REST = _WORD_FIRST | frozenset("-_")
_NAMED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_HAND_READINGS = {}      # {the bytes of a file: its reading}; see _hand_reading
_VALUE_FORMS = {ast.Call: "a call", ast.DictComp: "a comprehension", ast.Tuple: "a tuple",
                ast.Name: "a name", ast.BinOp: "a sum or another expression of two sides"}
_STATUS_READINGS = {}    # {the bytes of a file: its reading}; see _status_reading


class SurfaceError(Exception):
    """The surface cannot be read as the rules of this module require. `kind` is one of KINDS,
    OPTION_KINDS, TABLE_KINDS, STATUS_KINDS or LISTING_KINDS; `line` is a line of the file the
    message names, or None when the fault has no line. hand_options, json_takers and
    check_hand_options raise kinds of KINDS only: they have no kind of their own. status_tables
    and check_status raise kinds of KINDS and the kind of STATUS_KINDS; read_surface catches no
    SurfaceError of the functions it calls. read_snapshot and check_listing raise the kinds of
    LISTING_KINDS and no other; the kind "tool listing" is also raised by `listing` and
    `table_listing` of tests/_gate_listing.py, which this module does not import."""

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
    to K-d stand at the head of this module; the problems come in the sorted order of the ids, at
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
            elif name in held:                                                      # K-d
                problem(name, "its `entry` is \"cli\" and the id is an exempt item")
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
    wanted = setup_tool if type(setup_tool) is str else None
    table = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}"

    def shown(value) -> str:
        return "null" if value is None else repr(value)

    beside = (f"no id '{SETUP_ID}'" if SETUP_ID not in commands
              else f"the id '{SETUP_ID}' with no tool" if wanted is None
              else f"the id '{SETUP_ID}' with the tool '{wanted}'")
    # The whole run configuration is ONE parameter of the tool (the validator is the one rule
    # set), so the field is held against the tool's name and no top-level key against a parameter.
    if TOOL_FIELD not in section:
        problem(TOOL_FIELD, f"{place} has no `{TOOL_FIELD}` and it must be {shown(wanted)} ({table} "
                            f"holds {beside})")
    elif type(section[TOOL_FIELD]) is not type(wanted) or section[TOOL_FIELD] != wanted:
        problem(TOOL_FIELD, f"it is {shown(section[TOOL_FIELD])} and it must be {shown(wanted)} "
                            f"({table} holds {beside})")
    return problems


# ------------------------------------------------------------------------------ the hand options
def _hand_word(text: str):
    """The WORD of a text that is an option word by the form rule (the head of this module), or
    None when the text is none: two dashes, one letter or digit, then letters, digits, `-` or `_`
    in any number, then at most one closing `=`, which is cut."""
    body = text[:-1] if text.endswith("=") else text
    if len(body) < 3 or body[:2] != OPTION_PREFIX * 2 or body[2] not in _WORD_FIRST:
        return None
    for character in body[3:]:
        if character not in _WORD_REST:
            return None
    return body


def _is_helper_import(node) -> bool:
    """Whether an Import or ImportFrom node has one of the three forms of rule J-helper (the head
    of this module)."""
    if isinstance(node, ast.Import):
        return any(alias.name == JSON_HELPER_MODULE for alias in node.names)
    if node.level:
        return False
    package, _, module = JSON_HELPER_MODULE.rpartition(".")
    if node.module == JSON_HELPER_MODULE:
        return True
    return node.module == package and any(alias.name == module for alias in node.names)


def _hand_reading(source: bytes) -> tuple:
    """(pairs, helper) of ONE file, from its bytes alone. `pairs` is the sorted tuple of the
    (function, word) the form rule gives for these bytes; `helper` is whether they hold an import
    of rule J-helper. The value is kept in _HAND_READINGS under the bytes themselves and is
    immutable. The name of the file is not known here. Bytes that cannot be parsed raise the
    error of ast.parse, and nothing is kept for them."""
    kept = _HAND_READINGS.get(source)
    if kept is not None:
        return kept
    tree = ast.parse(source)
    pairs = set()
    helper = False
    stack = [(tree, (), False)]
    while stack:
        node, names, inside = stack.pop()
        if isinstance(node, ast.Constant):
            if not inside and type(node.value) is str:
                word = _hand_word(node.value)
                if word is not None:
                    pairs.add((".".join(names) if names else MODULE_LEVEL, word))
            continue
        if isinstance(node, ast.JoinedStr):
            for part in node.values:         # a text piece of the f-string is a Constant here: not read
                if not isinstance(part, ast.Constant):
                    stack.append((part, names, inside))
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            helper = helper or _is_helper_import(node)
            continue
        if isinstance(node, _NAMED_SCOPES):
            names = names + (node.name,)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == OPTION_CALL):
            inside = True
        for child in ast.iter_child_nodes(node):
            stack.append((child, names, inside))
    kept = (tuple(sorted(pairs)), helper)
    _HAND_READINGS[source] = kept
    return kept


def _hand_readings(root) -> list:
    """[(file, pairs, helper)] with the value of _hand_reading for EVERY file of
    pipeline_files(root), in its order. Raises SurfaceError (missing, not parseable) with the file
    as its place for a file that cannot be opened or parsed: no file is left out."""
    top = os.fspath(root)
    readings = []
    for name in pipeline_files(root):
        path = os.path.join(top, *name.split("/"))
        try:
            # WINDOWS-UNTESTED [W-068]: every file is read as bytes and parsed as bytes, and its reading is kept under those bytes, so a file checked out with CRLF line endings is assumed to give the same text literals and the same pairs as the LF file, and the forward-slash name of pipeline_files is assumed to open the same file once it is joined to the root piece by piece | RISK: LOW | VERIFY: on Windows hand_options(<the fea_pipeline folder>) and json_takers(<the fea_pipeline folder>) return the same pairs and the same files as on macOS for the same commit
            with open(path, "rb") as handle:
                source = handle.read()
        except OSError as error:
            raise SurfaceError("missing", f"the file cannot be opened ({error})", where=name) from None
        try:
            pairs, helper = _hand_reading(source)
        except (SyntaxError, ValueError) as error:
            raise SurfaceError("not parseable", f"the file cannot be parsed by this interpreter ({error})",
                               getattr(error, "lineno", None), where=name) from None
        readings.append((name, pairs, helper))
    return readings


def _takers_of(readings: list) -> dict:
    """Rule J on the value of _hand_readings: {file: list of its ways, in the order of TAKER_WAYS}."""
    found = {}
    for name, pairs, helper in readings:
        ways = []
        if any(word == JSON_WORD for _, word in pairs):
            ways.append(TAKER_WAYS[0])
        if helper and name != JSON_HELPER_FILE:
            ways.append(TAKER_WAYS[1])
        if ways:
            found[name] = ways
    return found


def hand_options(root) -> list:
    """The pairs (file, function, word) of the option words that stand as text literals outside
    an `.add_argument(` call, read from the source of EVERY file of pipeline_files(root): a sorted
    list of tuples of three texts, each pair once. `file` is named as pipeline_files names it;
    `function` is the names of the `def` and `class` statements around the literal, outermost
    first, joined by a dot, or the text MODULE_LEVEL; `word` is the literal without its closing
    `=`. The form rule stands at the head of this module. Raises SurfaceError (missing, not
    parseable) with the file as its place: never a shorter list."""
    return [(name, function, word) for name, pairs, _ in _hand_readings(root) for function, word in pairs]


def json_takers(root) -> dict:
    """{file: list of ways} for every file of pipeline_files(root) that rule J lists (the head of
    this module): the way "own" when hand_options gives a pair of the file whose word is `--json`,
    the way "helper" when the file, other than core/json_stdout.py itself, holds an import of the
    module core.json_stdout or of a name out of it. A file with both ways holds both, "own"
    first. Raises SurfaceError (missing, not parseable) with the file as its place."""
    return _takers_of(_hand_readings(root))


def _hand_names(value, names: set):
    """None when `value` is a non-empty list of texts that are all in `names`; else the text of
    the fault."""
    if type(value) is not list or not value:
        return "is not a non-empty list of names"
    if any(type(item) is not str for item in value):
        return "holds an item that is no text"
    unknown = sorted({item for item in value if item not in names})
    if unknown:
        return (f"names {_quoted(unknown)}: no command word of {CLI_FILE} and no id of "
                f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    return None


def _hand_entry_fault(entry, names: set):
    """None when an entry of `pairs` has the form of rule H-c; else the text of the fault."""
    if type(entry) is not dict:
        return "its entry is not an object"
    if len(entry) != 1 or next(iter(entry)) not in HAND_CLASSES:
        return "its entry does not hold exactly ONE key that is one of the class words " + _quoted(HAND_CLASSES)
    key, value = next(iter(entry.items()))
    if key == HAND_CLASSES[0]:
        fault = _hand_names(value, names)
        return None if fault is None else f"the `{key}` of its entry {fault}"
    if not _is_reason(value):
        return f"the `{key}` of its entry is not a non-empty text"
    return None


def check_hand_options(root, document) -> list:
    """The problems of the hand options against the coverage document; [] = the gate is green.

    root      the tree that hand_options, json_takers and command_words read
    document  the parsed coverage.json (`runner.commands` and `manifest_hand_options` are read)

    Each problem text begins as the head of this module says. The rules H-a to H-e stand there;
    the problems come in the order of the rules. Raises SurfaceError (manifest) when the document
    does not hold what the check reads, the SurfaceError (missing, not parseable) of the reading
    of the tree, and every SurfaceError of command_words."""
    table = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}"
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS, table)
    place = SECTIONS[2]
    section = _object_of(document, place, place)
    held = _object_of(section, HAND_PAIRS, f"{place}.{HAND_PAIRS}")
    takers = _object_of(section, HAND_TAKERS, f"{place}.{HAND_TAKERS}")
    reasons = _object_of(section, REASONS, f"{place}.{REASONS}")
    templates = {name: _template_words(name, entry) for name, entry in commands.items()}
    readings = _hand_readings(root)
    names = set(command_words(root)) | set(commands)
    listed = [(name, function, word) for name, pairs, _ in readings for function, word in pairs]
    found = _takers_of(readings)
    problems = []

    def problem(start: str, text: str) -> None:
        problems.append(f"'{start}': {text}")

    for file, function, word in listed:                                              # H-a
        functions = held.get(file)
        words = functions.get(function) if type(functions) is dict else None
        if type(words) is not dict or word not in words:
            problem(file, f"`{function}` holds the option word '{word}' outside an `.{OPTION_CALL}(` call "
                          f"and {place}.{HAND_PAIRS} has no entry for the pair: the pair {NEEDS_CLASS}, "
                          f"and {NO_NEW_WORD} (the reader cannot tell a new test of a word from a word "
                          "that moved into another function)")
    known = set(listed)                                                              # H-b
    entries = []
    for file in sorted(held):
        functions = held[file]
        if type(functions) is not dict or not functions:
            problem(file, f"its entry in {place}.{HAND_PAIRS} is not an object that holds at least one "
                          "function")
            continue
        for function in sorted(functions):
            words = functions[function]
            if type(words) is not dict or not words:
                problem(file, f"the entry of `{function}` in {place}.{HAND_PAIRS} is not an object that "
                              "holds at least one word")
                continue
            for word in sorted(words):
                entries.append((file, function, word, words[word]))
                if (file, function, word) not in known:
                    problem(file, f"{place}.{HAND_PAIRS} holds the pair of `{function}` and '{word}', and "
                                  "the reader lists no such pair")
    givers = {}                                                                      # H-c
    for file, function, word, entry in entries:
        fault = _hand_entry_fault(entry, names)
        if fault is not None:
            problem(file, f"the pair of `{function}` and '{word}' in {place}.{HAND_PAIRS}: {fault}")
        elif HAND_CLASSES[0] in entry:
            for name in entry[HAND_CLASSES[0]]:
                if name in commands:
                    givers.setdefault((name, word), set()).add(f"`{function}` of {file}")
    for file in sorted(found):                                                       # H-d
        if file not in takers:
            problem(file, f"rule J lists it (by the way {_quoted(found[file])}) and it has no entry in "
                          f"{place}.{HAND_TAKERS}")
    for file in sorted(takers):
        if file not in found:
            problem(file, f"an entry of {place}.{HAND_TAKERS} for a file that rule J does not list")
        entry = takers[file]
        keys = sorted(entry) if type(entry) is dict else None
        if keys == [TAKER_FOR]:
            fault = _hand_names(entry[TAKER_FOR], names)
            if fault is not None:
                problem(file, f"the `{TAKER_FOR}` of its entry in {place}.{HAND_TAKERS} {fault}")
            else:
                for name in entry[TAKER_FOR]:
                    if name in commands:
                        givers.setdefault((name, JSON_WORD), set()).add(f"the taker {file}")
        elif keys == [REASON]:
            if not _is_reason(entry[REASON]):
                problem(file, f"its reason in {place}.{HAND_TAKERS} is not a non-empty text")
        else:
            problem(file, f"its entry in {place}.{HAND_TAKERS} does not hold exactly one of `{TAKER_FOR}` "
                          f"and `{REASON}`")
    for identifier, word in sorted(givers):                                          # H-e
        entry = reasons.get(identifier)
        has_key = type(entry) is dict and word in entry
        by = "the word is given by " + ", ".join(sorted(givers[(identifier, word)]))
        if word in templates[identifier]:
            if has_key:
                problem(f"{table}.{identifier}", f"'{word}' is a word of its argv template and a key of "
                                                 f"{place}.{REASONS}.{identifier}: it stands in one of the "
                                                 f"two only ({by})")
        elif not has_key:
            problem(f"{table}.{identifier}", f"'{word}' is neither a word of its argv template nor a key of "
                                             f"{place}.{REASONS}.{identifier} ({by})")
        elif not _is_reason(entry[word]):
            problem(f"{table}.{identifier}", f"the reason of '{word}' in {place}.{REASONS}.{identifier} is "
                                             f"not a non-empty text ({by})")
    for identifier in sorted(reasons):
        entry = reasons[identifier]
        if identifier not in commands:
            problem(f"{place}.{REASONS}.{identifier}", f"a key of {place}.{REASONS} that is no id of {table}")
        elif type(entry) is not dict:
            problem(f"{table}.{identifier}", f"its entry in {place}.{REASONS} is not an object of words")
        else:
            for word in sorted(entry):
                if (identifier, word) not in givers:
                    problem(f"{table}.{identifier}", f"'{word}' is a key of {place}.{REASONS}.{identifier}, and "
                                                     f"no `{HAND_CLASSES[0]}` entry of {place}.{HAND_PAIRS} and "
                                                     f"no `{TAKER_FOR}` entry of {place}.{HAND_TAKERS} gives the "
                                                     "word for this id")
    return problems


# ------------------------------------------------------------------------------ the status tables
def _code_form(node) -> str:
    """What a code of a status table is when it is no whole-number literal written without a
    sign."""
    if isinstance(node, ast.Constant):
        if type(node.value) is bool:
            return "a `bool`"
        if type(node.value) is float:
            return "a float"
        if type(node.value) is str:
            return "a text"
        return "a literal that is no whole number"
    if isinstance(node, ast.Name):
        return "a name"
    if isinstance(node, ast.UnaryOp):
        return "a signed number or another expression of one side"
    return "an expression"


def _status_record(tree: ast.Module, counts: dict, star: bool, texts: dict, name: str):
    """(pairs, fault, line) of ONE table name that the file binds, by the form rule at the head
    of this module, or None when the file's only binding of the name is an import alias. `pairs`
    is the tuple of the (word, code) of the table in the order of its dict display, and `fault`
    is then None; or `pairs` is None and `fault` is the text of what cannot be read. `line` is
    the line of the statement of the table, or None where the fault has no such statement.
    `counts` and `star` are the two values of _bindings for the file, `texts` the value of
    _module_texts for it."""
    statements = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            target = node.targets[0] if len(node.targets) == 1 else None
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if isinstance(target, ast.Name) and target.id == name:
            statements.append(node)
    if counts[name] == 1 and not statements:
        for node in ast.walk(tree):
            if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == name:
                return None
        return None, ("its one binding is no statement of the module body of the form "
                      "`NAME = value` with one target or `NAME: annotation = value`"), None
    if star:
        return None, "the file holds `from ... import *`, which can bind any name", None
    if counts[name] > 1:
        return None, "the file binds the name in more than one place", None
    line, value = statements[0].lineno, statements[0].value
    if value is None:
        return None, "its statement gives it no value", line
    if not isinstance(value, ast.Dict):
        form = _VALUE_FORMS.get(type(value), "an expression")
        return None, f"its value is {form}, not a dict display", line
    pairs = []
    for key, item in zip(value.keys, value.values):
        if key is None:
            return None, "an entry of its dict display is written with `**`", line
        if _is_text(key):
            word = key.value
        elif isinstance(key, ast.Name):
            count = counts.get(key.id, 0)
            if count == 1 and key.id in texts:
                word = texts[key.id]
            else:
                if count == 0:
                    reason = "the file does not bind it"
                elif count > 1:
                    reason = "the file binds it in more than one place"
                else:
                    reason = ("its one binding is no statement of the module body of the form "
                              "`NAME = \"text\"` with one target")
                return None, f"the name `{key.id}` that stands as a key cannot be read: {reason}", line
        else:
            return None, (f"the key `{ast.unparse(key)}` of its dict display is neither a text literal "
                          "nor a name"), line
        if any(word == held for held, _ in pairs):
            return None, f"the key text '{word}' stands twice in its dict display", line
        if not (isinstance(item, ast.Constant) and type(item.value) is int):
            return None, (f"the code `{ast.unparse(item)}` of the key '{word}' is {_code_form(item)}, "
                          "not a whole-number literal written without a sign"), line
        pairs.append((word, item.value))
    return tuple(pairs), None, line


def _status_reading(source: bytes) -> tuple:
    """The status tables of ONE file, from its bytes alone: a tuple of records
    (NAME, pairs, fault, line), in the sorted order of the names, one for every table name that
    the bytes bind other than by one import alias alone; `pairs`, `fault` and `line` are as
    _status_record gives them. The value is kept in _STATUS_READINGS under the bytes themselves;
    it holds tuples, texts, whole numbers and None, and no dict and no list. The name of the file
    is not known here. Bytes that cannot be parsed raise the error of ast.parse, and nothing is
    kept for them."""
    kept = _STATUS_READINGS.get(source)
    if kept is not None:
        return kept
    tree = ast.parse(source)
    counts, star = _bindings(tree)
    names = sorted(name for name in counts if name.endswith(TABLE_NAME_END))
    records = []
    if names:
        texts = _module_texts(tree)
        for name in names:
            record = _status_record(tree, counts, star, texts, name)
            if record is not None:
                records.append((name, *record))
    kept = tuple(records)
    _STATUS_READINGS[source] = kept
    return kept


def _status_readings(root) -> list:
    """[(file, records)] with the value of _status_reading for EVERY file of
    pipeline_files(root), in its order. Raises SurfaceError (missing, not parseable) with the file
    as its place for a file that cannot be opened or parsed: no file is left out."""
    top = os.fspath(root)
    readings = []
    for name in pipeline_files(root):
        path = os.path.join(top, *name.split("/"))
        try:
            # WINDOWS-UNTESTED [W-070]: every file is read as bytes and parsed as bytes, and its reading is kept under those bytes, so a file checked out with CRLF line endings is assumed to give the same tables and the same line numbers as the LF file, and the forward-slash name of pipeline_files is assumed to open the same file once it is joined to the root piece by piece | RISK: LOW | VERIFY: on Windows status_tables(<the fea_pipeline folder>) returns the same table ids, words and codes as on macOS for the same commit
            with open(path, "rb") as handle:
                source = handle.read()
        except OSError as error:
            raise SurfaceError("missing", f"the file cannot be opened ({error})", where=name) from None
        try:
            records = _status_reading(source)
        except (SyntaxError, ValueError) as error:
            raise SurfaceError("not parseable", f"the file cannot be parsed by this interpreter ({error})",
                               getattr(error, "lineno", None), where=name) from None
        readings.append((name, records))
    return readings


def status_tables(root) -> dict:
    """{table id: {status word: exit code}} for every status table of the tree under `root`,
    read from the source of EVERY file of pipeline_files(root). A table id is `<file>:<NAME>`,
    the file named as pipeline_files names it; the words of a table stand in the order of its
    dict display. The form rule stands at the head of this module. Every call gives new dicts.
    Raises SurfaceError (missing, not parseable) with the file as its place when a file cannot be
    opened or parsed, and SurfaceError (status table) for a table name that is not bound or
    written as the form rule says (the first one in the order of the files and, in a file, of
    the names; a file that cannot be opened or parsed is reported before it): never a shorter
    table and never a table left out."""
    found = {}
    for file, records in _status_readings(root):
        for name, pairs, fault, line in records:
            if fault is not None:
                raise SurfaceError(STATUS_KINDS[0], f"the table `{name}` cannot be read: {fault}", line,
                                   where=file)
            found[f"{file}{TABLE_ID_COLON}{name}"] = dict(pairs)
    return found


def check_status(root, document) -> list:
    """The problems of the status tables against the coverage document; [] = the gate is green.

    root      the tree whose tables are read, by the rules of status_tables
    document  the parsed coverage.json (`runner.commands` and `manifest_status` are read)

    Each problem text begins as the head of this module says. The rules S-a to S-d stand there;
    the problems come in the order of the rules. Raises SurfaceError (manifest) when the document
    does not hold what the check reads, and every SurfaceError of status_tables (missing, not
    parseable, status table)."""
    table = f"{RUNNER_SECTION}.{RUNNER_COMMANDS}"
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS, table)
    place = SECTIONS[4]
    section = _object_of(document, place, place)
    held = _object_of(section, TABLES, f"{place}.{TABLES}")
    marks = _object_of(section, NO_TABLE, f"{place}.{NO_TABLE}")
    read = status_tables(root)
    problems = []

    def problem(start: str, text: str) -> None:
        problems.append(f"'{start}': {text}")

    for identifier in sorted(read):                                                  # S-a
        if identifier not in held:
            problem(identifier, f"status_tables gives this table and {place}.{TABLES} has no entry for "
                                f"it: a table tied to nothing (it needs the id of {table} that answers "
                                "with it, or a reason)")
    for identifier in sorted(held):
        if identifier not in read:
            problem(identifier, f"an entry of {place}.{TABLES} for a table that status_tables does not give")
    ties = {}                                                                        # S-b
    for identifier in sorted(held):
        entry = held[identifier]
        if type(entry) is not dict or len(entry) != 1 or next(iter(entry)) not in (TIE_ID, REASON):
            problem(identifier, f"its entry in {place}.{TABLES} is not an object of exactly ONE key, "
                                f"`{TIE_ID}` or `{REASON}`")
        elif REASON in entry:
            if not _is_reason(entry[REASON]):
                problem(identifier, f"its reason in {place}.{TABLES} is not a non-empty text")
        elif type(entry[TIE_ID]) is not str:
            problem(identifier, f"its `{TIE_ID}` in {place}.{TABLES} is no text (found: {entry[TIE_ID]!r})")
        elif entry[TIE_ID] not in commands:
            problem(identifier, f"its `{TIE_ID}` in {place}.{TABLES} is '{entry[TIE_ID]}', which is no id "
                                f"of {table}")
        elif identifier in read:
            ties.setdefault(entry[TIE_ID], []).append(identifier)
    for name in sorted(commands):                                                    # S-c
        tied = ties.get(name, [])
        if not tied and name not in marks:
            problem(name, f"an id of {table} that is neither the `{TIE_ID}` of a table in "
                          f"{place}.{TABLES} nor a key of {place}.{NO_TABLE}")
        elif tied and name in marks:
            problem(name, f"it is the `{TIE_ID}` of {_quoted(tied)} in {place}.{TABLES} and a key of "
                          f"{place}.{NO_TABLE}: it stands in one of the two only")
        if len(tied) > 1:
            problem(name, f"it is the `{TIE_ID}` of more than one table in {place}.{TABLES}: {_quoted(tied)}")
    for name in sorted(marks):
        if name not in commands:
            problem(name, f"a key of {place}.{NO_TABLE} that is no id of {table}")
        if not _is_reason(marks[name]):
            problem(name, f"its code site in {place}.{NO_TABLE} is not a non-empty text")
    for name in sorted(ties):                                                        # S-d
        entry = commands[name]
        statuses = entry.get(STATUSES) if type(entry) is dict else None
        if type(statuses) is not dict:
            problem(name, f"its entry in {table} is no object, or its `{STATUSES}` is missing or is "
                          "not an object")
            continue
        codes = {}
        for word in sorted(statuses):
            status = statuses[word]
            if type(status) is not dict or EXIT_CODE not in status:
                problem(name, f"the status '{word}' of its `{STATUSES}` in {table} is no object that "
                              f"holds `{EXIT_CODE}`")
            elif type(status[EXIT_CODE]) is not int:
                problem(name, f"the `{EXIT_CODE}` of the status '{word}' of its `{STATUSES}` in {table} "
                              f"is no whole number (found: {status[EXIT_CODE]!r})")
            else:
                codes[word] = status[EXIT_CODE]
        for identifier in ties[name]:
            given = read[identifier]
            for word in sorted(given):
                if word not in statuses:
                    problem(name, f"the table {identifier} holds the status word '{word}' with the exit "
                                  f"code {given[word]}, and its `{STATUSES}` in {table} do not hold the word")
                elif word in codes and codes[word] != given[word]:
                    problem(name, f"the exit code of the status word '{word}' is {given[word]} in the "
                                  f"table {identifier} and {codes[word]} in its `{STATUSES}` in {table}")
            for word in sorted(statuses):
                if word not in given:
                    problem(name, f"its `{STATUSES}` in {table} hold the status word '{word}', and the "
                                  f"table {identifier} does not hold it")
    return problems


# ------------------------------------------------------------------------------ the one entry
def read_surface(root) -> dict:
    """What readers of this module give for the tree under `root`, in ONE call: an
    object with the keys of SURFACE_PARTS, in that order.

    commands        what command_words(root) gives
    parser_options  what parser_options(root) gives
    hand_options    {"pairs": what hand_options(root) gives,
                     "json_takers": what json_takers(root) gives}
    run_config      {table id: what key_table gives for it} for every id of RUN_CONFIG_TABLES
    status          what status_tables(root) gives

    No coverage document is read. A SurfaceError of a reader is not caught, so the call never
    gives an object of fewer keys; when more than one reader has an error, which one is raised
    is not fixed."""
    status = status_tables(root)
    hand = {HAND_PAIRS: hand_options(root), HAND_TAKERS: json_takers(root)}
    words = command_words(root)
    sources, tables = {}, {}
    for identifier in RUN_CONFIG_TABLES:
        file, name = _table_id(identifier)
        if file not in sources:
            sources[file] = _table_source(root, file)
        tables[identifier] = _read_table(sources[file], file, name)
    return dict(zip(SURFACE_PARTS, (words, parser_options(root), hand, tables, status)))


# ------------------------------------------------------------------------------ the tool listing
def _finite(number: float) -> bool:
    """Whether a float is a number that JSON has: not NaN, not Infinity and not -Infinity."""
    return number == number and abs(number) != float("inf")


def _value_fault(value, place: str):
    """None, or the fault text of the first value found, at `value` or under it, that is no JSON
    value: none of an object keyed by texts, an array, a text, a whole number, another finite
    number, true, false, null. A number that is not finite (NaN, Infinity, -Infinity) is such a
    fault."""
    kind = type(value)
    if kind is dict:
        for key, held in value.items():
            if type(key) is not str:
                return f"{place} has the key {key!r}, which is no text"
            fault = _value_fault(held, f"{place}.{key}")
            if fault is not None:
                return fault
        return None
    if kind is list:
        for index, held in enumerate(value):
            fault = _value_fault(held, f"{place}[{index}]")
            if fault is not None:
                return fault
        return None
    if kind is float and not _finite(value):
        return f"{place} is the number {value!r}, which is not finite and so no JSON value"
    if value is None or kind in (str, int, float, bool):
        return None
    return f"{place} is a {kind.__name__}, which is no JSON value"


def tools_fault(tools, what: str):
    """THE FORM RULE of an array of tool objects. None when `tools` is an array of objects, each
    with a `name` that is a non-empty text, no name on two items and every value of an item a JSON
    value (_value_fault); otherwise the fault as a text, in which `what` names the array. It
    raises no SurfaceError (the fault is the text it returns) and opens no file. Nothing bounds
    the nesting of a value: a value nested so deep that Python's recursion limit is met ends here
    as Python's own RecursionError. check_listing makes this check of both arrays handed to it,
    and read_snapshot makes it of the array `tools` of the text it parsed: the rule stands here
    alone."""
    if type(tools) is not list:
        return f"{what} is a {type(tools).__name__} and no array of tool objects"
    names = set()
    for index, tool in enumerate(tools):
        if type(tool) is not dict:
            return f"item {index} of {what} is a {type(tool).__name__} and no object"
        name = tool.get(TOOL_NAME)
        if type(name) is not str or not name:
            return f"item {index} of {what} has no `{TOOL_NAME}` that is a non-empty text"
        if name in names:
            return f"the name '{name}' stands on two items of {what}"
        names.add(name)
        fault = _value_fault(tool, f"item {index} of {what}")
        if fault is not None:
            return fault
    return None


def _same(one, other) -> bool:
    """Whether two values are equal as parsed JSON, type-strict: the same Python type (so false is
    not 0 and 3 is not 3.0); objects with the same keys and equal values, in any key order; arrays
    with equal items in the same order; every other value by `==`."""
    if type(one) is not type(other):
        return False
    if type(one) is dict:
        return one.keys() == other.keys() and all(_same(one[key], other[key]) for key in one)
    if type(one) is list:
        return len(one) == len(other) and all(_same(*pair) for pair in zip(one, other))
    return one == other


_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _json_quoted(text: str) -> str:
    """A text as JSON text, in double quotes. The double quote and the backslash stand behind a
    backslash; a character below U+0020 is written as one of the five short forms of _ESCAPES or,
    when it has none, as a backslash, `u` and four hexadecimal digits with small letters; every
    other character stands as it is (U+007F and every character above it too)."""
    pieces = []
    for character in text:
        if character in _ESCAPES:
            pieces.append(_ESCAPES[character])
        elif character < " ":
            pieces.append(f"\\u{ord(character):04x}")
        else:
            pieces.append(character)
    return '"' + "".join(pieces) + '"'


def _whole(value) -> str:
    """A JSON value as JSON text on one line, nothing cut. The text is written here, without the
    module `json`. For a JSON value (an object keyed by texts, an array, a text, a whole number,
    another finite number, true, false, null) the text returned is, character for character, the
    one `json.dumps(value, ensure_ascii=False)` gives, where both give a text: test_json_text of
    tests/test_gate_listing_gm52i.py holds the two equal, for the values it names, through the
    problem texts of check_listing. Not every JSON value gets a text here. Nothing bounds the
    nesting: a value nested so deep that Python's recursion limit is met ends here as Python's own
    RecursionError, and json.dumps may still give a text for it. A whole number of more digits
    than Python turns into a text ends here as Python's ValueError. A value that is no JSON value,
    a number that is not finite among them, is a ValueError here; check_listing hands over only
    what passed tools_fault."""
    kind = type(value)
    if value is None:
        return "null"
    if kind is bool:
        return "true" if value else "false"
    if kind is int:
        return repr(value)
    if kind is float and _finite(value):
        return repr(value)
    if kind is str:
        return _json_quoted(value)
    if kind is list:
        return "[" + ", ".join(_whole(item) for item in value) + "]"
    if kind is dict and all(type(key) is str for key in value):
        return "{" + ", ".join(f"{_json_quoted(key)}: {_whole(held)}" for key, held in value.items()) + "}"
    raise ValueError(f"{value!r} is no JSON value")


def _parting(one: str, other: str) -> int:
    """The index, from 0, of the first character at which two texts part: the length of the
    shorter text when one is the beginning of the other."""
    for index, pair in enumerate(zip(one, other)):
        if pair[0] != pair[1]:
            return index
    return min(len(one), len(other))


def _compare_objects(name: str, held: dict, listed: dict, path: str, problems: list) -> None:
    """Adds the problems of two objects of the tool `name` (`held` of the snapshot, `listed` of
    the listing), key by key in the sorted order of the keys of both; `path` is the path of the
    two objects, empty for the tool objects themselves."""
    for key in sorted(set(held) | set(listed)):
        place = f"{path}.{key}" if path else key
        both = key in held and key in listed
        if both and type(held[key]) is dict and type(listed[key]) is dict:
            _compare_objects(name, held[key], listed[key], place, problems)
            continue
        if both and _same(held[key], listed[key]):
            continue
        parting = ""
        if both and place == TOOL_DESCRIPTION and type(held[key]) is str and type(listed[key]) is str:
            parting = f"the texts part at index {_parting(held[key], listed[key])}: "
        one = _whole(held[key]) if key in held else ABSENT
        other = _whole(listed[key]) if key in listed else ABSENT
        problems.append(f"'{name}': '{place}': {parting}the snapshot holds {one}, the listing holds {other}")


def check_listing(listing, snapshot) -> list:
    """The problems between a tool listing and a snapshot, as texts; an empty list means that the
    two are equal as parsed JSON. `listing` and `snapshot` are two arrays of tool objects (what
    read_snapshot returns is one). No file is opened and nothing is run.

    THE COMPARISON is made both ways and is type-strict (_same). The key order inside an object
    is not compared; the order of `tools` and of every array inside a tool object is.

    A PROBLEM is one text. In every JSON text it holds, a line feed and a carriage return stand as
    two characters each (a backslash and a letter); <tool> and <path> hold the name and the keys
    as they are, so a line feed in the name or in a key stands there as it is. The forms:
        '<tool>': listed and not in the snapshot: <the listed tool object, whole, as JSON text>
        '<tool>': in the snapshot and not listed
        '<tool>': '<path>': the snapshot holds <value>, the listing holds <value>
        '<tool>': 'description': the texts part at index <N>: the snapshot holds <text>, the
                  listing holds <text>
        order: the snapshot holds <the names>, the listing holds <the names>
    <path> holds the keys from the tool object down to the first key whose two values are not
    both objects, joined by dots (`inputSchema.properties.about.maxItems`, `inputSchema.required`).
    <value> is the value of that side whole as JSON text, or the word `absent` when that side
    lacks the key. The fourth form is given for the key `description` of a tool object when both
    sides hold a text there: <N> is the index, from 0, of the first character at which the two
    texts part (the length of the shorter text when one is the beginning of the other), and both
    texts stand whole as JSON text. The problem of order is given when both sides hold the same
    names in another order, and holds both lists of names as JSON text. The problems stand in
    this order: for each listed tool, in the order of the listing, its first-form problem or its
    problems of keys (the keys sorted); then the tools that only the snapshot holds, in its
    order; then the problem of order. The JSON text of a value is made by a writer of this module
    (_whole) and without the module `json`: the text it writes is, character for character, the
    one `json.dumps(value, ensure_ascii=False)` gives, where both give a text. Nothing bounds the
    nesting of a value: for a value nested so deep that Python's recursion limit is met,
    check_listing ends as Python's own RecursionError (no SurfaceError, and no list of problems is
    returned), and that can be at a nesting for which json.dumps still gives a text. For a whole
    number of more digits than Python turns into a text, it ends as Python's ValueError when the
    text of that number is to be written.

    Raises SurfaceError of the kind "tool listing" (place `the listing`) when `listing` is not an
    array of objects each with a `name` that is a non-empty text, when a name stands on two of
    its items, or when an item holds a value that is no JSON value; and of the kind "tool
    snapshot" (place `the snapshot`) when `snapshot` fails the same checks (tools_fault). A number
    that is not finite (NaN, Infinity, -Infinity) is no JSON value: an array that holds one is
    this error of its kind, and no problem text is written for it."""
    fault = tools_fault(listing, LISTING_PLACE)
    if fault is not None:
        raise SurfaceError(LISTING_KINDS[0], fault, where=LISTING_PLACE)
    fault = tools_fault(snapshot, SNAPSHOT_PLACE)
    if fault is not None:
        raise SurfaceError(LISTING_KINDS[1], fault, where=SNAPSHOT_PLACE)
    held = {tool[TOOL_NAME]: tool for tool in snapshot}
    listed = {tool[TOOL_NAME]: tool for tool in listing}
    problems = []
    for name, tool in listed.items():
        if name not in held:
            problems.append(f"'{name}': {LISTED_ONLY}: {_whole(tool)}")
        else:
            _compare_objects(name, held[name], tool, "", problems)
    for name in held:
        if name not in listed:
            problems.append(f"'{name}': {SNAPSHOT_ONLY}")
    if set(held) == set(listed) and list(held) != list(listed):
        problems.append(f"{ORDER_START} the snapshot holds {_whole(list(held))}, "
                        f"the listing holds {_whole(list(listed))}")
    return problems


# ------------------------------------------------------------------------------ the tool tie
def check_tie(tools, document, own, never_words) -> list:
    """THE CHECK OF THE TOOL TIE: the problems of the rules Y-a to Y-g, as a list of texts. No file
    is opened and nothing is run.

    tools        an array of tool objects (what read_snapshot of tests/_gate_listing.py returns
                 is one)
    document     the parsed coverage document; `runner.commands` is read, and of an entry of it
                 the `tool`
    own          the server's own tools as the caller hands them in: a mapping {tool name: reason}
    never_words  the words of rule Y-g as the caller hands them in

    A TOOL is the `name` of an item of `tools`. An ID OF a name is an id of `runner.commands`
    whose `tool` is that name as a text; a `tool` that is null makes its id the id of no name. A
    problem is, each rule with its phrase:
        Y-a  a tool that has no id and is no key of `own`:
             `is the tool of no id and is no own tool of the server`
        Y-b  a tool that has an id and is a key of `own`:
             `is an own tool of the server and is also the tool of`
        Y-c  a tool that has more than one id:
             `is the tool of more than one id`
        Y-d  an id whose `tool` is a text that is no tool, a problem for each such id:
             `is named by a tool slot and is no tool of the snapshot`
        Y-e  a key of `own` that is no tool:
             `is an own tool of the server and is no tool of the snapshot`
        Y-f  a key of `own` whose reason is not a text with at least one character that is not
             white space:
             `is an own tool of the server and has no reason that is a non-empty text`
        Y-g  an id that is a word of `never_words` and whose `tool` is a text that is a tool, a
             problem for each such id:
             `is tied to a never-a-tool word`

    A PROBLEM is ONE text: `'<tool>': <phrase>` and, for Y-b, Y-c, Y-d and Y-g alone, one blank
    and its ids, sorted, each in single quotes, joined by `, `; nothing behind. <tool> is the tool
    (Y-a, Y-b, Y-c), the text of the `tool` (Y-d, Y-g) or the key of `own` (Y-e, Y-f). The ids
    are those of the tool (Y-b, Y-c) or the id of the problem (Y-d, Y-g).

    Raises SurfaceError of the kind "tool snapshot" (place `the snapshot`) when `tools` fails the
    checks of tools_fault, and of the kind "manifest" (place `the coverage document`) when
    `runner` or its `commands` is no object, or when an entry of `commands` is no object, has no
    key `tool`, or has a `tool` that is neither null nor a text; for an entry the text holds
    `runner.commands.<id>`."""
    fault = tools_fault(tools, SNAPSHOT_PLACE)
    if fault is not None:
        raise SurfaceError(LISTING_KINDS[1], fault, where=SNAPSHOT_PLACE)
    commands = _object_of(_object_of(document, RUNNER_SECTION, RUNNER_SECTION), RUNNER_COMMANDS,
                          f"{RUNNER_SECTION}.{RUNNER_COMMANDS}")
    place = "the coverage document"
    for name, entry in commands.items():
        path = f"`{RUNNER_SECTION}.{RUNNER_COMMANDS}.{name}`"
        if type(entry) is not dict:
            raise SurfaceError("manifest", f"{path} is not an object", where=place)
        if TOOL_FIELD not in entry:
            raise SurfaceError("manifest", f"{path} has no key `{TOOL_FIELD}`", where=place)
        if entry[TOOL_FIELD] is not None and type(entry[TOOL_FIELD]) is not str:
            raise SurfaceError("manifest", f"the `{TOOL_FIELD}` of {path} is neither null nor a text "
                                           f"(found: {entry[TOOL_FIELD]!r})", where=place)

    names = [tool[TOOL_NAME] for tool in tools]
    held = set(names)
    ids = {}                                    # {tool name: the ids whose `tool` is that name}
    for name in sorted(commands):
        if type(commands[name][TOOL_FIELD]) is str:
            ids.setdefault(commands[name][TOOL_FIELD], []).append(name)
    never = set(never_words)
    problems = []

    def problem(tool: str, phrase: str, named=()) -> None:
        behind = f" {_quoted(sorted(named))}" if named else ""
        problems.append(f"'{tool}': {phrase}{behind}")

    for tool in names:                                                              # Y-a
        if tool not in ids and tool not in own:
            problem(tool, "is the tool of no id and is no own tool of the server")
    for tool in names:                                                              # Y-b
        if tool in ids and tool in own:
            problem(tool, "is an own tool of the server and is also the tool of", ids[tool])
    for tool in names:                                                              # Y-c
        if len(ids.get(tool, ())) > 1:
            problem(tool, "is the tool of more than one id", ids[tool])
    for name in sorted(commands):                                                   # Y-d
        tool = commands[name][TOOL_FIELD]
        if type(tool) is str and tool not in held:
            problem(tool, "is named by a tool slot and is no tool of the snapshot", [name])
    for tool in sorted(own):                                                        # Y-e
        if tool not in held:
            problem(tool, "is an own tool of the server and is no tool of the snapshot")
    for tool in sorted(own):                                                        # Y-f
        if not _is_reason(own[tool]):
            problem(tool, "is an own tool of the server and has no reason that is a non-empty text")
    for name in sorted(commands):                                                   # Y-g
        tool = commands[name][TOOL_FIELD]
        if name in never and type(tool) is str and tool in held:
            problem(tool, "is tied to a never-a-tool word", [name])
    return problems
