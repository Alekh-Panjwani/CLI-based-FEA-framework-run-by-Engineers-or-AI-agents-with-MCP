"""GM.5.2.e: the maintenance gate of the command words (coverage manifest, part 1).

The reader mcp_server/surface.py lists the texts that cli.main compares its first word with. The
section `manifest_commands` of mcp_server/coverage.json says, for each of them that has no MCP
tool and for the items no code lists, why. This file holds the gate on the tree (E1 to E4, N5),
the reader's place and form (I1 to I3), the deliberate failures (F1 to F14, N3, N4) and the
changes that must leave the gate green (G1 to G7).

One test per row, named after it. Every F and G row runs on a COPY made in the test's own
temporary folder (a root that holds a changed copy of cli.py; a changed copy of the parsed coverage
document); no file of the tree is edited. A recipe that does not find its quoted text exactly once
fails by assertion, and every copy of cli.py is parsed before the reader is called. A row that
expects a refusal asserts the SurfaceError, its kind and its line. A row that expects a red gate
asserts first that the reader did not raise, then that there is a problem, then that a problem
begins with the row's word in single quotes and a colon.

The literals below (Table W, the spellings, the exempt items, the two never-a-tool lists, the
content of the section) are written out by hand: they are never computed from the manifest or
from the reader.

Imports no pipeline module: the standard library, mcp_server.coverage, mcp_server.surface and, in
row E2 only, the helper of tests/test_operator_manual_g312a.py.

Run with:
    python -m unittest tests.test_gate_commands_gm52e -v
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mcp_server import coverage, surface

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose): seconds a child process may take

W = "frobnicate"    # the invented command word of the F and G rows

# Table W: the 26 texts cli.main compares `command` with (3 spellings of `help`, 4 words above the
# tuple, the 19 words of the tuple in the order of the source).
HELP_SPELLINGS = ("-h", "--help", "help")
ABOVE_THE_TUPLE = ("new", "list", "status", "materials", "start-run", "run-status", "stop-run",   # these three: GM.4.2.b
                   "mcp",                                                                       # GM.6.2.b
                   "start-study",                                                               # GM.20.2.b2
                   "start-check",                                                               # GM.20.2.c4
                   "view-picture",                                                              # GM.20.2.c1
                   "hex-check")                                                                 # G6.3.2.a
TUPLE_WORDS = ("run", "view", "tag", "untag", "setup", "converge", "check", "mesh", "reaction",
               "presolve-check", "summary", "open-report", "copy-run", "edit-run", "delete-run",
               "delete-study", "delete-project", "rename-run", "rename-project")
TABLE_W = HELP_SPELLINGS + ABOVE_THE_TUPLE + TUPLE_WORDS
SPELLINGS = {"-h": "help", "--help": "help"}

# What the reader cannot list (hand-kept): one module door that carries a tool, the module door of
# the server itself, and the bare `fea` with no word.
EXEMPT = ("tagging.resolve", "python -m mcp_server", "(no word)")

# Table N, never a tool (hand-kept: no code marks a window, a deletion or a rename).
NEVER_WORDS = ("open-report", "delete-run", "delete-study", "delete-project")   # GM.20.2.a: copy-run, rename-run and rename-project carry a tool; GM.20.2.b1: edit-run too
# GM.20.2.b1: untag carries a tool and its route by name is the tool: (untag, by-name) left the list.
NEVER_ROUTES = (("tag", "click"), ("view", "window"), ("new", "picker"), ("setup", "guided"))

# Table T: where each item stands. 11 words under a tool; 15 items in the section; four routes
# (`mesh` and `view` carry a tool since GM.3.2.b).
TOOL_WORDS = ("list", "summary", "tag", "reaction", "presolve-check", "status", "materials", "new", "setup",
              "mesh", "view", "start-run", "run-status", "stop-run", "copy-run", "rename-run", "rename-project",
              "edit-run", "untag",
              "start-study",                                # GM.20.2.b3: the tool start_convergence_study
              "view-picture",                               # GM.20.2.c1: the tool render_picture
              "start-check")                                # GM.20.2.c: the tool start_determinism_check
SECTION_ITEMS = ("run", "converge", "check", "open-report",
                 "delete-run", "delete-study", "delete-project",
                 "help", "python -m mcp_server", "(no word)",
                 "mcp",
                 "hex-check")                                 # G6.3.2.a: no MCP tool yet (the G6.3 mcp leaf); GM.6.2.b: the word that starts the server; `start-study` stood here from GM.20.2.b2 until its tool came (GM.20.2.b3)
SECTION_ROUTES = {"tag": ["click"], "new": ["picker"], "setup": ["guided"], "view": ["window"]}

FIVE_SECTIONS = ("manifest_commands", "manifest_parser_options", "manifest_hand_options",
                 "manifest_run_config", "manifest_status")

# The modules of the pipeline (and the two heavy libraries) the reader must never load.
PIPELINE = ("core", "cli", "run", "view", "tagging", "tools", "meshing", "solving", "postprocessing",
            "gmsh", "numpy")

# Recipe texts of cli.py. Each must stand exactly once in it.
TUPLE = (
    '    if command not in ("run", "view", "tag", "untag", "setup",\n'
    '                       "converge", "check", "mesh", "reaction",\n'
    '                       "presolve-check", "summary", "open-report", "copy-run", "edit-run",\n'
    '                       "delete-run", "delete-study", "delete-project", "rename-run",\n'
    '                       "rename-project"):\n'
)
TUPLE_LINE = "    if command not in ("            # "above the tuple" = above the line that holds this
MAIN_LINE = "def main(argv: list[str]) -> int:\n"


def imports_of_surface(tree: ast.AST) -> list:
    """Every import statement of `tree` that names a module `surface`."""
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [alias.name for alias in node.names if alias.name.split(".")[-1] == "surface"]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or "."
            if module.split(".")[-1] == "surface":
                hits.append(module)
            hits += [f"{module}:{alias.name}" for alias in node.names if alias.name == "surface"]
    return hits


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)
        self.count = 0

    # ------------------------------------------------------------------ recipes on the text of cli.py
    def source(self) -> str:
        return (ROOT / "cli.py").read_text(encoding="utf-8")

    def swap(self, text: str, old: str, new: str) -> str:
        self.assertEqual(text.count(old), 1, f"recipe text not found exactly once: {old!r}")
        return text.replace(old, new)

    def above(self, text: str, anchor: str, lines: str) -> str:
        """`lines` put above the ONE line that holds `anchor`."""
        self.assertEqual(text.count(anchor), 1, f"recipe text not found exactly once: {anchor!r}")
        start = text.rfind("\n", 0, text.index(anchor)) + 1
        return text[:start] + lines + text[start:]

    def below(self, text: str, anchor: str, lines: str) -> str:
        """`lines` put below `anchor`, which is ONE whole line (it ends with a newline)."""
        self.assertTrue(anchor.endswith("\n"), anchor)
        self.assertEqual(text.count(anchor), 1, f"recipe text not found exactly once: {anchor!r}")
        end = text.index(anchor) + len(anchor)
        return text[:end] + lines + text[end:]

    def branch(self, text: str, head: str) -> tuple:
        """(start, end) of the statement whose first line is `head` (it stands once): that line and
        the lines below it that are indented deeper; blank lines inside count, those after do not."""
        self.assertEqual(text.count(head + "\n"), 1, f"recipe text not found exactly once: {head!r}")
        start = text.index(head + "\n")
        self.assertTrue(start == 0 or text[start - 1] == "\n", f"recipe text does not begin a line: {head!r}")
        indent = len(head) - len(head.lstrip())
        end = at = start + len(head) + 1
        while at < len(text):
            stop = text.find("\n", at) + 1 or len(text)
            line = text[at:stop]
            if line.strip():
                if len(line) - len(line.lstrip()) <= indent:
                    break
                end = stop
            at = stop
        return start, end

    def line_of(self, text: str, line: str) -> int:
        """The number of the ONE line of `text` that equals `line`, counted here, not by the reader."""
        lines = text.split("\n")
        self.assertEqual(lines.count(line), 1, f"the line does not stand exactly once in the copy: {line!r}")
        return lines.index(line) + 1

    def root_of(self, text: str) -> Path:
        """A root in the test's own temporary folder that holds `text` as its cli.py. The copy must
        parse before the reader is called."""
        try:
            ast.parse(text)
        except SyntaxError as error:
            self.fail(f"the recipe made a copy that does not parse: {error}")
        self.count += 1
        root = self.tmp / f"root_{self.count}"
        root.mkdir()
        # WINDOWS-UNTESTED [W-063]: the copy is written in text mode (CRLF on Windows) and the line numbers the reader reports are assumed to equal those counted in the text by line_of | RISK: LOW | VERIFY: a Windows run of this file passes rows F6, F7, F8 and F10, which compare the two
        (root / "cli.py").write_text(text, encoding="utf-8")
        return root

    # ------------------------------------------------------------------ the reader
    def words(self, root) -> list:
        """command_words; a SurfaceError here is a FAILED ASSERTION that carries the error's text."""
        try:
            return surface.command_words(root)
        except surface.SurfaceError as error:
            self.fail(f"the reader raised: {error}")

    def assert_fault(self, root, kind: str, line) -> None:
        """The reader refuses `root` with a SurfaceError of this kind on this line: never a word list."""
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.command_words(root)
        error = raised.exception
        self.assertEqual((error.kind, error.line), (kind, line), str(error))
        self.assertIn(f"[{kind}]", str(error))
        if line is not None:
            self.assertRegex(str(error), rf"\bline {line}\b")

    # ------------------------------------------------------------------ the gate
    def document(self) -> dict:
        """A fresh parse of the coverage file of the tree: the caller may change it."""
        return json.loads((ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8"))

    def problems(self, words, document=None, exempt=EXEMPT) -> list:
        return surface.check_commands(words, self.document() if document is None else document, exempt=exempt,
                                      never_words=NEVER_WORDS, never_routes=NEVER_ROUTES, spellings=SPELLINGS)

    def assert_red(self, problems: list, word: str) -> None:
        """The gate is red by ONE problem, and that problem begins with the word of the row."""
        self.assertNotEqual(problems, [], "no problem: the gate is green")
        start = f"'{word}': "
        self.assertTrue(any(text.startswith(start) for text in problems),
                        f"no problem begins with {start!r}: {problems}")
        self.assertEqual(len(problems), 1, problems)

    def assert_green(self, words, document=None) -> None:
        """The 26 texts of Table W first, then no problem."""
        self.assertEqual(sorted(words), sorted(TABLE_W))
        self.assertEqual(self.problems(words, document), [])


class OnTheTree(_Rows):
    def test_e1(self):
        """On the tree the reader gives exactly the 26 texts of Table W."""
        self.assertEqual(len(set(TABLE_W)), 34)     # 33 before G6.3.2.a (`hex-check`); 32 before GM.20.2.c4 (`start-check`); 31 before GM.20.2.c1 (`view-picture`); 29 before GM.6.2.b (`mcp`); 30 before GM.20.2.b2 (`start-study`)
        words = self.words(ROOT)
        self.assertEqual(words, sorted(TABLE_W))
        records = surface.command_compares(ROOT)
        self.assertTrue(all(len(record) == 3 for record in records))
        self.assertEqual(sorted({text for text, _, _ in records}), words)
        self.assertLessEqual({operator for _, _, operator in records}, {"==", "in", "not in"})
        lines = [line for _, line, _ in records]
        self.assertTrue(all(type(line) is int and line > 0 for line in lines))
        self.assertEqual(lines, sorted(lines))

    def test_e2(self):
        """The same words, the spellings read as one item, equal what the guard of the operator
        manual reads from cli.py: 24 items. The two are copies of ONE method (the name `command`
        compared inside cli.main), so this row cannot show that the method is right."""
        from tests import test_operator_manual_g312a as manual_guard
        items = {SPELLINGS.get(word, word) for word in self.words(ROOT)}
        self.assertEqual(items, manual_guard.dispatched_words())
        self.assertEqual(len(items), 32)     # 31 before G6.3.2.a (`hex-check`); 30 before GM.20.2.c4; 29 before GM.20.2.c1 (`view-picture`); 27 before GM.6.2.b (`mcp`); 28 before GM.20.2.b2 (`start-study`)

    def test_e3(self):
        """The gate on the tree is green: no problem; the section stands at the top level and holds
        exactly the 15 items and the four routes; 11 words stand under a tool; the three exempt items
        stand where Table T has them."""
        words = self.words(ROOT)
        document = self.document()
        self.assertEqual(self.problems(words, document), [])
        self.assertNotIn("manifest_commands", document["runner"])
        section = document["manifest_commands"]
        self.assertEqual(sorted(section), ["excluded", "excluded_routes"])
        self.assertEqual(len(set(SECTION_ITEMS)), 12)     # 11 before G6.3.2.a (`hex-check`, no tool yet); 12 before GM.20.2.c (`start-check` now carries a tool);11 before GM.20.2.c4; 10 before GM.6.2.b (`mcp`); 12 from GM.20.2.b2 to GM.20.2.b3 (`start-study`, which now carries a tool)
        self.assertEqual(sorted(section["excluded"]), sorted(SECTION_ITEMS))
        self.assertEqual({word: sorted(routes) for word, routes in section["excluded_routes"].items()}, SECTION_ROUTES)
        items = {SPELLINGS.get(word, word) for word in words}
        commands = document["runner"]["commands"]
        self.assertEqual(len(set(TOOL_WORDS)), 22)     # 21 before GM.20.2.c (`start-check`);20 before GM.20.2.c1 (`view-picture`); 19 before GM.20.2.b3 (`start-study`)
        self.assertEqual(sorted(name for name, entry in commands.items() if type(entry["tool"]) is str and name in items),
                         sorted(TOOL_WORDS))
        self.assertEqual(sorted(TOOL_WORDS + tuple(item for item in SECTION_ITEMS if item not in EXEMPT)), sorted(items))
        self.assertEqual(len(EXEMPT), 3)
        self.assertIsInstance(commands["tagging.resolve"]["tool"], str)
        self.assertNotIn("tagging.resolve", section["excluded"])
        self.assertIn("python -m mcp_server", section["excluded"])
        self.assertIn("(no word)", section["excluded"])
        self.assertEqual([item for item in EXEMPT if item in items], [])

    def test_e4(self):
        """The runner's table is not changed by the section: the loader gives the same table for
        the built file and for a copy of it without the section (13 ids, 12 tool names, 1 null)."""
        built = ROOT / "mcp_server" / "coverage.json"
        document = self.document()
        del document["manifest_commands"]
        bare = self.tmp / "coverage_without_the_section.json"
        bare.write_text(json.dumps(document), encoding="utf-8")
        table = coverage.load(built)
        self.assertEqual(table, coverage.load(bare))
        self.assertEqual(table, coverage.load())
        self.assertEqual(len(table), 24)     # 23 before GM.20.2.c (`start-check`);22 before GM.20.2.c1 (`view-picture`); 21 before GM.20.2.b3 (`start-study`)
        tools = [entry["tool"] for entry in table.values()]
        self.assertEqual((sum(type(tool) is str for tool in tools), tools.count(None)), (23, 1))

    def test_n5(self):
        """SECTIONS is the tuple of the five names; the note of coverage.json names each of them and
        the reader's file; the head of the reader names the five, its ACCEPTED limits and the
        Python it was run on."""
        self.assertEqual(surface.SECTIONS, FIVE_SECTIONS)
        note = self.document()["note"]
        for name in FIVE_SECTIONS + ("mcp_server/surface.py",):
            self.assertIn(name, note)
        for name in FIVE_SECTIONS + ("ACCEPTED limits", "RUN ON: Python"):
            self.assertIn(name, surface.__doc__)


class PlaceAndForm(_Rows):
    def child(self, code: str):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=LIMIT)

    def test_i1(self):
        """A child process imports the reader, reads the tree and runs the check: no pipeline module,
        Gmsh or numpy is loaded, and nothing is printed. Exit 7 = a module of PIPELINE was loaded,
        8 = the reading or the check was not the expected one."""
        code = (
            "import json, sys\n"
            "import mcp_server.surface as surface\n"
            "words = surface.command_words('.')\n"
            "files = surface.pipeline_files('.')\n"
            "with open('mcp_server/coverage.json', encoding='utf-8') as handle:\n"
            "    document = json.load(handle)\n"
            f"problems = surface.check_commands(words, document, {EXEMPT!r}, {NEVER_WORDS!r}, {NEVER_ROUTES!r},\n"
            f"                                  {SPELLINGS!r})\n"
            f"loaded = [name for name in sys.modules if name.split('.')[0] in {PIPELINE!r}]\n"
            "wrong = (len(words) != 34 or problems or 'cli.py' not in files\n"
            "         or 'mcp_server/surface.py' not in files)\n"
            "sys.exit(7 if loaded else 8 if wrong else 0)\n"
        )
        done = self.child(code)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))

    def test_i2(self):
        """No module of mcp_server loads the reader: by import (each of five modules alone in a
        child process) and by the import statements of every file of mcp_server/ but surface.py."""
        for name in ("coverage", "envelope", "names_guard", "runner", "tools"):
            with self.subTest(module=name):
                done = self.child(f"import sys\nimport mcp_server.{name}\n"
                                  "sys.exit(7 if 'mcp_server.surface' in sys.modules else 0)\n")
                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))
        for statement in ("from mcp_server import surface", "import mcp_server.surface", "from . import surface",
                          "from mcp_server.surface import command_words", "import surface as s"):
            self.assertTrue(imports_of_surface(ast.parse(statement)), statement)   # the scan can fail
        files = sorted(path.name for path in (ROOT / "mcp_server").glob("*.py"))
        for expected in ("__init__.py", "__main__.py", "server.py", "surface.py", "tools.py"):
            self.assertIn(expected, files)
        for name in files:
            if name == "surface.py":
                continue
            with self.subTest(file=name):
                tree = ast.parse((ROOT / "mcp_server" / name).read_text(encoding="utf-8"))
                self.assertEqual(imports_of_surface(tree), [])

    def test_i3(self):
        """pipeline_files: a .py file in each of the five excluded folders (two of them nested), two
        .py files outside and two files that are no .py: exactly the two."""
        self.assertEqual(surface.EXCLUDED_FOLDERS, (".venv", ".git", "tests", "tests_windows", "__pycache__"))
        self.assertEqual(surface.CLI_FILE, "cli.py")
        tree = self.tmp / "tree"
        for relative in (".venv/a.py", ".git/b.py", "tests/c.py", "tests_windows/d.py", "__pycache__/e.py",
                         "pkg/__pycache__/f.py", "pkg/sub/tests/g.py", "top.py", "pkg/sub/inner.py",
                         "pkg/data.json", "pkg/notes.pyc"):
            path = tree / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        self.assertEqual(surface.pipeline_files(tree), ["pkg/sub/inner.py", "top.py"])
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.pipeline_files(self.tmp / "absent")
        self.assertEqual(raised.exception.kind, "missing")


class Failures(_Rows):
    # ---- a change of cli.py that the manifest does not follow
    def test_f1(self):
        """A word added to the tuple: red, the word."""
        text = self.swap(self.source(), '"rename-project"):', '"rename-project", "frobnicate"):')
        words = self.words(self.root_of(text))
        self.assertIn(W, words)
        self.assert_red(self.problems(words), W)

    def test_f2(self):
        """A branch with `==` added above the tuple: red, the word."""
        text = self.above(self.source(), TUPLE_LINE, '    if command == "frobnicate":\n        return 0\n\n')
        words = self.words(self.root_of(text))
        self.assertIn(W, words)
        self.assert_red(self.problems(words), W)

    def test_f5(self):
        """A word taken out of the tuple TOGETHER WITH its branch, while the manifest keeps it: red,
        the word. `open-report` stands in the section, `reaction` under a tool."""
        text = self.swap(self.source(), '"summary", "open-report", ', '"summary", ')
        start, end = self.branch(text, '    if command == "open-report":')
        words = self.words(self.root_of(text[:start] + text[end:]))
        self.assertEqual(sorted(words + ["open-report"]), sorted(TABLE_W))
        self.assert_red(self.problems(words), "open-report")

        text = self.swap(self.source(), '"mesh", "reaction",', '"mesh",')
        start, end = self.branch(text, '    if command == "reaction":')
        words = self.words(self.root_of(text[:start] + text[end:]))
        self.assertEqual(sorted(words + ["reaction"]), sorted(TABLE_W))
        self.assert_red(self.problems(words), "reaction")

    def test_f9(self):
        """The name on the RIGHT side of `==` is read: red, the word."""
        text = self.above(self.source(), TUPLE_LINE, '    if "frobnicate" == command:\n        return 0\n\n')
        words = self.words(self.root_of(text))
        self.assertIn(W, words)
        self.assert_red(self.problems(words), W)

    # ---- a form of cli.py the reader refuses
    def test_f6(self):
        """A compare whose other side is not made of text literals only: a name, a mixed tuple, a
        starred item, a call. Each is refused with the line of its `if`."""
        names = 'EXTRA_WORD = "x"\nEXTRA_WORDS = ("x",)\n\n\n'
        cases = (('EXTRA_WORDS = ("frobnicate",)\n\n\n', "    if command in EXTRA_WORDS:"),
                 (names, '    if command in ("frobnicate", EXTRA_WORD):'),
                 (names, '    if command in (*EXTRA_WORDS, "frobnicate"):'),
                 (names, '    if command == str("frobnicate"):'))
        for above_main, line in cases:
            with self.subTest(line=line):
                text = self.above(self.source(), MAIN_LINE, above_main)
                text = self.above(text, TUPLE_LINE, line + "\n        return 0\n\n")
                self.assert_fault(self.root_of(text), "not text literals", self.line_of(text, line))

    @unittest.skipIf(sys.version_info < (3, 10), "a match statement needs Python 3.10 or later to parse")
    def test_f7(self):
        """A `match` statement on `command` is refused."""
        line = "    match command:"
        text = self.above(self.source(), TUPLE_LINE, line + '\n        case "frobnicate":\n            return 0\n\n')
        self.assert_fault(self.root_of(text), "match", self.line_of(text, line))

    def test_f8(self):
        """A table read with `command` as its index is refused."""
        line = "    handler = HANDLERS[command]"
        text = self.above(self.source(), MAIN_LINE, 'HANDLERS = {"frobnicate": list_json}\n\n\n')
        text = self.above(text, TUPLE_LINE, line + "\n\n")
        self.assert_fault(self.root_of(text), "subscript", self.line_of(text, line))

    def test_f10(self):
        """Another operator is refused."""
        line = '    if command != "frobnicate":'
        text = self.above(self.source(), TUPLE_LINE, line + "\n        pass\n\n")
        self.assert_fault(self.root_of(text), "operator", self.line_of(text, line))

    def test_n3(self):
        """The further forms that are refused: the name on the right of `in`, a chained compare, a
        subscript whose VALUE is the name, a tuple beside `==`, a text on the right of `in`."""
        cases = (('    if "frob" in command:', "name on the right"),
                 ('    if "frob" not in command:', "name on the right"),
                 ('    if "frobnicate" == command == "frobnicate":', "chained"),
                 ('    if command[:6] == "delete":', "subscript"),
                 ('    if command == ("frobnicate",):', "not text literals"),
                 ('    if command in "frobnicate":', "not text literals"))
        for line, kind in cases:
            with self.subTest(line=line):
                text = self.above(self.source(), TUPLE_LINE, line + "\n        pass\n\n")
                self.assert_fault(self.root_of(text), kind, self.line_of(text, line))

    def test_n4(self):
        """The faults that are not a form of a compare, each with its own kind: no cli.py, a cli.py
        that does not parse, no function main, main twice, and a coverage document that does not
        hold the objects the check reads. Every kind stands in KINDS."""
        cases = ((None, "missing", None),
                 ("def main(:\n    pass\n", "not parseable", 1),
                 ("def other(argv):\n    return 0\n", "no main", None),
                 ("def main(argv):\n    return 0\n\n\ndef main(argv):\n    return 1\n", "main twice", 5))
        for at, (text, kind, line) in enumerate(cases):
            with self.subTest(kind=kind):
                root = self.tmp / f"small_{at}"
                root.mkdir()
                if text is not None:
                    (root / "cli.py").write_text(text, encoding="utf-8")
                self.assert_fault(root, kind, line)
        words = self.words(ROOT)
        for at, breaker in enumerate((
                lambda d: d.pop("manifest_commands"),
                lambda d: d.update(manifest_commands=[]),
                lambda d: d["manifest_commands"].pop("excluded"),
                lambda d: d["manifest_commands"].update(excluded_routes=[]),
                lambda d: d["runner"].pop("commands"),
                lambda d: d["runner"].update(manifest_commands=d.pop("manifest_commands")))):
            with self.subTest(broken=at):
                document = self.document()
                breaker(document)
                with self.assertRaises(surface.SurfaceError) as raised:
                    self.problems(words, document)
                self.assertEqual(raised.exception.kind, "manifest")
                self.assertIn("[manifest]", str(raised.exception))
        self.assertEqual(surface.KINDS, ("missing", "not parseable", "no main", "main twice", "manifest",
                                         "not text literals", "operator", "name on the right", "chained",
                                         "match", "subscript"))

    # ---- a change of the manifest
    def test_f3(self):
        """A reason that is not a non-empty text: of an item (empty, white space, null), of a route."""
        words = self.words(ROOT)
        for reason in ("", " ", None):
            with self.subTest(reason=reason):
                document = self.document()
                document["manifest_commands"]["excluded"]["delete-run"] = reason
                self.assert_red(self.problems(words, document), "delete-run")
        document = self.document()
        document["manifest_commands"]["excluded_routes"]["tag"]["click"] = ""
        self.assert_red(self.problems(words, document), "tag")

    def test_f4(self):
        """Never a tool: a never-a-tool word that gets a tool; a word with a tool whose never-a-tool
        route is no longer excluded (the route taken out; the word taken out of the routes)."""
        words = self.words(ROOT)
        document = self.document()
        del document["manifest_commands"]["excluded"]["delete-run"]
        entry = json.loads(json.dumps(document["runner"]["commands"]["status"]))
        entry["tool"] = "delete_run"
        document["runner"]["commands"]["delete-run"] = entry
        self.assert_red(self.problems(words, document), "delete-run")

        document = self.document()
        del document["manifest_commands"]["excluded_routes"]["tag"]["click"]
        self.assert_red(self.problems(words, document), "tag")

        document = self.document()
        del document["manifest_commands"]["excluded_routes"]["tag"]
        self.assert_red(self.problems(words, document), "tag")

    def test_f11(self):
        """An entry of the manifest that is no command word and no exempt item (a key of the
        section, an id of the runner's table); an exempt item that stands in neither place; an
        exempt item that cli.main dispatches."""
        words = self.words(ROOT)
        document = self.document()
        document["manifest_commands"]["excluded"]["python -m tools.mesh_cli"] = "A module door."
        self.assert_red(self.problems(words, document), "python -m tools.mesh_cli")

        document = self.document()
        commands = document["runner"]["commands"]
        commands["tagging.pick"] = json.loads(json.dumps(commands["tagging.resolve"]))
        self.assert_red(self.problems(words, document), "tagging.pick")

        document = self.document()
        del document["manifest_commands"]["excluded"]["python -m mcp_server"]
        self.assert_red(self.problems(words, document), "python -m mcp_server")

        self.assert_red(self.problems(words, exempt=EXEMPT + ("run",)), "run")

    def test_f12(self):
        """In both places: a word with a tool that also stands in the section; the same for an
        exempt item."""
        words = self.words(ROOT)
        for item in ("list", "tagging.resolve"):
            with self.subTest(item=item):
                document = self.document()
                document["manifest_commands"]["excluded"][item] = "It has a tool."
                self.assert_red(self.problems(words, document), item)

    def test_f13(self):
        """`run`, whose tool is null: taken out of the section it stands in neither place; given a
        tool name while it stays in the section it stands in both."""
        words = self.words(ROOT)
        document = self.document()
        self.assertIsNone(document["runner"]["commands"]["run"]["tool"])
        del document["manifest_commands"]["excluded"]["run"]
        self.assert_red(self.problems(words, document), "run")

        document = self.document()
        document["runner"]["commands"]["run"]["tool"] = "start_run"
        self.assert_red(self.problems(words, document), "run")

    def test_f14(self):
        """Excluded routes: a word without a tool that carries one; a route that is no never-a-tool
        route."""
        words = self.words(ROOT)
        document = self.document()
        self.assertNotIn("converge", document["runner"]["commands"])       # untag was the word until GM.20.2.b1 gave it a tool
        document["manifest_commands"]["excluded_routes"]["converge"] = {"by-name": "x"}
        # no never-a-tool route of the tree has a word without a tool any more: the row hands in its own
        routes = NEVER_ROUTES + (("converge", "by-name"),)
        self.assertEqual(surface.check_commands(words, self.document(), exempt=EXEMPT, never_words=NEVER_WORDS,
                                                never_routes=routes, spellings=SPELLINGS), [])
        self.assert_red(surface.check_commands(words, document, exempt=EXEMPT, never_words=NEVER_WORDS,
                                               never_routes=routes, spellings=SPELLINGS), "converge")

        document = self.document()
        document["manifest_commands"]["excluded_routes"]["tag"]["frob"] = "x"
        self.assert_red(self.problems(words, document), "tag")


class StaysGreen(_Rows):
    def test_g1(self):
        """A comment that looks like a branch."""
        text = self.above(self.source(), TUPLE_LINE, '    # if command == "frobnicate": return 0\n')
        self.assert_green(self.words(self.root_of(text)))

    def test_g2(self):
        """The word in cli.__doc__, in USAGE and in a docstring of main."""
        line = "    fea frobnicate <project>\n"
        docstring = 'Dispatch: command == "frobnicate" is unknown.'
        text = self.below(self.source(), "    fea list [--json]\n", line)
        text = self.below(text, "  fea list                     show projects and runs\n", line)
        text = self.below(text, MAIN_LINE, f'    """{docstring}"""\n')
        tree = ast.parse(text)
        self.assertIn(line.strip(), ast.get_docstring(tree))
        usage = next(node for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "USAGE" for target in node.targets))
        self.assertIn(line, ast.literal_eval(usage.value))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        self.assertEqual(ast.get_docstring(main), docstring)
        self.assert_green(self.words(self.root_of(text)))

    def test_g3(self):
        """Reformatted: the tuple one word per line, brackets round a compare, single quotes, a
        list in place of a tuple."""
        one_per_line = "    if command not in (\n" + "".join(f'        "{word}",\n' for word in TUPLE_WORDS) + "    ):\n"
        text = self.swap(self.source(), TUPLE, one_per_line)
        text = self.swap(text, '    if command == "new":\n', '    if (command == "new"):\n')
        text = self.swap(text, '    if command == "list":\n', "    if command == 'list':\n")
        text = self.swap(text, '    if command in ("summary", "check", "run") and "--json" in rest:\n',
                         '    if command in ["summary", "check", "run"] and "--json" in rest:\n')
        self.assert_green(self.words(self.root_of(text)))

    def test_g4(self):
        """Reordered: the 19 words of the tuple reversed, the branch of `list` above that of `new`."""
        reversed_tuple = "    if command not in (" + ", ".join(f'"{word}"' for word in reversed(TUPLE_WORDS)) + "):\n"
        text = self.swap(self.source(), TUPLE, reversed_tuple)
        start, end = self.branch(text, '    if command == "list":')
        block = text[start:end]
        text = self.above(text[:start] + text[end:], '    if command == "new":\n', block + "\n")
        self.assertLess(text.index('    if command == "list":\n'), text.index('    if command == "new":\n'))
        self.assert_green(self.words(self.root_of(text)))

    def test_g5(self):
        """The manifest reordered: the keys of `excluded`, of `excluded_routes` and the ids of the
        runner's table reversed."""
        document = self.document()
        section = document["manifest_commands"]
        before = list(section["excluded"]), list(document["runner"]["commands"])
        section["excluded"] = dict(reversed(list(section["excluded"].items())))
        section["excluded_routes"] = {word: dict(reversed(list(routes.items())))
                                      for word, routes in reversed(list(section["excluded_routes"].items()))}
        document["runner"]["commands"] = dict(reversed(list(document["runner"]["commands"].items())))
        self.assertEqual((list(section["excluded"]), list(document["runner"]["commands"])),
                         (before[0][::-1], before[1][::-1]))
        self.assert_green(self.words(ROOT), document)

    def test_g6(self):
        """One more compare of a word that is already listed."""
        text = self.above(self.source(), TUPLE_LINE, '    if command == "run" and not rest:\n        pass\n\n')
        self.assert_green(self.words(self.root_of(text)))

    def test_g7(self):
        """A compare of a parameter named `command` OUTSIDE main (directly below the docstring of
        _json_refusal) is not a command word."""
        text = self.below(self.source(), '    summary / check ones)."""\n', '    if command == "frobnicate":\n        pass\n')
        function = next(node for node in ast.parse(text).body
                        if isinstance(node, ast.FunctionDef) and node.name == "_json_refusal")
        added = function.body[1]
        self.assertIsInstance(added, ast.If)
        self.assertEqual(ast.unparse(added.test), "command == 'frobnicate'")
        self.assert_green(self.words(self.root_of(text)))


if __name__ == "__main__":
    unittest.main()
