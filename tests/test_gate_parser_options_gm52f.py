"""GM.5.2.f: the maintenance gate of the parser option words (coverage manifest, part 1).

The reader mcp_server/surface.py (parser_options) lists the option words of every file of the tree
that holds an `.add_argument(` call, from the source. The section `manifest_parser_options` of
mcp_server/coverage.json gives each such file one place: under an id of the runner's table (each
word in the argv template of that id or with a reason), under a command that has no runner entry
(its words listed), or one reason for the file. This file holds the gate on the tree (E1 to E3,
I1), the deliberate failures (F1 to F10), the forms the reader refuses (U1 to U4) and the changes
that must leave the gate green (G1 to G8), with the further cases of the plan review (N2, AA2).

One test per row, named after it. Every F, U and G row that changes a source file runs on a COPY
made in the test's own temporary folder: a root that holds a copy of every file the reader walks,
with the recipe applied. The rows that change only the coverage document (E3, F5 to F8, G7, N2)
share ONE reading of the tree and change a fresh parse of the document. No file of the tree is
edited. A recipe that does not find its quoted text exactly once fails by assertion, and every
changed source text is parsed before the reader is called. A row that expects a refusal asserts
the SurfaceError, its kind, its file and its line. Every other row asserts first that the reader
did not raise, then the words it gave, then the problems: a red row exactly the expected ones,
each beginning with its file in single quotes and naming its word.

The literals below (Table A, the places of Table P, the never list, the three pairs of template
words no parser holds) are written out by hand: they are never computed from the manifest or
from the reader.

Row E2 compares the reader with the BUILT parser of seven files, each built in a child process
(one of the modules starts a Gmsh session on import). The seven are a hand-kept list: another
module-level builder function is not found by that row, and the words of the other eleven files
have no second method.

Imports no pipeline module: the standard library, mcp_server.coverage and mcp_server.surface.

Run with:
    python -m unittest tests.test_gate_parser_options_gm52f -v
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

SECTION = "manifest_parser_options"

# Table A: every file with an `.add_argument(` call and its option words (19 files, 73 pairs;
# 66 before GM.20.2.b gave tools/convergence.py the word --json; 67 before GM.20.2.c1 gave view.py
# the word --picture; 68 before G6.5.2.a gave tools/convergence.py the word --watch; 69 before
# G6.5.2.c gave it the word --allow; 70 before G6.5.2.f gave it --auto, --ratio and --max-steps).
TABLE_A = {
    "run.py": ("--no-vtu", "--verbose", "--no-report", "--accept-resource-risk", "--json"),
    "view.py": ("--geometry", "--tags", "--mesh", "--results", "--report", "--paraview", "--export-vtu",
                "--quality", "--field", "--fields", "--scale", "--increment", "--no-undeformed", "--no-open",
                "--screenshot", "--report-only",
                "--picture"),                                                  # GM.20.2.c1
    "tagging/pick.py": ("--list", "--list-edges", "--tag", "--tag-edge", "--run"),
    "tagging/resolve.py": ("--dim", "--criteria", "--tag", "--run"),
    "tagging/setup_run.py": ("--edit", "--verbose", "--config", "--no-physical-defaults"),
    "tagging/interactive.py": ("--run",),
    "tools/mesh_cli.py": ("--hex", "--target-nodes", "--size"),
    "tools/presolve_check.py": ("--json", "--project-error"),
    "tools/reaction_probe.py": ("--about", "--json"),
    "tools/check_solver_determinism.py": ("--threads", "--trials", "--sweep", "--unpinned"),
    "tools/convergence.py": ("--sizes", "--force", "--json", "--watch", "--allow", "--auto",
                             "--ratio", "--max-steps"),   # --watch: G6.5.2.a; --allow: G6.5.2.c; --auto, --ratio, --max-steps: G6.5.2.f
    "fixtures/make_le10_plate.py": ("--output",),
    "fixtures/make_symmetric_plate.py": ("--length", "--height", "--width", "--output"),
    "fixtures/make_test_beam.py": ("--length", "--height", "--width", "--output"),
    "tools/hex_solve_benchmark.py": ("--reference-report",),
    "tools/hex_transfinite_proof.py": ("--step", "--open-in-gmsh"),
    "tools/make_plastic_ld_benchmark.py": ("--cells", "--project", "--mesh", "--only", "--list"),
    "tools/sweep_classifier.py": ("--tolerance-deg",),
    "tools/hex_check.py": (),                                          # G6.3.2.a: one positional word only
}
PAIRS_A = sorted((name, word) for name, words in TABLE_A.items() for word in words)

# Table P: where each word stands (hand-kept).
RUNNER_OF = {"run.py": "run", "tools/mesh_cli.py": "mesh", "tagging/pick.py": "tag",
             "tagging/interactive.py": "tag", "tools/reaction_probe.py": "reaction",
             "tools/presolve_check.py": "presolve-check", "tagging/resolve.py": "tagging.resolve",
             "tagging/setup_run.py": "setup", "view.py": "view"}
TEMPLATE = (("run.py", "--json"),
            ("tools/mesh_cli.py", "--hex"), ("tools/mesh_cli.py", "--size"), ("tools/mesh_cli.py", "--target-nodes"),
            ("tagging/pick.py", "--list"), ("tagging/pick.py", "--list-edges"),
            ("tools/reaction_probe.py", "--about"), ("tools/reaction_probe.py", "--json"),
            ("tools/presolve_check.py", "--json"),
            ("tagging/resolve.py", "--dim"), ("tagging/resolve.py", "--criteria"),
            ("tagging/setup_run.py", "--config"), ("tagging/setup_run.py", "--no-physical-defaults"),
            ("view.py", "--report"), ("view.py", "--no-open"), ("view.py", "--fields"),
            ("view.py", "--increment"), ("view.py", "--scale"), ("view.py", "--no-undeformed"))
REASON = (("run.py", "--no-vtu"), ("run.py", "--verbose"), ("run.py", "--no-report"),
          ("run.py", "--accept-resource-risk"),
          ("tagging/pick.py", "--tag"), ("tagging/pick.py", "--tag-edge"), ("tagging/pick.py", "--run"),
          ("tagging/interactive.py", "--run"),
          ("tools/presolve_check.py", "--project-error"),
          ("tagging/resolve.py", "--tag"), ("tagging/resolve.py", "--run"),
          ("tagging/setup_run.py", "--edit"), ("tagging/setup_run.py", "--verbose"),
          ("view.py", "--geometry"), ("view.py", "--tags"), ("view.py", "--mesh"), ("view.py", "--results"),
          ("view.py", "--paraview"), ("view.py", "--export-vtu"), ("view.py", "--quality"),
          ("view.py", "--field"), ("view.py", "--screenshot"), ("view.py", "--report-only"),
          ("view.py", "--picture"))     # GM.20.2.c1: a word of the template of the id view-picture, not of view
COMMAND_OF = {"tools/convergence.py": "converge",
              "tools/check_solver_determinism.py": "check",
              "tools/hex_check.py": "hex-check"}                  # G6.3.2.a
ONE_REASON = ("fixtures/make_le10_plate.py", "fixtures/make_symmetric_plate.py", "fixtures/make_test_beam.py",
              "tools/hex_solve_benchmark.py", "tools/hex_transfinite_proof.py",
              "tools/make_plastic_ld_benchmark.py", "tools/sweep_classifier.py")

# Never a parameter (hand-kept): the word stands in the argv template of no entry.
NEVER_PARAMETERS = ("--accept-resource-risk", "--allow-stale-results")     # the second: GM.20.2.b1 (edit_run never takes it)
# Template words that no parser of the files under their id holds (hand-kept): the `--json` that
# is taken out of argv before parsing, and the one word `-` of `setup` (the value of --config that
# stands for standard input).
TEMPLATE_WORDS_NO_PARSER = (("mesh", "--json"), ("tag", "--json"), ("tagging.resolve", "--json"),
                            ("setup", "--json"), ("setup", "-"), ("view", "--json"))

# Row E2: the eight parsers a module-level function builds (module, function, file); hand-kept.
BUILDERS = (("run", "build_parser", "run.py"),
            ("tools.mesh_cli", "build_parser", "tools/mesh_cli.py"),
            ("tools.presolve_check", "build_parser", "tools/presolve_check.py"),
            ("tools.reaction_probe", "build_parser", "tools/reaction_probe.py"),
            ("tools.check_solver_determinism", "_build_parser", "tools/check_solver_determinism.py"),
            ("tagging.pick", "build_parser", "tagging/pick.py"),
            ("tagging.resolve", "build_parser", "tagging/resolve.py"),
            ("tagging.setup_run", "_parser", "tagging/setup_run.py"))

# The modules of the pipeline (and the two heavy libraries) the reader must never load.
PIPELINE = ("core", "cli", "run", "view", "tagging", "tools", "meshing", "solving", "postprocessing",
            "gmsh", "numpy")

# Recipe texts. Each must stand exactly once in its file.
MESH = "tools/mesh_cli.py"
A = "    return parser"                                   # a whole line of tools/mesh_cli.py
BUILDER = "def build_parser"                              # of tools/mesh_cli.py
PARSE = "    args = parser.parse_args(argv)"              # a whole line of view.py and of fixtures/make_test_beam.py
FOO = '    parser.add_argument("--foo", action="store_true")\n'
NAMED = "    parser.add_argument(EXTRA_FLAG)"
NEW_TOOL = ("import argparse\n"
            "def main():\n"
            "    parser = argparse.ArgumentParser()\n"
            '    parser.add_argument("--foo")\n')

_READ_ONCE = {}     # the bytes of the walked files and the reading of the tree, each made once


def pairs(options: dict) -> list:
    """The sorted (file, word) pairs of a reading."""
    return sorted({(name, word) for name, records in options.items() for word, _ in records})


def template_words(entry: dict) -> set:
    """The option words of an argv template, read by this test (not by the reader)."""
    words = set()
    for item in entry["argv"]:
        if isinstance(item, str):
            if item.startswith("-"):
                words.add(item)
        elif "word" in item:
            words.add(item["word"])
        elif "option" in item:
            words.add(item["option"])
        elif "joined" in item:
            words.add(item["joined"].rstrip("="))
    return words


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)
        self.count = 0

    # ------------------------------------------------------------------ the tree and its copies
    def tree(self) -> dict:
        """{name: bytes} of every file the reader walks, read once for the whole file."""
        if "files" not in _READ_ONCE:
            try:
                names = surface.pipeline_files(ROOT)
            except surface.SurfaceError as error:
                self.fail(f"the tree could not be listed: {error}")
            _READ_ONCE["files"] = {name: ROOT.joinpath(*name.split("/")).read_bytes() for name in names}
        return _READ_ONCE["files"]

    def text(self, name: str) -> str:
        # WINDOWS-UNTESTED [W-065]: the recipes match whole lines that end with a line feed and count lines by splitting at line feeds, so a tree checked out with CRLF line endings is assumed not to occur (the recipes would then fail by assertion, "not found exactly once") | RISK: LOW | VERIFY: a Windows run of this file passes rows F1 and U1, which find their line and compare the line number
        return self.tree()[name].decode("utf-8")

    def copy(self, changed=None, removed=(), added=None) -> Path:
        """A root in the test's own temporary folder that holds every file the reader walks:
        `changed` = {name: new text}, `removed` = names left out, `added` = {name: text} of files
        the tree does not hold. Every changed or added text must parse before the reader is called."""
        files = self.tree()
        changed, added = dict(changed or {}), dict(added or {})
        for name in (*changed, *removed):
            self.assertIn(name, files)
        for name in added:
            self.assertNotIn(name, files)
        for name, text in (*changed.items(), *added.items()):
            try:
                ast.parse(text)
            except SyntaxError as error:
                self.fail(f"the recipe made a copy of {name} that does not parse: {error}")
        self.count += 1
        root = self.tmp / f"root_{self.count}"
        made = set()
        for name, data in (*files.items(), *((name, text.encode("utf-8")) for name, text in added.items())):
            if name in removed:
                continue
            path = root.joinpath(*name.split("/"))
            if path.parent not in made:
                path.parent.mkdir(parents=True, exist_ok=True)
                made.add(path.parent)
            path.write_bytes(changed[name].encode("utf-8") if name in changed else data)
        return root

    # ------------------------------------------------------------------ recipes on a text
    def swap(self, text: str, old: str, new: str) -> str:
        self.assertEqual(text.count(old), 1, f"recipe text not found exactly once: {old!r}")
        return text.replace(old, new)

    def line_of(self, text: str, line: str) -> int:
        """The number of the ONE line of `text` that equals `line`, counted here, not by the reader."""
        lines = text.split("\n")
        self.assertEqual(lines.count(line), 1, f"the line does not stand exactly once: {line!r}")
        return lines.index(line) + 1

    def above_line(self, text: str, line: str, new: str) -> str:
        """`new` (whole lines) put above the ONE line of `text` that equals `line`."""
        at = self.line_of(text, line) - 1
        lines = text.split("\n")
        return "\n".join(lines[:at]) + "\n" + new + "\n".join(lines[at:])

    def above_text(self, text: str, part: str, new: str) -> str:
        """`new` (whole lines) put above the ONE line of `text` that holds `part`."""
        self.assertEqual(text.count(part), 1, f"recipe text not found exactly once: {part!r}")
        start = text.rfind("\n", 0, text.index(part)) + 1
        return text[:start] + new + text[start:]

    def without_lines(self, text: str, line: str, count: int = 1) -> str:
        """`text` without the ONE line that equals `line` and the count - 1 lines below it."""
        at = self.line_of(text, line) - 1
        lines = text.split("\n")
        return "\n".join(lines[:at] + lines[at + count:])

    # ------------------------------------------------------------------ the reader
    def options(self, root) -> dict:
        """parser_options; a SurfaceError here is a FAILED ASSERTION that carries the error's text."""
        try:
            return surface.parser_options(root)
        except surface.SurfaceError as error:
            self.fail(f"the reader raised: {error}")

    def head(self) -> dict:
        """The ONE reading of the tree that the rows on the document share (a copy of it)."""
        if "options" not in _READ_ONCE:
            _READ_ONCE["options"] = self.options(ROOT)
        return {name: list(records) for name, records in _READ_ONCE["options"].items()}

    def assert_refused(self, root, name: str, line: int) -> None:
        """The reader refuses `root` with a SurfaceError of kind `option word` that names this file
        and this line: never a word list."""
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.parser_options(root)
        error = raised.exception
        self.assertEqual((error.kind, error.line), ("option word", line), str(error))
        self.assertIn("[option word]", str(error))
        self.assertIn(f"{name} line {line}:", str(error))

    # ------------------------------------------------------------------ the gate
    def coverage_text(self) -> str:
        return (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")

    def document(self) -> dict:
        """A fresh parse of the coverage file of the tree: the caller may change it."""
        return json.loads(self.coverage_text())

    def loads(self, document: dict) -> dict:
        """`document` still loads as the runner's table (mcp_server.coverage.load); returns it."""
        self.count += 1
        path = self.tmp / f"coverage_{self.count}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        try:
            coverage.load(path)
        except coverage.CoverageError as error:
            self.fail(f"the recipe made a document that does not load: {error}")
        return document

    def problems(self, options, document=None, pairs_no_parser=TEMPLATE_WORDS_NO_PARSER) -> list:
        """check_parser_options with the literals of this file; a SurfaceError is a FAILED ASSERTION."""
        try:
            return surface.check_parser_options(options, self.document() if document is None else document,
                                                never_parameters=NEVER_PARAMETERS,
                                                template_words_no_parser=pairs_no_parser)
        except surface.SurfaceError as error:
            self.fail(f"the check raised: {error}")

    def assert_red(self, problems: list, expected: list) -> None:
        """The gate is red by exactly the expected problems. `expected` = (place, word) pairs: ONE
        problem begins with the place in single quotes and a colon and names the word in single
        quotes (word None: a problem of the file as a whole)."""
        self.assertNotEqual(problems, [], "no problem: the gate is green")
        for place, word in expected:
            hits = [text for text in problems
                    if text.startswith(f"'{place}': ") and (word is None or f"'{word}'" in text)]
            self.assertEqual(len(hits), 1, f"not exactly one problem of {place!r} with {word!r}: {problems}")
        self.assertEqual(len(problems), len(expected), problems)

    def assert_green(self, options, document=None) -> None:
        """The 18 files and the 65 pairs of Table A first, then no problem."""
        self.assertEqual(sorted(options), sorted(TABLE_A))
        self.assertEqual(pairs(options), PAIRS_A)
        self.assertEqual(self.problems(options, document), [])


class OnTheTree(_Rows):
    def child(self, code: str):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["FEA_NO_GUI"] = "1"
        return subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=LIMIT)

    def test_e1(self):
        """On the tree the reader gives exactly Table A: the 18 files, and for each its words."""
        self.assertEqual((len(TABLE_A), len(PAIRS_A), len(set(PAIRS_A))), (19, 73, 73))     # 18 files before G6.3.2.a (tools/hex_check.py, no option word); 67 before GM.20.2.c1 (`--picture` of view.py); 68 before G6.5.2.a (`--watch` of tools/convergence.py); 69 before G6.5.2.c (`--allow` of tools/convergence.py); 70 before G6.5.2.f (`--auto`, `--ratio`, `--max-steps` of tools/convergence.py)
        options = self.options(ROOT)
        self.assertEqual(sorted(options), sorted(TABLE_A))
        self.assertNotIn("mcp_server/surface.py", options)
        for name, words in TABLE_A.items():
            with self.subTest(file=name):
                self.assertEqual(sorted(word for word, _ in options[name]), sorted(words))
        self.assertEqual(pairs(options), PAIRS_A)
        for name, records in options.items():
            self.assertEqual(records, sorted(records), name)
            self.assertTrue(all(type(word) is str and type(line) is int and line > 0 for word, line in records), name)
        # The line of a word is the line of `.add_argument(`: a word on the line after it, and the
        # one word that is given by a name.
        text = self.text("tools/sweep_classifier.py")
        self.assertEqual(options["tools/sweep_classifier.py"],
                         [("--tolerance-deg", self.line_of(text, "    parser.add_argument("))])
        text = self.text("run.py")
        line = self.line_of(text, "        parser.add_argument(JSON_FLAG, action=\"store_true\", help=argparse.SUPPRESS)")
        self.assertIn(("--json", line), options["run.py"])
        self.assertEqual(text.count('JSON_FLAG = "--json"'), 1)

    def test_e2(self):
        """The BUILT parser of the seven module-level builders, each built in a child process, has
        the option strings the reader gives for its file (`-h` and `--help` set aside). All seven
        are compared; a child that fails is a failed assertion."""
        options = self.head()
        compared = []
        for module, function, name in BUILDERS:
            with self.subTest(module=module):
                code = ("import json, sys\n"
                        f"import {module} as module\n"
                        f"parser = module.{function}()\n"
                        "words = sorted({text for action in parser._actions for text in action.option_strings})\n"
                        "sys.stdout.write(json.dumps(words))\n")
                done = self.child(code)
                self.assertEqual((done.returncode, done.stderr), (0, b""), done.stdout)
                try:
                    built = json.loads(done.stdout)
                except ValueError:
                    self.fail(f"the child of {module} did not print one JSON list: {done.stdout!r}")
                self.assertIn("--help", built)
                self.assertIn(name, options)
                self.assertEqual(sorted(set(built) - {"-h", "--help"}), sorted({word for word, _ in options[name]}))
                self.assertEqual(sorted(set(built) - {"-h", "--help"}), sorted(TABLE_A[name]))
                compared.append(module)
        self.assertEqual(len(BUILDERS), 8)
        self.assertEqual(compared, [module for module, _, _ in BUILDERS])

    def test_e3(self):
        """The gate on the tree is green, and every (file, word) has the place of Table P: 19 words
        in a template, 24 with a reason, 6 covered by a command, 7 files with one reason."""
        options = self.head()
        document = self.loads(self.document())
        self.assertEqual(self.problems(options, document), [])
        self.assertNotIn(SECTION, document["runner"])
        section = document[SECTION]
        commands = document["runner"]["commands"]
        excluded = document["manifest_commands"]["excluded"]
        self.assertEqual(sorted(section), sorted(TABLE_A))
        self.assertEqual((len(set(TEMPLATE)), len(set(REASON)), len(ONE_REASON)), (19, 24, 7))     # 23 with a reason before GM.20.2.c1 (`--picture` of view.py)
        self.assertEqual(sorted((*RUNNER_OF, *COMMAND_OF, *ONE_REASON)), sorted(TABLE_A))
        for name, identifier in RUNNER_OF.items():
            with self.subTest(file=name):
                entry = section[name]
                self.assertEqual(sorted(entry), ["reasons", "runner_id"])
                self.assertEqual(entry["runner_id"], identifier)
                in_template = {word for held, word in TEMPLATE if held == name}
                with_reason = {word for held, word in REASON if held == name}
                self.assertEqual(set(entry["reasons"]), with_reason)
                self.assertLessEqual(in_template, template_words(commands[identifier]))
                self.assertEqual(with_reason & template_words(commands[identifier]), set())
                self.assertEqual(sorted(in_template | with_reason), sorted(TABLE_A[name]))
                self.assertEqual(in_template & with_reason, set())
        covered = 0
        for name, command in COMMAND_OF.items():
            with self.subTest(file=name):
                entry = section[name]
                self.assertEqual(sorted(entry), ["command", "words"])
                self.assertEqual(entry["command"], command)
                self.assertIn(command, excluded)
                self.assertNotIn(command, commands)
                self.assertEqual(sorted(entry["words"]), sorted(TABLE_A[name]))
                covered += len(entry["words"])
        self.assertEqual(covered, 12)     # 6 before GM.20.2.b (`--json` of converge); 7 before G6.5.2.a (`--watch` of converge); 8 before G6.5.2.c (`--allow` of converge); 9 before G6.5.2.f (`--auto`, `--ratio`, `--max-steps` of converge)
        for name in ONE_REASON:
            with self.subTest(file=name):
                self.assertEqual(sorted(section[name]), ["reason"])
        self.assertEqual(sum(len(TABLE_A[name]) for name in ONE_REASON), 18)
        reasons = [text for name in RUNNER_OF for text in section[name]["reasons"].values()]
        reasons += [section[name]["reason"] for name in ONE_REASON]
        self.assertEqual(len(reasons), 31)     # 30 before GM.20.2.c1 (`--picture` of view.py)
        self.assertTrue(all(type(text) is str and text.strip() for text in reasons))
        for word in NEVER_PARAMETERS:
            self.assertEqual([name for name, entry in commands.items() if word in template_words(entry)], [])
        self.assertEqual(len(TEMPLATE_WORDS_NO_PARSER), 6)
        for identifier, word in TEMPLATE_WORDS_NO_PARSER:
            self.assertIn(word, template_words(commands[identifier]))
            self.assertEqual([name for name, under in RUNNER_OF.items()
                              if under == identifier and word in TABLE_A[name]], [])

    def test_i1(self):
        """A child process imports the reader, reads the option words of the tree and runs the
        check: no pipeline module, Gmsh or numpy is loaded, and nothing is printed. Exit 7 = a
        module of PIPELINE was loaded, 8 = the reading or the check was not the expected one."""
        code = (
            "import json, sys\n"
            "import mcp_server.surface as surface\n"
            "options = surface.parser_options('.')\n"
            "with open('mcp_server/coverage.json', encoding='utf-8') as handle:\n"
            "    document = json.load(handle)\n"
            f"problems = surface.check_parser_options(options, document, {NEVER_PARAMETERS!r},\n"
            f"                                        {TEMPLATE_WORDS_NO_PARSER!r})\n"
            f"loaded = [name for name in sys.modules if name.split('.')[0] in {PIPELINE!r}]\n"
            "wrong = len(options) != 19 or sum(len(records) for records in options.values()) != 73 or problems\n"
            "sys.exit(7 if loaded else 8 if wrong else 0)\n"
        )
        done = self.child(code)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))

    def test_c1(self):
        """The new kind stands in OPTION_KINDS, not in KINDS; the docstring of SurfaceError names
        both tuples; the standard library is all the reader imports."""
        self.assertEqual(surface.OPTION_KINDS, ("option word",))
        self.assertNotIn("option word", surface.KINDS)
        self.assertEqual(len(surface.KINDS), 11)
        for name in ("KINDS", "OPTION_KINDS"):
            self.assertIn(name, surface.SurfaceError.__doc__)
        tree = ast.parse(self.text("mcp_server/surface.py"))
        imported = sorted(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        self.assertEqual(imported, ["ast", "os"])
        self.assertEqual([node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)], [])


class Failures(_Rows):
    # ---- a change of a parser that the manifest does not follow
    def test_f1(self):
        """An option added to the parser of tools/mesh_cli.py: red, the file, the word."""
        text = self.above_line(self.text(MESH), A, FOO)
        options = self.options(self.copy({MESH: text}))
        self.assertEqual(pairs(options), sorted(PAIRS_A + [(MESH, "--foo")]))
        self.assert_red(self.problems(options), [(MESH, "--foo")])

    def test_f2(self):
        """An option added to a parser built INSIDE main (view.py): on the parser, and on its group."""
        cases = (("parser", PARSE, FOO, self.above_line),
                 ("group", '    parser.add_argument("--quality", action="store_true",',
                  '    what.add_argument("--foo", action="store_true")\n', self.above_line))
        for label, line, new, recipe in cases:
            with self.subTest(on=label):
                text = recipe(self.text("view.py"), line, new)
                options = self.options(self.copy({"view.py": text}))
                self.assertEqual(pairs(options), sorted(PAIRS_A + [("view.py", "--foo")]))
                self.assert_red(self.problems(options), [("view.py", "--foo")])

    def test_f3(self):
        """An option taken out of a parser while the manifest keeps it: a word of a template, a word
        with a reason, a word of a list."""
        cases = ((MESH, '    parser.add_argument("--target-nodes", type=int, default=None, metavar="N")', 1,
                  "--target-nodes"),
                 ("run.py", '    parser.add_argument("--no-vtu", action="store_true",', 2, "--no-vtu"),
                 ("view.py", '    what.add_argument("--mesh", action="store_true", help="Show the generated mesh.")', 1,
                  "--mesh"))
        for name, line, count, word in cases:
            with self.subTest(file=name):
                text = self.without_lines(self.text(name), line, count)
                options = self.options(self.copy({name: text}))
                self.assertEqual(pairs(options), [pair for pair in PAIRS_A if pair != (name, word)])
                self.assert_red(self.problems(options), [(name, word)])

    def test_f4(self):
        """A new file with a parser; a file of the manifest that is gone; a new file whose parser
        has positionals only (it is listed with no word)."""
        with self.subTest(case="a new file"):
            options = self.options(self.copy(added={"tools/new_tool.py": NEW_TOOL}))
            self.assertEqual(pairs(options), sorted(PAIRS_A + [("tools/new_tool.py", "--foo")]))
            self.assert_red(self.problems(options), [("tools/new_tool.py", None)])
        with self.subTest(case="a file removed"):
            options = self.options(self.copy(removed=("fixtures/make_le10_plate.py",)))
            self.assertEqual(pairs(options), [pair for pair in PAIRS_A if pair[0] != "fixtures/make_le10_plate.py"])
            self.assert_red(self.problems(options), [("fixtures/make_le10_plate.py", None)])
        with self.subTest(case="positionals only"):
            positional = self.swap(NEW_TOOL, '    parser.add_argument("--foo")\n', '    parser.add_argument("step_file")\n')
            options = self.options(self.copy(added={"tools/new_tool.py": positional}))
            self.assertEqual(options.get("tools/new_tool.py"), [])
            self.assertEqual(pairs(options), PAIRS_A)
            self.assert_red(self.problems(options), [("tools/new_tool.py", None)])

    def test_f9(self):
        """A call with two names: both are read. Red with the short word and with the long one."""
        text = self.above_line(self.text(MESH), A, '    parser.add_argument("-f", "--foo", action="store_true")\n')
        options = self.options(self.copy({MESH: text}))
        self.assertEqual(pairs(options), sorted(PAIRS_A + [(MESH, "-f"), (MESH, "--foo")]))
        self.assert_red(self.problems(options), [(MESH, "-f"), (MESH, "--foo")])

    def test_f10(self):
        """A word given by a name that the file binds once, at module level, to one text literal is
        read: red by the word, no refusal."""
        text = self.above_text(self.text(MESH), BUILDER, 'EXTRA_FLAG = "--foo"\n')
        text = self.above_line(text, A, NAMED + "\n")
        options = self.options(self.copy({MESH: text}))
        self.assertEqual(pairs(options), sorted(PAIRS_A + [(MESH, "--foo")]))
        self.assertIn(("--foo", self.line_of(text, NAMED)), options[MESH])
        self.assert_red(self.problems(options), [(MESH, "--foo")])

    # ---- a change of the manifest (ONE reading of the tree)
    def test_f5(self):
        """Never a parameter: the word put into the argv template of `run`, with its reason kept
        (two problems: in both, and never) and with its reason taken out (one: never)."""
        text = self.swap(self.coverage_text(),
                         '"argv": ["run", {"value": "project"}, {"value": "run"}, "--json"],',
                         '"argv": ["run", {"value": "project"}, {"value": "run"}, "--accept-resource-risk", '
                         '"memory_budget", "--json"],')
        options = self.head()
        document = self.loads(json.loads(text))
        self.assert_red(self.problems(options, document),
                        [("run.py", "--accept-resource-risk"), ("runner.commands.run", "--accept-resource-risk")])
        document = self.loads(json.loads(text))
        del document[SECTION]["run.py"]["reasons"]["--accept-resource-risk"]
        self.assert_red(self.problems(options, document), [("runner.commands.run", "--accept-resource-risk")])

    def test_f6(self):
        """A word taken out of an argv template while its parser keeps it: a flag form, a joined form."""
        options = self.head()
        text = self.swap(self.coverage_text(), ' {"flag": "hex", "word": "--hex"},', "")
        self.assert_red(self.problems(options, self.loads(json.loads(text))), [(MESH, "--hex")])
        text = self.swap(self.coverage_text(), '{"joined": "--about=", "value": "about"}, ', "")
        self.assert_red(self.problems(options, self.loads(json.loads(text))), [("tools/reaction_probe.py", "--about")])

    def test_f7(self):
        """A reason that is not a non-empty text: of a word (empty, white space, null), of a file;
        a file under a command that is no longer a key of manifest_commands.excluded."""
        options = self.head()
        for reason in ("", " ", None):
            with self.subTest(reason=reason):
                document = self.document()
                document[SECTION]["run.py"]["reasons"]["--no-vtu"] = reason
                self.assert_red(self.problems(options, self.loads(document)), [("run.py", "--no-vtu")])
        document = self.document()
        document[SECTION]["tools/sweep_classifier.py"]["reason"] = ""
        self.assert_red(self.problems(options, self.loads(document)), [("tools/sweep_classifier.py", None)])
        document = self.document()
        del document["manifest_commands"]["excluded"]["converge"]
        self.assert_red(self.problems(options, self.loads(document)), [("tools/convergence.py", None)])

    def test_f8(self):
        """In both places: a reason given to a word that the template keeps."""
        document = self.document()
        document[SECTION][MESH]["reasons"]["--hex"] = "It has a parameter."
        self.assert_red(self.problems(self.head(), self.loads(document)), [(MESH, "--hex")])

    def test_n2a(self):
        """A file put under a `command` that is an id of the runner's table (`run`, `mesh`: both are
        keys of manifest_commands.excluded too): red, the file."""
        options = self.head()
        for command in ("run",):
            with self.subTest(command=command):
                document = self.document()
                self.assertIn(command, document["manifest_commands"]["excluded"])
                document[SECTION]["tools/convergence.py"]["command"] = command
                self.assert_red(self.problems(options, self.loads(document)), [("tools/convergence.py", None)])

    def test_n2b(self):
        """The pairs of template words no parser holds: a pair left out (one problem for EACH file
        under the id), and a pair too many (an id no file stands under, a word the template does
        not hold, a word a file under the id holds)."""
        options = self.head()
        fewer = tuple(pair for pair in TEMPLATE_WORDS_NO_PARSER if pair != ("tag", "--json"))
        self.assert_red(self.problems(options, pairs_no_parser=fewer),
                        [("tagging/interactive.py", "--json"), ("tagging/pick.py", "--json")])
        for pair, place in ((("list", "--json"), "runner.commands.list"),
                            (("frobnicate", "--json"), "runner.commands.frobnicate"),
                            (("mesh", "--frob"), MESH),
                            (("reaction", "--json"), "tools/reaction_probe.py")):
            with self.subTest(pair=pair):
                self.assert_red(self.problems(options, pairs_no_parser=TEMPLATE_WORDS_NO_PARSER + (pair,)),
                                [(place, pair[1])])

    def test_n2e(self):
        """A coverage document without the objects the check reads: the SurfaceError `manifest`. An
        entry of the section that has not one of the three forms: a problem of its file, never an
        exception."""
        options = self.head()
        for at, breaker in enumerate((
                lambda d: d.pop(SECTION),
                lambda d: d.update({SECTION: []}),
                lambda d: d.pop("manifest_commands"),
                lambda d: d["manifest_commands"].pop("excluded"),
                lambda d: d["runner"].pop("commands"),
                lambda d: d["runner"]["commands"]["list"].update(argv="list --json"),
                lambda d: d["runner"]["commands"]["list"].update(argv=["list", 5]),
                lambda d: d["runner"]["commands"]["list"].update(argv=["list", {"flag": "x", "word": 5}]))):
            with self.subTest(broken=at):
                document = self.document()
                breaker(document)
                with self.assertRaises(surface.SurfaceError) as raised:
                    surface.check_parser_options(options, document, NEVER_PARAMETERS, TEMPLATE_WORDS_NO_PARSER)
                self.assertEqual(raised.exception.kind, "manifest")
                self.assertIn("[manifest] the coverage document:", str(raised.exception))
        words = list(TABLE_A["tools/convergence.py"])
        for name, entry in (("tools/convergence.py", []), ("tools/convergence.py", {}), ("tools/convergence.py", "x"), ("tools/convergence.py", None),
                            ("tools/convergence.py", {"command": "converge"}),
                            ("tools/convergence.py", {"command": "converge", "words": "--sizes"}),
                            ("tools/convergence.py", {"command": "converge", "words": [*words, 5]}),
                            ("tools/convergence.py", {"command": "frobnicate", "words": words}),
                            ("tools/convergence.py", {"command": ["converge"], "words": words}),
                            ("tools/convergence.py", {"command": "converge", "words": words, "reason": "x"}),
                            ("tools/convergence.py", {"reason": "x", "reasons": {}}),
                            ("run.py", {"runner_id": "run"}),
                            ("run.py", {"runner_id": "run", "reasons": []}),
                            ("run.py", {"runner_id": "frobnicate", "reasons": {}}),
                            ("run.py", {"runner_id": ["run"], "reasons": {}}),
                            ("run.py", {"runner_id": "run", "reasons": {}, "words": []})):
            with self.subTest(file=name, entry=entry):
                document = self.document()
                document[SECTION][name] = entry
                self.assert_red(self.problems(options, document), [(name, None)])


class Refusals(_Rows):
    def refused(self, text: str, call: str = NAMED) -> None:
        """The copy with this tools/mesh_cli.py is refused on the line of `call`."""
        self.assert_refused(self.copy({MESH: text}), MESH, self.line_of(text, call))

    def named(self, module_lines: str, function_lines: str = "") -> str:
        """tools/mesh_cli.py with `module_lines` above `def build_parser` and, above A, the
        `function_lines` and the call `parser.add_argument(EXTRA_FLAG)`."""
        text = self.text(MESH)
        self.assertNotIn("EXTRA_FLAG", text)
        if module_lines:
            text = self.above_text(text, BUILDER, module_lines)
        return self.above_line(text, A, function_lines + NAMED + "\n")

    def test_u1(self):
        """A word given by a name that the file does not bind."""
        self.refused(self.named(""))

    def test_u2(self):
        """A word given by an expression; by an f-string."""
        for call in ('    parser.add_argument("--" + "foo")', "    parser.add_argument(f\"--{'foo'}\")"):
            with self.subTest(call=call):
                self.refused(self.above_line(self.text(MESH), A, call + "\n"), call)

    def test_u3(self):
        """A word given by a starred item."""
        call = '    parser.add_argument(*("--foo",))'
        self.refused(self.above_line(self.text(MESH), A, call + "\n"), call)

    def test_u4(self):
        """A name that is not bound as the rule wants: twice at module level; inside the function
        only; imported; and, beside ONE `NAME = "text"` statement of the module body, a second
        binding inside the function, an augmented assignment, an import alias."""
        with self.subTest(case="bound twice at module level"):
            self.refused(self.named('EXTRA_FLAG = "--foo"\nEXTRA_FLAG = "--bar"\n'))
        with self.subTest(case="bound inside the function"):
            call = "    parser.add_argument(extra)"
            self.refused(self.above_line(self.text(MESH), A, '    extra = "--foo"\n' + call + "\n"), call)
        with self.subTest(case="imported"):
            call = "    parser.add_argument(FLAG)"
            text = self.above_text(self.text(MESH), BUILDER, "from core.json_stdout import FLAG\n")
            self.refused(self.above_line(text, A, call + "\n"), call)
        with self.subTest(case="a second binding inside the function"):
            self.refused(self.named('EXTRA_FLAG = "--foo"\n', '    EXTRA_FLAG = "--bar"\n'))
        with self.subTest(case="an augmented assignment"):
            self.refused(self.named('EXTRA_FLAG = "--foo"\nEXTRA_FLAG += "-bar"\n'))
        with self.subTest(case="an import alias"):
            self.refused(self.named('EXTRA_FLAG = "--foo"\nfrom core.json_stdout import FLAG as EXTRA_FLAG\n'))

    def small(self, source: str) -> Path:
        """A root that holds ONE file, tool.py, with this source (it must parse)."""
        ast.parse(source)
        self.count += 1
        root = self.tmp / f"small_{self.count}"
        root.mkdir()
        (root / "tool.py").write_text(source, encoding="utf-8")
        return root

    def test_u4_bindings(self):
        """The further forms of a binding, each on a root of one small file: with ONE
        `EXTRA_FLAG = "--foo"` statement of the module body beside it, each is a second binding
        and the call is refused on its line; the same file without the further form is read."""
        call = "    parser.add_argument(EXTRA_FLAG)"
        base = 'import argparse\nEXTRA_FLAG = "--foo"\n{above}def build():\n    parser = argparse.ArgumentParser()\n{inside}' + call + "\n{below}"
        self.assertEqual(self.options(self.small(base.format(above="", inside="", below=""))), {"tool.py": [("--foo", 5)]})
        cases = (("above", "def other(EXTRA_FLAG):\n    return EXTRA_FLAG\n"),            # a parameter
                 ("above", "other = lambda EXTRA_FLAG: EXTRA_FLAG\n"),
                 ("above", "for EXTRA_FLAG in ():\n    pass\n"),
                 ("above", "with open(__file__) as EXTRA_FLAG:\n    pass\n"),
                 ("above", "try:\n    pass\nexcept ValueError as EXTRA_FLAG:\n    pass\n"),
                 ("above", "if (EXTRA_FLAG := 'x'):\n    pass\n"),
                 ("above", "EXTRA_FLAG: str = '--bar'\n"),
                 ("above", "EXTRA_FLAG, OTHER = '--bar', '--baz'\n"),
                 ("above", "[EXTRA_FLAG for EXTRA_FLAG in ()]\n"),
                 ("above", "import os as EXTRA_FLAG\n"),
                 ("above", "import EXTRA_FLAG\n"),
                 ("above", "from os import *\n"),
                 ("above", "del EXTRA_FLAG\n"),
                 ("below", "def EXTRA_FLAG():\n    pass\n"),
                 ("below", "class EXTRA_FLAG:\n    pass\n"),
                 ("below", "def other():\n    global EXTRA_FLAG\n"),
                 ("inside", "    global EXTRA_FLAG\n"),
                 ("inside", "    def inner():\n        nonlocal parser\n        global EXTRA_FLAG\n"))
        if sys.version_info >= (3, 10):      # a `match` statement needs Python 3.10 to parse
            cases += (("above", "match 1:\n    case EXTRA_FLAG:\n        pass\n"),
                      ("above", "match [1]:\n    case [*EXTRA_FLAG]:\n        pass\n"),
                      ("above", "match {}:\n    case {**EXTRA_FLAG}:\n        pass\n"))
        if sys.version_info >= (3, 12):      # a type parameter needs Python 3.12 to parse
            cases += (("below", "def other[EXTRA_FLAG]():\n    pass\n"),)
        for place, lines in cases:
            with self.subTest(lines=lines):
                source = base.format(**{"above": "", "inside": "", "below": "", place: lines})
                self.assert_refused(self.small(source), "tool.py", self.line_of(source, call))
        # ONE binding that is no `NAME = "text"` statement of the module body with one target.
        only = 'import argparse\n{binding}def build():\n    parser = argparse.ArgumentParser()\n' + call + "\n"
        for binding in ('EXTRA_FLAG: str = "--foo"\n', 'EXTRA_FLAG = OTHER = "--foo"\n', 'EXTRA_FLAG = ("--foo")[:]\n',
                        "EXTRA_FLAG = 5\n", 'if True:\n    EXTRA_FLAG = "--foo"\n', 'EXTRA_FLAG = "--" "foo" + ""\n'):
            with self.subTest(binding=binding):
                source = only.format(binding=binding)
                self.assert_refused(self.small(source), "tool.py", self.line_of(source, call))
        # A literal that is no text; a call; an attribute.
        for argument in ("5", "b'--foo'", "str('--foo')", "argparse.SUPPRESS", "None"):
            with self.subTest(argument=argument):
                call_line = f"    parser.add_argument({argument})"
                source = f"import argparse\ndef build():\n    parser = argparse.ArgumentParser()\n{call_line}\n"
                self.assert_refused(self.small(source), "tool.py", self.line_of(source, call_line))

    def test_aa2(self):
        """What is parsed and what is listed, on roots of small files: a name bound once to a text
        without a dash is a positional; a file with no such call is not listed; a file that does
        not hold the text `add_argument` is not parsed, so its syntax error is not reported; a
        file that holds the text and does not parse is `not parseable` with its file; a root that
        is no folder is `missing`."""
        root = self.small('import argparse\nNAME = "step_file"\nparser = argparse.ArgumentParser()\n'
                          'parser.add_argument(NAME)\nparser.add_argument("--foo", "-f", dest="x")\n'
                          'parser.add_argument("--foo")\n')
        self.assertEqual(self.options(root), {"tool.py": [("--foo", 5), ("--foo", 6), ("-f", 5)]})
        (root / "plain.py").write_text('TEXT = "add_argument"\n', encoding="utf-8")
        (root / "broken.py").write_text("def broken(:\n", encoding="utf-8")
        self.assertEqual(sorted(self.options(root)), ["tool.py"])
        (root / "broken.py").write_text("def broken(:\n    parser.add_argument('--foo')\n", encoding="utf-8")
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.parser_options(root)
        self.assertEqual((raised.exception.kind, raised.exception.line), ("not parseable", 1))
        self.assertIn("[not parseable] broken.py line 1:", str(raised.exception))
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.parser_options(self.tmp / "absent")
        self.assertEqual(raised.exception.kind, "missing")


class StaysGreen(_Rows):
    def test_g1(self):
        """A dash word in a help text; a dash word as the value of a keyword."""
        text = self.swap(self.text(MESH), 'help="Element size in mm (bypasses the sizing loop, not the guard).")',
                         'help="Element size in mm; not --foo.")')
        self.assert_green(self.options(self.copy({MESH: text})))
        text = self.swap(self.text("view.py"), '    parser.add_argument("--field", type=str, default=None,\n',
                         '    parser.add_argument("--field", type=str, default="--foo",\n')
        self.assert_green(self.options(self.copy({"view.py": text})))

    def test_g2(self):
        """The calls of a parser reordered: the `--json` call of tools/presolve_check.py put below
        the `--project-error` call."""
        name = "tools/presolve_check.py"
        line = '    parser.add_argument("--json", action="store_true", help="print the result as JSON only")'
        text = self.above_line(self.without_lines(self.text(name), line), A, line + "\n")
        lines = text.split("\n")
        self.assertEqual(lines.index(A) - 1, lines.index(line))
        self.assertLess(text.index('"--project-error"'), text.index('"--json"'))
        self.assert_green(self.options(self.copy({name: text})))

    def test_g3(self):
        """A positional renamed."""
        text = self.swap(self.text(MESH), '    parser.add_argument("run_name")\n', '    parser.add_argument("run")\n')
        self.assert_green(self.options(self.copy({MESH: text})))

    def test_g4(self):
        """Reformatted: a call over three lines with a space before the bracket and single quotes;
        the one binding of JSON_FLAG with single quotes and a comment."""
        text = self.swap(self.text("view.py"), '    what.add_argument("--geometry", action="store_true",\n',
                         "    what.add_argument (\n        '--geometry',\n        action=\"store_true\",\n")
        options = self.options(self.copy({"view.py": text}))
        self.assertIn(("--geometry", self.line_of(text, "    what.add_argument (")), options.get("view.py", []))
        self.assert_green(options)
        text = self.swap(self.text("run.py"), 'JSON_FLAG = "--json"\n', "JSON_FLAG = '--json'  # the word\n")
        self.assert_green(self.options(self.copy({"run.py": text})))

    def test_g5(self):
        """A file with a parser in tests/ and in tests_windows/: the folders are not walked."""
        for folder in ("tests", "tests_windows"):
            with self.subTest(folder=folder):
                root = self.copy(added={f"{folder}/helper_parser.py": NEW_TOOL})
                self.assertTrue((root / folder / "helper_parser.py").is_file())
                self.assert_green(self.options(root))

    def test_g6(self):
        """A comment and a text statement that look like a call."""
        text = self.above_line(self.text(MESH), A,
                               '    # parser.add_argument("--foo")\n    "parser.add_argument(\'--foo\')"\n')
        self.assert_green(self.options(self.copy({MESH: text})))

    def test_g7(self):
        """The manifest reordered: the keys of the section, the words of each list and the keys of
        each `reasons` reversed."""
        document = self.document()
        section = document[SECTION]
        before = list(section)
        reordered = {}
        for name in reversed(before):
            entry = dict(section[name])
            if "words" in entry:
                entry["words"] = entry["words"][::-1]
            if "reasons" in entry:
                entry["reasons"] = dict(reversed(list(entry["reasons"].items())))
            reordered[name] = entry
        document[SECTION] = reordered
        self.assertEqual(list(document[SECTION]), before[::-1])
        self.assertEqual(document[SECTION]["tools/convergence.py"]["words"], section["tools/convergence.py"]["words"][::-1])
        self.assertEqual(list(document[SECTION]["run.py"]["reasons"]), list(section["run.py"]["reasons"])[::-1])
        self.assert_green(self.head(), self.loads(document))

    def test_g8(self):
        """The limit of the form `reason`: an option added to a file that has one reason and no
        word list is read (73 pairs) and leaves the gate green."""
        name = "fixtures/make_test_beam.py"
        text = self.above_line(self.text(name), PARSE, FOO)
        options = self.options(self.copy({name: text}))
        self.assertEqual(pairs(options), sorted(PAIRS_A + [(name, "--foo")]))
        self.assertEqual(len(pairs(options)), 74)     # Table A (73) and the one option this test adds
        self.assertEqual(self.problems(options), [])

    def test_n2d(self):
        """A plain argv text is cut at its first `=`: `--list=yes` in the template of `tag` is the
        word `--list`."""
        text = self.swap(self.coverage_text(), '"argv": ["tag", {"value": "project"}, "--list", ',
                         '"argv": ["tag", {"value": "project"}, "--list=yes", ')
        self.assert_green(self.head(), self.loads(json.loads(text)))


if __name__ == "__main__":
    unittest.main()
