"""GM.5.2.h: the maintenance gate of the run_config key tables (coverage manifest, part 1).

The reader mcp_server/surface.py (key_table) reads the names of ONE key table from the source of
the file that holds it. The section `manifest_run_config` of mcp_server/coverage.json names, for
each top-level key of the JSON run configuration, the tables that stand under it or one reason,
and holds the names of each table so named; surface.check_run_config compares the two. This file
holds the gate on the tree (E1 to E4, I1), the deliberate failures (F1 to F12), the forms the
reader refuses (U1 to U7), the changes that must leave the gate green (G1 to G8) and the further
cases of the plan review (N3, N6, the form of the section, the forms of a table).

One test per row, named after it. A row that holds several recipes runs each as a case of its
own, alone on a fresh copy. Every case that changes a source file runs on a COPY made in the
test's own temporary folder: a root that holds the seven files of the tables, with the recipe
applied. A case that changes the coverage document changes a fresh parse of it. No file of the
tree is edited. A recipe that does not find its quoted text exactly once fails by assertion, and
every changed source text is parsed before the reader is called. A U row and F5 call the reader
bare and assert the SurfaceError, its kind, its file, its table and its line. Every other row
reaches key_table and check_run_config through ONE helper each, which turns a SurfaceError (and
any other exception) into a failed assertion that carries the error's text: a red row then
asserts exactly the expected problems, each by its beginning and by the words it names in single
quotes; a G row asserts the 101 names, then the empty problem list.

The literals below (Table K, Table S, the twin pair, the 18 ids) are written out by hand: they
are never computed from the manifest or from the reader.

Row E2 compares the reader with the IMPORTED value of each of the 18 tables, taken in one child
process per module, never in this process.

G7.2.2.a (literals moved on purpose, named in its PLAN.md before the criteria): the top-level key
"local_axes" with the two tables of solving/local_axes_options.py (ALLOWED_KEYS, keyed by the type of
a system, and SYSTEM_TYPES), and the key "system" in the twins CONSTRAINT_KEYS and ALLOWED_ENTRY_KEYS:
18 tables and 101 names (16 and 90 before), 12 top-level keys, 15 tables in the section with 84 names.

Imports no pipeline module: the standard library, mcp_server.coverage and mcp_server.surface.

Run with:
    python -m unittest tests.test_gate_run_config_gm52h -v
"""

import ast
import copy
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

SECTION = "manifest_run_config"
KIND = "key table"

SETUP = "tagging/setup_config.py"
ANALYSIS = "solving/analysis_options.py"
GRAVITY = "solving/gravity_options.py"
DISPLACEMENT = "solving/displacement_options.py"
BLOCK = "solving/validation_block_options.py"
CENTRIFUGAL = "solving/centrifugal_options.py"                              # G7.1.2.a
LOCAL_AXES = "solving/local_axes_options.py"                                # G7.2.2.a
FILES = (SETUP, ANALYSIS, GRAVITY, DISPLACEMENT, BLOCK, CENTRIFUGAL, LOCAL_AXES)

# Table K: the 18 key tables, each a pair (file, NAME), and their names (101 names; 16 tables and 90
# names before G7.2.2.a added the top-level key "local_axes", the two tables of
# solving/local_axes_options.py, its 6 keys of two types and its 2 types, and "system" to the twins;
# 14 tables and 82 names before G7.1.2.a added the top-level key "centrifugal" and the two tables of
# solving/centrifugal_options.py, its 4 keys and its 3 units; 75 before
# G8.2.2.b added the top-level keys "curves" and "history" and the key "curve" to the constraint,
# force, pressure, gravity and entry tables; 74 before G5.2.2.j added the case
# "buckling_euler_column"; 73 before G5.1.2.g added the case "modal_cantilever"; 70 before
# G5.1.2.a added "type", "modes" and "frequency_range" to the ANALYSIS table). A flat table is a
# tuple of names, a keyed one {case: tuple of names}.
TABLE_K = {
    (SETUP, "REQUIRED_KEYS"): ("material", "constraints", "loads"),
    (SETUP, "OPTIONAL_KEYS"): ("analysis", "symmetry_plane", "validation", "tags", "gravity", "curves",
                               "history", "centrifugal", "local_axes"),
    (SETUP, "SYMMETRY_PLANES"): ("XY", "YZ", "XZ"),
    (SETUP, "VALIDATION_CASES"): (
        "cantilever_end_load", "cantilever_udl", "nafems_le10", "cantilever_large_deflection",
        "bar_bilinear_plastic", "cantilever_plastic_increment", "bar_plastic_finite_strain",
        "cantilever_plastic_large_deflection", "hanging_bar_self_weight", "cantilever_self_weight",
        "bar_prescribed_displacement", "modal_cantilever", "buckling_euler_column"),
    (SETUP, "CONSTRAINT_KEYS"): ("target", "dof", "value", "curve", "system"),
    (SETUP, "FORCE_KEYS"): ("target", "type", "vector", "offset", "curve"),
    (SETUP, "PRESSURE_KEYS"): ("target", "type", "magnitude", "curve"),
    (ANALYSIS, "ALLOWED_KEYS"): ("nlgeom", "max_increments", "plasticity", "strain",
                                 "type", "modes", "frequency_range"),
    (GRAVITY, "ALLOWED_KEYS"): ("direction", "g", "curve"),
    (GRAVITY, "_GRAVITY_VALIDATION_KEYS"): ("case", "target"),
    (DISPLACEMENT, "ALLOWED_ENTRY_KEYS"): ("target", "dof", "value", "curve", "system"),
    (DISPLACEMENT, "BAR_VALIDATION_KEYS"): ("delta", "length", "width", "height", "youngs_modulus"),
    (BLOCK, "KEYS_READ_BY_VALIDATOR"): {
        "nafems_le10": ("point", "component", "reference", "tolerance"),
        "cantilever_plastic_increment": ("role", "target", "length", "width", "height", "station",
                                         "slab_half_width", "control_run", "tolerance")},
    (BLOCK, "REQUIRED_KEYS"): {
        "nafems_le10": ("point", "reference"),
        "cantilever_plastic_increment": ("role", "target", "length", "width", "height", "station",
                                         "slab_half_width")},
    (CENTRIFUGAL, "ALLOWED_KEYS"): ("speed", "unit", "axis_point", "axis_direction"),
    (CENTRIFUGAL, "UNITS"): ("rpm", "rad/s", "Hz"),
    (LOCAL_AXES, "ALLOWED_KEYS"): {
        "rectangular": ("type", "x_direction", "xy_direction"),
        "cylindrical": ("type", "axis_point", "axis_direction")},
    (LOCAL_AXES, "SYSTEM_TYPES"): ("rectangular", "cylindrical"),
}

# Table S: the 12 top-level keys and the table ids of each (None: the key stands with a reason;
# G8.2.2.b added "curves" and "history", each with a reason; G7.1.2.a added "centrifugal" with two
# tables; G7.2.2.a added "local_axes" with two tables).
KEYS_S = {
    "material": None,
    "constraints": ("tagging/setup_config.py:CONSTRAINT_KEYS",),
    "loads": ("tagging/setup_config.py:FORCE_KEYS", "tagging/setup_config.py:PRESSURE_KEYS"),
    "analysis": ("solving/analysis_options.py:ALLOWED_KEYS",),
    "symmetry_plane": ("tagging/setup_config.py:SYMMETRY_PLANES",),
    "validation": ("tagging/setup_config.py:VALIDATION_CASES",
                   "solving/validation_block_options.py:KEYS_READ_BY_VALIDATOR",
                   "solving/validation_block_options.py:REQUIRED_KEYS",
                   "solving/displacement_options.py:BAR_VALIDATION_KEYS",
                   "solving/gravity_options.py:_GRAVITY_VALIDATION_KEYS"),
    "tags": None,
    "gravity": ("solving/gravity_options.py:ALLOWED_KEYS",),
    "curves": None,
    "history": None,
    "centrifugal": ("solving/centrifugal_options.py:ALLOWED_KEYS", "solving/centrifugal_options.py:UNITS"),
    "local_axes": ("solving/local_axes_options.py:ALLOWED_KEYS", "solving/local_axes_options.py:SYSTEM_TYPES"),
}
TOP_LEVEL = ("tagging/setup_config.py:REQUIRED_KEYS", "tagging/setup_config.py:OPTIONAL_KEYS")
TWINS = ("tagging/setup_config.py:CONSTRAINT_KEYS", "solving/displacement_options.py:ALLOWED_ENTRY_KEYS")
IDS_18 = (
    "tagging/setup_config.py:REQUIRED_KEYS", "tagging/setup_config.py:OPTIONAL_KEYS",
    "tagging/setup_config.py:SYMMETRY_PLANES", "tagging/setup_config.py:VALIDATION_CASES",
    "tagging/setup_config.py:CONSTRAINT_KEYS", "tagging/setup_config.py:FORCE_KEYS",
    "tagging/setup_config.py:PRESSURE_KEYS",
    "solving/analysis_options.py:ALLOWED_KEYS",
    "solving/gravity_options.py:ALLOWED_KEYS", "solving/gravity_options.py:_GRAVITY_VALIDATION_KEYS",
    "solving/displacement_options.py:ALLOWED_ENTRY_KEYS", "solving/displacement_options.py:BAR_VALIDATION_KEYS",
    "solving/validation_block_options.py:KEYS_READ_BY_VALIDATOR",
    "solving/validation_block_options.py:REQUIRED_KEYS",
    "solving/centrifugal_options.py:ALLOWED_KEYS", "solving/centrifugal_options.py:UNITS",
    "solving/local_axes_options.py:ALLOWED_KEYS", "solving/local_axes_options.py:SYSTEM_TYPES",
)

# The ids the rows name.
CONSTRAINT_ID = "tagging/setup_config.py:CONSTRAINT_KEYS"
FORCE_ID = "tagging/setup_config.py:FORCE_KEYS"
PRESSURE_ID = "tagging/setup_config.py:PRESSURE_KEYS"
CASES_ID = "tagging/setup_config.py:VALIDATION_CASES"
ANALYSIS_ID = "solving/analysis_options.py:ALLOWED_KEYS"
ENTRY_ID = "solving/displacement_options.py:ALLOWED_ENTRY_KEYS"
READ_ID = "solving/validation_block_options.py:KEYS_READ_BY_VALIDATOR"
REQUIRED_ID = "solving/validation_block_options.py:REQUIRED_KEYS"

# Row E2: the module of each file.
MODULES = (("tagging.setup_config", SETUP), ("solving.analysis_options", ANALYSIS),
           ("solving.gravity_options", GRAVITY), ("solving.displacement_options", DISPLACEMENT),
           ("solving.validation_block_options", BLOCK), ("solving.centrifugal_options", CENTRIFUGAL),
           ("solving.local_axes_options", LOCAL_AXES))

# The modules of the pipeline (and the two heavy libraries) the reader must never load.
PIPELINE = ("core", "cli", "run", "view", "tagging", "tools", "meshing", "solving", "postprocessing",
            "gmsh", "numpy")

# Recipe texts. Each must stand exactly once in its file; each is a whole line.
P = 'PRESSURE_KEYS = {"target", "type", "magnitude", "curve"}'              # tagging/setup_config.py
S = 'SYMMETRY_PLANES = ("XY", "YZ", "XZ")'
FORCE = 'FORCE_KEYS = {"target", "type", "vector", "offset", "curve"}'
OPTIONAL = ('OPTIONAL_KEYS = ("analysis", "symmetry_plane", "validation", "tags", "gravity", "curves", "history", '
            '"centrifugal", "local_axes")')
CONSTRAINT = 'CONSTRAINT_KEYS = {"target", "dof", "value", "curve", "system"}'        # the start of its line
LAST_CASE = '    "buckling_euler_column",'
ANALYSIS_KEYS = ('ALLOWED_KEYS = {"nlgeom", "max_increments", "plasticity", "strain", "type", "modes", '
                 '"frequency_range"}')   # solving/analysis_options.py
GRAVITY_KEYS = 'ALLOWED_KEYS = {"direction", "g", "curve"}'                 # solving/gravity_options.py
ENTRY_KEYS = 'ALLOWED_ENTRY_KEYS = {"target", "dof", "value", "curve", "system"}'     # solving/displacement_options.py
LE10_NAME = 'LE10_CASE = "nafems_le10"'                                     # solving/validation_block_options.py
READ_HEAD = "KEYS_READ_BY_VALIDATOR: dict[str, frozenset[str]] = {"
LE10_READ = '    LE10_CASE: frozenset({"point", "component", "reference", "tolerance"}),'
REQUIRED_HEAD = "REQUIRED_KEYS: dict[str, tuple[str, ...]] = {"
LE10_REQUIRED = '    LE10_CASE: ("point", "reference"),'
PLASTIC_REQUIRED = ('    PLASTIC_INCREMENT_CASE: ("role", "target", "length", "width", "height", "station", '
                    '"slab_half_width"),')

UNSET = object()    # assert_refused: the line is not asserted
_READ_ONCE = {}     # the texts of the seven files, the text of the coverage file and the reading of the tree


def plain(value):
    """A table as the reader gives it: a sorted list, or {case: sorted list}."""
    if isinstance(value, dict):
        return {case: sorted(names) for case, names in value.items()}
    return sorted(value)


def count(value) -> int:
    """The number of names of one table."""
    if isinstance(value, dict):
        return sum(len(names) for names in value.values())
    return len(value)


def pair_of(identifier: str) -> tuple:
    """(file, NAME) of a table id of this file's literals."""
    file, _, name = identifier.rpartition(":")
    return file, name


NAMES_K = {pair: plain(value) for pair, value in TABLE_K.items()}


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)
        self.count = 0

    # ------------------------------------------------------------------ the tree and its copies
    def text(self, file: str) -> str:
        """The text of one of the seven files of the tree, read once for the whole file."""
        if file not in _READ_ONCE:
            # WINDOWS-UNTESTED [W-067]: the recipes match whole lines that end with a line feed and count lines by splitting at line feeds, and the copies are written as the bytes of the changed text, so a tree checked out with CRLF line endings is assumed not to occur (the recipes would then fail by assertion, "does not stand exactly once") | RISK: LOW | VERIFY: a Windows run of this file passes rows F5 and U1, which find their line and compare the line number
            _READ_ONCE[file] = ROOT.joinpath(*file.split("/")).read_bytes().decode("utf-8")
        return _READ_ONCE[file]

    def copy(self, changed=None, removed=(), unparsed=None) -> Path:
        """A root in the test's own temporary folder that holds the seven files: `changed` =
        {file: new text}, each parsed here before the reader is called; `removed` = files left
        out; `unparsed` = {file: text} written as it is (a text that must NOT parse)."""
        changed, unparsed = dict(changed or {}), dict(unparsed or {})
        for file in (*changed, *removed, *unparsed):
            self.assertIn(file, FILES)
        for file, text in changed.items():
            try:
                ast.parse(text)
            except SyntaxError as error:
                self.fail(f"the recipe made a copy of {file} that does not parse: {error}")
        self.count += 1
        root = self.tmp / f"root_{self.count}"
        for file in FILES:
            if file in removed:
                continue
            path = root.joinpath(*file.split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(unparsed.get(file, changed.get(file, self.text(file))).encode("utf-8"))
        return root

    def small(self, source: str) -> Path:
        """A root that holds ONE file, table.py, with this source (it must parse)."""
        ast.parse(source)
        self.count += 1
        root = self.tmp / f"small_{self.count}"
        root.mkdir()
        (root / "table.py").write_bytes(source.encode("utf-8"))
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

    def above(self, text: str, line: str, new: str) -> str:
        """The whole lines `new` put above the ONE line of `text` that equals `line`."""
        at = self.line_of(text, line) - 1
        lines = text.split("\n")
        return "\n".join(lines[:at] + new.split("\n") + lines[at:])

    def below(self, text: str, line: str, new: str) -> str:
        """The whole lines `new` put below the ONE line of `text` that equals `line`."""
        at = self.line_of(text, line)
        lines = text.split("\n")
        return "\n".join(lines[:at] + new.split("\n") + lines[at:])

    def without(self, text: str, line: str) -> str:
        """`text` without the ONE line that equals `line`."""
        at = self.line_of(text, line) - 1
        lines = text.split("\n")
        return "\n".join(lines[:at] + lines[at + 1:])

    # ------------------------------------------------------------------ the reader
    def table(self, root, file: str, name: str):
        """key_table; a SurfaceError here, or any other exception, is a FAILED ASSERTION that
        carries the error's text."""
        try:
            return surface.key_table(root, file, name)
        except Exception as error:
            self.fail(f"the reader raised {type(error).__name__}: {error}")

    def names(self, root) -> dict:
        """{(file, NAME): what the reader gives} for the 18 pairs of Table K."""
        return {pair: self.table(root, *pair) for pair in TABLE_K}

    def head(self) -> dict:
        """The ONE reading of the tree that the cases on the document share (a copy of it)."""
        if "names" not in _READ_ONCE:
            _READ_ONCE["names"] = self.names(ROOT)
        return copy.deepcopy(_READ_ONCE["names"])

    def assert_table_error(self, error, file: str, name: str, line, words) -> None:
        self.assertEqual(error.kind, KIND, str(error))
        self.assertIn(error.kind, surface.TABLE_KINDS)
        self.assertIn(f"[{KIND}] {file}", str(error))
        self.assertIn(f"`{name}`", str(error))
        for word in words:
            self.assertIn(word, str(error))
        if line is not UNSET:
            self.assertEqual(error.line, line, str(error))
            self.assertIn(f"{file}: " if line is None else f"{file} line {line}: ", str(error))

    def assert_refused(self, root, file: str, name: str, line=UNSET, words=(), check=False) -> None:
        """key_table refuses this table of `root` with a SurfaceError of the kind `key table` that
        names the file and the table (and stands on `line`; None = the error has no line): never a
        list. With `check`, check_run_config on that root raises the same error."""
        with self.assertRaises(surface.SurfaceError) as raised:
            surface.key_table(root, file, name)
        self.assert_table_error(raised.exception, file, name, line, words)
        if check:
            with self.assertRaises(surface.SurfaceError) as again:
                surface.check_run_config(root, self.document())
            self.assert_table_error(again.exception, file, name, line, words)
            self.assertEqual(str(again.exception), str(raised.exception))

    # ------------------------------------------------------------------ the gate
    def coverage_text(self) -> str:
        if "coverage" not in _READ_ONCE:
            _READ_ONCE["coverage"] = (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")
        return _READ_ONCE["coverage"]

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

    def problems(self, root, document=None) -> list:
        """check_run_config; a SurfaceError here, or any other exception, is a FAILED ASSERTION
        that carries the error's text."""
        try:
            return surface.check_run_config(root, self.document() if document is None else document)
        except Exception as error:
            self.fail(f"the check raised {type(error).__name__}: {error}")

    def assert_red(self, problems: list, expected: list) -> None:
        """The gate is red by exactly the expected problems. `expected` = (beginning, words) pairs:
        ONE problem begins with the beginning in single quotes and a colon and names every word in
        single quotes."""
        self.assertNotEqual(problems, [], "no problem: the gate is green")
        for start, words in expected:
            hits = [text for text in problems
                    if text.startswith(f"'{start}': ") and all(f"'{word}'" in text for word in words)]
            self.assertEqual(len(hits), 1, f"not exactly one problem of {start!r} with {words!r}: {problems}")
        self.assertEqual(len(problems), len(expected), problems)

    def assert_green(self, root=None, document=None) -> None:
        """No SurfaceError of the reader, the 18 tables and their 101 names, then no problem.
        `root` None: the tree itself."""
        names = self.head() if root is None else self.names(root)
        self.assertEqual(names, NAMES_K)
        self.assertEqual((len(names), sum(count(value) for value in names.values())), (18, 101))
        self.assertEqual(self.problems(ROOT if root is None else root, document), [])

    def with_setup(self, document: dict, tool) -> dict:
        """The id `setup` of runner.commands of `document` carries this `tool` (the entry of the
        tree, which carries the tool `setup_run`, with its `tool` replaced)."""
        commands = document["runner"]["commands"]
        self.assertEqual(commands["setup"]["tool"], "setup_run")
        commands["setup"]["tool"] = tool
        return document

    def without_setup(self, document: dict) -> dict:
        """runner.commands of `document` loses the id `setup`."""
        self.assertEqual(document["runner"]["commands"].pop("setup")["tool"], "setup_run")
        return document


class OnTheTree(_Rows):
    def child(self, code: str):
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["FEA_NO_GUI"] = "1"
        return subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=LIMIT)

    def test_e1(self):
        """On the tree the reader gives exactly Table K: 18 tables, 101 names, each list sorted."""
        self.assertEqual((len(TABLE_K), sum(count(value) for value in TABLE_K.values())), (18, 101))
        for (file, name), expected in TABLE_K.items():
            with self.subTest(file=file, table=name):
                given = self.table(ROOT, file, name)
                self.assertEqual(given, plain(expected))
                self.assertIs(type(given), dict if isinstance(expected, dict) else list)
                for names in (given.values() if isinstance(given, dict) else [given]):
                    self.assertIs(type(names), list)
                    self.assertEqual(len(names), len(set(names)))
                    self.assertTrue(all(type(item) is str for item in names))
        self.assertEqual(self.names(ROOT), NAMES_K)
        # A table is a pair: two NAMES stand in two files each, with other names.
        self.assertNotEqual(NAMES_K[(SETUP, "REQUIRED_KEYS")], NAMES_K[(BLOCK, "REQUIRED_KEYS")])
        self.assertNotEqual(NAMES_K[(ANALYSIS, "ALLOWED_KEYS")], NAMES_K[(GRAVITY, "ALLOWED_KEYS")])

    def test_e2(self):
        """The IMPORTED value of each of the 18 tables, taken in one child process per module,
        equals what the reader gives and Table K. All 18 are compared; a child that fails, or that
        writes to stderr, is a failed assertion."""
        compared = []
        for module, file in MODULES:
            wanted = sorted(name for held, name in TABLE_K if held == file)
            code = ("import json, sys\n"
                    f"import {module} as module\n"
                    "def plain(value):\n"
                    "    if isinstance(value, dict):\n"
                    "        return {key: sorted(item) for key, item in value.items()}\n"
                    "    return sorted(value)\n"
                    f"sys.stdout.write(json.dumps({{name: plain(getattr(module, name)) for name in {wanted!r}}}))\n")
            with self.subTest(module=module):
                done = self.child(code)
                self.assertEqual((done.returncode, done.stderr), (0, b""), done.stdout)
                try:
                    imported = json.loads(done.stdout)
                except ValueError:
                    self.fail(f"the child of {module} did not print one JSON object: {done.stdout!r}")
                self.assertEqual(sorted(imported), wanted)
                for name in wanted:
                    self.assertEqual(imported[name], self.table(ROOT, file, name), name)
                    self.assertEqual(imported[name], NAMES_K[(file, name)], name)
                    compared.append((file, name))
        self.assertEqual(len(MODULES), 7)
        self.assertEqual(sorted(compared), sorted(TABLE_K))
        self.assertEqual(len(compared), 18)

    def test_e3(self):
        """The gate on the tree is green, and the section holds Table S: the 12 top-level keys once
        each, 8 with their tables and 4 with a reason, the 15 tables with their names, `tool` the
        name of the tool that the id `setup` of runner.commands carries."""
        def once(items):
            keys = [key for key, _ in items]
            self.assertEqual(len(keys), len(set(keys)), f"a key stands twice in one object: {keys}")
            return dict(items)

        self.assertEqual(json.loads(self.coverage_text(), object_pairs_hook=once), self.document())
        document = self.loads(self.document())
        self.assertEqual(self.problems(ROOT, document), [])
        self.assertNotIn(SECTION, document["runner"])
        section = document[SECTION]
        self.assertEqual(sorted(section), ["keys", "tables", "tool"])
        self.assertEqual(section["tool"], "setup_run")
        self.assertEqual(document["runner"]["commands"]["setup"]["tool"], section["tool"])
        self.assertNotIn("setup", document["manifest_commands"]["excluded"])
        # The 12 keys: the two lists of Table K, 8 with tables, 4 with a reason (11, 7 and 4 before
        # G7.2.2.a; 10, 6 and 4 before G7.1.2.a; 8 and 2 before G8.2.2.b).
        self.assertEqual(sorted(KEYS_S), sorted(TABLE_K[(SETUP, "REQUIRED_KEYS")] + TABLE_K[(SETUP, "OPTIONAL_KEYS")]))
        self.assertEqual((len(KEYS_S), sum(ids is None for ids in KEYS_S.values())), (12, 4))
        self.assertEqual(sorted(section["keys"]), sorted(KEYS_S))
        for key, ids in KEYS_S.items():
            with self.subTest(key=key):
                entry = section["keys"][key]
                if ids is None:
                    self.assertEqual(sorted(entry), ["reason"])
                    self.assertIs(type(entry["reason"]), str)
                    self.assertTrue(entry["reason"].strip())
                else:
                    self.assertEqual(sorted(entry), ["tables"])
                    self.assertEqual(sorted(entry["tables"]), sorted(ids))
                    self.assertEqual(len(entry["tables"]), len(ids))
        # The 15 tables and their names (13 before G7.2.2.a, 11 before G7.1.2.a); the three other
        # tables of Table K are not in the section.
        named = sorted(identifier for ids in KEYS_S.values() if ids for identifier in ids)
        self.assertEqual((len(named), len(set(named))), (15, 15))
        self.assertEqual(sorted(section["tables"]), named)
        self.assertEqual(sorted(set(IDS_18) - set(named)), sorted(TOP_LEVEL + (ENTRY_ID,)))
        held_names = 0
        for identifier in named:
            with self.subTest(table=identifier):
                held = section["tables"][identifier]
                self.assertEqual(plain(held), NAMES_K[pair_of(identifier)])
                self.assertIs(type(held), dict if isinstance(TABLE_K[pair_of(identifier)], dict) else list)
                for names in (held.values() if isinstance(held, dict) else [held]):
                    self.assertEqual(len(names), len(set(names)))
                held_names += count(held)
        self.assertEqual(held_names, 84)     # 75 before G7.2.2.a ("system" in CONSTRAINT_KEYS, the 6 keys and 2 types of a local axes block); 68 before G7.1.2.a (the 4 keys and 3 units of a centrifugal block); 64 before G8.2.2.b ("curve" in four tables); 63 before G5.2.2.j ("buckling_euler_column"); 62 before G5.1.2.g ("modal_cantilever")

    def test_e4(self):
        """The reader's names of the twins are the same set: target, dof, value, curve, system
        (G8.2.2.b added curve to both, G7.2.2.a system)."""
        first, second = (self.table(ROOT, *pair_of(identifier)) for identifier in TWINS)
        self.assertEqual(set(first), {"target", "dof", "value", "curve", "system"})
        self.assertEqual(set(second), {"target", "dof", "value", "curve", "system"})
        self.assertEqual((len(first), len(second)), (5, 5))

    def test_i1(self):
        """A child process imports the reader, reads the 18 tables of the tree and runs the check:
        no pipeline module, Gmsh or numpy is loaded, and nothing is printed. Exit 7 = a module of
        PIPELINE was loaded, 8 = the reading or the check was not the expected one."""
        code = (
            "import json, sys\n"
            "import mcp_server.surface as surface\n"
            f"values = [surface.key_table('.', file, name) for file, name in {sorted(TABLE_K)!r}]\n"
            "with open('mcp_server/coverage.json', encoding='utf-8') as handle:\n"
            "    document = json.load(handle)\n"
            "problems = surface.check_run_config('.', document)\n"
            f"loaded = [name for name in sys.modules if name.split('.')[0] in {PIPELINE!r}]\n"
            "names = sum(len(value) if isinstance(value, list) else sum(len(item) for item in value.values())\n"
            "            for value in values)\n"
            "wrong = len(values) != 18 or names != 101 or problems\n"
            "sys.exit(7 if loaded else 8 if wrong else 0)\n"
        )
        done = self.child(code)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))

    def test_n3a(self):
        """TABLE_KINDS by its literal, beside the two older tuples, which keep their items; the
        docstring of SurfaceError names the three; a table file that cannot be opened is
        `missing` and one that cannot be parsed is `not parseable`, each with the file as its
        place, from the reader and from the check; the reader imports the standard library only."""
        self.assertEqual(surface.TABLE_KINDS, ("key table",))
        self.assertEqual(surface.OPTION_KINDS, ("option word",))
        self.assertEqual(len(surface.KINDS), 11)
        self.assertNotIn(KIND, surface.KINDS + surface.OPTION_KINDS)
        for name in ("KINDS", "OPTION_KINDS", "TABLE_KINDS"):
            self.assertIn(name, surface.SurfaceError.__doc__)
        self.assertNotIn(b"add_argument", self.text(GRAVITY).encode("utf-8"))
        cases = ((self.copy(removed=(GRAVITY,)), "missing", None, f"[missing] {GRAVITY}: "),
                 (self.copy(unparsed={GRAVITY: "def broken(:\n"}), "not parseable", 1,
                  f"[not parseable] {GRAVITY} line 1: "))
        for root, kind, line, start in cases:
            with self.subTest(kind=kind):
                for call in (lambda: surface.key_table(root, GRAVITY, "ALLOWED_KEYS"),
                             lambda: surface.check_run_config(root, self.document())):
                    with self.assertRaises(surface.SurfaceError) as raised:
                        call()
                    self.assertEqual((raised.exception.kind, raised.exception.line), (kind, line))
                    self.assertIn(start, str(raised.exception))
        with open(ROOT / "mcp_server" / "surface.py", encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        imported = sorted(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        self.assertEqual(imported, ["ast", "os"])
        self.assertEqual([node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)], [])

    def test_n6(self):
        """The hand-kept tuple of the 18 table ids, by its literal; the two top-level lists and
        the twins, by their literals, are parts of it; its ids are the 18 pairs of Table K."""
        self.assertEqual(surface.RUN_CONFIG_TABLES, IDS_18)
        self.assertEqual(surface.RUN_CONFIG_TOP_LEVEL, TOP_LEVEL)
        self.assertEqual(surface.RUN_CONFIG_TWINS, TWINS)
        self.assertEqual((len(IDS_18), len(set(IDS_18))), (18, 18))
        self.assertLessEqual(set(TOP_LEVEL) | set(TWINS), set(IDS_18))
        self.assertEqual(sorted(pair_of(identifier) for identifier in IDS_18), sorted(TABLE_K))


class Failures(_Rows):
    # ---- a change of a table that the manifest does not follow
    def test_f1(self):
        """A key added to the ANALYSIS table: red, the table, the name."""
        text = self.swap(self.text(ANALYSIS), ANALYSIS_KEYS,
                         'ALLOWED_KEYS = {"nlgeom", "max_increments", "plasticity", "strain", "type", "modes", '
                         '"frequency_range", "foo"}')
        root = self.copy({ANALYSIS: text})
        self.assertEqual(self.table(root, ANALYSIS, "ALLOWED_KEYS"), sorted(NAMES_K[(ANALYSIS, "ALLOWED_KEYS")] + ["foo"]))
        self.assert_red(self.problems(root), [(ANALYSIS_ID, ("analysis", "foo"))])

    def test_f2(self):
        """A top-level key added to the code: red, the top-level key."""
        text = self.swap(self.text(SETUP), OPTIONAL,
                         'OPTIONAL_KEYS = ("analysis", "symmetry_plane", "validation", "tags", "gravity", "curves", '
                         '"history", "centrifugal", "local_axes", "foo")')
        root = self.copy({SETUP: text})
        self.assertIn("foo", self.table(root, SETUP, "OPTIONAL_KEYS"))
        self.assert_red(self.problems(root), [("top-level key foo", ())])

    def test_f3(self):
        """A validation case added to the code: red, the table of the cases, the case."""
        text = self.swap(self.text(SETUP), LAST_CASE + "\n", '    "buckling_euler_column", "foo_case",\n')
        root = self.copy({SETUP: text})
        self.assertEqual(len(self.table(root, SETUP, "VALIDATION_CASES")), 14)
        self.assert_red(self.problems(root), [(CASES_ID, ("validation", "foo_case"))])

    def test_f4(self):
        """A key taken out of a table while the manifest keeps it: red, the table, the name."""
        text = self.swap(self.text(SETUP), FORCE, 'FORCE_KEYS = {"target", "type", "vector", "curve"}')
        root = self.copy({SETUP: text})
        self.assertEqual(self.table(root, SETUP, "FORCE_KEYS"), ["curve", "target", "type", "vector"])
        self.assert_red(self.problems(root), [(FORCE_ID, ("loads", "offset"))])

    def test_f5(self):
        """A table written as a call of `set(`: the distinct error with the file and the table,
        from the reader and from the check; never a list."""
        new = 'ALLOWED_KEYS = set(("direction", "g", "curve"))'
        text = self.swap(self.text(GRAVITY), GRAVITY_KEYS, new)
        self.assert_refused(self.copy({GRAVITY: text}), GRAVITY, "ALLOWED_KEYS", self.line_of(text, new), check=True)

    def test_f6(self):
        """The top-level keys, both ways: (a) a key taken out of the code; (b) an entry taken out
        of `keys`; (c) an entry added to `keys`."""
        with self.subTest(case="a"):
            text = self.swap(self.text(SETUP), OPTIONAL,
                             'OPTIONAL_KEYS = ("analysis", "symmetry_plane", "validation", "tags", "curves", "history", '
                             '"centrifugal", "local_axes")')
            root = self.copy({SETUP: text})
            self.assertNotIn("gravity", self.table(root, SETUP, "OPTIONAL_KEYS"))
            self.assert_red(self.problems(root), [("top-level key gravity", ())])
        with self.subTest(case="b"):
            document = self.document()
            del document[SECTION]["keys"]["tags"]
            self.assert_red(self.problems(ROOT, document), [("top-level key tags", ())])
        with self.subTest(case="c"):
            document = self.document()
            document[SECTION]["keys"]["foo"] = {"reason": "It has no table."}
            self.assert_red(self.problems(ROOT, document), [("top-level key foo", ())])

    def test_f7(self):
        """The twins: a key added to the copy of the run_config.py route. ONE problem, which names
        both tables and the name."""
        text = self.swap(self.text(DISPLACEMENT), ENTRY_KEYS,
                         'ALLOWED_ENTRY_KEYS = {"target", "dof", "value", "curve", "system", "foo"}')
        root = self.copy({DISPLACEMENT: text})
        self.assertIn("foo", self.table(root, DISPLACEMENT, "ALLOWED_ENTRY_KEYS"))
        problems = self.problems(root)
        self.assert_red(problems, [("twin tables", ("foo",))])
        for identifier in TWINS:
            self.assertIn(identifier, problems[0])

    def test_f8(self):
        """An entry of `keys` that has not exactly one of a table list and a reason: a reason that
        is empty, white space, null; a table list emptied (its two tables are then named by no
        key); a reason beside the tables."""
        for reason in ("", " ", None):
            with self.subTest(reason=reason):
                document = self.document()
                self.assertEqual(sorted(document[SECTION]["keys"]["material"]), ["reason"])
                document[SECTION]["keys"]["material"]["reason"] = reason
                self.assert_red(self.problems(ROOT, document), [("top-level key material", ())])
        with self.subTest(case="the table list emptied"):
            document = self.document()
            document[SECTION]["keys"]["loads"]["tables"] = []
            self.assert_red(self.problems(ROOT, document),
                            [("top-level key loads", ()), (FORCE_ID, ()), (PRESSURE_ID, ())])
        with self.subTest(case="a reason beside the tables"):
            document = self.document()
            document[SECTION]["keys"]["loads"]["reason"] = "It has two tables."
            self.assert_red(self.problems(ROOT, document), [("top-level key loads", ())])

    def test_f9(self):
        """The tool field EQUALS the tool of the id `setup` in runner.commands. Red, ONE problem
        that names both values: (a) the field null while `setup` carries a tool; (b) the field a
        name that is not that tool's; (d) the field a text while `setup` carries no tool; (e) the
        field a text while runner.commands has no `setup`. Green: (c) the tool's own name; (f)
        null while `setup` carries no tool; (g) null while runner.commands has no `setup`."""
        with self.subTest(case="a"):
            document = self.document()
            self.assertEqual(document["runner"]["commands"]["setup"]["tool"], "setup_run")
            document[SECTION]["tool"] = None
            problems = self.problems(ROOT, self.loads(document))
            self.assert_red(problems, [("tool", ("setup", "setup_run"))])
            self.assertIn("it is null and it must be 'setup_run'", problems[0])
        with self.subTest(case="b"):
            document = self.document()
            document[SECTION]["tool"] = "new_project"
            problems = self.problems(ROOT, self.loads(document))
            self.assert_red(problems, [("tool", ("new_project", "setup", "setup_run"))])
            self.assertIn("it is 'new_project' and it must be 'setup_run'", problems[0])
        with self.subTest(case="c"):
            document = self.loads(self.document())
            self.assertEqual(document[SECTION]["tool"], "setup_run")
            self.assertEqual(document["runner"]["commands"]["setup"]["tool"], "setup_run")
            self.assert_green(document=document)
        with self.subTest(case="d"):
            document = self.with_setup(self.document(), None)
            self.assertEqual(document[SECTION]["tool"], "setup_run")
            problems = self.problems(ROOT, document)
            self.assert_red(problems, [("tool", ("setup", "setup_run"))])
            self.assertIn("it is 'setup_run' and it must be null", problems[0])
        with self.subTest(case="e"):
            document = self.without_setup(self.document())
            problems = self.problems(ROOT, document)
            self.assert_red(problems, [("tool", ("setup", "setup_run"))])
            self.assertIn("it is 'setup_run' and it must be null", problems[0])
            self.assertIn("no id 'setup'", problems[0])
        with self.subTest(case="f"):
            document = self.with_setup(self.document(), None)
            document[SECTION]["tool"] = None
            self.assert_green(document=document)
        with self.subTest(case="g"):
            document = self.without_setup(self.document())
            document[SECTION]["tool"] = None
            self.assert_green(document=document)

    def test_f10(self):
        """The tables of the section: (a) the key of a table that `loads` names taken out of
        `tables`; (b) a table put into `tables` that no top-level key names."""
        with self.subTest(case="a"):
            document = self.document()
            del document[SECTION]["tables"][FORCE_ID]
            self.assertIn(FORCE_ID, document[SECTION]["keys"]["loads"]["tables"])
            self.assert_red(self.problems(ROOT, document), [(FORCE_ID, ("loads",))])
        with self.subTest(case="b"):
            document = self.document()
            self.assertNotIn(ENTRY_ID, document[SECTION]["tables"])
            document[SECTION]["tables"][ENTRY_ID] = ["target", "dof", "value", "curve", "system"]
            self.assert_red(self.problems(ROOT, document), [(ENTRY_ID, ())])

    def test_f11(self):
        """A name that still stands in another table, or in another case of the same table, is
        missed in its own: `target` out of PRESSURE_KEYS; `tolerance` out of one case of
        KEYS_READ_BY_VALIDATOR."""
        with self.subTest(table="PRESSURE_KEYS"):
            text = self.swap(self.text(SETUP), P, 'PRESSURE_KEYS = {"type", "magnitude", "curve"}')
            root = self.copy({SETUP: text})
            self.assertEqual(self.table(root, SETUP, "PRESSURE_KEYS"), ["curve", "magnitude", "type"])
            self.assertIn("target", self.table(root, SETUP, "FORCE_KEYS"))
            self.assert_red(self.problems(root), [(PRESSURE_ID, ("loads", "target"))])
        with self.subTest(table="KEYS_READ_BY_VALIDATOR"):
            text = self.swap(self.text(BLOCK), '        "control_run", "tolerance"}),\n', '        "control_run"}),\n')
            root = self.copy({BLOCK: text})
            given = self.table(root, BLOCK, "KEYS_READ_BY_VALIDATOR")
            self.assertEqual(sorted(given), ["cantilever_plastic_increment", "nafems_le10"])
            self.assertNotIn("tolerance", given["cantilever_plastic_increment"])
            self.assertIn("tolerance", given["nafems_le10"])
            self.assert_red(self.problems(root),
                            [(READ_ID, ("validation", "cantilever_plastic_increment", "tolerance"))])

    def test_f12(self):
        """The cases of a keyed table, both ways: a case added to the code; a case taken out of
        the code."""
        with self.subTest(case="added"):
            text = self.above(self.text(BLOCK), LE10_REQUIRED, '    "foo_case": ("point",),')
            root = self.copy({BLOCK: text})
            self.assertEqual(sorted(self.table(root, BLOCK, "REQUIRED_KEYS")),
                             ["cantilever_plastic_increment", "foo_case", "nafems_le10"])
            self.assert_red(self.problems(root), [(REQUIRED_ID, ("validation", "foo_case"))])
        with self.subTest(case="taken out"):
            text = self.without(self.text(BLOCK), LE10_REQUIRED)
            root = self.copy({BLOCK: text})
            self.assertEqual(sorted(self.table(root, BLOCK, "REQUIRED_KEYS")), ["cantilever_plastic_increment"])
            self.assert_red(self.problems(root), [(REQUIRED_ID, ("validation", "nafems_le10"))])

    def test_n3c(self):
        """A name twice in a list of the section: of a flat table; of one case of a keyed table."""
        document = self.document()
        document[SECTION]["tables"][CONSTRAINT_ID].append("target")
        self.assert_red(self.problems(ROOT, document), [(CONSTRAINT_ID, ("constraints", "target"))])
        document = self.document()
        document[SECTION]["tables"][REQUIRED_ID]["nafems_le10"].append("point")
        self.assert_red(self.problems(ROOT, document), [(REQUIRED_ID, ("validation", "nafems_le10", "point"))])

    def test_section_form(self):
        """A coverage document without the objects the check reads: the SurfaceError `manifest`. A
        part of the section that is missing or of the wrong type: a problem, never an exception."""
        for at, breaker in enumerate((
                lambda d: d.pop(SECTION),
                lambda d: d.update({SECTION: []}),
                lambda d: d.update({SECTION: None}),
                lambda d: d.pop("runner"),
                lambda d: d["runner"].pop("commands"),
                lambda d: d["runner"].update({SECTION: d.pop(SECTION)}))):
            with self.subTest(broken=at):
                document = self.document()
                breaker(document)
                with self.assertRaises(surface.SurfaceError) as raised:
                    surface.check_run_config(ROOT, document)
                self.assertEqual(raised.exception.kind, "manifest")
                self.assertIn("[manifest] the coverage document:", str(raised.exception))
        loads_alone = [("top-level key loads", ()), (FORCE_ID, ()), (PRESSURE_ID, ())]
        cases = (
            # a part of the section
            (lambda s: s.pop("keys"), [("keys", ())]),
            (lambda s: s.update(keys=[]), [("keys", ())]),
            (lambda s: s.pop("tables"), [("tables", ())]),
            (lambda s: s.update(tables="x"), [("tables", ())]),
            (lambda s: s.update(keys=None, tables=None), [("keys", ()), ("tables", ())]),
            (lambda s: s.pop("tool"), [("tool", ())]),
            (lambda s: s.update(tool=False), [("tool", ())]),
            (lambda s: s.update(tool=""), [("tool", ())]),
            # an entry of `keys`
            (lambda s: s["keys"].update(material="x"), [("top-level key material", ())]),
            (lambda s: s["keys"].update(material=[]), [("top-level key material", ())]),
            (lambda s: s["keys"].update(material=None), [("top-level key material", ())]),
            (lambda s: s["keys"].update(material={}), [("top-level key material", ())]),
            (lambda s: s["keys"].update(material={"reason": ["x"]}), [("top-level key material", ())]),
            (lambda s: s["keys"].update(loads={"tables": "x"}), loads_alone),
            (lambda s: s["keys"].update(loads={"tables": [FORCE_ID, 5]}), loads_alone),
            (lambda s: s["keys"].update(loads={"tables": None}), loads_alone),
            # a table id that has not the form
            (lambda s: s["keys"]["loads"]["tables"].append("FORCE_KEYS"), [("FORCE_KEYS", ("loads",))]),
            (lambda s: s["tables"].update({"no_colon": ["x"]}), [("no_colon", ())]),
            (lambda s: s["tables"].update({"tagging/setup_config.py:": ["x"]}), [("tagging/setup_config.py:", ())]),
            (lambda s: s["tables"].update({":FORCE_KEYS": ["x"]}), [(":FORCE_KEYS", ())]),
            (lambda s: s["tables"].update({"tagging/setup_config.py:9X": ["x"]}), [("tagging/setup_config.py:9X", ())]),
            (lambda s: s["tables"].update({"../setup_config.py:FORCE_KEYS": ["x"]}), [("../setup_config.py:FORCE_KEYS", ())]),
            (lambda s: s["tables"].update({"tagging//setup_config.py:FORCE_KEYS": ["x"]}),
             [("tagging//setup_config.py:FORCE_KEYS", ())]),
            (lambda s: s["tables"].update({"/tagging/setup_config.py:FORCE_KEYS": ["x"]}),
             [("/tagging/setup_config.py:FORCE_KEYS", ())]),
            (lambda s: s["tables"].update({"C:/setup_config.py:FORCE_KEYS": ["x"]}), [("C:/setup_config.py:FORCE_KEYS", ())]),
            (lambda s: s["tables"].update({"tagging\\setup_config.py:FORCE_KEYS": ["x"]}),
             [("tagging\\setup_config.py:FORCE_KEYS", ())]),
            # the value of a table
            (lambda s: s["tables"].update({FORCE_ID: "x"}), [(FORCE_ID, ("loads",))]),
            (lambda s: s["tables"].update({FORCE_ID: None}), [(FORCE_ID, ("loads",))]),
            (lambda s: s["tables"].update({FORCE_ID: ["target", "type", "vector", 5]}), [(FORCE_ID, ("loads",))]),
            (lambda s: s["tables"].update({FORCE_ID: {"a_case": ["target"]}}), [(FORCE_ID, ("loads",))]),
            (lambda s: s["tables"].update({REQUIRED_ID: ["point", "reference"]}), [(REQUIRED_ID, ("validation",))]),
            (lambda s: s["tables"][REQUIRED_ID].update(nafems_le10="point"), [(REQUIRED_ID, ("validation", "nafems_le10"))]),
        )
        for at, (breaker, expected) in enumerate(cases):
            with self.subTest(case=at):
                document = self.document()
                breaker(document[SECTION])
                self.assert_red(self.problems(ROOT, document), expected)


class Refusals(_Rows):
    def test_u1(self):
        """A value of a keyed table that is a call the reader does not read: `frozenset()` with no
        argument; `frozenset(` around a call."""
        for new in ("    LE10_CASE: frozenset(),",
                    '    LE10_CASE: frozenset(sorted({"point", "component", "reference", "tolerance"})),'):
            with self.subTest(new=new):
                text = self.swap(self.text(BLOCK), LE10_READ, new)
                self.assert_refused(self.copy({BLOCK: text}), BLOCK, "KEYS_READ_BY_VALIDATOR",
                                    self.line_of(text, READ_HEAD))

    def test_u2(self):
        """A key given by a name that is not bound as the rule wants: its one binding annotated;
        a second binding. The message names the name."""
        cases = (("annotated", self.swap(self.text(BLOCK), LE10_NAME, 'LE10_CASE: str = "nafems_le10"')),
                 ("bound twice", self.below(self.text(BLOCK), LE10_NAME, 'LE10_CASE = "other"')))
        for label, text in cases:
            with self.subTest(case=label):
                root = self.copy({BLOCK: text})
                self.assert_refused(root, BLOCK, "KEYS_READ_BY_VALIDATOR", self.line_of(text, READ_HEAD),
                                    words=("`LE10_CASE`",))
                self.assert_refused(root, BLOCK, "REQUIRED_KEYS", self.line_of(text, REQUIRED_HEAD),
                                    words=("`LE10_CASE`",))

    def test_u3(self):
        """A key that is neither a text nor a name: a method call."""
        text = self.swap(self.text(BLOCK), LE10_REQUIRED, '    LE10_CASE.lower(): ("point", "reference"),')
        self.assert_refused(self.copy({BLOCK: text}), BLOCK, "REQUIRED_KEYS", self.line_of(text, REQUIRED_HEAD))

    def test_u4(self):
        """An item that is no text literal: a name bound once to a text (it is NOT read for an
        item); a number."""
        new = 'PRESSURE_KEYS = {"target", "type", MAGNITUDE}'
        text = self.above(self.swap(self.text(SETUP), P, new), new, 'MAGNITUDE = "magnitude"')
        self.assert_refused(self.copy({SETUP: text}), SETUP, "PRESSURE_KEYS", self.line_of(text, new))
        new = 'PRESSURE_KEYS = {"target", "type", 3}'
        text = self.swap(self.text(SETUP), P, new)
        self.assert_refused(self.copy({SETUP: text}), SETUP, "PRESSURE_KEYS", self.line_of(text, new))

    def test_u5(self):
        """A starred item; a value that is a sum of two displays."""
        new = 'PRESSURE_KEYS = {*CONSTRAINT_KEYS, "type", "magnitude"}'
        text = self.swap(self.text(SETUP), P, new)
        self.assert_refused(self.copy({SETUP: text}), SETUP, "PRESSURE_KEYS", self.line_of(text, new))
        new = 'SYMMETRY_PLANES = ("XY", "YZ") + ("XZ",)'
        text = self.swap(self.text(SETUP), S, new)
        self.assert_refused(self.copy({SETUP: text}), SETUP, "SYMMETRY_PLANES", self.line_of(text, new))

    def test_u6(self):
        """The binding of the table's NAME: a second binding at module level; the one binding
        inside an `if`; no binding (the name written otherwise); a second binding inside a
        function. Each time the reader AND the check refuse, with no line."""
        cases = (("bound twice", self.below(self.text(SETUP), P, 'FORCE_KEYS = {"target"}')),
                 ("inside an if", self.swap(self.text(SETUP), FORCE + "\n", "if True:\n    " + FORCE + "\n")),
                 ("not bound", self.swap(self.text(SETUP), FORCE, 'FORCE_KEY_SET = {"target", "type", "vector", "offset"}')),
                 ("bound in a function", self.text(SETUP) + 'def _other():\n    FORCE_KEYS = {"target"}\n'))
        for label, text in cases:
            with self.subTest(case=label):
                self.assert_refused(self.copy({SETUP: text}), SETUP, "FORCE_KEYS", None, check=True)

    def test_u7(self):
        """A text twice in one display; a key twice in one dict (once by its name, once as a text)."""
        new = 'SYMMETRY_PLANES = ("XY", "YZ", "XZ", "XY")'
        text = self.swap(self.text(SETUP), S, new)
        self.assert_refused(self.copy({SETUP: text}), SETUP, "SYMMETRY_PLANES", self.line_of(text, new), words=("'XY'",))
        text = self.above(self.text(BLOCK), LE10_REQUIRED, '    "nafems_le10": ("point",),')
        self.assert_refused(self.copy({BLOCK: text}), BLOCK, "REQUIRED_KEYS", self.line_of(text, REQUIRED_HEAD),
                            words=("'nafems_le10'",))

    def test_n3b(self):
        """In a file that holds `from ... import *`, or that binds the name `frozenset` in any
        scope, no table is read."""
        cases = (("import star", BLOCK, self.above(self.text(BLOCK), LE10_NAME, "from os import *")),
                 ("frozenset bound at module level", BLOCK, self.above(self.text(BLOCK), LE10_NAME, "frozenset = set")),
                 ("frozenset bound as a parameter", BLOCK,
                  self.text(BLOCK) + "def _other(frozenset):\n    return frozenset\n"),
                 ("import star", SETUP, self.above(self.text(SETUP), S, "from os import *")),
                 ("frozenset imported", SETUP, self.above(self.text(SETUP), S, "from builtins import frozenset")))
        for label, file, text in cases:
            with self.subTest(case=label, file=file):
                root = self.copy({file: text})
                for held, name in TABLE_K:
                    if held == file:
                        self.assert_refused(root, file, name, None)

    def test_keyed_where_flat(self):
        """A table of the top-level lists, or of the twins, written as a dict display: the reader
        gives a keyed table, and the check refuses it with the distinct error (it reads these four
        as flat tables)."""
        cases = (("REQUIRED_KEYS", 'REQUIRED_KEYS = ("material", "constraints", "loads")',
                  'REQUIRED_KEYS = {"material": ("x",), "constraints": ("x",), "loads": ("x",)}'),
                 ("CONSTRAINT_KEYS", CONSTRAINT,
                  'CONSTRAINT_KEYS = {"target": ("x",), "dof": ("x",), "value": ("x",), "curve": ("x",), '
                  '"system": ("x",)}'))
        for name, old, new in cases:
            with self.subTest(table=name):
                root = self.copy({SETUP: self.swap(self.text(SETUP), old, new)})
                self.assertEqual(sorted(self.table(root, SETUP, name)), sorted(TABLE_K[(SETUP, name)]))
                with self.assertRaises(surface.SurfaceError) as raised:
                    surface.check_run_config(root, self.document())
                self.assert_table_error(raised.exception, SETUP, name, None, ())

    def test_forms_refused(self):
        """The further forms that are no form of a table, each on a root of one small file: never
        a list."""
        sources = (
            'TABLE = set(("a", "b"))\n', 'TABLE = tuple(["a", "b"])\n', 'TABLE = dict(a=("b",))\n',
            'TABLE = sorted({"a", "b"})\n', "TABLE = frozenset()\n", 'TABLE = frozenset(("a",), ("b",))\n',
            'TABLE = frozenset(iterable=("a",))\n', 'OTHER = ("a",)\nTABLE = frozenset(OTHER)\n',
            'OTHER = ("a",)\nTABLE = frozenset(*OTHER)\n', 'import builtins\nTABLE = builtins.frozenset(("a",))\n',
            'TABLE = frozenset(frozenset(("a",)))\n',
            'OTHER = ("a",)\nTABLE = OTHER\n', 'TABLE = "ab"\n', "TABLE = 5\n", "TABLE = None\n",
            'TABLE = ("a",) + ("b",)\n', 'TABLE = [name for name in ("a", "b")]\n',
            'TABLE = {name for name in ("a", "b")}\n', 'TABLE = {name: ("x",) for name in ("a", "b")}\n',
            "TABLE = (f\"{'a'}\",)\n", 'TABLE = ("a", b"b")\n', 'TABLE = ("a", None)\n', 'TABLE = ("a", ("b",))\n',
            'OTHER = ("a",)\nTABLE = (*OTHER, "b")\n', 'OTHER = "b"\nTABLE = ("a", OTHER)\n',
            'OTHER = {"a": ("x",)}\nTABLE = {**OTHER, "b": ("y",)}\n', 'TABLE = {"a": ("x",), 5: ("y",)}\n',
            'TABLE = {"a": ("x",), ("b",): ("y",)}\n', 'TABLE = {"a": {"b": ("x",)}}\n', 'TABLE = {"a": "x"}\n',
            'TABLE = {"a": ("x", "x")}\n', 'TABLE = {"a": ("x",), "a": ("y",)}\n',
            'TABLE = {CASE: ("x",)}\n', 'CASE = "a"\nCASE = "b"\nTABLE = {CASE: ("x",)}\n',
            'CASE = ("a")[:]\nTABLE = {CASE: ("x",)}\n', 'def other():\n    CASE = "a"\nTABLE = {CASE: ("x",)}\n',
            'CASE = "a"\ndef other(CASE):\n    pass\nTABLE = {CASE: ("x",)}\n',
            'TABLE = OTHER = ("a",)\n', 'TABLE, OTHER = ("a",), ("b",)\n', "TABLE: tuple\n",
            'TABLE = ("a",)\nTABLE += ("b",)\n', 'TABLE = ("a",)\ndel TABLE\n',
            'TABLE = ("a",)\nfor TABLE in ():\n    pass\n', 'TABLE = ("a",)\ndef other():\n    global TABLE\n',
            'TABLE = ("a",)\ndef other(TABLE):\n    pass\n', 'TABLE = ("a",)\nimport os as TABLE\n',
            'class Holder:\n    TABLE = ("a",)\n', 'def other():\n    TABLE = ("a",)\n',
            'if (TABLE := ("a",)):\n    pass\n', 'OTHER = ("a",)\n')
        for source in sources:
            with self.subTest(source=source):
                self.assert_refused(self.small(source), "table.py", "TABLE")
        self.assertEqual(len(set(sources)), len(sources))

    def test_forms_read(self):
        """The forms that ARE read, each on a root of one small file, with what the reader gives."""
        cases = (('TABLE = ("b", "a")\n', ["a", "b"]), ('TABLE = ["b", "a"]\n', ["a", "b"]),
                 ('TABLE = {"b", "a"}\n', ["a", "b"]), ('TABLE = "b", "a"\n', ["a", "b"]),
                 ('TABLE = frozenset({"b", "a"})\n', ["a", "b"]), ('TABLE = frozenset(["b", "a"])\n', ["a", "b"]),
                 ('TABLE: tuple[str, ...] = ("b", "a")\n', ["a", "b"]), ('TABLE: "anything" = {"a"}\n', ["a"]),
                 ('TABLE = ("a" "b", "c")\n', ["ab", "c"]), ("TABLE = ()\n", []), ("TABLE = frozenset(())\n", []),
                 ("TABLE = {}\n", {}),
                 ('CASE = "b"\nTABLE = {"a": ("y", "x"), CASE: frozenset({"z"})}\n', {"a": ["x", "y"], "b": ["z"]}),
                 ('TABLE = ("a",)\nTABLE.count("a")\nOTHER = TABLE[0]\n', ["a"]),
                 ('TABLE = {"a": ("x",)}\nTABLE["b"] = ("y",)\n', {"a": ["x"]}))
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(self.table(self.small(source), "table.py", "TABLE"), expected)


class StaysGreen(_Rows):
    def green(self, file: str, text: str) -> None:
        """The copy with this text of `file`: the 101 names and no problem."""
        self.assertNotEqual(text, self.text(file))
        self.assert_green(self.copy({file: text}))

    def test_g1(self):
        """Reordered: the items of a tuple; two entries of a dict."""
        with self.subTest(case="items"):
            self.green(SETUP, self.swap(self.text(SETUP), S, 'SYMMETRY_PLANES = ("XZ", "YZ", "XY")'))
        with self.subTest(case="entries"):
            text = self.below(self.without(self.text(BLOCK), LE10_REQUIRED), PLASTIC_REQUIRED, LE10_REQUIRED)
            self.assertLess(text.index(PLASTIC_REQUIRED), text.index(LE10_REQUIRED))
            self.green(BLOCK, text)

    def test_g2(self):
        """A comment inside a display and a text statement that look like a name and a table."""
        with self.subTest(case="comment"):
            self.green(SETUP, self.above(self.text(SETUP), LAST_CASE, '    # "foo_case",'))
        with self.subTest(case="text statement"):
            self.green(GRAVITY, self.below(self.text(GRAVITY), GRAVITY_KEYS,
                                           '"""ALLOWED_KEYS = {"direction", "g", "foo"}"""'))

    def test_g3(self):
        """Another display of the same names: a set as a tuple; a tuple as a list; a set inside
        `frozenset(`; a `frozenset(` value as a tuple."""
        cases = ((SETUP, CONSTRAINT, 'CONSTRAINT_KEYS = ("target", "dof", "value", "curve", "system")'),
                 (SETUP, 'REQUIRED_KEYS = ("material", "constraints", "loads")',
                  'REQUIRED_KEYS = ["material", "constraints", "loads"]'),
                 (SETUP, P, 'PRESSURE_KEYS = frozenset({"target", "type", "magnitude", "curve"})'),
                 (BLOCK, LE10_READ, '    LE10_CASE: ("point", "component", "reference", "tolerance"),'))
        for file, old, new in cases:
            with self.subTest(new=new):
                self.green(file, self.swap(self.text(file), old, new))

    def test_g4(self):
        """Reformatted: a tuple over three lines with single quotes and a trailing comma; the one
        binding of a key name with single quotes and a comment."""
        with self.subTest(case="three lines"):
            new = ("OPTIONAL_KEYS = (\n    'analysis', 'symmetry_plane', 'validation',\n    'tags', 'gravity', 'curves', "
                   "'history', 'centrifugal', 'local_axes',)")
            self.green(SETUP, self.swap(self.text(SETUP), OPTIONAL, new))
        with self.subTest(case="single quotes"):
            self.green(BLOCK, self.swap(self.text(BLOCK), LE10_NAME, "LE10_CASE = 'nafems_le10'  # the case"))

    def test_g5(self):
        """The statement and the keys written the other way: an annotated table without its
        annotation; a plain table with one; a key given as a text in place of its name."""
        cases = ((BLOCK, REQUIRED_HEAD, "REQUIRED_KEYS = {"),
                 (SETUP, FORCE, 'FORCE_KEYS: set[str] = {"target", "type", "vector", "offset", "curve"}'),
                 (BLOCK, LE10_REQUIRED, '    "nafems_le10": ("point", "reference"),'))
        for file, old, new in cases:
            with self.subTest(new=new):
                self.green(file, self.swap(self.text(file), old, new))

    def test_g6(self):
        """The manifest reordered: the keys, the ids of each table list, the tables, the cases and
        the names of the section in reverse order."""
        def turned(value):
            if isinstance(value, dict):
                return {key: turned(item) for key, item in reversed(list(value.items()))}
            return value[::-1] if isinstance(value, list) else value

        document = self.document()
        section = document[SECTION]
        before = copy.deepcopy(section)
        document[SECTION] = turned(section)
        after = document[SECTION]
        self.assertEqual(list(after["keys"]), list(before["keys"])[::-1])
        self.assertEqual(list(after["tables"]), list(before["tables"])[::-1])
        self.assertEqual(after["tables"][FORCE_ID], before["tables"][FORCE_ID][::-1])
        self.assertEqual(list(after["tables"][READ_ID]), list(before["tables"][READ_ID])[::-1])
        self.assertEqual(after["keys"]["validation"]["tables"], before["keys"]["validation"]["tables"][::-1])
        self.assertNotEqual(json.dumps(after), json.dumps(before))
        self.assert_green(document=self.loads(document))

    def test_g7(self):
        """The id `setup` of runner.commands with `tool` null and the field `tool` null: this
        check is green (the state of the tree before the tool was built)."""
        document = self.with_setup(self.document(), None)
        document[SECTION]["tool"] = None
        self.assertIsNone(document["runner"]["commands"]["setup"]["tool"])
        self.assert_green(document=document)

    def test_g8(self):
        """The limit of the tables, green by the done_test's letter: a word added to the form of
        `tags` and a word added to the `type` words of a load are in no table, are not read and
        leave the gate green."""
        cases = (('    unknown = sorted(set(section) - {"faces", "edges"})\n',
                  '    unknown = sorted(set(section) - {"faces", "edges", "solids"})\n'),
                 ('        if "type" in entry and kind not in ("force", "pressure"):\n',
                  '        if "type" in entry and kind not in ("force", "pressure", "moment"):\n'))
        for old, new in cases:
            with self.subTest(new=new):
                self.green(SETUP, self.swap(self.text(SETUP), old, new))


if __name__ == "__main__":
    unittest.main()
