"""GM.13.2.a: rule K-d of check_command_links (mcp_server/surface.py), an id of
`runner.commands` that is an exempt item and whose entry is of the kind "cli".

Rows A1 to A6 and AG, one test per row, named after it, and one test that holds the literal
EXEMPT below equal to that of tests/test_gate_commands_gm52e.py.

Every row starts from a fresh parse of mcp_server/coverage.json, made in the test; no file of
the tree is edited, and a change of the parsed document first asserts the state it changes.
Every row reaches check_command_links through ONE helper (`links`), which turns any exception
into a failed assertion that carries its kind and its text. A row that expects a problem asserts
the exact count (one), then the beginning of the problem, then the texts the problem must hold
and the texts it must not hold.

Imports no pipeline module: the standard library and mcp_server.surface. The test of the literal
reads tests/test_gate_commands_gm52e.py as source and does not import it.

Run with:
    python -m unittest tests.test_gate_limits_gm132a -v
"""

import ast
import copy
import json
import unittest
from pathlib import Path

from mcp_server import surface

ROOT = Path(__file__).resolve().parent.parent
BUILT_GATE_TEST = ROOT / "tests" / "test_gate_commands_gm52e.py"

# Written out by hand and held equal to tests/test_gate_commands_gm52e.py by test_literal.
EXEMPT = ("tagging.resolve", "python -m mcp_server", "(no word)")

DOOR = "tagging.resolve"                                # the exempt item that is an id on the tree
NO_IDS = ("python -m mcp_server", "(no word)")          # the two exempt items that are no id on the tree


class _Rows(unittest.TestCase):
    maxDiff = None

    def document(self) -> dict:
        """A fresh parse of the coverage file of the tree: the caller may change it."""
        text = (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")
        return json.loads(text)

    def links(self, document, exempt=EXEMPT) -> list:
        """The ONE door to check_command_links: any exception is a FAILED ASSERTION that carries
        the kind and the text of the exception."""
        try:
            problems = surface.check_command_links(document, exempt)
        except Exception as error:
            self.fail(f"check_command_links raised {type(error).__name__}: {error}")
        self.assertIsInstance(problems, list)
        return problems

    def assert_one(self, problems: list, name: str, held=(), not_held=()) -> None:
        """Exactly ONE problem; it begins with the name in single quotes and a colon; it holds
        each text of `held` and none of `not_held`."""
        self.assertEqual(len(problems), 1, problems)
        start = f"'{name}': "
        self.assertTrue(problems[0].startswith(start), f"the problem does not begin with {start!r}: {problems}")
        for text in held:
            self.assertIn(text, problems[0])
        for text in not_held:
            self.assertNotIn(text, problems[0])

    def commands_of(self, document) -> dict:
        self.assertIn("runner", document)
        self.assertIn("commands", document["runner"])
        self.assertIsInstance(document["runner"]["commands"], dict)
        return document["runner"]["commands"]

    def entry_of(self, document, name: str) -> dict:
        commands = self.commands_of(document)
        self.assertIn(name, commands)
        self.assertIsInstance(commands[name], dict)
        return commands[name]

    def door_as_cli(self) -> dict:
        """A fresh document in which the entry of DOOR is of the kind "cli" and has the id as the
        first item of its argv."""
        document = self.document()
        entry = self.entry_of(document, DOOR)
        self.assertEqual(entry.get("entry"), "module")
        self.assertIsInstance(entry.get("argv"), list)
        self.assertNotIn(DOOR, entry["argv"])
        entry["entry"] = "cli"
        entry["argv"].insert(0, DOOR)
        return document


class ExemptCli(_Rows):
    def test_a1(self):
        """DOOR made a "cli" entry with the id as its first argv item: one problem, the id, the
        word `exempt`."""
        self.assertIn(DOOR, EXEMPT)
        problems = self.links(self.door_as_cli())
        self.assert_one(problems, DOOR, held=(DOOR, "exempt"))

    def test_a2(self):
        """Each of the two other exempt items given an entry: a deep copy of the entry `status`
        with the item as first argv item and `tool` null, the item kept in
        manifest_commands.excluded. One problem each, the item, the word `exempt`."""
        self.assertEqual(tuple(item for item in EXEMPT if item != DOOR), NO_IDS)
        for item in NO_IDS:
            with self.subTest(item=item):
                document = self.document()
                commands = self.commands_of(document)
                self.assertNotIn(item, commands)
                self.assertIn("manifest_commands", document)
                self.assertIn("excluded", document["manifest_commands"])
                self.assertIn(item, document["manifest_commands"]["excluded"])
                entry = copy.deepcopy(self.entry_of(document, "status"))
                self.assertEqual(entry.get("entry"), "cli")
                self.assertEqual(entry["argv"][0], "status")
                self.assertIn("tool", entry)
                entry["argv"][0] = item
                entry["tool"] = None
                commands[item] = entry
                self.assertEqual(self.entry_of(document, "status")["argv"][0], "status")
                self.assert_one(self.links(document), item, held=(item, "exempt"))

    def test_a3(self):
        """The document of A1 with an empty `exempt`: no problem."""
        self.assertEqual(self.links(self.door_as_cli(), ()), [])

    def test_a4(self):
        """The tree's document with `status` added to the exempt items: one problem, which begins
        with that id and holds the word `exempt`."""
        document = self.document()
        entry = self.entry_of(document, "status")
        self.assertEqual(entry.get("entry"), "cli")
        self.assertEqual(entry["argv"][0], "status")
        self.assertNotIn("status", EXEMPT)
        self.assert_one(self.links(document, EXEMPT + ("status",)), "status", held=("exempt",))

    def test_a5(self):
        """DOOR with the `entry` "other": one problem, which holds 'other' in single quotes and
        does not hold the word `exempt`."""
        document = self.document()
        entry = self.entry_of(document, DOOR)
        self.assertEqual(entry.get("entry"), "module")
        self.assertIn(DOOR, EXEMPT)
        entry["entry"] = "other"
        self.assert_one(self.links(document), DOOR, held=("'other'",), not_held=("exempt",))

    def test_a6(self):
        """DOOR made a "cli" entry with its argv as on the tree, whose first item is not the id:
        one problem, which does not hold the word `exempt`."""
        document = self.document()
        entry = self.entry_of(document, DOOR)
        self.assertEqual(entry.get("entry"), "module")
        self.assertIsInstance(entry.get("argv"), list)
        self.assertTrue(entry["argv"])
        self.assertNotEqual(entry["argv"][0], DOOR)
        self.assertIn(DOOR, EXEMPT)
        argv = copy.deepcopy(entry["argv"])
        entry["entry"] = "cli"
        self.assertEqual(entry["argv"], argv)
        self.assert_one(self.links(document), DOOR, not_held=("exempt",))

    def test_ag(self):
        """The tree's document: no problem; DOOR is an exempt item and a "module" entry, and no
        exempt item is the id of a "cli" entry."""
        document = self.document()
        self.assertEqual(self.entry_of(document, DOOR).get("entry"), "module")
        self.assertIn(DOOR, EXEMPT)
        for name, entry in self.commands_of(document).items():
            if name in EXEMPT:
                self.assertIsInstance(entry, dict)
                self.assertNotEqual(entry.get("entry"), "cli", name)
        self.assertEqual(self.links(document), [])


class Literal(_Rows):
    def test_literal(self):
        """EXEMPT of this file equals the one binding of that name at module level of the built
        gate test, read from its source; it holds three items, DOOR and the two of NO_IDS."""
        tree = ast.parse(BUILT_GATE_TEST.read_text(encoding="utf-8"))
        values = [node.value for node in tree.body
                  if isinstance(node, ast.Assign) and len(node.targets) == 1
                  and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "EXEMPT"]
        self.assertEqual(len(values), 1)
        self.assertEqual(ast.literal_eval(values[0]), EXEMPT)
        self.assertEqual(len(set(EXEMPT)), 3)
        self.assertEqual((DOOR,) + NO_IDS, EXEMPT)


if __name__ == "__main__":
    unittest.main()
