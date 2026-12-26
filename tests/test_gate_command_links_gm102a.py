"""GM.10.2.a: the link between an id of runner.commands and what its entry makes the server
start (check_command_links of mcp_server/surface.py), and the rows of check_commands that the
work review of GM.5.2.e found missing.

Rows L1 to L6 and L3b: the rules K-a to K-c of check_command_links. Rows N1 to N8: each of the
eight never-a-tool words given a tool in turn. Rows N9 to N12: each of the four never-a-tool
routes whose word has no tool today. One test per row, named after it, and one test that holds
the literals below equal to those of tests/test_gate_commands_gm52e.py.

Every row runs on a deep copy of the parsed mcp_server/coverage.json made in the test; no file
of the tree is edited, and a change of the copy first asserts that the place it changes exists.
Every row but L6 reaches the functions of surface through ONE helper (`call`), which turns a
SurfaceError into a failed assertion that carries its text; L6 calls check_command_links bare
inside assertRaises and asserts the kind. A red row asserts the exact count of problems (one),
then the beginning of the problem, then, where the row names one, a text the problem must hold.

On two kinds of rows of tests/test_gate_commands_gm52e.py, which this leaf does not edit (line
numbers are those of the files at commit 2e6b19d):
test_e4 of that file compares the table the loader gives for the built coverage file with the
one it gives for a copy without the section `manifest_commands`; the loader takes its table
from `runner.commands` alone (mcp_server/coverage.py:120-127), so no content of that section can
make that equality fail, and the row can fail by its three counts (10 ids, 8 tool names, 2 null)
or once a loader reads the section.
The rows test_g1 to test_g6 of that file each change a copy (of cli.py in five of them, of the
coverage document in test_g5) in a way that must leave the gate green, and each asserts through
assert_green the 26 texts of Table W and then no problem: such a row fails when the reader gives
another word list than Table W or when check_commands gives a problem, and a rule taken out of
check_commands cannot make it fail, because that takes problems away and adds none.

Imports no pipeline module: the standard library and mcp_server.surface; the test of the
literals alone imports tests.test_gate_commands_gm52e.

Run with:
    python -m unittest tests.test_gate_command_links_gm102a -v
"""

import copy
import json
import unittest
from pathlib import Path

from mcp_server import surface

ROOT = Path(__file__).resolve().parent.parent

# Written out by hand and held equal to tests/test_gate_commands_gm52e.py by test_literals.
EXEMPT = ("tagging.resolve", "python -m mcp_server", "(no word)")
NEVER_WORDS = ("open-report", "delete-run", "delete-study", "delete-project")   # GM.20.2.a: copy-run, rename-run and rename-project carry a tool; GM.20.2.b1: edit-run too
# GM.20.2.b1: untag carries a tool and its route by name is the tool: (untag, by-name) left the list.
NEVER_ROUTES = (("tag", "click"), ("view", "window"), ("new", "picker"), ("setup", "guided"))
SPELLINGS = {"-h": "help", "--help": "help"}

# The one never-a-tool route whose word has no tool today (row N12), and the four whose word HAS
# a tool on the tree, with the route under excluded_routes (`new` and `setup` since GM.3.2.a:
# rows N10 and N11; `view` since GM.3.2.b: row N9).
UNBOUND_ROUTES = ()      # GM.20.2.b1: untag has its tool, no route of the list is left unbound
BOUND_ROUTES = (("tag", "click"), ("new", "picker"), ("setup", "guided"), ("view", "window"))

TOOL = "x_tool"         # the invented tool name of the N rows


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        text = (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")
        self.parsed = json.loads(text)

    def document(self) -> dict:
        """A deep copy of the parsed coverage file of the tree: the caller may change it."""
        return copy.deepcopy(self.parsed)

    def call(self, function, *arguments, **keywords):
        """The ONE door to the functions of surface: a SurfaceError is a FAILED ASSERTION that
        carries the error's text."""
        try:
            return function(*arguments, **keywords)
        except surface.SurfaceError as error:
            self.fail(f"surface raised: {error}")

    def links(self, document, exempt=EXEMPT) -> list:
        return self.call(surface.check_command_links, document, exempt)

    def problems(self, document) -> list:
        """check_commands with the words of the tree and the literals of this file."""
        words = self.call(surface.command_words, ROOT)
        return self.call(surface.check_commands, words, document, exempt=EXEMPT, never_words=NEVER_WORDS,
                         never_routes=NEVER_ROUTES, spellings=SPELLINGS)

    def assert_one(self, problems: list, name: str, *held: str) -> None:
        """Exactly ONE problem; it begins with the name in single quotes and a colon; it holds
        each text of `held`."""
        self.assertEqual(len(problems), 1, problems)
        start = f"'{name}': "
        self.assertTrue(problems[0].startswith(start), f"the problem does not begin with {start!r}: {problems}")
        for text in held:
            self.assertIn(text, problems[0])

    def commands_of(self, document) -> dict:
        self.assertIn("runner", document)
        self.assertIn("commands", document["runner"])
        return document["runner"]["commands"]

    def entry_of(self, document, name: str) -> dict:
        commands = self.commands_of(document)
        self.assertIn(name, commands)
        self.assertIsInstance(commands[name], dict)
        return commands[name]

    def with_tool(self, word: str) -> dict:
        """A copy of the document in which `word` is taken out of manifest_commands.excluded and
        added to runner.commands as a copy of the entry `status`: the id `word`, the first argv
        item `word`, body.command `word`, `tool` the text TOOL."""
        document = self.document()
        self.assertIn("manifest_commands", document)
        self.assertIn("excluded", document["manifest_commands"])
        excluded = document["manifest_commands"]["excluded"]
        self.assertIn(word, excluded)
        del excluded[word]
        entry = copy.deepcopy(self.entry_of(document, "status"))
        self.assertEqual(entry["argv"][0], "status")
        self.assertIn("command", entry["body"])
        self.assertIn("tool", entry)
        entry["argv"][0] = word
        entry["body"]["command"] = word
        entry["tool"] = TOOL
        commands = self.commands_of(document)
        self.assertNotIn(word, commands)
        commands[word] = entry
        return document


class Links(_Rows):
    def test_l1(self):
        """On the tree: no problem of the links and none of check_commands; thirteen entries, twelve of
        the fea door and one module door."""
        document = self.document()
        self.assertEqual(self.links(document), [])
        self.assertEqual(self.problems(document), [])
        kinds = [entry["entry"] for entry in self.commands_of(document).values()]
        self.assertEqual((len(kinds), kinds.count("cli"), kinds.count("module")), (24, 23, 1))     # (23, 22, 1) before GM.20.2.c (`start-check`);(22, 21, 1) before GM.20.2.c1 (`view-picture`); (21, 20, 1) before GM.20.2.b3 (`start-study`)

    def test_l2(self):
        """The first argv item of `list` is another word: one problem, the id, the word."""
        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertEqual(entry["argv"][0], "list")
        entry["argv"][0] = "delete-project"
        self.assert_one(self.links(document), "list", "delete-project")

    def test_l3(self):
        """The first argv item of `list` is an object, no plain text: one problem, the id."""
        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertEqual(entry["argv"][0], "list")
        entry["argv"][0] = {"value": "project"}
        self.assert_one(self.links(document), "list")

    def test_l3b(self):
        """The argv of `list` has no first item: the empty list; the key removed; no list at all.
        One problem each, the id."""
        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertIn("argv", entry)
        entry["argv"] = []
        self.assert_one(self.links(document), "list", "no first item")

        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertIn("argv", entry)
        del entry["argv"]
        self.assert_one(self.links(document), "list", "no first item")

        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertIn("argv", entry)
        entry["argv"] = {"0": "list"}
        self.assert_one(self.links(document), "list", "no first item")

    def test_l4(self):
        """A module entry: `status` made one (its argv unchanged) is no exempt item; the module
        door of the tree, an exempt item, gives no problem; with the exempt list emptied of it
        it gives one; with another `module` it gives one."""
        document = self.document()
        entry = self.entry_of(document, "status")
        self.assertEqual(entry["entry"], "cli")
        argv = copy.deepcopy(entry["argv"])
        entry["entry"] = "module"
        self.assertEqual(entry["argv"], argv)
        self.assertNotIn("status", EXEMPT)
        self.assert_one(self.links(document), "status", "exempt")

        document = self.document()
        entry = self.entry_of(document, "tagging.resolve")
        self.assertEqual((entry["entry"], entry["module"]), ("module", "tagging.resolve"))
        self.assertIn("tagging.resolve", EXEMPT)
        self.assertEqual(self.links(document), [])

        without = tuple(item for item in EXEMPT if item != "tagging.resolve")
        self.assertEqual(len(without), len(EXEMPT) - 1)
        self.assert_one(self.links(document, without), "tagging.resolve", "exempt")

        document = self.document()
        entry = self.entry_of(document, "tagging.resolve")
        self.assertEqual(entry["module"], "tagging.resolve")
        entry["module"] = "tagging.pick"
        self.assert_one(self.links(document), "tagging.resolve", "'tagging.pick'")

    def test_l5(self):
        """An entry that is neither of the two kinds: `entry` another value; the key removed; the
        whole entry a text. One problem each, the id."""
        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertEqual(entry["entry"], "cli")
        entry["entry"] = "other"
        self.assert_one(self.links(document), "list", "'other'")

        document = self.document()
        entry = self.entry_of(document, "list")
        self.assertIn("entry", entry)
        del entry["entry"]
        self.assert_one(self.links(document), "list")

        document = self.document()
        self.entry_of(document, "list")
        self.commands_of(document)["list"] = "x"
        self.assert_one(self.links(document), "list")

    def test_l6(self):
        """The document without `runner`, without `runner.commands`, with a `runner.commands` that
        is no object: a SurfaceError of the kind `manifest`, never a problem list."""
        def no_runner(document):
            del document["runner"]

        def no_commands(document):
            del document["runner"]["commands"]

        def commands_a_list(document):
            document["runner"]["commands"] = []

        for breaker in (no_runner, no_commands, commands_a_list):
            with self.subTest(broken=breaker.__name__):
                document = self.document()
                self.commands_of(document)
                breaker(document)
                with self.assertRaises(surface.SurfaceError) as raised:
                    surface.check_command_links(document, EXEMPT)
                self.assertEqual(raised.exception.kind, "manifest")
                self.assertIn("[manifest]", str(raised.exception))


class NeverWords(_Rows):
    def never_word(self, word: str) -> None:
        """The word given a tool: check_commands gives exactly ONE problem, which begins with the
        word; the links give none."""
        self.assertIn(word, NEVER_WORDS)
        document = self.with_tool(word)
        self.assert_one(self.problems(document), word)
        self.assertEqual(self.links(document), [])

    def test_n1(self):
        self.never_word("open-report")

    def test_n2(self):
        self.never_word("delete-run")

    def test_n3(self):
        self.never_word("delete-study")

    def test_n4(self):
        self.never_word("delete-project")

    def has_tool_now(self, word: str) -> None:
        """GM.20.2.a: the word left the never-a-tool list with its tool. On the tree it is no
        never-word, its entry names a tool, and neither check has a problem."""
        self.assertNotIn(word, NEVER_WORDS)
        document = self.document()
        self.assertIsInstance(self.entry_of(document, word)["tool"], str)
        self.assertEqual(self.problems(document), [])
        self.assertEqual(self.links(document), [])

    def test_n5(self):
        self.has_tool_now("rename-run")

    def test_n6(self):
        self.has_tool_now("rename-project")

    def test_n7(self):
        self.has_tool_now("copy-run")

    def test_n8(self):
        self.has_tool_now("edit-run")       # GM.20.2.b1


class NeverRoutes(_Rows):
    def never_route(self, word: str, route: str) -> None:
        """The word given a tool with no entry under excluded_routes: check_commands gives exactly
        ONE problem, which begins with the word and holds the route in single quotes. With the
        route excluded under the word: no problem."""
        self.assertIn((word, route), UNBOUND_ROUTES)
        document = self.with_tool(word)
        self.assertIn("excluded_routes", document["manifest_commands"])
        routes = document["manifest_commands"]["excluded_routes"]
        self.assertNotIn(word, routes)
        self.assert_one(self.problems(document), word, f"'{route}'")

        routes[word] = {route: "It can open a window."}
        self.assertEqual(self.problems(document), [])

    def bound_route(self, word: str, route: str) -> None:
        """The word HAS a tool on the tree and its route stands under excluded_routes: no problem.
        With the routes of the word taken out: check_commands gives exactly ONE problem, which
        begins with the word and holds the route in single quotes."""
        self.assertIn((word, route), BOUND_ROUTES)
        document = self.document()
        self.assertIsInstance(self.entry_of(document, word)["tool"], str)
        routes = document["manifest_commands"]["excluded_routes"]
        self.assertEqual(sorted(routes[word]), [route])
        self.assertEqual(self.problems(document), [])
        del routes[word]
        self.assert_one(self.problems(document), word, f"'{route}'")

    def test_n9(self):
        self.bound_route("view", "window")

    def test_n10(self):
        self.bound_route("new", "picker")

    def test_n11(self):
        self.bound_route("setup", "guided")

    def test_n12(self):
        """GM.20.2.b1: untag carries a tool and the removal by name IS that tool: the route left
        the never-a-tool routes, the word stands under no excluded route, and no check has a problem."""
        self.assertNotIn(("untag", "by-name"), NEVER_ROUTES)
        self.assertEqual(UNBOUND_ROUTES, ())
        document = self.document()
        self.assertIsInstance(self.entry_of(document, "untag")["tool"], str)
        self.assertNotIn("untag", document["manifest_commands"]["excluded_routes"])
        self.assertEqual(self.problems(document), [])
        self.assertEqual(self.links(document), [])


class Literals(_Rows):
    def test_literals(self):
        """The literals of this file equal those of the built gate test, so the two files cannot
        part unseen; the four routes of N9 to N12 and (tag, click) are the five never-routes."""
        from tests import test_gate_commands_gm52e as built
        self.assertEqual(EXEMPT, built.EXEMPT)
        self.assertEqual(NEVER_WORDS, built.NEVER_WORDS)
        self.assertEqual(NEVER_ROUTES, built.NEVER_ROUTES)
        self.assertEqual(SPELLINGS, built.SPELLINGS)
        self.assertEqual((len(EXEMPT), len(set(NEVER_WORDS)), len(set(NEVER_ROUTES))), (3, 4, 4))
        self.assertEqual(sorted(BOUND_ROUTES + UNBOUND_ROUTES), sorted(NEVER_ROUTES))


if __name__ == "__main__":
    unittest.main()
