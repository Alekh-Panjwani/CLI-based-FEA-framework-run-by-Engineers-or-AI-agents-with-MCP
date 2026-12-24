"""GM.5.2.j: the maintenance gate of the tool tie (the MCP door, gate part 2: the tools of the
snapshot against the `tool` of the entries of `runner.commands`).

For the tree this file stands in (row E1), surface.check_tie is handed the array `tools` of
mcp_server/tools_snapshot.json (N), the parsed mcp_server/coverage.json (C), the server's own
tools (OWN, a literal of this file: a tool with its reason) and NEVER_WORDS of
tests/test_gate_commands_gm52e.py, which this file takes by import of that module and does not
copy. The rules Y-a to Y-g and the form of a problem stand in the docstring of check_tie, the
limits Y1 to Y5 at the head of mcp_server/surface.py.

Rows (each run by the test or tests named after it; a row with several cases runs each case on a
copy of its own):
  E1                    the check on the tree this file stands in: green
  F1 to F9, P5a, P5b    red by problems: their number, and each problem text whole
  U1, U2                what cannot be read: the distinct error
  G1 to G4, P5, P5c     green on a copy
  L1, L2                green by a limit of the head of surface.py, named in the message

A COPY is a fresh parse of N and of C of the tree, each with the function handed to the helper
`copy` for it, where one is handed in, applied to it, both then written as JSON into a new
temporary folder, one for each copy, at the paths they have in the tree. This file opens N and C
of the tree for reading and not for writing.

A row that is no U row reaches read_snapshot and check_tie through the helper `reach`, which turns
an exception into a failed assertion that carries its text. A U row makes its calls of
read_snapshot and of check_tie inside assertRaises and not through `reach`, and asserts the class
of the error, its kind, the beginning of its text and that the text does not hold `cli.py`. A U1
case is run through read_snapshot of a copy (the text of the error then holds the path of N of
that copy) and again at check_tie itself, which is handed what the parsed N of a second copy holds
under `tools`, None where the case takes `tools` out.

The phrases of the rules stand in this file by literal and are not taken from a name of
surface.py.

Imports: the standard library, mcp_server.surface, tests._gate_listing and
tests.test_gate_commands_gm52e (bound as a module; no class of it is a name of this file).

Run with:
    python -m unittest tests.test_gate_tie_gm52j -v
"""

import ast
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

from mcp_server import surface
from tests import _gate_listing as gate
from tests import test_gate_commands_gm52e as commands_gate

ROOT = Path(__file__).resolve().parent.parent

C = "mcp_server/coverage.json"
N = "mcp_server/tools_snapshot.json"

# The server's own tools, hand-kept: {tool: reason}. Bound once, so that a later leaf can take it by import.
OWN = {
    "server_info": "The decorator in build_server of mcp_server/server.py registers it; it is not made from an "
                   "entry of runner.commands, and no id is built for it.",
}

# The phrases of the rules Y-a to Y-g, by literal.
Y_A = "is the tool of no id and is no own tool of the server"
Y_B = "is an own tool of the server and is also the tool of"
Y_C = "is the tool of more than one id"
Y_D = "is named by a tool slot and is no tool of the snapshot"
Y_E = "is an own tool of the server and is no tool of the snapshot"
Y_F = "is an own tool of the server and has no reason that is a non-empty text"
Y_G = "is tied to a never-a-tool word"

SNAPSHOT_KIND = "tool snapshot"
MANIFEST_KIND = "manifest"
SNAPSHOT_START = "surface reader: [tool snapshot] the snapshot: "
MANIFEST_START = "surface reader: [manifest] the coverage document: "

PIN = "green by the limit {limit} of the head of surface.py ({words}): this row is the pin of that limit"


def problem(tool: str, phrase: str, *ids) -> str:
    """The ONE form of a problem: the tool in single quotes, a colon, the phrase and, where the
    rule names ids, one blank and the ids, sorted, each in single quotes, joined by `, `."""
    behind = " " + ", ".join(f"'{name}'" for name in sorted(ids)) if ids else ""
    return f"'{tool}': {phrase}{behind}"


class Rows(unittest.TestCase):
    """The helpers of the rows. No test of its own."""

    maxDiff = None

    # ---------------------------------------------------------------- the one helper
    def reach(self, function, *arguments):
        """A row that is no U row calls read_snapshot and check_tie through here: an exception is a
        failed assertion that carries its text."""
        try:
            return function(*arguments)
        except Exception as error:      # noqa: BLE001 - on purpose: any error is a red row
            self.fail(f"{type(error).__name__}: {error}")

    # ---------------------------------------------------------------- the documents and the copies
    def never(self) -> tuple:
        """The words handed to the check as `never_words`: taken by import, at least one."""
        words = commands_gate.NEVER_WORDS
        self.assertTrue(words)
        return words

    def first_word(self) -> tuple:
        """w0 and t0: the first of those words, and the same with every `-` made `_`."""
        word = self.never()[0]
        return word, word.replace("-", "_")

    def place(self, root, name: str) -> str:
        return os.path.join(os.fspath(root), *name.split("/"))

    def parsed(self, root, name: str):
        with open(self.place(root, name), encoding="utf-8") as handle:
            return json.loads(handle.read())

    def names(self) -> list:
        """The tool names of N of the tree, by a fresh parse."""
        return [tool["name"] for tool in self.parsed(ROOT, N)["tools"]]

    def copy(self, on_n=None, on_c=None) -> str:
        """ONE copy: a fresh parse of N and of C of the tree, `on_n` applied to the parsed N and
        `on_c` to the parsed C, both written as JSON into a new folder of the test's own; returns
        that folder."""
        snapshot, coverage = self.parsed(ROOT, N), self.parsed(ROOT, C)
        self.assertEqual(list(snapshot), ["tools"])
        if on_n is not None:
            on_n(snapshot)
        if on_c is not None:
            on_c(coverage)
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        for name, document in ((N, snapshot), (C, coverage)):
            target = self.place(holder.name, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(document, indent=1) + "\n")
        return holder.name

    def check(self, root, own, never) -> list:
        """The door of a row: read_snapshot of the root, a plain parse of its C, check_tie."""
        return surface.check_tie(gate.read_snapshot(root), self.parsed(root, C), own, never)

    def problems(self, root, own=None, never=None) -> list:
        return self.reach(self.check, root, OWN if own is None else own, self.never() if never is None else never)

    # ---------------------------------------------------------------- recipes
    def commands(self, coverage) -> dict:
        found = coverage["runner"]["commands"]
        self.assertIs(type(found), dict)
        return found

    def item(self, snapshot, name: str) -> None:
        """ITEM(x): a tool object of the name x added LAST to `tools`; the name is absent before."""
        self.assertNotIn(name, [tool["name"] for tool in snapshot["tools"]])
        snapshot["tools"].append({"name": name, "description": "x", "inputSchema": {}})

    def entry(self, coverage, new_id: str, tool) -> None:
        """ENTRY(i, t): a copy of the entry of `materials` with its `tool` made t, added LAST
        under the new id i; the id is absent before."""
        found = self.commands(coverage)
        self.assertNotIn(new_id, found)
        added = copy.deepcopy(found["materials"])
        self.assertIn("tool", added)
        added["tool"] = tool
        found[new_id] = added

    def slot(self, coverage, name: str, old, new) -> None:
        """The `tool` of the id `name` made `new`; it is `old` before."""
        held = self.commands(coverage)[name]
        self.assertIs(type(held["tool"]), type(old))
        self.assertEqual(held["tool"], old)
        held["tool"] = new

    def tool_object(self, snapshot, name: str) -> dict:
        """The item of `tools` that has the name; it stands once."""
        found = [tool for tool in snapshot["tools"] if tool["name"] == name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    # ---------------------------------------------------------------- assertions
    def red(self, problems: list, expected: list) -> None:
        """The number of problems, then each problem whole (as a set: the order is not held)."""
        self.assertEqual(len(set(expected)), len(expected))
        self.assertEqual(len(problems), len(expected), problems)
        self.assertEqual(set(problems), set(expected))

    def green(self, problems: list, message=None) -> None:
        self.assertEqual(problems, [], message)

    def refused(self, caught, kind: str, start: str, *words) -> str:
        """A U row: the class, the kind, the beginning of the text, the row's words, and the place
        given (the text does not hold the default `cli.py`)."""
        error = caught.exception
        text = str(error)
        self.assertIs(type(error), surface.SurfaceError)
        self.assertEqual(error.kind, kind)
        self.assertEqual(text[:len(start)], start)
        self.assertNotIn("cli.py", text)
        for word in words:
            self.assertIn(word, text)
        return text


class TheTree(Rows):
    """E1, and what this file holds by literal."""

    def test_e1(self):
        """The two files of the tree this file stands in, OWN and the imported words: no error and
        0 problems."""
        problems = self.problems(ROOT)
        self.green(problems, "the tool tie of the tree is red:\n" + "\n".join(problems))

    def test_literals(self):
        """No text literal of this file is one of the imported words; OWN is bound ONCE, at module
        level, as a dict display; no test class of another module is a name of this one."""
        with open(__file__, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        texts = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and type(node.value) is str}
        self.assertEqual(sorted(texts & set(self.never())), [])
        stores = [node for node in ast.walk(tree)
                  if isinstance(node, ast.Name) and node.id == "OWN" and isinstance(node.ctx, ast.Store)]
        self.assertEqual(len(stores), 1)
        bound = [node for node in tree.body if isinstance(node, ast.Assign) and stores[0] in node.targets]
        self.assertEqual(len(bound), 1)
        self.assertIsInstance(bound[0].value, ast.Dict)
        self.assertIs(type(OWN), dict)
        self.assertIs(type(commands_gate), type(unittest))
        self.assertEqual([name for name, value in globals().items()
                          if isinstance(value, type) and issubclass(value, unittest.TestCase)
                          and value.__module__ != __name__], [])


class Red(Rows):
    """F1 to F9, P5a, P5b: each alone on a copy, red by problems."""

    def test_f1(self):
        """F1: `list.tool` "list_projects" made "all_projects": 2 problems."""
        self.assertNotIn("all_projects", self.names())
        root = self.copy(on_c=lambda coverage: self.slot(coverage, "list", "list_projects", "all_projects"))
        self.red(self.problems(root), [problem("all_projects", Y_D, "list"), problem("list_projects", Y_A)])

    def test_f1b(self):
        """F1b: a name is compared whole: `list.tool` made "list_project": 2 problems."""
        self.assertNotIn("list_project", self.names())
        root = self.copy(on_c=lambda coverage: self.slot(coverage, "list", "list_projects", "list_project"))
        self.red(self.problems(root), [problem("list_project", Y_D, "list"), problem("list_projects", Y_A)])

    def test_f2(self):
        """F2: a tool added to the snapshot alone: 1 problem."""
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, "second_tool"))
        self.red(self.problems(root), [problem("second_tool", Y_A)])

    def test_f3(self):
        """F3: the item named server_info taken out of the snapshot: 1 problem."""
        def on_n(snapshot):
            snapshot["tools"].remove(self.tool_object(snapshot, "server_info"))
        root = self.copy(on_n=on_n)
        self.red(self.problems(root), [problem("server_info", Y_E)])

    def test_f4(self):
        """F4: a tool that is both: `run.tool` null made "server_info": 1 problem."""
        root = self.copy(on_c=lambda coverage: self.slot(coverage, "run", None, "server_info"))
        self.red(self.problems(root), [problem("server_info", Y_B, "run")])

    def test_f5(self):
        """F5: a second id: ENTRY("things", "list_projects"): 1 problem that names both ids."""
        def on_c(coverage):
            self.assertEqual(self.commands(coverage)["list"]["tool"], "list_projects")
            self.entry(coverage, "things", "list_projects")
        root = self.copy(on_c=on_c)
        self.red(self.problems(root), [problem("list_projects", Y_C, "list", "things")])

    def test_f6a(self):
        """F6a: for each imported word w in turn, t = w with every `-` made `_`: ENTRY(w, t) and
        ITEM(t): 1 problem, of rule Y-g."""
        words = self.never()
        self.assertGreaterEqual(len(words), 1)
        for word in words:
            tool = word.replace("-", "_")
            with self.subTest(word=word):
                root = self.copy(on_n=lambda snapshot: self.item(snapshot, tool),
                                 on_c=lambda coverage: self.entry(coverage, word, tool))
                self.red(self.problems(root), [problem(tool, Y_G, word)])

    def test_f6b(self):
        """F6b: a tool the snapshot held already: ENTRY(w0, "project_status"): 2 problems."""
        word, _ = self.first_word()

        def on_c(coverage):
            self.assertEqual(self.commands(coverage)["status"]["tool"], "project_status")
            self.entry(coverage, word, "project_status")
        self.assertIn("project_status", self.names())
        root = self.copy(on_c=on_c)
        self.red(self.problems(root), [problem("project_status", Y_C, "status", word),
                                       problem("project_status", Y_G, word)])

    def test_f6c(self):
        """F6c: the reach of rule Y-g: ENTRY(w0, t0) on C alone: 1 problem, of rule Y-d, and none
        of Y-g, for t0 is no tool of the snapshot."""
        word, tool = self.first_word()
        self.assertNotIn(tool, self.names())
        root = self.copy(on_c=lambda coverage: self.entry(coverage, word, tool))
        self.red(self.problems(root), [problem(tool, Y_D, word)])

    def test_f6d(self):
        """F6d: the words are those handed in: the copy of P5, the one word `things` handed in:
        1 problem."""
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, "list_things"),
                         on_c=lambda coverage: self.entry(coverage, "things", "list_things"))
        self.red(self.problems(root, never=("things",)), [problem("list_things", Y_G, "things")])

    def test_f7(self):
        """F7: the reason of server_info made "", made " ", made null: 1 problem each."""
        self.assertTrue(OWN["server_info"].strip())
        for reason in ("", " ", None):
            with self.subTest(reason=reason):
                self.red(self.problems(self.copy(), own=dict(OWN, server_info=reason)), [problem("server_info", Y_F)])

    def test_f8(self):
        """F8: OWN handed in EMPTY: 1 problem (the mapping is what lets server_info pass)."""
        self.red(self.problems(self.copy(), own={}), [problem("server_info", Y_A)])

    def test_f9(self):
        """F9: a second item of OWN, second_tool with the reason "x": 1 problem."""
        self.assertNotIn("second_tool", OWN)
        self.assertNotIn("second_tool", self.names())
        self.red(self.problems(self.copy(), own=dict(OWN, second_tool="x")), [problem("second_tool", Y_E)])

    def test_p5a(self):
        """P5a: on C alone ENTRY("things", "list_things"): 1 problem."""
        self.assertNotIn("list_things", self.names())
        root = self.copy(on_c=lambda coverage: self.entry(coverage, "things", "list_things"))
        self.red(self.problems(root), [problem("list_things", Y_D, "things")])

    def test_p5b(self):
        """P5b: on N alone ITEM("list_things"): 1 problem."""
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, "list_things"))
        self.red(self.problems(root), [problem("list_things", Y_A)])


class CannotBeRead(Rows):
    """U1, U2: the distinct error, asserted as the error and not as a list of problems."""

    def u1_cases(self) -> list:
        def taken_out(snapshot):
            self.assertIn("tools", snapshot)
            del snapshot["tools"]

        def keyed(snapshot):
            self.assertIs(type(snapshot["tools"]), list)
            snapshot["tools"] = {tool["name"]: tool for tool in snapshot["tools"]}

        def a_text(snapshot):
            self.assertIs(type(snapshot["tools"][0]), dict)
            snapshot["tools"][0] = "x"

        def no_name(snapshot):
            self.assertIn("name", snapshot["tools"][0])
            del snapshot["tools"][0]["name"]

        return [("`tools` taken out", taken_out), ("`tools` an object keyed by name", keyed),
                ("an item made the text x", a_text), ("the key `name` taken out of an item", no_name)]

    def test_u1(self):
        """U1 through read_snapshot of the copy: the changed FILE is the error of the kind "tool
        snapshot", and its text holds the path of the copy's file."""
        for label, recipe in self.u1_cases():
            with self.subTest(case=label):
                root = self.copy(on_n=recipe)
                path = self.place(root, N)
                with self.assertRaises(surface.SurfaceError) as caught:
                    self.check(root, OWN, self.never())
                self.refused(caught, SNAPSHOT_KIND, f"surface reader: [tool snapshot] {path}: ", path)

    def test_u1_handed_in(self):
        """U1 at check_tie itself: the changed VALUE of `tools` (None where `tools` is taken out),
        as the copy's file holds it, handed to check_tie beside the unchanged parsed C: the error
        of the kind "tool snapshot" at the place `the snapshot`."""
        for label, recipe in self.u1_cases():
            with self.subTest(case=label):
                root = self.copy(on_n=recipe)
                value = self.parsed(root, N).get("tools")
                document = self.parsed(root, C)
                self.assertEqual(document, self.parsed(ROOT, C))
                with self.assertRaises(surface.SurfaceError) as caught:
                    surface.check_tie(value, document, OWN, self.never())
                self.refused(caught, SNAPSHOT_KIND, SNAPSHOT_START)

    def test_u2(self):
        """U2: a coverage document that cannot be read is the error of the kind "manifest" at the
        place `the coverage document`; for a fault of the entry of `list` the text holds
        `runner.commands.list`."""
        def no_runner(coverage):
            self.assertIn("runner", coverage)
            del coverage["runner"]

        def an_array(coverage):
            coverage["runner"]["commands"] = list(self.commands(coverage).values())

        def null_entry(coverage):
            self.assertIs(type(self.commands(coverage)["list"]), dict)
            coverage["runner"]["commands"]["list"] = None

        def no_tool(coverage):
            self.assertIn("tool", self.commands(coverage)["list"])
            del coverage["runner"]["commands"]["list"]["tool"]

        cases = [("`runner` taken out", no_runner, ()),
                 ("`runner.commands` made an array", an_array, ()),
                 ("the entry of `list` made null", null_entry, ("runner.commands.list",)),
                 ("the key `tool` taken out of the entry of `list`", no_tool, ("runner.commands.list",)),
                 ("`list.tool` made 5", lambda coverage: self.slot(coverage, "list", "list_projects", 5),
                  ("runner.commands.list",)),
                 ("`list.tool` made false", lambda coverage: self.slot(coverage, "list", "list_projects", False),
                  ("runner.commands.list",))]
        for label, recipe, words in cases:
            with self.subTest(case=label):
                root = self.copy(on_c=recipe)
                with self.assertRaises(surface.SurfaceError) as caught:
                    self.check(root, OWN, self.never())
                self.refused(caught, MANIFEST_KIND, MANIFEST_START, *words)


class Green(Rows):
    """G1 to G4, P5, P5c: each alone on a copy, no error and 0 problems; L1, L2: green by a limit."""

    def test_g1(self):
        """G1: the ids of `runner.commands` in reverse order."""
        def on_c(coverage):
            found = self.commands(coverage)
            self.assertGreater(len(found), 1)
            coverage["runner"]["commands"] = dict(reversed(list(found.items())))
            self.assertNotEqual(list(coverage["runner"]["commands"]), list(found))
        self.green(self.problems(self.copy(on_c=on_c)))

    def test_g2(self):
        """G2: `tools` in reverse order."""
        def on_n(snapshot):
            before = [tool["name"] for tool in snapshot["tools"]]
            self.assertGreater(len(before), 1)
            snapshot["tools"].reverse()
            self.assertNotEqual([tool["name"] for tool in snapshot["tools"]], before)
        self.green(self.problems(self.copy(on_n=on_n)))

    def test_g3(self):
        """G3: a null slot ties nothing: ENTRY(w0, null)."""
        word, _ = self.first_word()
        self.green(self.problems(self.copy(on_c=lambda coverage: self.entry(coverage, word, None))))

    def test_g4(self):
        """G4: the copy of F6a for w0, with no word handed in."""
        word, tool = self.first_word()
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, tool),
                         on_c=lambda coverage: self.entry(coverage, word, tool))
        self.green(self.problems(root, never=()))

    def test_p5(self):
        """P5: ENTRY("things", "list_things") on C AND ITEM("list_things") on N."""
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, "list_things"),
                         on_c=lambda coverage: self.entry(coverage, "things", "list_things"))
        self.assertNotIn("things", self.never())
        self.green(self.problems(root), PIN.format(
            limit="Y2", words="check_tie sees ONE state of two parsed documents and not a change"))

    def test_p5c(self):
        """P5c: ITEM("second_tool") on N AND the item second_tool with the reason "x" in OWN."""
        self.assertNotIn("second_tool", OWN)
        root = self.copy(on_n=lambda snapshot: self.item(snapshot, "second_tool"))
        self.green(self.problems(root, own=dict(OWN, second_tool="x")), PIN.format(
            limit="Y5", words="The server's own tools are hand-kept"))

    def test_l1(self):
        """L1: the `description` of list_projects made "x", its `inputSchema` made {}, and the key
        `command` with the value "list" added to that item."""
        def on_n(snapshot):
            tool = self.tool_object(snapshot, "list_projects")
            self.assertNotEqual(tool["description"], "x")
            self.assertNotEqual(tool["inputSchema"], {})
            self.assertNotIn("command", tool)
            tool.update(description="x", inputSchema={}, command="list")
        self.green(self.problems(self.copy(on_n=on_n)), PIN.format(limit="Y4", words="The tool tie holds NAMES"))

    def test_l2(self):
        """L2: every top-level key of C but `runner` taken out, and every key but `tool` taken out
        of every entry of `runner.commands`."""
        def on_c(coverage):
            found = self.commands(coverage)
            self.assertGreater(len(coverage), 1)
            self.assertTrue(any("writes" in held for held in found.values()))
            for key in [key for key in coverage if key != "runner"]:
                del coverage[key]
            for held in found.values():
                self.assertGreater(len(held), 1)
                for key in [key for key in held if key != "tool"]:
                    del held[key]
            self.assertEqual(list(coverage), ["runner"])
            self.assertEqual({tuple(held) for held in found.values()}, {("tool",)})
        self.green(self.problems(self.copy(on_c=on_c)), PIN.format(
            limit="Y1", words="The never-a-tool ROUTES are not held on the listed side") + "; " + PIN.format(
            limit="Y3", words="The never-a-tool words are hand-kept"))


if __name__ == "__main__":
    unittest.main()
