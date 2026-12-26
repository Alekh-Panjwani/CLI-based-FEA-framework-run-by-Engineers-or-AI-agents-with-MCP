"""GM.5.2.i: the maintenance gate of the tool listing (the MCP door, gate part 2: the snapshot).

mcp_server/tools_snapshot.json (N) is a hand-kept copy of what a client is shown for `tools/list`.
`read_snapshot` of tests/_gate_listing.py reads the N of a tree, surface.check_listing compares a
listing with it, and the two doors of tests/_gate_listing.py take the listing of a tree: `listing`
through the real server object in a child process, `table_listing` from the tool table, behind the
server's own tools as its caller hands them in (no server; allowed only where mcp_server/server.py
has the bytes of the unchanged copy's).

Rows (one test per row, named after it; a row with several recipes runs each as a case of its own
on a fresh copy):
  E3, E3b, E4     the gate on the tree; the tie of the two doors on an unchanged copy; the door
                  does not need N
  D1 to D14       the code of a copy changed, its N as it is: red by problems
  O1 to O7        the N of a copy changed, its code as it is: red by problems
  U1 to U6        what cannot be taken or cannot be used: the distinct error
  G1 to G6        changes that leave the gate green
  L1 to L3        green by an accepted limit of the head of surface.py, named in the message
  the other tests the kinds and the place of N, the form checks of check_listing, an empty
                  snapshot, the guards of the doors, and the JSON text of a value in a problem
                  text (test_json_text: check_listing writes it without the module `json`, and
                  the test holds it against json.dumps)

A COPY is a folder in the test's own temporary folder that holds every file pipeline_files gives
for the tree, mcp_server/coverage.json (C) and N, byte for byte, with ONLY the recipe applied. A
recipe on mcp_server/tools.py (T) or mcp_server/server.py (S) asserts that its quoted text stands
once in the file; a recipe on C or on N changes the parsed document and writes it back as JSON.
No file of the tree is edited. Every row that holds a listing against N takes the N of ITS copy
(E3: of the tree itself) with read_snapshot; E4 and U1 to U3 take no N.

Which door: the real door for E3, E3b, E4, D10, D11, D12, U3, the second case of U2, L1 and the
second case of L3; the table door for the other D, G and L rows, U1 and the first case of U2. The
O rows and U4 to U6 change N alone: after the row has asserted that every file pipeline_files
gives and C are byte for byte the unchanged copy's, an O row takes a deep copy of the real
listing of the unchanged copy, which is taken once and kept (nothing is kept when a door raised).

Every row but a U row reaches the doors, read_snapshot and check_listing through ONE helper
(reach), which turns an exception into a failed assertion that carries its text; a U row calls
them bare inside assertRaises and asserts the class, the kind, the row's words and that the text
does not hold `cli.py`. A red row asserts the number of problems and each problem whole, or, for
a tool that stands on one side, its beginning and the listed object parsed back from the text.
Nothing is read at import or in a class set-up.

N is the one literal of the gate: this file holds no count of tools, no list of the tool names,
no schema of a listed tool and no description of the tree; a row names a tool only inside its
recipe, and a row on `each pipeline tool` takes them as the tools of N but server_info.

Imports no pipeline module: the standard library, mcp_server.surface and tests._gate_listing.

Run with:
    python -m unittest tests.test_gate_listing_gm52i -v
"""

import ast
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import surface
from tests import _gate_listing as gate

ROOT = Path(__file__).resolve().parent.parent

C = "mcp_server/coverage.json"
T = "mcp_server/tools.py"
S = "mcp_server/server.py"
N = "mcp_server/tools_snapshot.json"
SURFACE_FILE = "mcp_server/surface.py"

LISTING_KIND = "tool listing"
SNAPSHOT_KIND = "tool snapshot"
OWN_TOOL = "server_info"            # the tool of the listing that is no pipeline tool

# Recipe texts. Each stands exactly once in its file (the recipe asserts it).
MAX_ITEMS = '"minItems": 3, "maxItems": 3}'                                    # T
ADDITIONAL = '"additionalProperties": False,'                                  # T
MATERIALS_ITEM = '    "list_materials": (\n'                                   # T
ORDER_END = '"rename_project",\n              "edit_run", "untag", "start_convergence_study", "render_picture", "start_determinism_check")'   # T
PROJECTS_ITEM = '    "list_projects": (\n'                                     # T
GEOMETRY_ITEM = '    "list_geometry": (\n'                                     # T
PROJECTS_KEY = '"list_projects": ('                                            # T
ORDER_START = 'TOOL_ORDER = ("list_projects",'                                 # T
ORDER_TWO = 'TOOL_ORDER = ("list_projects", "list_geometry",'                  # T
EVERY = "List every project"                                                   # T
OTHER = "List other project"
ANSWER = "The answer is one object"                                            # T
REPLY = "The reply is one object"
PIECE = '"List every project of the workspace '                                # T
MODULE_HEAD = '"""The tools of the MCP door'                         # T
ORDER_COMMENT = "# The fixed order of the tools in a listing"                  # T
IDENTITY = "Report server identity and transport."                             # S
SERVER_NAME_LINE = 'SERVER_NAME = "fea-pipeline"\n'                            # S
TRANSPORT = '"transport": "stdio",'                                            # S
DECORATOR = "@mcp.tool()"                                                      # S
RETURN = "    return mcp\n"                                                    # S
SECOND = ('    @mcp.tool()\n    def {name}() -> dict:\n        """A second tool."""\n        return {{}}\n\n'
          "    return mcp\n")

THINGS = {"name": "list_things", "description": "List things.",
          "inputSchema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}}
GHOST = {"name": "ghost", "description": "x", "inputSchema": {}}

HOW_TO_MEND = (
    "The tool listing of the tree and mcp_server/tools_snapshot.json differ. When the listing was changed on "
    "purpose, read what changed, then bring the snapshot up to date by hand from the lines below (a listed "
    "value, a listed description and a listed tool object stand whole in their line), and bring up to date the "
    "hand copies of the tool list in the tests too (the head of mcp_server/surface.py names files that hold "
    "them, among them tests/test_mcp_tools_gm22b.py).")

_KEPT = {}      # the unchanged copy and what was taken from it; filled on first use, never at import
_HEAD = []      # the listing of the tree through the real door; filled on first use


def _unchanged() -> dict:
    """The unchanged copy, its real listing, the tools of that listing that its table does not
    give, and the sha256 of its mcp_server/server.py. Taken once; nothing is kept when a door
    raised."""
    if not _KEPT:
        holder = tempfile.TemporaryDirectory()
        unittest.addModuleCleanup(holder.cleanup)
        root = gate.build_copy(ROOT, holder.name)
        real = gate.listing(root)
        table = {tool["name"] for tool in gate.table_tools(root)}
        server_tools = [tool for tool in real if tool["name"] not in table]
        _KEPT.update(root=root, listing=real, server_tools=server_tools, sha256=gate.sha256_of_server(root))
    return _KEPT


def _head() -> list:
    """The listing of the tree itself through the real door, taken once."""
    if not _HEAD:
        _HEAD.append(gate.listing(ROOT))
    return _HEAD[0]


def canon(value) -> str:
    """A JSON text that is equal for two values exactly when they are equal as parsed JSON,
    type-strict, in any key order (`false` is not `0`, `3` is not `3.0`)."""
    return json.dumps(value, sort_keys=True)


def whole(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def value(tool: str, path: str, held: str, listed: str) -> str:
    """The problem of a key or a value; `held` and `listed` are JSON texts or the word absent."""
    return f"'{tool}': '{path}': the snapshot holds {held}, the listing holds {listed}"


def parted(tool: str, index: int, held: str, listed: str) -> str:
    """The problem of a description; `held` and `listed` are the two texts."""
    return (f"'{tool}': 'description': the texts part at index {index}: the snapshot holds {whole(held)}, "
            f"the listing holds {whole(listed)}")


def order(held: list, listed: list) -> str:
    return f"order: the snapshot holds {whole(held)}, the listing holds {whole(listed)}"


def listed_only(tool: str) -> str:
    return f"'{tool}': listed and not in the snapshot: "


def snapshot_only(tool: str) -> str:
    return f"'{tool}': in the snapshot and not listed"


class Rows(unittest.TestCase):
    """The helpers of the rows. No test of its own."""

    maxDiff = None

    # ---------------------------------------------------------------- the one helper
    def reach(self, function, *arguments):
        """Every row but a U row calls a door, read_snapshot and check_listing through here: an
        exception is a failed assertion that carries its text."""
        try:
            return function(*arguments)
        except Exception as error:      # noqa: BLE001 - on purpose: any error is a red row
            self.fail(f"{type(error).__name__}: {error}")

    def unchanged(self) -> dict:
        return self.reach(_unchanged)

    def real(self, root) -> list:
        return self.reach(gate.listing, root)

    def table(self, root) -> list:
        kept = self.unchanged()
        return self.reach(gate.table_listing, root, kept["server_tools"], kept["sha256"])

    def kept(self, root) -> list:
        """A deep copy of the real listing of the unchanged copy, for a copy that differs from it
        in N alone (asserted first)."""
        kept = self.unchanged()
        files = surface.pipeline_files(kept["root"])
        self.assertEqual(surface.pipeline_files(root), files)
        for name in files + [C]:
            self.assertEqual(self.data(root, name), self.data(kept["root"], name), name)
        return copy.deepcopy(kept["listing"])

    def snapshot(self, root) -> list:
        return self.reach(gate.read_snapshot, root)

    def problems(self, listing, root) -> list:
        return self.reach(surface.check_listing, listing, self.snapshot(root))

    # ---------------------------------------------------------------- copies and recipes
    def copy(self) -> str:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        return gate.build_copy(ROOT, holder.name)

    def place(self, root, name: str) -> str:
        return os.path.join(os.fspath(root), *name.split("/"))

    def data(self, root, name: str) -> bytes:
        with open(self.place(root, name), "rb") as handle:
            return handle.read()

    def text(self, root, name: str) -> str:
        return self.data(root, name).decode("utf-8")

    def write(self, root, name: str, text: str) -> None:
        with open(self.place(root, name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)

    def replace(self, root, name: str, old: str, new: str) -> None:
        """A recipe on a source file: `old` stands exactly once and becomes `new`; the changed
        text is parsed, so a recipe that leaves no Python source fails here."""
        text = self.text(root, name)
        self.assertEqual(text.count(old), 1, f"{name}: {old!r}")
        changed = text.replace(old, new)
        ast.parse(changed)
        self.write(root, name, changed)

    def on_c(self, root, change) -> None:
        """A recipe on C: `change` gets `runner.commands` of the parsed document."""
        document = json.loads(self.text(root, C))
        change(document["runner"]["commands"])
        self.write(root, C, json.dumps(document, indent=2) + "\n")

    def on_n(self, root, change, **form) -> None:
        """A recipe on N: `change` gets the array `tools` of the parsed document."""
        document = json.loads(self.text(root, N))
        change(document["tools"])
        self.write(root, N, json.dumps(document, **(form or {"indent": 1})) + "\n")

    def item(self, tools: list, name: str) -> dict:
        found = [tool for tool in tools if tool["name"] == name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def names(self, root) -> list:
        return [tool["name"] for tool in self.snapshot(root)]

    def pipeline_tools(self, root) -> list:
        """`each pipeline tool`: the tools of N but server_info; at least one."""
        tools = [tool for tool in self.snapshot(root) if tool["name"] != OWN_TOOL]
        self.assertTrue(tools)
        self.assertEqual(len(tools), len(self.snapshot(root)) - 1)
        return tools

    # ---------------------------------------------------------------- assertions
    def red(self, listing, root, expected: list) -> None:
        """The number of problems, then each problem whole."""
        problems = self.problems(listing, root)
        self.assertEqual(len(problems), len(expected), problems)
        for problem, text in zip(problems, expected):
            self.assertEqual(problem, text)

    def one_sided(self, problem: str, tool: str, expected: dict) -> None:
        """A tool that is listed and not in N: the beginning, then the WHOLE listed object."""
        start = listed_only(tool)
        self.assertEqual(problem[:len(start)], start)
        try:
            held = json.loads(problem[len(start):])
        except ValueError as error:
            self.fail(f"the text behind the beginning is not the whole object ({error}): {problem!r}")
        self.assertEqual(canon(held), canon(expected))

    def green(self, listing, root, message=None) -> None:
        self.assertEqual(self.problems(listing, root), [], message)

    def error(self, caught, kind: str, *words) -> str:
        """A U row: the kind, the place given (never the default `cli.py`), the row's words."""
        error = caught.exception
        text = str(error)
        self.assertIs(type(error), surface.SurfaceError)
        self.assertEqual(error.kind, kind)
        self.assertEqual(text[:len(kind) + 19], f"surface reader: [{kind}] ")
        self.assertNotIn("cli.py", text)
        for word in words:
            self.assertIn(word, text)
        return text

    # ---------------------------------------------------------------- recipes used by two rows
    def things(self, root) -> None:
        """D5: a tool added, the table without a fault."""
        def change(commands):
            entry = copy.deepcopy(commands["materials"])
            entry["tool"] = "list_things"
            commands["things"] = entry
        self.on_c(root, change)
        self.replace(root, T, MATERIALS_ITEM, '    "list_things": "List things.",\n' + MATERIALS_ITEM)
        self.replace(root, T, ORDER_END, '"rename_project",\n              "edit_run", "untag", "start_convergence_study", "render_picture", "start_determinism_check", "list_things")')

    def optional_run(self, root) -> None:
        """D3: required made optional."""
        def change(commands):
            self.assertIs(commands["presolve-check"]["parameters"]["run"]["required"], True)
            commands["presolve-check"]["parameters"]["run"]["required"] = False
        self.on_c(root, change)

    def second_tool(self, root, name: str) -> None:
        """D11 and U3: a second tool by the decorator, above the line `return mcp`."""
        self.replace(root, S, RETURN, SECOND.format(name=name))


class TheTree(Rows):
    """E3, E3b, E4, and where N stands."""

    def test_e3(self):
        """The real door on the tree the test stands in: 0 problems against the N of the tree."""
        listing = self.reach(_head)
        self.assertTrue(listing)
        problems = self.problems(listing, ROOT)
        self.assertEqual(problems, [], HOW_TO_MEND + "\n" + "\n".join(problems))

    def test_e3b(self):
        """The ONE tie of the two doors (limit A9): on the unchanged copy the real listing equals
        the table listing, type-strict, and the table gives the tools behind the server's own."""
        kept = self.unchanged()
        table = self.table(kept["root"])
        self.assertEqual(canon(kept["listing"]), canon(table))
        self.assertEqual([tool["name"] for tool in kept["listing"]], [tool["name"] for tool in table])
        self.assertEqual(self.data(kept["root"], S), self.data(ROOT, S))
        own = len(kept["server_tools"])
        self.assertLess(own, len(table))
        self.assertEqual(canon(table[:own]), canon(kept["server_tools"]))
        self.assertEqual(canon(table[own:]), canon(self.reach(gate.table_tools, kept["root"])))
        self.green(table, kept["root"])

    def test_e4(self):
        """On a copy with N taken out the real door lists what it lists for the tree."""
        root = self.copy()
        os.remove(self.place(root, N))
        self.assertFalse(os.path.exists(self.place(root, N)))
        listing = self.real(root)
        self.assertTrue(listing)
        self.assertEqual(canon(listing), canon(self.reach(_head)))
        self.assertEqual([tool["name"] for tool in listing], [tool["name"] for tool in self.reach(_head)])

    def test_place(self):
        """The path of N stands ONCE in code: a plain assignment of surface.py; no other file that
        pipeline_files gives holds the file name, so no module the server imports opens N."""
        self.assertEqual(surface.TOOLS_SNAPSHOT, N)
        self.assertTrue(os.path.isfile(self.place(ROOT, N)))
        word = N.rsplit("/", 1)[1].rsplit(".", 1)[0]
        for name in surface.pipeline_files(ROOT):
            if name != SURFACE_FILE:
                self.assertNotIn(word.encode("ascii"), self.data(ROOT, name), name)
        tree = ast.parse(self.text(ROOT, SURFACE_FILE))
        bound = [node for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Constant) and node.value.value == N]
        self.assertEqual([[target.id for target in node.targets] for node in bound], [["TOOLS_SNAPSHOT"]])
        texts = [node.value for node in ast.walk(tree)
                 if isinstance(node, ast.Constant) and isinstance(node.value, str) and word in node.value]
        docstrings = [ast.get_docstring(node, clean=False) for node in ast.walk(tree)
                      if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))]
        self.assertEqual([text for text in texts if text not in docstrings], [N])

    def test_kinds(self):
        """The two kinds stand in a tuple of their own; KINDS, SECTIONS and SURFACE_PARTS keep
        their items; the docstring of SurfaceError names the tuple and the two functions."""
        self.assertEqual(surface.LISTING_KINDS, (LISTING_KIND, SNAPSHOT_KIND))
        self.assertEqual(len(surface.KINDS), 11)
        for kind in surface.LISTING_KINDS:
            self.assertNotIn(kind, surface.KINDS + surface.OPTION_KINDS + surface.TABLE_KINDS + surface.STATUS_KINDS)
        self.assertEqual(len(surface.SECTIONS), 5)
        self.assertEqual(len(surface.SURFACE_PARTS), 5)
        self.assertEqual(gate.KIND, LISTING_KIND)
        for name in ("LISTING_KINDS", "read_snapshot", "check_listing", "tests/_gate_listing.py"):
            self.assertIn(name, surface.SurfaceError.__doc__)


class CodeChanged(Rows):
    """D1 to D14: the code of the copy changed, its N left as it is."""

    def test_d1(self):
        """A parameter added."""
        root = self.copy()
        self.on_c(root, lambda commands: commands["status"]["parameters"].update(
            verbose={"type": "flag", "required": False}))
        self.red(self.table(root), root,
                 [value("project_status", "inputSchema.properties.verbose", "absent", '{"type": "boolean"}')])

    def test_d1b(self):
        """A parameter taken out."""
        root = self.copy()

        def change(commands):
            entry = commands["tag"]
            del entry["parameters"]["list_edges"]
            items = [item for item in entry["argv"] if type(item) is dict and item.get("flag") == "list_edges"]
            self.assertEqual(len(items), 1)
            entry["argv"].remove(items[0])
        self.on_c(root, change)
        self.red(self.table(root), root,
                 [value("list_geometry", "inputSchema.properties.list_edges", '{"type": "boolean"}', "absent")])

    def test_d2(self):
        """A type changed."""
        root = self.copy()

        def change(commands):
            self.assertEqual(commands["tag"]["parameters"]["list_edges"]["type"], "flag")
            commands["tag"]["parameters"]["list_edges"]["type"] = "positive_int"
        self.on_c(root, change)
        self.red(self.table(root), root,
                 [value("list_geometry", "inputSchema.properties.list_edges.type", '"boolean"', '"integer"')])

    def test_d3(self):
        """Required made optional."""
        root = self.copy()
        self.optional_run(root)
        self.red(self.table(root), root,
                 [value("presolve_check", "inputSchema.required", '["project", "run"]', '["project"]')])

    def test_d3b(self):
        """Optional made required."""
        root = self.copy()

        def change(commands):
            self.assertIs(commands["summary"]["parameters"]["run"]["required"], False)
            commands["summary"]["parameters"]["run"]["required"] = True
        self.on_c(root, change)
        self.red(self.table(root), root,
                 [value("run_summary", "inputSchema.required", '["project"]', '["project", "run"]')])

    def test_d4(self):
        """The other keys of a schema: an enum, a number, additionalProperties."""
        with self.subTest(case="enum"):
            root = self.copy()
            self.on_c(root, lambda commands: commands["tagging.resolve"]["parameters"]["dim"]["choices"].append(
                "vertex"))
            self.red(self.table(root), root,
                     [value("find_entity", "inputSchema.properties.dim.enum", '["face", "edge"]',
                            '["face", "edge", "vertex"]')])
        with self.subTest(case="maxItems"):
            root = self.copy()
            self.replace(root, T, MAX_ITEMS, '"minItems": 3, "maxItems": 4}')
            self.red(self.table(root), root,
                     [value("reaction", "inputSchema.properties.about.maxItems", "3", "4")])
        with self.subTest(case="additionalProperties"):
            root = self.copy()
            self.replace(root, T, ADDITIONAL, '"additionalProperties": True,')
            self.red(self.table(root), root,
                     [value(tool["name"], "inputSchema.additionalProperties", "false", "true")
                      for tool in self.pipeline_tools(root)])

    def test_d5(self):
        """A tool added, the table without a fault: the message holds the WHOLE object."""
        root = self.copy()
        self.things(root)
        problems = self.problems(self.table(root), root)
        self.assertEqual(len(problems), 1, problems)
        self.one_sided(problems[0], "list_things", THINGS)

    def test_d6(self):
        """A tool taken out."""
        root = self.copy()

        def change(commands):
            self.assertEqual(commands["list"]["tool"], "list_projects")
            commands["list"]["tool"] = None
        self.on_c(root, change)
        text = self.text(root, T)
        self.assertEqual((text.count(PROJECTS_ITEM), text.count(GEOMETRY_ITEM)), (1, 1))
        start, end = text.index(PROJECTS_ITEM), text.index(GEOMETRY_ITEM)
        self.assertEqual(text[start:end].count("\n"), 5)
        changed = text[:start] + text[end:]
        ast.parse(changed)
        self.write(root, T, changed)
        self.red(self.table(root), root, [snapshot_only("list_projects")])

    def test_d7(self):
        """A tool renamed: two problems, none of order."""
        root = self.copy()
        self.on_c(root, lambda commands: commands["list"].update(tool="all_projects"))
        self.replace(root, T, PROJECTS_KEY, '"all_projects": (')
        self.replace(root, T, ORDER_START, 'TOOL_ORDER = ("all_projects",')
        expected = dict(self.item(self.snapshot(root), "list_projects"), name="all_projects")
        problems = self.problems(self.table(root), root)
        self.assertEqual(len(problems), 2, problems)
        self.one_sided(problems[0], "all_projects", expected)
        self.assertEqual(problems[1], snapshot_only("list_projects"))

    def test_d8(self):
        """One word of one description, the same length: the index of the first character."""
        root = self.copy()
        self.replace(root, T, EVERY, OTHER)
        held = self.item(self.snapshot(root), "list_projects")["description"]
        self.assertEqual(held.count(EVERY), 1)
        self.red(self.table(root), root, [parted("list_projects", 5, held, held.replace(EVERY, OTHER))])

    def test_d9(self):
        """One word of the shared closing text: one problem for each pipeline tool, each at the
        index at which the closing text begins in that tool's description of N, plus 5."""
        root = self.copy()
        self.replace(root, T, ANSWER, REPLY)
        expected = []
        for tool in self.pipeline_tools(root):
            held = tool["description"]
            self.assertEqual(held.count(" " + ANSWER), 1, tool["name"])
            expected.append(parted(tool["name"], held.index(" " + ANSWER) + 5, held, held.replace(ANSWER, REPLY)))
        self.red(self.table(root), root, expected)

    def test_d10(self):
        """The description of server_info (the real door)."""
        root = self.copy()
        self.replace(root, S, IDENTITY, "Report server name and transport.")
        held = self.item(self.snapshot(root), OWN_TOOL)["description"]
        self.assertEqual(held.count(IDENTITY), 1)
        self.red(self.real(root), root,
                 [parted(OWN_TOOL, 14, held, held.replace(IDENTITY, "Report server name and transport."))])

    def test_d11(self):
        """A second tool by the decorator (the real door): listed second, with its whole object;
        no problem of order."""
        root = self.copy()
        self.second_tool(root, "second_tool")
        listing = self.real(root)
        problems = self.problems(listing, root)
        self.assertEqual(len(problems), 1, problems)
        self.assertEqual([tool["name"] for tool in listing[:2]], [OWN_TOOL, "second_tool"])
        self.assertEqual(sorted(listing[1]), ["description", "inputSchema", "name"])
        self.assertEqual(listing[1]["description"], "A second tool.")
        self.one_sided(problems[0], "second_tool", listing[1])

    def test_d12(self):
        """A key beyond the three (the real door)."""
        root = self.copy()
        self.replace(root, S, DECORATOR, '@mcp.tool(title="Server info")')
        self.red(self.real(root), root, [value(OWN_TOOL, "title", "absent", '"Server info"')])

    def test_d13(self):
        """The order of the tools: the ONE problem of order, with both lists."""
        root = self.copy()
        self.replace(root, T, ORDER_TWO, 'TOOL_ORDER = ("list_geometry", "list_projects",')
        held = self.names(root)
        one, other = held.index("list_projects"), held.index("list_geometry")
        listed = list(held)
        listed[one], listed[other] = listed[other], listed[one]
        self.assertNotEqual(listed, held)
        self.red(self.table(root), root, [order(held, listed)])

    def test_d14(self):
        """The order of an array."""
        root = self.copy()

        def change(commands):
            parameters = commands["presolve-check"]["parameters"]
            self.assertEqual(len(parameters), 2)
            commands["presolve-check"]["parameters"] = dict(reversed(list(parameters.items())))
        self.on_c(root, change)
        self.red(self.table(root), root,
                 [value("presolve_check", "inputSchema.required", '["project", "run"]', '["run", "project"]')])


class SnapshotChanged(Rows):
    """O1 to O7 and the empty snapshot: the N of the copy changed, the code as it is."""

    def changed(self, change) -> tuple:
        root = self.copy()
        self.on_n(root, change)
        return self.kept(root), root

    def about(self, tools: list) -> dict:
        return self.item(tools, "reaction")["inputSchema"]["properties"]["about"]

    def test_o1(self):
        """An item taken out: listed and not in N, with its whole object."""
        taken = []
        listing, root = self.changed(lambda tools: taken.append(tools.pop(tools.index(
            self.item(tools, "list_materials")))))
        problems = self.problems(listing, root)
        self.assertEqual(len(problems), 1, problems)
        self.one_sided(problems[0], "list_materials", taken[0])

    def test_o2(self):
        """A number of a schema."""
        def change(tools):
            self.assertIs(self.about(tools)["minItems"], 3)
            self.about(tools)["minItems"] = 2
        listing, root = self.changed(change)
        self.red(listing, root, [value("reaction", "inputSchema.properties.about.minItems", "2", "3")])

    def test_o3(self):
        """An item that no server lists, added last."""
        listing, root = self.changed(lambda tools: tools.append(copy.deepcopy(GHOST)))
        self.red(listing, root, [snapshot_only("ghost")])

    def test_o4(self):
        """A key the wire lacks: `command`; a key written as null."""
        with self.subTest(case="command"):
            listing, root = self.changed(lambda tools: self.item(tools, "list_projects").update(command="list"))
            self.red(listing, root, [value("list_projects", "command", '"list"', "absent")])
        with self.subTest(case="null"):
            listing, root = self.changed(lambda tools: self.item(tools, OWN_TOOL).update(title=None))
            self.red(listing, root, [value(OWN_TOOL, "title", "null", "absent")])

    def test_o5(self):
        """The last character of a description taken out: the index is the length of N's text."""
        full = []

        def change(tools):
            tool = self.item(tools, "list_materials")
            full.append(tool["description"])
            tool["description"] = tool["description"][:-1]
        listing, root = self.changed(change)
        self.red(listing, root, [parted("list_materials", len(full[0]) - 1, full[0][:-1], full[0])])

    def test_o6(self):
        """The type of a value: false is not 0, 3 is not 3.0."""
        with self.subTest(case="false"):
            def change(tools):
                schema = self.item(tools, "list_projects")["inputSchema"]
                self.assertIs(schema["additionalProperties"], False)
                schema["additionalProperties"] = 0
            listing, root = self.changed(change)
            self.red(listing, root, [value("list_projects", "inputSchema.additionalProperties", "0", "false")])
        with self.subTest(case="whole number"):
            def change(tools):
                self.assertIs(self.about(tools)["maxItems"], 3)
                self.about(tools)["maxItems"] = 3.0
            listing, root = self.changed(change)
            self.assertIs(type(self.about(self.snapshot(root))["maxItems"]), float)
            self.red(listing, root, [value("reaction", "inputSchema.properties.about.maxItems", "3.0", "3")])

    def test_o7(self):
        """The array `tools` reversed: the ONE problem of order."""
        listing, root = self.changed(lambda tools: tools.reverse())
        listed = [tool["name"] for tool in listing]
        self.assertNotEqual(listed, listed[::-1])
        self.red(listing, root, [order(listed[::-1], listed)])

    def test_empty(self):
        """`{"tools": []}` is of the form: red by one problem for each listed tool, no error."""
        listing, root = self.changed(lambda tools: tools.clear())
        self.assertEqual(self.snapshot(root), [])
        problems = self.problems(listing, root)
        self.assertTrue(listing)
        self.assertEqual(len(problems), len(listing), problems)
        for problem, tool in zip(problems, listing):
            self.one_sided(problem, tool["name"], tool)


class CannotBeTaken(Rows):
    """U1 to U3: the listing cannot be taken. The distinct error, never a shorter listing."""

    def test_u1(self):
        """A tool slot that names a tool with no description (the table door)."""
        root = self.copy()
        self.on_c(root, lambda commands: commands["list"].update(tool="all_projects"))
        kept = self.unchanged()
        with self.assertRaises(surface.SurfaceError) as caught:
            gate.table_listing(root, kept["server_tools"], kept["sha256"])
        self.error(caught, LISTING_KIND, "'all_projects'", "ToolTableError: ", os.fspath(root))

    def test_u2(self):
        """C taken out (the table door): the text names the file. A line that is no Python at the
        end of S (the real door): the text names server.py."""
        with self.subTest(case="no coverage file"):
            root = self.copy()
            os.remove(self.place(root, C))
            kept = self.unchanged()
            with self.assertRaises(surface.SurfaceError) as caught:
                gate.table_listing(root, kept["server_tools"], kept["sha256"])
            self.error(caught, LISTING_KIND, "CoverageError: ", os.path.realpath(self.place(root, C)))
        with self.subTest(case="def ("):
            root = self.copy()
            self.write(root, S, self.text(root, S) + "def (\n")
            with self.assertRaises(surface.SurfaceError) as caught:
                gate.listing(root)
            self.error(caught, LISTING_KIND, "SyntaxError: ", "(server.py, line ")

    def test_u3(self):
        """A FastMCP tool with the name of a pipeline tool (the real door): the server starts and
        the listing fails."""
        root = self.copy()
        self.second_tool(root, "list_projects")
        with self.assertRaises(surface.SurfaceError) as caught:
            gate.listing(root)
        self.error(caught, LISTING_KIND, "'list_projects'", "ToolTableError: ")


class CannotBeUsed(Rows):
    """U4 to U6: the snapshot cannot be used. The distinct error, never an empty snapshot."""

    def refused(self, root, *words) -> str:
        self.kept(root)                 # the copy differs from the unchanged copy in N alone
        with self.assertRaises(surface.SurfaceError) as caught:
            gate.read_snapshot(root)
        return self.error(caught, SNAPSHOT_KIND, self.place(root, N), *words)

    def test_u4(self):
        """N taken out: the text names its path."""
        root = self.copy()
        os.remove(self.place(root, N))
        self.refused(root, "cannot be opened")

    def test_u5(self):
        """N cut to the first half of its bytes; N empty: not JSON."""
        for case in ("half", "empty"):
            with self.subTest(case=case):
                root = self.copy()
                data = self.data(root, N)
                with open(self.place(root, N), "wb") as handle:
                    handle.write(data[:len(data) // 2] if case == "half" else b"")
                self.refused(root, "is not JSON")

    def test_u6(self):
        """Not of the fixed form, each alone."""
        def keyed(document):
            document["tools"] = {tool["name"]: tool for tool in document["tools"]}

        def twice(document):
            other = [tool for tool in document["tools"] if tool["name"] != "reaction"][0]
            self.assertEqual(len([tool for tool in document["tools"] if tool["name"] == "reaction"]), 1)
            other["name"] = "reaction"

        cases = (
            ("the bare array", lambda document: document["tools"], "ONE object with the ONE key `tools`"),
            ("keyed by name", keyed, "`tools` is a dict and no array of tool objects"),
            ("a second key", lambda document: document.update(note="x"), "ONE object with the ONE key `tools`"),
            ("an item that is a text", lambda document: document["tools"].append("x"), "is a str and no object"),
            ("an item with no name", lambda document: document["tools"][0].pop("name"),
             "item 0 of `tools` has no `name` that is a non-empty text"),
            ("a name on two items", twice, "the name 'reaction' stands on two items of `tools`"),
        )
        for case, change, words in cases:
            with self.subTest(case=case):
                root = self.copy()
                document = json.loads(self.text(root, N))
                result = change(document)
                self.write(root, N, json.dumps(document if case != "the bare array" else result, indent=1))
                self.refused(root, "is not of the fixed form", words)
        with self.subTest(case="a key written twice"):
            root = self.copy()
            lines = self.text(root, N).split("\n")
            first = [index for index, line in enumerate(lines) if line.strip().startswith('"name": ')][0]
            self.write(root, N, "\n".join(lines[:first + 1] + lines[first:]))
            self.assertEqual(self.names(self.unchanged()["root"]), [tool["name"] for tool in json.loads(
                self.text(root, N))["tools"]])       # a plain parse does not see the second key
            self.refused(root, "is not of the fixed form", "the key 'name' is written twice in one object")

    def test_u6_constants(self):
        """NaN, Infinity and -Infinity are faults of the form, and so is a number that a parse
        reads as not finite (`1e999`)."""
        for word, number in (("NaN", float("nan")), ("Infinity", float("inf")), ("-Infinity", float("-inf"))):
            with self.subTest(word=word):
                root = self.copy()
                self.on_n(root, lambda tools: tools[0].update(x=number))
                self.assertIn(f'"x": {word}', self.text(root, N))
                self.refused(root, "is not of the fixed form", f"`{word}`")
        with self.subTest(word="1e999"):
            root = self.copy()
            self.on_n(root, lambda tools: tools[0].update(x=12345678))
            text = self.text(root, N)
            self.assertEqual(text.count('"x": 12345678'), 1)
            self.write(root, N, text.replace('"x": 12345678', '"x": 1e999'))
            self.assertEqual(json.loads(self.text(root, N))["tools"][0]["x"], float("inf"))     # a plain parse
            self.refused(root, "is not of the fixed form",
                         "item 0 of `tools`.x is the number inf, which is not finite and so no JSON value")

    def test_arrays_handed_in(self):
        """check_listing makes the same form checks of both arrays: the listing is the kind
        "tool listing" at `the listing`, the snapshot the kind "tool snapshot" at `the snapshot`."""
        good = [{"name": "a", "inputSchema": {}}]
        cases = (
            ({"a": {}}, "is a dict and no array of tool objects"),
            (None, "is a NoneType and no array of tool objects"),
            (["a"], "item 0 of {place} is a str and no object"),
            ([{"description": "x"}], "item 0 of {place} has no `name` that is a non-empty text"),
            ([{"name": ""}], "item 0 of {place} has no `name` that is a non-empty text"),
            ([{"name": 3}], "item 0 of {place} has no `name` that is a non-empty text"),
            ([{"name": "a"}, {"name": "b"}, {"name": "a"}], "the name 'a' stands on two items of {place}"),
            ([{"name": "a", "inputSchema": {"required": ("x",)}}], "is a tuple, which is no JSON value"),
            ([{"name": "a", "x": float("nan")}],
             "item 0 of {place}.x is the number nan, which is not finite and so no JSON value"),
            ([{"name": "a", "x": [float("inf")]}],
             "item 0 of {place}.x[0] is the number inf, which is not finite and so no JSON value"),
            ([{"name": "a", "x": {"y": float("-inf")}}],
             "item 0 of {place}.x.y is the number -inf, which is not finite and so no JSON value"),
        )
        for bad, words in cases:
            for kind, place, arguments in ((LISTING_KIND, "the listing", (bad, good)),
                                           (SNAPSHOT_KIND, "the snapshot", (good, bad))):
                with self.subTest(bad=bad, kind=kind):
                    with self.assertRaises(surface.SurfaceError) as caught:
                        try:
                            surface.check_listing(*arguments)
                        except surface.SurfaceError:
                            raise
                        except Exception as error:      # noqa: BLE001 - another error is a red test, not an error of it
                            self.fail(f"{type(error).__name__}: {error}")
                    text = self.error(caught, kind, words.format(place=place))
                    self.assertEqual(text[:len(kind) + 21 + len(place)], f"surface reader: [{kind}] {place}: ")
        self.assertEqual(surface.check_listing(copy.deepcopy(good), copy.deepcopy(good)), [])


class TheText(Rows):
    """The JSON text of a value in a problem text."""

    def check(self, listing, snapshot) -> list:
        return self.reach(surface.check_listing, listing, snapshot)

    def test_json_text(self):
        """check_listing writes the JSON text of a value with a writer of surface.py, which does
        not import `json`. In every form of problem that holds a value, the text of the value is,
        character for character, what json.dumps(value, ensure_ascii=False) gives (`whole`)."""
        parts = {
            "an object with two keys": {"b": 1, 'a"\\\n\xe9': [None]},
            "an empty object": {},
            "an array of two items": [1, "x"],
            "an empty array": [],
            "a text with a double quote": 'a"b',
            "a text with a backslash": "a\\b",
            "a text with U+0000 to U+001F": "".join(chr(code) for code in range(0x20)),
            "a text with U+007F": "a\x7fb",
            "a text with characters above U+007F": "\x80\xe9\u2028\ud7ff\uffff",
            "a text with U+0020 to U+00FF": "".join(chr(code) for code in range(0x20, 0x100)),
            "a text with characters above U+FFFF": "\U00010000\U0001f600\U0010ffff",
            "an empty text": "",
            "a whole number below 0": -7,
            "a whole number of 23 digits": 12345678901234567890123,
            "a number with a fraction": 2.5,
            "a number below 0 with a fraction": -0.1,
            "a number with a long fraction": 0.1 + 0.2,
            "a number that repr writes with an exponent": 1e+22,
            "a number that repr writes with an exponent below 0": 1.5e-07,
            "a whole number written as a float": 3.0,
            "true": True,
            "false": False,
            "null": None,
        }
        self.assertIn("e+", repr(parts["a number that repr writes with an exponent"]))
        self.assertIn("e-", repr(parts["a number that repr writes with an exponent below 0"]))
        self.assertGreater(len(repr(parts["a number with a long fraction"])), 10)
        # each part alone, as a value that the listing holds and the snapshot lacks
        for word, part in parts.items():
            with self.subTest(part=word):
                self.assertEqual(self.check([{"name": "t", "x": copy.deepcopy(part)}], [{"name": "t"}]),
                                 [value("t", "x", "absent", whole(part))])
        # the whole value in a tool that is listed and not in the snapshot
        tool = {"name": "t", "x": parts}
        self.assertEqual(self.check([copy.deepcopy(tool)], []), [listed_only("t") + whole(tool)])
        # the whole value on both sides of ONE key: an array of it in the snapshot, itself in the listing
        self.assertEqual(self.check([copy.deepcopy(tool)], [{"name": "t", "x": [copy.deepcopy(parts)]}]),
                         [value("t", "x", whole([parts]), whole(parts))])
        # every text of the value in two descriptions, and as two names in the problem of order
        text = "".join(part for part in parts.values() if type(part) is str)
        self.assertGreater(len(text), 0x100)
        self.assertEqual(self.check([{"name": "t", "description": text + "x"}], [{"name": "t", "description": text}]),
                         [parted("t", len(text), text, text + "x")])
        names = [text, "t"]
        self.assertEqual(self.check([{"name": name} for name in names], [{"name": name} for name in reversed(names)]),
                         [order(names[::-1], names)])


class StaysGreen(Rows):
    """G1 to G6: 0 problems, no error."""

    def test_g1(self):
        """A docstring word and a comment of T."""
        for old, new in ((MODULE_HEAD, '"""The TOOLS of the MCP door'),
                         (ORDER_COMMENT, "# The fixed order of the tools in one listing")):
            with self.subTest(old=old):
                root = self.copy()
                self.replace(root, T, old, new)
                self.green(self.table(root), root)

    def test_g2(self):
        """The same joined text: one piece of a description cut in two pieces on two lines."""
        root = self.copy()
        self.replace(root, T, PIECE, PIECE + '"\n        "')
        self.green(self.table(root), root)

    def test_g3(self):
        """The ids of runner.commands in reverse order."""
        root = self.copy()
        document = json.loads(self.text(root, C))
        commands = document["runner"]["commands"]
        document["runner"]["commands"] = dict(reversed(list(commands.items())))
        self.assertNotEqual(list(document["runner"]["commands"]), list(commands))
        self.write(root, C, json.dumps(document, indent=2) + "\n")
        self.green(self.table(root), root)

    def test_g4(self):
        """A new file under tests/ (nothing of this gate reads tests/: the row cannot fail for a
        rule of this file)."""
        root = self.copy()
        os.makedirs(self.place(root, "tests"), exist_ok=True)
        self.write(root, "tests/test_new_thing.py", 'TOOL = "list_things"\n')
        self.green(self.table(root), root)

    def test_g5(self):
        """N written again: an indent of 4 and sorted keys; then on ONE line with no blank."""
        for form in ({"indent": 4, "sort_keys": True}, {"separators": (",", ":")}):
            with self.subTest(form=form):
                root = self.copy()
                before = self.data(root, N)
                self.on_n(root, lambda tools: None, **form)
                self.assertNotEqual(self.data(root, N), before)
                self.green(self.table(root), root)

    def test_g6(self):
        """A literal changed on BOTH sides: D8, D3 and D5 with the same change in N."""
        with self.subTest(case="D8"):
            root = self.copy()
            self.replace(root, T, EVERY, OTHER)

            def change(tools):
                tool = self.item(tools, "list_projects")
                self.assertEqual(tool["description"].count(EVERY), 1)
                tool["description"] = tool["description"].replace(EVERY, OTHER)
            self.on_n(root, change)
            self.green(self.table(root), root)
        with self.subTest(case="D3"):
            root = self.copy()
            self.optional_run(root)
            self.on_n(root, lambda tools: self.item(tools, "presolve_check")["inputSchema"].update(
                required=["project"]))
            self.green(self.table(root), root)
        with self.subTest(case="D5"):
            root = self.copy()
            self.things(root)
            self.on_n(root, lambda tools: tools.append(copy.deepcopy(THINGS)))
            self.green(self.table(root), root)


class GreenByLimit(Rows):
    """L1 to L3: green by an ACCEPTED limit of the head of surface.py; each row is the pin of its
    limit and says so in its message."""

    def test_l1(self):
        """The server name (the real door)."""
        root = self.copy()
        self.replace(root, S, SERVER_NAME_LINE, 'SERVER_NAME = "fea-pipeline-2"\n')
        self.green(self.real(root), root, "green by the limit A5 of the head of surface.py (nothing of the answer "
                                          "to `initialize` is held): this row is the pin of that limit")

    def test_l2(self):
        """The runner's own type of a parameter."""
        root = self.copy()

        def change(commands):
            self.assertEqual(commands["reaction"]["parameters"]["tag"]["type"], "tag_name")
            commands["reaction"]["parameters"]["tag"]["type"] = "run"
        self.on_c(root, change)
        self.green(self.table(root), root, "green by the limit A6 of the head of surface.py (the runner's own "
                                           "type of a parameter is not shown): this row is the pin of that limit")

    def test_l3(self):
        """What a tool answers behind an unchanged listing: the argv of a command (the table
        door); the body of server_info (the real door)."""
        message = ("green by the limit A1 of the head of surface.py (a tool that answers differently behind an "
                   "unchanged listing is not seen): this row is the pin of that limit")
        with self.subTest(case="argv"):
            root = self.copy()

            def change(commands):
                self.assertNotEqual(commands["list"]["argv"], ["list"])
                commands["list"]["argv"] = ["list"]
            self.on_c(root, change)
            self.green(self.table(root), root, message)
        with self.subTest(case="transport"):
            root = self.copy()
            self.replace(root, S, TRANSPORT, '"transport": "pipe",')
            self.green(self.real(root), root, message)


class Doors(Rows):
    """The guards of the two doors: each can fail."""

    def linked(self) -> str:
        """A root whose mcp_server folder is a link to the unchanged copy's: a child started in
        it loads its modules from outside the root."""
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        # WINDOWS-UNTESTED [W-074]: os.symlink of a folder needs a privilege or developer mode on Windows; without it this set-up raises OSError and the two rows that use it are errors | RISK: LOW | VERIFY: on Windows test_loaded_from_outside passes, or is reported as an error of the set-up and not as a green row
        os.symlink(self.place(self.unchanged()["root"], "mcp_server"), os.path.join(holder.name, "mcp_server"),
                   target_is_directory=True)
        return holder.name

    def test_loaded_from_outside(self):
        """Both doors raise when the child loaded a module from outside the root."""
        kept = self.unchanged()
        root = self.linked()
        self.assertEqual(gate.sha256_of_server(root), kept["sha256"])
        for door, arguments in ((gate.table_listing, (root, kept["server_tools"], kept["sha256"])),
                                (gate.listing, (root,))):
            with self.subTest(door=door.__name__):
                with self.assertRaises(surface.SurfaceError) as caught:
                    door(*arguments)
                self.error(caught, LISTING_KIND, "the child loaded mcp_server.", "which is outside the root", root)

    def test_other_server(self):
        """The table door is refused on a copy whose server.py has other bytes; no child starts."""
        root = self.copy()
        self.replace(root, S, SERVER_NAME_LINE, 'SERVER_NAME = "fea-pipeline-2"\n')
        kept = self.unchanged()
        before = dict(gate.CHILDREN)
        with self.assertRaises(surface.SurfaceError) as caught:
            gate.table_listing(root, kept["server_tools"], kept["sha256"])
        self.error(caught, LISTING_KIND, "the table door is not allowed on this tree", "mcp_server/server.py",
                   kept["sha256"])
        self.assertEqual(gate.CHILDREN, before)

    def test_no_tree(self):
        """A root that is no folder: both doors raise."""
        with tempfile.TemporaryDirectory() as folder:
            root = os.path.join(folder, "absent")
            for door, arguments in ((gate.listing, (root,)), (gate.table_listing, (root, [], "0" * 64))):
                with self.subTest(door=door.__name__):
                    with self.assertRaises(surface.SurfaceError) as caught:
                        door(*arguments)
                    self.error(caught, LISTING_KIND, root)

    def test_printed(self):
        """A child that prints anything beside the ONE object: the error, not the listing."""
        root = self.copy()
        self.write(root, T, self.text(root, T) + 'print("a line of the tree")\n')
        kept = self.unchanged()
        with self.assertRaises(surface.SurfaceError) as caught:
            gate.table_listing(root, kept["server_tools"], kept["sha256"])
        self.error(caught, LISTING_KIND, "printed something other than ONE JSON object")

    def test_limit(self):
        """A child that runs past the limit is ended: the error (the limit set to 1 s here)."""
        root = self.copy()
        self.write(root, T, self.text(root, T) + "import time\ntime.sleep(30)\n")
        kept = self.unchanged()
        with mock.patch.object(gate, "LIMIT", 1.0):
            with self.assertRaises(surface.SurfaceError) as caught:
                gate.table_listing(root, kept["server_tools"], kept["sha256"])
        self.error(caught, LISTING_KIND, "ran past its limit of 1.0 s")

    def test_server_tools_handed_out(self):
        """The table door hands out a deep copy of `server_tools`; the kept listing of the O rows
        is a deep copy too."""
        kept = self.unchanged()
        before = canon(kept["listing"])
        table = self.table(kept["root"])
        table[0]["name"] = "changed"
        table[0]["inputSchema"]["x"] = 1
        listing = self.kept(self.copy())
        listing[0]["name"] = "changed"
        listing.pop()
        self.assertEqual(canon(kept["listing"]), before)
        self.assertEqual(canon(kept["server_tools"]), canon(json.loads(before)[:len(kept["server_tools"])]))


if __name__ == "__main__":
    unittest.main()
