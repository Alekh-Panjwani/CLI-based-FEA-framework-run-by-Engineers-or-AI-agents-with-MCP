"""GM.21.2.a: the tool table of the manual's entry "The MCP server: tools for an AI client" against
the snapshot and against the server's own tool listing.

The MANUAL NAMES are the first cell of each row of the ONE table of that entry whose header row
begins `| tool | what it does |` (fea_pipeline/OPERATOR_MANUAL_FOR_AI.md). The SNAPSHOT NAMES are the
names of the array `tools` of mcp_server/tools_snapshot.json, read with read_snapshot of
tests/_gate_listing.py. The LISTING NAMES are the names of the server's own listing, taken with
listing(root) of tests/_gate_listing.py: ONE child process that builds the server object and takes
list_tools(); no server is served, no stream is opened, no tool is called, nothing is meshed or
solved.

The three are compared AS SETS, and a name written twice on one side is a problem of its own. The
order is not compared (the manual is in workflow order). This file holds no count of tools and no
list of the tool names: a row names a tool only inside its recipe.

The entry is the lines below its heading line, up to the next heading of the same or a higher
level. A missing heading, a missing table and a table of zero rows are each a TableFault with
its own message, and the test that meets one fails with that message: never a pass.

MUST FAIL: the rows of class MustFail work on a COPY of the manual text written into the test's
own temporary folder; the tracked manual is not written, and each row asserts that its bytes are
unchanged.

Imports no pipeline module: the standard library and tests._gate_listing (which imports
mcp_server.surface; the server and the SDK are loaded in the child only).

Run with:
    python -m unittest tests.test_manual_tool_table_gm212a -v
"""

import os
import re
import tempfile
import unittest
from pathlib import Path

from tests import _gate_listing as gate

ROOT = Path(__file__).resolve().parent.parent
MANUAL = ROOT / "OPERATOR_MANUAL_FOR_AI.md"

TITLE = "The MCP server: tools for an AI client"     # the heading of the entry, without its `#` marks
HEADER_START = "| tool | what it does |"            # how the header row of the table begins

MANUAL_SIDE = "the manual table"
SNAPSHOT_SIDE = "the snapshot"
LISTING_SIDE = "the listing"

MISSING_HEADING = f"missing heading: no heading line of the manual reads `{TITLE}`"
MISSING_TABLE = f"missing table: the entry `{TITLE}` holds no line that begins `{HEADER_START}`"
ZERO_ROWS = f"zero rows: the table of the entry `{TITLE}` whose header row begins `{HEADER_START}` has no row"

HOW_TO_MEND = (
    f"The tool names of the table of the manual entry \"{TITLE}\" (OPERATOR_MANUAL_FOR_AI.md, the first cell of "
    "each row), the names of mcp_server/tools_snapshot.json and the names of the server's own tool listing "
    "differ. Bring the table of the manual, the snapshot and the server to the same tools (the entry's "
    "paragraph \"Keeping the door in step\").")

_HEADING = re.compile(r"(#{1,6}) +(.*?)\s*")
_SEPARATOR = re.compile(r":?-+:?")

_LISTING = []       # the names of the listing of the tree; filled on first use, never at import


class TableFault(Exception):
    """The tool table of the entry cannot be read; the text says why."""


def cells(line: str) -> list:
    """The cells of one table line, stripped; a `\\|` stands inside a cell."""
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def entry_lines(text: str) -> list:
    """The lines of the entry TITLE: below its heading line, up to the next heading of the same or
    a higher level. Raises TableFault when no heading line, or more than one, reads TITLE."""
    lines = text.split("\n")
    found = []
    for index, line in enumerate(lines):
        match = _HEADING.fullmatch(line)
        if match and match.group(2) == TITLE:
            found.append((index, len(match.group(1))))
    if not found:
        raise TableFault(MISSING_HEADING)
    if len(found) > 1:
        raise TableFault(f"the heading `{TITLE}` stands on {len(found)} lines of the manual "
                         f"(lines {', '.join(str(index + 1) for index, _ in found)}); it must stand once")
    start, level = found[0]
    end = len(lines)
    for index in range(start + 1, len(lines)):
        match = _HEADING.fullmatch(lines[index])
        if match and len(match.group(1)) <= level:
            end = index
            break
    return lines[start + 1:end]


def table_names(text: str) -> list:
    """The first cell of each row of the ONE table of the entry TITLE whose header row begins
    HEADER_START, in the order of the text. Raises TableFault for a missing heading, a missing
    table, a second such table, a header row with no separator row below it, a row whose number of
    cells is not the header's, a row whose first cell is empty, and a table of zero rows."""
    lines = entry_lines(text)
    headers = [index for index, line in enumerate(lines) if line.startswith(HEADER_START)]
    if not headers:
        raise TableFault(MISSING_TABLE)
    if len(headers) > 1:
        raise TableFault(f"the entry `{TITLE}` holds {len(headers)} lines that begin `{HEADER_START}`; "
                         f"it must hold one")
    at = headers[0]
    header = cells(lines[at])
    separator = cells(lines[at + 1]) if at + 1 < len(lines) else []
    if len(separator) != len(header) or not all(_SEPARATOR.fullmatch(cell) for cell in separator):
        raise TableFault(f"the header row `{lines[at][:80]}` of the entry `{TITLE}` is not followed by its "
                         f"separator row")
    names = []
    for line in lines[at + 2:]:
        if not line.startswith("|"):
            break
        row = cells(line)
        if len(row) != len(header):
            raise TableFault(f"a row of the tool table has {len(row)} cells, its header {len(header)}: "
                             f"{line[:80]}")
        if not row[0]:
            raise TableFault(f"a row of the tool table has an empty first cell: {line[:80]}")
        names.append(row[0])
    if not names:
        raise TableFault(ZERO_ROWS)
    return names


def read_table(path) -> list:
    """table_names of the text of the file `path`, read as UTF-8."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return table_names(handle.read())


def compare(manual: list, snapshot: list, listing: list) -> list:
    """The problems of the three lists of names, as sets and with no name twice: first each name
    written twice on one side, then each name that does not stand on all three sides, each in
    the order of the names."""
    problems = []
    sides = ((MANUAL_SIDE, manual), (SNAPSHOT_SIDE, snapshot), (LISTING_SIDE, listing))
    for side, names in sides:
        for name in sorted({name for name in names if names.count(name) > 1}):
            problems.append(f"'{name}': written {names.count(name)} times in {side}")
    for name in sorted(set(manual) | set(snapshot) | set(listing)):
        present = [side for side, names in sides if name in names]
        absent = [side for side, names in sides if name not in names]
        if absent:
            problems.append(f"'{name}': in {' and '.join(present)}, not in {' or '.join(absent)}")
    return problems


def snapshot_names() -> list:
    return [tool["name"] for tool in gate.read_snapshot(ROOT)]


def listing_names() -> list:
    """The names of the listing of the tree through the real door, taken once."""
    if not _LISTING:
        _LISTING.append([tool["name"] for tool in gate.listing(ROOT)])
    return list(_LISTING[0])


class Table(unittest.TestCase):
    """The helpers. No test of its own."""

    maxDiff = None

    def reach(self, function, *arguments):
        """An exception of a reader or a door is a failed assertion that carries its text."""
        try:
            return function(*arguments)
        except Exception as error:      # noqa: BLE001 - on purpose: any error is a red test
            self.fail(f"{type(error).__name__}: {error}")

    def sides(self) -> tuple:
        snapshot = self.reach(snapshot_names)
        listing = self.reach(listing_names)
        self.assertTrue(snapshot, "the snapshot holds no tool")
        self.assertTrue(listing, "the listing holds no tool")
        return snapshot, listing

    def assert_same(self, manual: list, snapshot: list, listing: list) -> None:
        problems = compare(manual, snapshot, listing)
        self.assertEqual(problems, [], HOW_TO_MEND + "\n" + "\n".join(problems))


class TheManual(Table):
    """The tracked manual against the snapshot and the listing of the tree."""

    def test_table_equals_snapshot_and_listing(self):
        """The tool names of the table equal, as sets and with no name twice, the names of the
        snapshot and the names of the server's own listing."""
        manual = self.reach(read_table, MANUAL)
        snapshot, listing = self.sides()
        self.assert_same(manual, snapshot, listing)


class MustFail(Table):
    """The cases that must fail, each on a COPY of the manual text in a temporary folder."""

    def setUp(self):
        with open(MANUAL, "rb") as handle:
            self.before = handle.read()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.copy = os.path.join(holder.name, "OPERATOR_MANUAL_FOR_AI.md")
        self.lines = self.before.decode("utf-8").split("\n")

    def tearDown(self):
        with open(MANUAL, "rb") as handle:
            self.assertEqual(handle.read(), self.before, "the tracked manual was changed by a must-fail row")

    # ---------------------------------------------------------------- recipes on self.lines
    def header_at(self) -> int:
        found = [index for index, line in enumerate(self.lines) if line.startswith(HEADER_START)]
        self.assertEqual(len(found), 1, HEADER_START)
        return found[0]

    def rows(self) -> range:
        """The indices of the rows of the table in self.lines (at least one)."""
        start = self.header_at() + 2
        end = start
        while end < len(self.lines) and self.lines[end].startswith("|"):
            end += 1
        self.assertGreater(end, start)
        return range(start, end)

    def row_at(self, name: str) -> int:
        found = [index for index in self.rows() if cells(self.lines[index])[0] == name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    def write_copy(self) -> str:
        text = "\n".join(self.lines)
        self.assertNotEqual(text.encode("utf-8"), self.before, "the recipe changed nothing")
        with open(self.copy, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        self.assertNotEqual(os.path.realpath(self.copy), os.path.realpath(MANUAL))
        return self.copy

    def fault(self, path) -> str:
        """The read of the copy fails as a test fails, never passes; the text of the failure."""
        with self.assertRaises(AssertionError) as caught:
            self.reach(read_table, path)
        return str(caught.exception)

    # ---------------------------------------------------------------- the rows
    def test_rows_changed(self):
        """`untag` removed, an invented `purge_workspace` added, `reaction` written twice: the
        compare fails and its message names each of the three."""
        reaction = self.row_at("reaction")
        self.lines.insert(reaction + 1, self.lines[reaction])
        self.lines.insert(reaction + 2, "| purge_workspace | removes every project of the workspace | "
                                        "`fea purge --json` | yes | none | none |")
        del self.lines[self.row_at("untag")]
        manual = self.reach(read_table, self.write_copy())
        snapshot, listing = self.sides()
        self.assertEqual(compare(manual, snapshot, listing), [
            f"'reaction': written 2 times in {MANUAL_SIDE}",
            f"'purge_workspace': in {MANUAL_SIDE}, not in {SNAPSHOT_SIDE} or {LISTING_SIDE}",
            f"'untag': in {SNAPSHOT_SIDE} and {LISTING_SIDE}, not in {MANUAL_SIDE}",
        ])
        with self.assertRaises(AssertionError) as caught:
            self.assert_same(manual, snapshot, listing)
        text = str(caught.exception)
        for words in ("'untag': in the snapshot and the listing, not in the manual table",
                      "'purge_workspace': in the manual table, not in the snapshot or the listing",
                      "'reaction': written 2 times in the manual table"):
            self.assertIn(words, text)

    def test_heading_renamed(self):
        """The entry's heading renamed: the missing-heading message."""
        found = [index for index, line in enumerate(self.lines)
                 if _HEADING.fullmatch(line) and _HEADING.fullmatch(line).group(2) == TITLE]
        self.assertEqual(len(found), 1)
        self.lines[found[0]] = self.lines[found[0]].replace(TITLE, "The MCP server: tools for an AI program")
        text = self.fault(self.write_copy())
        self.assertIn(MISSING_HEADING, text)

    def test_table_missing(self):
        """The header row, the separator row and every row taken out: the missing-table message."""
        rows = self.rows()
        del self.lines[self.header_at():rows.stop]
        text = self.fault(self.write_copy())
        self.assertIn(MISSING_TABLE, text)

    def test_zero_rows(self):
        """Every row taken out, the header and separator rows kept: the zero-rows message."""
        rows = self.rows()
        del self.lines[rows.start:rows.stop]
        text = self.fault(self.write_copy())
        self.assertIn(ZERO_ROWS, text)


if __name__ == "__main__":
    unittest.main()
