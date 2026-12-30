"""Guard of OPERATOR_MANUAL_FOR_AI.md: sections 2 and 4 are copies of facts of the code, kept true here,
and every code object a table of the manual names as its `source` exists.

Standard library only, NO child process and NO import of pipeline code: every code fact is read
with `ast` from the files that stand beside this test (ROOT = the folder above tests/), so a copy
of the tree tests its own cli.py and its own manual.

Checks
  (a) the nine `## ` headings stand once each, in order, and there is no other `## ` heading; each
      of sections 1, 3, 4, 5, 6, 7, 8, 9 opens with ONE line `Complete for: ... Not complete: ... .`
  (b) the SET of first command words of section 2 == the words cli.main dispatches, both ways.
      cli.py has no single table of command words, so the code side is read from the dispatch
      source: every string that the name `command` is compared with (==, in, not in) inside the
      function `main` of cli.py; the spellings -h and --help count as the word `help`.
  (c) every synopsis of section 2 (the row `help` is exempt: the code prints no line for it) is
      EQUAL to the synopsis of one entry of cli.USAGE, and every entry of USAGE but the bare `fea`
      has exactly one row. Synopsis of an entry = its first line from `fea` up to the first run of
      two or more spaces, joined by one space with each following line that starts with `[` and is
      indented less than the description column. Both sides: runs of white space collapsed, a
      table-escaped pipe read as a pipe.
  (d) for the commands with a code table the dict {status word: exit code} of section 4 == the table.
  (e) every backticked dotted code name resolves to an existing module or object when it stands
      in a cell of a column named `source`, in EVERY table of the file (all sections); in the
      running text (lines that are no table row) when it stands after the marker `source:`, from
      the first marker to the end of its paragraph; and, as before, in a `--json` or `more` cell
      of the tables of section 2. Every `source` cell names at least one. Nothing is set aside:
      a file name or a JSON field written as a backticked dotted name in a `source` cell is red.
      It says that the object EXISTS, never that it is the right one. Not seen by (e): a name
      without backticks or without a dot, a name of the running text that no marker precedes,
      and a table whose header has no column named exactly `source` (outside sections 2 and 4).
  (f) the file holds no path of the agent system, no home path, no leaf id and no run id.
"""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANUAL = ROOT / "OPERATOR_MANUAL_FOR_AI.md"

HEADINGS = [
    "## 1. Task index", "## 2. Command reference", "## 3. Config schemas", "## 4. Exit codes",
    "## 5. Refusals", "## 6. Limits", "## 7. Recovery", "## 8. Needs a human", "## 9. Feature entries",
]
COMPLETE_FOR = ("## 1.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.", "## 9.")
COMPLETE_LINE = re.compile(r"^Complete for: .+\. Not complete: .+\.$")
DOORS_HEADING = "### 2b. Module doors"
HELP_SPELLINGS = {"help", "-h", "--help"}
NO_STATUS_WORD = ("no status word", "-")
# command cell of section 4 -> (file, name) of the code table of its status words
CODE_TABLES = {
    "run": ("core/run_json.py", "EXIT_CODES"),
    "mesh": ("core/mesh_json.py", "EXIT_CODES"),
    "tag --list": ("core/tagging_json.py", "PICK_EXIT_CODES"),
    "status": ("cli.py", "STATUS_EXIT_CODES"),
    "materials": ("cli.py", "MATERIALS_EXIT_CODES"),
    "presolve-check": ("tools/presolve_check.py", "EXIT_CODES"),
    "python -m tagging.resolve": ("core/tagging_json.py", "RESOLVE_EXIT_CODES"),
}
DOTTED = re.compile(r"`([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)`")
SOURCE_MARKER = "source:"
FORBIDDEN = ("AGENTS" + "/", "DESIGNER" + "/", "." + "claude", "/" + "Users" + "/")
FORBIDDEN_PATTERNS = (
    re.compile(r"\bG[A-Z0-9-]*\.\d+\.\d+\.[a-z]\b"),      # a leaf id
    re.compile(r"\bdesigner-\d{8}"), re.compile(r"\br-\d{8}"),   # a run id
)


# ----------------------------------------------------------------------------- the code side
def _tree(relative: str) -> ast.Module:
    return ast.parse((ROOT / relative).read_text(encoding="utf-8"))


def usage_text() -> str:
    for node in _tree("cli.py").body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "USAGE" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("cli.py has no top-level USAGE text")


def dispatched_words() -> set:
    main = next((n for n in _tree("cli.py").body
                 if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None:
        raise AssertionError("cli.py has no function main")
    words = set()
    for node in ast.walk(main):
        if not (isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                and node.left.id == "command"):
            continue
        for comparator in node.comparators:
            items = comparator.elts if isinstance(comparator, (ast.Tuple, ast.List, ast.Set)) \
                else [comparator]
            for item in items:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    words.add(item.value)
    return {"help" if word in HELP_SPELLINGS else word for word in words}


def _norm(text: str) -> str:
    return " ".join(text.replace("`", "").replace("\\|", "|").split())


def usage_entries(usage: str) -> list:
    lines = usage.splitlines()
    for at, line in enumerate(lines):
        if line.startswith("Anything after"):     # the examples below it are no entries
            lines = lines[:at]
            break
    entries, column, i = [], None, 0
    while i < len(lines):
        line = lines[i]
        if not re.match(r"^  fea\b", line):
            i += 1
            continue
        parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
        synopsis = parts[0]
        if column is None and len(parts) == 2:
            column = line.index(parts[1])
        i += 1
        while i < len(lines):
            follower = lines[i]
            indent = len(follower) - len(follower.lstrip())
            if follower.strip().startswith("[") and column is not None and indent < column:
                synopsis += " " + follower.strip()
                i += 1
            else:
                break
        entries.append(_norm(synopsis))
    return entries


def code_table(relative: str, name: str) -> dict:
    constants, found = {}, None
    for node in _tree(relative).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            continue
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            constants[node.targets[0].id] = node.value.value
        if node.targets[0].id == name:
            found = node.value
    if not isinstance(found, ast.Dict):
        raise AssertionError(f"{relative} has no dict {name}")
    table = {}
    for key, value in zip(found.keys, found.values):
        word = constants[key.id] if isinstance(key, ast.Name) else ast.literal_eval(key)
        table[word] = ast.literal_eval(value)
    return table


def _top_names(tree: ast.AST) -> dict:
    names = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = node
    return names


_PARSED: dict = {}     # module file -> its parsed tree (each file is parsed once per test process)


def resolves(dotted: str) -> bool:
    """True when the dotted name is a module file of this tree, or an object defined in one."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        base = ROOT.joinpath(*parts[:cut])
        module = base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py"
        if not module.is_file():
            continue
        scope = _PARSED.get(module)
        if scope is None:
            scope = _PARSED[module] = ast.parse(module.read_text(encoding="utf-8"))
        for attribute in parts[cut:]:
            scope = _top_names(scope).get(attribute)
            if scope is None:
                return False
        return True
    return False


# ----------------------------------------------------------------------------- the manual side
def manual_text() -> str:
    return MANUAL.read_text(encoding="utf-8")


def sections(text: str) -> dict:
    """heading line -> the lines below it, up to the next `## ` heading."""
    found, current = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line.strip()
            found.setdefault(current, [])
        elif current is not None:
            found[current].append(line)
    return found


def _cells(line: str) -> list:
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def tables(lines: list) -> list:
    """Every table in the lines: a list of rows, each a dict column name -> cell."""
    found, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and \
                all(re.fullmatch(r":?-+:?", c) for c in _cells(lines[i + 1])):
            header = _cells(lines[i])
            rows, i = [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = _cells(lines[i])
                if len(cells) != len(header):
                    raise AssertionError(f"a table row has {len(cells)} cells, the header "
                                         f"{len(header)}: {lines[i][:80]}")
                rows.append(dict(zip(header, cells)))
                i += 1
            found.append(rows)
        else:
            i += 1
    return found


def command_rows() -> list:
    lines = sections(manual_text())[HEADINGS[1]]
    upto = lines.index(DOORS_HEADING) if DOORS_HEADING in lines else len(lines)
    found = tables(lines[:upto])
    if len(found) != 1:
        raise AssertionError(f"section 2 holds {len(found)} tables before 2b, expected 1")
    return found[0]


def door_rows() -> list:
    lines = sections(manual_text())[HEADINGS[1]]
    if DOORS_HEADING not in lines:
        return []
    found = tables(lines[lines.index(DOORS_HEADING):])
    return found[0] if found else []


def exit_rows() -> list:
    return [row for table in tables(sections(manual_text())[HEADINGS[3]]) for row in table]


def source_cells(text: str) -> list:
    """(place, cell) for every cell of a column named `source`, in every table of the text."""
    found = []
    for heading, lines in sections(text).items():
        for rows in tables(lines):
            for row in rows:
                if "source" in row:
                    found.append((f"{heading}, row {next(iter(row.values()))}", row["source"]))
    return found


def prose_source_names(text: str) -> list:
    """(place, name) for every dotted name of the running text that follows the marker `source:`.

    Running text = the lines that are no table row; a paragraph ends at a blank line or a table
    row. Taken: the names from the first marker of a paragraph to the end of that paragraph."""
    found, paragraph, first = [], [], 0
    for number, line in enumerate(text.splitlines() + [""], 1):
        if line.strip() and not line.startswith("|"):
            if not paragraph:
                first = number
            paragraph.append(line)
            continue
        after = " ".join(paragraph).partition(SOURCE_MARKER)[2]
        found.extend((f"running text from line {first}", name) for name in DOTTED.findall(after))
        paragraph = []
    return found


def source_names(text: str) -> list:
    """(place, name) for every dotted name the text gives as a source: check (e) resolves each."""
    found = [(place, name) for place, cell in source_cells(text) for name in DOTTED.findall(cell)]
    return found + prose_source_names(text)


class OperatorManualGuard(unittest.TestCase):

    def test_a_headings_once_in_order_and_complete_for_lines(self):
        self.assertTrue(MANUAL.is_file(), f"{MANUAL} does not exist")
        text = manual_text()
        headings = [line.strip() for line in text.splitlines() if line.startswith("## ")]
        self.assertEqual(headings, HEADINGS)
        for heading, lines in sections(text).items():
            if not heading.startswith(COMPLETE_FOR):
                continue
            body = [line for line in lines if line.strip()]
            self.assertTrue(body, f"{heading} is empty")
            self.assertRegex(body[0], COMPLETE_LINE, f"{heading} does not open with its line")
            later = [line for line in body[1:] if line.startswith("Complete for:")]
            self.assertEqual(later, [], f"{heading} holds more than one such line")

    def test_b_command_words_equal_the_dispatch_of_cli(self):
        code = dispatched_words()
        self.assertIn("run", code)
        self.assertIn("help", code)
        manual = {_norm(row["command"]).split()[0] for row in command_rows()}
        self.assertEqual(sorted(manual - code), [], "manual rows the code does not dispatch")
        self.assertEqual(sorted(code - manual), [], "dispatched words with no manual row")

    def test_c_every_synopsis_is_a_whole_usage_entry(self):
        entries = usage_entries(usage_text())
        self.assertIn("fea", entries)
        entries.remove("fea")                       # the bare menu is no row (section 8)
        self.assertGreater(len(entries), 5)
        rows = command_rows()
        help_rows = [row for row in rows if _norm(row["command"]) == "help"]
        self.assertEqual(len(help_rows), 1, "exactly one row `help`")
        written = []
        for row in rows:
            if _norm(row["command"]) == "help":
                continue
            synopsis = _norm(row["synopsis"])
            self.assertIn(synopsis, entries, f"row {row['command']}: not a USAGE entry")
            self.assertEqual(synopsis.split()[1], _norm(row["command"]).split()[0],
                             f"row {row['command']}: the synopsis is another command's")
            written.append(synopsis)
        self.assertEqual(sorted(written), sorted(entries))

    def test_d_exit_codes_equal_the_code_tables(self):
        doors = {_norm(row["door"]) for row in door_rows()}
        rows = exit_rows()
        for command, (relative, name) in CODE_TABLES.items():
            if command.startswith("python -m") and command not in doors:
                continue                             # the table of a door is due only with its row
            manual = {}
            for row in rows:
                word = _norm(row["status word"])
                if _norm(row["command"]) != command or word in NO_STATUS_WORD:
                    continue
                self.assertNotIn(word, manual, f"{command}: status word {word} twice")
                manual[word] = int(row["exit code"])
            self.assertEqual(manual, code_table(relative, name), f"{command} against {name}")

    def test_e_named_code_objects_exist(self):
        self.assertTrue(resolves("cli.main"))
        self.assertFalse(resolves("cli.no_such_object_g312a"))
        groups = [command_rows(), door_rows(), exit_rows()]
        self.assertTrue(all(groups), "a table of the manual is empty")
        for rows in groups:
            for row in rows:
                label = next(iter(row.values()))
                self.assertIn("source", row, f"{label}: the table has no column `source`")
                for column in ("--json", "more"):
                    for name in DOTTED.findall(row.get(column, "")):
                        self.assertTrue(resolves(name), f"{label}: {column} names {name}, "
                                                        f"which does not exist in the code")
        text = manual_text()
        for place, cell in source_cells(text):
            self.assertTrue(DOTTED.findall(cell), f"{place}: source names no object")
        for place, name in source_names(text):
            self.assertTrue(resolves(name), f"{place}: source names {name}, "
                                            f"which does not exist in the code")

    def test_f_no_agent_path_leaf_id_or_run_id(self):
        text = manual_text()
        for word in FORBIDDEN:
            self.assertNotIn(word, text)
        for pattern in FORBIDDEN_PATTERNS:
            self.assertIsNone(pattern.search(text), f"the manual holds {pattern.pattern}")


if __name__ == "__main__":
    unittest.main()
