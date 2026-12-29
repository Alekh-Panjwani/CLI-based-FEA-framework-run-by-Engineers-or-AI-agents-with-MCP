"""GM.5.2.a: the maintenance gate of the status tables, and the one entry (coverage manifest, part 1).

The reader mcp_server/surface.py gives every table of status words and exit codes that a file of
the tree binds under a name ending in `EXIT_CODES` (status_tables). The section `manifest_status`
of mcp_server/coverage.json ties each table to ONE id of `runner.commands`, or gives one reason,
and marks each id that has no table with its code site; surface.check_status compares the two.
surface.read_surface gives what the five readers of the module give for a tree in one call. This
file holds the gate on the tree (E1 to E3), the deliberate failures (F1 to F8, N1), the rules of
the section (R1 to R8), the states that would pass in silence (K1 to K6), what cannot be read (U1
to U5), the changes that must leave the gate green (G1 to G14) and the one entry (Z1 to Z3).

One test per row, named after it. A row that holds several recipes runs each as a case of its own
on a fresh copy. A COPY is a folder in the test's own temporary folder that holds every file
pipeline_files gives for the tree, byte for byte, with ONLY the recipe applied; a case on the
coverage document changes a fresh parse of it. No file of the tree is edited. A recipe that does
not find its quoted text exactly once fails by assertion, and every changed source text is parsed
before a reader is called. Nothing is read at import or in a class set-up: the tree is read on
first use inside a test. Every row but a U row reaches status_tables and check_status through
ONE helper each, which turns a SurfaceError (and any other exception) into a failed assertion
that carries the error's text; a U row calls them, and read_surface, bare inside assertRaises. A
table is compared as the dict {word: code} that ONE adapter makes from what the reader returns. A
red row asserts, for each item its row names, that a problem BEGINS with that place in single
quotes and a colon and holds the row's word or name in single quotes; a G row asserts the 7
tables, the 37 pairs and the empty problem list. The rows Z1 to Z3 share ONE child process,
started when a test first reads the tree (cwd fea_pipeline, stdin closed): it makes the one call
on the tree, then calls each reader on the tree and the entry on each copy of Z2 and Z3, and
writes what it got, or the error of a call, as JSON; the assertions are made here. The process
runs BESIDE the tests that follow its start (it reads the tree and its own copies, which no test
changes) and the first Z row that runs waits for its end; the class of the Z rows is named so
that it runs last, which changes the time of this file and no result.

The literals below (Table T, the ties, the three ids with no table, the ten ids) are written out
by hand: they are never computed from the manifest or from the reader. This file holds no code
site and no reason of the manifest and no sentence of surface.py.

Imports no pipeline module: the standard library and mcp_server.surface.

Run with:
    python -m unittest tests.test_gate_status_gm52a -v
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

from mcp_server import surface

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose): seconds a Z row waits for the end of the child process

SECTION = "manifest_status"
STATUS_KIND = "status table"

CLI = "cli.py"
RUN = "run.py"
RUN_JSON = "core/run_json.py"
MESH_JSON = "core/mesh_json.py"
TAGGING_JSON = "core/tagging_json.py"
NAMES_FILE = "core/names.py"
PRESOLVE = "tools/presolve_check.py"
PROBE = "tools/reaction_probe.py"
CHECK = "tools/check_solver_determinism.py"
MESH_CLI = "tools/mesh_cli.py"
ANALYSIS = "solving/analysis_options.py"
NEW = "tools/new_status.py"
NEW_VIEWING = "viewing/new_status.py"

T_RUN = "core/run_json.py:EXIT_CODES"
T_MESH = "core/mesh_json.py:EXIT_CODES"
T_PICK = "core/tagging_json.py:PICK_EXIT_CODES"
T_RESOLVE = "core/tagging_json.py:RESOLVE_EXIT_CODES"
T_PRESOLVE = "tools/presolve_check.py:EXIT_CODES"
T_STATUS = "cli.py:STATUS_EXIT_CODES"
T_MATERIALS = "cli.py:MATERIALS_EXIT_CODES"
T_NEW = "tools/new_status.py:FOO_EXIT_CODES"
T_NEW_PROJECT = "cli.py:NEW_EXIT_CODES"
T_SETUP = "tagging/setup_config.py:SETUP_EXIT_CODES"
T_VIEW = "core/view_json.py:EXIT_CODES"
T_STUDY = "core/study_json.py:EXIT_CODES"      # GM.20.2.b: `fea converge --json`
T_PICTURE = "core/picture_json.py:EXIT_CODES"      # GM.20.2.c1: `fea view --results --picture --json`
T_JOB_START = "core/job_json.py:START_EXIT_CODES"       # GM.4.2.b: three tables of one file
T_JOB_STATUS = "core/job_json.py:STATUS_EXIT_CODES"
T_JOB_STOP = "core/job_json.py:STOP_EXIT_CODES"
T_JOB_START_STUDY = "core/job_json.py:START_STUDY_EXIT_CODES"      # GM.20.2.b2: `fea start-study`
T_JOB_START_CHECK = "core/job_json.py:START_CHECK_EXIT_CODES"      # GM.20.2.c4: `fea start-check`
T_COPY_RUN = "cli.py:COPY_RUN_EXIT_CODES"                # GM.20.2.a: three tables of cli.py
T_RENAME_RUN = "cli.py:RENAME_RUN_EXIT_CODES"
T_RENAME_PROJECT = "cli.py:RENAME_PROJECT_EXIT_CODES"
T_EDIT_RUN = "cli.py:EDIT_RUN_EXIT_CODES"                # GM.20.2.b1: two more tables of cli.py
T_UNTAG = "cli.py:UNTAG_EXIT_CODES"
T_HEX_CHECK = "core/hex_check_json.py:EXIT_CODES"      # G6.3.2.a: `fea hex-check --json` (no tool yet)
T_ANALYSIS = "solving/analysis_options.py:ALLOWED_KEYS"

# Table T: every binding, in a walked file, of a name that ends in EXIT_CODES: 10 tables in 7
# files, 61 pairs (word, code) (58 before GM.4.2.a: the word "locked" joined three tables).
TABLE_T = {
    T_RUN: {"ok": 0, "untrusted": 2, "resource_stop": 3, "error": 1, "unknown_run": 1, "usage_error": 2,
            "unknown_project": 1, "ambiguous_run": 1, "locked": 1},
    T_MESH: {"ok": 0, "resource_stop": 3, "error": 1, "usage_error": 2, "unknown_project": 1, "unknown_run": 1,
             "ambiguous_run": 1, "locked": 1, "target_undecided": 3},
    T_PICK: {"ok": 0, "unknown_project": 1, "error": 1, "usage_error": 2},
    T_RESOLVE: {"ok": 0, "ambiguous": 1, "no_match": 1, "unknown_project": 1, "error": 1, "usage_error": 2},
    T_PRESOLVE: {"PRESOLVE_CHECKS_PASSED": 0, "PRESOLVE_CHECKS_FAILED": 1, "CONFIG_LOAD_ERROR": 3,
                 "INTERNAL_ERROR": 4},
    T_STATUS: {"ok": 0, "unknown_project": 1, "usage_error": 2, "error": 1},
    T_MATERIALS: {"ok": 0, "library_error": 1, "usage_error": 2, "error": 1},
    T_NEW_PROJECT: {"created": 0, "error": 1, "step_missing": 4, "not_a_step_file": 5, "step_is_folder": 6,
                    "name_taken": 7, "usage_error": 9, "bad_name": 10, "copy_failed": 11},
    T_SETUP: {"written": 0, "refused": 1, "resource_stop": 3, "error": 1, "usage_error": 2},
    T_VIEW: {"ok": 0, "no_results": 1, "solve_failed": 1, "unknown_project": 1, "unknown_run": 1, "error": 1,
             "usage_error": 2, "locked": 1, "not_static": 1,      # G5.1.2.d: not_static
             "load_history": 1},                                  # G8.2.2.c: load_history
    T_PICTURE: {"ok": 0, "no_results": 1, "solve_failed": 1, "unknown_field": 1, "no_picture_route": 1,
                "locked": 1, "unknown_project": 1, "unknown_run": 1, "usage_error": 2, "error": 1,
                "not_static": 1,                                    # G5.1.2.d
                "load_history": 1},                                 # G8.2.2.c
    T_STUDY: {"ok": 0, "size_failed": 2, "resource_stop": 3, "refused": 1, "error": 1, "usage_error": 2,
              "unknown_project": 1, "unknown_run": 1, "ambiguous_run": 1, "locked": 1},
    T_JOB_START: {"started": 0, "locked": 1, "busy": 1, "study_child": 1, "error": 1, "unknown_project": 1, "unknown_run": 1,
                  "usage_error": 2},
    T_JOB_START_STUDY: {"started": 0, "locked": 1, "busy": 1, "study_child": 1, "error": 1, "unknown_project": 1,
                        "unknown_run": 1, "usage_error": 2},
    T_JOB_START_CHECK: {"started": 0, "locked": 1, "busy": 1, "study_child": 1, "error": 1, "unknown_project": 1,
                        "unknown_run": 1, "usage_error": 2},
    T_JOB_STATUS: {"running": 4, "ok": 0, "untrusted": 2, "resource_stop": 3, "error": 1, "lost": 1,
                   "stopped": 1, "no_job": 1, "other_job": 1, "unknown_project": 1, "unknown_run": 1,
                   "usage_error": 2, "size_failed": 2, "refused": 1, "deterministic": 0, "not_compared": 0,
                   "non_deterministic": 2},
    T_JOB_STOP: {"stopped": 0, "not_running": 1, "no_job": 1, "other_job": 1, "error": 1,
                 "unknown_project": 1, "unknown_run": 1, "usage_error": 2},
    T_COPY_RUN: {"created": 0, "refused": 1, "error": 1, "unknown_project": 1, "usage_error": 2},
    T_RENAME_RUN: {"renamed": 0, "locked": 1, "refused": 1, "failed": 1, "unknown_project": 1, "usage_error": 2},
    T_RENAME_PROJECT: {"renamed": 0, "locked": 1, "refused": 1, "failed": 1, "unknown_project": 1,
                       "usage_error": 2},
    T_EDIT_RUN: {"edited": 0, "unchanged": 0, "has_results": 1, "locked": 1, "refused": 1, "error": 1,
                 "unknown_project": 1, "usage_error": 2},
    T_UNTAG: {"removed": 0, "listed": 0, "has_results": 1, "unknown_tag": 1, "locked": 1, "refused": 1,
              "unknown_project": 1, "usage_error": 1},
    T_HEX_CHECK: {"ok": 0, "error": 1, "usage_error": 2},                                # G6.3.2.a
}
NEW_TABLE = {"ok": 0, "foo": 7}

# Table C: the tie of each table (ONE id of runner.commands), and the three ids with no table.
TIES = {T_RUN: "run", T_MESH: "mesh", T_PICK: "tag", T_RESOLVE: "tagging.resolve",
        T_PRESOLVE: "presolve-check", T_STATUS: "status", T_MATERIALS: "materials",
        T_NEW_PROJECT: "new", T_SETUP: "setup", T_VIEW: "view",
        T_JOB_START: "start-run", T_JOB_STATUS: "run-status", T_JOB_STOP: "stop-run",
        T_COPY_RUN: "copy-run", T_RENAME_RUN: "rename-run", T_RENAME_PROJECT: "rename-project",
        T_EDIT_RUN: "edit-run", T_UNTAG: "untag",
        T_JOB_START_STUDY: "start-study",        # GM.20.2.b3: the tool start_convergence_study
        T_PICTURE: "view-picture",               # GM.20.2.c1: the tool render_picture
        T_JOB_START_CHECK: "start-check"}        # GM.20.2.c: the tool start_determinism_check
REASONED = (T_STUDY, T_HEX_CHECK)      # G6.3.2.a: `hex-check` has no tool yet (the G6.3 mcp leaf); GM.20.2.b: a table with a reason and no tie (`converge` has no tool); the table of `start-study` stood here from GM.20.2.b2 until GM.20.2.b3


def _ties_and_reasons(tables: dict) -> dict:
    """The `tables` of the section as Table C expects them: every tie, and for a table of REASONED
    the entry on file when it is {"reason": a text that is not empty}."""
    expected = {table: {"id": name} for table, name in TIES.items()}
    for table in REASONED:
        entry = tables.get(table)
        if type(entry) is dict and sorted(entry) == ["reason"] and type(entry["reason"]) is str \
                and entry["reason"].strip():
            expected[table] = entry
    return expected
NO_TABLE = ("list", "summary", "reaction")
TEN_IDS = ("list", "summary", "run", "mesh", "tag", "reaction", "presolve-check", "tagging.resolve",
           "status", "materials", "new", "setup", "view", "start-run", "run-status", "stop-run",
           "copy-run", "rename-run", "rename-project", "edit-run", "untag",
           "start-study",                                                         # GM.20.2.b3
           "view-picture",                                                        # GM.20.2.c1
           "start-check")                                                         # GM.20.2.c

PARTS = ("commands", "parser_options", "hand_options", "run_config", "status")

# The modules of the pipeline (and the two heavy libraries) the reader must never load.
PIPELINE = ("core", "cli", "run", "view", "tagging", "tools", "meshing", "solving", "postprocessing",
            "viewing", "fixtures", "gmsh", "numpy")

# Recipe texts. Each stands exactly once in its file (the recipe asserts it).
S = 'STATUS_EXIT_CODES = {"ok": 0, "unknown_project": 1, "usage_error": 2, "error": 1}'             # cli.py
M = 'MATERIALS_EXIT_CODES = {"ok": 0, "library_error": 1, "usage_error": 2, "error": 1}'            # cli.py
P = "EXIT_CODES = {PASSED: 0, FAILED: 1, CONFIG_LOAD_ERROR: 3, INTERNAL_ERROR: 4}"                  # tools/presolve_check.py
PICK = "PICK_EXIT_CODES = {OK: 0, UNKNOWN_PROJECT: 1, ERROR: 1, USAGE_ERROR: 2}"                    # core/tagging_json.py
RUN_END = "UNKNOWN_PROJECT: 1, AMBIGUOUS_RUN: 1, LOCKED: 1}"                                                   # core/run_json.py
RUN_START = "EXIT_CODES = {OK: 0, UNTRUSTED: 2,"                                                    # core/run_json.py
UNTRUSTED = 'UNTRUSTED = "untrusted"'                                                               # core/run_json.py
FOO_LINE = 'FOO_EXIT_CODES = {"ok": 0, "foo": 7}'
MAIN = "def main(argv: list[str]) -> int:"                                                          # cli.py
LIST_BRANCH = '    if command == "list":'                                                           # cli.py
SIZE_HELP = '                        help="Element size in mm (bypasses the sizing loop, not the guard).")'   # tools/mesh_cli.py
ALLOWED = ('ALLOWED_KEYS = {"nlgeom", "max_increments", "plasticity", "strain", "type", "modes", '
           '"frequency_range"}')                                                                     # solving/analysis_options.py

CHILD = """
import json, sys
from mcp_server import surface
out, roots = sys.argv[1], json.loads(sys.argv[2])
head = surface.read_surface(".")
result = {"keys": list(head), "loaded": sorted({name.split(".")[0] for name in sys.modules}), "head": head}
result["readers"] = {
    "commands": surface.command_words("."),
    "parser_options": surface.parser_options("."),
    "hand_options": {"pairs": surface.hand_options("."), "json_takers": surface.json_takers(".")},
    "run_config": {identifier: surface.key_table(".", *identifier.rsplit(":", 1))
                   for identifier in surface.RUN_CONFIG_TABLES},
    "status": surface.status_tables("."),
}
result["roots"] = {}
for name, root in roots.items():
    try:
        result["roots"][name] = {"answer": surface.read_surface(root)}
    except Exception as error:
        result["roots"][name] = {"error": type(error).__name__, "kind": getattr(error, "kind", None),
                                 "text": str(error)}
result["loaded_at_end"] = sorted({name.split(".")[0] for name in sys.modules})
with open(out, "w", encoding="utf-8") as handle:
    json.dump(result, handle)
"""

MISSING = object()      # a key taken out of an object
_HEAD = {}              # made on first use: the bytes of the files, the coverage text, the one child process and its answers


def _stop_child() -> None:
    """Module clean-up: a child process that no Z row has waited for is ended and reaped."""
    process = _HEAD.get("child", {}).get("process")
    if process is not None and process.returncode is None:
        process.kill()
        process.communicate()


def status_line(code: str) -> str:
    """The line S with the code of `usage_error` written as `code`."""
    return f'STATUS_EXIT_CODES = {{"ok": 0, "unknown_project": 1, "usage_error": {code}, "error": 1}}'


def turned(value: dict) -> dict:
    """`value` with its entries in reverse order."""
    return dict(reversed(list(value.items())))


def name_count(table) -> int:
    """The number of names of one key table: of a flat one its names, of a keyed one those of all cases."""
    return len(table) if isinstance(table, list) else sum(len(names) for names in table.values())


def shape(answer) -> dict:
    """What read_surface returned, after its way through JSON, in a form that is compared part by
    part: sets of texts and of tuples, and plain dicts."""
    hand = answer["hand_options"]
    return {
        "commands": set(answer["commands"]),
        "parser_options": {file: {tuple(item) for item in items} for file, items in answer["parser_options"].items()},
        "hand_options": {"pairs": {tuple(pair) for pair in hand["pairs"]},
                         "json_takers": {file: tuple(ways) for file, ways in hand["json_takers"].items()}},
        "run_config": {identifier: copy.deepcopy(table) for identifier, table in answer["run_config"].items()},
        "status": {identifier: dict(table) for identifier, table in answer["status"].items()},
    }


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = holder.name
        self.count = 0

    # ------------------------------------------------------------------ the tree and its copies
    def call(self, function, *arguments):
        """`function(*arguments)`; a SurfaceError, or any other exception, is a FAILED ASSERTION
        that carries the error's text."""
        try:
            return function(*arguments)
        except Exception as error:
            self.fail(f"{getattr(function, '__name__', function)} raised {type(error).__name__}: {error}")

    def files(self) -> dict:
        """{file: bytes} for every file pipeline_files gives for the tree, read once; with it a
        temporary folder of this module (for the copies that the one child process reads)."""
        if "files" not in _HEAD:
            names = self.call(surface.pipeline_files, ROOT)
            # WINDOWS-UNTESTED [W-071]: the recipes match whole lines that end with a line feed and split the text at line feeds, and the copies are written as the bytes that were read, so a tree checked out with CRLF line endings is assumed not to occur (the recipes would then fail by assertion, "does not stand exactly once") | RISK: LOW | VERIFY: a Windows run of this file passes rows F2 and G5, which find their lines in cli.py
            files = {name: ROOT.joinpath(*name.split("/")).read_bytes() for name in names}
            holder = tempfile.TemporaryDirectory()
            unittest.addModuleCleanup(holder.cleanup)
            native = {name: os.path.join(*name.split("/")) for name in files}
            folders = sorted({os.path.dirname(path) for path in native.values()})
            _HEAD.update(files=files, shared=holder.name, native=native, folders=folders)
            self.start_child()
        return _HEAD["files"]

    def text(self, file: str) -> str:
        self.assertIn(file, self.files())
        return self.files()[file].decode("utf-8")

    def copy(self, changed=None, added=None, unparsed=None, into=None) -> str:
        """A root in the test's own temporary folder (or in the folder `into`) that holds every
        file of the tree byte for byte, but: `changed` = {file: new text} and `added` =
        {new file: text}, each parsed here before a reader is called; `unparsed` = {file: text}
        written as it is (it must NOT parse)."""
        files = self.files()
        changed, added, unparsed = dict(changed or {}), dict(added or {}), dict(unparsed or {})
        for file in (*changed, *unparsed):
            self.assertIn(file, files)
        for file in added:
            self.assertNotIn(file, files)
        for file, text in (*changed.items(), *added.items()):
            try:
                ast.parse(text)
            except SyntaxError as error:
                self.fail(f"the recipe made a copy of {file} that does not parse: {error}")
        for file, text in unparsed.items():
            with self.assertRaises(SyntaxError, msg=f"the recipe left {file} parseable"):
                ast.parse(text)
        for file, text in (*changed.items(), *unparsed.items()):
            self.assertNotEqual(text.encode("utf-8"), files[file], f"the recipe changed nothing in {file}")
        self.count += 1
        root = os.path.join(self.tmp if into is None else into, f"root_{self.count}")
        native = _HEAD["native"]
        for folder in _HEAD["folders"]:
            os.makedirs(os.path.join(root, folder))
        new = {**changed, **unparsed}
        for file, data in files.items():
            if file not in new:
                with open(os.path.join(root, native[file]), "wb") as handle:
                    handle.write(data)
        for file, text in (*new.items(), *added.items()):
            path = os.path.join(root, *file.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(text.encode("utf-8"))
        return root

    # ------------------------------------------------------------------ recipes on a text
    def line_of(self, text: str, line: str) -> int:
        """The index of the ONE line of `text` that equals `line`."""
        lines = text.split("\n")
        self.assertEqual(lines.count(line), 1, f"the line does not stand exactly once: {line!r}")
        return lines.index(line)

    def swap_line(self, text: str, line: str, new=None) -> str:
        """The ONE line of `text` that equals `line` replaced by the whole lines `new`, or taken
        out when `new` is None."""
        at = self.line_of(text, line)
        lines = text.split("\n")
        return "\n".join(lines[:at] + ([] if new is None else new.split("\n")) + lines[at + 1:])

    def above(self, text: str, line: str, new: str) -> str:
        """The whole lines `new` put above the ONE line of `text` that equals `line`."""
        at = self.line_of(text, line)
        lines = text.split("\n")
        return "\n".join(lines[:at] + new.split("\n") + lines[at:])

    def below(self, text: str, line: str, new: str) -> str:
        """The whole lines `new` put below the ONE line of `text` that equals `line`."""
        at = self.line_of(text, line) + 1
        lines = text.split("\n")
        return "\n".join(lines[:at] + new.split("\n") + lines[at:])

    def swap(self, text: str, old: str, new: str) -> str:
        self.assertEqual(text.count(old), 1, f"recipe text not found exactly once: {old!r}")
        return text.replace(old, new)

    def at_end(self, text: str, line: str) -> str:
        """The whole line `line` put at the end of `text`."""
        self.assertTrue(text.endswith("\n"))
        return text + line + "\n"

    # ------------------------------------------------------------------ the reader, the check, the entry
    def tables(self, root) -> dict:
        """THE adapter: what status_tables returns as {table id: {word: code}}."""
        answer = self.call(surface.status_tables, root)
        return self.call(lambda: {identifier: dict(table) for identifier, table in dict(answer).items()})

    def document(self) -> dict:
        """A fresh parse of the coverage file of the tree: the caller may change it."""
        if "coverage" not in _HEAD:
            _HEAD["coverage"] = (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")
        return json.loads(_HEAD["coverage"])

    def problems(self, root=ROOT, document=None) -> list:
        return self.call(surface.check_status, root, self.document() if document is None else document)

    def z_roots(self) -> tuple:
        """(roots, line). `roots` = the copies of Z2 and Z3, in a folder of their own inside the
        temporary folder of this module: {name: root}, the five recipes each alone under the name
        of the part it changes, `all` with the five together, `unparsed` with the first copy of
        U5, `status_fault` with the first copy of U4 (a fault that the status part alone has).
        `line` = the line number of the option call that the second recipe adds."""
        recipes = {
            "commands": (CLI, lambda text: self.above(text, LIST_BRANCH, '    if command == "frobnicate":\n        return 0')),
            "parser_options": (MESH_CLI, lambda text: self.below(text, SIZE_HELP, '    parser.add_argument("--foo")')),
            "hand_options": (CLI, lambda text: self.above(text, MAIN, 'def _extra_words(words):\n    return "--foo" in words\n\n')),
            "run_config": (ANALYSIS, lambda text: self.swap(text, ALLOWED, ALLOWED[:-1] + ', "foo"}')),
            "status": (RUN_JSON, lambda text: self.swap(text, RUN_END, 'UNKNOWN_PROJECT: 1, AMBIGUOUS_RUN: 1, LOCKED: 1, "foo": 5}')),
        }
        self.assertEqual(tuple(recipes), PARTS)
        line = self.line_of(self.text(MESH_CLI), SIZE_HELP) + 2        # the line number of the call put below it
        shared = tempfile.mkdtemp(dir=_HEAD["shared"])
        roots, together = {}, {}
        for part, (file, recipe) in recipes.items():
            roots[part] = self.copy({file: recipe(self.text(file))}, into=shared)
            together[file] = recipe(together.get(file, self.text(file)))
        self.assertEqual(len(together), 4)
        roots["all"] = self.copy(together, into=shared)
        roots["unparsed"] = self.copy(unparsed={RUN_JSON: self.at_end(self.text(RUN_JSON), "def (")}, into=shared)
        twice = self.at_end(self.text(MESH_JSON), "EXIT_CODES = {}")
        roots["status_fault"] = self.copy({MESH_JSON: twice}, into=shared)
        return roots, line

    def start_child(self) -> None:
        """Starts the ONE child process of the rows Z1 to Z3 and does not wait for it (called
        once, when a test first reads the tree): it runs beside the tests that follow. A fault of
        the start (a recipe of z_roots that fails by assertion, a process that cannot be started)
        is kept and raised by child(), so that it is a fault of the Z rows and of no other row."""
        try:
            roots, line = self.z_roots()
            out = os.path.join(tempfile.mkdtemp(dir=_HEAD["shared"]), "child.json")
            process = subprocess.Popen([sys.executable, "-c", CHILD, out, json.dumps(roots)], cwd=ROOT,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True)
        except Exception as error:
            _HEAD["child"] = {"fault": error}
            return
        _HEAD["child"] = {"process": process, "out": out, "line": line}
        unittest.addModuleCleanup(_stop_child)        # registered after the folder's clean-up, so it runs before it

    def child(self) -> dict:
        """What the ONE child process of the rows Z1 to Z3 gave: its exit code, stdout and stderr,
        the JSON it wrote (None when it wrote none) and the line of z_roots. start_child started
        it when a test first read the tree; the first call here waits for its end, at most LIMIT
        seconds (then the process is killed and the call raises, here and in every later call)."""
        self.files()
        run = _HEAD["child"]
        if "fault" in run:
            raise run["fault"]
        if "ended" not in run:
            process = run["process"]
            try:
                stdout, stderr = process.communicate(timeout=LIMIT)
            except subprocess.TimeoutExpired as error:
                process.kill()
                process.communicate()
                run["fault"] = error
                raise
            run.update(ended=(process.returncode, stdout, stderr), answer=None)
            if os.path.isfile(run["out"]):
                with open(run["out"], encoding="utf-8") as handle:
                    run["answer"] = json.load(handle)
        self.assertEqual(run["ended"], (0, "", ""))
        self.assertIsInstance(run["answer"], dict)
        return run

    def entry_of(self, run: dict, name: str) -> dict:
        """The entry's answer for the copy `name` of z_roots, in the form of shape(); an error of
        that call is a FAILED ASSERTION that carries its text."""
        found = run["answer"]["roots"][name]
        self.assertNotIn("error", found, f"read_surface raised for the copy {name!r}: {found}")
        return self.call(shape, found["answer"])

    def assert_seven(self, root) -> None:
        """The 7 tables and the 37 pairs."""
        tables = self.tables(root)
        self.assertEqual(tables, TABLE_T)
        self.assertEqual((len(tables), sum(len(table) for table in tables.values())), (23, 171))     # (22, 168) before G6.3.2.a (core/hex_check_json.py); 166 before G8.2.2.c (load_history twice); 164 before G5.1.2.d (not_static twice)

    def assert_green(self, root=ROOT, document=None) -> None:
        """The 7 tables, the 37 pairs and no problem."""
        self.assert_seven(root)
        self.assertEqual(self.problems(root, document), [])

    def assert_problem(self, problems: list, place: str, *words) -> None:
        """At least one problem BEGINS with `place` in single quotes and a colon and holds, behind
        it, every word of `words` in single quotes."""
        start = f"'{place}': "
        hits = [text for text in problems
                if text.startswith(start) and all(f"'{word}'" in text[len(start):] for word in words)]
        self.assertTrue(hits, f"no problem that begins with {start!r} and holds {words!r} among: {problems}")

    def assert_no_problem(self, problems: list, place: str) -> None:
        start = f"'{place}': "
        self.assertEqual([text for text in problems if text.startswith(start)], [])

    def assert_error(self, root, kind: str, file: str, name=None) -> None:
        """status_tables, check_status and read_surface, each called BARE, raise the SurfaceError
        of `kind` whose message holds the kind before the file, and the NAME between backticks."""
        calls = ((surface.status_tables, (root,)), (surface.check_status, (root, self.document())),
                 (surface.read_surface, (root,)))
        for function, arguments in calls:
            with self.assertRaises(surface.SurfaceError, msg=function.__name__) as caught:
                function(*arguments)
            message = str(caught.exception)
            self.assertEqual(caught.exception.kind, kind, message)
            self.assertIn(f"[{kind}] {file}", message)
            if name is not None:
                self.assertIn(f"`{name}`", message)

    def assert_manifest(self, document) -> None:
        """check_status, called BARE, raises the SurfaceError `manifest`."""
        with self.assertRaises(surface.SurfaceError) as caught:
            surface.check_status(ROOT, document)
        self.assertEqual(caught.exception.kind, "manifest", str(caught.exception))

    def literal_holds(self, document) -> bool:
        """Whether the section holds exactly the ties of Table C and the three ids with no table
        (the literal of E2)."""
        section = document[SECTION]
        return (section["tables"] == _ties_and_reasons(section["tables"])
                and sorted(section["no_table"]) == sorted(NO_TABLE))

    def new_table_root(self) -> str:
        """The copy of F3 (a): tools/new_status.py with the one line FOO_LINE."""
        return self.copy(added={NEW: FOO_LINE + "\n"})

    def swapped_ties(self) -> dict:
        """K4: the document with the ties of `tag` and `status` exchanged."""
        document = self.document()
        tables = document[SECTION]["tables"]
        self.assertEqual((tables[T_PICK], tables[T_STATUS]), ({"id": "tag"}, {"id": "status"}))
        tables[T_PICK], tables[T_STATUS] = {"id": "status"}, {"id": "tag"}
        return document


class OnTheTree(_Rows):
    def test_literals(self):
        """The hand-written tables agree with their own counts (no reader, no manifest)."""
        self.assertEqual(len(TABLE_T), 23)     # 22 before G6.3.2.a (core/hex_check_json.py); 20 before GM.20.2.c1 (core/picture_json.py); 18 before GM.20.2.b (core/study_json.py); 19 before GM.20.2.b2 (START_STUDY_EXIT_CODES)
        self.assertEqual(len({identifier.rsplit(":", 1)[0] for identifier in TABLE_T}), 11)     # 10 before G6.3.2.a
        self.assertEqual(len({identifier.rsplit(":", 1)[1] for identifier in TABLE_T}), 16)
        self.assertEqual([len(TABLE_T[key]) for key in (T_RUN, T_MESH, T_PICK, T_RESOLVE, T_PRESOLVE, T_STATUS,
                                                        T_MATERIALS)], [9, 9, 4, 6, 4, 4, 4])
        codes = [code for table in TABLE_T.values() for code in table.values()]
        self.assertEqual(len(codes), 171)       # 168 before G6.3.2.a (hex-check: 3 pairs); 166 before G8.2.2.c (load_history: 2 pairs); 164 before G5.1.2.d (not_static: 2 pairs); 153 before GM.20.2.c4 (start-check: 8 pairs; run-status: 3); 143 before GM.20.2.c1 (the picture table: 10 pairs); 131 before GM.3.2.b1 (mesh: target_undecided); 122 before GM.20.2.b (the study table: 9 pairs);       # 106 before GM.20.2.b1 (edit-run 8, untag 8); 89 before GM.20.2.a (copy-run 5, the two renames 6 each);       # 61 before GM.4.2.b (the three job tables: 28 pairs; study_child in round 2)
        self.assertEqual([codes.count(code) for code in range(5)], [27, 103, 25, 7, 3])     # G6.3.2.a: [26, 102, 24, 7, 3] before (0, 1 and 2 once each); G8.2.2.c: 100 before (load_history: 1 twice); G5.1.2.d: 98 before (not_static: 1 twice); GM.20.2.c4; GM.20.2.c1: 153 pairs (the picture table: 1, 8, 1); [22, 84, 21, 7, 3] before. GM.20.2.b2: 143 pairs, 132 before (study: locked; run-status: size_failed, refused; start-study: 8 pairs)
        self.assertEqual(len({word for table in TABLE_T.values() for word in table}), 53)     # 52 before G8.2.2.c (load_history); 51 before G5.1.2.d (not_static); 48 before GM.20.2.c4; 46 before GM.20.2.c1 (unknown_field, no_picture_route)
        self.assertEqual(TABLE_T[T_STATUS], TABLE_T[T_PICK])
        self.assertEqual(set(TIES) | set(REASONED), set(TABLE_T))
        self.assertEqual(len(set(TIES.values())), 21)     # 20 before GM.20.2.c (start-check);19 before GM.20.2.c1 (view-picture); 18 before GM.20.2.b3 (start-study)
        self.assertEqual(sorted([*TIES.values(), *NO_TABLE]), sorted(TEN_IDS))
        self.assertEqual((len(NO_TABLE), len(TEN_IDS)), (3, 24))

    def test_e1(self):
        """Table T by literal: 9 tables in 6 files, 51 pairs, 0 more, 0 fewer, no error."""
        tables = self.tables(ROOT)
        self.assertEqual(sorted(set(tables) - set(TABLE_T)), [], "tables the reader gives and Table T does not hold")
        self.assertEqual(sorted(set(TABLE_T) - set(tables)), [], "tables of Table T the reader does not give")
        for identifier in TABLE_T:
            self.assertEqual(tables[identifier], TABLE_T[identifier], identifier)
        self.assertEqual(sum(len(table) for table in tables.values()), 171)     # 168 before G6.3.2.a; 166 before G8.2.2.c; 164 before G5.1.2.d; 153 before GM.20.2.c4; 143 before GM.20.2.c1; 122 before GM.20.2.b; 132 before GM.20.2.b2
        self.assertEqual(len({identifier.rsplit(":", 1)[0] for identifier in tables}), 11)     # 10 before G6.3.2.a; 9 before GM.20.2.c1 (core/picture_json.py); 8 before GM.20.2.b (core/study_json.py)

    def test_e2(self):
        """The gate is green and the section holds exactly the ties of Table C: 7 tables each tied
        to ONE id, 0 reasons, 3 ids with no table, each with a non-empty code site; the new key
        stands last in the file."""
        document = self.document()
        self.assertEqual(self.problems(ROOT, document), [])
        section = document[SECTION]
        self.assertEqual(sorted(section), ["no_table", "tables"])
        self.assertEqual(section["tables"], _ties_and_reasons(section["tables"]))
        self.assertEqual(set(section["tables"]), set(TABLE_T))
        self.assertEqual([table for table, entry in section["tables"].items() if "reason" in entry], list(REASONED))
        self.assertEqual(sorted(section["no_table"]), sorted(NO_TABLE))
        for name in NO_TABLE:
            site = section["no_table"][name]
            self.assertIsInstance(site, str, name)
            self.assertTrue(site.strip(), name)
        self.assertTrue(self.literal_holds(document))
        self.assertEqual(sorted(document["runner"]["commands"]), sorted(TEN_IDS))
        self.assertEqual(list(document)[-1], SECTION)
        self.assertEqual(surface.SECTIONS[4], SECTION)

    def test_e3(self):
        """For each of the 7 tied ids {word: exit_code} of its `statuses` equals its table, both
        ways: 37 pairs, 0 differences (read by this file's own code, against Table T and against
        the reader); the three other ids hold 11 words."""
        document, tables = self.document(), self.tables(ROOT)
        commands = document["runner"]["commands"]
        pairs = 0
        for table, name in TIES.items():
            held = {word: status["exit_code"] for word, status in commands[name]["statuses"].items()}
            self.assertEqual(held, TABLE_T[table], name)
            self.assertEqual(held, tables[table], name)
            for code in held.values():
                self.assertIs(type(code), int, name)
            pairs += len(held)
        self.assertEqual(pairs, 158)        # 156 before G8.2.2.c (view, view-picture: load_history); 154 before G5.1.2.d (view, view-picture: not_static); 146 before GM.20.2.c (start-check: 8 pairs);143 before GM.20.2.c4; 133 before GM.20.2.c1 (view-picture: 10 pairs); 125 before GM.20.2.b3 (start-study: 8 pairs); 122 before GM.3.2.b1 (mesh: target_undecided); 123 before GM.20.2.b2 (run-status: size_failed, refused)
        self.assertEqual(sum(len(commands[name]["statuses"]) for name in NO_TABLE), 11)
        self.assertEqual(self.problems(ROOT, document), [])

    def test_kinds(self):
        """KINDS keeps its 11 items; the kind of this leaf stands in a tuple of its own; the keys
        of the entry are a module-level name; surface.py holds no name that ends in EXIT_CODES."""
        self.assertEqual(len(surface.KINDS), 11)
        self.assertEqual(surface.STATUS_KINDS, (STATUS_KIND,))
        self.assertNotIn(STATUS_KIND, surface.KINDS)
        self.assertEqual(surface.SURFACE_PARTS, PARTS)
        tree = ast.parse(self.text("mcp_server/surface.py"))
        names = set()
        for node in ast.walk(tree):
            for field in ("id", "name", "arg", "asname", "attr"):
                value = getattr(node, field, None)
                if isinstance(value, str):
                    names.add(value)
        self.assertEqual(sorted(name for name in names if name.endswith("EXIT_CODES")), [])
        self.assertEqual([identifier for identifier in self.tables(ROOT) if identifier.startswith("mcp_server/")], [])


class Failures(_Rows):
    def test_f1(self):
        """A word added to a code table, by a text and then by a name: run, foo."""
        text = self.text(RUN_JSON)
        by_name = self.below(text, 'AMBIGUOUS_RUN = "ambiguous_run"', 'FOO = "foo"')
        cases = (self.swap(text, RUN_END, 'UNKNOWN_PROJECT: 1, AMBIGUOUS_RUN: 1, LOCKED: 1, "foo": 5}'),
                 self.swap(by_name, RUN_END, "UNKNOWN_PROJECT: 1, AMBIGUOUS_RUN: 1, LOCKED: 1, FOO: 5}"))
        for number, new in enumerate(cases):
            with self.subTest(case=number):
                root = self.copy({RUN_JSON: new})
                self.assertEqual(self.tables(root), {**TABLE_T, T_RUN: {**TABLE_T[T_RUN], "foo": 5}})
                self.assert_problem(self.problems(root), "run", "foo")

    def test_f2(self):
        """An exit code changed in a table: status, usage_error."""
        root = self.copy({CLI: self.swap_line(self.text(CLI), S, status_line("3"))})
        self.assertEqual(self.tables(root), {**TABLE_T, T_STATUS: {**TABLE_T[T_STATUS], "usage_error": 3}})
        problems = self.problems(root)
        self.assert_problem(problems, "status", "usage_error")
        self.assertEqual(len(problems), 1, problems)

    def test_f3(self):
        """A new table, three ways: the file and the NAME, as a table tied to nothing."""
        cases = (
            ({"added": {NEW: FOO_LINE + "\n"}}, T_NEW),
            ({"changed": {CLI: self.below(self.text(CLI), M, FOO_LINE)}}, "cli.py:FOO_EXIT_CODES"),
            ({"added": {NEW_VIEWING: 'EXIT_CODES = {"ok": 0, "foo": 7}\n'}}, "viewing/new_status.py:EXIT_CODES"),
        )
        for recipe, identifier in cases:
            with self.subTest(table=identifier):
                root = self.copy(**recipe)
                self.assertEqual(self.tables(root), {**TABLE_T, identifier: NEW_TABLE})
                problems = self.problems(root)
                self.assert_problem(problems, identifier)
                self.assertEqual(len(problems), 1, problems)

    def test_f4(self):
        """A status taken out of coverage.json while the table keeps it: mesh, ambiguous_run."""
        document = self.document()
        del document["runner"]["commands"]["mesh"]["statuses"]["ambiguous_run"]
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "mesh", "ambiguous_run")
        self.assertEqual(len(problems), 1, problems)

    def test_f5(self):
        """A command with no table and no mark: frobnicate."""
        document = self.document()
        commands = document["runner"]["commands"]
        commands["frobnicate"] = copy.deepcopy(commands["list"])
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "frobnicate")
        self.assertEqual(len(problems), 1, problems)

    def test_f6(self):
        """A word taken out of a table while coverage.json keeps it: tag, usage_error; no problem
        names tagging.resolve."""
        new = "PICK_EXIT_CODES = {OK: 0, UNKNOWN_PROJECT: 1, ERROR: 1}"
        root = self.copy({TAGGING_JSON: self.swap_line(self.text(TAGGING_JSON), PICK, new)})
        self.assertEqual(self.tables(root), {**TABLE_T, T_PICK: {"ok": 0, "unknown_project": 1, "error": 1}})
        problems = self.problems(root)
        self.assert_problem(problems, "tag", "usage_error")
        self.assertEqual(len(problems), 1, problems)
        self.assertEqual([text for text in problems if "tagging.resolve" in text], [])

    def test_f7(self):
        """A status that coverage.json holds and the table does not: tagging.resolve, foo."""
        document = self.document()
        document["runner"]["commands"]["tagging.resolve"]["statuses"]["foo"] = {"exit_code": 1, "envelope": "error"}
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "tagging.resolve", "foo")
        self.assertEqual(len(problems), 1, problems)

    def test_f8(self):
        """An exit code changed in coverage.json: materials, library_error."""
        document = self.document()
        status = document["runner"]["commands"]["materials"]["statuses"]["library_error"]
        self.assertEqual(status["exit_code"], 1)
        status["exit_code"] = 2
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "materials", "library_error")
        self.assertEqual(len(problems), 1, problems)

    def test_n1(self):
        """The name of a key stays and its text changes: two problems, tagging.resolve with
        nothing_found (the table holds it) and tagging.resolve with no_match (the statuses hold
        it)."""
        text = self.swap_line(self.text(TAGGING_JSON), 'NO_MATCH = "no_match"', 'NO_MATCH = "nothing_found"')
        root = self.copy({TAGGING_JSON: text})
        expected = {"ok": 0, "ambiguous": 1, "nothing_found": 1, "unknown_project": 1, "error": 1, "usage_error": 2}
        self.assertEqual(self.tables(root), {**TABLE_T, T_RESOLVE: expected})
        problems = self.problems(root)
        self.assertEqual(len(problems), 2, problems)
        self.assert_problem(problems, "tagging.resolve", "nothing_found")
        self.assert_problem(problems, "tagging.resolve", "no_match")
        self.assertEqual(len([text for text in problems if "'nothing_found'" in text and "'no_match'" not in text]), 1)
        self.assertEqual(len([text for text in problems if "'no_match'" in text and "'nothing_found'" not in text]), 1)


class Rules(_Rows):
    def test_r1(self):
        """A table tied to nothing: that table, and the id `mesh`, which then has neither."""
        document = self.document()
        del document[SECTION]["tables"][T_MESH]
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, T_MESH)
        self.assert_problem(problems, "mesh")
        self.assertEqual(len(problems), 2, problems)

    def test_r2(self):
        """An id with neither a table nor a mark: reaction (and F5)."""
        document = self.document()
        del document[SECTION]["no_table"]["reaction"]
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "reaction")
        self.assertEqual(len(problems), 1, problems)

    def test_r3(self):
        """An id with a table AND a mark: materials."""
        document = self.document()
        marks = document[SECTION]["no_table"]
        marks["materials"] = marks["list"]
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "materials", T_MATERIALS)
        self.assertEqual(len(problems), 1, problems)

    def test_r4(self):
        """A table with a tie AND a reason: that table."""
        document = self.document()
        document[SECTION]["tables"][T_MATERIALS] = {"id": "materials", "reason": "x"}
        self.assert_problem(self.problems(ROOT, document), T_MATERIALS)

    def test_r5(self):
        """ONE id. First half: the `id` of a table made a list, null, a number: a problem that
        begins with that table id, never an exception. Second half: an id tied by two tables:
        status."""
        for value in (["tag", "status"], None, 7):
            with self.subTest(id=value):
                document = self.document()
                document[SECTION]["tables"][T_PICK] = {"id": value}
                self.assert_problem(self.problems(ROOT, document), T_PICK)
        document = self.document()
        document[SECTION]["tables"][T_PICK] = {"id": "status"}
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "status", T_STATUS, T_PICK)
        self.assert_no_problem(problems, T_PICK)

    def test_r6(self):
        """A tie to a name that is no id: the table and the name."""
        for name in ("check", "frobnicate"):
            with self.subTest(name=name):
                document = self.document()
                self.assertIn("check", document["manifest_commands"]["excluded"])
                document[SECTION]["tables"][T_STATUS] = {"id": name}
                self.assert_problem(self.problems(ROOT, document), T_STATUS, name)

    def test_r7(self):
        """Empty texts. A new table with the reason `x` is GREEN; with an empty reason it is red:
        the file and the NAME. An empty code site: summary."""
        root = self.new_table_root()
        document = self.document()
        document[SECTION]["tables"][T_NEW] = {"reason": "x"}
        self.assertEqual(self.problems(root, document), [])
        for value in ("", " ", None):
            with self.subTest(reason=value):
                document = self.document()
                document[SECTION]["tables"][T_NEW] = {"reason": value}
                problems = self.problems(root, document)
                self.assert_problem(problems, T_NEW)
                self.assertEqual(len(problems), 1, problems)
            with self.subTest(site=value):
                document = self.document()
                document[SECTION]["no_table"]["summary"] = value
                problems = self.problems(ROOT, document)
                self.assert_problem(problems, "summary")
                self.assertEqual(len(problems), 1, problems)

    def test_r8(self):
        """Stale: an entry for a table the reader does not give: that table id; a mark for an id
        that runner.commands does not hold: frobnicate."""
        document = self.document()
        document[SECTION]["tables"]["cli.py:FOO_EXIT_CODES"] = {"reason": "x"}
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "cli.py:FOO_EXIT_CODES")
        self.assertEqual(len(problems), 1, problems)
        document = self.document()
        document[SECTION]["no_table"]["frobnicate"] = document[SECTION]["no_table"]["list"]
        problems = self.problems(ROOT, document)
        self.assert_problem(problems, "frobnicate")
        self.assertEqual(len(problems), 1, problems)


class Silence(_Rows):
    def test_k1(self):
        """A code of the document that is no whole number, a status with no code, a status that
        is no object, `statuses` that is a list: red each, status; a problem, never an
        exception."""
        for value in (True, 1.0, "1"):
            with self.subTest(code=value):
                document = self.document()
                document["runner"]["commands"]["status"]["statuses"]["error"]["exit_code"] = value
                problems = self.problems(ROOT, document)
                self.assert_problem(problems, "status", "error")
                self.assertEqual(len(problems), 1, problems)
        document = self.document()
        del document["runner"]["commands"]["status"]["statuses"]["error"]["exit_code"]
        self.assert_problem(self.problems(ROOT, document), "status", "error")
        document = self.document()
        document["runner"]["commands"]["status"]["statuses"]["error"] = None
        self.assert_problem(self.problems(ROOT, document), "status", "error")
        document = self.document()
        document["runner"]["commands"]["status"]["statuses"] = ["ok", "error"]
        self.assert_problem(self.problems(ROOT, document), "status")

    def test_k2(self):
        """The section, its `tables` or its `no_table` missing, null or a list: the SurfaceError
        `manifest`. The value under ONE table id a text, null, an empty object or an object of
        another key: a problem that begins with that table id, no exception."""
        for part in (None, "tables", "no_table"):
            for value in (MISSING, None, []):
                with self.subTest(part=part, value=value):
                    document = self.document()
                    holder, key = (document, SECTION) if part is None else (document[SECTION], part)
                    if value is MISSING:
                        del holder[key]
                    else:
                        holder[key] = value
                    self.assert_manifest(document)
        for value in ("status", None, {}, {"command": "status"}):
            with self.subTest(entry=value):
                document = self.document()
                document[SECTION]["tables"][T_STATUS] = value
                self.assert_problem(self.problems(ROOT, document), T_STATUS)

    def test_k3(self):
        """Empty. A table of 0 words is read with no error and is red: materials, with each of
        its four words. Empty `statuses`: tag, with each of the four words of its table."""
        root = self.copy({CLI: self.swap_line(self.text(CLI), M, "MATERIALS_EXIT_CODES = {}")})
        self.assertEqual(self.tables(root), {**TABLE_T, T_MATERIALS: {}})
        problems = self.problems(root)
        for word in TABLE_T[T_MATERIALS]:
            self.assert_problem(problems, "materials", word)
        self.assertEqual(len(problems), 4, problems)
        document = self.document()
        document["runner"]["commands"]["tag"]["statuses"] = {}
        problems = self.problems(ROOT, document)
        for word in TABLE_T[T_PICK]:
            self.assert_problem(problems, "tag", word)
        self.assertEqual(len(problems), 4, problems)

    def test_k4(self):
        """The swap the comparison cannot see: the ties of `tag` and `status` exchanged. The two
        tables hold the same four pairs, so the check is GREEN; what is red is the literal of E2."""
        document = self.swapped_ties()
        self.assert_green(ROOT, document)
        self.assertFalse(self.literal_holds(document))

    def test_k5(self):
        """The tie that becomes a mark: a table given a reason in the place of its tie and its id
        put into `no_table`. The check is GREEN; what is red is the literal of E2."""
        document = self.document()
        document[SECTION]["tables"][T_MATERIALS] = {"reason": "x"}
        document[SECTION]["no_table"]["materials"] = "x"
        self.assert_green(ROOT, document)
        self.assertFalse(self.literal_holds(document))

    def test_k6(self):
        """The kept reading. A caller that changes the answer changes no later answer; nothing
        kept is a dict or a list; the same bytes under two names give one table for each name,
        and an error names the file it is raised for."""
        first = self.call(surface.status_tables, ROOT)
        self.assertEqual({identifier: dict(table) for identifier, table in first.items()}, TABLE_T)
        del first[T_RUN]["untrusted"]
        first[T_STATUS]["foo"] = 9
        first.pop(T_MESH)
        self.assert_seven(ROOT)
        stack = list(getattr(surface, "_STATUS_READINGS", {"": ()}).values())
        self.assertTrue(stack)
        while stack:
            value = stack.pop()
            self.assertIsInstance(value, (tuple, str, int, type(None)))
            if isinstance(value, tuple):
                stack.extend(value)
        root = self.copy(added={NEW: FOO_LINE + "\n", NEW_VIEWING: FOO_LINE + "\n"})
        self.assertEqual(self.tables(root), {**TABLE_T, T_NEW: NEW_TABLE, "viewing/new_status.py:FOO_EXIT_CODES": NEW_TABLE})
        fault = "class Codes:\n    FOO_EXIT_CODES = {}\n"
        self.assert_error(self.copy(added={NEW: fault, NEW_VIEWING: fault}), STATUS_KIND, NEW, "FOO_EXIT_CODES")
        self.assert_error(self.copy(added={NEW_VIEWING: fault}), STATUS_KIND, NEW_VIEWING, "FOO_EXIT_CODES")


class Unreadable(_Rows):
    def test_u1(self):
        """A key that cannot be read: core/run_json.py, EXIT_CODES. A key text twice:
        core/tagging_json.py, RESOLVE_EXIT_CODES."""
        text = self.text(RUN_JSON)
        cases = (
            self.swap_line(text, UNTRUSTED),
            self.below(text, UNTRUSTED, 'UNTRUSTED = "other"'),
            self.swap_line(text, UNTRUSTED, 'UNTRUSTED: str = "untrusted"'),
            self.swap(text, RUN_START, "EXIT_CODES = {OK: 0, UNTRUSTED.lower(): 2,"),
            self.swap(text, RUN_START, "EXIT_CODES = {OK: 0, 2: 2,"),
            self.swap(text, RUN_START, "EXIT_CODES = {OK: 0, **{}, UNTRUSTED: 2,"),
        )
        for number, new in enumerate(cases):
            with self.subTest(case=number):
                self.assert_error(self.copy({RUN_JSON: new}), STATUS_KIND, RUN_JSON, "EXIT_CODES")
        twice = self.swap_line(self.text(TAGGING_JSON), 'AMBIGUOUS = "ambiguous"', 'AMBIGUOUS = "no_match"')
        self.assert_error(self.copy({TAGGING_JSON: twice}), STATUS_KIND, TAGGING_JSON, "RESOLVE_EXIT_CODES")

    def test_u2(self):
        """A code that is no whole-number literal: cli.py, STATUS_EXIT_CODES."""
        text = self.text(CLI)
        cases = [self.above(self.swap_line(text, S, status_line("USAGE_CODE")), status_line("USAGE_CODE"),
                            "USAGE_CODE = 2")]
        cases += [self.swap_line(text, S, status_line(code)) for code in ("1 + 1", "-2", "True", "2.0", '"2"')]
        for number, new in enumerate(cases):
            with self.subTest(case=number):
                self.assert_error(self.copy({CLI: new}), STATUS_KIND, CLI, "STATUS_EXIT_CODES")

    def test_u3(self):
        """A value that is no dict display of the form: cli.py, MATERIALS_EXIT_CODES."""
        text = self.text(CLI)
        values = ("MATERIALS_EXIT_CODES = dict(ok=0, library_error=1, usage_error=2, error=1)",
                  'MATERIALS_EXIT_CODES = {**STATUS_EXIT_CODES, "library_error": 1}',
                  'MATERIALS_EXIT_CODES = {word: 1 for word in ("ok",)}',
                  'MATERIALS_EXIT_CODES = ("ok", 0)',
                  "MATERIALS_EXIT_CODES: dict")
        for new in values:
            with self.subTest(new=new):
                self.assert_error(self.copy({CLI: self.swap_line(text, M, new)}), STATUS_KIND, CLI, "MATERIALS_EXIT_CODES")

    def test_u4(self):
        """A binding that is not the ONE statement of the module body: bound twice; inside `if`;
        inside a class; inside a function; in a file that holds `from ... import *`. The error,
        and NOT a red gate that names an id without a table."""
        mesh, presolve = self.text(MESH_JSON), self.text(PRESOLVE)
        self.assert_error(self.copy({MESH_JSON: self.at_end(mesh, "EXIT_CODES = {}")}), STATUS_KIND, MESH_JSON, "EXIT_CODES")
        inside = self.swap_line(presolve, P, "if True:\n    " + P)
        self.assert_error(self.copy({PRESOLVE: inside}), STATUS_KIND, PRESOLVE, "EXIT_CODES")
        for new in ('class Codes:\n    FOO_EXIT_CODES = {"foo": 7}\n',
                    'def codes():\n    FOO_EXIT_CODES = {"foo": 7}\n    return FOO_EXIT_CODES\n'):
            with self.subTest(new=new):
                self.assert_error(self.copy(added={NEW: new}), STATUS_KIND, NEW, "FOO_EXIT_CODES")
        star = self.above(presolve, P, "from os import *")
        self.assert_error(self.copy({PRESOLVE: star}), STATUS_KIND, PRESOLVE, "EXIT_CODES")

    def test_u5(self):
        """A file that cannot be parsed, with a table name and without one: the error `not
        parseable` with the file."""
        for file in (RUN_JSON, NAMES_FILE):
            with self.subTest(file=file):
                root = self.copy(unparsed={file: self.at_end(self.text(file), "def (")})
                self.assert_error(root, "not parseable", file)


class Green(_Rows):
    def test_g1(self):
        """Reordered: a table of texts, a table of names, the `statuses` of an id and the entries
        of the section."""
        new = 'STATUS_EXIT_CODES = {"error": 1, "usage_error": 2, "unknown_project": 1, "ok": 0}'
        self.assert_green(self.copy({CLI: self.swap_line(self.text(CLI), S, new)}))
        new = "PICK_EXIT_CODES = {USAGE_ERROR: 2, ERROR: 1, UNKNOWN_PROJECT: 1, OK: 0}"
        self.assert_green(self.copy({TAGGING_JSON: self.swap_line(self.text(TAGGING_JSON), PICK, new)}))
        document = self.document()
        run = document["runner"]["commands"]["run"]
        run["statuses"] = turned(run["statuses"])
        document[SECTION] = {key: turned(value) for key, value in turned(document[SECTION]).items()}
        self.assertEqual(list(document[SECTION]), ["no_table", "tables"])
        self.assert_green(ROOT, document)

    def test_g2(self):
        """A comment and a text that look like a table."""
        text = self.text(PRESOLVE)
        self.assert_green(self.copy({PRESOLVE: self.above(text, P, '# FOO_EXIT_CODES = {"foo": 7}')}))
        self.assert_green(self.copy({PRESOLVE: self.below(text, P, '"""FOO_EXIT_CODES = {"foo": 7}"""')}))

    def test_g3(self):
        """An exit code added to the header docstring of run.py."""
        text = self.below(self.text(RUN), "    0  completed; every check passed",
                          "    5  an outcome that this header alone names")
        self.assert_green(self.copy({RUN: text}))

    def test_g4(self):
        """Reformatted: a table over two lines with other quotes, a trailing comma and a comment;
        a key name bound with other quotes and a comment."""
        new = ("MATERIALS_EXIT_CODES = {'ok': 0, 'library_error': 1,\n"
               "                        'usage_error': 2, 'error': 1,}  # the table")
        self.assert_green(self.copy({CLI: self.swap_line(self.text(CLI), M, new)}))
        text = self.swap_line(self.text(TAGGING_JSON), 'OK = "ok"', "OK = 'ok'  # the word")
        self.assert_green(self.copy({TAGGING_JSON: text}))

    def test_g5(self):
        """The annotated statement form."""
        new = 'STATUS_EXIT_CODES: dict[str, int] = {"ok": 0, "unknown_project": 1, "usage_error": 2, "error": 1}'
        self.assert_green(self.copy({CLI: self.swap_line(self.text(CLI), S, new)}))

    def test_g6(self):
        """Names that are no table name."""
        new = 'FOO_EXIT_CODE = {"foo": 7}\nEXIT_CODES_OLD = {"foo": 7}\nfoo_exit_codes = {"foo": 7}\n'
        self.assert_green(self.copy(added={NEW: new}))

    def test_g7(self):
        """A table in a folder that is not walked."""
        self.assert_green(self.copy(added={"tests/helper_status.py": 'FOO_EXIT_CODES = {"foo": 7}\n'}))

    def test_g8(self):
        """A use of a table is no binding."""
        text = self.below(self.text(CLI), S, "STATUS_WORDS_OF_CLI = tuple(STATUS_EXIT_CODES)")
        self.assert_green(self.copy({CLI: text}))

    def test_g9(self):
        """The reason branch: a new table with a reason: 11 tables, 63 pairs, no problem."""
        root = self.new_table_root()
        document = self.document()
        document[SECTION]["tables"][T_NEW] = {"reason": "x"}
        tables = self.tables(root)
        self.assertEqual(tables, {**TABLE_T, T_NEW: NEW_TABLE})
        self.assertEqual((len(tables), sum(len(table) for table in tables.values())), (24, 173))     # (23, 170) before G6.3.2.a (core/hex_check_json.py); (23, 168) before G8.2.2.c; (23, 166) before G5.1.2.d
        self.assertEqual(self.problems(root, document), [])

    def test_g10(self):
        """An import of a table by its name is no table of the importing file and no error."""
        text = self.at_end(self.text(NAMES_FILE), "from core.run_json import EXIT_CODES")
        self.assert_green(self.copy({NAMES_FILE: text}))

    def test_g11(self):
        """Prose: an exit code added to the usage text of cli.py (green by the done_test: a
        named limit)."""
        old = "exit 0 = ok, 1 = unknown project / error, 2 = usage"
        self.assert_green(self.copy({CLI: self.swap(self.text(CLI), old, old + ", 5 = foo")}))

    def test_g12(self):
        """A word and a code that stand in no table (green by the done_test: a named limit)."""
        cli = self.text(CLI)
        code = "    code = 0 if projects else 1"
        self.assert_green(self.copy({CLI: self.swap_line(cli, code, "    code = 0 if projects else 5")}))
        word = '"ok" if projects else "no_projects"'
        self.assert_green(self.copy({CLI: self.swap(cli, word, '"ok" if projects else "none"')}))
        self.assert_green(self.copy({PROBE: self.swap_line(self.text(PROBE), "EXIT_REFUSED = 1", "EXIT_REFUSED = 5")}))
        old = '        return "non_deterministic", "", 2'
        self.assert_green(self.copy({CHECK: self.swap_line(self.text(CHECK), old, '        return "non_deterministic", "", 7')}))

    def test_g13(self):
        """The `envelope` word of a status (green by the done_test: a named limit)."""
        document = self.document()
        status = document["runner"]["commands"]["run"]["statuses"]["untrusted"]
        self.assertNotEqual(status["envelope"], "ok")
        status["envelope"] = "ok"
        self.assert_green(ROOT, document)

    def test_g14(self):
        """K4: the ties of two tables that hold the same pairs exchanged (green by the
        done_test: a named limit)."""
        self.assert_green(ROOT, self.swapped_ties())


class ZEntry(_Rows):
    """The rows Z1 to Z3. The name makes this class the LAST of the file in the order of unittest,
    so that the one child process has run beside the other tests before a Z row waits for it."""

    def test_z1(self):
        """ONE call with the root alone gives five parts, and each part equals what the reader of
        its leaf gives for the same root: the status part is Table T; 61 pairs and 7 takers; 14
        key tables with 74 names. Import alone, with all five surfaces read: the child process
        (cwd fea_pipeline, stdin closed) that imports mcp_server.surface and makes that call ends
        with exit code 0 and nothing on stdout or stderr, and has loaded no pipeline module, no
        gmsh and no numpy."""
        answer = self.child()["answer"]
        self.assertEqual(tuple(answer["keys"]), PARTS)
        head, readers = answer["head"], answer["readers"]
        self.assertEqual(tuple(head), PARTS)
        for part in PARTS:
            self.assertEqual(head[part], readers[part], part)
        self.assertEqual(sorted(head["hand_options"]), ["json_takers", "pairs"])
        self.assertEqual(head["status"], TABLE_T)
        self.assertEqual((len(head["hand_options"]["pairs"]), len(head["hand_options"]["json_takers"])), (89, 11))     # 85 before G7.1.2.f (four --centrifugal-* words of copy-run/edit-run); 84 before G6.5.3.b (`--auto` of cli.start_background_auto); 79 before G6.5.2.g (five words of start-study); 10 takers before G6.3.2.a (tools/hex_check.py); 74 before GM.20.2.c1 (`--picture`); 69 before GM.6.2.b (cli.mcp_command); 70 and 9 before GM.20.2.b; 72 before GM.20.2.b2
        self.assertEqual(tuple(head["run_config"]), surface.RUN_CONFIG_TABLES)
        self.assertEqual((len(head["run_config"]), sum(name_count(table) for table in head["run_config"].values())),
                         (18, 101))     # (16, 90) before G7.2.2.a ("local_axes"; "system" in the twins, the 6 keys and 2 types of solving/local_axes_options.py); (14, 82) before G7.1.2.a ("centrifugal"; the 4 keys and 3 units of solving/centrifugal_options.py); 75 before G8.2.2.b ("curves", "history", "curve" in five tables); 74 before G5.2.2.j ("buckling_euler_column"); 73 before G5.1.2.g ("modal_cantilever"); 70 before G5.1.2.a ("type", "modes", "frequency_range")
        self.assertTrue(head["commands"])
        self.assertTrue(head["parser_options"])
        for moment in ("loaded", "loaded_at_end"):
            self.assertIn("mcp_server", answer[moment])
            self.assertEqual([name for name in answer[moment] if name in PIPELINE], [], moment)

    def test_z2(self):
        """Five recipes, each alone and then all five together: each alone changes exactly ONE
        part of the entry's answer, by exactly its item; together, all five."""
        run = self.child()
        line = run["line"]
        head = self.call(shape, run["answer"]["head"])
        self.assertEqual(tuple(head), PARTS)

        def expected(parts) -> dict:
            answer = copy.deepcopy(head)
            if "commands" in parts:
                self.assertNotIn("frobnicate", answer["commands"])
                answer["commands"].add("frobnicate")
            if "parser_options" in parts:
                self.assertNotIn(("--foo", line), answer["parser_options"][MESH_CLI])
                answer["parser_options"][MESH_CLI].add(("--foo", line))
            if "hand_options" in parts:
                self.assertNotIn((CLI, "_extra_words", "--foo"), answer["hand_options"]["pairs"])
                answer["hand_options"]["pairs"].add((CLI, "_extra_words", "--foo"))
            if "run_config" in parts:
                self.assertNotIn("foo", answer["run_config"][T_ANALYSIS])
                answer["run_config"][T_ANALYSIS] = sorted([*answer["run_config"][T_ANALYSIS], "foo"])
            if "status" in parts:
                self.assertNotIn("foo", answer["status"][T_RUN])
                answer["status"][T_RUN]["foo"] = 5
            return answer

        for part in PARTS:
            with self.subTest(part=part):
                answer = self.entry_of(run, part)
                for other in PARTS:
                    if other != part:
                        self.assertEqual(answer[other], head[other], other)
                self.assertNotEqual(answer[part], head[part])
                self.assertEqual(answer, expected((part,)))
        answer = self.entry_of(run, "all")
        for part in PARTS:
            self.assertNotEqual(answer[part], head[part], part)
        self.assertEqual(answer, expected(PARTS))

    def test_z3(self):
        """A file that cannot be parsed: the call raises the SurfaceError, never an answer of
        four parts. So does a fault that the status part alone has (a table name bound twice)."""
        roots = self.child()["answer"]["roots"]
        for name, kind, file in (("unparsed", "not parseable", RUN_JSON), ("status_fault", STATUS_KIND, MESH_JSON)):
            with self.subTest(root=name):
                found = roots[name]
                self.assertNotIn("answer", found)
                self.assertEqual((found["error"], found["kind"]), ("SurfaceError", kind), found)
                self.assertIn(f"[{kind}] {file}", found["text"])


if __name__ == "__main__":
    unittest.main()
