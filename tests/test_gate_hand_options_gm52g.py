"""GM.5.2.g: the maintenance gate of the option words no parser holds (coverage manifest, part 1).

The reader mcp_server/surface.py lists every pair (file, function, word) of an option word that
stands as a text literal outside an `.add_argument(` call (hand_options) and the files that take
`--json` out of argv by hand (json_takers). The section `manifest_hand_options` of
mcp_server/coverage.json holds one class for each pair, one entry for each such file and the
reasons of the words of an id that no argv template holds; surface.check_hand_options compares the
two. This file holds the gate on the tree (E1 to E4, I1), the deliberate failures (F1 to F12, K1
to K5, X1, X2), the file that cannot be read (U1), the changes that must leave the gate green (G1
to G12) and the further cases of the plan review (the form of the section, the form rule, rule J,
the kept readings).

One test per row, named after it. A row that holds several recipes runs each as a case of its own
on a fresh copy. A COPY is a folder in the test's own temporary folder that holds every file
pipeline_files gives for the tree, byte for byte, with ONLY the recipe applied; a case on the
coverage document changes a fresh parse of it. No file of the tree is edited. A recipe that does
not find its quoted text exactly once fails by assertion, and every changed source text is parsed
before a reader is called. Nothing is read at import or in a class set-up: the tree is read on
first use inside a test. Every row but U1 reaches hand_options, json_takers and check_hand_options
through ONE helper each, which turns a SurfaceError (and any other exception) into a failed
assertion that carries the error's text; U1 calls them bare inside assertRaises. A red row asserts
its expected problems by the items its row names; a G row asserts the 61 pairs, the 7 files and
the empty problem list. Pairs are compared as sets of (file, function, word).

The literals below (Tables W, H and J, the classes, H1, the four files, the form of the takers,
the pairs of the ten ids) are written out by hand: they are never computed from the manifest or
from the reader. This file holds no `handed_on`, `text` or reason text of the manifest.

Imports no pipeline module: the standard library and mcp_server.surface.

Run with:
    python -m unittest tests.test_gate_hand_options_gm52g -v
"""

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mcp_server import surface

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 60.0        # PROVISIONAL (no measured basis; generous on purpose): seconds a child process may take

SECTION = "manifest_hand_options"
NEEDS_CLASS = "needs a class in manifest_hand_options"
NO_NEW_WORD = "no command need have gained a word"
MODULE_LEVEL = "module level"

CLI = "cli.py"
RUN = "run.py"
HELPER = "core/json_stdout.py"
PICK = "tagging/pick.py"
RESOLVE = "tagging/resolve.py"
CHECK = "tools/check_solver_determinism.py"
PLASTIC = "tools/make_plastic_ld_benchmark.py"
MESH_CLI = "tools/mesh_cli.py"
NAMES_FILE = "core/names.py"
SETUP_CONFIG = "tagging/setup_config.py"
SETUP_RUN = "tagging/setup_run.py"
VIEW = "view.py"
CONVERGENCE = "tools/convergence.py"       # GM.20.2.b: `fea converge --json`
PICTURE = "core/picture_json.py"           # GM.20.2.c1: the word --picture of the picture door
HEX_CHECK = "tools/hex_check.py"           # G6.3.2.a: `fea hex-check --json` (core.json_stdout, the helper)
P, H, T = "parsed", "handed_on", "text"

# Table W: the 66 pairs (file, function, word) in 7 files, each with its class and, for the class
# `parsed`, the commands or the door it is parsed for.
TABLE_W = {
    # cli.py, the command side: 22 pairs in 11 functions
    (CLI, "execute", "--json"): (P, ("run",)),
    (CLI, "view_json_command", "--json"): (H, None),
    (CLI, "job_command", "--json"): (P, ("start-run", "run-status", "stop-run", "start-study", "start-check")),       # GM.4.2.b; start-study: GM.20.2.b2
    (CLI, "job_command", "--job"): (P, ("run-status", "stop-run")),
    (CLI, "job_command", "--accept-resource-risk"): (P, ("start-run",)),
    (CLI, "job_command", "--sizes"): (P, ("start-study",)),                             # GM.20.2.b2
    (CLI, "job_command", "--force"): (P, ("start-study",)),
    (CLI, "job_command", "--watch"): (P, ("start-study",)),                             # G6.5.2.g
    (CLI, "job_command", "--allow"): (P, ("start-study",)),                             # G6.5.2.g
    (CLI, "job_command", "--auto"): (P, ("start-study",)),                              # G6.5.2.g
    (CLI, "job_command", "--ratio"): (P, ("start-study",)),                             # G6.5.2.g
    (CLI, "job_command", "--max-steps"): (P, ("start-study",)),                         # G6.5.2.g
    (CLI, "job_command", "--threads"): (P, ("start-check",)),                           # GM.20.2.c4
    (CLI, "job_command", "--trials"): (P, ("start-check",)),                           # GM.20.2.c4
    (CLI, "job_command", "--sweep"): (P, ("start-check",)),                           # GM.20.2.c4
    (CLI, "job_command", "--unpinned"): (P, ("start-check",)),                           # GM.20.2.c4
    (CLI, "mcp_command", "--print-config"): (P, ("mcp",)),                              # GM.6.2.b
    (CLI, "tag_json_command", "--list"): (P, ("tag",)),
    (CLI, "tag_json_command", "--list-edges"): (P, ("tag",)),
    (CLI, "tag_json_command", "--json"): (H, None),
    (CLI, "mesh_json_command", "--json"): (H, None),
    (CLI, "converge_json_command", "--json"): (H, None),                                # GM.20.2.b
    (CLI, "execute_module", "--json"): (P, ("tag", "mesh", "reaction", "presolve-check", "check", "converge")),
    (CLI, "execute_module", "--project-error"): (H, None),
    (CLI, "_status_build", "--json"): (P, ("status",)),
    (CLI, "_materials_build", "--json"): (P, ("materials",)),
    (CLI, "_parse_copy_run_args", "--material"): (P, ("copy-run", "edit-run")),
    (CLI, "_parse_copy_run_args", "--nlgeom"): (P, ("copy-run", "edit-run")),
    (CLI, "_parse_copy_run_args", "--validation-force"): (P, ("copy-run", "edit-run")),
    (CLI, "_parse_copy_run_args", "--force"): (P, ("copy-run", "edit-run")),
    (CLI, "_parse_copy_run_args", "--axis"): (P, ("copy-run", "edit-run")),
    (CLI, "_parse_copy_run_args", "--keep-mesh"): (P, ("copy-run",)),
    (CLI, "_parse_copy_run_args", "--new-mesh"): (P, ("copy-run",)),
    (CLI, "_parse_copy_run_args", "--allow-stale-results"): (P, ("edit-run",)),
    (CLI, "_parse_copy_run_args", "--centrifugal-speed"): (P, ("copy-run", "edit-run")),        # G7.1.2.f
    (CLI, "_parse_copy_run_args", "--centrifugal-unit"): (P, ("copy-run", "edit-run")),         # G7.1.2.f
    (CLI, "_parse_copy_run_args", "--centrifugal-point"): (P, ("copy-run", "edit-run")),        # G7.1.2.f
    (CLI, "_parse_copy_run_args", "--centrifugal-direction"): (P, ("copy-run", "edit-run")),    # G7.1.2.f
    (CLI, "_copy_run_edits", "--validation-force"): (T, None),
    (CLI, "_parse_delete_run_args", "--yes"): (P, ("delete-run", "delete-study")),
    (CLI, "_parse_delete_project_args", "--yes"): (P, ("delete-project",)),
    (CLI, "_parse_delete_project_args", "--confirm-name"): (P, ("delete-project",)),
    (CLI, "_new_with_step_args", "--step"): (P, ("new",)),
    (CLI, "_new_build", "--json"): (P, ("new",)),
    (CLI, "_new_build", "--step"): (P, ("new",)),
    (CLI, "setup_json_command", "--json"): (H, None),
    (SETUP_CONFIG, MODULE_LEVEL, "--no-physical-defaults"): (T, None),
    # cli.py, the menu: 17 pairs in 6 functions
    (CLI, "_project_action", "--geometry"): (H, None),
    (CLI, "_run_action", "--run"): (H, None),
    (CLI, "_run_action", "--tags"): (H, None),
    (CLI, "_run_action", "--edit"): (H, None),
    (CLI, "_run_action", "--verbose"): (H, None),
    (CLI, "_run_action", "--paraview"): (H, None),
    (CLI, "_run_action", "--sweep"): (H, None),
    (CLI, "run_with_resource_question", "--accept-resource-risk"): (H, None),
    (CLI, "view_results_menu", "--results"): (H, None),
    (CLI, "view_results_menu", "--field"): (H, None),
    (CLI, "view_results_menu", "--scale"): (H, None),
    (CLI, "view_results_menu", "--increment"): (H, None),
    (CLI, "view_results_menu", "--no-undeformed"): (H, None),
    (CLI, "generate_report_menu", "--report"): (H, None),
    (CLI, "generate_report_menu", "--fields"): (H, None),
    (CLI, "convergence_menu", "--results"): (H, None),
    (CLI, "convergence_menu", "--report-only"): (H, None),
    (CLI, "start_background_auto", "--auto"): (H, None),                                # G6.5.3.b
    # cli.py, main: 11 pairs
    (CLI, "main", "--help"): (P, ("help",)),
    (CLI, "main", "--step"): (P, ("new",)),
    (CLI, "main", "--json"): (P, ("list", "presolve-check", "summary", "check", "run", "tag", "mesh", "new", "setup",
                                 "view", "copy-run", "rename-run", "rename-project",      # these three: GM.20.2.a
                                 "edit-run", "untag",                                    # GM.20.2.b1
                                 "converge",                                             # GM.20.2.b
                                 "view-picture")),                                       # GM.20.2.c1
    (CLI, "main", "--project-error"): (H, None),
    (CLI, "main", "--run"): (P, ("untag",)),
    (CLI, "main", "--list"): (P, ("tag",)),
    (CLI, "main", "--list-edges"): (P, ("tag",)),
    (CLI, "main", "--tag"): (P, ("tag",)),
    (CLI, "main", "--tag-edge"): (P, ("tag",)),
    (CLI, "main", "--results"): (H, None),
    (CLI, "main", "--geometry"): (H, None),
    # the five other files: 11 pairs
    (RUN, "_write_report", "--report"): (H, None),
    (RUN, "_write_report", "--fields"): (H, None),
    (RUN, "_write_report", "--no-open"): (H, None),
    (RUN, MODULE_LEVEL, "--json"): (P, ("run",)),
    (RUN, "_handled", "--verbose"): (P, ("run",)),
    (HELPER, MODULE_LEVEL, "--json"): (P, ("tag", "mesh", "tagging.resolve")),
    (PICTURE, MODULE_LEVEL, "--picture"): (P, ("view-picture",)),                       # GM.20.2.c1
    (PICK, "build_entries", "--tag"): (T, None),
    (PICK, "build_entries", "--tag-edge"): (T, None),
    (CHECK, "_main_json", "--json"): (P, ("check",)),
    (CHECK, "main", "--json"): (P, ("check",)),
    (CONVERGENCE, "main", "--json"): (P, ("converge",)),                                # GM.20.2.b
    (PLASTIC, "mesh_runs", "--size"): (H, None),
}
PAIRS_W = set(TABLE_W)
PAIRS_OF_FILE = {CLI: 75, RUN: 5, HELPER: 1, PICK: 2, CHECK: 2, PLASTIC: 1, SETUP_CONFIG: 1, CONVERGENCE: 1,     # CLI 71 before G7.1.2.f (four --centrifugal-* words); 70 before G6.5.3.b
                 PICTURE: 1}
CLASSES_OF_FILE = {(CLI, P): 47, (CLI, H): 27, (CONVERGENCE, P): 1, (CLI, T): 1, (SETUP_CONFIG, T): 1, (RUN, P): 2, (RUN, H): 3, (HELPER, P): 1,     # (CLI, P) 43 before G7.1.2.f; (CLI, H) 26 before G6.5.3.b
                   (PICK, T): 2, (CHECK, P): 2, (PLASTIC, H): 1, (PICTURE, P): 1}

# Table H: the pairs (command or door, word) parsed by hand: 36 under 18 command words and 1 door.
# H1 is its named part, the 23 of the done_test (words that no parser holds).
H1 = {
    ("new", "--step"), ("list", "--json"), ("status", "--json"), ("materials", "--json"), ("summary", "--json"),
    ("copy-run", "--keep-mesh"), ("copy-run", "--new-mesh"), ("copy-run", "--force"), ("copy-run", "--axis"),
    ("copy-run", "--material"), ("copy-run", "--nlgeom"), ("copy-run", "--validation-force"),
    ("edit-run", "--force"), ("edit-run", "--axis"), ("edit-run", "--material"), ("edit-run", "--nlgeom"),
    ("edit-run", "--validation-force"), ("edit-run", "--allow-stale-results"),
    ("delete-run", "--yes"), ("delete-study", "--yes"), ("delete-project", "--yes"),
    ("delete-project", "--confirm-name"), ("untag", "--run"),
}
TABLE_H = {
    ("new", "--step"), ("list", "--json"), ("status", "--json"), ("materials", "--json"), ("summary", "--json"),
    ("copy-run", "--keep-mesh"), ("copy-run", "--new-mesh"), ("copy-run", "--force"), ("copy-run", "--axis"),
    ("copy-run", "--material"), ("copy-run", "--nlgeom"), ("copy-run", "--validation-force"),
    ("edit-run", "--force"), ("edit-run", "--axis"), ("edit-run", "--material"), ("edit-run", "--nlgeom"),
    ("edit-run", "--validation-force"), ("edit-run", "--allow-stale-results"),
    ("delete-run", "--yes"), ("delete-study", "--yes"), ("delete-project", "--yes"),
    ("delete-project", "--confirm-name"), ("untag", "--run"),
    ("run", "--json"), ("run", "--verbose"),
    ("tag", "--json"), ("tag", "--list"), ("tag", "--list-edges"), ("tag", "--tag"), ("tag", "--tag-edge"),
    ("mesh", "--json"), ("reaction", "--json"), ("presolve-check", "--json"), ("check", "--json"),
    ("tagging.resolve", "--json"), ("help", "--help"),
    ("new", "--json"), ("setup", "--json"), ("view", "--json"),
    ("start-run", "--json"), ("run-status", "--json"), ("stop-run", "--json"),          # GM.4.2.b
    ("run-status", "--job"), ("stop-run", "--job"), ("start-run", "--accept-resource-risk"),
    ("copy-run", "--json"), ("rename-run", "--json"), ("rename-project", "--json"),    # GM.20.2.a
    ("edit-run", "--json"), ("untag", "--json"),                                       # GM.20.2.b1
    ("mcp", "--print-config"),                                                         # GM.6.2.b
    ("converge", "--json"),                                                            # GM.20.2.b
    ("start-study", "--json"), ("start-study", "--sizes"), ("start-study", "--force"), # GM.20.2.b2
    ("start-study", "--watch"), ("start-study", "--allow"), ("start-study", "--auto"),  # G6.5.2.g
    ("start-study", "--ratio"), ("start-study", "--max-steps"),
    ("view-picture", "--picture"), ("view-picture", "--json"),                         # GM.20.2.c1
    ("start-check", "--json"), ("start-check", "--threads"), ("start-check", "--trials"),  # GM.20.2.c4
    ("start-check", "--sweep"), ("start-check", "--unpinned"),
    ("copy-run", "--centrifugal-speed"), ("copy-run", "--centrifugal-unit"),            # G7.1.2.f
    ("copy-run", "--centrifugal-point"), ("copy-run", "--centrifugal-direction"),
    ("edit-run", "--centrifugal-speed"), ("edit-run", "--centrifugal-unit"),
    ("edit-run", "--centrifugal-point"), ("edit-run", "--centrifugal-direction"),
}

# The ten ids of runner.commands and their 15 pairs of Table H: 12 in an argv template, 3 with a reason.
TEN_IDS = ("list", "summary", "run", "mesh", "tag", "reaction", "presolve-check", "tagging.resolve",
           "status", "materials", "new", "setup", "view", "start-run", "run-status", "stop-run",
           "copy-run", "rename-run", "rename-project", "edit-run", "untag",
           "start-study",                                                         # GM.20.2.b3
           "view-picture",                                                        # GM.20.2.c1
           "start-check")                                                         # GM.20.2.c
IN_TEMPLATE = {
    ("start-check", "--json"), ("start-check", "--threads"), ("start-check", "--trials"),  # GM.20.2.c
    ("view-picture", "--picture"), ("view-picture", "--json"),                         # GM.20.2.c1
    ("start-study", "--json"), ("start-study", "--sizes"), ("start-study", "--force"),   # GM.20.2.b3
    ("start-study", "--watch"), ("start-study", "--allow"), ("start-study", "--auto"),  # G6.5.6.a: the
    ("start-study", "--ratio"), ("start-study", "--max-steps"),                          # tool's parameters
    ("edit-run", "--json"), ("untag", "--json"), ("untag", "--run"),                   # GM.20.2.b1
    ("edit-run", "--force"), ("edit-run", "--axis"), ("edit-run", "--material"), ("edit-run", "--nlgeom"),
    ("edit-run", "--validation-force"),
    ("copy-run", "--json"), ("rename-run", "--json"), ("rename-project", "--json"),
    ("copy-run", "--keep-mesh"), ("copy-run", "--new-mesh"),
    ("start-run", "--json"), ("run-status", "--json"), ("stop-run", "--json"),
    ("run-status", "--job"), ("stop-run", "--job"),
    ("new", "--step"), ("new", "--json"), ("setup", "--json"), ("view", "--json"),
    ("list", "--json"), ("summary", "--json"), ("status", "--json"), ("materials", "--json"),
    ("reaction", "--json"), ("presolve-check", "--json"), ("mesh", "--json"), ("tagging.resolve", "--json"),
    ("run", "--json"), ("tag", "--json"), ("tag", "--list"), ("tag", "--list-edges"),
}
NEED_REASON = {("start-check", "--sweep"), ("start-check", "--unpinned"),                # GM.20.2.c
               ("run", "--verbose"),("tag", "--tag"), ("tag", "--tag-edge"),
               ("start-run", "--accept-resource-risk"),
               ("copy-run", "--force"), ("copy-run", "--axis"), ("copy-run", "--material"),
               ("copy-run", "--nlgeom"), ("copy-run", "--validation-force"),
               ("edit-run", "--allow-stale-results"),       # GM.20.2.b1: never a word of the tool edit_run
               ("copy-run", "--centrifugal-speed"), ("copy-run", "--centrifugal-unit"),    # G7.1.2.f: no tool
               ("copy-run", "--centrifugal-point"), ("copy-run", "--centrifugal-direction"),   # parameter
               ("edit-run", "--centrifugal-speed"), ("edit-run", "--centrifugal-unit"),    # yet (G7.1.6.a)
               ("edit-run", "--centrifugal-point"), ("edit-run", "--centrifugal-direction")}

# Table J: the 7 files that take `--json` out of argv by hand, each with its ways; the four files
# the done_test names; and the form of the seven entries (the names of `for`, or None: a reason).
TABLE_J = {CLI: ["own"], HELPER: ["own"], RUN: ["own"], CHECK: ["own"], CONVERGENCE: ["own"],
           PICK: ["helper"], RESOLVE: ["helper"], MESH_CLI: ["helper"], SETUP_RUN: ["helper"],
           VIEW: ["helper"],
           HEX_CHECK: ["helper"]}                                                 # G6.3.2.a
FOUR_FILES = (MESH_CLI, PICK, RESOLVE, CHECK)
TAKERS = {MESH_CLI: ("mesh",), PICK: ("tag",), RESOLVE: ("tagging.resolve",), CHECK: ("check",),
          RUN: ("run",), CLI: None, HELPER: None, SETUP_RUN: ("setup",), VIEW: ("view", "view-picture"),
          CONVERGENCE: ("converge",),
          HEX_CHECK: ("hex-check",)}                                              # G6.3.2.a

TOP_LEVEL_KEYS = ("schema", "note", "runner", "manifest_commands", "manifest_parser_options",
                  "manifest_run_config", "manifest_hand_options", "manifest_status")

# The modules of the pipeline (and the two heavy libraries) the reader must never load.
PIPELINE = ("core", "cli", "run", "view", "tagging", "tools", "meshing", "solving", "postprocessing",
            "gmsh", "numpy")

# Recipe texts of cli.py. Each is a whole line that stands exactly once (F5 names its own).
A = '        if "--json" in rest:'
MAIN = "def main(argv: list[str]) -> int:"
TAGGED = '    tagged = {"--force": "force", "--axis": "axis"}'
STALE = '        if editing and name == "--allow-stale-results":'
YES = '        if word == "--yes":'
DELETE_RUN = "def _parse_delete_run_args(args: list[str]) -> tuple[str, str, bool]:"
CHECK_NAME = "def _check_delete_run_name(run: str) -> None:"
DELETE_PROJECT = "def _parse_delete_project_args(args: list[str]) -> tuple[str, bool, str | None]:"
SETUP_CALL = '        execute_module("tagging.setup_run", [project_path(project)])'
USAGE_LIST = "  fea list                     show projects and runs"
STEP_DOC = '    """Parse `fea new <name> --step PATH`; the picker guard does not apply."""'
COMBINED = '                raise _CopyRunUsage("--keep-mesh and --new-mesh cannot be combined.")'
RUN_TEST = '        if "--run" in remainder:'
FORCE_TAG = '        new_value = _finite(raw, f"--force {tag}")'
TARGET_NODES = '    parser.add_argument("--target-nodes", type=int, default=None, metavar="N")'      # tools/mesh_cli.py
RESOLVE_IMPORT = "from core import json_stdout, run_layout, tagging_json"                           # tagging/resolve.py
NEW_TOOL = "tools/new_tool.py"

CHILD = """
import json, sys
from mcp_server import surface
with open(sys.argv[1], encoding="utf-8") as handle:
    document = json.load(handle)
pairs = surface.hand_options(".")
takers = surface.json_takers(".")
problems = surface.check_hand_options(".", document)
loaded = sorted({name.split(".")[0] for name in sys.modules})
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump({"pairs": len(pairs), "distinct": len(set(pairs)), "takers": sorted(takers),
               "problems": problems, "loaded": loaded}, handle)
"""

_HEAD = {}      # the bytes of the files of the tree and the text of the coverage file, read on first use


def template_words(argv) -> set:
    """The option words of ONE argv template of runner.commands, read by this file's own code."""
    words = set()
    for item in argv:
        texts = [item] if isinstance(item, str) else [item[key] for key in ("word", "option", "joined") if key in item]
        words.update(text.split("=", 1)[0] for text in texts if text.startswith("-"))
    return words


def turned(value):
    """`value` with the entries of every object and the items of every list in reverse order."""
    if isinstance(value, dict):
        return {key: turned(item) for key, item in reversed(list(value.items()))}
    return value[::-1] if isinstance(value, list) else value


class _Rows(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)
        self.count = 0

    # ------------------------------------------------------------------ the tree and its copies
    def call(self, function, *arguments):
        """`function(*arguments)`; a SurfaceError, or any other exception, is a FAILED ASSERTION
        that carries the error's text."""
        try:
            return function(*arguments)
        except Exception as error:
            self.fail(f"{function.__name__} raised {type(error).__name__}: {error}")

    def files(self) -> dict:
        """{file: bytes} for every file pipeline_files gives for the tree, read once."""
        if "files" not in _HEAD:
            names = self.call(surface.pipeline_files, ROOT)
            # WINDOWS-UNTESTED [W-069]: the recipes match whole lines that end with a line feed and split the text at line feeds, and the copies are written as the bytes that were read, so a tree checked out with CRLF line endings is assumed not to occur (the recipes would then fail by assertion, "does not stand exactly once") | RISK: LOW | VERIFY: a Windows run of this file passes rows F2 and G5, which find their lines in cli.py
            _HEAD["files"] = {name: ROOT.joinpath(*name.split("/")).read_bytes() for name in names}
        return _HEAD["files"]

    def text(self, file: str) -> str:
        self.assertIn(file, self.files())
        return self.files()[file].decode("utf-8")

    def write(self, root: Path, file: str, data: bytes) -> None:
        path = root.joinpath(*file.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def copy(self, changed=None, added=None, unparsed=None) -> Path:
        """A root in the test's own temporary folder that holds every file of the tree byte for
        byte, but: `changed` = {file: new text} and `added` = {new file: text}, each parsed here
        before a reader is called; `unparsed` = {file: text} written as it is (it must NOT parse)."""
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
        for file, text in changed.items():
            self.assertNotEqual(text.encode("utf-8"), files[file], f"the recipe changed nothing in {file}")
        self.count += 1
        root = self.tmp / f"root_{self.count}"
        for file, data in files.items():
            new = changed.get(file, unparsed.get(file))
            self.write(root, file, data if new is None else new.encode("utf-8"))
        for file, text in added.items():
            self.write(root, file, text.encode("utf-8"))
        return root

    def small(self, sources: dict) -> Path:
        """A root that holds ONLY the files of `sources` ({file: text}; each must parse unless its
        name begins with `broken`)."""
        self.count += 1
        root = self.tmp / f"small_{self.count}"
        root.mkdir()
        for file, text in sources.items():
            if not file.startswith("broken"):
                ast.parse(text)
            self.write(root, file, text.encode("utf-8"))
        return root

    # ------------------------------------------------------------------ recipes on a text
    def line_of(self, text: str, line: str) -> int:
        """The index of the ONE line of `text` that equals `line`."""
        lines = text.split("\n")
        self.assertEqual(lines.count(line), 1, f"the line does not stand exactly once: {line!r}")
        return lines.index(line)

    def swap_line(self, text: str, line: str, new: str) -> str:
        """The ONE line of `text` that equals `line` replaced by the whole lines `new`."""
        at = self.line_of(text, line)
        lines = text.split("\n")
        return "\n".join(lines[:at] + new.split("\n") + lines[at + 1:])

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

    def cli(self, text: str) -> Path:
        return self.copy({CLI: text})

    # ------------------------------------------------------------------ the readers and the gate
    def pairs(self, root) -> set:
        """hand_options as a set of its items, each pair once."""
        listed = self.call(surface.hand_options, root)
        found = self.call(set, listed)
        self.assertEqual(len(listed), len(found), "a pair stands twice in what hand_options gives")
        return found

    def takers(self, root) -> dict:
        return self.call(surface.json_takers, root)

    def document(self) -> dict:
        """A fresh parse of the coverage file of the tree: the caller may change it."""
        if "coverage" not in _HEAD:
            _HEAD["coverage"] = (ROOT / "mcp_server" / "coverage.json").read_text(encoding="utf-8")
        return json.loads(_HEAD["coverage"])

    def problems(self, root=ROOT, document=None) -> list:
        return self.call(surface.check_hand_options, root, self.document() if document is None else document)

    def assert_tables(self, root) -> None:
        """The 61 pairs and the 7 files."""
        self.assertEqual(self.pairs(root), PAIRS_W)
        self.assertEqual(self.takers(root), TABLE_J)

    def assert_green(self, root=ROOT, document=None) -> None:
        """The 61 pairs, the 7 files and no problem."""
        self.assert_tables(root)
        self.assertEqual(self.problems(root, document), [])

    def assert_problem(self, problems: list, start: str, *items) -> None:
        """At least one problem begins with `start` in single quotes and a colon and holds every
        item."""
        hits = [text for text in problems if text.startswith(f"'{start}': ") and all(item in text for item in items)]
        self.assertTrue(hits, f"no problem of {start!r} with {items!r} among: {problems}")

    def assert_pair(self, problems: list, file: str, function: str, word: str, new=False) -> None:
        """A problem of the file that names the function and the word; with `new`, it holds the
        two fixed phrases of a pair that the section does not hold."""
        phrases = (NEEDS_CLASS, NO_NEW_WORD) if new else ()
        self.assert_problem(problems, file, f"`{function}`", f"'{word}'", *phrases)

    def assert_id(self, problems: list, identifier: str, *items) -> None:
        self.assert_problem(problems, f"runner.commands.{identifier}", *items)

    def entry(self, document: dict, file: str, function: str, word: str, value) -> dict:
        """`document` with the entry of ONE pair of the section replaced by `value`."""
        self.assertIn(word, document[SECTION]["pairs"][file][function])
        document[SECTION]["pairs"][file][function][word] = value
        return document


class OnTheTree(_Rows):
    def test_literals(self):
        """The hand-written tables agree with their own counts (no reader, no manifest)."""
        self.assertEqual(len(TABLE_W), 89)     # 85 before G7.1.2.f (four --centrifugal-* words of copy-run/edit-run); 84 before G6.5.3.b (`--auto` of cli.start_background_auto); 79 before G6.5.2.g (five words of start-study); 74 before GM.20.2.c1 (`--picture` of core/picture_json.py); 66 before GM.4.2.b (cli.job_command); 69 before GM.6.2.b (cli.mcp_command); 70 before GM.20.2.b (`--json` of converge); 72 before GM.20.2.b2 (`--sizes`, `--force` of start-study)
        self.assertEqual({file: sum(1 for pair in TABLE_W if pair[0] == file) for file in PAIRS_OF_FILE}, PAIRS_OF_FILE)
        self.assertEqual(len({(file, function) for file, function, _ in TABLE_W}), 36)     # 35 before G6.5.3.b; 34 before GM.20.2.c1
        self.assertEqual(len({word for _, _, word in TABLE_W}), 53)     # 49 before G7.1.2.f; 44 before G6.5.2.g; 40 before GM.20.2.c1 (`--picture`); 39 before GM.20.2.b2 (`--sizes`)
        self.assertEqual(sum(1 for _, _, word in TABLE_W if word == "--json"), 17)
        counts = {}
        for (file, _, _), (key, names) in TABLE_W.items():
            counts[(file, key)] = counts.get((file, key), 0) + 1
            self.assertEqual(names is None, key != P)
        self.assertEqual(counts, CLASSES_OF_FILE)
        self.assertEqual([sum(1 for key, _ in TABLE_W.values() if key == word) for word in (P, H, T)], [54, 31, 4])     # [50, 31, 4] before G7.1.2.f; [50, 30, 4] before G6.5.3.b; [45, 30, 4] before G6.5.2.g
        given = {(name, word) for (_, _, word), (key, names) in TABLE_W.items() if key == P for name in names}
        self.assertEqual(given, TABLE_H)
        self.assertEqual((len(TABLE_H), len(H1)), (75, 23))     # (67, 23) before G7.1.2.f; (62, 23) before G6.5.2.g
        self.assertLess(H1, TABLE_H)
        self.assertEqual(len({name for name, _ in TABLE_H}), 31)
        self.assertEqual({pair for pair in TABLE_H if pair[0] in TEN_IDS}, IN_TEMPLATE | NEED_REASON)
        self.assertEqual((len(IN_TEMPLATE), len(NEED_REASON)), (47, 20))     # (47, 12) before G7.1.2.f (eight --centrifugal-* pairs, no tool parameter yet); (42, 17) before G6.5.6.a (the five words of start-study became tool parameters); (42, 12) before G6.5.2.g (five words of start-study, no tool parameter yet); (39, 10) before GM.20.2.c (the five pairs of start-check);37 before GM.20.2.c1 (the two pairs of view-picture); 34 before GM.20.2.b3 (the three pairs of start-study)
        self.assertEqual((len(TABLE_J), len(FOUR_FILES)), (11, 4))     # 10 before G6.3.2.a (tools/hex_check.py)
        self.assertLess(set(FOUR_FILES), set(TABLE_J))
        self.assertEqual(set(TAKERS), set(TABLE_J))

    def test_e1(self):
        """Table W by literal: 61 pairs in 6 files, 0 more, 0 fewer."""
        pairs = self.pairs(ROOT)
        self.assertEqual(sorted(pairs - PAIRS_W), [], "pairs the reader lists and Table W does not hold")
        self.assertEqual(sorted(PAIRS_W - pairs), [], "pairs of Table W the reader does not list")
        self.assertEqual(len(pairs), 89)     # 85 before G7.1.2.f; 84 before G6.5.3.b; 79 before G6.5.2.g
        self.assertEqual({file: sum(1 for pair in pairs if pair[0] == file) for file in {pair[0] for pair in pairs}},
                         PAIRS_OF_FILE)
        self.assertEqual(len(self.files()), 124)     # 123 before G7.2.2.a (solving/local_axes_options.py); 122 before G7.2.2.b (solving/local_axes.py); 121 before G7.1.2.e (solving/centrifugal_load.py); 120 before G7.1.2.a (solving/centrifugal_options.py); 118 before G6.3.2.a (tools/hex_check.py, core/hex_check_json.py); 117 before G8.2.2.b (solving/history_options.py); 116 before G8.2.2.a (core/load_curves.py); 115 before G5.2.2.j (postprocessing/buckling_validation.py); 114 before G5.1.2.g (postprocessing/modal_validation.py); 113 before G5.1.2.c (postprocessing/modal_results.py); 112 before GM.20.2.c3 (core/check_json.py); 111 before GM.20.2.c1 (core/picture_json.py); 110 before GM.20.2.b (core/study_json.py);     # 107 before GM.4.2.b (core/job_json.py, core/run_job.py); 109 before GM.6.2.a (mcp_server/manual.py)

    def test_e2(self):
        """Table J by literal: 7 files, 4 by a literal of their own, 3 through the helper; the four
        files of the done_test are among them."""
        takers = self.takers(ROOT)
        self.assertEqual(takers, TABLE_J)
        self.assertEqual(sorted(file for file, ways in takers.items() if ways == ["own"]),
                         sorted([CLI, HELPER, RUN, CHECK, CONVERGENCE]))
        self.assertEqual(sorted(file for file, ways in takers.items() if ways == ["helper"]), sorted([PICK, RESOLVE, MESH_CLI, SETUP_RUN, VIEW, HEX_CHECK]))     # HEX_CHECK: G6.3.2.a
        for file in FOUR_FILES:
            self.assertIn(file, takers)

    def test_e3(self):
        """The gate is green; the classes by literal (31, 27, 3); the parsed entries give exactly
        Table H (36, H1 its part); the 15 pairs of the ten ids (12 in a template, 3 with a
        reason); the seven takers by literal."""
        document = self.document()
        self.assertEqual(self.problems(ROOT, document), [])
        section = document[SECTION]
        self.assertEqual(sorted(section), ["json_takers", "pairs", "reasons"])
        held = {}
        for file, functions in section["pairs"].items():
            for function, words in functions.items():
                for word, entry in words.items():
                    self.assertEqual(len(entry), 1, (file, function, word))
                    (key, value), = entry.items()
                    held[(file, function, word)] = (key, tuple(sorted(value)) if key == P else None)
        expected = {pair: (key, None if names is None else tuple(sorted(names))) for pair, (key, names) in TABLE_W.items()}
        self.assertEqual(held, expected)
        self.assertEqual([sum(1 for key, _ in held.values() if key == word) for word in (P, H, T)], [54, 31, 4])     # [50, 31, 4] before G7.1.2.f; [50, 30, 4] before G6.5.3.b; [45, 30, 4] before G6.5.2.g
        given = {(name, word) for (_, _, word), (key, names) in held.items() if key == P for name in names}
        self.assertEqual(given, TABLE_H)
        self.assertEqual(len(given), 75)     # 67 before G7.1.2.f; 62 before G6.5.2.g
        self.assertLess(H1, given)
        commands = document["runner"]["commands"]
        self.assertEqual(sorted(commands), sorted(TEN_IDS))
        self.assertEqual({pair for pair in given if pair[0] in commands}, IN_TEMPLATE | NEED_REASON)
        for name, word in sorted(IN_TEMPLATE):
            self.assertIn(word, template_words(commands[name]["argv"]), name)
        for name, word in sorted(NEED_REASON):
            self.assertNotIn(word, template_words(commands[name]["argv"]), name)
            reason = section["reasons"][name][word]
            self.assertIsInstance(reason, str)
            self.assertTrue(reason.strip(), (name, word))
        self.assertEqual({(name, word) for name, words in section["reasons"].items() for word in words}, NEED_REASON)
        form = {}
        for file, entry in section["json_takers"].items():
            self.assertEqual(len(entry), 1, file)
            self.assertIn(next(iter(entry)), ("for", "reason"), file)
            form[file] = tuple(entry["for"]) if "for" in entry else None
        self.assertEqual(form, TAKERS)
        for file in FOUR_FILES:
            self.assertIsNotNone(form[file], file)
        for file in (CLI, HELPER):
            self.assertTrue(section["json_takers"][file]["reason"].strip(), file)
        for name in ("mesh", "tag", "tagging.resolve", "run"):
            self.assertIn("--json", template_words(commands[name]["argv"]), name)

    def test_e4(self):
        """The top-level keys of the coverage document by literal, in the order of the file."""
        self.assertEqual(tuple(self.document()), TOP_LEVEL_KEYS)
        self.assertEqual(surface.SECTIONS[2], SECTION)

    def test_i1(self):
        """Import alone: a child process that imports mcp_server.surface and calls the three
        functions on the tree ends with exit code 0 and nothing on stdout or stderr, gives 61
        pairs, 7 files and no problem, and has loaded no pipeline module, no gmsh and no numpy."""
        out = self.tmp / "child.json"
        done = subprocess.run([sys.executable, "-c", CHILD, str(ROOT / "mcp_server" / "coverage.json"), str(out)],
                              cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=LIMIT)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))
        answer = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual((answer["pairs"], answer["distinct"]), (89, 89))     # (85, 85) before G7.1.2.f; (84, 84) before G6.5.3.b; (79, 79) before G6.5.2.g
        self.assertEqual(answer["takers"], sorted(TABLE_J))
        self.assertEqual(answer["problems"], [])
        self.assertIn("mcp_server", answer["loaded"])
        self.assertEqual([name for name in answer["loaded"] if name in PIPELINE], [])

    def test_kinds(self):
        """KINDS keeps its 11 items, and the fixed phrases and the names of the helper stand as
        module-level names of the reader."""
        self.assertEqual(len(surface.KINDS), 11)
        self.assertEqual((surface.NEEDS_CLASS, surface.NO_NEW_WORD), (NEEDS_CLASS, NO_NEW_WORD))
        self.assertEqual((surface.JSON_HELPER_FILE, surface.JSON_HELPER_MODULE), (HELPER, "core.json_stdout"))
        self.assertEqual(surface.MODULE_LEVEL, MODULE_LEVEL)


class Failures(_Rows):
    def test_f1(self):
        """A word added to the parser of copy-run and edit-run, two ways."""
        cases = ((TAGGED, '    tagged = {"--force": "force", "--axis": "axis", "--foo": "foo"}'),
                 (STALE, '        if editing and name in ("--allow-stale-results", "--foo"):'))
        for old, new in cases:
            with self.subTest(new=new):
                root = self.cli(self.swap_line(self.text(CLI), old, new))
                self.assertEqual(self.pairs(root), PAIRS_W | {(CLI, "_parse_copy_run_args", "--foo")})
                self.assert_pair(self.problems(root), CLI, "_parse_copy_run_args", "--foo", new=True)

    def test_f2(self):
        """A hand test of a new word inside main."""
        root = self.cli(self.above(self.text(CLI), A, '        if "--foo" in rest:\n            return 2'))
        self.assertEqual(self.pairs(root), PAIRS_W | {(CLI, "main", "--foo")})
        self.assert_pair(self.problems(root), CLI, "main", "--foo", new=True)

    def test_f3(self):
        """A new function that tests a word."""
        new = 'def _extra_words(words):\n    return "--foo" in words\n\n'
        root = self.cli(self.above(self.text(CLI), MAIN, new))
        self.assertEqual(self.pairs(root), PAIRS_W | {(CLI, "_extra_words", "--foo")})
        self.assert_pair(self.problems(root), CLI, "_extra_words", "--foo", new=True)

    def test_f4(self):
        """A new module that takes `--json` out the way tagging/pick.py does, four forms of the
        import: Table W is unchanged and Table J alone is red. Then a literal of its own: red by
        the pair and by Table J."""
        body = "def main(argv):\n    return json_stdout.without_flag(argv)\n"
        cases = (("a", "from core import json_stdout\n" + body),
                 ("b", "def main(argv):\n    from core import json_stdout as js\n    return js.without_flag(argv)\n"),
                 ("c", "from core.json_stdout import without_flag\n" + body),
                 ("d", "import core.json_stdout\n" + body))
        for label, source in cases:
            with self.subTest(case=label):
                self.assertNotIn("--json", source)
                root = self.copy(added={NEW_TOOL: source})
                self.assertEqual(self.pairs(root), PAIRS_W)
                self.assertEqual(self.takers(root), {**TABLE_J, NEW_TOOL: ["helper"]})
                problems = self.problems(root)
                self.assert_problem(problems, NEW_TOOL)
                self.assertEqual([text for text in problems if NEW_TOOL not in text], [])
        with self.subTest(case="e"):
            source = 'def main(argv):\n    return [word for word in argv if word != "--json"]\n'
            root = self.copy(added={NEW_TOOL: source})
            self.assertEqual(self.pairs(root), PAIRS_W | {(NEW_TOOL, "main", "--json")})
            self.assertEqual(self.takers(root), {**TABLE_J, NEW_TOOL: ["own"]})
            problems = self.problems(root)
            self.assert_pair(problems, NEW_TOOL, "main", "--json", new=True)
            self.assert_problem(problems, NEW_TOOL, "json_takers")

    def test_f5(self):
        """A word taken out of the code that the manifest keeps."""
        text = self.text(CLI)
        lines = text.split("\n")
        start, end = self.line_of(text, DELETE_RUN), self.line_of(text, CHECK_NAME)
        self.assertEqual(lines[start:end].count(YES), 1, f"the line does not stand exactly once in the function: {YES!r}")
        self.assertEqual(lines[:start].count(YES), 0, "the line of the function is not the first of the file")
        self.assertEqual(lines.count(YES), 2)
        at = start + lines[start:end].index(YES)
        lines[at] = '        if word == "-y":'
        root = self.cli("\n".join(lines))
        self.assertEqual(self.pairs(root), PAIRS_W - {(CLI, "_parse_delete_run_args", "--yes")})
        problems = self.problems(root)
        self.assert_pair(problems, CLI, "_parse_delete_run_args", "--yes")
        self.assertEqual([text for text in problems if NEEDS_CLASS in text], [])

    def test_f6(self):
        """The rule of the ids, on the document: a word out of a template; a reason out of the
        section; the hand-taken `--json` of a taker out of a template."""
        with self.subTest(case="a"):
            document = self.document()
            document["runner"]["commands"]["status"]["argv"].remove("--json")
            self.assert_id(self.problems(ROOT, document), "status", "'--json'", CLI, "_status_build")
        with self.subTest(case="b"):
            document = self.document()
            del document[SECTION]["reasons"]["run"]["--verbose"]
            self.assert_id(self.problems(ROOT, document), "run", "'--verbose'", RUN, "_handled")
        with self.subTest(case="c"):
            document = self.document()
            argv = document["runner"]["commands"]["mesh"]["argv"]
            self.assertEqual(argv[-1], "--json")
            del argv[-1]
            self.assert_id(self.problems(ROOT, document), "mesh", "'--json'", MESH_CLI)

    def test_f7(self):
        """A reason emptied."""
        for value in ("", " ", None):
            with self.subTest(value=value):
                document = self.document()
                document[SECTION]["reasons"]["tag"]["--tag"] = value
                self.assert_id(self.problems(ROOT, document), "tag", "'--tag'")

    def test_f8(self):
        """A class with no pair; a class that is none of the three."""
        with self.subTest(case="no pair"):
            document = self.document()
            document[SECTION]["pairs"][CLI]["main"]["--foo"] = {T: "x"}
            self.assert_pair(self.problems(ROOT, document), CLI, "main", "--foo")
        with self.subTest(case="no class"):
            document = self.entry(self.document(), CLI, "execute", "--json", {"tested": ["run"]})
            self.assert_pair(self.problems(ROOT, document), CLI, "execute", "--json")

    def test_f9(self):
        """A parsed pair that names no command; one that names a word that is no command word, no
        id and no door."""
        with self.subTest(case="no name"):
            document = self.entry(self.document(), CLI, "execute", "--json", {P: []})
            self.assert_pair(self.problems(ROOT, document), CLI, "execute", "--json")
        for names in (["frobnicate"], ["run", "frobnicate"]):
            with self.subTest(names=names):
                document = self.entry(self.document(), CLI, "execute", "--json", {P: names})
                problems = self.problems(ROOT, document)
                self.assert_pair(problems, CLI, "execute", "--json")
                self.assert_problem(problems, CLI, "`execute`", "'frobnicate'")

    def test_f10(self):
        """Table J the other way: the import taken out of a taker; a file added to the takers of
        the section that rule J does not find."""
        with self.subTest(case="import taken out"):
            text = self.swap_line(self.text(RESOLVE), RESOLVE_IMPORT, "from core import run_layout, tagging_json")
            root = self.copy({RESOLVE: text})
            self.assertEqual(self.pairs(root), PAIRS_W)
            self.assertEqual(self.takers(root), {file: ways for file, ways in TABLE_J.items() if file != RESOLVE})
            self.assert_problem(self.problems(root), RESOLVE, "json_takers")
        with self.subTest(case="file added"):
            document = self.document()
            # (tools/convergence.py stood here until GM.20.2.b made it a taker of --json.)
            document[SECTION]["json_takers"]["tools/reaction_probe.py"] = {"for": ["reaction"]}
            self.assert_problem(self.problems(ROOT, document), "tools/reaction_probe.py", "json_takers")

    def test_f11(self):
        """A new file whose bytes hold no two dashes side by side: two literals that Python joins
        are ONE node (no pre-filter on the bytes)."""
        source = 'def main(argv):\n    return "-" "-foo" in argv\n'
        self.assertNotIn("--", source)
        root = self.copy(added={"tools/new_words.py": source})
        self.assertEqual(self.pairs(root), PAIRS_W | {("tools/new_words.py", "main", "--foo")})
        self.assert_pair(self.problems(root), "tools/new_words.py", "main", "--foo", new=True)

    def test_f12(self):
        """A text that is a statement of its own is a row when its whole text is an option word."""
        root = self.cli(self.above(self.text(CLI), A, '        "--foo"'))
        self.assertEqual(self.pairs(root), PAIRS_W | {(CLI, "main", "--foo")})
        self.assert_pair(self.problems(root), CLI, "main", "--foo", new=True)

    def test_u1(self):
        """A file that cannot be parsed: each of the three functions raises the distinct error,
        whose message holds the file; never Table W without that file, never a green gate."""
        text = self.text(NAMES_FILE) + "def (\n"
        with self.assertRaises(SyntaxError):
            ast.parse(text)
        root = self.copy(unparsed={NAMES_FILE: text})
        document = self.document()
        calls = (("hand_options", lambda: surface.hand_options(root)),
                 ("json_takers", lambda: surface.json_takers(root)),
                 ("check_hand_options", lambda: surface.check_hand_options(root, document)))
        for label, function in calls:
            with self.subTest(function=label):
                with self.assertRaises(surface.SurfaceError) as raised:
                    function()
                self.assertIs(type(raised.exception), surface.SurfaceError)
                self.assertEqual(raised.exception.kind, "not parseable")
                self.assertIn(raised.exception.kind, surface.KINDS)
                self.assertIn(f"[not parseable] {NAMES_FILE}", str(raised.exception))

    def test_x1(self):
        """A function renamed: red, and the message of each new pair says that the pair needs a
        class and that no command need have gained a word."""
        new = DELETE_PROJECT.replace("_parse_delete_project_args", "_parse_delete_project_words")
        self.assertNotEqual(new, DELETE_PROJECT)
        root = self.cli(self.swap_line(self.text(CLI), DELETE_PROJECT, new))
        moved = {(CLI, "_parse_delete_project_args", word) for word in ("--yes", "--confirm-name")}
        self.assertEqual(self.pairs(root), (PAIRS_W - moved)
                         | {(CLI, "_parse_delete_project_words", word) for word in ("--yes", "--confirm-name")})
        problems = self.problems(root)
        for word in ("--yes", "--confirm-name"):
            self.assert_pair(problems, CLI, "_parse_delete_project_words", word, new=True)
            self.assert_pair(problems, CLI, "_parse_delete_project_args", word)

    def test_x2(self):
        """A word that comes to stand in a function that did not hold it."""
        new = SETUP_CALL.replace("[project_path(project)]", '[project_path(project), "--verbose"]')
        self.assertNotEqual(new, SETUP_CALL)
        root = self.cli(self.swap_line(self.text(CLI), SETUP_CALL, new))
        self.assertEqual(self.pairs(root), PAIRS_W | {(CLI, "_project_action", "--verbose")})
        self.assert_pair(self.problems(root), CLI, "_project_action", "--verbose", new=True)


class SectionForm(_Rows):
    def test_k1(self):
        """The form of an entry of `pairs`: a class value that is empty; two class keys; no key;
        an empty list of names; a text in the place of the object."""
        cases = ((CLI, "_copy_run_edits", "--validation-force", {T: ""}),
                 (CLI, "_copy_run_edits", "--validation-force", {T: " "}),
                 (CLI, "_copy_run_edits", "--validation-force", {T: None}),
                 (CLI, "mesh_json_command", "--json", {H: ""}),
                 (CLI, "execute", "--json", {P: ["run"], H: "run.py"}),
                 (CLI, "execute", "--json", {}),
                 (CLI, "execute", "--json", {P: []}),
                 (CLI, "execute", "--json", P))
        for file, function, word, value in cases:
            with self.subTest(value=value):
                document = self.entry(self.document(), file, function, word, value)
                self.assert_pair(self.problems(ROOT, document), file, function, word)

    def test_k2(self):
        """The form of an entry of `json_takers`."""
        cases = ((MESH_CLI, {}, ()), (MESH_CLI, {"for": ["mesh"], "reason": "x"}, ()), (MESH_CLI, {"for": []}, ()),
                 (MESH_CLI, {"for": ["frobnicate"]}, ("'frobnicate'",)), (CLI, {"reason": " "}, ()))
        for file, value, items in cases:
            with self.subTest(value=value):
                document = self.document()
                self.assertIn(file, document[SECTION]["json_takers"])
                document[SECTION]["json_takers"][file] = value
                self.assert_problem(self.problems(ROOT, document), file, "json_takers", *items)

    def test_k3(self):
        """The reasons, the other way: a reason for a word the template holds; a reason no pair
        and no taker gives; a reason under a name that is no id."""
        with self.subTest(case="a"):
            document = self.document()
            document[SECTION]["reasons"]["status"] = {"--json": "x"}
            self.assert_id(self.problems(ROOT, document), "status", "'--json'")
        with self.subTest(case="b"):
            document = self.document()
            document[SECTION]["reasons"]["run"]["--foo"] = "x"
            self.assert_id(self.problems(ROOT, document), "run", "'--foo'")
        with self.subTest(case="c"):
            document = self.document()
            document[SECTION]["reasons"]["frobnicate"] = {"--json": "x"}
            self.assert_problem(self.problems(ROOT, document), f"{SECTION}.reasons.frobnicate")

    def test_k4(self):
        """A function key, and a file key, of `pairs` that holds no word."""
        with self.subTest(case="function"):
            document = self.document()
            document[SECTION]["pairs"][CLI]["no_such_function"] = {}
            self.assert_problem(self.problems(ROOT, document), CLI, "`no_such_function`")
        with self.subTest(case="file"):
            document = self.document()
            document[SECTION]["pairs"]["tools/convergence.py"] = {}
            self.assert_problem(self.problems(ROOT, document), "tools/convergence.py")

    def test_k5(self):
        """The reasons of an id that are no object."""
        document = self.document()
        document[SECTION]["reasons"]["run"] = "x"
        self.assert_id(self.problems(ROOT, document), "run", "reasons")

    def test_section_parts(self):
        """`pairs`, `json_takers` or `reasons` missing or no object, the section or
        `runner.commands` missing: the SurfaceError `manifest`. An entry under them that is no
        object: a problem that names it, never an exception."""
        for part in ("pairs", "json_takers", "reasons"):
            for value in (None, [], "x", 5):
                with self.subTest(part=part, value=value):
                    document = self.document()
                    document[SECTION][part] = value
                    with self.assertRaises(surface.SurfaceError) as raised:
                        surface.check_hand_options(ROOT, document)
                    self.assertEqual(raised.exception.kind, "manifest")
                    self.assertIn(f"{SECTION}.{part}", str(raised.exception))
            with self.subTest(part=part, value="missing"):
                document = self.document()
                del document[SECTION][part]
                with self.assertRaises(surface.SurfaceError) as raised:
                    surface.check_hand_options(ROOT, document)
                self.assertEqual(raised.exception.kind, "manifest")
        for breaker in (lambda d: d.pop(SECTION), lambda d: d["runner"].pop("commands"), lambda d: d.pop("runner")):
            document = self.document()
            breaker(document)
            with self.assertRaises(surface.SurfaceError) as raised:
                surface.check_hand_options(ROOT, document)
            self.assertEqual(raised.exception.kind, "manifest")
        for value in ("x", [], None, 5):
            with self.subTest(entry=value):
                document = self.document()
                document[SECTION]["pairs"][RUN] = value
                problems = self.problems(ROOT, document)
                self.assert_problem(problems, RUN, "pairs")
                self.assert_pair(problems, RUN, "_handled", "--verbose", new=True)
                document = self.document()
                document[SECTION]["pairs"][RUN]["_handled"] = value
                problems = self.problems(ROOT, document)
                self.assert_problem(problems, RUN, "`_handled`", "pairs")
                self.assert_pair(problems, RUN, "_handled", "--verbose", new=True)
                document = self.document()
                document[SECTION]["json_takers"][RUN] = value
                self.assert_problem(self.problems(ROOT, document), RUN, "json_takers")


class StaysGreen(_Rows):
    def green(self, text: str) -> None:
        """The copy with this text of cli.py: the 61 pairs, the 7 files and no problem."""
        self.assert_green(self.cli(text))

    def test_g1(self):
        """The USAGE text: a word inside a line of it; a quoted word on a line of its own."""
        with self.subTest(case="inside a line"):
            self.green(self.swap_line(self.text(CLI), USAGE_LIST, "  fea list [--foo]             show projects and runs"))
        with self.subTest(case="a line of its own"):
            self.green(self.below(self.text(CLI), USAGE_LIST, '  "--foo"'))

    def test_g2(self):
        """A docstring that quotes a word."""
        new = ('    """Parse `fea new <name> --step PATH` ("--foo" is refused); the picker guard does not apply."""')
        self.green(self.swap_line(self.text(CLI), STEP_DOC, new))

    def test_g3(self):
        """A comment."""
        self.green(self.above(self.text(CLI), A, '        # if "--foo" in rest:'))

    def test_g4(self):
        """A longer message: one literal; two literals that Python joins."""
        for message in ('"--keep-mesh, --new-mesh and --foo cannot be combined."',
                        '"--foo" " and --new-mesh cannot be combined."'):
            with self.subTest(message=message):
                new = self.swap(COMBINED, '"--keep-mesh and --new-mesh cannot be combined."', message)
                self.green(self.swap_line(self.text(CLI), COMBINED, new))

    def test_g5(self):
        """A function moved under its own name."""
        text = self.text(CLI)
        lines = text.split("\n")
        start, end = self.line_of(text, DELETE_RUN), self.line_of(text, CHECK_NAME)
        self.assertLess(start, end)
        rest = lines[:start] + lines[end:]
        at = self.line_of("\n".join(rest), MAIN)
        moved = "\n".join(rest[:at] + lines[start:end] + rest[at:])
        self.assertGreater(moved.index(DELETE_RUN), moved.index(CHECK_NAME))
        self.green(moved)

    def test_g6(self):
        """Reformatted: a dict over three lines with single quotes; other quotes, blanks and a
        comment on the line of a test."""
        with self.subTest(case="three lines"):
            new = "    tagged = {\n        '--force': \"force\",\n        '--axis': \"axis\",}"
            self.green(self.swap_line(self.text(CLI), TAGGED, new))
        with self.subTest(case="quotes"):
            self.green(self.swap_line(self.text(CLI), A, "        if '--json'   in rest:  # the word"))

    def test_g7(self):
        """The entries of the section in reverse order."""
        document = self.document()
        before = json.dumps(document[SECTION])
        document[SECTION] = turned(document[SECTION])
        self.assertNotEqual(json.dumps(document[SECTION]), before)
        self.assertEqual(list(document[SECTION]), ["reasons", "json_takers", "pairs"])
        self.assert_green(ROOT, document)

    def test_g8(self):
        """Not walked: files under tests/."""
        with self.subTest(case="a word"):
            self.assert_green(self.copy(added={"tests/helper_words.py": 'WORD = "--foo"\n'}))
        with self.subTest(case="an import of the helper"):
            source = "from core import json_stdout\ndef main(argv):\n    return json_stdout.without_flag(argv)\n"
            self.assert_green(self.copy(added={"tests/helper_json.py": source}))

    def test_g9(self):
        """A word inside an add_argument call (the value of a keyword)."""
        new = self.swap(TARGET_NODES, "default=None", 'default="--foo"')
        self.assert_green(self.copy({MESH_CLI: self.swap_line(self.text(MESH_CLI), TARGET_NODES, new)}))

    def test_g10(self):
        """The limit of a second use, green by the done_test's letter: a word already classed in
        the function is tested once more there."""
        with self.subTest(case="the same word"):
            self.green(self.swap_line(self.text(CLI), A, '        if "--json" in rest or "--json" in argv:'))
        with self.subTest(case="untag"):
            self.green(self.swap_line(self.text(CLI), RUN_TEST, '        if "--run" in remainder or "--json" in remainder:'))

    def test_g11(self):
        """The limit of a word put together at run time: a piece of an f-string; a sum."""
        with self.subTest(case="f-string"):
            self.green(self.swap_line(self.text(CLI), FORCE_TAG, '        new_value = _finite(raw, f"--foo={tag}")'))
        with self.subTest(case="sum"):
            self.green(self.above(self.text(CLI), A, '        if "--" + "foo" in rest:\n            return 2'))

    def test_g12(self):
        """Outside the form: one dash; a word joined to its value."""
        for literal in ('"-f"', '"--foo=1"'):
            with self.subTest(literal=literal):
                self.green(self.above(self.text(CLI), A, f"        if {literal} in rest:\n            return 2"))


class Rules(_Rows):
    def test_form_rule(self):
        """The form rule on a root of one small file: which text is a word, and its function."""
        source = '''"--doc"
A = "--a"
B = "--b="
C = ("--" "c")
D = b"--bytes"
E = f"--e {A}"
F = f"--f"
G = "--g=1"
H = "-h"
I = "--"
J = "--_j"
K = "--k k"
L = " --l"
M = "--m=="
N = f"{'--n'}"
O = "--9x_y-z"
def outer(x="--default"):
    def inner():
        return "--inner"
    y = lambda: "--lambda"
    z = ["--comp" for _ in ()]
    parser.add_argument("--opt", default="--inside", help="--helped")
    parser.add_argument("--opt2").other("--chained")
    add_argument("--bare")
    group.add_argument(*["--starred"])
class Holder:
    WORD = "--class"
    def method(self):
        return "--method="
async def later():
    return "--async"
if __name__ == "__main__":
    print("--main")
'''
        expected = {(MODULE_LEVEL, "--doc"), (MODULE_LEVEL, "--a"), (MODULE_LEVEL, "--b"), (MODULE_LEVEL, "--c"),
                    (MODULE_LEVEL, "--n"), (MODULE_LEVEL, "--9x_y-z"), ("outer", "--default"),
                    ("outer.inner", "--inner"), ("outer", "--lambda"), ("outer", "--comp"), ("outer", "--chained"),
                    ("outer", "--bare"), ("Holder", "--class"), ("Holder.method", "--method"), ("later", "--async"),
                    (MODULE_LEVEL, "--main")}
        root = self.small({"sample.py": source})
        self.assertEqual(self.pairs(root), {("sample.py", function, word) for function, word in expected})
        self.assertEqual(self.takers(root), {})

    def test_rule_j(self):
        """Rule J on a small root: the forms of the import that are found, those that are not,
        and the helper file itself."""
        found = {"a.py": "from core import json_stdout\n",
                 "b.py": "def f():\n    from core import json_stdout as js\n",
                 "c.py": "import core.json_stdout\n",
                 "d.py": "import os, core.json_stdout as helper\n",
                 "e.py": "from core.json_stdout import without_flag\n",
                 "f.py": "try:\n    from core.json_stdout import *\nexcept ImportError:\n    pass\n"}
        others = {"n1.py": "from . import json_stdout\n", "n2.py": "from core import *\n",
                  "n3.py": "import json_stdout\n", "n4.py": "from core import run_layout\n",
                  "n5.py": "import core\n", "n6.py": 'NAME = "core.json_stdout"\n',
                  "n7.py": "from .core import json_stdout\n", HELPER: "from core import json_stdout\n"}
        root = self.small({**found, **others})
        self.assertEqual(self.takers(root), {file: ["helper"] for file in found})
        self.assertEqual(self.pairs(root), set())

    def test_kept_readings(self):
        """The reading of a file is kept by its bytes: what a caller does to a returned list
        reaches no later call; the same bytes under two names are read by their names; a file
        that cannot be parsed is reported under its own name each time; bytes of the same length
        give their own reading."""
        listed = self.call(surface.hand_options, ROOT)
        listed.clear()
        listed.append(("x.py", MODULE_LEVEL, "--x"))
        takers = self.takers(ROOT)
        for ways in takers.values():
            ways.append("helper")
        takers.clear()
        self.assert_tables(ROOT)
        same = 'from core import json_stdout\nFLAG = "--json"\n'
        root = self.small({"a.py": same, HELPER: same})
        self.assertEqual(self.takers(root), {"a.py": ["own", "helper"], HELPER: ["own"]})
        self.assertEqual(self.pairs(root), {("a.py", MODULE_LEVEL, "--json"), (HELPER, MODULE_LEVEL, "--json")})
        for name in ("broken_b.py", "broken_a.py", "broken_b.py"):
            with self.assertRaises(surface.SurfaceError) as raised:
                surface.hand_options(self.small({name: "def (\n"}))
            self.assertIn(f"[not parseable] {name}", str(raised.exception))
        self.assertEqual(self.pairs(self.small({"w.py": 'W = "--aa"\n'})), {("w.py", MODULE_LEVEL, "--aa")})
        self.assertEqual(self.pairs(self.small({"w.py": 'W = "--ab"\n'})), {("w.py", MODULE_LEVEL, "--ab")})
        self.assertEqual(self.pairs(self.small({"w.py": "W = '--aa'\n"})), {("w.py", MODULE_LEVEL, "--aa")})


if __name__ == "__main__":
    unittest.main()
