"""
One decision, many screens: the run-picker label, the Mesh (Create/Edit) status
line, the offered mesh action, the project-menu entries, the "Run an analysis"
picker annotation and run.py's own accept/refuse must all follow from the same
mesh status (meshing.mesh_run_state.mesh_status), for every on-disk situation.

The expectations below are written out by hand from the rules, NOT computed
with the shared functions, so a change to one caller or to the shared wording
makes this fail.

Run with:
    python -m unittest tests.test_mesh_status_consistency -v
"""

import ast
import io
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from tests._scripted import typed
from tests.test_menu_unreadable_config import BROKEN, _two_run_project

SITUATIONS = ("no_state", "file_missing", "current", "stale", "unreadable")

#   situation:     (picker/status label regex,                               Run an analysis, annotation,           run.py)
TABLE = {
    "no_state":     (r"NOT BUILT$",                                           False, None,                           "refuses"),
    "file_missing": (r"NOT BUILT \(mesh file missing; was tet, 5 mm\)$",     False, None,                           "refuses"),
    "current":      (r"BUILT \(tet, 5 mm\)$",                                 True,  "",                             "accepts"),
    "stale":        (r"BUILT \(tet, 5 mm\), OUT OF DATE \(.+\)$",            True,  "   (OUT OF DATE)",             "refuses"),
    "unreadable":   (r"BUILT \(tet, 5 mm\), CANNOT CHECK \(.+\)$",           True,  "   (CANNOT CHECK - see the message above)", "refuses"),
}
# "View the mesh" follows the mesh file alone: absent only where the file is.
VIEW_OFFERED = {"no_state": False, "file_missing": False, "current": True,
                "stale": True, "unreadable": True}
ACTION = {"no_state": "Build the mesh", "file_missing": "Build the mesh",
          "current": "Edit and regenerate", "stale": "Edit and regenerate",
          "unreadable": "Edit and regenerate"}


class PastTheMeshGate(BaseException):
    """Raised in place of the first thing run.py does after its mesh checks
    (reading the tag manifest), so the test never goes on towards a solver."""


class Situation:
    def __init__(self, root: Path, name: str):
        self.proj = _two_run_project(root)
        self.name = name
        for run in ("run1", "run2"):
            run_dir = self.proj.project_dir / "runs" / run
            if name == "no_state":
                (run_dir / "mesh_state.json").unlink()
                (run_dir / "mesh.msh").unlink()
            elif name == "file_missing":
                (run_dir / "mesh.msh").unlink()
        if name == "stale":
            self.proj.write_project_config(30)
        elif name == "unreadable":
            self.proj.project_config_path.write_text(BROKEN)


class ConsistencyTests(unittest.TestCase):
    def each(self):
        """(name, situation) for every on-disk situation, each in its own
        scratch project, with cli.PROJECTS_DIR pointing at it."""
        out = []
        for name in SITUATIONS:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            out.append((name, Situation(Path(tmp.name), name)))
        return out

    def in_situation(self, situation):
        return mock.patch.object(cli, "PROJECTS_DIR", situation.proj.root)

    def lines_with(self, text, needle):
        return [line for line in text.splitlines() if needle in line]

    def test_picker_label_status_line_and_action_agree(self):
        for name, situation in self.each():
          with self.subTest(situation=name), self.in_situation(situation):
            label_re, *_ = TABLE[name]
            with typed("b") as (_, out):
                cli.mesh_menu_project("proj")
            picker = self.lines_with(out.getvalue(), "run1  ")
            self.assertEqual(len(picker), 1, out.getvalue())
            self.assertRegex(picker[0].split("run1", 1)[1].strip(), label_re)

            with typed("b") as (_, out):
                cli.mesh_menu_run("proj", "run1", mesh_run_state)
            text = out.getvalue()
            status = self.lines_with(text, "mesh state:")
            self.assertEqual(len(status), 1, text)
            self.assertRegex(status[0].split("mesh state:", 1)[1].strip(), label_re)
            # one status line only: no second line for the same run
            self.assertEqual(self.lines_with(text, "OUT OF DATE")
                             + self.lines_with(text, "CANNOT CHECK"),
                             status if re.search("OUT OF DATE|CANNOT CHECK", status[0]) else [])
            self.assertIn(ACTION[name], text)
            other = "Edit and regenerate" if ACTION[name] == "Build the mesh" else "Build the mesh"
            self.assertNotIn(other, text)

    def test_project_menu_entries_and_run_picker_follow_the_table(self):
        for name, situation in self.each():
          with self.subTest(situation=name), self.in_situation(situation):
            _, offered, annotation, _ = TABLE[name]
            seen = []

            def fake_choose(prompt, options):
                seen.append((prompt, list(options)))
                return "run" if len(seen) == 1 and offered else None

            with redirect_stdout(io.StringIO()), \
                    mock.patch.object(cli, "choose", side_effect=fake_choose), \
                    mock.patch.object(cli, "execute"):
                cli.project_menu("proj")
            labels = [label for _, label in seen[0][1]]
            self.assertEqual(any("Run an analysis" in l for l in labels), offered, labels)
            self.assertEqual(any("View the mesh" in l for l in labels),
                             VIEW_OFFERED[name], labels)
            if offered:
                picker_labels = [label for _, label in seen[1][1]] if len(seen) > 1 and \
                    seen[1][0].startswith("Which run of") else None
                if annotation:
                    self.assertTrue(all(l.endswith(annotation) for l in picker_labels),
                                    picker_labels)
                else:
                    if picker_labels is not None:
                        self.assertFalse(any("OUT OF DATE" in l or "CANNOT CHECK" in l
                                             for l in picker_labels))

    def test_run_py_agrees_with_whether_run_an_analysis_is_offered(self):
        for name, situation in self.each():
          with self.subTest(situation=name):
            _, offered, _, run_py = TABLE[name]
            with mock.patch("tagging.fingerprint.load_manifest",
                            side_effect=PastTheMeshGate), \
                    redirect_stdout(io.StringIO()):
                if run_py == "accepts":
                    with self.assertRaises(PastTheMeshGate):
                        run_module.run(project_dir=situation.proj.project_dir,
                                       run_name="run1", export_vtu=False, quiet=True)
                else:
                    with self.assertRaises(PipelineError):
                        run_module.run(project_dir=situation.proj.project_dir,
                                       run_name="run1", export_vtu=False, quiet=True)
            # A current mesh is offered and accepted; no state / missing file is
            # neither offered nor accepted; a stale or uncheckable mesh is
            # offered and then refused by run.py with its own reason.
            if run_py == "accepts":
                self.assertTrue(offered)
            if not offered:
                self.assertEqual(run_py, "refuses")


class OneStatusLineTests(unittest.TestCase):
    def test_no_screen_prints_built_next_to_a_separate_out_of_date_line(self):
        for name in SITUATIONS:
            with self.subTest(situation=name), tempfile.TemporaryDirectory() as tmp:
                situation = Situation(Path(tmp), name)
                with mock.patch.object(cli, "PROJECTS_DIR", situation.proj.root):
                    with typed("1", "b", "b") as (_, out):
                        cli.mesh_menu_project("proj")
                for line in out.getvalue().splitlines():
                    if "OUT OF DATE" in line or "CANNOT CHECK" in line:
                        self.assertRegex(line, r"BUILT \(tet, 5 mm\), ")


class NoCallerWordsItsOwnStatusTests(unittest.TestCase):
    """cli.py must not build the status words itself: it calls the shared
    label functions in meshing.mesh_run_state."""

    WORDS = re.compile(r"BUILT|OUT OF DATE|CANNOT CHECK|NO INPUT RECORD")

    def test_cli_has_no_status_wording_of_its_own(self):
        source = Path(cli.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                        and isinstance(first.value.value, str):
                    docstrings.add(id(first.value))
        offenders = [
            (node.lineno, node.value[:60])
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in docstrings and self.WORDS.search(node.value)
        ]
        self.assertEqual(offenders, [], "cli.py words a mesh status itself; "
                         "use meshing.mesh_run_state.mesh_label / picker_annotation")


if __name__ == "__main__":
    unittest.main()
