"""GM.20.2.a: `fea copy-run`, `fea rename-run` and `fea rename-project` with --json, and the MCP
tools copy_run, rename_run and rename_project.

NO solver and NO mesher is started. The workspaces are temporary folders with hand-made runs
(tests/_project_builder.py; the mesh files and result files are a few bytes written here). Rows:
  T1  each tool on a workspace leaves the same files as its terminal command on a twin workspace
      (names and sha256), and its answer names the new run or project (the REAL cli.py as a child);
  T2  copy_run with the mesh kept: the three mesh files are copied byte for byte, so the copy's
      mesh record still says hex for a hex source; and what keep_mesh false / left out does;
  T4  refused before launch (no process, nothing changed);
  T5  refused by the command, nothing changed; a second rename of a name that was renamed away;
  T6  --json: stdout is exactly ONE JSON object at exit 0 and at each refusal; status words;
      a rename that broke off (`failed`, undone true and false) is never "Nothing was renamed";
  T7  the tool table holds nineteen tools with the server's own; the three write;
  T8  a run whose lock a LIVE stand-in holds: both renames answer `locked`, nothing changed.
The words a tool hands over and the envelope of each status word go through the FAKE child of
tests/test_mcp_mesh_report_gm32b.py.

Run with:
    python -m unittest tests.test_mcp_copy_rename_gm202a -v
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout, run_rename
from mcp_server import coverage, tools

from tests import _project_builder as beam
from tests import test_run_lock_gm42a as locks
from tests.test_mcp_mesh_report_gm32b import _Case as _FakeCase

PIPELINE = Path(__file__).resolve().parents[1]
PROJECT = "beam"
CONFIG = beam.run_config_text("large_deflection")
LIMIT = 120          # PROVISIONAL (no measured basis; generous on purpose): seconds a child may take
COPY_KEYS = ["command", "status", "exit_code", "project", "run", "new_run", "run_folder", "mesh_kept",
             "mesh_note", "changes", "warning", "run_folder_left", "message"]
RENAME_RUN_KEYS = ["command", "status", "exit_code", "project", "run", "new_run", "run_folder", "undone",
                   "message"]
RENAME_PROJECT_KEYS = ["command", "status", "exit_code", "project", "new_project", "project_path", "undone",
                       "message"]
EIGHTEEN = ["list_projects", "list_geometry", "find_entity", "presolve_check", "run_summary", "reaction",
            "project_status", "list_materials", "new_project", "setup_run", "mesh_run", "render_report",
            "start_run", "run_status", "stop_run", "copy_run", "rename_run", "rename_project"]
LATER = ["edit_run", "untag",         # GM.20.2.b1 (tests/test_mcp_edit_untag_gm202b1.py)
         "start_convergence_study",   # GM.20.2.b3 (tests/test_mcp_study_tool_gm202b3.py)
         "render_picture",            # GM.20.2.c1 (tests/test_picture_door_gm202c1.py)
         "start_determinism_check"]   # GM.20.2.c (tests/test_mcp_check_tool_gm202c.py)


def tree(folder: Path) -> dict:
    """Every entry under a folder: a file by the sha256 of its bytes, a folder by its kind."""
    seen = {}
    for path in sorted(Path(folder).rglob("*")):
        key = str(path.relative_to(folder))
        seen[key] = "dir" if path.is_dir() else hashlib.sha256(path.read_bytes()).hexdigest()
    return seen


def make_workspace(root: Path) -> Path:
    """<root>/projects/beam with the run r1 (tags, hand-made result and report files, no mesh) and
    the run h1 (tags and three hand-made mesh files whose state record says hex)."""
    projects = root / "projects"
    project = beam.make_project(projects, PROJECT)
    r1 = beam.write_run_text(project, "r1", CONFIG, tags="beam")
    job = run_layout.jobname(project, "r1")
    for path in (run_layout.frd_file(run_layout.results_dir(r1), job), run_layout.report_file(r1, "r1"),
                 run_layout.pipeline_log_file(r1, "r1")):
        run_layout.ensure_parent(path).write_text(f"hand-made {path.name}\n", encoding="utf-8")
    h1 = beam.write_run_text(project, "h1", CONFIG, tags="beam")
    run_layout.mesh_dir(h1).mkdir(parents=True, exist_ok=True)
    for path in run_layout.mesh_files(h1):
        text = (json.dumps({"mesher": "hex", "hand_made": True}) if path == run_layout.mesh_state_file(h1)
                else f"hex mesh {path.name}")
        path.write_text(text + "\n", encoding="utf-8")
    return projects


def one_json(case: unittest.TestCase, text: str) -> dict:
    """stdout is exactly ONE JSON object and nothing else."""
    case.assertTrue(text.startswith("{") and text.endswith("}\n"), text)
    body = json.loads(text)
    case.assertIs(type(body), dict)
    return body


class _Workspace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="gm202a_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))
        self.ws = self.tmp / "a"
        self.projects = make_workspace(self.ws)
        self.project = self.projects / PROJECT

    def twin(self) -> Path:
        """A second workspace with the same bytes."""
        other = self.tmp / "b"
        shutil.copytree(self.ws, other)
        return other

    def fea(self, *argv):
        """cli.main in this process on the workspace: (exit code, stdout)."""
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def body(self, *argv) -> dict:
        code, out = self.fea(*argv, "--json")
        body = one_json(self, out)
        self.assertEqual(body["exit_code"], code)
        self.assertEqual(body["command"], argv[0])
        self.assertNotIn("\n", body["message"])
        return body

    def tool(self, name: str, arguments: dict, ws=None) -> dict:
        """The tool through the REAL cli.py as a child process."""
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(ws or self.ws)}):
            return tools.call(name, arguments)

    def terminal(self, ws: Path, *argv):
        return subprocess.run([sys.executable, str(PIPELINE / "cli.py"), *argv], cwd=str(PIPELINE),
                              env={**os.environ, "FEA_WORKSPACE": str(ws), "FEA_NO_GUI": "1"},
                              capture_output=True, text=True, timeout=LIMIT)


class T1Twins(_Workspace):
    def test_t1_copy_run_leaves_what_the_terminal_command_leaves(self):
        other = self.twin()
        done = self.terminal(other, "copy-run", PROJECT, "h1", "c1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        answer = self.tool("copy_run", {"project": PROJECT, "run": "h1", "new_run": "c1"})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("ok", 0, "created"), answer)
        mine, theirs = tree(self.ws), tree(other)
        record = str(run_layout.record_file(run_layout.run_root(self.project, "c1")).relative_to(self.ws))
        self.assertEqual(sorted(mine), sorted(theirs))
        self.assertEqual({k: v for k, v in mine.items() if k != record},
                         {k: v for k, v in theirs.items() if k != record})
        records = [json.loads((ws / record).read_text(encoding="utf-8")) for ws in (self.ws, other)]
        for held in records:                     # the one value two calls cannot share: the time
            held.pop("created_at")
        self.assertEqual(records[0], records[1])
        self.assertEqual((records[0]["kind"], records[0]["parent"]), ("copy", "h1"))
        data = answer["data"]
        self.assertEqual(list(data), COPY_KEYS)
        folder = str(run_layout.run_root(self.project, "c1"))
        self.assertEqual((data["project"], data["run"], data["new_run"], data["run_folder"], data["mesh_kept"]),
                         (PROJECT, "h1", "c1", folder, True))
        self.assertEqual(answer["paths"], {"run_folder": folder})
        self.assertEqual((data["changes"], data["run_folder_left"]), ([], None))

    def test_t1_rename_run_leaves_what_the_terminal_command_leaves(self):
        other = self.twin()
        done = self.terminal(other, "rename-run", PROJECT, "r1", "r2")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        before = tree(self.ws)
        answer = self.tool("rename_run", {"project": PROJECT, "run": "r1", "new_run": "r2"})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("ok", 0, "renamed"), answer)
        self.assertEqual(tree(self.ws), tree(other))
        self.assertNotEqual(tree(self.ws), before)
        data = answer["data"]
        self.assertEqual(list(data), RENAME_RUN_KEYS)
        folder = str(run_layout.run_root(self.project, "r2"))
        self.assertEqual((data["project"], data["run"], data["new_run"], data["run_folder"], data["undone"]),
                         (PROJECT, "r1", "r2", folder, None))
        self.assertTrue(os.path.isdir(folder))
        self.assertTrue(run_layout.report_file(Path(folder), "r2").is_file())    # a file name that carried the run name
        self.assertEqual(answer["paths"], {"run_folder": folder})
        # T5: a second rename of the name the first call renamed away: no such run, no process
        with mock.patch("mcp_server.runner._start_and_wait", side_effect=AssertionError("a process was started")):
            again = self.tool("rename_run", {"project": PROJECT, "run": "r1", "new_run": "r3"})
        self.assertEqual((again["status"], again["exit_code"], again["data"]), ("refused", None, {}), again)
        self.assertEqual(tree(self.ws), tree(other))

    def test_t1_rename_project_leaves_what_the_terminal_command_leaves(self):
        other = self.twin()
        done = self.terminal(other, "rename-project", PROJECT, "beam2")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        answer = self.tool("rename_project", {"project": PROJECT, "new_project": "beam2"})
        self.assertEqual((answer["status"], answer["exit_code"], answer["data"]["status"]), ("ok", 0, "renamed"), answer)
        self.assertEqual(tree(self.ws), tree(other))
        data = answer["data"]
        self.assertEqual(list(data), RENAME_PROJECT_KEYS)
        folder = str(self.projects / "beam2")
        self.assertEqual((data["project"], data["new_project"], data["project_path"]), (PROJECT, "beam2", folder))
        self.assertTrue(os.path.isdir(folder))
        self.assertFalse(os.path.lexists(self.project))
        self.assertEqual(answer["paths"], {"project_path": folder})
        # the old name is unknown to every later call
        again = self.tool("rename_project", {"project": PROJECT, "new_project": "beam3"})
        self.assertEqual((again["status"], again["exit_code"]), ("refused", None), again)
        listed = self.tool("project_status", {"project": "beam2"})
        self.assertEqual(listed["status"], "ok", listed)


class T2Mesh(_Workspace):
    def mesh_of(self, run: str) -> list:
        return [path.read_bytes() if path.is_file() else None
                for path in run_layout.mesh_files(run_layout.run_root(self.project, run))]

    def test_t2_the_mesh_kept_is_the_hex_mesh_of_the_source(self):
        body = self.body("copy-run", PROJECT, "h1", "c1", "--keep-mesh")
        self.assertEqual((body["status"], body["exit_code"], body["mesh_kept"]), ("created", 0, True), body)
        self.assertEqual(self.mesh_of("c1"), self.mesh_of("h1"))
        state = run_layout.mesh_state_file(run_layout.run_root(self.project, "c1"))
        self.assertEqual(json.loads(state.read_text(encoding="utf-8"))["mesher"], "hex")
        self.assertIs(type(body["mesh_note"]), str)
        self.assertTrue(body["mesh_note"].startswith("mesh: copied"), body["mesh_note"])

    def test_t2_without_a_flag_the_mesh_is_still_kept_and_the_body_says_so(self):
        body = self.body("copy-run", PROJECT, "h1", "c1")
        self.assertEqual((body["status"], body["mesh_kept"]), ("created", True), body)
        self.assertEqual(self.mesh_of("c1"), self.mesh_of("h1"))
        self.assertIn("mesh of the source run was copied", body["message"])

    def test_t2_new_mesh_copies_none_and_a_source_without_a_mesh_keeps_none(self):
        body = self.body("copy-run", PROJECT, "h1", "c1", "--new-mesh")
        self.assertEqual((body["status"], body["mesh_kept"]), ("created", False), body)
        self.assertEqual(self.mesh_of("c1"), [None, None, None])
        body = self.body("copy-run", PROJECT, "r1", "c2")
        self.assertEqual((body["status"], body["mesh_kept"], body["mesh_note"]),
                         ("created", False, "mesh: none (build one via Mesh)"), body)
        before = tree(self.ws)
        body = self.body("copy-run", PROJECT, "r1", "c3", "--keep-mesh")       # asked for, and there is none
        self.assertEqual((body["status"], body["exit_code"], body["mesh_kept"]), ("refused", 1, None), body)
        self.assertEqual(tree(self.ws), before)

    def test_t2_the_description_says_what_a_false_flag_does(self):
        text = tools.DESCRIPTIONS["copy_run"]
        self.assertIn("keep_mesh false or left out STILL gives a copy with the mesh", text)
        self.assertIn("data.mesh_kept", text)


class T6Json(_Workspace):
    def unchanged(self, before: dict) -> None:
        self.assertEqual(tree(self.ws), before, "a refusal changed the workspace")

    def test_t6_copy_run_one_object_on_every_path(self):
        before = tree(self.ws)
        rows = ((("copy-run", PROJECT, "r1", "h1"), "refused", 1),               # T5: a taken name
                (("copy-run", PROJECT, "r1", "H1"), "refused", 1),               # its letter-case twin
                (("copy-run", PROJECT, "nosuch", "c1"), "refused", 1),
                (("copy-run", PROJECT, "r1", "../x"), "refused", 1),
                (("copy-run", PROJECT, "r1"), "usage_error", 2),
                (("copy-run", PROJECT, "r1", "c1", "--bogus"), "usage_error", 2),
                (("copy-run", PROJECT, "r1", "c1", "--keep-mesh", "--new-mesh"), "usage_error", 2),
                (("copy-run", "bea", "r1", "c1"), "unknown_project", 1),         # a prefix is no exact name
                (("copy-run", "nosuchproject", "r1", "c1"), "unknown_project", 1),
                (("copy-run",), "unknown_project", 1))
        for argv, status, code in rows:
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), COPY_KEYS)
                self.assertEqual((body["status"], body["exit_code"]), (status, code), body)
                self.assertEqual(cli.COPY_RUN_EXIT_CODES[status], code)
                self.assertEqual((body["run_folder"], body["mesh_kept"], body["run_folder_left"]), (None, None, None))
                self.assertIn("Nothing was written", body["message"])
                self.unchanged(before)
        body = self.body("copy-run", PROJECT, "r1", "c1", "--nlgeom", "off")   # an edit the command refuses
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1), body)
        self.assertIn("requires large deflection", body["message"])
        self.unchanged(before)
        body = self.body("copy-run", PROJECT, "r1", "c1", "--force", "LOAD=-300")   # the terminal's edit options stay
        self.assertEqual((body["status"], body["exit_code"]), ("created", 0), body)
        self.assertGreaterEqual(len(body["changes"]), 1, body)
        self.assertIn("LOAD", body["changes"][0])
        self.assertTrue(os.path.isdir(body["run_folder"]))

    def test_t6_copy_run_without_json_is_text_and_a_prefix_still_resolves(self):
        code, out = self.fea("copy-run", "bea", "r1", "c1")
        self.assertEqual(code, 0, out)
        self.assertIn(f"Created run 'c1' in project '{PROJECT}': ", out)
        self.assertIn("  mesh: none (build one via Mesh)", out)
        self.assertNotIn("{", out)
        code, out = self.fea("copy-run", PROJECT, "r1", "c1")
        self.assertEqual(code, 1, out)
        self.assertTrue(out.endswith("\n  Nothing was written.\n\n"), out)

    def test_t6_copy_run_that_broke_off_says_whether_the_folder_stands(self):
        before = tree(self.ws)
        with mock.patch.object(cli, "_write_new_run_config", side_effect=OSError("disk says no")):
            body = self.body("copy-run", PROJECT, "r1", "c1")
        self.assertEqual((body["status"], body["exit_code"], body["run_folder_left"]), ("error", 1, False), body)
        self.unchanged(before)
        with mock.patch.object(cli, "_write_new_run_config", side_effect=OSError("disk says no")), \
                mock.patch.object(cli, "remove_tree"):                    # the removal does not work either
            body = self.body("copy-run", PROJECT, "r1", "c1")
        self.assertEqual((body["status"], body["exit_code"], body["run_folder_left"]), ("error", 1, True), body)
        self.assertIn("still stands", body["message"])
        self.assertNotIn("Nothing was written", body["message"])
        self.assertTrue(os.path.isdir(run_layout.run_root(self.project, "c1")))
        with mock.patch("tagging.copy_run.shutil.copy2", side_effect=OSError("disk says no")):
            body = self.body("copy-run", PROJECT, "r1", "c4")                 # the copy itself breaks off
        self.assertEqual((body["status"], body["run_folder_left"]), ("error", False), body)
        self.assertFalse(os.path.lexists(run_layout.run_root(self.project, "c4")))

    def test_t6_rename_run_one_object_on_every_path(self):
        before = tree(self.ws)
        rows = ((("rename-run", PROJECT, "r1", "h1"), "refused", 1),             # T5: a taken name
                (("rename-run", PROJECT, "r1", "r1"), "refused", 1),
                (("rename-run", PROJECT, "nosuch", "r2"), "refused", 1),
                (("rename-run", PROJECT, "r1", "a/b"), "refused", 1),
                (("rename-run", PROJECT, "r1"), "usage_error", 2),
                (("rename-run", PROJECT, "r1", "r2", "--bogus"), "usage_error", 2),
                (("rename-run", "bea", "r1", "r2"), "unknown_project", 1),
                (("rename-run", "", "r1", "r2"), "unknown_project", 1))
        for argv, status, code in rows:
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), RENAME_RUN_KEYS)
                self.assertEqual((body["status"], body["exit_code"]), (status, code), body)
                self.assertEqual(cli.RENAME_RUN_EXIT_CODES[status], code)
                self.assertEqual((body["run_folder"], body["undone"]), (None, None))
                self.assertTrue(body["message"].endswith("Nothing was renamed."), body["message"])
                self.unchanged(before)
        body = self.body("rename-run", PROJECT, "r1", "R1")                      # letter case only: the terminal allows it
        self.assertEqual((body["status"], body["new_run"]), ("renamed", "R1"), body)
        self.assertIn("R1", os.listdir(run_layout.runs_dir(self.project)))

    def test_t6_rename_project_one_object_on_every_path(self):
        beam.make_project(self.projects, "other")
        before = tree(self.ws)
        rows = ((("rename-project", PROJECT, "other"), "refused", 1),            # T5: a taken name
                (("rename-project", PROJECT, "Beam2"), "refused", 1),            # lower-case names only
                (("rename-project", PROJECT, PROJECT), "refused", 1),
                (("rename-project", PROJECT), "usage_error", 2),
                (("rename-project", PROJECT, "b2", "--bogus"), "usage_error", 2),
                (("rename-project", "bea", "b2"), "unknown_project", 1),
                (("rename-project", "nosuchproject", "b2"), "unknown_project", 1))
        for argv, status, code in rows:
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), RENAME_PROJECT_KEYS)
                self.assertEqual((body["status"], body["exit_code"]), (status, code), body)
                self.assertEqual(cli.RENAME_PROJECT_EXIT_CODES[status], code)
                self.assertEqual((body["project_path"], body["undone"]), (None, None))
                self.assertTrue(body["message"].endswith("Nothing was renamed."), body["message"])
                self.unchanged(before)
        body = self.body("rename-project", PROJECT, "beam2")
        self.assertEqual((body["status"], body["exit_code"], body["project_path"]),
                         ("renamed", 0, str(self.projects / "beam2")), body)

    def flaky(self, undo_fails: bool):
        """os.rename of core.run_rename that fails at its second call (after the first move), and,
        with undo_fails, at every later call too (so the move made cannot be taken back)."""
        real, calls = os.rename, []

        def rename(src, dst):
            calls.append(src)
            if len(calls) == 2 or (undo_fails and len(calls) > 2):
                raise OSError("disk says no")
            return real(src, dst)
        return mock.patch("core.run_rename.os.rename", side_effect=rename)

    def test_t6_a_rename_that_broke_off_is_failed_never_nothing_was_renamed(self):
        before = tree(self.ws)
        for argv, keys in ((("rename-run", PROJECT, "r1", "r2"), RENAME_RUN_KEYS),
                           (("rename-project", PROJECT, "beam2"), RENAME_PROJECT_KEYS)):
            with self.subTest(argv=argv, undone=True):
                with self.flaky(undo_fails=False):
                    body = self.body(*argv)
                self.assertEqual(list(body), keys)
                self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("failed", 1, True), body)
                self.assertIn("Every change was taken back", body["message"])
                self.assertNotIn("Nothing was renamed", body["message"])
                self.unchanged(before)
                with self.flaky(undo_fails=False):
                    code, out = self.fea(*argv)
                self.assertEqual(code, 1)
                self.assertIn("FAILED: ", out)
                self.assertIn("changes were undone", out)
                self.assertNotIn("Nothing was renamed", out)
                self.assertNotIn("REFUSED", out)
                self.unchanged(before)
        for argv in (("rename-run", PROJECT, "r1", "r2"), ("rename-project", PROJECT, "beam2")):
            with self.subTest(argv=argv, undone=False):
                before = tree(self.ws)
                with self.flaky(undo_fails=True):
                    body = self.body(*argv)
                self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("failed", 1, False), body)
                self.assertIn("UNDO FAILED", body["message"])
                self.assertIn("by hand", body["message"])
                self.assertNotIn("Nothing was renamed", body["message"])
                self.assertNotIn("changes were undone", body["message"])
                after = tree(self.ws)
                self.assertNotEqual(after, before)               # a file DOES stand under the new name
                self.assertEqual(len(set(after) - set(before)), 1, sorted(set(after) - set(before)))
                shutil.rmtree(self.ws)                           # a fresh workspace for the next row
                self.projects = make_workspace(self.ws)

    def test_t6_the_fault_carries_its_word(self):
        with self.assertRaises(run_rename.RenameRefused) as caught:
            run_rename.rename_run(self.project, "r1", "h1")
        self.assertEqual((caught.exception.status, caught.exception.undone), (run_rename.REFUSED, None))
        with self.assertRaises(run_rename.RenameRefused) as caught:
            run_rename.rename_project(self.projects, "nosuchproject", "b2")
        self.assertEqual(caught.exception.status, run_rename.UNKNOWN_PROJECT)
        self.assertEqual(set(cli.RENAME_RUN_EXIT_CODES) - {"renamed", "usage_error"},
                         {run_rename.REFUSED, run_rename.LOCKED, run_rename.FAILED, run_rename.UNKNOWN_PROJECT})
        self.assertEqual(cli.RENAME_PROJECT_EXIT_CODES, cli.RENAME_RUN_EXIT_CODES)

    # ---- round 2 (work review C-1, C-2, ruling b) ----

    def test_r2_a_config_write_that_empties_the_file_is_put_back(self):
        """C-1: the write of project_config.py empties the file and raises. `failed` with `undone`
        true only with the file's bytes as before; `undone` false when the restore fails too."""
        config = self.project / "project_config.py"
        before, held = tree(self.ws), config.read_bytes()
        self.assertGreater(len(held), 0)
        real = Path.write_text

        def breaking(restore_fails: bool):
            calls = []

            def write_text(path, text, *args, **kwargs):
                if Path(path) == config:
                    calls.append(text)
                    if len(calls) == 1 or restore_fails:
                        open(path, "w").close()              # what open("w") has done when the write fails
                        raise OSError("disk says no")
                return real(path, text, *args, **kwargs)
            return mock.patch.object(Path, "write_text", write_text)

        with breaking(restore_fails=False):
            body = self.body("rename-project", PROJECT, "beam2")
        self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("failed", 1, True), body)
        self.assertEqual(config.read_bytes(), held)
        self.unchanged(before)
        with breaking(restore_fails=True):
            body = self.body("rename-project", PROJECT, "beam2")
        self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("failed", 1, False), body)
        self.assertIn("UNDO of project_config.py FAILED", body["message"])
        self.assertNotIn("Every change was taken back", body["message"])
        self.assertNotIn("changes were undone", body["message"])
        self.assertEqual(config.read_bytes(), b"")           # the body says false, and the file IS not as before
        self.assertTrue(self.project.is_dir())

    def test_r2_an_uncaught_fault_is_one_object_under_json(self):
        """C-2: a fault that no rule of the door names gives ONE JSON object, exit 1, no new status
        word: copy-run `error` with run_folder_left, the two renames `failed` with `undone` false.
        Without --json the fault is raised as before."""
        before = tree(self.ws)
        with mock.patch.object(cli, "_parse_copy_run_args", side_effect=RuntimeError("boom")):
            body = self.body("copy-run", PROJECT, "r1", "c1")
            with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
                cli.copy_run_command(PROJECT, ["r1", "c1"])
        self.assertEqual(list(body), COPY_KEYS)
        self.assertEqual((body["status"], body["exit_code"], body["run_folder_left"]), ("error", 1, False), body)
        self.assertTrue(body["message"].startswith("UNEXPECTED ERROR: RuntimeError: boom"), body["message"])
        for argv, keys, target in ((("rename-run", PROJECT, "r1", "r2"), RENAME_RUN_KEYS, "rename_run"),
                                   (("rename-project", PROJECT, "beam2"), RENAME_PROJECT_KEYS, "rename_project")):
            with self.subTest(argv=argv), \
                    mock.patch.object(run_rename, target, side_effect=RuntimeError("boom")):
                body = self.body(*argv)
                self.assertEqual(list(body), keys)
                self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("failed", 1, False), body)
                self.assertTrue(body["message"].startswith("UNEXPECTED ERROR: RuntimeError: boom"), body["message"])
                self.assertIn("by hand", body["message"])
                self.assertNotIn("Nothing was renamed", body["message"])
                with self.assertRaises(RuntimeError):
                    self.fea(*argv)
        self.unchanged(before)
        # a run_config.py that is no Python: the real fault of the measure, nothing written
        run_layout.config_file(run_layout.run_root(self.project, "r1")).write_text("x = (\n", encoding="utf-8")
        before = tree(self.ws)
        body = self.body("copy-run", PROJECT, "r1", "c2")
        self.assertEqual((body["status"], body["exit_code"], body["run_folder_left"]), ("error", 1, False), body)
        self.assertIn("UNEXPECTED ERROR: SyntaxError", body["message"])
        self.unchanged(before)
        # a mesh check that raises after the copy stands whole: created, and the note says so
        with mock.patch("meshing.mesh_run_state.mesh_status", side_effect=RuntimeError("boom")):
            body = self.body("copy-run", PROJECT, "h1", "c3")
        self.assertEqual((body["status"], body["exit_code"], body["mesh_kept"]), ("created", 0, True), body)
        self.assertIn("cannot be checked", body["mesh_note"])
        self.assertTrue(os.path.isdir(run_layout.run_root(self.project, "c3")))

    def test_r2_a_study_manifest_of_another_run_is_refused_with_the_file_and_the_way_out(self):
        """Ruling (b): status `refused` before the first move; the message names the file and what
        to do. A manifest whose `sizes` is no list of objects is refused too (it raised)."""
        manifest = run_layout.study_manifest_file(run_layout.run_root(self.project, "r1"))
        for text, words in ((json.dumps({"run_name": "other", "sizes": []}),
                             [str(manifest), "names run 'other', not 'r1'", "fea delete-study", "run_name"]),
                            (json.dumps({"run_name": "r1", "sizes": [5]}), [str(manifest), "sizes"])):
            with self.subTest(text=text):
                run_layout.ensure_parent(manifest).write_text(text + "\n", encoding="utf-8")
                before = tree(self.ws)
                body = self.body("rename-run", PROJECT, "r1", "r2")
                self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("refused", 1, None), body)
                for word in words:
                    self.assertIn(word, body["message"])
                self.assertEqual(body["message"].lower().count("nothing was renamed"), 1, body["message"])
                self.unchanged(before)


@unittest.skipIf(sys.platform == "win32", "the identity of a process is read with ps")
class T8Locked(_Workspace):
    def setUp(self):
        super().setUp()
        self.holder = locks.child("holder_main", str(run_layout.run_root(self.project, "r1")), "run")
        self.addCleanup(locks.end, self.holder)
        line = self.holder.stdout.readline()
        if line.strip() != "HELD":
            self.fail(f"the stand-in holder did not take the lock: {line!r} {self.holder.stderr.read()}")
        self.named = f"(process {self.holder.pid} on "
        self.before = tree(self.ws)

    def test_t8_the_two_renames_answer_locked_at_the_terminal(self):
        for argv, keys in ((("rename-run", PROJECT, "r1", "r2"), RENAME_RUN_KEYS),
                           (("rename-project", PROJECT, "beam2"), RENAME_PROJECT_KEYS)):
            with self.subTest(argv=argv):
                body = self.body(*argv)
                self.assertEqual(list(body), keys)
                self.assertEqual((body["status"], body["exit_code"], body["undone"]), ("locked", 1, None), body)
                self.assertIn(self.named, body["message"])
                self.assertEqual(tree(self.ws), self.before)
                code, out = self.fea(*argv)
                self.assertEqual(code, 1)
                self.assertIn("REFUSED (locked): ", out)
                self.assertIn("Nothing was renamed.", out)
                self.assertEqual(tree(self.ws), self.before)

    def test_t8_the_two_tools_answer_locked(self):
        for name, arguments in (("rename_run", {"project": PROJECT, "run": "r1", "new_run": "r2"}),
                                ("rename_project", {"project": PROJECT, "new_project": "beam2"})):
            with self.subTest(tool=name):
                answer = self.tool(name, arguments)
                self.assertEqual((answer["status"], answer["exit_code"], answer["ok"]), ("error", 1, False), answer)
                self.assertEqual(answer["data"]["status"], "locked")
                self.assertIn(self.named, answer["data"]["message"])
                self.assertEqual(tree(self.ws), self.before)

    def test_t8_copy_run_takes_no_lock_and_another_run_is_renamed(self):
        body = self.body("copy-run", PROJECT, "r1", "c1")
        self.assertEqual(body["status"], "created", body)
        body = self.body("rename-run", PROJECT, "h1", "h2")
        self.assertEqual(body["status"], "renamed", body)


class T7ToolTable(unittest.TestCase):
    def test_t7_nineteen_tools_with_the_server_s_own_and_the_three_write(self):
        table = tools.tool_table()
        self.assertEqual(list(table), EIGHTEEN + LATER)           # with server_info: twenty-three
        self.assertEqual(tools.TOOL_ORDER, tuple(EIGHTEEN + LATER))
        self.assertEqual(tools.WRITING_TOOLS[-8:-5], ("copy_run", "rename_run", "rename_project"))     # [-7:-4] before GM.20.2.c (start_determinism_check stands last)
        self.assertEqual([table[name]["command"] for name in EIGHTEEN[-3:]],
                         ["copy-run", "rename-run", "rename-project"])
        commands = coverage.load()
        for word in ("copy-run", "rename-run", "rename-project"):
            self.assertIs(commands[word]["writes"], True)
            self.assertEqual(commands[word]["argv"][0], word)
            self.assertEqual(commands[word]["argv"][-1], "--json")
        string, flag = {"type": "string"}, {"type": "boolean"}
        self.assertEqual(table["copy_run"]["inputSchema"], {
            "type": "object",
            "properties": {"project": string, "run": string, "new_run": string, "keep_mesh": flag, "new_mesh": flag},
            "required": ["project", "run", "new_run"], "additionalProperties": False})
        self.assertEqual(table["rename_run"]["inputSchema"], {
            "type": "object", "properties": {"project": string, "run": string, "new_run": string},
            "required": ["project", "run", "new_run"], "additionalProperties": False})
        self.assertEqual(table["rename_project"]["inputSchema"], {
            "type": "object", "properties": {"project": string, "new_project": string},
            "required": ["project", "new_project"], "additionalProperties": False})
        for name in EIGHTEEN[-3:]:
            text = table[name]["description"]
            self.assertTrue(text.startswith("WRITES. "))
            self.assertIn("What it writes", text)
            self.assertNotIn("Read-only: the tool changes no file", text)
        self.assertIn("ONLY the letter case", table["rename_run"]["description"])
        self.assertIn("'locked'", table["rename_run"]["description"])
        self.assertIn("data.undone", table["rename_run"]["description"])
        self.assertIn("run_status data.result", table["rename_run"]["description"])
        self.assertIn("CHANGES THE NAME EVERY LATER CALL MUST USE", table["rename_project"]["description"])
        self.assertIn("lower-case letters, digits and underscores only", table["rename_project"]["description"])

    def test_t7_the_statuses_of_the_table_are_the_tables_of_the_commands(self):
        commands = coverage.load()
        for word, codes in (("copy-run", cli.COPY_RUN_EXIT_CODES), ("rename-run", cli.RENAME_RUN_EXIT_CODES),
                            ("rename-project", cli.RENAME_PROJECT_EXIT_CODES)):
            with self.subTest(command=word):
                statuses = commands[word]["statuses"]
                self.assertEqual({w: s["exit_code"] for w, s in statuses.items()}, codes)
                self.assertEqual([w for w, s in statuses.items() if s["envelope"] == "ok"], [next(iter(codes))])
                self.assertEqual({s["envelope"] for s in statuses.values()}, {"ok", "error"})

    def test_t7_the_words_that_still_get_no_tool(self):
        document = json.loads((PIPELINE / "mcp_server" / "coverage.json").read_text(encoding="utf-8"))
        excluded = document["manifest_commands"]["excluded"]
        for word in ("delete-run", "delete-study", "delete-project", "open-report"):     # edit-run and untag: a tool since GM.20.2.b1
            with self.subTest(word=word):
                self.assertIn(word, excluded)
                self.assertNotIn(word, document["runner"]["commands"])
        for word in ("copy-run", "rename-run", "rename-project", "edit-run", "untag"):
            self.assertNotIn(word, excluded)
        tools_of = [entry["tool"] for entry in document["runner"]["commands"].values()]
        for name in ("delete_run", "delete_study", "delete_project"):
            self.assertNotIn(name, tools_of)
            self.assertNotIn(name, tools.DESCRIPTIONS)


def planned(command: str, status: str) -> dict:
    codes = {"copy-run": cli.COPY_RUN_EXIT_CODES, "rename-run": cli.RENAME_RUN_EXIT_CODES,
             "rename-project": cli.RENAME_PROJECT_EXIT_CODES}[command]
    return {"command": command, "status": status, "exit_code": codes[status], "message": f"planned {status}"}


class FakeChildRows(_FakeCase):
    """The workspace of the fake door: project beam with the name-only runs r1 and h1."""

    def test_the_words_handed_to_the_child(self):
        base = {"project": "beam", "run": "r1", "new_run": "c1"}
        created = planned("copy-run", "created")
        self.assertEqual(self.words("copy_run", base, created), ["copy-run", "beam", "r1", "c1", "--json"])
        self.assertEqual(self.words("copy_run", dict(base, keep_mesh=True), created),
                         ["copy-run", "beam", "r1", "c1", "--keep-mesh", "--json"])
        self.assertEqual(self.words("copy_run", dict(base, new_mesh=True), created),
                         ["copy-run", "beam", "r1", "c1", "--new-mesh", "--json"])
        self.assertEqual(self.words("copy_run", dict(base, keep_mesh=False), created),
                         ["copy-run", "beam", "r1", "c1", "--json"])
        self.assertEqual(self.words("copy_run", dict(base, new_mesh=False), created),
                         ["copy-run", "beam", "r1", "c1", "--json"])
        self.assertEqual(self.words("rename_run", {"project": "beam", "run": "r1", "new_run": "r2"},
                                    planned("rename-run", "renamed")),
                         ["rename-run", "beam", "r1", "r2", "--json"])
        self.assertEqual(self.words("rename_project", {"project": "beam", "new_project": "beam2"},
                                    planned("rename-project", "renamed")),
                         ["rename-project", "beam", "beam2", "--json"])

    def test_the_envelope_of_each_status(self):
        calls = {"copy-run": ("copy_run", {"project": "beam", "run": "r1", "new_run": "c1"}),
                 "rename-run": ("rename_run", {"project": "beam", "run": "r1", "new_run": "r2"}),
                 "rename-project": ("rename_project", {"project": "beam", "new_project": "beam2"})}
        commands = coverage.load()
        count = 0
        for command, (tool, arguments) in calls.items():
            for word, spec in commands[command]["statuses"].items():
                with self.subTest(tool=tool, status=word):
                    body = planned(command, word)
                    answer, seen = self.tool(tool, arguments, {"stdout": json.dumps(body) + "\n",
                                                               "code": body["exit_code"]})
                    self.assertIsNotNone(seen)
                    self.assertEqual((answer["status"], answer["exit_code"], answer["data"]),
                                     (spec["envelope"], body["exit_code"], body), answer)
                    self.assertEqual(answer["ok"], word in ("created", "renamed"))
                    self.assertIn(f"planned {word}", answer["summary"])
                    count += 1
        self.assertEqual(count, 17)
        # a body whose word says done with another exit code is an error, never ok
        body = planned("rename-run", "renamed")
        answer, _ = self.tool("rename_run", calls["rename-run"][1], {"stdout": json.dumps(body), "code": 1})
        self.assertEqual((answer["status"], answer["ok"]), ("error", False))

    def test_t4_refused_before_launch(self):
        copy = {"project": "beam", "run": "r1", "new_run": "c1"}
        rename = {"project": "beam", "run": "r1", "new_run": "r2"}
        project = {"project": "beam", "new_project": "beam2"}
        before = locks.tree(self.workspace)
        for name in ("../x", "a/b", "", "a\nb", "-x", " c1", "c 1", "x" * 41, "..", 5, None, ["c1"], True):
            with self.subTest(new_name=name):
                self.refused("copy_run", dict(copy, new_run=name), "parameter 'new_run'")
                self.refused("rename_run", dict(rename, new_run=name), "parameter 'new_run'")
                self.refused("rename_project", dict(project, new_project=name), "parameter 'new_project'")
        for taken in ("h1", "H1", "r1", "R1"):       # a taken name, its letter-case twin, the run's own
            with self.subTest(taken=taken):
                self.refused("copy_run", dict(copy, new_run=taken), "already stands in the runs folder")
                self.refused("rename_run", dict(rename, new_run=taken), "already stands in the runs folder")
        for tool, base in (("copy_run", copy), ("rename_run", rename), ("rename_project", project)):
            with self.subTest(tool=tool):
                self.refused(tool, dict(base, allow_stale_results=True), "unknown parameter 'allow_stale_results'")
                self.refused(tool, dict(base, force={"tag": "LOAD", "value": 1}), "unknown parameter 'force'")
                self.refused(tool, dict(base, json=True), "unknown parameter 'json'")
                self.refused(tool, dict(base, project="nosuchproject"))
                self.refused(tool, dict(base, project="../beam"))
                self.refused(tool, {key: value for key, value in base.items() if key != "project"},
                             "required parameter 'project' is missing")
        self.refused("copy_run", dict(copy, keep_mesh=True, new_mesh=True), "give only one of")
        self.refused("copy_run", dict(copy, keep_mesh="true"), "parameter 'keep_mesh' must be true or false")
        self.refused("copy_run", dict(copy, run="nosuchrun"))
        self.refused("copy_run", dict(copy, run="../r1"))
        self.refused("rename_run", dict(rename, run="nosuchrun"))
        self.refused("rename_run", {"project": "beam", "run": "r1"}, "required parameter 'new_run' is missing")
        self.refused("rename_project", {"project": "beam"}, "required parameter 'new_project' is missing")
        self.refused("rename_project", dict(project, run="r1"), "unknown parameter 'run'")
        self.assertEqual(locks.tree(self.workspace), before)


if __name__ == "__main__":
    unittest.main()
