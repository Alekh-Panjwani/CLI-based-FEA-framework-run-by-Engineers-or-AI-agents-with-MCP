"""The first screen's entry "Connect an AI program (MCP)" and its one screen.

Scripted typing, headless, a scratch workspace; no solver, no mesher, no window. The only child
process of this file is `fea mcp --print-config` itself (it starts no server), whose standard
output the screen's block is compared with.

Run with:
    python -m unittest tests.test_menu_mcp_entry_gm63a -v
"""

import contextlib
import hashlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from tests._scripted import typed

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "fea"
LABEL = "Connect an AI program (MCP)"
RULE = "-" * 40
HINT = "  /b back      /q quit\n\n"
TRUST = ("The AI program can create and change projects in this workspace: connect only a program "
         "you trust.")
HEAD = f"\n{LABEL}\n{RULE}\n"


def screen_text(workspace_path: str, block: str, note: str = "") -> str:
    """The whole screen, line for line; `block` is the command's standard output as it stands."""
    return (HEAD
            + "  An AI program that supports MCP (for example Claude Desktop) can work this\n"
            "  pipeline itself: create projects, and set up, mesh, solve and report runs.\n"
            f"  Workspace: {workspace_path}\n"
            "\n"
            "  What to do: copy the block below, from the first { to the last }, into the\n"
            "  configuration of the AI program. That program then starts the pipeline's\n"
            "  server itself. Nothing is started from this menu.\n"
            "  The AI program can create and change projects in this workspace: connect\n"
            "  only a program you trust.\n"
            "\n"
            "  $ fea mcp --print-config\n"
            "\n"
            + block
            + "\n"
            + note
            + "  Not tested with an AI program yet.\n"
            "\n"
            + HINT)


class McpEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name).resolve() / "ws"
        self.projects = self.workspace / "projects"
        self.projects.mkdir(parents=True)
        self.empty = Path(tmp.name).resolve() / "empty"
        self.empty.mkdir()
        env = mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(self.workspace), "FEA_NO_GUI": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("CCX_PATH", None)
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add_projects(self, *names):
        for name in names:
            (self.projects / name / "geometry").mkdir(parents=True)
            (self.projects / name / "project_config.py").write_text(f"PROJECT_NAME='{name}'\n")

    def drive(self, *answers):
        """Type the answers at the menu; returns (text, exit code or None)."""
        code = None
        with typed(*answers) as (_, out):
            try:
                cli.interactive()
            except SystemExit as stop:
                code = stop.code
        return out.getvalue(), code

    def command_output(self) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run([str(LAUNCHER), "mcp", "--print-config"], cwd=str(self.empty), env=env,
                              capture_output=True, text=True, timeout=120)

    def listing(self) -> dict:
        return {str(p.relative_to(self.workspace)): (hashlib.sha256(p.read_bytes()).hexdigest()
                                                     if p.is_file() else "dir")
                for p in sorted(self.workspace.rglob("*"))}

    # ------------------------------------------------------------------ the first screen
    def test_first_screen_with_two_projects(self):
        self.add_projects("alpha", "beta")
        text, code = self.drive("/q")
        self.assertEqual(code, 0)
        self.assertTrue(text.endswith(
            "\nWhich project?\n" + RULE + "\n"
            f"   1. {'alpha':<24} 0 run(s)\n"
            f"   2. {'beta':<24} 0 run(s)\n"
            "   3. Create a new project\n"
            "\n"
            "  OTHERS\n"
            f"   4. {LABEL}\n"
            "\n"
            "  /q quit\n"
            "\n"), text)

    def test_first_screen_with_no_project(self):
        text, code = self.drive("/q")
        self.assertEqual(code, 0)
        self.assertTrue(text.endswith(
            "\nWhich project?\n" + RULE + "\n"
            "   1. Create a new project\n"
            "\n"
            "  OTHERS\n"
            f"   2. {LABEL}\n"
            "\n"
            "  /q quit\n"
            "\n"), text)

    def test_the_other_entries_keep_their_numbers(self):
        self.add_projects("alpha", "beta")
        calls = []
        with mock.patch.object(cli, "project_menu", lambda name: calls.append(name)), \
                mock.patch.object(cli, "step_picker_refusal", lambda: "REFUSED-FOR-THE-TEST"):
            text, _ = self.drive("1", "2", "3", "/q")
        self.assertEqual(calls, ["alpha", "beta"])
        self.assertIn("REFUSED-FOR-THE-TEST", text)
        self.assertNotIn(HEAD, text)

    # ------------------------------------------------------------------ the screen
    def test_block_equals_the_command_byte_for_byte(self):
        self.add_projects("alpha", "beta")
        text, code = self.drive("4", "/q")
        self.assertEqual(code, 0)
        done = self.command_output()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout.startswith("{\n"))
        start = text.index("  $ fea mcp --print-config\n\n") + len("  $ fea mcp --print-config\n\n")
        end = text.index("\n  Not tested with an AI program yet.\n")
        self.assertEqual(text[start:end], done.stdout)        # from column 1, byte for byte
        self.assertTrue(text.endswith(screen_text(str(self.workspace), done.stdout)), text)
        self.assertNotIn("NOTE:", text)
        self.assertIn(TRUST, " ".join(text.split()))

    def test_a_note_of_the_function_is_shown_under_the_block(self):
        with mock.patch.dict(os.environ, {"CCX_PATH": "ccx_rel"}):
            text, _ = self.drive("2", "/q")
            done = self.command_output()
        note = ("  NOTE: CCX_PATH is set to 'ccx_rel', which is no absolute path: it is printed as it "
                "is set, and a client program started elsewhere may not find the solver with it.\n")
        self.assertTrue(text.endswith(screen_text(str(self.workspace), done.stdout, note)), text)
        self.assertIn(note.strip(), done.stderr)

    def test_enter_and_back_lead_to_the_first_screen_and_quit_quits(self):
        for answer in ("", "/b", "b"):
            with self.subTest(answer=answer):
                text, code = self.drive("2", answer, "/q")
                self.assertEqual(code, 0)
                self.assertEqual(text.count("\nWhich project?\n"), 2)
                self.assertEqual(text.count(HEAD), 1)
                self.assertTrue(text.endswith(f"   2. {LABEL}\n\n  /q quit\n\n"))
        for answer in ("/q", "q"):
            with self.subTest(answer=answer):
                text, code = self.drive("2", answer, "2")
                self.assertEqual(code, 0)
                self.assertEqual(text.count("\nWhich project?\n"), 1)
                self.assertTrue(text.endswith(HINT))
        text, _ = self.drive("2", "what", "", "/q")       # no question: another word changes nothing
        self.assertEqual(text.count(HEAD), 1)
        self.assertEqual(text.count("\nWhich project?\n"), 2)

    def test_the_entry_starts_no_process_and_writes_nothing(self):
        self.add_projects("alpha")
        before = self.listing()

        def refuse(*args, **kwargs):
            raise AssertionError(f"a process was started: {args!r}")

        patches = [mock.patch.object(subprocess, "Popen", refuse), mock.patch.object(os, "system", refuse)]
        for name in ("fork", "posix_spawn", "posix_spawnp", "execv", "execve", "execvp", "startfile"):
            if hasattr(os, name):
                patches.append(mock.patch.object(os, name, refuse))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            text, code = self.drive("3", "", "3", "/q")
        self.assertEqual(code, 0)
        self.assertEqual(text.count(HEAD), 2)
        self.assertEqual(self.listing(), before)

    # ------------------------------------------------------------------ the case that must fail
    def test_without_the_launcher_the_failure_screen_and_no_block(self):
        copy = self.empty / "pipeline_copy"       # a pipeline folder whose launcher is taken away
        copy.mkdir()
        with mock.patch.object(cli, "PROJECT_ROOT", copy):
            text, code = self.drive("2", "/q")
            err = io.StringIO()
            out = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                exit_code = cli.mcp_command(["--print-config"])
        self.assertEqual(code, 0)
        self.assertEqual(exit_code, 1)
        self.assertEqual(out.getvalue(), "")
        reason = err.getvalue()
        self.assertEqual(reason.count("\n"), 1)
        self.assertIn("the launcher of this pipeline is absent", reason)
        screen = text[text.index(HEAD):]
        self.assertEqual(screen, HEAD + "  The block cannot be given:\n  " + reason + "\n" + HINT)
        for absent in ("mcpServers", "{", "$ fea", "What to do", "Not tested"):
            self.assertNotIn(absent, screen)


if __name__ == "__main__":
    unittest.main()