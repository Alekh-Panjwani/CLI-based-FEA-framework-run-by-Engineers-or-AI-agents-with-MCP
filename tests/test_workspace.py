"""The workspace: where projects live (core/workspace.py) and how cli uses it.

FEA_WORKSPACE set to an absolute path -> <it>/projects; unset or empty -> the default next to the code
folder; relative -> refused (a value that depends on the working folder is a silent wrong result).
The menu's commands are handed the project's full path, so they work from any working folder.

Run with:
    python -m unittest tests.test_workspace -v
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import workspace

CODE_ROOT = Path(__file__).resolve().parent.parent


class WorkspaceResolutionTests(unittest.TestCase):
    def test_unset_gives_the_default_next_to_the_code_folder(self):
        self.assertEqual(workspace.projects_dir({}), CODE_ROOT.parent / "fea_workspace" / "projects")

    def test_empty_or_blank_counts_as_unset(self):
        for value in ("", "   "):
            self.assertEqual(workspace.projects_dir({"FEA_WORKSPACE": value}),
                             workspace.DEFAULT_WORKSPACE / "projects", value)

    def test_absolute_value_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(workspace.projects_dir({"FEA_WORKSPACE": tmp}), Path(tmp) / "projects")

    def test_home_shorthand_is_expanded(self):
        self.assertEqual(workspace.projects_dir({"FEA_WORKSPACE": "~/ws"}),
                         Path.home() / "ws" / "projects")

    def test_relative_value_is_refused_with_its_own_error(self):
        for value in ("ws", "./ws", "../ws"):
            with self.assertRaises(workspace.WorkspaceError) as caught:
                workspace.projects_dir({"FEA_WORKSPACE": value})
            self.assertIn("must be an absolute path", str(caught.exception))
            self.assertIn(value, str(caught.exception))

    def test_default_is_outside_the_code_folder(self):
        # the point of the change: user data never sits inside the shipped folder
        self.assertNotIn(CODE_ROOT, workspace.projects_dir({}).parents)

    def test_reads_the_real_environment_when_no_mapping_is_given(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"FEA_WORKSPACE": tmp}):
            self.assertEqual(workspace.projects_dir(), Path(tmp) / "projects")


class CliWorkspaceTests(unittest.TestCase):
    def run_cli(self, env_value, *args):
        env = dict(os.environ, FEA_NO_GUI="1")
        env.pop("FEA_WORKSPACE", None)
        if env_value is not None:
            env["FEA_WORKSPACE"] = env_value
        return subprocess.run([sys.executable, str(CODE_ROOT / "cli.py"), *args], cwd=str(CODE_ROOT),
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=120)

    def test_list_names_the_workspace_it_looked_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.run_cli(tmp, "list")
        self.assertEqual(done.returncode, 1)
        self.assertIn(f"No projects in {Path(tmp) / 'projects'}", done.stdout)

    def test_relative_workspace_stops_the_cli_with_one_clear_message(self):
        done = self.run_cli("relative/ws", "list")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FEA_WORKSPACE must be an absolute path", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_project_path_is_the_full_path_read_at_call_time(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)):
            self.assertEqual(cli.project_path("beam"), str(Path(tmp) / "beam"))

    def test_menu_commands_get_the_full_project_path(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                mock.patch.object(cli, "execute", lambda script, args: calls.append((script, args)) or 0):
            cli._project_action("proj", "geometry")
            self.assertEqual(calls, [("view.py", [str(Path(tmp) / "proj"), "--geometry"])])

    def test_echoed_command_quotes_a_path_with_a_space(self):
        self.assertEqual(cli._shown("/a b/projects/p"), '"/a b/projects/p"')
        self.assertEqual(cli._shown("r1"), "r1")


if __name__ == "__main__":
    unittest.main()
