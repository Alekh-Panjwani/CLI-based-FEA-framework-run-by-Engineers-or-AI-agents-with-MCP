"""
The menu entry "Pre-solve check of this run's values" (Edit setup screen) wraps `fea presolve-check
<project> <run>` and nothing else. Driven here by scripted input; its printed text and exit code are
compared with the terminal command (cli.main and `python -m tools.presolve_check`) on the same project.

The tests run the real command module in a subprocess on a throw-away project (the "projects/<name>"
argument is swapped for the tmp path only so the process finds it; the module and its arguments are
otherwise exactly what the menu passed).

Run with:
    python -m unittest tests.test_presolve_check_menu -v
"""

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from tests._scripted import typed
from tests.test_presolve_check_command import BAD, GOOD, make_project

_REAL_RUN = subprocess.run          # kept before any patching of subprocess.run

WORDING = "Pre-solve check of this run's values"


class MenuEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []

    def project(self, text):
        project = make_project(self.root, text)           # <root>/proj/runs/r1
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        return project

    def real_run(self, command, **kwargs):
        """Run the real command, with cli.project_path('proj') pointed at the tmp project; record the call."""
        self.calls.append(list(command))
        swapped = [str(self.root / "proj") if a == cli.project_path("proj") else a for a in command]
        return _REAL_RUN(swapped, cwd=kwargs.get("cwd"), capture_output=True, text=True)

    def drive_setup_screen(self):
        keys = []
        outputs, codes = [], []

        def run(command, **kwargs):
            done = self.real_run(command, **kwargs)
            outputs.append(done.stdout)
            codes.append(done.returncode)
            return done

        def chooser(prompt, options, **kwargs):
            keys.append([k for k, _ in options])
            return "presolve_check" if len(keys) == 1 else None

        with mock.patch.object(cli.subprocess, "run", side_effect=run), \
                mock.patch.object(cli, "choose", side_effect=chooser), \
                redirect_stdout(io.StringIO()) as printed:
            cli.setup_menu("proj", "r1")
        return printed.getvalue(), outputs, codes

    def direct(self, *extra):
        done = _REAL_RUN([sys.executable, "-m", "tools.presolve_check",
                               str(self.root / "proj"), "r1", *extra],
                              cwd=str(cli.PROJECT_ROOT), capture_output=True, text=True)
        return done.stdout, done.returncode

    def test_entry_is_last_on_the_setup_screen_and_worded_with_what_it_does_not_check(self):
        self.project(GOOD)
        seen = []
        with mock.patch.object(cli, "choose", side_effect=lambda p, o, **k: seen.append(o) or None), \
                redirect_stdout(io.StringIO()):
            cli.setup_menu("proj", "r1")
        options = seen[0]
        self.assertEqual(options[-1][0], "presolve_check")
        label = options[-1][1]
        self.assertTrue(label.startswith(WORDING))
        for word in ("mesh", "tags", "element types", "solver", "NOT"):
            self.assertIn(word, label)
        self.assertNotIn("OK", label)
        self.assertNotIn("valid", label.lower())
        # the four entries before it keep their order
        self.assertEqual([k for k, _ in options[:-1]][-1], "edit_run")

    def test_the_menu_calls_exactly_the_command_module_with_the_run(self):
        self.project(GOOD)
        self.drive_setup_screen()
        self.assertEqual(self.calls, [[sys.executable, "-m", "tools.presolve_check", cli.project_path("proj"), "r1"]])

    def test_passing_config_menu_output_and_exit_code_equal_the_command(self):
        self.project(GOOD)
        printed, outputs, codes = self.drive_setup_screen()
        stdout, code = self.direct()
        self.assertEqual((outputs, codes), ([stdout], [code]))
        self.assertEqual(code, 0)
        self.assertIn("NOT checked", stdout)
        self.assertIn(f"$ python -m tools.presolve_check {cli._shown(cli.project_path('proj'))} r1", printed)   # the usual banner

    def test_failing_configs_menu_output_and_exit_code_equal_the_command(self):
        for name, (text, first_id) in BAD.items():
            with self.subTest(name):
                self.calls.clear()
                with tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    with mock.patch.object(cli, "PROJECTS_DIR", self.root):
                        make_project(self.root, text)
                        _, outputs, codes = self.drive_setup_screen()
                        stdout, code = self.direct()
                self.assertEqual((outputs, codes), ([stdout], [code]))
                self.assertEqual(code, 1)
                self.assertIn(f"FAILED {first_id}", stdout)

    def test_menu_equals_fea_presolve_check_through_the_cli(self):
        self.project(GOOD)
        _, menu_out, menu_codes = self.drive_setup_screen()
        self.calls.clear()
        with mock.patch.object(cli, "list_projects", return_value=["proj"]), \
                mock.patch.object(cli.subprocess, "run",
                                  side_effect=lambda c, **k: self.real_run(c, **k)), \
                redirect_stdout(io.StringIO()):
            code = cli.main(["presolve-check", "proj", "r1"])
        self.assertEqual(self.calls, [[sys.executable, "-m", "tools.presolve_check", cli.project_path("proj"), "r1"]])
        self.assertEqual(code, menu_codes[0])

    def test_scripted_typed_input_reaches_the_entry_from_the_run_screen(self):
        # the run screen -> "Edit setup" is 1; on this run (tagged, no step file) the setup screen
        # lists tags, untag, edit_run, presolve_check, so 4 is the new entry.
        self.project(GOOD)
        outputs = []
        with mock.patch.object(cli.subprocess, "run",
                               side_effect=lambda c, **k: outputs.append(self.real_run(c, **k).stdout)
                               or subprocess.CompletedProcess(c, 0)):
            with typed("1", "4", "/b", "/b") as (scripted, out):
                cli.run_menu("proj", "r1")
        self.assertEqual(len(outputs), 1)
        self.assertIn("pre-solve checks passed", outputs[0])
        self.assertEqual(scripted.remaining, [])


if __name__ == "__main__":
    unittest.main()
