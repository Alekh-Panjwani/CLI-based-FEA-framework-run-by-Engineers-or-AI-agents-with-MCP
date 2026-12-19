"""`fea new <name> --step PATH`: headless STEP import by explicit path (G2.22.2.a).

Scratch projects dir via a monkeypatched cli.PROJECTS_DIR. Source files: a real file
from `STEP files/` (opened read-only, the tool under test makes the only copy) and
small temp files. Asserts exit codes AND the filesystem, not message text.

Run with:
    python -m unittest tests.test_new_step_arg -v
"""

import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli

REAL_STEP = Path(__file__).resolve().parents[2] / "STEP files" / "beam_400x20x20.step"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NewStepTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.projects = self.root / "projects"
        self.projects.mkdir()

    def run_new(self, *args, picker=None):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "_ask_for_step_file") as ask, \
                redirect_stdout(out):
            code = cli.main(["new", *args])
        ask.assert_not_called()  # --step never opens a picker (P10)
        return code

    def listing(self):
        return sorted(str(p.relative_to(self.projects)) for p in self.projects.rglob("*"))

    def test_success_copies_identical_file_and_leaves_source_alone(self):
        self.assertTrue(REAL_STEP.is_file(), REAL_STEP)
        before = (_sha(REAL_STEP), REAL_STEP.stat().st_mtime_ns)
        self.assertEqual(os.environ.get("FEA_NO_GUI"), "1")
        code = self.run_new("pj", "--step", str(REAL_STEP))
        self.assertEqual(code, 0)
        copy = self.projects / "pj" / "geometry" / REAL_STEP.name
        self.assertEqual(_sha(copy), before[0])
        self.assertEqual((_sha(REAL_STEP), REAL_STEP.stat().st_mtime_ns), before)

    def test_equals_form_and_flag_before_name(self):
        self.assertEqual(self.run_new("--step=" + str(REAL_STEP), "pa"), 0)
        self.assertTrue((self.projects / "pa" / "geometry" / REAL_STEP.name).is_file())

    def test_path_with_space_and_relative_path(self):
        spaced = self.root / "my parts" / "a part.STEP"
        spaced.parent.mkdir()
        spaced.write_bytes(b"ISO-10303-21;\n")
        self.assertEqual(self.run_new("sp", "--step", str(spaced)), 0)
        self.assertTrue((self.projects / "sp" / "geometry" / "a part.STEP").is_file())
        cwd = os.getcwd()
        os.chdir(spaced.parent)
        try:
            self.assertEqual(self.run_new("rel", "--step", "a part.STEP"), 0)
        finally:
            os.chdir(cwd)
        self.assertTrue((self.projects / "rel" / "geometry" / "a part.STEP").is_file())

    def assert_refused(self, code, expected):
        self.assertEqual(code, expected)
        self.assertEqual(self.listing(), self._listing_before)

    def test_refusals_have_distinct_codes_and_create_nothing(self):
        (self.projects / "taken").mkdir()
        txt = self.root / "part.txt"
        txt.write_text("x")
        folder = self.root / "dir.step"
        folder.mkdir()
        self._listing_before = self.listing()
        cases = {
            "missing": (["a", "--step", str(self.root / "nope.step")], cli.STEP_EXIT_MISSING),
            "suffix": (["a", "--step", str(txt)], cli.STEP_EXIT_SUFFIX),
            "folder": (["a", "--step", str(folder)], cli.STEP_EXIT_DIRECTORY),
            "taken": (["taken", "--step", str(REAL_STEP)], cli.STEP_EXIT_NAME_TAKEN),
            "bad name": (["bad/name", "--step", str(REAL_STEP)], cli.STEP_EXIT_BAD_NAME),
            "no value": (["a", "--step"], cli.STEP_EXIT_USAGE),
            "no name": (["--step", str(REAL_STEP)], cli.STEP_EXIT_USAGE),
            "extra arg": (["a", "b", "--step", str(REAL_STEP)], cli.STEP_EXIT_USAGE),
        }
        for label, (args, expected) in cases.items():
            with self.subTest(label):
                self.assert_refused(self.run_new(*args), expected)
        codes = {c for _, c in cases.values()}
        self.assertNotIn(0, codes)
        self.assertNotIn(2, codes)
        self.assertNotIn(1, codes)
        # classes other than usage each have their own number
        own = [cli.STEP_EXIT_MISSING, cli.STEP_EXIT_SUFFIX, cli.STEP_EXIT_DIRECTORY,
               cli.STEP_EXIT_NAME_TAKEN, cli.STEP_EXIT_SECOND_STEP, cli.STEP_EXIT_USAGE,
               cli.STEP_EXIT_BAD_NAME, cli.STEP_EXIT_COPY_FAILED]
        self.assertEqual(len(set(own)), len(own))

    def test_second_step_refusal_in_shared_function(self):
        geometry = self.root / "geometry"
        geometry.mkdir()
        (geometry / "first.step").write_bytes(b"x")
        outcome = cli.copy_step_into(REAL_STEP, geometry)
        self.assertEqual(outcome.code, cli.STEP_EXIT_SECOND_STEP)
        self.assertNotEqual(outcome.code, cli.STEP_EXIT_NAME_TAKEN)
        self.assertEqual(sorted(p.name for p in geometry.iterdir()), ["first.step"])

    def test_copy_failure_has_its_own_code(self):
        geometry = self.root / "geometry"
        geometry.mkdir()
        with mock.patch.object(cli.shutil, "copy2", side_effect=OSError("disk full")):
            outcome = cli.copy_step_into(REAL_STEP, geometry)
        self.assertEqual(outcome.code, cli.STEP_EXIT_COPY_FAILED)
        self.assertEqual(list(geometry.iterdir()), [])

    def test_picker_route_unchanged_refusal_still_gives_exit_zero(self):
        wrong = self.root / "x.txt"
        wrong.write_text("x")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "step_picker_refusal", return_value=None), \
                mock.patch.object(cli, "_ask_for_step_file", return_value=str(wrong)), \
                redirect_stdout(out):
            code = cli.main(["new", "viapicker"])
        self.assertEqual(code, 0)
        self.assertEqual(list((self.projects / "viapicker" / "geometry").iterdir()), [])

    def test_picker_route_copies_through_shared_function(self):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "step_picker_refusal", return_value=None), \
                mock.patch.object(cli, "_ask_for_step_file", return_value=str(REAL_STEP)), \
                redirect_stdout(out):
            self.assertEqual(cli.main(["new", "viapicker"]), 0)
        self.assertEqual(_sha(self.projects / "viapicker" / "geometry" / REAL_STEP.name),
                         _sha(REAL_STEP))

    def test_plain_new_without_step_still_refused_under_no_gui(self):
        code = None
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["new", "plain"])
        self.assertEqual(code, 2)
        self.assertEqual(self.listing(), [])

    def test_help_lists_every_step_exit_code(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["--help"]), 0)
        line_block = out.getvalue().split("fea new <n> [--step PATH]", 1)[1].split("fea run", 1)[0]
        for code in (4, 5, 6, 7, 8, 9, 10, 11):
            self.assertIn(f"{code} = ", line_block)


if __name__ == "__main__":
    unittest.main()
