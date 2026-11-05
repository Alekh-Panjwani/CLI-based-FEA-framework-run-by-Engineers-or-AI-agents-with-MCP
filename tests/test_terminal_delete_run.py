"""
`fea delete-run <project> <run> [--yes]`: the terminal route to the menu's Delete a run (slice 4 of
the terminal commands). EVERY test builds its own temporary projects folder and points
cli.PROJECTS_DIR at it, and asserts that before any --yes; the real projects folder is never
touched. Expected trees are computed here from a before-listing, not by the command. No solve.

Run with:
    python -m unittest tests.test_terminal_delete_run -v
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import fs_safety, run_layout

from tests import _windows_skips
from tests import _project_builder as beam

PROJECT = "beamdel"
LARGE = beam.run_config_text("large_deflection")


def listing(folder: Path) -> dict:
    """Every path under folder (links not followed) -> (kind, bytes or link target, mtime_ns)."""
    out = {}
    for root, dirs, files in os.walk(folder, followlinks=False):
        for name in dirs + files:
            path = Path(root) / name
            rel = str(path.relative_to(folder))
            if path.is_symlink():
                out[rel] = ("link", os.readlink(path), None)
            elif path.is_dir():
                out[rel] = ("dir", None, None)
            else:
                out[rel] = ("file", path.read_bytes(), path.stat().st_mtime_ns)
    return out


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.projects = self.base / "projects"
        self.project = beam.make_project(self.projects, PROJECT)
        self.outside = self.base / "outside"
        self.outside.mkdir()
        (self.outside / "keep.txt").write_text("sentinel")
        (self.outside / "sub").mkdir()
        (self.outside / "sub" / "deep.txt").write_text("deep sentinel")
        self.add_run("run_a")
        self.add_run("run_b")

    def add_run(self, name):
        run = beam.write_run_text(self.project, name, LARGE, tags="beam")
        (run / "results").mkdir(exist_ok=True)
        (run / "results" / "result.bin").write_bytes(b"x" * 100)
        return run

    def run_cli(self, *argv):
        # the guard of D9: the command must be pointed at the temp tree before anything runs
        self.assertTrue(str(self.projects).startswith(str(self.base)))
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["delete-run", *argv])
        return code, out.getvalue()

    def whole(self):
        return listing(self.base)

    def assertRefused(self, *argv, text=None):
        before = self.whole()
        code, out = self.run_cli(*argv)
        self.assertEqual(code, 1, out)
        self.assertIn("REFUSED", out)
        if text:
            self.assertIn(text, out)
        self.assertEqual(self.whole(), before)
        return out


class ParserTests(_Base):
    def test_usage_errors_exit_2_and_delete_nothing(self):
        for argv in [(), (PROJECT,), (PROJECT, "run_a", "extra"), (PROJECT, "run_a", "-y"),
                     (PROJECT, "run_a", "--yes=1"), (PROJECT, "run_a", "--force"),
                     (PROJECT, "run_a", "--keep-mesh"), (PROJECT, "run_a", "--yes", "--yes"),
                     ("--yes", "--yes", PROJECT, "run_a")]:
            before = self.whole()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 2, (argv, out))
            self.assertIn("Usage:", out)
            self.assertEqual(self.whole(), before, argv)

    def test_yes_before_or_after_positionals(self):
        for argv in [("--yes", PROJECT, "run_a"), (PROJECT, "--yes", "run_a"),
                     (PROJECT, "run_a", "--yes")]:
            self.setUp()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 0, out)
            self.assertFalse((self.project / "runs" / "run_a").exists())
            self.assertTrue((self.project / "runs" / "run_b").exists())


class DryRunTests(_Base):
    def test_dry_run_changes_nothing_and_prints_plan(self):
        before = self.whole()
        code, out = self.run_cli(PROJECT, "run_a")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), before)  # bytes and mtimes
        self.assertIn("DRY RUN", out)
        self.assertIn(str(self.project / "runs" / "run_a"), out)
        self.assertIn(f"fea delete-run {PROJECT} run_a --yes", out)
        self.assertNotIn("Deleted", out)
        files = sum(1 for v in listing(self.project / "runs" / "run_a").values()
                    if v[0] == "file")
        size = sum(len(v[1]) for v in listing(self.project / "runs" / "run_a").values()
                   if v[0] == "file")
        self.assertIn(f"{files} file(s)", out)
        self.assertIn(f"{size} bytes", out)
        self.assertIn("sequence number", out)
        self.assertIn("default tag source", out)

    def test_dry_run_refused_case_exits_1(self):
        self.assertRefused(PROJECT, "nope")

    def test_substring_project_is_resolved_and_echoed(self):
        code, out = self.run_cli("eamde", "run_a")
        self.assertEqual(code, 0, out)
        self.assertIn(f"Project '{PROJECT}'", out)


class DeleteTests(_Base):
    def test_yes_deletes_only_the_run(self):
        before = self.whole()
        target = self.project / "runs" / "run_a"
        expected = {k: v for k, v in before.items()
                    if not (k == str(target.relative_to(self.base))
                            or k.startswith(str(target.relative_to(self.base)) + os.sep))}
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), expected)
        self.assertIn("Deleted run 'run_a'", out)
        self.assertIn(str(target), out)

    def test_other_run_byte_identical(self):
        other = self.project / "runs" / "run_b"
        before = listing(other)
        self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(listing(other), before)

    def test_parity_with_menu(self):
        # the menu on an identical second tree, scripted "y"
        before = self.whole()
        self.run_cli(PROJECT, "run_a", "--yes")
        after_command = self.whole()
        self.setUp()
        self.assertEqual(self.whole().keys(), before.keys())
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "choose", return_value="run_a"), \
                mock.patch.object(cli.prompts, "ask_yes_no", return_value=True), \
                redirect_stdout(out):
            cli.delete_run_menu(PROJECT)
        self.assertEqual(set(self.whole()), set(after_command))

    def test_mutant_allowed_root_is_passed(self):
        with mock.patch.object(cli, "remove_tree", wraps=fs_safety.remove_tree) as spy:
            self.run_cli(PROJECT, "run_a", "--yes")
        spy.assert_called_once()
        self.assertEqual(spy.call_args.kwargs["allowed_root"], self.project / "runs")

    def test_dry_run_never_calls_remove_tree(self):
        with mock.patch.object(cli, "remove_tree") as spy:
            self.run_cli(PROJECT, "run_a")
        spy.assert_not_called()

    def test_refusal_never_calls_remove_tree_with_yes(self):
        with mock.patch.object(cli, "remove_tree") as spy:
            self.run_cli(PROJECT, "nope", "--yes")
            self.run_cli(PROJECT, "..", "--yes")
        spy.assert_not_called()


class FailureTests(_Base):
    def test_failure_lists_remains_and_is_last_line(self):
        from core.logging_setup import PipelineError
        with mock.patch.object(cli, "remove_tree",
                               side_effect=PipelineError("Could not delete 'x'.")):
            code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 1)
        self.assertNotIn("Deleted run", out)
        lines = [line for line in out.strip().splitlines() if line.strip()]
        self.assertIn("FAILED", lines[-1])
        self.assertIn("What remains", out)
        self.assertIn("run_config.py", out)
        self.assertTrue((self.project / "runs" / "run_a").exists())


class RefusalTests(_Base):
    def test_unknown_run_and_project(self):
        self.assertRefused(PROJECT, "nope")
        before = self.whole()
        with self.assertRaises(SystemExit):
            self.run_cli("zzzzz", "run_a")
        self.assertEqual(self.whole(), before)

    def test_bad_names(self):
        for name in ["", " ", ".", "..", "../run_b", "run_a/", "/run_a", "a/b", "run_a\\x",
                     "~", "~/run_a", "../../outside", str(self.outside), "run_a/10mm",
                     "C:\\x", "a/../b"]:
            self.assertRefused(PROJECT, name, "--yes")
            self.assertRefused(PROJECT, name)

    def test_case_insensitive_collision(self):
        self.assertRefused(PROJECT, "RUN_A", "--yes")
        self.assertTrue((self.project / "runs" / "run_a").exists())

    def test_children_refused_with_menu_hint(self):
        run = self.project / "runs" / "run_a"
        child = run_layout.study_dir(run) / "10mm"
        child.mkdir(parents=True)
        (child / "run_config.py").write_text(LARGE)
        out = self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertIn("Delete study", out)
        self.assertRefused(PROJECT, "run_a")

    @_windows_skips.skip_without_symlinks
    def test_run_folder_symlink_refused(self):
        link = self.project / "runs" / "run_l"
        link.symlink_to(self.outside, target_is_directory=True)
        (self.outside / "run_config.py").write_text("x")
        self.assertRefused(PROJECT, "run_l", "--yes")
        self.assertEqual((self.outside / "keep.txt").read_text(), "sentinel")

    @_windows_skips.skip_without_symlinks
    def test_symlinks_inside_run_not_followed(self):
        run = self.project / "runs" / "run_a"
        (run / "linkdir").symlink_to(self.outside, target_is_directory=True)
        (run / "linkfile").symlink_to(self.outside / "keep.txt")
        outside_before = listing(self.outside)
        code, out = self.run_cli(PROJECT, "run_a")
        self.assertEqual(code, 0)
        self.assertIn("2 link(s)", out)
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertFalse(run.exists())
        self.assertEqual(listing(self.outside), outside_before)

    @_windows_skips.skip_without_symlinks
    def test_runs_folder_symlink_refused(self):
        real = self.base / "real_runs"
        (self.project / "runs").rename(real)
        (self.project / "runs").symlink_to(real, target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertTrue((real / "run_a" / "run_config.py").exists())
        self.assertRefused(PROJECT, "run_a")


class DocsTests(unittest.TestCase):
    def test_usage_and_docstring_list_it(self):
        self.assertIn("fea delete-run", cli.USAGE)
        self.assertIn("fea delete-run", cli.__doc__)


if __name__ == "__main__":
    unittest.main()
