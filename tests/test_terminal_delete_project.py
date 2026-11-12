"""
`fea delete-project <project> [--yes] [--confirm-name NAME]`: the terminal route to the menu's Delete
this project. EVERY test builds its own temporary projects folder and points cli.PROJECTS_DIR at it,
and asserts that before any --yes; the real projects folder is never touched. Expected trees are
computed here from a before-listing, not by the command. No solve.

Run with:
    python -m unittest tests.test_terminal_delete_project -v
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import fs_safety
from core.logging_setup import PipelineError

from tests import _windows_skips
from tests import _project_builder as beam

PROJECT = "beamdel"
OTHER = "beamother"
LARGE = beam.run_config_text("large_deflection")
REAL_PROJECTS = Path(cli.__file__).resolve().parent / "projects"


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


def shape(folder: Path) -> dict:
    """listing() without mtimes (a parent folder's own entries change when a child is removed)."""
    return {k: (v[0], v[1]) for k, v in listing(folder).items()}


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.projects = self.base / "projects"
        self.project = beam.make_project(self.projects, PROJECT)
        self.other = beam.make_project(self.projects, OTHER)
        self.outside = self.base / "outside"
        self.outside.mkdir()
        (self.outside / "keep.txt").write_text("sentinel")
        (self.outside / "sub").mkdir()
        (self.outside / "sub" / "deep.txt").write_text("deep sentinel")
        self.add_run(self.project, "run_a")
        self.add_run(self.project, "run_b")
        self.add_run(self.other, "run_a")

    def add_run(self, project, name):
        run = beam.write_run_text(project, name, LARGE, tags="beam")
        (run / "results").mkdir(exist_ok=True)
        (run / "results" / "result.bin").write_bytes(b"x" * 100)
        return run

    def run_cli(self, *argv, projects=None):
        # the guard of D9/N-14: the command must be pointed at the temp tree before anything runs
        projects = self.projects if projects is None else projects
        self.assertTrue(str(projects).startswith(str(self.base)))
        self.assertFalse(str(projects).startswith(str(REAL_PROJECTS)))
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", projects), redirect_stdout(out):
            code = cli.main(["delete-project", *argv])
        return code, out.getvalue()

    def whole(self):
        return listing(self.base)

    def assertRefused(self, *argv, text=None, projects=None):
        before = self.whole()
        code, out = self.run_cli(*argv, projects=projects)
        self.assertEqual(code, 1, out)
        self.assertIn("REFUSED", out)
        self.assertNotIn("Deleted", out)
        if text:
            self.assertIn(text, out)
        self.assertEqual(self.whole(), before)
        return out

    def yes(self, name=PROJECT):
        return (name, "--yes", "--confirm-name", name)


class SafetyGuardTests(_Base):
    def test_tests_point_under_temp_dir(self):
        self.assertTrue(str(self.projects).startswith(str(self.base)))
        self.assertNotEqual(self.projects, REAL_PROJECTS)


class ParserTests(_Base):
    def test_usage_errors_exit_2_and_delete_nothing(self):
        for argv in [(), (PROJECT, OTHER), (PROJECT, "-y"), (PROJECT, "--yes=1"),
                     (PROJECT, "--force"), (PROJECT, "--yes", "--yes"),
                     (PROJECT, "--confirm-name"), (PROJECT, "--confirm-name=" + PROJECT),
                     (PROJECT, "--confirm-name", PROJECT, "--confirm-name", PROJECT),
                     ("--yes", "--confirm-name", PROJECT), (PROJECT, "--json")]:
            before = self.whole()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 2, (argv, out))
            self.assertIn("Usage:", out)
            self.assertEqual(self.whole(), before, argv)

    def test_option_order_free(self):
        for argv in [("--yes", "--confirm-name", PROJECT, PROJECT),
                     ("--confirm-name", PROJECT, PROJECT, "--yes"),
                     (PROJECT, "--confirm-name", PROJECT, "--yes")]:
            self.setUp()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 0, out)
            self.assertFalse(self.project.exists())
            self.assertTrue(self.other.exists())


class DryRunTests(_Base):
    def test_dry_run_changes_nothing_and_prints_plan(self):
        before = self.whole()
        code, out = self.run_cli(PROJECT)
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), before)  # bytes and mtimes, whole tree
        self.assertIn("DRY RUN", out)
        self.assertIn(str(self.project), out)
        self.assertIn(f"fea delete-project {PROJECT} --yes --confirm-name {PROJECT}", out)
        self.assertNotIn("Deleted", out)
        mine = listing(self.project)
        files = sum(1 for v in mine.values() if v[0] == "file")
        folders = sum(1 for v in mine.values() if v[0] == "dir")
        size = sum(len(v[1]) for v in mine.values() if v[0] == "file")
        self.assertIn(f"{files} file(s)", out)
        self.assertIn(f"{folders} folder(s)", out)
        self.assertIn(f"{size} bytes", out)
        self.assertIn("It holds 2 run(s)", out)
        self.assertIn("cannot be detected", out)
        self.assertIn("project_config.py", out)

    def test_dry_run_and_delete_print_open_files_warning(self):
        code, out = self.run_cli(PROJECT)
        self.assertEqual(code, 0)
        self.assertIn(fs_safety.open_files_warning(), out)
        code, out = self.run_cli(*self.yes())
        self.assertIn(fs_safety.open_files_warning(), out)

    def test_dry_run_counts_convergence_children_and_says_so(self):
        run = self.project / "runs" / "run_a"
        study = run / "studies" / "convergence"
        for size in ("8mm", "4mm"):
            (study / size).mkdir(parents=True)
            (study / size / "run_config.py").write_text(LARGE)
        before = self.whole()
        code, out = self.run_cli(PROJECT)
        self.assertEqual(code, 0, out)
        self.assertIn("2 convergence-study size run(s) in 1 run(s)", out)
        self.assertIn("removed with it", out)
        self.assertEqual(self.whole(), before)

    def test_confirm_name_without_yes_is_still_a_dry_run(self):
        before = self.whole()
        code, out = self.run_cli(PROJECT, "--confirm-name", PROJECT)
        self.assertEqual(code, 0, out)
        self.assertIn("DRY RUN", out)
        self.assertNotIn("Deleted", out)
        self.assertEqual(self.whole(), before)

    def test_confirm_name_mismatch_without_yes_is_a_dry_run_with_a_note(self):
        before = self.whole()
        code, out = self.run_cli(PROJECT, "--confirm-name", "wrong")
        self.assertEqual(code, 0, out)
        self.assertIn("does not match", out)
        self.assertEqual(self.whole(), before)

    def test_dry_run_of_refused_case_exits_1(self):
        self.assertRefused("nope")


class ConfirmNameTests(_Base):
    def test_yes_without_confirm_name_refused(self):
        out = self.assertRefused(PROJECT, "--yes")
        self.assertIn("needs --confirm-name", out)

    def test_mismatch_refused(self):
        for wrong in ("", "wrong", PROJECT[:-1], PROJECT + "x", " " + PROJECT, PROJECT + " ",
                      OTHER):
            self.assertRefused(PROJECT, "--yes", "--confirm-name", wrong)

    def test_different_case_refused(self):
        self.assertRefused(PROJECT, "--yes", "--confirm-name", PROJECT.upper())
        self.assertRefused(PROJECT, "--yes", "--confirm-name", PROJECT.capitalize())


class DeleteTests(_Base):
    def test_yes_with_name_deletes_only_that_project(self):
        survivors = shape(self.other)
        outside = listing(self.outside)
        other_listing = listing(self.other)
        code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertIn("Deleted project", out)
        self.assertFalse(self.project.exists())
        self.assertEqual(sorted(p.name for p in self.projects.iterdir()), [OTHER])
        self.assertEqual(shape(self.other), survivors)
        self.assertEqual(listing(self.other), other_listing)  # bytes and mtimes
        self.assertEqual(listing(self.outside), outside)
        code, out = self.run_cli("--yes", "--confirm-name", PROJECT, PROJECT)  # already gone
        self.assertEqual(code, 1)
        self.assertIn("REFUSED", out)

    def test_list_still_works_after_delete(self):
        self.run_cli(*self.yes())
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects):
            self.assertEqual(cli.list_projects(), [OTHER])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main(["list"]), 0)
        self.assertIn(OTHER, out.getvalue())
        self.assertNotIn(PROJECT, out.getvalue())

    def test_allowed_root_is_the_projects_folder(self):
        real = cli.remove_tree
        calls = []

        def spy(path, **kwargs):
            calls.append((Path(path), kwargs))
            return real(path, **kwargs)

        with mock.patch.object(cli, "remove_tree", spy):
            code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], self.projects / PROJECT)
        self.assertEqual(Path(calls[0][1]["allowed_root"]), self.projects)
        self.assertNotIn("best_effort", calls[0][1])

    def test_reads_projects_dir_at_call_time(self):
        elsewhere = self.base / "elsewhere"
        beam.make_project(elsewhere, PROJECT)
        code, out = self.run_cli(*self.yes(), projects=elsewhere)
        self.assertEqual(code, 0, out)
        self.assertFalse((elsewhere / PROJECT).exists())
        self.assertTrue(self.project.exists())

    def test_parity_with_menu(self):
        """The tree left by the command equals the tree left by delete_project_menu."""
        menu_base = self.base.parent / (self.base.name + "_menu_twin")
        import shutil
        shutil.copytree(self.projects, menu_base / "projects", symlinks=True)
        self.addCleanup(shutil.rmtree, menu_base, True)
        menu_projects = menu_base / "projects"
        self.assertTrue(str(menu_projects).startswith(str(menu_base)))
        with mock.patch.object(cli, "PROJECTS_DIR", menu_projects), \
                mock.patch.object(cli.prompts, "ask_text", return_value=PROJECT), \
                redirect_stdout(io.StringIO()):
            self.assertTrue(cli.delete_project_menu(PROJECT))
        code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertEqual(shape(self.projects), shape(menu_projects))
        self.assertEqual(sorted(p.name for p in menu_projects.iterdir()), [OTHER])


class RefusalTests(_Base):
    """Each refusal is its own test, an outside sentinel (the whole base tree) before and after."""

    def _refuse_word(self, word):
        before = self.whole()
        for argv in [(word,), (word, "--yes", "--confirm-name", word)]:
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 1, (argv, out))
            self.assertIn("REFUSED", out)
            self.assertNotIn("Deleted", out)
            self.assertEqual(self.whole(), before, argv)

    def test_empty_word_with_one_project_only(self):
        # resolve_project would match the lone project for "" (startswith); this command must not
        import shutil
        shutil.rmtree(self.other)
        self.assertEqual(cli.list_projects.__name__, "list_projects")
        self._refuse_word("")
        self.assertTrue(self.project.exists())

    def test_blank_word(self):
        self._refuse_word("   ")

    def test_dot(self):
        self._refuse_word(".")

    def test_slash(self):
        self._refuse_word("/")

    def test_dotdot(self):
        self._refuse_word("..")

    def test_path_separator_forms(self):
        for word in (f"{PROJECT}/", f"projects/{PROJECT}", str(self.project), "a/b",
                     "..\\x", f"{PROJECT}\\", "~", "~/x", "C:\\x", "/etc", "a\x00b"):
            self._refuse_word(word)

    def test_dotdot_to_other_project(self):
        self._refuse_word(f"../projects/{OTHER}")

    def test_exact_name_only_prefix_refused(self):
        out = self.assertRefused(PROJECT[:-2])
        self.assertIn("No project is named exactly", out)
        self.assertRefused(PROJECT[:-2], "--yes", "--confirm-name", PROJECT[:-2])

    def test_exact_name_only_substring_refused(self):
        self.assertRefused(PROJECT[2:])
        self.assertRefused(PROJECT[2:], "--yes", "--confirm-name", PROJECT[2:])

    def test_ambiguous_prefix_refused(self):
        self.assertRefused("beam")

    def test_case_variant_name_refused(self):
        # a case-insensitive file system (macOS default) would let "BEAMDEL" reach the folder
        self.assertRefused(PROJECT.upper())
        self.assertRefused(PROJECT.upper(), "--yes", "--confirm-name", PROJECT.upper())

    def test_folder_without_project_config_is_no_project(self):
        (self.project / "project_config.py").unlink()
        out = self.assertRefused(PROJECT, "--yes", "--confirm-name", PROJECT)
        self.assertIn("project_config.py", out)
        self.assertRefused(PROJECT)

    def test_name_not_a_folder_refused(self):
        (self.projects / "afile").write_text("x")
        self.assertRefused("afile", "--yes", "--confirm-name", "afile")

    @_windows_skips.skip_without_symlinks
    def test_projects_folder_a_symlink_refused(self):
        link = self.base / "projects_link"
        link.symlink_to(self.projects, target_is_directory=True)
        self.assertRefused(*self.yes(), projects=link)
        self.assertRefused(PROJECT, projects=link)

    @_windows_skips.skip_without_symlinks
    def test_project_folder_a_symlink_refused(self):
        real = self.base / "elsewhere" / "realproj"
        beam.make_project(self.base / "elsewhere", "realproj")
        link = self.projects / "linkproj"
        link.symlink_to(real, target_is_directory=True)
        self.assertTrue((link / "project_config.py").is_file())
        out = self.assertRefused("linkproj", "--yes", "--confirm-name", "linkproj")
        self.assertIn("symbolic link", out)
        self.assertTrue(link.is_symlink())
        self.assertTrue((real / "project_config.py").is_file())

    def test_remove_tree_failure_is_not_reported_as_deleted(self):
        outside = listing(self.outside)
        other = listing(self.other)

        def partial(path, **kwargs):
            (Path(path) / "runs" / "run_a" / "run_config.py").unlink()
            raise PipelineError("Could not delete (simulated): a file is held open.")

        with mock.patch.object(cli, "remove_tree", partial):
            code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 1, out)
        self.assertNotIn("Deleted", out)
        self.assertIn("FAILED", out)
        self.assertIn("NOT fully deleted", out)
        self.assertIn("What remains", out)
        self.assertTrue(out.rstrip().splitlines()[-1].startswith("  FAILED"))
        self.assertTrue(self.project.exists())
        self.assertEqual(listing(self.other), other)
        self.assertEqual(listing(self.outside), outside)

    def test_silent_remove_tree_is_not_reported_as_deleted(self):
        with mock.patch.object(cli, "remove_tree", lambda *a, **k: []):
            code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 1, out)
        self.assertNotIn("Deleted", out)
        self.assertIn("still there", out)

    def test_sibling_missing_after_delete_is_not_reported_as_deleted(self):
        import shutil

        def wrong(path, **kwargs):
            shutil.rmtree(path)
            shutil.rmtree(self.other)  # a delete that also takes a sibling
            return []

        with mock.patch.object(cli, "remove_tree", wrong):
            code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 1, out)
        self.assertNotIn("Deleted", out)
        self.assertIn("FAILED", out)


class SymlinkInsideTests(_Base):
    """Links inside the project are removed as links; their targets outside stay untouched."""

    def _expected_outside(self):
        return listing(self.outside)

    @_windows_skips.skip_without_symlinks
    def test_links_inside_project_leave_outside_intact(self):
        run = self.project / "runs" / "run_a"
        (run / "linkdir").symlink_to(self.outside, target_is_directory=True)
        (run / "linkfile").symlink_to(self.outside / "keep.txt")
        (self.project / "geometry" / "stepfolder").symlink_to(
            self.outside, target_is_directory=True)
        outside = self._expected_outside()
        before_other = listing(self.other)
        code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertFalse(self.project.exists())
        self.assertEqual(listing(self.outside), outside)
        self.assertEqual(listing(self.other), before_other)

    @_windows_skips.skip_without_symlinks
    def test_runs_folder_a_symlink_leaves_target_intact(self):
        import shutil
        real_runs = self.base / "real_runs"
        shutil.move(str(self.project / "runs"), str(real_runs))
        (self.project / "runs").symlink_to(real_runs, target_is_directory=True)
        outside = listing(real_runs)
        code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertFalse(self.project.exists())
        self.assertEqual(listing(real_runs), outside)  # the target of the link survives

    @_windows_skips.skip_without_symlinks
    def test_a_run_folder_a_symlink_leaves_target_intact(self):
        import shutil
        real_run = self.base / "real_run"
        shutil.move(str(self.project / "runs" / "run_a"), str(real_run))
        (self.project / "runs" / "run_a").symlink_to(real_run, target_is_directory=True)
        outside = listing(real_run)
        code, out = self.run_cli(*self.yes())
        self.assertEqual(code, 0, out)
        self.assertFalse(self.project.exists())
        self.assertEqual(listing(real_run), outside)

    @_windows_skips.skip_without_symlinks
    def test_counts_do_not_follow_links(self):
        big = self.base / "big"
        big.mkdir()
        for index in range(50):
            (big / f"f{index}.bin").write_bytes(b"y" * 1000)
        mine = self.project / "runs" / "run_a"
        (mine / "biglink").symlink_to(big, target_is_directory=True)
        (mine / "filelink").symlink_to(big / "f0.bin")
        expected = listing(self.project)
        files = sum(1 for v in expected.values() if v[0] == "file")
        links = sum(1 for v in expected.values() if v[0] == "link")
        folders = sum(1 for v in expected.values() if v[0] == "dir")
        size = sum(len(v[1]) for v in expected.values() if v[0] == "file")
        self.assertEqual(links, 2)
        code, out = self.run_cli(PROJECT)
        self.assertEqual(code, 0, out)
        self.assertIn(f"{files} file(s), {links} link(s) (not followed), {folders} folder(s)", out)
        self.assertIn(f"{size} bytes", out)
        self.assertEqual(len(listing(big)), 50)


if __name__ == "__main__":
    unittest.main()
