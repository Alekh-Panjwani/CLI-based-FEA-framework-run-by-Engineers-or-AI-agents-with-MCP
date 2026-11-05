"""
`fea delete-study <project> <run> [--yes]`: the terminal route to the menu's Delete study (slice 5
of the terminal commands). A study has no name; it is addressed by its base run. EVERY test builds
its own temporary projects folder, points cli.PROJECTS_DIR at it and asserts that before any
--yes; the real projects folder is never touched. The study trees are built by hand (manifest and
size folders, no solve), so this is DIRECTION ONLY evidence. Expected trees come from a
before-listing, not from the command.

Run with:
    python -m unittest tests.test_terminal_delete_study -v
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import fs_safety, run_layout
from core.logging_setup import PipelineError

from tests import _windows_skips
from tests import _project_builder as beam

PROJECT = "beamstudy"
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
        self.add_study("run_a", ["10", "5"])

    def add_run(self, name):
        run = beam.write_run_text(self.project, name, LARGE, tags="beam")
        (run / "results").mkdir(exist_ok=True)
        (run / "results" / "result.bin").write_bytes(b"x" * 100)
        return run

    def add_study(self, run, sizes, manifest_names=None):
        """A hand-built finished study: manifest plus one child run folder per size."""
        run_dir = self.project / "runs" / run
        study = run_layout.study_dir(run_dir)
        study.mkdir(parents=True)
        names = manifest_names or [f"{run}/{s}mm" for s in sizes]
        for size in sizes:
            child = study / f"{size}mm"
            child.mkdir()
            (child / "run_config.py").write_text(LARGE)
            (child / "results").mkdir()
            (child / "results" / "r.bin").write_bytes(b"y" * 50)
        (study / "convergence_study.json").write_text(
            json.dumps({"sizes": [{"run_name": n, "size": 1.0} for n in names]}))
        (study / "plot.png").write_bytes(b"png")
        return study

    def run_cli(self, *argv):
        self.assertTrue(str(self.projects).startswith(str(self.base)))
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["delete-study", *argv])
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

    def expected_after(self, run="run_a", keep_studies=False):
        """Before-listing minus the study folder (and the then empty studies folder)."""
        prefix = str((self.project / "runs" / run / "studies").relative_to(self.base))
        study = prefix + os.sep + "convergence"
        out = {}
        for key, value in self.whole().items():
            if key == study or key.startswith(study + os.sep):
                continue
            if key == prefix and not keep_studies:
                continue
            out[key] = value
        return out


class ParserTests(_Base):
    def test_usage_errors_exit_2_and_delete_nothing(self):
        for argv in [(), (PROJECT,), (PROJECT, "run_a", "extra"), (PROJECT, "run_a", "-y"),
                     (PROJECT, "run_a", "--yes=1"), (PROJECT, "run_a", "--force"),
                     (PROJECT, "run_a", "--yes", "--yes")]:
            before = self.whole()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 2, (argv, out))
            self.assertIn("Usage:  fea delete-study", out)
            self.assertEqual(self.whole(), before, argv)

    def test_yes_before_or_after_positionals(self):
        for argv in [("--yes", PROJECT, "run_a"), (PROJECT, "--yes", "run_a"),
                     (PROJECT, "run_a", "--yes")]:
            self.setUp()
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 0, out)
            self.assertFalse((self.project / "runs" / "run_a" / "studies").exists())


class DryRunTests(_Base):
    def test_dry_run_changes_nothing_and_prints_plan(self):
        before = self.whole()
        code, out = self.run_cli(PROJECT, "run_a")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), before)
        self.assertIn("DRY RUN", out)
        self.assertIn(f"fea delete-study {PROJECT} run_a --yes", out)
        self.assertIn("run_a/10mm", out)
        self.assertIn("NOT deleted", out)
        self.assertNotIn("Deleted", out)
        study = listing(self.project / "runs" / "run_a" / "studies" / "convergence")
        files = sum(1 for v in study.values() if v[0] == "file")
        size = sum(len(v[1]) for v in study.values() if v[0] == "file")
        self.assertIn(f"{files} file(s)", out)
        self.assertIn(f"{size} bytes", out)

    def test_dry_run_counts_failed_child_not_in_manifest(self):
        extra = self.project / "runs" / "run_a" / "studies" / "convergence" / "2mm"
        extra.mkdir()
        (extra / "run_config.py").write_text("z" * 7)
        code, out = self.run_cli(PROJECT, "run_a")
        study = listing(self.project / "runs" / "run_a" / "studies" / "convergence")
        files = sum(1 for v in study.values() if v[0] == "file")
        self.assertIn(f"{files} file(s)", out)

    def test_dry_run_refused_case_exits_1(self):
        self.assertRefused(PROJECT, "run_b")  # a run with no study

    def test_dry_run_never_calls_remove_tree(self):
        with mock.patch.object(cli, "remove_tree") as spy:
            self.run_cli(PROJECT, "run_a")
        spy.assert_not_called()


class DeleteTests(_Base):
    def test_yes_deletes_only_the_study(self):
        expected = self.expected_after()
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), expected)
        self.assertIn("Deleted the convergence study", out)
        self.assertIn("itself was not deleted", out)

    def test_base_run_own_files_byte_identical(self):
        run = self.project / "runs" / "run_a"
        before = {k: v for k, v in listing(run).items() if not k.startswith("studies")}
        self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(listing(run), before)

    def test_failed_child_kept_on_disk_goes_too(self):
        extra = self.project / "runs" / "run_a" / "studies" / "convergence" / "2mm"
        extra.mkdir()
        (extra / "run_config.py").write_text("z")
        expected = self.expected_after()
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), expected)

    def test_studies_folder_with_other_content_stays(self):
        (self.project / "runs" / "run_a" / "studies" / "other.txt").write_text("keep")
        expected = self.expected_after(keep_studies=True)
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.whole(), expected)
        self.assertIn("other.txt", out)  # the plan said so

    def test_run_can_be_deleted_afterwards(self):
        self.run_cli(PROJECT, "run_a", "--yes")
        buf = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(buf):
            code = cli.main(["delete-run", PROJECT, "run_a", "--yes"])
        self.assertEqual(code, 0, buf.getvalue())

    def test_parity_with_menu(self):
        expected = self.expected_after()
        self.run_cli(PROJECT, "run_a", "--yes")
        after_command = self.whole()
        self.assertEqual(after_command, expected)
        self.setUp()
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli.prompts, "ask_yes_no", return_value=True), \
                redirect_stdout(out):
            from tools import convergence
            convergence.delete_convergence_study(self.projects / PROJECT, "run_a")
        self.assertEqual(set(self.whole()), set(after_command))

    def test_mutant_allowed_root_is_passed(self):
        with mock.patch.object(cli, "remove_tree", wraps=fs_safety.remove_tree) as spy:
            self.run_cli(PROJECT, "run_a", "--yes")
        spy.assert_called_once()
        self.assertEqual(spy.call_args.kwargs["allowed_root"],
                         self.project / "runs" / "run_a" / "studies")
        self.assertNotIn("best_effort", spy.call_args.kwargs)

    def test_refusal_never_calls_remove_tree_with_yes(self):
        with mock.patch.object(cli, "remove_tree") as spy:
            self.run_cli(PROJECT, "nope", "--yes")
            self.run_cli(PROJECT, "..", "--yes")
            self.run_cli(PROJECT, "run_b", "--yes")
        spy.assert_not_called()


class FailureTests(_Base):
    def test_midway_failure_lists_remains_and_is_last_line(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"

        def partial(path, **kwargs):
            os.remove(study / "plot.png")
            raise PipelineError("Could not delete 'x'.")

        with mock.patch.object(cli, "remove_tree", side_effect=partial):
            code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 1)
        self.assertNotIn("Deleted the convergence", out)
        lines = [line for line in out.strip().splitlines() if line.strip()]
        self.assertIn("FAILED", lines[-1])
        self.assertIn("by hand", lines[-1])
        self.assertIn("What remains", out)
        self.assertIn("convergence_study.json", out)
        self.assertFalse((study / "plot.png").exists())
        self.assertTrue((self.project / "runs" / "run_a" / "run_config.py").exists())

    def test_trusting_a_silent_return_is_caught(self):
        with mock.patch.object(cli, "remove_tree", return_value=[]):
            code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 1)
        self.assertNotIn("Deleted the convergence", out)
        self.assertIn("FAILED", out)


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

    def test_run_without_study_refused(self):
        self.assertRefused(PROJECT, "run_b", "--yes")

    def test_children_without_manifest_refused(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        os.remove(study / "convergence_study.json")
        out = self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertIn("no command removes it", out)
        self.assertRefused(PROJECT, "run_a")

    def test_bad_manifest_text_refused(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        for text in ["{not json", "[]", '{"sizes": 5}', '{"sizes": [5]}', '{"sizes": [{}]}',
                     '{"sizes": [{"run_name": null}]}']:
            (study / "convergence_study.json").write_text(text)
            self.assertRefused(PROJECT, "run_a", "--yes")

    def test_hostile_manifest_names_refused_with_outside_sentinels(self):
        # plain-run name, '..' names, absolute names, other run's child, junk size, '(not created)'
        victims = ["run_b", "run_a/../run_b/10mm", "run_a/../../../outside/10mm",
                   str(self.outside), str(self.outside / "sub"), "run_b/10mm", "run_a/10mm/x",
                   "run_a/..mm", "run_a/mm", "run_a/10", "(not created)", "run_a",
                   "run_a/10mm\x00", "run_a//10mm", "../run_b", "run_a/-5mm"]
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        manifest = study / "convergence_study.json"
        for victim in victims:
            for position in (0, 1):  # hostile entry first or after a good one
                names = ["run_a/10mm", victim] if position else [victim, "run_a/10mm"]
                manifest.write_text(json.dumps({"sizes": [{"run_name": n} for n in names]}))
                out = self.assertRefused(PROJECT, "run_a", "--yes")
                self.assertIn("Nothing was deleted", out)
                self.assertTrue((self.project / "runs" / "run_b" / "run_config.py").exists())
                self.assertEqual((self.outside / "keep.txt").read_text(), "sentinel")
                self.assertEqual((self.outside / "sub" / "deep.txt").read_text(), "deep sentinel")
                self.assertRefused(PROJECT, "run_a")

    @_windows_skips.skip_without_symlinks
    def test_manifest_child_that_is_a_link_to_outside_refused(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        os.rename(study / "10mm", self.base / "moved10")
        (study / "10mm").symlink_to(self.outside, target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertEqual((self.outside / "keep.txt").read_text(), "sentinel")

    @_windows_skips.skip_without_symlinks
    def test_unlisted_links_inside_study_removed_as_links_not_followed(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        (study / "linkdir").symlink_to(self.outside, target_is_directory=True)
        (study / "linkfile").symlink_to(self.outside / "keep.txt")
        (study / "10mm" / "inner").symlink_to(self.outside / "sub", target_is_directory=True)
        outside_before = listing(self.outside)
        code, out = self.run_cli(PROJECT, "run_a")
        self.assertEqual(code, 0, out)
        self.assertIn("3 link(s)", out)
        code, out = self.run_cli(PROJECT, "run_a", "--yes")
        self.assertEqual(code, 0, out)
        self.assertFalse(study.exists())
        self.assertEqual(listing(self.outside), outside_before)

    @_windows_skips.skip_without_symlinks
    def test_run_folder_symlink_refused(self):
        real = self.base / "real_run"
        (self.project / "runs" / "run_a").rename(real)
        (self.project / "runs" / "run_a").symlink_to(real, target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertTrue((real / "studies" / "convergence" / "convergence_study.json").exists())

    @_windows_skips.skip_without_symlinks
    def test_studies_folder_symlink_refused(self):
        run = self.project / "runs" / "run_a"
        (run / "studies").rename(self.base / "real_studies")
        (run / "studies").symlink_to(self.base / "real_studies", target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertTrue((self.base / "real_studies" / "convergence" / "plot.png").exists())

    @_windows_skips.skip_without_symlinks
    def test_study_folder_symlink_refused(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        study.rename(self.base / "real_study")
        study.symlink_to(self.base / "real_study", target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertTrue((self.base / "real_study" / "plot.png").exists())

    @_windows_skips.skip_without_symlinks
    def test_study_folder_symlink_to_outside_refused(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        import shutil
        shutil.rmtree(study)
        study.symlink_to(self.outside, target_is_directory=True)
        (self.outside / "convergence_study.json").write_text('{"sizes": []}')
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertEqual((self.outside / "keep.txt").read_text(), "sentinel")

    @_windows_skips.skip_without_symlinks
    def test_runs_folder_symlink_refused(self):
        real = self.base / "real_runs"
        (self.project / "runs").rename(real)
        (self.project / "runs").symlink_to(real, target_is_directory=True)
        self.assertRefused(PROJECT, "run_a", "--yes")
        self.assertTrue((real / "run_a" / "studies" / "convergence" / "plot.png").exists())
        self.assertRefused(PROJECT, "run_a")

    @_windows_skips.skip_without_symlinks
    def test_link_count_not_followed_mutant(self):
        study = self.project / "runs" / "run_a" / "studies" / "convergence"
        (study / "linkdir").symlink_to(self.outside, target_is_directory=True)
        code, out = self.run_cli(PROJECT, "run_a")
        own = sum(1 for v in listing(study).values() if v[0] == "file")
        self.assertIn(f"{own} file(s)", out)  # outside files would add 2


class DocsAndDelegateTests(unittest.TestCase):
    def test_usage_and_docstring_list_it(self):
        self.assertIn("fea delete-study", cli.USAGE)
        self.assertIn("fea delete-study", cli.__doc__)

    def test_delete_run_refusal_points_to_new_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            projects = Path(tmp) / "projects"
            project = beam.make_project(projects, PROJECT)
            run = beam.write_run_text(project, "run_a", LARGE, tags="beam")
            child = run_layout.study_dir(run) / "10mm"
            child.mkdir(parents=True)
            (child / "run_config.py").write_text(LARGE)
            out = io.StringIO()
            with mock.patch.object(cli, "PROJECTS_DIR", projects), redirect_stdout(out):
                code = cli.main(["delete-run", PROJECT, "run_a", "--yes"])
            self.assertEqual(code, 1)
            self.assertIn("Delete study", out.getvalue())
            self.assertIn(f"fea delete-study {PROJECT} run_a", out.getvalue())
            self.assertNotIn("no terminal command", out.getvalue())


if __name__ == "__main__":
    unittest.main()
