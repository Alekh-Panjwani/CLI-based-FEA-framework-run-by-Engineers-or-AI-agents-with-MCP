"""
`fea rename-run <project> <run> <new_name>` (G-H.1.3.a Part A) and the run screen's Rename run.
Every test builds its own temporary projects folder and points cli.PROJECTS_DIR at it. The solved
files are invented files with the names the layout gives them (core.run_layout templates), not a
solve: the check is on names and moved bytes. Expected names are written out here from the
templates, not computed by the command. A tet and a hex run (names r_tet, r_hex) are both used.

Run with:
    python -m unittest tests.test_terminal_rename_run -v
"""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from core.logging_setup import PipelineError

from tests import _project_builder as beam
from tests.test_terminal_delete_run import LARGE, listing

PROJECT = "beam"


def hashes(folder: Path) -> dict:
    """relative path -> content hash, for every file under folder."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def solved_names(project, stem, run_ref_stem=None):
    """Expected file names (relative to the run folder) of a solved run with stem `stem`."""
    job = f"{project}_{stem}"
    return ([f"results/raw/{job}.{k}" for k in ("inp", "frd", "sta", "cvg")]
            + [f"results/raw/{job}_solver.log", f"results/raw/pipeline_{stem}.log",
               f"report/report_{stem}.html", f"report/report_data_{stem}.json",
               f"report/render_{stem}.png", f"report/render_{stem}_S_Mises.png",
               f"report/render_{stem}_U.png"])


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.projects = self.base / "projects"
        self.project = beam.make_project(self.projects, PROJECT)
        self.add_solved("r_tet")
        self.add_solved("r_hex")
        base = self.project / "runs" / "r_tet"
        manifest = {"run_name": "r_tet", "sizes": [{"size": 10.0, "run_name": "r_tet/10mm"},
                                                   {"size": 5.0, "run_name": "r_tet/5mm"}],
                    "plots": ["studies/convergence/p.png"], "records": []}
        (base / "studies" / "convergence").mkdir(parents=True)
        (base / "studies" / "convergence" / "convergence_study.json").write_text(
            json.dumps(manifest, indent=2) + "\n")
        for size in ("10mm", "5mm"):
            self.fill(base / "studies" / "convergence" / size, f"r_tet_converge_{size}", config=True)

    def fill(self, folder, stem, config=False):
        if config:
            (folder).mkdir(parents=True, exist_ok=True)
            (folder / "run_config.py").write_text(LARGE)
        for rel in solved_names(PROJECT, stem):
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"{rel}|{stem}".encode())

    def add_solved(self, name):
        run = beam.write_run_text(self.project, name, LARGE, tags="beam")
        self.fill(run, name)
        return run

    def run_cli(self, *argv):
        self.assertTrue(str(self.projects).startswith(str(self.base)))
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["rename-run", *argv])
        return code, out.getvalue()

    def names(self, folder):
        return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))

    def assertRefused(self, *argv, text=None):
        before = listing(self.base)
        code, out = self.run_cli(*argv)
        self.assertEqual(code, 1, out)
        self.assertIn("REFUSED", out)
        if text:
            self.assertIn(text, out)
        self.assertEqual(listing(self.base), before)
        return out


class RenameTests(_Base):
    def check_rename(self, old, new):
        runs = self.project / "runs"
        before_hash = hashes(runs / old)
        before_names = self.names(runs / old)
        other = hashes(runs / ("r_hex" if old == "r_tet" else "r_tet"))
        code, out = self.run_cli(PROJECT, old, new)
        self.assertEqual(code, 0, out)
        self.assertIn(new, os.listdir(runs))
        self.assertNotIn(old, os.listdir(runs))
        after = runs / new
        # B1: names equal the pre-rename set with the substitutions, written out here
        expected = set(before_names)
        for rel in solved_names(PROJECT, old):
            expected.discard(rel)
            expected.add(solved_names(PROJECT, new)[solved_names(PROJECT, old).index(rel)])
        if old == "r_tet":
            for size in ("10mm", "5mm"):
                folder = "studies/convergence/" + size + "/"
                for rel in solved_names(PROJECT, f"r_tet_converge_{size}"):
                    expected.discard(folder + rel)
                    expected.add(folder + solved_names(PROJECT, f"{new}_converge_{size}")[
                        solved_names(PROJECT, f"r_tet_converge_{size}").index(rel)])
        self.assertEqual(set(self.names(after)), expected)
        # B2: no file name carries the old stem as a token
        for name in self.names(after):
            self.assertNotRegex(os.path.basename(name),
                                rf"(^|[_]){old}([._]|$)|{old}_converge")
        # B6: every moved or unmoved file keeps its bytes (the study manifest is checked on its own)
        def without_manifest(h):
            return sorted(v for k, v in h.items() if not k.endswith("convergence_study.json"))
        self.assertEqual(without_manifest(hashes(after)), without_manifest(before_hash))
        self.assertEqual(hashes(runs / ("r_hex" if old == "r_tet" else "r_tet")), other)
        return after

    def test_tet_with_study_children(self):
        after = self.check_rename("r_tet", "r_tet2")
        manifest = json.loads((after / "studies/convergence/convergence_study.json").read_text())
        self.assertEqual(manifest["run_name"], "r_tet2")
        self.assertEqual([s["run_name"] for s in manifest["sizes"]], ["r_tet2/10mm", "r_tet2/5mm"])
        self.assertEqual(manifest["plots"], ["studies/convergence/p.png"])
        self.assertEqual(run_layout.study_sizes(after), ["5mm", "10mm"])
        # the child folders keep their names; the files inside carry the new base name
        self.assertTrue((after / "studies/convergence/10mm/results/raw/beam_r_tet2_converge_10mm.frd").is_file())
        # no old name token left in any file name
        for p in after.rglob("*"):
            self.assertNotIn("_r_tet_", "_" + p.name)
            self.assertNotIn("r_tet_converge", p.name)

    def test_hex(self):
        after = self.check_rename("r_hex", "r_hex2")
        self.assertTrue((after / "results/raw/beam_r_hex2.frd").is_file())
        self.assertTrue((after / "report/render_r_hex2_U.png").is_file())

    def test_values_read_from_moved_files_equal_before(self):
        runs = self.project / "runs"
        frd = run_layout.frd_file(run_layout.results_dir(runs / "r_hex"), "beam_r_hex").read_bytes()
        self.assertEqual(self.run_cli(PROJECT, "r_hex", "r_hex2")[0], 0)
        moved = run_layout.frd_file(run_layout.results_dir(runs / "r_hex2"),
                                    run_layout.jobname(self.project, "r_hex2"))
        self.assertEqual(moved.read_bytes(), frd)
        import view
        self.assertEqual(view.find_frd(run_layout.results_dir(runs / "r_hex2"), "beam_r_hex2"), moved)

    def test_prefix_run_name_does_not_take_files_of_longer_run(self):
        # run 'r' and run 'r_tet' share a prefix; renaming r must never touch r_tet's files
        self.add_solved("r")
        before = hashes(self.project / "runs" / "r_tet")
        self.assertEqual(self.run_cli(PROJECT, "r", "q")[0], 0)
        self.assertEqual(hashes(self.project / "runs" / "r_tet"), before)
        self.assertTrue((self.project / "runs/q/results/raw/beam_q.frd").is_file())

    def test_case_only_rename_changes_the_listed_spelling(self):
        code, out = self.run_cli(PROJECT, "r_hex", "R_hex")
        self.assertEqual(code, 0, out)
        self.assertIn("R_hex", os.listdir(self.project / "runs"))
        self.assertNotIn("r_hex", os.listdir(self.project / "runs"))
        raw = os.listdir(self.project / "runs" / "R_hex" / "results" / "raw")
        self.assertIn("beam_R_hex.frd", raw)
        self.assertFalse([n for n in raw if "r_hex" in n])


class NestedRawTests(_Base):
    def _plant(self, run):
        raw = run_layout.raw_dir(self.project / "runs" / run)
        job = run_layout.jobname(PROJECT, run)
        nested = raw / "_determinism_trial_0"
        nested.mkdir()
        (nested / (job + ".frd")).write_bytes(b"x")
        (nested / (job + ".inp")).write_bytes(b"y")
        return nested

    def test_run_rename_moves_nested_files_incl_study_child(self):
        nested = self._plant("r_tet")
        child = run_layout.raw_dir(self.project / "runs" / "r_tet" / "studies/convergence/10mm")
        cjob = run_layout.jobname(PROJECT, "r_tet_converge_10mm")
        (child / "_determinism_trial_1").mkdir()
        (child / "_determinism_trial_1" / (cjob + ".frd")).write_bytes(b"z")
        code, out = self.run_cli(PROJECT, "r_tet", "r_tet2")
        self.assertEqual(code, 0, out)
        new = self.project / "runs" / "r_tet2"
        n = run_layout.raw_dir(new) / "_determinism_trial_0"
        self.assertEqual(sorted(os.listdir(n)), sorted(run_layout.jobname(PROJECT, "r_tet2") + e
                                                        for e in (".frd", ".inp")))
        c = run_layout.raw_dir(new / "studies/convergence/10mm") / "_determinism_trial_1"
        self.assertEqual(os.listdir(c), [run_layout.jobname(PROJECT, "r_tet2_converge_10mm") + ".frd"])

    def test_project_rename_moves_nested_files(self):
        self._plant("r_hex")
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["rename-project", PROJECT, "beam2"])
        self.assertEqual(code, 0, out.getvalue())
        n = run_layout.raw_dir(self.projects / "beam2" / "runs" / "r_hex") / "_determinism_trial_0"
        self.assertEqual(sorted(os.listdir(n)), sorted(run_layout.jobname("beam2", "r_hex") + e
                                                        for e in (".frd", ".inp")))


class RefusalTests(_Base):
    def test_target_exists(self):
        self.assertRefused(PROJECT, "r_tet", "r_hex")

    def test_target_exists_ignoring_case(self):
        self.assertRefused(PROJECT, "r_tet", "R_HEX")

    def test_invalid_names(self):
        for bad in ("a b", "a/b", "..", "x" * 300, "con", "-x"):
            with self.subTest(bad=bad):
                code, _ = self.run_cli(PROJECT, "r_tet", bad)
                self.assertIn(code, (1, 2))
        for bad in ("a b", "a/b", "con"):
            self.assertRefused(PROJECT, "r_tet", bad)

    def test_source_missing(self):
        self.assertRefused(PROJECT, "nope", "x", text="No run is named exactly 'nope'")

    def test_project_is_matched_exactly_never_by_prefix(self):
        self.assertRefused("bea", "r_tet", "x", text="No project is named exactly 'bea'")

    def test_study_child_is_refused(self):
        self.assertRefused(PROJECT, "r_tet/10mm", "x", text="rename its base run")

    def test_same_name(self):
        self.assertRefused(PROJECT, "r_tet", "r_tet")

    def test_usage(self):
        for argv in [(), (PROJECT, "r_tet"), (PROJECT, "r_tet", "x", "y"), (PROJECT, "r_tet", "--x")]:
            before = listing(self.base)
            code, out = self.run_cli(*argv)
            self.assertEqual(code, 2, out)
            self.assertIn("Usage:", out)
            self.assertEqual(listing(self.base), before)

    def test_leftover_file_under_new_name_refuses_before_any_move(self):
        # a file already at a target name (a file under the old AND the new name): nothing moves (R13)
        run = self.project / "runs" / "r_hex"
        (run / "results/raw/beam_r_hex2.frd").write_bytes(b"stray")
        self.assertRefused(PROJECT, "r_hex", "r_hex2", text="already exists")

    def test_manifest_naming_another_run_refuses_nothing_changed(self):
        manifest = self.project / "runs/r_tet/studies/convergence/convergence_study.json"
        data = json.loads(manifest.read_text())
        data["run_name"] = "other"
        manifest.write_text(json.dumps(data))
        before = listing(self.base)
        code, out = self.run_cli(PROJECT, "r_tet", "r_tet2")
        self.assertEqual(code, 1, out)
        self.assertIn("REFUSED", out)
        self.assertEqual(listing(self.base), before)   # moves undone, byte-identical

    def test_failure_midway_is_undone(self):
        real = os.rename
        calls = []

        def flaky(src, dst):
            calls.append(src)
            if len(calls) == 4:
                raise OSError("disk says no")
            return real(src, dst)

        before = listing(self.base)
        with mock.patch("core.run_rename.os.rename", side_effect=flaky):
            code, out = self.run_cli(PROJECT, "r_hex", "r_hex2")
        self.assertEqual(code, 1, out)
        self.assertIn("changes were undone", out)
        self.assertEqual(listing(self.base), before)


class ProjectRenameTests(_Base):
    def run_project_cli(self, *argv):
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
            code = cli.main(["rename-project", *argv])
        return code, out.getvalue()

    def test_every_run_and_child_gets_the_new_job_prefix(self):
        old = self.project
        before = {str(p.relative_to(old)): p.read_bytes() for p in old.rglob("*") if p.is_file()}
        code, out = self.run_project_cli(PROJECT, "beam2")
        self.assertEqual(code, 0, out)
        new = self.projects / "beam2"
        self.assertFalse(old.exists())
        after = {str(p.relative_to(new)): p.read_bytes() for p in new.rglob("*") if p.is_file()}
        expected = {}
        for rel, data in before.items():
            base = os.path.basename(rel)
            if rel == "project_config.py":
                continue
            if "/raw/" in "/" + rel and base.startswith("beam_"):     # job-name files only
                rel = rel[:-len(base)] + "beam2_" + base[len("beam_"):]
            expected[rel] = data
        self.assertEqual({k: v for k, v in after.items() if k != "project_config.py"}, expected)
        self.assertEqual([n for n in after if "/raw/" in n and os.path.basename(n).startswith("beam_")], [])
        # pipeline logs, reports and renders carry no project name: same names, same bytes (in expected)
        text = (new / "project_config.py").read_text()
        self.assertIn('PROJECT_NAME = "beam2"', text)
        self.assertNotIn('"beam"', text)
        self.assertEqual(text.splitlines()[1], "beam2")
        manifest = json.loads((new / "runs/r_tet/studies/convergence/convergence_study.json").read_text())
        self.assertEqual(manifest["run_name"], "r_tet")

    def test_refusals_leave_the_tree_unchanged(self):
        (self.projects / "other").mkdir()
        beam.make_project(self.projects, "taken")
        for argv, text in [((PROJECT, "taken"), "already exists"), ((PROJECT, "Bad Name"), "not a valid"),
                           ((PROJECT, "a/b"), "not a valid"), ((PROJECT, PROJECT), "same as the old"),
                           (("nope", "x"), "No project")]:
            before = listing(self.base)
            code, out = self.run_project_cli(*argv)
            self.assertEqual(code, 1, (argv, out))
            self.assertIn(text, out)
            self.assertEqual(listing(self.base), before, argv)

    def test_a_file_already_at_a_new_name_refuses_before_any_move(self):
        (self.project / "runs/r_hex/results/raw/beam2_r_hex.frd").write_bytes(b"x")
        before = listing(self.base)
        code, out = self.run_project_cli(PROJECT, "beam2")
        self.assertEqual(code, 1, out)
        self.assertEqual(listing(self.base), before)

    def test_midway_failure_is_undone(self):
        real = os.rename
        count = []

        def flaky(src, dst):
            count.append(1)
            if len(count) == 5:
                raise OSError("disk says no")
            return real(src, dst)

        before = listing(self.base)
        with mock.patch("core.run_rename.os.rename", side_effect=flaky):
            code, out = self.run_project_cli(PROJECT, "beam2")
        self.assertEqual(code, 1, out)
        self.assertEqual(listing(self.base), before)

    def test_usage(self):
        for argv in [(), (PROJECT,), (PROJECT, "a", "b")]:
            self.assertEqual(self.run_project_cli(*argv)[0], 2)

    def test_menu_entry_calls_the_same_function(self):
        seen = []
        real = cli.rename_project_command
        choices = iter(["rename_project", None])
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "choose", side_effect=lambda *a, **k: next(choices)), \
                mock.patch.object(cli, "rename_project_command",
                                  side_effect=lambda a: seen.append(a) or real(a)), \
                mock.patch.object(cli.prompts, "ask_text", side_effect=lambda *a, **k: "beam2"), \
                redirect_stdout(io.StringIO()):
            cli.project_menu(PROJECT)
        self.assertEqual(seen, [[PROJECT, "beam2"]])
        self.assertTrue((self.projects / "beam2" / "project_config.py").is_file())


class StrayResultFileTests(_Base):
    """R13: a result file left under the old job name is a distinct loud error, never 'no results'."""

    def test_stray_frd_is_named_and_differs_from_no_results(self):
        import view
        results = run_layout.results_dir(self.project / "runs" / "r_hex")
        raw = run_layout.raw_dir(self.project / "runs" / "r_hex")
        (raw / "beam_r_hex.frd").rename(raw / "beam_r_hex_OLD.frd")   # only an old-name file left
        with self.assertRaises(PipelineError) as stray:
            view.find_frd(results, "beam_r_hex")
        self.assertIn("beam_r_hex_OLD.frd", str(stray.exception))
        self.assertIn("STRAY", str(stray.exception))
        (raw / "beam_r_hex_OLD.frd").unlink()
        with self.assertRaises(PipelineError) as none:
            view.find_frd(results, "beam_r_hex")
        self.assertNotIn("STRAY", str(none.exception))

    def test_own_file_wins_over_other_named_frd(self):
        import view
        raw = run_layout.raw_dir(self.project / "runs" / "r_hex")
        (raw / "beam_old.frd").write_bytes(b"other")
        got = view.find_frd(run_layout.results_dir(self.project / "runs" / "r_hex"), "beam_r_hex")
        self.assertEqual(got.name, "beam_r_hex.frd")


class MenuTests(_Base):
    def test_rename_from_the_run_screen_calls_the_same_function_and_continues_on_new_name(self):
        seen = []
        real = cli.rename_run_command
        choices = iter(["rename_run", None])
        answers = iter(["r_hex2"])

        def spy(args):
            seen.append(args)
            return real(args)

        screens = []

        def choose(*a, **k):
            screens.append(a)
            return next(choices)

        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "choose", side_effect=choose), \
                mock.patch.object(cli, "rename_run_command", side_effect=spy), \
                mock.patch.object(cli.prompts, "ask_text", side_effect=lambda *a, **k: next(answers)), \
                redirect_stdout(io.StringIO()):
            cli.run_menu(PROJECT, "r_hex")
        self.assertEqual(seen, [[PROJECT, "r_hex", "r_hex2"]])
        self.assertTrue((self.project / "runs" / "r_hex2" / "run_config.py").is_file())
        self.assertEqual(len(screens), 2)           # the screen was shown again, for the new run

    def test_rename_entry_is_last_and_secondary(self):
        captured = []
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "choose", side_effect=lambda q, options, **k:
                                  captured.append(options) or None), \
                redirect_stdout(io.StringIO()):
            cli.run_menu(PROJECT, "r_hex")
        keys = [k for k, _ in captured[0]]
        self.assertEqual(keys[-1], "rename_run")
        self.assertEqual(dict(captured[0])["rename_run"], "Rename run")


if __name__ == "__main__":
    unittest.main()
