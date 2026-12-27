"""
G5.10.1.a: the copy-run menu entry "Change a force" refuses nan, inf and -inf as the terminal's
`fea copy-run --force` does (cli._finite): one line naming the value, then the edit list is asked
again, and nothing of the refused value reaches the run file.

Fixture: static runs (no ANALYSIS) with one force load and a hand-written mesh RECORD, "tet" and
"hex"; no mesh file, no results. No mesher and no solver is run.

Run with:
    python -m unittest tests.test_copy_menu_finite_force_g5101a -v
"""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import run_layout
from tagging import setup_config
from tests import _project_builder as beam
from tests._scripted import typed

PROJECT = "beamcopy"
FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
RUNS = {"s_tet": "tet", "s_hex": "hex"}
# the edit list of Copy a run without a validation force: 1 force, 2 axis, 3 material, 4 nlgeom, 5 done
FORCE_ENTRY, DONE, YES = "1", "5", "1"
NOT_FINITE = ("nan", "inf", "-inf", "NaN", "Infinity", "1e999")


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): ("dir" if p.is_dir() else hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(Path(folder).rglob("*"))}


class FiniteForceMenuTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g5101a_")
        self.addCleanup(holder.cleanup)
        self.projects = Path(os.path.realpath(holder.name)) / "projects"
        self.project = beam.make_project(self.projects, PROJECT, previous_run="base")
        with contextlib.redirect_stdout(io.StringIO()):
            for run, mesher in RUNS.items():
                config = {"material": "ss304", "constraints": [FIXED], "loads": [dict(FORCE)]}
                setup_config.write_run_from_config(self.project, run, config, physical_defaults=False,
                                                   notes=[])
                run_dir = run_layout.run_root(self.project, run)
                run_layout.mesh_dir(run_dir).mkdir(parents=True, exist_ok=True)
                run_layout.mesh_state_file(run_dir).write_text(
                    json.dumps({"mesher": mesher, "hand_made": True}) + "\n", encoding="utf-8")
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, run: str) -> Path:
        return run_layout.config_file(run_layout.run_root(self.project, run))

    def menu(self, run: str, *answers: str) -> str:
        with mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), \
                mock.patch.object(cli, "choose_run_from", lambda project, runs: run):
            with typed(*answers) as (scripted, out):
                cli.copy_run_menu(PROJECT)
        self.assertEqual(scripted.remaining, [], "the script was not fully consumed")
        return out.getvalue()

    def test_the_terminal_refuses_the_same_words(self):
        """The reference the menu must match: --force with each word is refused, nothing written."""
        for run in RUNS:
            for raw in NOT_FINITE:
                with self.subTest(run=run, raw=raw):
                    before = tree(run_layout.runs_dir(self.project))
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                        code = cli.main(["copy-run", PROJECT, run, "t1", "--force", f"LOAD_FACE={raw}"])
                    self.assertNotEqual(code, 0, out.getvalue())
                    self.assertIn(f"'{raw}' is not a finite number", out.getvalue())
                    self.assertEqual(tree(run_layout.runs_dir(self.project)), before)

    def test_a_refused_value_leaves_the_run_file_as_the_source(self):
        for run in RUNS:
            for raw in NOT_FINITE:
                with self.subTest(run=run, raw=raw):
                    source = self.config(run).read_bytes()
                    new = f"{run}_{NOT_FINITE.index(raw)}"
                    printed = self.menu(run, new, FORCE_ENTRY, raw, DONE, YES)
                    line = f"\n  '{raw}' is not a finite number (force on 'LOAD_FACE').\n"
                    self.assertEqual(printed.count(line), 1, printed)
                    self.assertEqual(printed.count("What would you like to change?"), 2, printed)
                    self.assertNotIn("Traceback", printed)
                    self.assertEqual(self.config(run).read_bytes(), source)
                    self.assertEqual(self.config(new).read_bytes(), source)

    def test_the_list_is_asked_again_and_a_finite_value_then_goes_in(self):
        for run in RUNS:
            with self.subTest(run=run):
                source = self.config(run).read_bytes()
                new = f"{run}_n"
                printed = self.menu(run, new, FORCE_ENTRY, "inf", FORCE_ENTRY, "-300", DONE, YES)
                self.assertEqual(printed.count("is not a finite number"), 1, printed)
                self.assertEqual(printed.count("What would you like to change?"), 3, printed)
                self.assertIn("Load 'LOAD_FACE' y value: -500 -> -300", printed)
                self.assertEqual(self.config(run).read_bytes(), source)
                copied = self.config(new).read_bytes()
                self.assertNotEqual(copied, source)
                self.assertIn(b"-300", copied)

    def test_a_word_that_is_no_number_is_still_refused(self):
        for run in RUNS:
            with self.subTest(run=run):
                source = self.config(run).read_bytes()
                printed = self.menu(run, f"{run}_w", FORCE_ENTRY, "abc", DONE, YES)
                self.assertEqual(printed.count("\n  'abc' is not a number (force on 'LOAD_FACE').\n"), 1,
                                 printed)
                self.assertEqual(self.config(f"{run}_w").read_bytes(), source)


if __name__ == "__main__":
    unittest.main()
