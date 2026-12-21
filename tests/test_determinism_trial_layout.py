"""
G-H.12.2.a: `fea check` looked for the .frd under raw/ of the trial folder, but ccx writes it
next to the .inp (cwd = trial folder). These tests build the layout the real solve leaves:
results/raw/<job>.inp, a fake ccx (shell script) that writes <job>.frd into its cwd. Only the
.frd PARSER is replaced by a stub that reads the numbers from the file (a valid .frd is not
needed to test where the file is looked for).

Run with:
    python -m unittest tests.test_determinism_trial_layout -v
"""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from core.logging_setup import PipelineError
from tools import check_solver_determinism as tool


def _stub_parse(path):
    values = np.array([[float(x) for x in Path(path).read_text().split()]])
    return {"displacement": values, "disp_magnitude": np.linalg.norm(values, axis=1)}


class TrialLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = Path(self.tmp.name) / "results" / "raw"
        self.raw.mkdir(parents=True)
        self.inp = run_layout.inp_file(self.raw.parent, "job")
        self.inp.write_text("*NODE\n")
        self.counter = Path(self.tmp.name) / "count"

    def fake_ccx(self, body):
        script = Path(self.tmp.name) / "fake_ccx.sh"
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return str(script)

    def run_trial(self, ccx, trial=0):
        with mock.patch.object(tool, "check_solver_available", return_value=ccx), \
             mock.patch.object(tool.frd_parser, "parse_frd", _stub_parse):
            return tool._solve_once(self.inp, 1, trial)

    def test_real_layout_trial_finds_frd_beside_inp(self):
        res = self.run_trial(self.fake_ccx('echo "1.0 2.0 2.0" > "$2.frd"\n'))
        self.assertAlmostEqual(res["max_magnitude"], 3.0)
        self.assertFalse((self.raw / "_determinism_trial_0").exists())

    def test_missing_frd_error_names_path(self):
        with self.assertRaises(PipelineError) as ctx:
            self.run_trial(self.fake_ccx("exit 0\n"))
        msg = str(ctx.exception)
        self.assertIn("produced no result file", msg)
        self.assertIn(str(self.raw / "_determinism_trial_0" / "job.frd"), msg)

    def test_paths(self):
        t = Path(self.tmp.name)
        self.assertEqual(run_layout.frd_in_raw(t, "j"), t / "j.frd")
        self.assertEqual(run_layout.frd_file(t, "j"), t / "raw" / "j.frd")
        self.assertEqual(run_layout.frd_file(t, "j"), run_layout.frd_in_raw(t / "raw", "j"))

    def test_different_values_per_trial_is_non_deterministic(self):
        # fake ccx writes a different value every call (counter file)
        c = self.counter
        ccx = self.fake_ccx(
            f'n=$(cat "{c}" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "{c}"; '
            'echo "$n 0 0" > "$2.frd"\n')
        with mock.patch.object(tool, "check_solver_available", return_value=ccx), \
             mock.patch.object(tool.frd_parser, "parse_frd", _stub_parse):
            res = tool.check_determinism(self.inp, 1, 2)
        self.assertFalse(res["deterministic"])
        self.assertGreater(res["max_deviation"], 0.5)

    def test_same_values_is_deterministic(self):
        ccx = self.fake_ccx('echo "1 0 0" > "$2.frd"\n')
        with mock.patch.object(tool, "check_solver_available", return_value=ccx), \
             mock.patch.object(tool.frd_parser, "parse_frd", _stub_parse):
            res = tool.check_determinism(self.inp, 1, 2)
        self.assertTrue(res["deterministic"])


if __name__ == "__main__":
    unittest.main()
