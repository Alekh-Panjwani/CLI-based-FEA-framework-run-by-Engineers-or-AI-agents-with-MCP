"""Pins a KNOWN DEFECT (manual D12) so that it cannot change by accident.

postprocessing/validation.py reads the equilibrium text of a finite-strain bar run from the RUN
FOLDER, but run.py writes equilibrium.txt into the RESULTS folder. So the validator's reported-only
equilibrium_residual_rel is None for every real run. The layout step keeps that behaviour exactly;
fixing it is a separate task (listed as an open item in the step's report). If this test fails,
someone "fixed" the read (or moved it) and a validator number changed.

Run with:
    python -m unittest tests.test_validation_equilibrium_read -v
"""

import tempfile
import unittest
from pathlib import Path

from core import run_layout
from postprocessing import validation
from tests.test_bar_finite_strain_validation import _spec, _synthetic_parsed, material

TEXT = "Equilibrium check: residual is 0.5% of the applied load\n"


def _residual(put_in_run_folder: bool, put_in_results: bool):
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "r1"
        results = run_layout.results_dir(run_dir)
        results.mkdir(parents=True)
        if put_in_run_folder:
            run_layout.ensure_parent(run_layout.misplaced_equilibrium_file(run_dir)).write_text(TEXT, encoding="utf-8")
        if put_in_results:
            run_layout.ensure_parent(run_layout.equilibrium_file(results)).write_text(TEXT, encoding="utf-8")
        parsed, node_sets, force = _synthetic_parsed(153770.266, 0.10)
        result = validation.validate_bar_plastic_finite_strain(
            parsed, node_sets, _spec(force), material(), run_dir=run_dir)
        return result.equilibrium_residual_rel


class EquilibriumReadDefectTests(unittest.TestCase):
    def test_the_file_where_run_py_writes_it_is_not_read(self):
        self.assertIsNone(_residual(put_in_run_folder=False, put_in_results=True))

    def test_the_file_in_the_run_folder_is_read(self):
        self.assertAlmostEqual(_residual(put_in_run_folder=True, put_in_results=False), 0.005)

    def test_the_defect_location_is_the_run_folder_itself(self):
        run_dir = Path("/x/projects/p/runs/r1")
        self.assertEqual(run_layout.misplaced_equilibrium_file(run_dir), run_dir / "equilibrium.txt")


if __name__ == "__main__":
    unittest.main()
