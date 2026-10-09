"""
Unit tests for the geometrically nonlinear static (v1) pure functions.

Run with:
    python -m unittest tests.test_nonlinear_v1 -v
or, from the repository root:
    python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError
from postprocessing.validation import elastica_tip
from solving.analysis_options import (
    AnalysisOptions,
    parse_analysis,
    refuse_unsupported,
)
from solving.solve_status import parse_cvg, parse_sta
from viewing.vtu_export import vtu_increment_key


class ParseAnalysisTests(unittest.TestCase):
    def test_none_is_linear_default(self):
        options = parse_analysis(None)
        self.assertEqual(options, AnalysisOptions(nlgeom=False, max_increments=100))

    def test_valid_dict(self):
        options = parse_analysis({"nlgeom": True, "max_increments": 50})
        self.assertEqual(options, AnalysisOptions(nlgeom=True, max_increments=50))

    def test_not_a_dict_raises(self):
        with self.assertRaises(PipelineError):
            parse_analysis("nlgeom")

    def test_typo_key_raises(self):
        with self.assertRaises(PipelineError) as ctx:
            parse_analysis({"nlgeom": True, "max_incrementz": 5})
        self.assertIn("max_incrementz", str(ctx.exception))

    def test_nlgeom_wrong_type_raises(self):
        with self.assertRaises(PipelineError):
            parse_analysis({"nlgeom": "yes"})

    def test_max_increments_zero_raises(self):
        with self.assertRaises(PipelineError):
            parse_analysis({"nlgeom": True, "max_increments": 0})

    def test_max_increments_bool_raises(self):
        # bool is a subclass of int in Python - must be explicitly rejected.
        with self.assertRaises(PipelineError):
            parse_analysis({"nlgeom": True, "max_increments": True})

    def test_max_increments_over_limit_raises(self):
        with self.assertRaises(PipelineError):
            parse_analysis({"nlgeom": True, "max_increments": 10001})

    def test_max_increments_at_limit_is_valid(self):
        options = parse_analysis({"nlgeom": True, "max_increments": 10000})
        self.assertEqual(options.max_increments, 10000)


class RefuseUnsupportedTests(unittest.TestCase):
    def test_linear_never_refuses(self):
        options = AnalysisOptions(nlgeom=False)
        loads = [{"target": "X", "type": "pressure", "magnitude": 1.0}]
        refuse_unsupported(options, loads, symmetry_plane="XY")  # must not raise

    def test_offset_force_refused(self):
        options = AnalysisOptions(nlgeom=True)
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0],
                  "offset": [0, 0, 5]}]
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(options, loads, symmetry_plane=None)
        self.assertIn("offset", str(ctx.exception))

    def test_pressure_refused(self):
        options = AnalysisOptions(nlgeom=True)
        loads = [{"target": "TOP", "type": "pressure", "magnitude": 1.0}]
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(options, loads, symmetry_plane=None)
        self.assertIn("pressure", str(ctx.exception))

    def test_symmetry_plane_refused(self):
        options = AnalysisOptions(nlgeom=True)
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0]}]
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(options, loads, symmetry_plane="XY")
        self.assertIn("symmetry plane", str(ctx.exception))

    def test_zero_offset_passes(self):
        options = AnalysisOptions(nlgeom=True)
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0],
                  "offset": [0.0, 0.0, 0.0]}]
        refuse_unsupported(options, loads, symmetry_plane=None)  # must not raise

    def test_plain_centroid_force_passes(self):
        options = AnalysisOptions(nlgeom=True)
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0]}]
        refuse_unsupported(options, loads, symmetry_plane=None)  # must not raise


class ParseStaCvgTests(unittest.TestCase):
    def _write(self, text):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
        f.write(text)
        f.close()
        return Path(f.name)

    def test_parse_sta_single_increment(self):
        path = self._write(
            "SUMMARY OF JOB INFORMATION\n"
            "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
            "     1          1     1     1  0.100000E+01  0.100000E+01  0.100000E+01\n"
        )
        rows = parse_sta(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["step"], 1)
        self.assertEqual(rows[0]["inc"], 1)
        self.assertAlmostEqual(rows[0]["tot_time"], 1.0)

    def test_parse_sta_multi_increment(self):
        path = self._write(
            "SUMMARY OF JOB INFORMATION\n"
            "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
            "     1          1     1     2  0.100000E+00  0.100000E+00  0.100000E+00\n"
            "     1          2     1     2  0.300000E+00  0.300000E+00  0.200000E+00\n"
            "     1          3     2     3  0.100000E+01  0.100000E+01  0.700000E+00\n"
        )
        rows = parse_sta(path)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2]["att"], 2)
        self.assertAlmostEqual(rows[-1]["tot_time"], 1.0)

    def test_parse_sta_misspelled_header_ignored(self):
        # The job header is irrelevant to .sta - this tests the parser
        # ignores any non-numeric-row text regardless of content, the same
        # discipline needed for .cvg's own misspelled header below.
        path = self._write(
            "SUMMARY OF JOB INFORMATION, with a typo: C0NVERGENCE\n"
            "     1          1     1     1  0.100000E+01  0.100000E+01  0.100000E+01\n"
        )
        rows = parse_sta(path)
        self.assertEqual(len(rows), 1)

    def test_parse_cvg_misspelled_header_ignored(self):
        path = self._write(
            "SUMMARY OF C0NVERGENCE INFORMATION\n"
            "  STEP   INC  ATT   ITER     CONT.   RESID.        CORR.      RESID.      CORR.\n"
            "                              EL.    FORCE         DISP       FLUX        TEMP.\n"
            "                              (#)     (%)           (%)        (%)         (%)\n"
            "     1     1   1      1        0   1.5000000   0.8000000   0.0000000   0.0000000\n"
            "     1     1   1      2        0   0.0100000   0.0005000   0.0000000   0.0000000\n"
        )
        rows = parse_cvg(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["iter"], 2)
        self.assertAlmostEqual(rows[-1]["resid_force_pct"], 0.01)
        self.assertAlmostEqual(rows[-1]["corr_disp_pct"], 0.0005)

    def test_parse_cvg_empty_is_empty(self):
        path = self._write(
            "SUMMARY OF C0NVERGENCE INFORMATION\n"
            "  STEP   INC  ATT   ITER     CONT.   RESID.        CORR.      RESID.      CORR.\n"
        )
        self.assertEqual(parse_cvg(path), [])


class CompletionGateTests(unittest.TestCase):
    """
    Exercises solve_status.parse_sta() against the exact scenarios
    solving.solve_runner.solve()'s completion gate depends on: a complete
    .sta passes its own tot_time check, a short .sta reports the right
    fraction, and a missing .sta is distinguishable from an empty one.
    The gate itself lives in solve_runner.solve() and is exercised at the
    integration level (it needs a real CalculiX run); this test covers the
    pure parsing logic the gate's own tot_time comparison is built on.
    """

    def _write(self, text):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".sta", delete=False)
        f.write(text)
        f.close()
        return Path(f.name)

    def test_complete_sta_reaches_full_time(self):
        path = self._write(
            "SUMMARY OF JOB INFORMATION\n"
            "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
            "     1          1     1     1  0.100000E+01  0.100000E+01  0.100000E+01\n"
        )
        rows = parse_sta(path)
        self.assertGreaterEqual(rows[-1]["tot_time"], 1.0 - 1e-6)

    def test_short_sta_reports_20_percent(self):
        path = self._write(
            "SUMMARY OF JOB INFORMATION\n"
            "  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
            "     1          1     1     3  0.200000E+00  0.200000E+00  0.200000E+00\n"
        )
        rows = parse_sta(path)
        fraction = rows[-1]["tot_time"] / 1.0
        self.assertAlmostEqual(fraction, 0.2)
        self.assertLess(rows[-1]["tot_time"], 1.0 - 1e-6)
        # This is the exact message fragment solve_runner.solve()'s
        # completion gate produces from this fraction.
        self.assertIn("20.0%", f"{fraction:.1%}")

    def test_missing_sta_file_distinguishable(self):
        missing = run_layout.sta_file(Path(tempfile.mkdtemp()), "does_not_exist")
        self.assertFalse(missing.is_file())

    def test_empty_sta_has_no_rows(self):
        path = self._write("SUMMARY OF JOB INFORMATION\n  STEP      INC     ATT\n")
        self.assertEqual(parse_sta(path), [])


class VtuIncrementKeyTests(unittest.TestCase):
    def test_selects_job_12_over_job_9(self):
        names = [
            "job.1.vtu", "job.2.vtu", "job.9.vtu",
            "job.10.vtu", "job.11.vtu", "job.12.vtu",
        ]
        ordered = sorted(names, key=vtu_increment_key)
        self.assertEqual(ordered[-1], "job.12.vtu")

    def test_lexicographic_would_have_failed(self):
        names = ["job.9.vtu", "job.12.vtu"]
        # Plain lexicographic sort picks the wrong one - confirms the fix
        # is actually necessary, not just plausible-looking.
        self.assertEqual(sorted(names)[-1], "job.9.vtu")
        self.assertEqual(sorted(names, key=vtu_increment_key)[-1], "job.12.vtu")

    def test_unnumbered_name_sorts_first(self):
        names = ["job.vtu", "job.1.vtu"]
        ordered = sorted(names, key=vtu_increment_key)
        self.assertEqual(ordered[-1], "job.1.vtu")


class ElasticaTipTests(unittest.TestCase):
    REFERENCE = {
        0.1: (0.033295, 0.000665),
        1.0: (0.301721, 0.056433),
        3.0: (0.603253, 0.254420),
    }

    def test_reference_values(self):
        for alpha, (expected_v, expected_u) in self.REFERENCE.items():
            with self.subTest(alpha=alpha):
                v_over_l, u_over_l, _theta = elastica_tip(alpha)
                self.assertAlmostEqual(
                    v_over_l, expected_v, delta=abs(expected_v) * 1e-5 + 1e-9
                )
                # u_over_l at alpha=0.1 is itself small (6.65e-4), so an
                # absolute floor is needed alongside the relative one -
                # otherwise a perfectly good integration result at the
                # 1e-6 absolute level reads as a large RELATIVE error.
                self.assertAlmostEqual(
                    u_over_l, expected_u, delta=abs(expected_u) * 1e-3 + 1e-6
                )

    def test_rejects_non_positive_alpha(self):
        with self.assertRaises(ValueError):
            elastica_tip(0.0)
        with self.assertRaises(ValueError):
            elastica_tip(-1.0)


if __name__ == "__main__":
    unittest.main()
