"""
Unit tests for the plasticity-aware results side: plastic status, banner,
summary text, structured report file, report HTML status and the plastic-strain
viewer field.

Run with:
    python -m unittest tests.test_plasticity_results -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import frd_parser
from viewing import fields, report_writer

CURVE = [(0.0, 24.0), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5)]


def plastic_material(points=CURVE):
    return {
        "name": "plastic_unit_test",
        "display_name": "Plastic unit test material",
        "yield_strength": points[0][1],
        "plasticity": {
            "model": "von_mises_isotropic",
            "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [
                {"plastic_strain": e, "true_stress": s} for e, s in points
            ],
        },
    }


def plain_material(yield_strength=215.0):
    material = {"name": "plain", "display_name": "Plain steel"}
    if yield_strength is not None:
        material["yield_strength"] = yield_strength
    return material


def parsed(peak=102.665, peeq=None):
    out = {"mises": np.array([peak, peak / 2.0, 1.0])}
    if peeq is not None:
        out["peeq"] = np.array(peeq, dtype=float)
    return out


class PlasticStatusTests(unittest.TestCase):
    def test_plain_material_has_no_status(self):
        self.assertIsNone(frd_parser.plastic_status(parsed(), plain_material()))
        self.assertIsNone(frd_parser.plastic_status(parsed(), None))

    def test_elastic_state(self):
        status = frd_parser.plastic_status(parsed(10.0, [0.0, 0.0, 0.0]), plastic_material())
        self.assertEqual(status["state"], "elastic")
        self.assertTrue(status["passed"])
        self.assertEqual(status["nodes_yielded"], 0)
        self.assertEqual(status["max_peeq"], 0.0)

    def test_yielded_state_and_fields(self):
        status = frd_parser.plastic_status(
            parsed(102.665, [0.0, 0.005, 0.0149]), plastic_material()
        )
        self.assertEqual(status["state"], "yielded")
        self.assertTrue(status["passed"])
        self.assertEqual(status["nodes_yielded"], 2)
        self.assertEqual(status["nodes_total"], 3)
        self.assertAlmostEqual(status["max_peeq"], 0.0149)
        self.assertEqual(status["curve_limit_peeq"], 0.05)
        self.assertEqual(status["initial_yield_mpa"], 24.0)
        self.assertAlmostEqual(status["peak_mises_mpa"], 102.665)
        self.assertFalse(status["perfectly_plastic"])

    def test_exactly_at_curve_limit_is_yielded(self):
        status = frd_parser.plastic_status(parsed(peeq=[0.05]), plastic_material())
        self.assertEqual(status["state"], "yielded")

    def test_within_tolerance_above_limit_is_yielded(self):
        status = frd_parser.plastic_status(
            parsed(peeq=[0.05 * (1 + 5e-4)]), plastic_material()
        )
        self.assertEqual(status["state"], "yielded")

    def test_beyond_curve(self):
        status = frd_parser.plastic_status(parsed(peeq=[0.0, 0.0505]), plastic_material())
        self.assertEqual(status["state"], "beyond_curve")
        self.assertFalse(status["passed"])

    def test_missing_peeq_is_unavailable(self):
        status = frd_parser.plastic_status(parsed(), plastic_material())
        self.assertEqual(status["state"], "peeq_unavailable")
        self.assertFalse(status["passed"])
        self.assertIsNone(status["max_peeq"])
        self.assertIsNone(status["nodes_total"])

    def test_nonfinite_peeq_is_unavailable(self):
        status = frd_parser.plastic_status(parsed(peeq=[0.0, float("nan")]), plastic_material())
        self.assertEqual(status["state"], "peeq_unavailable")

    def test_empty_peeq_is_unavailable(self):
        status = frd_parser.plastic_status(parsed(peeq=[]), plastic_material())
        self.assertEqual(status["state"], "peeq_unavailable")

    def test_perfectly_plastic_is_never_beyond_curve(self):
        status = frd_parser.plastic_status(
            parsed(peeq=[0.5]), plastic_material(points=[(0.0, 24.0)])
        )
        self.assertEqual(status["state"], "yielded")
        self.assertTrue(status["perfectly_plastic"])
        self.assertIsNone(status["curve_limit_peeq"])

    def test_missing_mises_is_tolerated(self):
        status = frd_parser.plastic_status({"peeq": np.array([0.01])}, plastic_material())
        self.assertIsNone(status["peak_mises_mpa"])
        self.assertEqual(status["state"], "yielded")

    def test_status_is_json_serialisable_in_every_state(self):
        for peeq in (None, [0.0], [0.01], [0.06]):
            with self.subTest(peeq=peeq):
                status = frd_parser.plastic_status(parsed(peeq=peeq), plastic_material())
                json.dumps(status)


class YieldTextTests(unittest.TestCase):
    def test_plastic_peak_above_yield_is_never_called_invalid_by_the_old_logic(self):
        for peeq in ([0.0149], [0.0, 0.0]):
            with self.subTest(peeq=peeq):
                p = parsed(102.665, peeq)
                text = frd_parser.check_yield(p, plastic_material())
                banner = frd_parser.yield_banner(p, plastic_material())
                self.assertNotIn("EXCEEDS YIELD", text)
                self.assertNotIn("EXCEEDS YIELD", banner)
                self.assertNotIn("NOT VALID", text)
                self.assertNotIn("NOT VALID", banner)

    def test_banner_per_state(self):
        material = plastic_material()
        self.assertEqual(frd_parser.yield_banner(parsed(10.0, [0.0]), material), "")
        self.assertIn("PLASTIC RESULT", frd_parser.yield_banner(parsed(peeq=[0.0149]), material))
        self.assertIn("PAST THE END", frd_parser.yield_banner(parsed(peeq=[0.06]), material))
        self.assertIn("NOT AVAILABLE", frd_parser.yield_banner(parsed(), material))

    def test_check_yield_carries_the_headline(self):
        text = frd_parser.check_yield(parsed(peeq=[0.06]), plastic_material())
        self.assertIn("PAST THE END", text)

    def test_banner_none_material_is_empty(self):
        self.assertEqual(frd_parser.yield_banner(parsed(), None), "")

    def test_plain_material_behaviour_unchanged(self):
        self.assertIn("EXCEEDS YIELD", frd_parser.check_yield(parsed(400.0), plain_material()))
        self.assertIn("THIS RESULT IS NOT VALID",
                      frd_parser.yield_banner(parsed(400.0), plain_material()))
        self.assertEqual(frd_parser.yield_banner(parsed(50.0), plain_material()), "")
        self.assertIn("APPROACHING YIELD",
                      frd_parser.yield_banner(parsed(180.0), plain_material()))

    def test_plain_material_ignores_a_peeq_entry(self):
        p = parsed(400.0, [0.0149])
        self.assertIn("EXCEEDS YIELD", frd_parser.check_yield(p, plain_material()))


class PlasticityReportFileTests(unittest.TestCase):
    def test_file_written_with_structured_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            status = frd_parser.write_plasticity_report(
                parsed(peeq=[0.0, 0.0149]), plastic_material(), Path(tmp)
            )
            data = json.loads(run_layout.plasticity_report_file(Path(tmp)).read_text(encoding="utf-8"))
        self.assertEqual(data, status)
        self.assertEqual(data["state"], "yielded")
        self.assertIs(data["passed"], True)
        self.assertIsInstance(data["max_peeq"], float)

    def test_refused_for_a_plain_material(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError):
                frd_parser.write_plasticity_report(parsed(), plain_material(), Path(tmp))


class ReportHtmlTests(unittest.TestCase):
    def section(self, **data):
        base = {"max_displacement_mm": 1.0, "max_von_mises_mpa": 100.0}
        base.update(data)
        return {"data": base, "narrative": {"headline": "h", "detail": "d"}}

    def plastic_section(self, peeq):
        status = frd_parser.plastic_status(parsed(peeq=peeq), plastic_material())
        return self.section(yield_status="plastic", plasticity=status)

    def test_plastic_states_map_to_badges(self):
        cases = (([0.0149], "check pass"), ([0.06], "check fail"), (None, "check warn"))
        for peeq, expected in cases:
            with self.subTest(peeq=peeq):
                html = report_writer._html_key_numbers(self.plastic_section(peeq))
                self.assertIn(f'class="{expected}"', html)

    def test_plastic_strain_row_shown_only_when_available(self):
        self.assertIn("Max equivalent plastic strain",
                      report_writer._html_key_numbers(self.plastic_section([0.0149])))
        self.assertNotIn("Max equivalent plastic strain",
                         report_writer._html_key_numbers(self.plastic_section(None)))

    def test_elastic_run_mapping_unchanged(self):
        for status, expected in (("exceeds", "check fail"), ("approaching", "check warn"),
                                 (None, "check pass")):
            with self.subTest(status=status):
                html = report_writer._html_key_numbers(self.section(yield_status=status))
                self.assertIn(f'class="{expected}"', html)
                self.assertNotIn("plastic strain", html)


class FakeMesh:
    def __init__(self, **arrays):
        self.point_data = dict(arrays)


class PlasticStrainFieldTests(unittest.TestCase):
    def test_catalogue_entry(self):
        spec = fields.get_field("PEEQ")
        self.assertEqual(spec.source, "PEEQ")
        self.assertIsNone(spec.component)

    def test_offered_only_when_present(self):
        keys = [s.key for s in fields.available_fields(["U", "PEEQ"])]
        self.assertIn("PEEQ", keys)
        self.assertNotIn("PEEQ", [s.key for s in fields.available_fields(["U"])])

    def test_one_column_array_is_flattened(self):
        mesh = FakeMesh(PEEQ=np.full((4, 1), 0.01))
        values, name = fields.extract_scalar(mesh, fields.get_field("PEEQ"))
        self.assertEqual(values.shape, (4,))
        self.assertIn(name, mesh.point_data)

    def test_flat_array_is_unchanged(self):
        mesh = FakeMesh(PEEQ=np.full(4, 0.01))
        values, name = fields.extract_scalar(mesh, fields.get_field("PEEQ"))
        self.assertEqual(values.shape, (4,))

    def test_existing_scalar_field_unchanged(self):
        mesh = FakeMesh(ERROR=np.arange(4.0))
        values, name = fields.extract_scalar(mesh, fields.get_field("ERROR"))
        self.assertEqual(name, "ERROR")
        self.assertEqual(values.shape, (4,))


if __name__ == "__main__":
    unittest.main()
