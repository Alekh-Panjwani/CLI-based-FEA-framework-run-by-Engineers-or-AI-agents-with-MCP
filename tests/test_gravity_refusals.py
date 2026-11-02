"""
Unit tests for the GRAVITY refusals in solving.analysis_options.refuse_unsupported
(gravity with nlgeom, plasticity or a pressure load). Every refusal has a
deliberate-failure test: the same call WITHOUT the offending combination passes.

Run with:
    python -m unittest tests.test_gravity_refusals -v
"""

import unittest

from core.logging_setup import PipelineError
from solving.analysis_options import AnalysisOptions, refuse_unsupported
from solving.gravity_options import parse_gravity

GRAVITY = parse_gravity({"direction": [0, 0, -1]})
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -5.0, 0]}]
PRESSURE = [{"target": "TOP", "type": "pressure", "magnitude": 2.0}]


class GravityRefusalTests(unittest.TestCase):
    def test_gravity_alone_linear_passes(self):
        refuse_unsupported(AnalysisOptions(), [], None, GRAVITY)
        refuse_unsupported(AnalysisOptions(), FORCE, None, GRAVITY)

    def test_gravity_with_nlgeom_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True), FORCE, None, GRAVITY)
        self.assertIn("GRAVITY", str(ctx.exception))
        self.assertIn("large deflection", str(ctx.exception))

    def test_gravity_with_plasticity_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(plasticity=True), FORCE, None, GRAVITY)
        self.assertIn("plasticity", str(ctx.exception))

    def test_gravity_with_both_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True, plasticity=True), [], None, GRAVITY)
        self.assertIn("large deflection", str(ctx.exception))
        self.assertIn("plasticity", str(ctx.exception))

    def test_gravity_with_pressure_refused_even_when_linear(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(), PRESSURE, None, GRAVITY)
        text = str(ctx.exception)
        self.assertIn("pressure", text)
        self.assertIn("magnitude only", text)

    def test_pressure_without_gravity_still_passes_linear(self):
        refuse_unsupported(AnalysisOptions(), PRESSURE, None)      # deliberate-failure twin
        refuse_unsupported(AnalysisOptions(), PRESSURE, None, None)

    def test_nlgeom_without_gravity_unchanged(self):
        refuse_unsupported(AnalysisOptions(nlgeom=True), FORCE, None)     # twin: passes
        refuse_unsupported(AnalysisOptions(nlgeom=True), FORCE, None, None)
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True), PRESSURE, None, None)
        self.assertIn("Large-deflection analysis does not yet support", str(ctx.exception))

    def test_existing_three_argument_callers_still_valid(self):
        refuse_unsupported(AnalysisOptions(), FORCE, "XY")


if __name__ == "__main__":
    unittest.main()
