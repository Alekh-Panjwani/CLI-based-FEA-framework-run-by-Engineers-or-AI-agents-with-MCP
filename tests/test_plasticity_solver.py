"""
Unit tests for the plasticity solver side: the builder's material/ANALYSIS
guard, the benchmark material and its provenance, and the removal of the
temporary stop.

The generated CalculiX input and the solve itself are verified with real
solves (see the task's gates), not here.

Run with:
    python -m unittest tests.test_plasticity_solver -v
"""

import unittest
from pathlib import Path

from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions

REPO = Path(__file__).resolve().parent.parent
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}]
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]


class StubModel:
    """A stand-in that must never be asked to build anything: every guard
    under test must raise before the model is used."""

    def __init__(self):
        self.mesh = object()

    def add_model_keywords(self, *keywords):
        raise AssertionError("the guard should have raised before this")


def plastic_material():
    return {
        "name": "unit_plastic", "unit_system": "mm-N-MPa-t",
        "youngs_modulus": 21000.0, "poissons_ratio": 0.3, "yield_strength": 24.0,
        "plasticity": {
            "model": "von_mises_isotropic", "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0},
                                {"plastic_strain": 0.01, "true_stress": 76.5}],
        },
    }


def plain_material():
    return {"name": "unit_plain", "unit_system": "mm-N-MPa-t",
            "youngs_modulus": 210000.0, "poissons_ratio": 0.3}


def build(material, analysis, loads=None):
    return pygccx_builder.build_model(
        StubModel(), material, CONSTRAINTS, loads or LOADS,
        face_centroids={}, analysis=analysis,
    )


class BuilderGuardTests(unittest.TestCase):
    def test_plastic_material_without_opt_in_refused(self):
        for analysis in (None, AnalysisOptions(), AnalysisOptions(nlgeom=True)):
            with self.subTest(analysis=analysis):
                with self.assertRaises(PipelineError) as ctx:
                    build(plastic_material(), analysis)
                self.assertIn("does not switch plasticity on", str(ctx.exception))

    def test_opt_in_without_a_curve_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            build(plain_material(), AnalysisOptions(plasticity=True))
        self.assertIn("has no plasticity curve", str(ctx.exception))

    def test_plasticity_with_nlgeom_now_allowed(self):
        # D12 (2026-10-05): lifted - the builder's own guard (which re-checks
        # refuse_unsupported independently of run.py, see build_model's own
        # docstring) must now let nlgeom+plasticity THROUGH to
        # add_model_keywords rather than raise before it.
        with self.assertRaises(AssertionError) as ctx:
            build(plastic_material(), AnalysisOptions(nlgeom=True, plasticity=True))
        self.assertIn("the guard should have raised before this", str(ctx.exception))

    def test_plasticity_with_offset_refused(self):
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -5.0, 0],
                  "offset": [0, 0, 3.0]}]
        with self.assertRaises(PipelineError) as ctx:
            build(plastic_material(), AnalysisOptions(plasticity=True), loads)
        self.assertIn("offset", str(ctx.exception))

    def test_plasticity_with_pressure_refused(self):
        loads = [{"target": "TOP", "type": "pressure", "magnitude": 2.0}]
        with self.assertRaises(PipelineError) as ctx:
            build(plastic_material(), AnalysisOptions(plasticity=True), loads)
        self.assertIn("pressure", str(ctx.exception))


class BenchmarkMaterialTests(unittest.TestCase):
    def setUp(self):
        self.material = material_loader.load_material("benchmark_plastic")

    def test_loads_and_is_plastic(self):
        self.assertTrue(material_loader.has_plasticity(self.material))
        self.assertEqual(self.material["youngs_modulus"], 21000.0)
        self.assertEqual(self.material["poissons_ratio"], 0.3)
        self.assertEqual(self.material["yield_strength"], 24.0)

    def test_curve_is_the_specified_bilinear_table(self):
        curve = self.material["plasticity"]["hardening_curve"]
        self.assertEqual(
            [(p["plastic_strain"], p["true_stress"]) for p in curve],
            [(0.0, 24.0), (0.01, 76.5), (0.02, 129.0), (0.05, 286.5)],
        )

    def test_curve_arithmetic_is_consistent_with_the_tangent_modulus(self):
        e, tangent = 21000.0, 4200.0
        slope = e * tangent / (e - tangent)
        self.assertAlmostEqual(slope, 5250.0)
        for point in self.material["plasticity"]["hardening_curve"]:
            self.assertAlmostEqual(
                point["true_stress"], 24.0 + slope * point["plastic_strain"], places=9
            )

    def test_other_benchmark_materials_unchanged(self):
        for name in ("ss304", "le10_steel", "benchmark_soft"):
            with self.subTest(name=name):
                self.assertFalse(material_loader.has_plasticity(
                    material_loader.load_material(name)))


class ProvenanceTests(unittest.TestCase):
    def test_every_library_material_has_a_sources_entry(self):
        text = (REPO / "core" / "materials" / "sources.md").read_text(
            encoding="utf-8")
        for name in material_loader.available_materials():
            with self.subTest(name=name):
                self.assertRegex(text, rf"(?m)^## {name} ")


class TemporaryStopRemovedTests(unittest.TestCase):
    def test_run_py_no_longer_stops_plastic_runs(self):
        text = (REPO / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("solver side of plasticity is not built yet", text)
        self.assertNotIn("TEMPORARY (plasticity step A2)", text)


if __name__ == "__main__":
    unittest.main()
