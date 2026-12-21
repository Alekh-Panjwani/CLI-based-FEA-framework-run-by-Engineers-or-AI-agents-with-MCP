"""
Unit tests for the plasticity ANALYSIS key, its refusals, the material/ANALYSIS
cross-check, and its configuration-file and Copy-a-run handling.

Run with:
    python -m unittest tests.test_plasticity_config -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from core.materials import material_loader
from solving.analysis_options import (
    AnalysisOptions,
    check_material_matches_analysis,
    parse_analysis,
    refuse_unsupported,
)
from tagging import config_patch, copy_run, setup_run

CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}]
PRESSURE = [{"target": "TOP", "type": "pressure", "magnitude": 2.0}]
OFFSET = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -5.0, 0],
           "offset": [0, 0, 3.0]}]


def render(analysis=None, symmetry_plane=None, loads=None):
    return setup_run.render_config(
        "ss304", CONSTRAINTS, loads or LOADS, "proj", "run_01",
        symmetry_plane=symmetry_plane, analysis=analysis,
    )


def run_text(text):
    namespace = {}
    exec(compile(text, "<run_config>", "exec"), namespace)
    return namespace


class ParseAnalysisPlasticityTests(unittest.TestCase):
    def test_none_means_no_plasticity(self):
        self.assertEqual(parse_analysis(None), AnalysisOptions(nlgeom=False, max_increments=100))
        self.assertFalse(parse_analysis(None).plasticity)

    def test_plasticity_alone_is_valid(self):
        options = parse_analysis({"plasticity": True})
        self.assertEqual(options, AnalysisOptions(nlgeom=False, max_increments=100, plasticity=True))

    def test_plasticity_with_max_increments(self):
        options = parse_analysis({"plasticity": True, "max_increments": 40})
        self.assertEqual(options.max_increments, 40)
        self.assertTrue(options.plasticity)

    def test_plasticity_false_is_valid(self):
        self.assertFalse(parse_analysis({"plasticity": False}).plasticity)

    def test_plasticity_wrong_type_raises(self):
        for bad in ("yes", 1, 0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(PipelineError):
                    parse_analysis({"plasticity": bad})

    def test_typo_key_still_raises(self):
        with self.assertRaises(PipelineError) as ctx:
            parse_analysis({"plasticty": True})
        self.assertIn("plasticty", str(ctx.exception))


class RefuseUnsupportedPlasticityTests(unittest.TestCase):
    def test_plasticity_with_nlgeom_now_allowed(self):
        # D12 (2026-10-05): lifted - nlgeom and plasticity together no longer
        # raise, with ordinary loads and no symmetry plane. See
        # tests/test_bar_finite_strain_validation.py for the new validation
        # case this combination is checked against.
        refuse_unsupported(AnalysisOptions(nlgeom=True, plasticity=True), LOADS, None)

    def test_plasticity_with_nlgeom_and_offset_still_refused(self):
        # D12.4: each of nlgeom/plasticity, alone or combined, with an
        # offset force, a pressure load or a symmetry plane stays refused.
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True, plasticity=True), OFFSET, None)
        self.assertIn("offset", str(ctx.exception))

    def test_plasticity_with_nlgeom_and_symmetry_still_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True, plasticity=True), LOADS, "XY")
        self.assertIn("symmetry plane", str(ctx.exception))

    def test_plasticity_with_offset_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(plasticity=True), OFFSET, None)
        message = str(ctx.exception)
        self.assertIn("Plasticity analysis does not yet support", message)
        self.assertIn("offset", message)

    def test_plasticity_with_pressure_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(plasticity=True), PRESSURE, None)
        self.assertIn("pressure", str(ctx.exception))

    def test_plasticity_with_symmetry_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(plasticity=True), LOADS, "XY")
        self.assertIn("symmetry plane", str(ctx.exception))

    def test_plasticity_with_plain_force_passes(self):
        refuse_unsupported(AnalysisOptions(plasticity=True), LOADS, None)

    def test_plasticity_with_zero_offset_passes(self):
        loads = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -1, 0],
                  "offset": [0.0, 0.0, 0.0]}]
        refuse_unsupported(AnalysisOptions(plasticity=True), loads, None)

    def test_linear_never_refuses(self):
        # G2.13.2.a round 2: pressure + offset force is now refused (own reason code); the rest stays open
        refuse_unsupported(AnalysisOptions(), PRESSURE, "XY")
        refuse_unsupported(AnalysisOptions(), OFFSET, "XY")
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(), PRESSURE + OFFSET, "XY")
        self.assertIn("moment", str(ctx.exception))

    def test_nlgeom_message_unchanged(self):
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(AnalysisOptions(nlgeom=True), PRESSURE, None)
        self.assertEqual(
            str(ctx.exception),
            "Large-deflection analysis does not yet support: the pressure load on "
            "'TOP'. These have not been validated for geometric nonlinearity, so "
            "the run is refused rather than risk a wrong answer. Remove them, or "
            "turn large deflection off.",
        )


class MaterialMatchTests(unittest.TestCase):
    def test_plastic_material_with_plasticity_ok(self):
        check_material_matches_analysis(AnalysisOptions(plasticity=True), "m", True)

    def test_plain_material_without_plasticity_ok(self):
        check_material_matches_analysis(AnalysisOptions(), "m", False)
        check_material_matches_analysis(AnalysisOptions(nlgeom=True), "m", False)

    def test_plastic_material_without_plasticity_refused(self):
        for options in (AnalysisOptions(), AnalysisOptions(nlgeom=True)):
            with self.subTest(options=options):
                with self.assertRaises(PipelineError) as ctx:
                    check_material_matches_analysis(options, "m", True)
                self.assertIn("does not switch plasticity on", str(ctx.exception))

    def test_plasticity_with_plain_material_refused(self):
        with self.assertRaises(PipelineError) as ctx:
            check_material_matches_analysis(AnalysisOptions(plasticity=True), "m", False)
        self.assertIn("has no plasticity curve", str(ctx.exception))


class RenderConfigPlasticityTests(unittest.TestCase):
    def test_plastic_round_trip(self):
        text = render({"plasticity": True, "max_increments": 100})
        namespace = run_text(text)
        self.assertEqual(namespace["ANALYSIS"], {"plasticity": True, "max_increments": 100})
        self.assertTrue(parse_analysis(namespace["ANALYSIS"]).plasticity)

    def test_plastic_round_trip_custom_increments(self):
        namespace = run_text(render({"plasticity": True, "max_increments": 50}))
        self.assertEqual(namespace["ANALYSIS"]["max_increments"], 50)

    def test_plastic_has_no_large_deflection_trailer(self):
        text = render({"plasticity": True, "max_increments": 100})
        self.assertNotIn("switches on large deflection", text)

    def test_both_flags_now_render_a_combined_block(self):
        # D12 (2026-10-05): lifted - both flags together now render ONE
        # ANALYSIS block carrying both, instead of raising.
        text = render({"plasticity": True, "nlgeom": True, "max_increments": 100})
        namespace = run_text(text)
        self.assertEqual(
            namespace["ANALYSIS"],
            {"plasticity": True, "nlgeom": True, "max_increments": 100},
        )
        options = parse_analysis(namespace["ANALYSIS"])
        self.assertTrue(options.plasticity)
        self.assertTrue(options.nlgeom)

    def test_combined_block_mentions_the_dedicated_schedule(self):
        text = render({"plasticity": True, "nlgeom": True, "max_increments": 100})
        self.assertIn("NL_PLASTIC_INITIAL_INCREMENT", text)

    def test_no_analysis_writes_nothing(self):
        self.assertNotIn("ANALYSIS", render(None))
        self.assertNotIn("ANALYSIS", render({"nlgeom": False}))

    def test_nlgeom_render_unchanged_in_kind(self):
        text = render({"nlgeom": True, "max_increments": 100})
        self.assertEqual(run_text(text)["ANALYSIS"], {"nlgeom": True, "max_increments": 100})
        self.assertIn("switches on large deflection", text)
        self.assertNotIn("plasticity", text)


class ConfigPatchPlasticityTests(unittest.TestCase):
    def test_existing_plastic_block_not_edited(self):
        text = render({"plasticity": True, "max_increments": 100})
        for new in (None, {"nlgeom": True, "max_increments": 100}):
            with self.subTest(new=new):
                result = config_patch.patch_analysis(text, new)
                self.assertFalse(result.ok)
                self.assertIn("Set up a new run", result.reason)

    def test_writing_plasticity_refused(self):
        result = config_patch.patch_analysis(render(None), {"plasticity": True})
        self.assertFalse(result.ok)
        self.assertIn("Set up a new run", result.reason)

    def test_nlgeom_patch_still_works(self):
        result = config_patch.patch_analysis(render(None), {"nlgeom": True, "max_increments": 100})
        self.assertTrue(result.ok)
        self.assertEqual(run_text(result.new_text)["ANALYSIS"],
                         {"nlgeom": True, "max_increments": 100})


def _plastic_material(name="plastic_unit_test"):
    return {
        "name": name,
        "unit_system": cfg.UNIT_SYSTEM,
        "youngs_modulus": 21000.0,
        "poissons_ratio": 0.3,
        "yield_strength": 24.0,
        "plasticity": {
            "model": "von_mises_isotropic",
            "stress_measure": "true",
            "strain_measure": "equivalent_plastic_logarithmic",
            "hardening_curve": [
                {"plastic_strain": 0.0, "true_stress": 24.0},
                {"plastic_strain": 0.01, "true_stress": 76.5},
            ],
        },
    }


def _plain_material(name="plain_unit_test"):
    return {"name": name, "unit_system": cfg.UNIT_SYSTEM,
            "youngs_modulus": 210000.0, "poissons_ratio": 0.3}


class CopyRunPlasticityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.object(material_loader, "LIBRARY_DIR", Path(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        for data in (_plastic_material(), _plain_material()):
            (Path(self._tmp.name) / f"{data['name']}.json").write_text(
                json.dumps(data), encoding="utf-8")

    def test_summarize_shows_plasticity(self):
        text = render({"plasticity": True, "max_increments": 100})
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(text))
        self.assertIn("Plasticity: ON (curve from the material)", lines)

    def test_summarize_unchanged_without_plasticity(self):
        for analysis in (None, {"nlgeom": True, "max_increments": 100}):
            with self.subTest(analysis=analysis):
                lines = copy_run.summarize(copy_run.read_snapshot_from_text(render(analysis)))
                self.assertFalse(any("Plasticity" in line for line in lines))

    def test_pairs(self):
        v = copy_run.validate_material_analysis
        self.assertIsNone(v("plastic_unit_test", {"plasticity": True}))
        self.assertIsNone(v("plain_unit_test", None))
        self.assertIsNone(v("plain_unit_test", {"nlgeom": True, "max_increments": 100}))
        self.assertIn("does not switch plasticity on", v("plastic_unit_test", None))
        self.assertIn("does not switch plasticity on",
                      v("plastic_unit_test", {"nlgeom": True, "max_increments": 100}))
        self.assertIn("has no plasticity curve", v("plain_unit_test", {"plasticity": True}))

    def test_unreadable_material_name(self):
        self.assertIn("cannot be read", copy_run.validate_material_analysis(object(), None))

    def test_missing_material_reports_reason(self):
        self.assertIn("not found", copy_run.validate_material_analysis("nope", None))


if __name__ == "__main__":
    unittest.main()
