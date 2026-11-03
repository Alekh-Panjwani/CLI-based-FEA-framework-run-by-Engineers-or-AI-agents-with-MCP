"""
O1.1 (chunk C4): the opt-in strain output and the maximum shear.

  * parse_analysis: the boolean key "strain" (default off), the refusal of anything else, the
    refusal together with plasticity;
  * build_model: E is added to the *EL FILE only when strain is on (the .inp of every other run is
    unchanged), PEEQ handling untouched;
  * every write path that touches ANALYSIS carries the key (a silently dropped key is a wrong result
    that looks fine): headless setup_config / render_config, config_patch.patch_analysis and
    patch_setup_values, the guided Edit values, the Copy-a-run large-deflection edit and its summary;
  * frd_parser: the TOSTRAIN block is read in the component order CalculiX writes (XX YY ZZ XY YZ ZX,
    MEASURED), the equivalent strain, and a file without the block parses exactly as before;
  * viewing/fields: the strain fields and the maximum shear, listed only when the data exist;
    the report's key-number row.

The solves themselves (uniaxial bar strain = stress / E, cantilever strain = M y / (E I), tet and hex)
are measured by the Builder's pipeline benchmark, outside the repository (BUILD_8.txt); this file holds
the deterministic pieces. Every test that guards a wrong-result risk is written so that a plausible
mutant (strain sign, component order, key not written, key dropped) fails it.

Run with:
    python -m unittest tests.test_strain_output -v
"""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import frd_parser
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from tagging import config_patch, copy_run, setup_config, setup_run
from tests import _project_builder as beam
from tests._scripted import typed
from tests.test_gravity_copy_run_menu import _Library
from viewing import fields as field_catalogue

FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]
STRAIN = {"strain": True}
NL_STRAIN = {"nlgeom": True, "max_increments": 100, "strain": True}
NL = {"nlgeom": True, "max_increments": 100}


def load_module(path):
    spec = importlib.util.spec_from_file_location("_strain_cfg", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def analysis_of(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_config.py"
        path.write_text(text, encoding="utf-8")
        return getattr(load_module(path), "ANALYSIS", None)


def rendered(analysis):
    return setup_run.render_config("ss304", FIXED, FORCE, "proj", "r1", analysis=analysis)


# --------------------------------------------------------------------------- #
# parse_analysis
# --------------------------------------------------------------------------- #
class ParseTests(unittest.TestCase):
    def test_default_is_off_and_equal_to_the_old_default(self):
        self.assertFalse(parse_analysis(None).strain)
        self.assertFalse(parse_analysis({"nlgeom": True}).strain)
        self.assertEqual(parse_analysis(None), AnalysisOptions(nlgeom=False, max_increments=100))

    def test_true_is_parsed_alone_and_with_nlgeom(self):
        self.assertTrue(parse_analysis({"strain": True}).strain)
        options = parse_analysis({"nlgeom": True, "strain": True, "max_increments": 20})
        self.assertEqual((options.nlgeom, options.strain, options.max_increments), (True, True, 20))
        self.assertFalse(parse_analysis({"strain": False}).strain)

    def test_anything_but_a_boolean_is_refused(self):
        for bad in ("yes", "True", 1, 0, None, [True], 1.0):
            with self.subTest(value=bad):
                with self.assertRaises(PipelineError) as ctx:
                    parse_analysis({"strain": bad})
                self.assertIn("'strain' must be True or False", str(ctx.exception))

    def test_a_misspelt_key_is_still_refused_and_strain_is_listed_as_allowed(self):
        with self.assertRaises(PipelineError) as ctx:
            parse_analysis({"strian": True})
        self.assertIn("strain", str(ctx.exception))
        self.assertIn("unrecognised", str(ctx.exception))

    def test_strain_with_plasticity_is_refused_in_this_slice(self):
        with self.assertRaises(PipelineError) as ctx:
            parse_analysis({"plasticity": True, "strain": True})
        self.assertIn("together with plasticity", str(ctx.exception))
        parse_analysis({"plasticity": True, "strain": False})        # the allowed twin


# --------------------------------------------------------------------------- #
# build_model: the request
# --------------------------------------------------------------------------- #
class _NodeSet:
    def __init__(self, name, ids):
        self.name, self.ids = name, tuple(ids)


class BuilderRequestTests(unittest.TestCase):
    SETS = {"FIXED_END": (1, 2, 3), "LOAD_FACE": (7, 8, 9)}

    def build(self, analysis, mat=None):
        model = mock.MagicMock()
        model.mesh.get_node_set_by_name.side_effect = lambda n: _NodeSet(n, self.SETS[n])
        mat = mat or {"name": "m", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
                      "poissons_ratio": 0.3}
        with mock.patch.object(pygccx_builder, "sk") as sk, mock.patch.object(pygccx_builder, "mk"):
            self.sk = sk
            pygccx_builder.build_model(model, mat, FIXED, list(FORCE),
                                       face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]},
                                       analysis=analysis)
        return list(sk.ElFile.call_args.args[0])

    def test_strain_adds_E_after_S(self):
        results = self.build(AnalysisOptions(strain=True))
        self.assertEqual([str(r.value) for r in results], ["S", "E"])

    def test_no_strain_key_requests_only_S_exactly_as_before(self):
        for analysis in (None, AnalysisOptions(), AnalysisOptions(nlgeom=True),
                         AnalysisOptions(strain=False)):
            with self.subTest(analysis=analysis):
                self.assertEqual([str(r.value) for r in self.build(analysis)], ["S"])

    def test_strain_with_nlgeom_also_requests_E(self):
        self.assertEqual([str(r.value) for r in self.build(AnalysisOptions(nlgeom=True, strain=True))],
                         ["S", "E"])

    def test_the_builder_refuses_strain_with_plasticity_through_the_parser(self):
        with self.assertRaises(PipelineError):
            parse_analysis({"plasticity": True, "strain": True})


# --------------------------------------------------------------------------- #
# write path 1: render_config / headless setup_config
# --------------------------------------------------------------------------- #
class RenderAndHeadlessTests(unittest.TestCase):
    def test_a_strain_only_block_is_written_and_read_back(self):
        self.assertEqual(analysis_of(rendered(STRAIN)), {"strain": True})

    def test_nlgeom_and_strain_are_both_written(self):
        self.assertEqual(analysis_of(rendered(NL_STRAIN)), NL_STRAIN)

    def test_no_strain_text_is_byte_identical_to_the_old_render(self):
        # the nlgeom block with and without the new key present as False; and no block at all
        self.assertEqual(rendered({"nlgeom": True, "max_increments": 100, "strain": False}),
                         rendered(NL))
        self.assertEqual(rendered({"strain": False}), rendered(None))
        self.assertNotIn("strain", rendered(NL))
        self.assertNotIn("ANALYSIS", rendered(None))
        self.assertIn('ANALYSIS = {"nlgeom": True, "max_increments": 100}\n', rendered(NL))

    def test_the_rendered_strain_file_is_refused_with_plasticity_loudly(self):
        with self.assertRaises(PipelineError):
            rendered({"plasticity": True, "strain": True})

    def test_headless_write_keeps_the_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            config = {"material": "ss304", "constraints": FIXED, "loads": FORCE, "analysis": STRAIN}
            text = setup_config.write_run_from_config(project, "r1", config).read_text(encoding="utf-8")
            self.assertEqual(analysis_of(text), {"strain": True})
            config["analysis"] = {"nlgeom": True, "strain": True}
            text = setup_config.write_run_from_config(project, "r2", config).read_text(encoding="utf-8")
            self.assertEqual(analysis_of(text), {"nlgeom": True, "max_increments": 100, "strain": True})

    def test_headless_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="base")
            for analysis, expected in (({"strain": "yes"}, "'strain' must be True or False"),
                                       ({"strain": True, "plasticity": True}, "plasticity")):
                with self.subTest(analysis=analysis):
                    config = {"material": "ss304", "constraints": FIXED, "loads": FORCE,
                              "analysis": analysis}
                    problems = "\n".join(setup_config.validate_config(project, "r1", config))
                    self.assertIn(expected, problems)


# --------------------------------------------------------------------------- #
# write path 2: config_patch
# --------------------------------------------------------------------------- #
class PatchTests(unittest.TestCase):
    def test_patch_analysis_inserts_and_matches_a_fresh_render(self):
        plain = rendered(None)
        for wanted in (STRAIN, NL_STRAIN):
            with self.subTest(wanted=wanted):
                result = config_patch.patch_analysis(plain, wanted)
                self.assertTrue(result.ok, getattr(result, "reason", ""))
                self.assertEqual(analysis_of(result.new_text), analysis_of(rendered(wanted)))
                self.assertEqual(result.new_text, rendered(wanted))

    def test_patch_analysis_removes_it_only_when_told_to(self):
        with_strain = rendered(STRAIN)
        removed = config_patch.patch_analysis(with_strain, None)
        self.assertTrue(removed.ok)
        self.assertIsNone(analysis_of(removed.new_text))
        self.assertEqual(removed.new_text, rendered(None))

    def test_patch_analysis_switches_between_strain_only_and_nlgeom_plus_strain(self):
        result = config_patch.patch_analysis(rendered(STRAIN), NL_STRAIN)
        self.assertEqual(result.new_text, rendered(NL_STRAIN))
        result = config_patch.patch_analysis(rendered(NL_STRAIN), STRAIN)
        self.assertEqual(result.new_text, rendered(STRAIN))

    def test_setup_values_with_a_strain_only_analysis_does_not_drop_it(self):
        # the old code kept only dicts with nlgeom/plasticity: a strain-only dict was discarded
        result = config_patch.patch_setup_values(rendered(None), "ss304", FIXED, FORCE, None, STRAIN)
        self.assertTrue(result.ok, getattr(result, "reason", ""))
        self.assertEqual(analysis_of(result.new_text), {"strain": True})

    def test_setup_values_unchanged_is_byte_identical_with_strain(self):
        for source in (rendered(STRAIN), rendered(NL_STRAIN)):
            analysis = analysis_of(source)
            result = config_patch.patch_setup_values(source, "ss304", FIXED, FORCE, None, analysis)
            self.assertTrue(result.ok, getattr(result, "reason", ""))
            self.assertEqual(result.new_text, source)

    def test_setup_values_that_loses_the_key_is_visible_as_a_change(self):
        # the explicit removal works (a deliberate edit), and is a change
        result = config_patch.patch_setup_values(rendered(STRAIN), "ss304", FIXED, FORCE, None, None)
        self.assertTrue(result.ok)
        self.assertIsNone(analysis_of(result.new_text))

    def test_a_plasticity_analysis_with_strain_is_refused_by_the_patcher(self):
        result = config_patch.patch_analysis(rendered(None), {"plasticity": True, "strain": True})
        self.assertFalse(result.ok)


# --------------------------------------------------------------------------- #
# write path 3: guided Edit values
# --------------------------------------------------------------------------- #
class EditValuesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.run_dir.mkdir(parents=True)
        beam.install_tags(self.run_dir)
        self.config = run_layout.config_file(self.run_dir)

    def write(self, analysis):
        text = rendered(analysis)
        self.config.write_bytes(text.encode("utf-8"))
        return text

    def edit(self, answers=None):
        answers = answers or {}
        out = io.StringIO()

        def fake_input(prompt):
            if "Write this configuration?" in out.getvalue()[-250:]:
                return ""
            asked = prompt + out.getvalue()[-600:]
            for key, value in answers.items():
                if key in asked:
                    return value
            if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1]:
                return "2"
            return ""

        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        return out.getvalue()

    def test_enter_on_every_question_keeps_a_strain_only_run_byte_identical(self):
        original = self.write(STRAIN)
        self.edit()
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)
        self.assertEqual(analysis_of(self.config.read_text(encoding="utf-8")), {"strain": True})

    def test_enter_on_every_question_keeps_nlgeom_plus_strain_byte_identical(self):
        original = self.write(NL_STRAIN)
        self.edit()
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_turning_large_deflection_on_keeps_the_strain_key(self):
        self.write(STRAIN)
        self.edit({"Should this analysis": "2"})
        self.assertEqual(analysis_of(self.config.read_text(encoding="utf-8")), NL_STRAIN)

    def test_turning_large_deflection_off_keeps_the_strain_key(self):
        self.write(NL_STRAIN)
        self.edit({"Should the results also include the strain?": "", "Should this analysis": "1"})        # Enter keeps the carried strain (D2 question)
        self.assertEqual(analysis_of(self.config.read_text(encoding="utf-8")), {"strain": True})

    def test_a_plain_run_gains_no_strain_key_from_an_edit(self):
        original = self.write(None)
        self.edit({"Should the results also include the strain?": "1", "Should this analysis": "2"})
        self.assertEqual(analysis_of(self.config.read_text(encoding="utf-8")), NL)
        self.edit({"Should the results also include the strain?": "1", "Should this analysis": "1"})
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)


# --------------------------------------------------------------------------- #
# write path 4: Copy a run
# --------------------------------------------------------------------------- #
class CopyRunTests(_Library):
    """The real cli.copy_run_menu. Edit menu (no validation): 1 force, 2 axis, 3 material,
    4 large deflection, 5 done; create: 1 = yes."""

    def make(self, analysis):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project_dir = self.projects / "proj"
        root = run_layout.run_root(self.project_dir, "r1")
        root.mkdir(parents=True)
        (self.project_dir / "project_config.py").write_text("PROJECT_NAME='proj'\n")
        self.source = run_layout.config_file(root)
        self.text = setup_run.render_config("steel_good", FIXED, FORCE, "proj", "r1", analysis=analysis)
        self.source.write_text(self.text, encoding="utf-8")
        beam.install_tags(root)
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def copy(self, *answers):
        with typed(*answers) as (scripted, out):
            cli.copy_run_menu("proj")
        return out.getvalue()

    def new_text(self):
        return run_layout.config_file(run_layout.run_root(self.project_dir, "my_copy")).read_text(
            encoding="utf-8")

    def test_snapshot_and_summary_show_the_strain_output(self):
        self.make(STRAIN)
        snapshot = copy_run.read_snapshot_from_text(self.text)
        self.assertEqual(snapshot.analysis, {"strain": True})
        self.assertIn("Strain output: ON", "\n".join(copy_run.summarize(snapshot)))
        self.make(None)
        plain = "\n".join(copy_run.summarize(copy_run.read_snapshot_from_text(self.text)))
        self.assertNotIn("Strain", plain)

    def test_a_copy_without_edits_keeps_the_key(self):
        self.make(STRAIN)
        self.copy("my_copy", "5", "1")
        self.assertEqual(self.new_text(), self.text)
        self.assertEqual(analysis_of(self.new_text()), {"strain": True})

    def test_large_deflection_on_in_a_copy_keeps_the_key(self):
        self.make(STRAIN)
        self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertEqual(analysis_of(self.new_text()), NL_STRAIN)

    def test_large_deflection_off_in_a_copy_keeps_the_key(self):
        self.make(NL_STRAIN)
        self.copy("my_copy", "4", "1", "5", "1")
        self.assertEqual(analysis_of(self.new_text()), {"strain": True})

    def test_a_plain_run_copied_with_large_deflection_gets_no_strain_key(self):
        self.make(None)
        self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertEqual(analysis_of(self.new_text()), NL)


# --------------------------------------------------------------------------- #
# frd_parser
# --------------------------------------------------------------------------- #
COMPONENTS = np.array([[1.0e-3, 2.0e-3, 3.0e-3, 4.0e-4, 5.0e-4, 6.0e-4],
                       [-2.0e-4, 1.0e-4, 0.5e-4, -7.0e-5, 8.0e-5, -9.0e-5]])


PSTEP = "    1PSTEP                         1           1           1          "


def _frd_text(with_strain):
    def row(i, vals):
        return f" -1{i:10d}" + "".join(f"{v: .5E}" for v in vals)

    lines = ["    1C", "    1UDATE              01.january.2026",
             "    2C                             2                                     1",
             " -1         1 0.00000E+00 0.00000E+00 0.00000E+00",
             " -1         2 1.00000E+00 0.00000E+00 0.00000E+00", " -3",
             PSTEP, "  100CL  101 1.000000000           2                     0    1           1",
             " -4  DISP        4    1", " -5  D1          1    2    1    0", " -5  D2          1    2    2    0",
             " -5  D3          1    2    3    0", " -5  ALL         1    2    0    0    1ALL",
             row(1, [0, 0, 0]), row(2, [1e-3, 0, 0]), " -3"]

    def block(name, comps, data):
        out = [PSTEP, "  100CL  101 1.000000000           2                     0    1           1",
               f" -4  {name:<10}6    1"]
        out += [f" -5  {c:<10}1    4{k:5d}{k2:5d}" for c, k, k2 in
                zip(comps, (1, 2, 3, 1, 2, 3), (1, 2, 3, 2, 3, 1))]
        out += [row(i + 1, data[i]) for i in range(len(data))] + [" -3"]
        return out

    stress = np.array([[10.0, 0, 0, 0, 0, 0], [20.0, 0, 0, 0, 0, 0]])
    lines += block("STRESS", ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"), stress)
    if with_strain:
        lines += block("TOSTRAIN", ("EXX", "EYY", "EZZ", "EXY", "EYZ", "EZX"), COMPONENTS)
    return "\n".join(lines + [" 9999", ""])


class FrdParserTests(unittest.TestCase):
    def parse(self, with_strain):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "job.frd"
            path.write_text(_frd_text(with_strain), encoding="utf-8")
            return frd_parser.parse_frd(path)

    def test_the_components_arrive_in_the_order_the_file_writes_them(self):
        parsed = self.parse(True)
        np.testing.assert_allclose(parsed["strain"], COMPONENTS, rtol=1e-5)
        # distinct values per component: a swapped pair or a flipped sign cannot pass
        self.assertEqual(parsed["strain"].shape, (2, 6))
        self.assertGreater(parsed["strain"][0, 3], 0)         # XY, not YZ or ZX
        self.assertLess(parsed["strain"][1, 0], 0)            # the sign of EXX is kept

    def test_the_stress_block_is_untouched_by_the_strain_block(self):
        with_strain, without = self.parse(True), self.parse(False)
        np.testing.assert_array_equal(with_strain["stress"], without["stress"])
        np.testing.assert_array_equal(with_strain["mises"], without["mises"])

    def test_a_file_without_the_block_parses_exactly_as_before(self):
        parsed = self.parse(False)
        self.assertNotIn("strain", parsed)
        self.assertNotIn("strain_eq", parsed)
        self.assertEqual(set(parsed), {"node_ids", "displacement", "disp_magnitude", "step_time",
                                       "stress", "mises"})

    def test_equivalent_strain_matches_an_independent_formula(self):
        parsed = self.parse(True)
        for i, e in enumerate(parsed["strain"]):
            t = np.array([[e[0], e[3], e[5]], [e[3], e[1], e[4]], [e[5], e[4], e[2]]])
            dev = t - np.trace(t) / 3.0 * np.eye(3)
            self.assertAlmostEqual(parsed["strain_eq"][i], float(np.sqrt(2.0 / 3.0 * np.sum(dev * dev))),
                                   places=14)

    def test_equivalent_strain_of_an_elastic_uniaxial_state(self):
        nu = 0.29
        e = np.array([[1.0e-3, -nu * 1.0e-3, -nu * 1.0e-3, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(frd_parser.equivalent_strain(e)[0]), 2.0 / 3.0 * (1 + nu) * 1.0e-3,
                               places=15)
        # incompressible uniaxial: equals the axial strain (the nu_eff = 0.5 meaning)
        e = np.array([[1.0e-3, -0.5e-3, -0.5e-3, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(float(frd_parser.equivalent_strain(e)[0]), 1.0e-3, places=15)
        # tensor shear: pure shear e_xy = g gives sqrt(4/3) * g
        e = np.array([[0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0]])
        self.assertAlmostEqual(float(frd_parser.equivalent_strain(e)[0]), np.sqrt(4.0 / 3.0) * 1.0e-3,
                               places=15)

    def test_the_arrays_are_saved_in_the_npz_only_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            for with_strain in (True, False):
                path = Path(tmp) / f"job_{with_strain}.frd"
                path.write_text(_frd_text(with_strain), encoding="utf-8")
                out = Path(tmp) / f"out_{with_strain}"
                (out / "raw").mkdir(parents=True)
                npz, _ = frd_parser.save_results(
                    frd_parser.parse_frd(path), out,
                    material={"name": "m", "unit_system": "mm-N-MPa-t", "youngs_modulus": 2.0e5,
                              "poissons_ratio": 0.3, "yield_strength": 250.0})
                keys = set(np.load(npz).files)
                self.assertEqual({"strain", "strain_eq"} <= keys, with_strain)

    def test_the_plastic_validators_read_peeq_only(self):
        # verified by reading: none of the plastic modules mentions the strain arrays or block
        import inspect
        from postprocessing import clean_peeq, plastic_ld_reference, plastic_ld_validation, validation
        for module in (plastic_ld_validation, plastic_ld_reference, clean_peeq, validation):
            source = inspect.getsource(module)
            for needle in ("TOSTRAIN", '"strain"', "'strain'", "strain_eq"):
                self.assertNotIn(needle, source, f"{module.__name__} reads {needle}")


# --------------------------------------------------------------------------- #
# viewing/fields
# --------------------------------------------------------------------------- #
class _FakeMesh:
    def __init__(self, point_data):
        self.point_data = point_data


class FieldTests(unittest.TestCase):
    PLAIN_KEYS = ["U", "S", "S_Mises", "S_Principal", "RF", "ERROR"]
    STRAIN_KEYS = PLAIN_KEYS + ["E", "E_Mises", "E_Principal"]

    def test_strain_fields_and_only_those_appear_when_the_vtu_carries_strain(self):
        plain = [s.key for s in field_catalogue.available_fields(self.PLAIN_KEYS)]
        with_strain = [s.key for s in field_catalogue.available_fields(self.STRAIN_KEYS)]
        new = [k for k in with_strain if k not in plain]
        self.assertEqual(new, ["E_xx", "E_yy", "E_zz", "E_xy", "E_yz", "E_zx", "E_eq"])
        for key in new:
            self.assertNotIn(key, plain)

    def test_a_plain_vtu_gets_only_the_derived_shear_beyond_the_old_list(self):
        old = ["S_Mises", "S_max", "S_mid", "S_min", "S_worst", "U", "U_x", "U_y", "U_z", "RF", "ERROR"]
        plain = [s.key for s in field_catalogue.available_fields(self.PLAIN_KEYS)]
        self.assertEqual(plain[:len(old)], old)                        # existing order unchanged
        self.assertEqual(plain[len(old):], ["S_shear_max"])

    def test_the_catalogue_prefix_is_unchanged(self):
        keys = [s.key for s in field_catalogue.FIELD_CATALOGUE]
        self.assertEqual(keys[:12], ["S_Mises", "S_max", "S_mid", "S_min", "S_worst", "U", "U_x", "U_y",
                                     "U_z", "RF", "ERROR", "PEEQ"])

    def test_max_shear_is_half_the_principal_range(self):
        mesh = _FakeMesh({"S_Principal": np.array([[-5.0, 0.0, 5.0, 5.0], [-1.0, 1.0, 9.0, 9.0]])})
        values, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_shear_max"))
        np.testing.assert_allclose(values, [5.0, 5.0])
        # uniaxial tension sigma: (sigma - 0) / 2
        mesh = _FakeMesh({"S_Principal": np.array([[0.0, 0.0, 48.25, 48.25]])})
        values, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("S_shear_max"))
        self.assertAlmostEqual(float(values[0]), 24.125)

    def test_strain_components_and_the_equivalent_strain(self):
        e = COMPONENTS
        mises = np.array([0.6, 0.2])
        mesh = _FakeMesh({"E": e.copy(), "E_Mises": mises})
        for key, column in (("E_xx", 0), ("E_yy", 1), ("E_zz", 2), ("E_xy", 3), ("E_yz", 4), ("E_zx", 5)):
            values, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field(key))
            np.testing.assert_array_equal(values, e[:, column])
        values, _ = field_catalogue.extract_scalar(mesh, field_catalogue.get_field("E_eq"))
        np.testing.assert_allclose(values, mises * 2.0 / 3.0)

    def test_the_equivalent_strain_field_equals_the_parsers_number(self):
        # ccx2paraview's E_Mises is the stress formula applied to the strain; the catalogue's 2/3 turns
        # it into the parser's sqrt(2/3 dev:dev)
        e = COMPONENTS
        ccx = np.array([np.sqrt(0.5 * ((x[0] - x[1]) ** 2 + (x[1] - x[2]) ** 2 + (x[2] - x[0]) ** 2
                                       + 6 * (x[3] ** 2 + x[4] ** 2 + x[5] ** 2))) for x in e])
        values, _ = field_catalogue.extract_scalar(_FakeMesh({"E_Mises": ccx}),
                                                   field_catalogue.get_field("E_eq"))
        np.testing.assert_allclose(values, frd_parser.equivalent_strain(e), rtol=1e-12)

    def test_the_strain_label_follows_nlgeom(self):
        self.assertIn("Lagrange strain", field_catalogue.strain_kind_label(True))
        self.assertNotIn("Lagrange", field_catalogue.strain_kind_label(False))
        self.assertIn("small-strain", field_catalogue.strain_kind_label(False))


# --------------------------------------------------------------------------- #
# report key numbers
# --------------------------------------------------------------------------- #
class ReportTests(unittest.TestCase):
    def key_numbers(self, with_strain, nlgeom=False):
        from viewing import report_writer
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            results = run_layout.results_dir(run_dir)
            results.mkdir(parents=True)
            frd = results / "raw" / "job.frd"
            frd.parent.mkdir(parents=True)
            frd.write_text(_frd_text(with_strain), encoding="utf-8")
            (run_dir / "run_config.py").write_text(rendered(NL_STRAIN if nlgeom else STRAIN)
                                                   if with_strain else rendered(None), encoding="utf-8")
            with mock.patch.object(run_layout, "frd_files", return_value=[frd]), \
                    mock.patch.object(report_writer, "_read_text", return_value=""), \
                    mock.patch.object(run_layout, "config_file", return_value=run_dir / "run_config.py"):
                return report_writer._data_key_numbers(results, None, run_dir)

    def test_the_row_exists_only_for_a_strain_run(self):
        plain = self.key_numbers(False)
        self.assertEqual(set(plain["data"]), {"max_displacement_mm", "max_von_mises_mpa", "yield_status"})
        data = self.key_numbers(True)["data"]
        self.assertAlmostEqual(data["max_abs_strain_xx"], 1.0e-3, places=9)
        self.assertGreater(data["max_equivalent_strain"], 0)
        self.assertIn("small-strain", data["strain_kind"])

    def test_the_label_says_lagrange_when_nlgeom_is_on(self):
        self.assertIn("Lagrange strain", self.key_numbers(True, nlgeom=True)["data"]["strain_kind"])


if __name__ == "__main__":
    unittest.main()
