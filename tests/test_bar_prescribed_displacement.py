"""
D1 (L2.2 follow-up): the validation case "bar_prescribed_displacement" (PK-6).

The closed form is E A delta / L, made ONLY from numbers the VALIDATION block states. The equilibrium
check of a displacement run cannot see a wrong prescribed value, so the case must fail when the value in
CONSTRAINTS (the value the solver honours) is wrong while VALIDATION states the right one.

Synthetic bar: the two-cube mesh of tests/equilibrium_cases.py (A = 1 mm^2, L = 2 mm), E = 193000 MPa,
delta = 0.1 mm -> 9650 N by hand. Real solves: the 400 x 20 x 20 beam, tet and hex, a coarse Smoke-size
mesh; a PASS there is DIRECTION ONLY. Every refusal has an allowed twin; the deliberate failures are
named "mutation" in the test names.

Run with:
    python -m unittest tests.test_bar_prescribed_displacement -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run as run_module
from core import pipeline_config as cfg
from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import displacement_validation as dv
from solving import displacement_options as dopt
from tagging import setup_config
from tagging.setup_run import render_config
from tests import _project_builder as beam
from tests import equilibrium_cases as ec
from tools import mesh_menu
from viewing import report_writer

E_MPA = 193000.0
DELTA = 0.1
ANALYTIC = 1.0 * 1.0 * E_MPA * DELTA / 2.0           # 9650 N, by hand (A = 1, L = 2)
MATERIAL = {"youngs_modulus": E_MPA}
STATED = {"delta": DELTA, "length": 2.0, "width": 1.0, "height": 1.0, "youngs_modulus": E_MPA}
VALIDATION = dict(STATED, case="bar_prescribed_displacement")
HOLD = {"target": "FIXED_END", "dof": [1, 2, 3]}


def driven(value=DELTA):
    return {"target": "LOAD_FACE", "dof": [1], "value": value}


def parsed_for(driven_total=ANALYTIC, fixed_total=None, displacement=DELTA):
    fixed_total = -driven_total if fixed_total is None else fixed_total
    per = {n: (fixed_total / len(ec.FIXED), 0.0, 0.0) for n in ec.FIXED}
    per.update({n: (driven_total / len(ec.LOADED), 0.0, 0.0) for n in ec.LOADED})
    parsed = ec.parsed_with_forces(per)
    disp = np.zeros((len(ec.NODE_IDS), 3))
    for n in ec.LOADED:
        disp[ec.NODE_IDS.index(n), 0] = displacement
    parsed["displacement"] = disp
    return parsed


def spec(constraint_value=DELTA, **stated):
    numbers = dict(STATED, **stated)
    return {"case": "bar_prescribed_displacement", **numbers,
            "constraints": [HOLD, driven(constraint_value)], "loads": []}


def run_case(parsed=None, spec_=None, material=MATERIAL):
    return dv.validate_bar_prescribed_displacement(
        parsed if parsed is not None else parsed_for(), ec.NODE_SETS,
        spec_ if spec_ is not None else spec(), material)


class ClosedFormTests(unittest.TestCase):
    def test_the_exact_synthetic_result_passes_both_gated_reactions(self):
        result = run_case()
        self.assertEqual(result.status, "PASS")
        self.assertEqual(len(result.gating), 2)
        for check in result.gating:
            self.assertAlmostEqual(check.simulated, check.expected, places=6)
            self.assertLess(abs(check.relative_error), 1e-9)
        self.assertAlmostEqual(result.given["expected_force_n"], ANALYTIC)

    def test_the_tip_displacement_is_reported_and_never_gates(self):
        result = run_case(parsed=parsed_for(displacement=5 * DELTA))     # BC wildly "wrong"
        tip = [c for c in result.checks if not c.gates]
        self.assertEqual(len(tip), 1)
        self.assertFalse(tip[0].passed)
        self.assertEqual(result.status, "PASS")                          # circular, so it never gates

    def test_a_negative_delta_expects_the_signs_to_follow(self):
        result = run_case(parsed=parsed_for(driven_total=-ANALYTIC, displacement=-DELTA),
                          spec_=spec(constraint_value=-DELTA, delta=-DELTA))
        self.assertEqual(result.status, "PASS")
        self.assertLess(result.gating[0].expected, 0)


class MutationTests(unittest.TestCase):
    """Each wrong input must FAIL. 'CONSTRAINTS value' mutations change only the value the solver would
    honour (so the synthetic reactions follow it) while VALIDATION still states the right delta."""

    def assertFails(self, result):
        self.assertEqual(result.status, "FAIL")
        self.assertFalse(result.passed)

    def test_mutation_constraints_value_times_point_nine_fails(self):
        self.assertFails(run_case(parsed=parsed_for(driven_total=0.9 * ANALYTIC),
                                  spec_=spec(constraint_value=0.9 * DELTA)))

    def test_mutation_constraints_value_sign_flipped_fails(self):
        self.assertFails(run_case(parsed=parsed_for(driven_total=-ANALYTIC),
                                  spec_=spec(constraint_value=-DELTA)))

    def test_mutation_value_dropped_drives_no_reaction_and_fails(self):
        self.assertFails(run_case(parsed=parsed_for(driven_total=0.0, fixed_total=0.0)))

    def test_mutation_driven_reaction_only_fails_even_if_supports_look_right(self):
        self.assertFails(run_case(parsed=parsed_for(driven_total=0.9 * ANALYTIC, fixed_total=-ANALYTIC)))

    def test_mutation_support_reaction_only_fails(self):
        self.assertFails(run_case(parsed=parsed_for(driven_total=ANALYTIC, fixed_total=-0.9 * ANALYTIC)))

    def test_mutation_driven_entry_omitted_from_the_held_set_is_refused_not_passed(self):
        sp = spec()
        sp["constraints"] = [HOLD]
        with self.assertRaises(PipelineError):
            run_case(spec_=sp)

    def test_mutation_modulus_wrong_in_the_stated_numbers_fails(self):
        self.assertFails(run_case(spec_=spec(youngs_modulus=0.9 * E_MPA)))

    def test_mutation_section_area_wrong_in_the_stated_numbers_fails(self):
        self.assertFails(run_case(spec_=spec(width=1.1)))
        self.assertFails(run_case(spec_=spec(height=0.9)))

    def test_mutation_length_wrong_in_the_stated_numbers_fails(self):
        self.assertFails(run_case(spec_=spec(length=2.2)))

    def test_mutation_stated_delta_wrong_fails_against_the_right_run(self):
        self.assertFails(run_case(spec_=spec(delta=0.9 * DELTA)))
        self.assertFails(run_case(spec_=spec(delta=-DELTA)))

    def test_the_expected_number_never_reads_the_constraints_value(self):
        # twin: a CONSTRAINTS value that differs from the stated delta changes nothing in the expected number
        a = run_case(spec_=spec(constraint_value=DELTA))
        b = run_case(spec_=spec(constraint_value=7.0))
        self.assertEqual(a.gating[0].expected, b.gating[0].expected)
        self.assertEqual(a.given["expected_force_n"], b.given["expected_force_n"])

    def test_a_tolerance_edge_passes_just_inside_and_fails_just_outside(self):
        tol = cfg.VALIDATION_PRESCRIBED_REACTION_REL_TOL
        self.assertEqual(run_case(parsed=parsed_for(
            driven_total=ANALYTIC * (1 + 0.99 * tol), fixed_total=-ANALYTIC)).status, "PASS")
        self.assertEqual(run_case(parsed=parsed_for(
            driven_total=ANALYTIC * (1 + 1.01 * tol), fixed_total=-ANALYTIC)).status, "FAIL")

    def test_value_times_point_nine_eight_and_one_oh_two_fail_at_the_one_percent_tolerance(self):
        # Was a PASS at the old 3 % for x0.98. Built the way the synthetic mutations are: the driven
        # reaction follows the CONSTRAINTS value, VALIDATION still states the right delta.
        for factor in (0.98, 1.02):
            with self.subTest(factor=factor):
                result = run_case(parsed=parsed_for(driven_total=factor * ANALYTIC,
                                                    fixed_total=-factor * ANALYTIC),
                                  spec_=spec(constraint_value=factor * DELTA))
                self.assertEqual(result.status, "FAIL")

    def test_the_measured_correct_case_end_effects_pass(self):
        # Twin of the above: the measured correct-case errors (TOLERANCES_2: 0.15 % on L/h 20, 0.61 % on
        # L/h 5) are inside the tolerance on both gated reactions.
        for error in (0.0016, 0.0062):
            with self.subTest(error=error):
                result = run_case(parsed=parsed_for(driven_total=ANALYTIC * (1 + error),
                                                    fixed_total=-ANALYTIC * (1 + error)))
                self.assertEqual(result.status, "PASS")

    def test_the_printed_tolerance_equals_the_applied_one_and_the_report_parser_reads_it(self):
        self.assertEqual(cfg.VALIDATION_PRESCRIBED_REACTION_REL_TOL, 0.01)
        text = run_case().report()
        self.assertIn("Tolerance          : 1.0%", text)
        printed = report_writer._parse_validation(text)["data"]["tolerance_percent"]
        self.assertEqual(printed, 1.0)
        self.assertEqual(printed / 100.0, cfg.VALIDATION_PRESCRIBED_REACTION_REL_TOL)


class RefusalTests(unittest.TestCase):
    def test_the_validator_refuses_loads_and_a_missing_result(self):
        sp = spec()
        sp["loads"] = [{"target": "LOAD_FACE", "type": "force", "vector": [0, 1, 0]}]
        with self.assertRaises(PipelineError):
            run_case(spec_=sp)
        parsed = parsed_for()
        del parsed["nodal_force"]
        with self.assertRaises(PipelineError):
            run_case(parsed=parsed)

    def test_the_validator_refuses_a_driven_tag_with_no_node(self):
        sets = dict(ec.NODE_SETS, LOAD_FACE=[])
        with self.assertRaises(PipelineError) as ctx:
            dv.validate_bar_prescribed_displacement(parsed_for(), sets, spec(), MATERIAL)
        self.assertIn("LOAD_FACE", str(ctx.exception))

    def test_the_pre_mesh_rule_accepts_the_good_block_and_ignores_other_cases(self):
        constraints = [HOLD, driven()]
        self.assertIsNone(dopt.bar_validation_refusal(VALIDATION, constraints))
        self.assertIsNone(dopt.bar_validation_refusal({"case": "cantilever_udl"}, [HOLD]))
        self.assertIsNone(dopt.bar_validation_refusal(None, [HOLD]))

    def test_the_pre_mesh_rule_needs_exactly_one_driven_entry_with_one_dof(self):
        self.assertIn("exactly one", dopt.bar_validation_refusal(VALIDATION, [HOLD]))
        two = [HOLD, driven(), {"target": "OTHER", "dof": [2], "value": 0.2}]
        self.assertIn("exactly one", dopt.bar_validation_refusal(VALIDATION, two))
        wide = [HOLD, {"target": "LOAD_FACE", "dof": [1, 2], "value": DELTA}]
        self.assertIn("exactly one dof", dopt.bar_validation_refusal(VALIDATION, wide))

    def test_the_pre_mesh_rule_needs_the_stated_numbers_and_names_each_missing_key(self):
        for key in dopt.BAR_VALIDATION_KEYS:
            block = {k: v for k, v in VALIDATION.items() if k != key}
            message = dopt.bar_validation_refusal(block, [HOLD, driven()])
            self.assertIn(key, message)
            self.assertIn("never reads delta from CONSTRAINTS", message)

    def test_the_pre_mesh_rule_refuses_bad_numbers_and_unknown_keys(self):
        for key, bad in (("delta", 0), ("delta", float("nan")), ("delta", True), ("delta", "0.1"),
                         ("length", 0), ("width", -1.0), ("height", float("inf")),
                         ("youngs_modulus", 0)):
            with self.subTest(key=key, bad=bad):
                block = dict(VALIDATION, **{key: bad})
                self.assertIsNotNone(dopt.bar_validation_refusal(block, [HOLD, driven()]))
        self.assertIn("target", dopt.bar_validation_refusal(
            dict(VALIDATION, target="LOAD_FACE"), [HOLD, driven()]))
        # twin: a negative delta is allowed
        self.assertIsNone(dopt.bar_validation_refusal(dict(VALIDATION, delta=-0.1), [HOLD, driven(-0.1)]))

    def test_the_case_is_in_the_configurable_list_and_the_available_text(self):
        self.assertIn("bar_prescribed_displacement", setup_config.VALIDATION_CASES)
        self.assertIn("bar_prescribed_displacement", setup_config.available_cases_text())


class HeadlessConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.make_project(Path(self._tmp.name))
        beam.write_run(self.project, "r0")          # an earlier run, so the new run's tags can be replicated

    def problems(self, **extra):
        base = {"material": "ss304", "constraints": [HOLD, driven()], "loads": [],
                "validation": VALIDATION}
        base.update(extra)
        return setup_config.validate_config(self.project, "r1", base)

    def test_a_valid_configuration_has_no_problem(self):
        self.assertEqual(self.problems(), [])

    def test_no_driven_entry_is_refused(self):
        text = " ".join(self.problems(constraints=[HOLD], loads=beam.LOAD))
        self.assertIn("exactly one CONSTRAINTS entry", text)

    def test_missing_stated_number_is_refused(self):
        block = {k: v for k, v in VALIDATION.items() if k != "delta"}
        self.assertIn("delta", " ".join(self.problems(validation=block)))

    def test_plasticity_nlgeom_symmetry_gravity_and_loads_are_refused_with_the_case(self):
        refused = {
            "nlgeom": dict(analysis={"nlgeom": True}),
            "plasticity": dict(analysis={"plasticity": True}),
            "symmetry": dict(symmetry_plane="XY"),
            "gravity": dict(gravity={"direction": [0, -1, 0]}),
            "loads": dict(loads=beam.LOAD),
        }
        for name, extra in refused.items():
            with self.subTest(combination=name):
                self.assertTrue(self.problems(**extra), name)

    def test_headless_write_keeps_the_stated_block_and_the_value(self):
        config = {"material": "ss304", "constraints": [HOLD, driven()], "loads": [],
                  "validation": VALIDATION}
        text = setup_config.render_from_config(self.project, "r1", config)
        self.assertIn("bar_prescribed_displacement", text)
        self.assertIn("'delta': 0.1", text)
        self.assertIn('"value": 0.1', text)

    def test_the_block_and_the_value_are_read_back_by_edit_values_and_copy_a_run(self):
        from tagging import copy_run, setup_run
        config = {"material": "ss304", "constraints": [HOLD, driven()], "loads": [],
                  "validation": VALIDATION}
        text = setup_config.render_from_config(self.project, "r1", config)
        self.assertEqual(copy_run.read_snapshot_from_text(text).constraints[1]["value"], 0.1)
        path = Path(self._tmp.name) / "run_config.py"
        path.write_text(text, encoding="utf-8")
        source, value = setup_run._extract_validation(path)
        self.assertEqual(value, VALIDATION)           # carried unchanged by a guided edit


class ReportTests(unittest.TestCase):
    def test_report_is_read_by_the_report_writer_and_the_failing_block_comes_first(self):
        result = run_case(parsed=parsed_for(driven_total=ANALYTIC, fixed_total=-0.5 * ANALYTIC))
        text = result.report()
        self.assertEqual(result.status, "FAIL")
        parsed = report_writer._parse_validation(text)
        self.assertIs(parsed["data"]["passed"], False)
        self.assertEqual(parsed["data"]["case"], "bar_prescribed_displacement")
        self.assertIn("bar_prescribed_displacement: FAIL", parsed["narrative"]["headline"])

    def test_passing_report_and_structured_data(self):
        result = run_case()
        data = result.as_data()
        self.assertEqual(data["status"], "PASS")
        self.assertIs(data["passed"], True)
        self.assertEqual(data["case"], "bar_prescribed_displacement")
        self.assertEqual(len(data["checks"]), 3)
        self.assertEqual([c["gates"] for c in data["checks"]], [True, True, False])
        json.dumps(data)
        self.assertIn("Stated in the VALIDATION block", result.report())
        self.assertIn("DIRECTION ONLY", result.report())


class RunPyRefusalTests(unittest.TestCase):
    """The pre-mesh refusal reaches run.py: nothing is meshed or solved."""

    def test_run_refuses_a_missing_stated_number_before_meshing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            block = {k: v for k, v in VALIDATION.items() if k != "delta"}
            text = render_config(
                material="ss304", constraints=[beam.FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": 0.1}],
                loads=[], project="beamcopy", run_name="r1",
                validation_source="VALIDATION = " + repr(block) + "\n")
            beam.write_run_text(project, "r1", text)
            with mock.patch("sys.stdout"), self.assertRaises(PipelineError) as ctx:
                run_module.run(project, "r1", export_vtu=False, quiet=True)
            self.assertIn("delta", str(ctx.exception))
            self.assertIn("Nothing was meshed or solved", str(ctx.exception))


BEAM_STATED = {"case": "bar_prescribed_displacement", "delta": 0.1, "length": 400.0, "width": 20.0,
               "height": 20.0, "youngs_modulus": E_MPA}
BEAM_EXPECTED = E_MPA * 20.0 * 20.0 * 0.1 / 400.0            # 19300 N, by hand


class RealSolveTests(unittest.TestCase):
    """Real CalculiX solves of the 400 x 20 x 20 beam, a coarse Smoke-size mesh (DIRECTION ONLY)."""

    def setUp(self):
        # The hex mesher leaves gmsh's Mesh.RecombineAll at 1 (a pre-existing leak, parked). Whatever
        # this test does, the option is put back so no later test in the process meshes with pyramids.
        self.addCleanup(self._reset_recombine)

    @staticmethod
    def _reset_recombine():
        from meshing import gmsh_import
        gmsh_import.init_gmsh().option.setNumber("Mesh.RecombineAll", 0)

    def _solve(self, mesher, value=0.1, stated=None, size=10.0):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = render_config(
                material="ss304",
                constraints=[beam.FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": value}],
                loads=[], project="beamcopy", run_name="r1",
                validation_source="VALIDATION = " + repr(stated or BEAM_STATED) + "\n")
            beam.write_run_text(project, "r1", text)
            if mesher == "hex":
                from meshing import mesh_sizing
                geometry = mesh_sizing.hex_geometry(next((project / "geometry").glob("*.step")))
                mesh_menu.build_run_hex_mesh(project, "r1", 20, 2, 2,
                                             geometry["side_a_tag"], geometry["side_b_tag"])
            else:
                # The hex mesher sets the gmsh option Mesh.RecombineAll = 1 and never resets it, so a
                # tet mesh built later in the SAME process comes out with pyramids that pygccx refuses
                # (found while writing this test; a pre-existing leak, parked, not fixed here). The
                # real commands run one mesh per process; the test resets the option itself.
                self._reset_recombine()
                mesh_menu.build_run_mesh(project, "r1", mesher, size)
            with mock.patch("sys.stdout"):
                code = run_module.run(project, "r1", export_vtu=False, quiet=True)
            results = run_layout.results_dir(run_layout.run_root(project, "r1"))
            data = json.loads(run_layout.validation_report_file(results).read_text(encoding="utf-8"))
            return code, data

    def _each_mesh(self):
        return ("tet", "hex")

    def test_the_right_value_passes_on_tet_and_hex(self):
        for mesher in self._each_mesh():
            with self.subTest(mesher=mesher):
                code, data = self._solve(mesher)
                self.assertEqual(data["status"], "PASS", data["checks"])
                self.assertEqual(code, 0)
                self.assertAlmostEqual(data["given"]["expected_force_n"], BEAM_EXPECTED, places=6)

    def test_mutation_only_the_constraints_value_changes_and_the_case_fails_on_tet_and_hex(self):
        for mesher in self._each_mesh():
            for wrong in (0.09, -0.1):
                with self.subTest(mesher=mesher, value=wrong):
                    code, data = self._solve(mesher, value=wrong)
                    self.assertEqual(data["status"], "FAIL")
                    self.assertEqual(code, 2)

    def test_mutation_a_wrong_stated_modulus_fails(self):
        code, data = self._solve("tet", stated=dict(BEAM_STATED, youngs_modulus=0.9 * E_MPA))
        self.assertEqual(data["status"], "FAIL")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
