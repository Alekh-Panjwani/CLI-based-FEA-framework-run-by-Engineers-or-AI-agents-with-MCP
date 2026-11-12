"""
Unit tests for tagging/config_patch.check_validation_matches_loads() (the
strict, solve-time VALIDATION-vs-LOADS consistency check) and run.py's
MATERIAL handling.

Run with:
    python -m unittest tests.test_config_checks -v
"""

import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from core.logging_setup import PipelineError
from tagging import config_patch


class ForceConsistencyTests(unittest.TestCase):
    def test_matching_force_passes(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -250}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_sign_flipped_refused(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": 250}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIsNotNone(msg)
        self.assertIn("250", msg)
        self.assertIn("-250", msg)

    def test_magnitude_off_refused(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -100}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIsNotNone(msg)
        self.assertIn("-100", msg)
        self.assertIn("-250", msg)

    def test_rounding_noise_passes(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250.0001, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -250.0}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_relative_tolerance_boundary(self):
        # 1e-3 relative: -250 * 1.0005 is within tolerance, -250*1.002 is not
        loads_ok = [{"target": "LOAD", "type": "force", "vector": [0, -250.125, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -250.0}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads_ok, validation))

        loads_bad = [{"target": "LOAD", "type": "force", "vector": [0, -250.75, 0]}]
        self.assertIsNotNone(config_patch.check_validation_matches_loads(loads_bad, validation))

    def test_near_zero_uses_absolute_floor(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, 5e-10, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": 0.0}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_multiple_loads_summed(self):
        loads = [
            {"target": "LOAD_A", "type": "force", "vector": [0, -150, 0]},
            {"target": "LOAD_B", "type": "force", "vector": [0, -100, 0]},
        ]
        validation = {"case": "x", "target": "LOAD_A", "direction": 1, "force": -250}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_multiple_loads_summed_refused_when_wrong(self):
        loads = [
            {"target": "LOAD_A", "type": "force", "vector": [0, -150, 0]},
            {"target": "LOAD_B", "type": "force", "vector": [0, -100, 0]},
        ]
        validation = {"case": "x", "target": "LOAD_A", "direction": 1, "force": -150}
        self.assertIsNotNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_pressure_load_ignored_by_force_rule(self):
        loads = [
            {"target": "LOAD", "type": "force", "vector": [0, -250, 0]},
            {"target": "SIDE", "type": "pressure", "magnitude": 999.0},
        ]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -250}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))


class PressureConsistencyTests(unittest.TestCase):
    def test_matching_pressure_passes(self):
        loads = [{"target": "TOP", "type": "pressure", "magnitude": 0.5}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.5}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_pressure_magnitude_mismatch_refused(self):
        loads = [{"target": "TOP", "type": "pressure", "magnitude": 0.5}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.2}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIsNotNone(msg)
        self.assertIn("0.2", msg)
        self.assertIn("0.5", msg)

    def test_pressure_sign_ignored_magnitude_only(self):
        # Opposite sign, same magnitude - the pressure rule compares magnitude
        # only (see check_validation_matches_loads's own docstring for why:
        # the validator itself and its own separate "expected_sign" key treat
        # pressure sign as untrustworthy on its own).
        loads = [{"target": "TOP", "type": "pressure", "magnitude": -0.5}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.5}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_no_pressure_load_present_is_refused(self):
        # Changed on purpose (loop 2026-11-05_headless-udl-refusal, D2): the rule now refuses an ABSENT
        # pressure load instead of returning None (the measured false PASS of D16).
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.5}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIsNotNone(msg)
        self.assertIn("has no pressure load to check against", msg)
        self.assertIn("0.5 MPa", msg)
        self.assertIn("load type(s) present: force", msg)
        self.assertIn("absent", msg)
        self.assertNotIn("disagrees with the load actually applied", msg)


class AbsentPressureLoadTests(unittest.TestCase):
    """The refusal of a VALIDATION "pressure" key with no pressure-type LOADS entry (D16, 2026-11-05)."""

    UDL = {"case": "cantilever_udl", "target": "END", "direction": 1, "pressure": 0.1}

    def refusal(self, loads, validation=None):
        return config_patch.check_validation_matches_loads(loads, validation or self.UDL)

    def test_force_minus_300_and_minus_500_are_both_refused(self):
        for newton in (-300.0, -500.0):
            msg = self.refusal([{"target": "END", "type": "force", "vector": [0, newton, 0]}])
            self.assertIsNotNone(msg, newton)
            self.assertIn("load type(s) present: force", msg)
            self.assertIn("0.1 MPa", msg)

    def test_empty_loads_is_refused_and_says_so(self):
        msg = self.refusal([])
        self.assertIsNotNone(msg)
        self.assertIn("none (LOADS is empty)", msg)

    def test_every_load_type_present_is_named(self):
        loads = [{"target": "A", "type": "force", "vector": [0, 1, 0]},
                 {"target": "B", "type": "moment"}, {"target": "C", "type": "force", "vector": [1, 0, 0]}]
        self.assertIn("load type(s) present: force, moment", self.refusal(loads))

    def test_the_validation_value_is_named_by_magnitude(self):
        msg = self.refusal([], dict(self.UDL, pressure=-0.25))
        self.assertIn("0.25 MPa", msg)

    def test_matching_pressure_still_passes_whatever_the_sign_or_zero(self):
        for load, wanted in ((0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.0, 0.0)):
            loads = [{"target": "END", "type": "pressure", "magnitude": load}]
            self.assertIsNone(self.refusal(loads, dict(self.UDL, pressure=wanted)), (load, wanted))

    def test_a_wrong_magnitude_keeps_its_own_wording(self):
        msg = self.refusal([{"target": "END", "type": "pressure", "magnitude": 0.5}])
        self.assertIn("disagrees with the load actually applied", msg)
        self.assertNotIn("no pressure load to check against", msg)

    def test_force_validation_without_a_force_load_is_still_the_old_force_rule(self):
        msg = self.refusal([], {"case": "x", "target": "A", "direction": 1, "force": -300})
        self.assertIn("disagrees with the load actually applied", msg)

    def test_nafems_le10_style_block_is_not_checked(self):
        self.assertIsNone(self.refusal([], {"case": "nafems_le10", "target": "A"}))

    def test_through_validate_config(self):
        from tagging import setup_config
        from tests.test_known_answer_guided import GuidedKnownAnswerFixture

        class _Fixture(GuidedKnownAnswerFixture):
            def runTest(self):
                pass
        fixture = _Fixture()
        fixture.setUp()
        try:
            for newton in (-300.0, -500.0):
                config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                          "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, newton, 0.0]}],
                          "validation": {"case": "cantilever_udl", "target": "LOAD_FACE", "direction": 1,
                                         "pressure": 0.1, "length": 400.0, "width": 20.0, "height": 20.0,
                                         "expected_sign": -1}}
                problems = setup_config.validate_config(fixture.make_project(), "my_run", config)
                self.assertTrue(any("has no pressure load to check against" in p for p in problems), problems)
        finally:
            fixture.tearDown()

    def test_through_the_presolve_check_id(self):
        from solving import presolve_checks as pc
        found = pc.check_presolve(
            constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]}],
            loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -300.0, 0.0]}],
            symmetry_plane=None, gravity_spec=None, validation_spec=self.UDL,
            material_name="ss304", analysis_spec=None)
        mismatches = [f for f in found if f.id == "VALIDATION_LOAD_MISMATCH"]
        self.assertEqual(len(mismatches), 1, [f.id for f in found])
        self.assertIn("has no pressure load to check against", mismatches[0].message)
        self.assertNotIn("disagrees with the load actually applied", mismatches[0].message)


class NoCheckCasesTests(unittest.TestCase):
    def test_nafems_le10_unaffected(self):
        loads = [{"target": "LOAD", "type": "pressure", "magnitude": 1.0}]
        validation = {
            "case": "nafems_le10", "point": [0, 0, 0], "component": "yy", "reference": -5.38,
        }
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))

    def test_no_validation_block(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, None))

    def test_force_without_direction_no_check(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "x", "target": "LOAD", "force": -250}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))


class ErrorTextTests(unittest.TestCase):
    def test_force_mismatch_message_contains_both_numbers(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "x", "target": "LOAD", "direction": 1, "force": -100}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIn("-100", msg)
        self.assertIn("-250", msg)
        self.assertIn("VALIDATION", msg)
        self.assertIn("LOADS", msg)

    def test_pressure_mismatch_message_contains_both_numbers(self):
        loads = [{"target": "TOP", "type": "pressure", "magnitude": 0.5}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.2}
        msg = config_patch.check_validation_matches_loads(loads, validation)
        self.assertIn("0.2", msg)
        self.assertIn("0.5", msg)


class MaterialErrorTests(unittest.TestCase):
    """run.py's MATERIAL handling: missing or non-string raises PipelineError,
    not a raw AttributeError. Exercises run.py's own logic directly via a
    minimal reproduction of its getattr/isinstance check, since importing
    run.py's run() function would require a full project/mesh/solver
    environment - the check itself is two lines, tested in isolation here."""

    def _check(self, run_config_ns):
        material_name = getattr(run_config_ns, "MATERIAL", None)
        if not isinstance(material_name, str) or not material_name:
            raise PipelineError(
                "run_config.py defines no MATERIAL (or MATERIAL is not a non-empty "
                "string) - add a line such as MATERIAL = \"ss304\"."
            )
        return material_name

    def test_missing_material_raises_pipeline_error(self):
        class RunConfig:
            pass

        with self.assertRaises(PipelineError) as ctx:
            self._check(RunConfig())
        self.assertIn("MATERIAL", str(ctx.exception))
        self.assertNotIsInstance(ctx.exception, AttributeError)

    def test_non_string_material_refused(self):
        class RunConfig:
            MATERIAL = None

        with self.assertRaises(PipelineError):
            self._check(RunConfig())

    def test_empty_string_material_refused(self):
        class RunConfig:
            MATERIAL = ""

        with self.assertRaises(PipelineError):
            self._check(RunConfig())

    def test_integer_material_refused(self):
        class RunConfig:
            MATERIAL = 304

        with self.assertRaises(PipelineError):
            self._check(RunConfig())

    def test_valid_material_passes(self):
        class RunConfig:
            MATERIAL = "ss304"

        self.assertEqual(self._check(RunConfig()), "ss304")

    def test_real_run_py_raises_pipeline_error_not_attribute_error(self):
        """End-to-end: a real run.py invocation against a run_config.py with
        no MATERIAL line raises PipelineError, confirmed via run.run()
        itself (not a reimplementation), on a disposable scratch project."""
        import tempfile
        import run as run_module
        from tests import _project_builder as builder

        with tempfile.TemporaryDirectory() as tmp:
            dst = builder.make_project(Path(tmp), "scratch_beam")
            run_dir = builder.write_run_text(
                dst, "my_first_run", builder.run_config_text("linear_beam"))
            config_path = run_layout.config_file(run_dir)
            text = config_path.read_text(encoding="utf-8")
            lines = [ln for ln in text.splitlines(keepends=True) if not ln.startswith("MATERIAL = ")]
            config_path.write_text("".join(lines), encoding="utf-8")

            with self.assertRaises(PipelineError) as ctx:
                run_module.run(project_dir=dst, run_name="my_first_run", export_vtu=False, quiet=True)
            self.assertIn("MATERIAL", str(ctx.exception))


class ExtraForceBesidePressureTests(unittest.TestCase):
    """A cantilever_udl block with a pressure load AND a force load is refused (2026-11-13, D2)."""

    UDL = {"case": "cantilever_udl", "target": "END", "direction": 1, "pressure": 0.1}
    PRESSURE = {"target": "TOP", "type": "pressure", "magnitude": 0.1}
    FORCE = {"target": "END", "type": "force", "vector": [0.0, -50.0, 0.0]}

    def refusal(self, loads, validation=None):
        return config_patch.check_validation_matches_loads(loads, validation or self.UDL)

    def test_pressure_plus_force_is_refused_with_what_to_remove(self):
        msg = self.refusal([self.PRESSURE, self.FORCE])
        self.assertIsNotNone(msg)
        self.assertIn("also holds 1 force load(s)", msg)
        self.assertIn("(on: END)", msg)
        self.assertIn("Remove the force load(s) from LOADS", msg)
        self.assertIn("0.1 MPa", msg)
        self.assertNotIn("no pressure load to check against", msg)
        self.assertNotIn("disagrees with the load actually applied", msg)

    def test_order_of_loads_does_not_matter(self):
        self.assertIsNotNone(self.refusal([self.FORCE, self.PRESSURE]))

    def test_pressure_alone_still_passes(self):
        self.assertIsNone(self.refusal([self.PRESSURE]))

    def test_wrong_magnitude_keeps_its_own_wording_with_a_force_too(self):
        msg = self.refusal([dict(self.PRESSURE, magnitude=0.5), self.FORCE])
        self.assertIn("disagrees with the load actually applied", msg)

    def test_force_only_udl_keeps_the_absent_pressure_refusal(self):
        msg = self.refusal([self.FORCE])
        self.assertIn("has no pressure load to check against", msg)
        self.assertNotIn("also holds", msg)

    def test_force_validation_with_pressure_load_unchanged(self):
        # a force block ("force"+"direction") never reaches the pressure branch
        validation = {"case": "cantilever_end_load", "target": "END", "direction": 1, "force": -50.0}
        self.assertIsNone(self.refusal([self.FORCE, self.PRESSURE], validation))

    def test_nafems_le10_style_block_with_pressure_and_force_is_not_checked(self):
        self.assertIsNone(self.refusal([self.PRESSURE, self.FORCE], {"case": "nafems_le10", "target": "A"}))

    def test_through_validate_config(self):
        from tagging import setup_config
        from tests.test_known_answer_guided import GuidedKnownAnswerFixture

        class _Fixture(GuidedKnownAnswerFixture):
            def runTest(self):
                pass
        fixture = _Fixture()
        fixture.setUp()
        try:
            config = {"material": "ss304", "constraints": [{"target": "FIXED_END", "dof": [1, 2, 3]}],
                      "loads": [{"target": "TOP", "type": "pressure", "magnitude": 0.1},
                                {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -50.0, 0.0]}],
                      "validation": {"case": "cantilever_udl", "target": "LOAD_FACE", "direction": 1,
                                     "pressure": 0.1, "length": 400.0, "width": 20.0, "height": 20.0,
                                     "expected_sign": -1}}
            problems = setup_config.validate_config(fixture.make_project(), "my_run", config)
            self.assertTrue(any("Remove the force load(s) from LOADS" in p for p in problems), problems)
            config["loads"] = config["loads"][:1]
            problems = setup_config.validate_config(fixture.make_project(), "my_run", config)
            self.assertFalse(any("force load(s)" in p for p in problems), problems)
        finally:
            fixture.tearDown()

    def test_through_the_presolve_check_id(self):
        from solving import presolve_checks as pc

        def mismatches(loads):
            found = pc.check_presolve(
                constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]}], loads=loads,
                symmetry_plane=None, gravity_spec=None, validation_spec=self.UDL,
                material_name="ss304", analysis_spec=None)
            return [f for f in found if f.id == "VALIDATION_LOAD_MISMATCH"]
        found = mismatches([self.PRESSURE, self.FORCE])
        self.assertEqual(len(found), 1)
        self.assertIn("Remove the force load(s) from LOADS", found[0].message)
        self.assertEqual(mismatches([self.PRESSURE]), [])


if __name__ == "__main__":
    unittest.main()
