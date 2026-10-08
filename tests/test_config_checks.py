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

from core.logging_setup import PipelineError
from tagging import config_patch

REPO_ROOT = Path(__file__).resolve().parent.parent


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

    def test_no_pressure_load_present_no_check(self):
        loads = [{"target": "LOAD", "type": "force", "vector": [0, -250, 0]}]
        validation = {"case": "cantilever_udl", "target": "END", "pressure": 0.5}
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))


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
            config_path = run_dir / "run_config.py"
            text = config_path.read_text(encoding="utf-8")
            lines = [ln for ln in text.splitlines(keepends=True) if not ln.startswith("MATERIAL = ")]
            config_path.write_text("".join(lines), encoding="utf-8")

            with self.assertRaises(PipelineError) as ctx:
                run_module.run(project_dir=dst, run_name="my_first_run", export_vtu=False, quiet=True)
            self.assertIn("MATERIAL", str(ctx.exception))


class RealRunConfigFixtureTests(unittest.TestCase):
    """Confirms the P6 inventory finding directly: every real project's
    run_config.py currently passes the new check."""

    def test_geometric_nonlinearity_run_3_passes(self):
        import importlib.util

        config_path = REPO_ROOT / "projects" / "geometric_nonlinearity" / "runs" / "3" / "run_config.py"
        spec = importlib.util.spec_from_file_location("rc_test_3", config_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loads = list(getattr(module, "LOADS", []))
        validation = getattr(module, "VALIDATION", None)
        self.assertIsNone(config_patch.check_validation_matches_loads(loads, validation))


if __name__ == "__main__":
    unittest.main()
