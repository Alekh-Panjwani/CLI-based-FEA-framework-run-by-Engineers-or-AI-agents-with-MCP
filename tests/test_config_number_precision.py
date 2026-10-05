"""
Tests for exact number handling in tagging.setup_run: render_config() must
not round values (the old ":g" format kept six significant digits), and
_verify_rendered must compare exactly.

Run with:
    python -m unittest tests.test_config_number_precision -v
"""

import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core.logging_setup import PipelineError
from tagging import setup_run
from tests.test_edit_run_validation import BASE_CONFIG, MANIFEST, _load

CON = [{"target": "A", "dof": [1, 2, 3]}]


def _render(vector, **kwargs):
    return setup_run.render_config(
        "m", CON, [{"target": "B", "type": "force", "vector": vector, **kwargs}], "p", "r",
    )


def _loaded_vector(text):
    namespace = {}
    exec(text, namespace)
    return namespace["LOADS"][0]["vector"]


class NumberFormatTests(unittest.TestCase):
    def test_b_values_round_trip_exactly(self):
        for value in (0.1234567, 1e-07, 123456.789, 2.5e+17, 153770.266):
            with self.subTest(value=value):
                self.assertEqual(_loaded_vector(_render([value, 0.0, 0.0]))[0], value)

    def test_b_offset_and_pressure_round_trip(self):
        text = _render([0.0, -1.0, 0.0], offset=[0.0, 0.0, 12.3456789])
        namespace = {}
        exec(text, namespace)
        self.assertEqual(namespace["LOADS"][0]["offset"][2], 12.3456789)
        pressure = setup_run.render_config(
            "m", CON, [{"target": "B", "type": "pressure", "magnitude": 0.1234567}], "p", "r")
        namespace = {}
        exec(pressure, namespace)
        self.assertEqual(namespace["LOADS"][0]["magnitude"], 0.1234567)

    def test_c_previously_exact_values_keep_their_text(self):
        text = _render([0.0, -112.0, 500.0])
        self.assertIn('"vector": [0, -112, 500]', text)

    def test_num_rejects_non_finite(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(PipelineError):
                setup_run._num(value)


class VerifierExactTests(unittest.TestCase):
    def test_d_seventh_digit_difference_is_rejected(self):
        # 153770.266 vs 153770.27: relative gap ~2.6e-8, inside the old 1e-5.
        text = _render([153770.27, 0.0, 0.0], ) .replace(
            "\n# VALIDATION is optional", '\nVALIDATION = {"a": 1}\n# VALIDATION is optional')
        expected = {"MATERIAL": "m", "CONSTRAINTS": CON,
                    "LOADS": [{"target": "B", "type": "force", "vector": [153770.266, 0.0, 0.0]}]}
        with self.assertRaises(PipelineError):
            setup_run._verify_rendered(text, expected, {"a": 1})
        expected["LOADS"][0]["vector"][0] = 153770.27
        setup_run._verify_rendered(text, expected, {"a": 1})


class EditPrecisionTests(unittest.TestCase):
    """Drives the real setup_run(edit=True) against a temporary project."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        (self.project / "tagging").mkdir(parents=True)
        shutil.copy(MANIFEST, self.project / "tagging" / "tag_manifest.json")
        run_dir = self.project / "runs" / "r1"
        run_dir.mkdir(parents=True)
        self.config = run_dir / "run_config.py"

    def _edit(self, force=None):
        out = io.StringIO()

        def fake_input(prompt):
            if force is not None and "Total force in newtons" in prompt:
                return str(force)
            if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1]:
                return "2"  # the overwrite question defaults to "No, cancel"
            return ""

        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)

    def test_a_precise_load_survives_defaults_only_edit(self):
        config = BASE_CONFIG.replace("[0, -112.0, 0]", "[0, -153770.266, 0]")
        validation = ('VALIDATION = {"case": "x", "target": "LOAD_FACE", '
                      '"direction": 1, "force": -153770.266}')
        self.config.write_text(config + "\n" + validation + "\n", encoding="utf-8")
        self._edit()
        module = _load(self.config)
        self.assertEqual(module.LOADS[0]["vector"][1], -153770.266)
        self.assertEqual(module.LOADS[0]["vector"][1], module.VALIDATION["force"])

    def test_e_non_finite_answer_aborts_untouched(self):
        original = BASE_CONFIG + '\nVALIDATION = {"case": "x"}\n'
        self.config.write_text(original, encoding="utf-8")
        with self.assertRaises(PipelineError) as ctx:
            self._edit(force="nan")
        self.assertIn("not a finite number", str(ctx.exception))
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
