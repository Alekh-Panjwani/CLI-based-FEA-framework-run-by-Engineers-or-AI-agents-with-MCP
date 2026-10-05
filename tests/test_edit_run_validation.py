"""
Tests for tagging.setup_run: the guided "Edit an existing run's values"
carries an existing VALIDATION block across the rewrite (roadmap 08-19).

setup_run(edit=True) is driven for real against a temporary project, with
every question answered by its default unless a test says otherwise.

Run with:
    python -m unittest tests.test_edit_run_validation -v
"""

import importlib.util
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core.logging_setup import PipelineError
from tagging import setup_run

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "projects" / "plasticity_cantilever" / "tagging" / "tag_manifest.json"

BASE_CONFIG = '''"""
proj - r1
"""

MATERIAL = "benchmark_perfect_plastic"

CONSTRAINTS = [
    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed
]

LOADS = [
    {"target": "LOAD_FACE", "type": "force", "vector": [0, -112.0, 0]},  # 112 N along -y
]

ANALYSIS = {"plasticity": True, "max_increments": 100}
'''

VALIDATION_TEXT = '''VALIDATION = {
    "case": "cantilever_plastic_increment",  # inline note that must survive
    "role": "plastic",
    "target": "LOAD_FACE",
    "direction": 1,
    "force": -112.0,
}'''


def _load(path):
    spec = importlib.util.spec_from_file_location("_t", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EditRunValidationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        (self.project / "tagging").mkdir(parents=True)
        shutil.copy(MANIFEST, self.project / "tagging" / "tag_manifest.json")
        self.run_dir = self.project / "runs" / "r1"
        self.run_dir.mkdir(parents=True)
        self.config = self.run_dir / "run_config.py"

    def _write(self, validation=VALIDATION_TEXT):
        text = BASE_CONFIG + (("\n" + validation + "\n") if validation else "")
        self.config.write_text(text, encoding="utf-8")
        return text

    def _edit(self, force=None):
        """Run the real guided edit; every answer is Enter except, when
        force is given, the force-magnitude question."""
        out = io.StringIO()

        def fake_input(prompt):
            if force is not None and "Total force in newtons" in prompt:
                return str(force)
            if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1]:
                return "2"  # the overwrite question defaults to "No, cancel"
            return ""

        with mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        return out.getvalue()

    def test_a_defaults_keep_validation_text_and_inline_comment(self):
        self._write()
        text = self._edit()
        written = self.config.read_text(encoding="utf-8")
        self.assertIn(VALIDATION_TEXT, written)
        self.assertIn("# inline note that must survive", written)
        self.assertNotIn("so it is absent here", written)
        self.assertEqual(_load(self.config).VALIDATION, _load_value(VALIDATION_TEXT))
        self.assertIn("VALIDATION block kept unchanged", text)

    def test_b_force_change_keeps_validation_and_warns(self):
        self._write()
        text = self._edit(force=-50)
        self.assertIn(VALIDATION_TEXT, self.config.read_text(encoding="utf-8"))
        self.assertIn("WARNING: VALIDATION force", text)
        self.assertEqual(_load(self.config).LOADS[0]["vector"][1], -50)

    def test_b_no_warning_without_force_key(self):
        self._write('VALIDATION = {"case": "x", "target": "LOAD_FACE"}')
        text = self._edit(force=-50)
        self.assertNotIn("WARNING", text)
        self.assertIn('VALIDATION = {"case": "x", "target": "LOAD_FACE"}',
                      self.config.read_text(encoding="utf-8"))

    def test_c_no_validation_is_byte_identical_to_old_render(self):
        self._write(validation=None)
        self._edit()
        expected = setup_run.render_config(
            "benchmark_perfect_plastic",
            [{"target": "FIXED_END", "dof": [1, 2, 3]}],
            [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -112.0, 0.0]}],
            "proj", "r1", analysis={"plasticity": True, "max_increments": 100},
        )
        self.assertEqual(self.config.read_text(encoding="utf-8"), expected)
        self.assertIn("so it is absent here", expected)

    def test_d_non_literal_validation_aborts_untouched(self):
        original = self._write('VALIDATION = dict(case="x")')
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(PipelineError) as ctx:
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertIn("restored by hand", str(ctx.exception))
        self.assertIn("r1", str(ctx.exception))
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_d_duplicate_validation_aborts_untouched(self):
        original = self._write('VALIDATION = {"a": 1}\nVALIDATION = {"a": 2}')
        with redirect_stdout(io.StringIO()), self.assertRaises(PipelineError):
            setup_run.setup_run(self.project, "r1", edit=True)
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_e_verification_failure_aborts_write(self):
        original = self._write()
        with mock.patch.object(setup_run, "_verify_rendered",
                               side_effect=PipelineError("verification failed")):
            with self.assertRaises(PipelineError):
                self._edit()
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)

    def test_e_verify_detects_changed_validation(self):
        text = setup_run.render_config(
            "m", [{"target": "A", "dof": [1, 2, 3]}],
            [{"target": "B", "type": "force", "vector": [0.0, -1.0, 0.0]}],
            "p", "r", validation_source='VALIDATION = {"a": 1}',
        )
        expected = {"MATERIAL": "m",
                    "CONSTRAINTS": [{"target": "A", "dof": [1, 2, 3]}],
                    "LOADS": [{"target": "B", "type": "force", "vector": [0.0, -1.0, 0.0]}]}
        setup_run._verify_rendered(text, expected, {"a": 1})
        with self.assertRaises(PipelineError):
            setup_run._verify_rendered(text, expected, {"a": 2})


def _load_value(text):
    namespace = {}
    exec(text, namespace)
    return namespace["VALIDATION"]


if __name__ == "__main__":
    unittest.main()
