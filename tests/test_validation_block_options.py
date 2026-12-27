"""
Tests for the headless KEY and VALUE check of the VALIDATION block of nafems_le10 and
cantilever_plastic_increment.

One shared rule and text (solving.validation_block_options.validation_block_problem) is used by the
pre-solve check VALIDATION_BLOCK_INVALID (solving/presolve_checks.py, so run.py and `fea presolve-check`)
and by tagging.setup_config.validate_config. Nothing is meshed or solved. The refusals are the ones
derived from what postprocessing.validation (and run.py's dispatch) read or divide by; a drift test
parses the validator source and fails when it reads a key the check does not know.

Run with:
    python -m unittest tests.test_validation_block_options -v
"""

import ast
import copy
import inspect
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from postprocessing import validation as validators
from solving import presolve_checks as pc
from solving import validation_block_options as vbo
from solving.validation_block_options import validation_block_problem, validation_block_problems
from tagging import setup_config
from tests import _project_builder as beam
from tests import test_presolve_check_command as cmd
from tools import presolve_check

REPO = Path(__file__).resolve().parent.parent
NEW_ID = "VALIDATION_BLOCK_INVALID"
PLAIN = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}

LE10 = {"case": "nafems_le10", "point": [2000.0, 0.0, 600.0], "component": "yy", "reference": -5.38}
CONTROL = {"case": "cantilever_plastic_increment", "role": "control", "target": "LOAD_FACE",
           "length": 400.0, "width": 20.0, "height": 20.0, "station": 20.0, "slab_half_width": 3.5}
PLASTIC = {**CONTROL, "role": "plastic", "control_run": "control_40N"}


def without(block, key):
    out = copy.deepcopy(block)
    del out[key]
    return out


def with_(block, **changes):
    out = copy.deepcopy(block)
    out.update(changes)
    return out


# (label, block) pairs the check must refuse; every one is a block the validator cannot read
# (KeyError / ZeroDivisionError / PipelineError / silent NaN) or a D3 rule (tolerance).
NAN, INF = float("nan"), float("inf")
REFUSED = [
    ("le10 point missing", without(LE10, "point")),
    ("le10 point two numbers", with_(LE10, point=[1.0, 2.0])),
    ("le10 point four numbers", with_(LE10, point=[1.0, 2.0, 3.0, 4.0])),
    ("le10 point nan", with_(LE10, point=[NAN, 0.0, 0.0])),
    ("le10 point inf", with_(LE10, point=[INF, 0.0, 0.0])),
    ("le10 point string", with_(LE10, point="abc")),
    ("le10 point bool entry", with_(LE10, point=[True, 0.0, 0.0])),
    ("le10 point not a sequence", with_(LE10, point=5)),
    ("le10 reference missing", without(LE10, "reference")),
    ("le10 reference zero", with_(LE10, reference=0)),
    ("le10 reference zero float", with_(LE10, reference=0.0)),
    ("le10 reference nan", with_(LE10, reference=NAN)),
    ("le10 reference inf", with_(LE10, reference=INF)),
    ("le10 reference string", with_(LE10, reference="-5.38")),
    ("le10 component unknown", with_(LE10, component="vm")),
    ("le10 component empty", with_(LE10, component="")),
    ("le10 tolerance zero", with_(LE10, tolerance=0)),
    ("le10 tolerance negative", with_(LE10, tolerance=-0.1)),
    ("le10 tolerance nan", with_(LE10, tolerance=NAN)),
    ("le10 tolerance bool", with_(LE10, tolerance=True)),
    ("plastic role missing", without(CONTROL, "role")),
    ("plastic role other", with_(CONTROL, role="elastic")),
    ("plastic role empty", with_(CONTROL, role="")),
    ("plastic role Control (run.py compares case-sensitively)", with_(CONTROL, role="Control")),
    ("plastic role CONTROL", with_(CONTROL, role="CONTROL")),
    ("plastic target missing", without(CONTROL, "target")),
    ("plastic target empty", with_(CONTROL, target="")),
    ("plastic target not a string", with_(CONTROL, target=3)),
    ("plastic length missing", without(CONTROL, "length")),
    ("plastic length zero", with_(CONTROL, length=0.0)),
    ("plastic length negative", with_(CONTROL, length=-400.0)),
    ("plastic length nan", with_(CONTROL, length=NAN)),
    ("plastic width missing", without(CONTROL, "width")),
    ("plastic width zero", with_(CONTROL, width=0)),
    ("plastic width string", with_(CONTROL, width="20")),
    ("plastic height missing", without(CONTROL, "height")),
    ("plastic height negative", with_(CONTROL, height=-1.0)),
    ("plastic height inf", with_(CONTROL, height=INF)),
    ("plastic station missing", without(CONTROL, "station")),
    ("plastic station negative", with_(CONTROL, station=-1.0)),
    ("plastic station nan", with_(CONTROL, station=NAN)),
    ("plastic station equals length", with_(CONTROL, station=400.0)),
    ("plastic station beyond length", with_(CONTROL, station=500.0)),
    ("plastic slab missing", without(CONTROL, "slab_half_width")),
    ("plastic slab zero", with_(CONTROL, slab_half_width=0.0)),
    ("plastic slab negative", with_(CONTROL, slab_half_width=-3.5)),
    ("plastic slab nan", with_(CONTROL, slab_half_width=NAN)),
    ("plastic role plastic without control_run", without(PLASTIC, "control_run")),
    ("plastic role plastic empty control_run", with_(PLASTIC, control_run="")),
    ("plastic role plastic control_run not a string", with_(PLASTIC, control_run=5)),
    ("plastic tolerance zero", with_(CONTROL, tolerance=0.0)),
    ("plastic tolerance negative", with_(PLASTIC, tolerance=-1)),
]

ACCEPTED = [
    ("le10 full", LE10),
    ("le10 component absent (default yy)", without(LE10, "component")),
    ("le10 component upper case", with_(LE10, component="YY")),
    ("le10 shear component", with_(LE10, component="xy")),
    ("le10 integer point and reference", with_(LE10, point=[2000, 0, 600], reference=-5)),
    ("le10 tuple point", with_(LE10, point=(2000.0, 0.0, 600.0))),
    ("le10 with tolerance", with_(LE10, tolerance=0.05)),
    ("le10 with an unread extra key", with_(LE10, target="A")),
    ("le10 upper case case name", with_(LE10, case="NAFEMS_LE10")),
    ("plastic control", CONTROL),
    ("plastic plastic", PLASTIC),
    ("plastic role Plastic (validator lower-cases, run.py treats it as plastic)", with_(PLASTIC, role="Plastic")),
    ("plastic control without control_run", CONTROL),
    ("plastic station zero (tip deflection uses 0 itself)", with_(CONTROL, station=0)),
    ("plastic integer numbers", with_(CONTROL, length=400, width=20, height=20, station=20)),
    ("plastic with tolerance", with_(PLASTIC, tolerance=0.2)),
    ("plastic with the keys run.py injects", with_(CONTROL, nlgeom=False, control_force_n=-40.0)),
    ("plastic upper case case name", with_(CONTROL, case="Cantilever_Plastic_Increment")),
]


class SharedRuleTests(unittest.TestCase):
    def test_every_refusal_is_refused(self):
        for label, block in REFUSED:
            with self.subTest(label):
                message = validation_block_problem(block)
                self.assertIsNotNone(message, label)
                self.assertIn(f"Validation case '{block['case']}'", message)
                self.assertIn("Fix the VALIDATION block in run_config.py", message)
                self.assertTrue(validation_block_problems(block))

    def test_every_valid_block_passes(self):
        for label, block in ACCEPTED:
            with self.subTest(label):
                self.assertIsNone(validation_block_problem(block), label)
                self.assertEqual(validation_block_problems(block), [])

    def test_the_message_names_the_key(self):
        cases = [(without(LE10, "point"), '"point"'), (with_(LE10, reference=0), '"reference" must not be 0'),
                 (with_(LE10, component="vm"), '"component"'), (with_(LE10, tolerance=0), '"tolerance"'),
                 (with_(CONTROL, role="x"), '"role"'), (without(CONTROL, "station"), '"station"'),
                 (with_(CONTROL, station=400.0), '"station"'), (without(CONTROL, "slab_half_width"),
                                                                 '"slab_half_width"'),
                 (without(PLASTIC, "control_run"), '"control_run"'),
                 (with_(CONTROL, role="Control"), "exactly 'control'"),
                 (with_(CONTROL, length=0), '"length" must be positive')]
        for block, text in cases:
            with self.subTest(text, block=block):
                self.assertIn(text, validation_block_problem(block))

    def test_every_problem_is_listed_not_only_the_first(self):
        found = validation_block_problems({"case": "cantilever_plastic_increment"})
        self.assertEqual(len(found), 7, found)       # role, target, length, width, height, station, slab
        found = validation_block_problems({"case": "nafems_le10"})
        self.assertEqual(len(found), 2, found)       # point, reference

    def test_other_cases_and_non_dicts_are_none(self):
        for case in ("cantilever_end_load", "cantilever_udl", "cantilever_large_deflection", "bar_bilinear_plastic",
                     "bar_plastic_finite_strain", "cantilever_plastic_large_deflection",
                     "hanging_bar_self_weight", "cantilever_self_weight", "bar_prescribed_displacement",
                     "no_such_case", ""):
            self.assertIsNone(validation_block_problem({"case": case}), case)
        self.assertIsNone(validation_block_problem({}))
        for value in (None, "abc", 5, [1], ()):
            self.assertIsNone(validation_block_problem(value), value)

    def test_the_check_does_not_mutate_the_block(self):
        block = copy.deepcopy(PLASTIC)
        validation_block_problem(block)
        self.assertEqual(block, PLASTIC)


def presolve(block, **extra):
    material = extra.pop("material_name", "benchmark_plastic")
    analysis = extra.pop("analysis_spec", {"plasticity": True})
    return pc.check_presolve(constraints=[PLAIN], loads=[FORCE], validation_spec=block,
                             material_name=material, analysis_spec=analysis, **extra)


def le10_presolve(block):
    return pc.check_presolve(constraints=[PLAIN], loads=[PRESSURE], validation_spec=block,
                             material_name="ss304")


def run_presolve(block):
    return presolve(block) if block["case"].lower() == vbo.PLASTIC_INCREMENT_CASE else le10_presolve(block)


class PresolveCheckTests(unittest.TestCase):
    def test_every_refusal_gives_the_new_id_alone(self):
        for label, block in REFUSED:
            with self.subTest(label):
                failed = run_presolve(block)
                self.assertEqual([f.id for f in failed], [NEW_ID], [(f.id, f.message) for f in failed])
                self.assertEqual(failed[0].message, validation_block_problem(block))
                self.assertEqual(failed[0].owner_feature, dict(pc.CHECKS)[NEW_ID])

    def test_every_valid_block_passes_every_check(self):
        for label, block in ACCEPTED:
            with self.subTest(label):
                self.assertEqual(run_presolve(block), [])

    def test_it_is_the_last_id(self):
        # CHANGED ON PURPOSE (G8.2.2.b): the last id before the load-history ids (owner G822B), which
        # stand after it, last. CHANGED ON PURPOSE (G8.2.2.c, PLAN A7): VALIDATION_CONTROL_RUN_HAS_HISTORY
        # stands between it and the load-history ids.
        ids = [i for i, owner in pc.CHECKS if owner != pc.G822B]
        self.assertEqual(ids[-1], "VALIDATION_CONTROL_RUN_HAS_HISTORY")
        self.assertEqual(ids[-2], NEW_ID)
        self.assertEqual(ids[-3], "VALIDATION_CASE_NEEDS_ANALYSIS")
        self.assertEqual(ids, list(pc.ALL_CHECK_IDS[:len(ids)]))

    def test_other_cases_are_not_checked(self):
        failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], material_name="ss304",
                                   validation_spec={"case": "cantilever_end_load"})
        self.assertNotIn(NEW_ID, [f.id for f in failed])

    def test_it_comes_after_the_other_checks_and_does_not_hide_them(self):
        failed = pc.check_presolve(constraints=[PLAIN], loads=[PRESSURE], symmetry_plane="ab",
                                   validation_spec=without(LE10, "point"), material_name="ss304")
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", NEW_ID])
        # missing ANALYSIS and a bad block: both are listed, the analysis rule first
        failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], material_name="ss304",
                                   validation_spec=without(CONTROL, "station"))
        self.assertEqual([f.id for f in failed], ["VALIDATION_CASE_NEEDS_ANALYSIS", NEW_ID])

    def test_a_non_dict_validation_is_skipped(self):
        for value in ("abc", [1], 5):
            # an earlier fault first, as test_validation_case_needs_analysis does: a non-dict VALIDATION
            # is the earlier checks' business (they crash and record it), never this check's
            failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], symmetry_plane="XQ",
                                       validation_spec=value, material_name="ss304")
            self.assertEqual(failed[0].id, "SYMMETRY_PLANE_INVALID")
            self.assertNotIn(NEW_ID, [f.id for f in failed], value)

    def test_a_crash_inside_the_check_after_a_first_failure_is_recorded_not_raised(self):
        from unittest import mock
        with mock.patch.object(pc, "validation_block_problem", side_effect=ValueError("boom")):
            failed = pc.check_presolve(constraints=[PLAIN], loads=[FORCE], symmetry_plane="XQ",
                                       validation_spec=LE10, material_name="ss304")
        self.assertEqual([f.id for f in failed], ["SYMMETRY_PLANE_INVALID", pc.INTERNAL_ERROR_ID])

    def test_require_presolve_raises_it_with_the_id(self):
        with self.assertRaises(pc.PresolveRefusal) as ctx:
            pc.require_presolve(constraints=[PLAIN], loads=[PRESSURE], material_name="ss304",
                                validation_spec=with_(LE10, reference=0))
        self.assertEqual(ctx.exception.check_id, NEW_ID)
        self.assertIn('"reference" must not be 0', str(ctx.exception))


class SetupConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def tearDown(self):
        self._tmp.cleanup()

    def problems(self, block):
        plastic = block["case"].lower() == vbo.PLASTIC_INCREMENT_CASE
        config = {"material": "benchmark_plastic" if plastic else "ss304",
                  "constraints": [PLAIN], "loads": [FORCE if plastic else PRESSURE], "validation": block}
        if plastic:
            config["analysis"] = {"plasticity": True}
        return setup_config.validate_config(self.project, "r1", config)

    def test_every_refusal_is_refused_with_the_shared_text(self):
        for label, block in REFUSED:
            with self.subTest(label):
                problems = self.problems(block)
                self.assertEqual(problems, [validation_block_problem(block)], problems)

    def test_every_valid_block_is_accepted(self):
        for label, block in ACCEPTED:
            with self.subTest(label):
                self.assertEqual(self.problems(block), [], label)

    def test_same_text_as_presolve(self):
        for label, block in REFUSED[::5]:
            with self.subTest(label):
                self.assertEqual(self.problems(block), [run_presolve(block)[0].message])

    def test_runs_even_when_the_loads_are_not_ok(self):
        config = {"material": "ss304", "constraints": [PLAIN], "loads": "oops",
                  "validation": without(LE10, "point")}
        problems = setup_config.validate_config(self.project, "r1", config)
        self.assertIn(validation_block_problem(without(LE10, "point")), problems)

    def test_a_non_dict_validation_gets_its_own_problem_only(self):
        config = {"material": "ss304", "constraints": [PLAIN], "loads": [FORCE], "validation": "abc"}
        problems = setup_config.validate_config(self.project, "r1", config)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("validation must be an object", problems[0])

    def test_other_cases_add_nothing(self):
        config = {"material": "ss304", "constraints": [PLAIN], "loads": [FORCE],
                  "validation": {"case": "cantilever_end_load", "target": "LOAD_FACE", "direction": 1,
                                 "force": -500.0, "length": 400.0, "width": 20.0, "height": 20.0}}
        self.assertEqual(setup_config.validate_config(self.project, "r1", config), [])

    def test_nothing_is_written_on_refusal(self):
        config = {"material": "ss304", "constraints": [PLAIN], "loads": [PRESSURE],
                  "validation": with_(LE10, reference=0)}
        with self.assertRaises(setup_config.ConfigRefused):
            setup_config.write_run_from_config(self.project, "r1", config)
        self.assertFalse((self.project / "runs" / "r1").exists())


BAD_RUN_TEXT = '''MATERIAL = "ss304"
CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}]
VALIDATION = {"case": "nafems_le10", "point": [2000.0, 0.0, 600.0], "component": "yy", "reference": 0}
'''
GOOD_RUN_TEXT = BAD_RUN_TEXT.replace('"reference": 0', '"reference": -5.38')


class RunPyAndCommandPathTests(unittest.TestCase):
    """run.py refuses BEFORE any mesh with the id line and exit code 1; `fea presolve-check` reports it, exit 1."""

    def test_run_py_refuses_before_meshing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run_text(project, "r1", BAD_RUN_TEXT)
            result = subprocess.run([sys.executable, "run.py", str(project), "r1"], cwd=REPO,
                                    capture_output=True, text=True)
            run_dir = project / "runs" / "r1"
            summary = (run_dir / "run_summary.txt").read_text()
            produced = sorted(p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".msh", ".frd", ".dat"))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(f"Check id: {NEW_ID}\n", result.stderr)
        self.assertIn('"reference" must not be 0', result.stderr)
        self.assertIn('"reference" must not be 0', summary)
        self.assertEqual(produced, [])
        self.assertNotIn("UNEXPECTED ERROR", result.stderr)

    def test_presolve_check_command_fails_with_exit_1_and_the_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = cmd.make_project(tmp, BAD_RUN_TEXT)
            r = presolve_check.check_run(project, "r1")
        self.assertEqual((r["status"], r["exit_code"]), ("PRESOLVE_CHECKS_FAILED", 1))
        self.assertEqual([c["id"] for c in r["failed_checks"]], [NEW_ID])
        self.assertIn(f"FAILED {NEW_ID}:", presolve_check.format_text(r))

    def test_presolve_check_command_passes_a_valid_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = cmd.make_project(tmp, GOOD_RUN_TEXT)
            r = presolve_check.check_run(project, "r1")
        self.assertEqual((r["status"], r["exit_code"], r["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", 0, []))


# --------------------------------------------------------------------------- #
# Drift: the validator reads a key this check does not know
# --------------------------------------------------------------------------- #

def spec_keys_read(function, name="analytical_spec"):
    """Every constant key read as `name["key"]` or `name.get("key", ...)` in the function's source."""
    source = function if isinstance(function, str) else inspect.getsource(function)
    tree = ast.parse(textwrap.dedent(source))
    keys = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == name
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            keys.add(node.slice.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == name
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            keys.add(node.args[0].value)
    return keys


VALIDATOR_FUNCTIONS = {
    vbo.LE10_CASE: validators.validate_nafems_le10,
    vbo.PLASTIC_INCREMENT_CASE: validators.validate_cantilever_plastic_increment,
}


class DriftTests(unittest.TestCase):
    def test_every_key_a_validator_reads_is_known_to_the_check(self):
        for case, function in VALIDATOR_FUNCTIONS.items():
            with self.subTest(case):
                read = spec_keys_read(function)
                self.assertTrue(read, "the parser found no keys; the test itself is broken")
                known = vbo.KEYS_READ_BY_VALIDATOR[case] | vbo.KEYS_SET_BY_RUN[case]
                self.assertEqual(read - known, set(), f"{case}: the validator reads keys this check does not "
                                 f"know: {sorted(read - known)}. Add them to validation_block_options.")

    def test_every_key_the_check_lists_is_still_read_by_a_validator(self):
        for case, function in VALIDATOR_FUNCTIONS.items():
            with self.subTest(case):
                read = spec_keys_read(function)
                # control_run and target are also read by run.py's dispatch; run.py is checked below
                self.assertEqual(vbo.KEYS_READ_BY_VALIDATOR[case] - read, set(),
                                 "a listed key is no longer read by the validator: remove it or check why")

    def test_the_required_keys_are_listed_keys_and_exist_in_the_checks_own_problems(self):
        for case, required in vbo.REQUIRED_KEYS.items():
            self.assertLessEqual(set(required), vbo.KEYS_READ_BY_VALIDATOR[case])
            for key in required:
                block = {"case": case}
                self.assertTrue(any(f'"{key}"' in p for p in validation_block_problems(block)),
                                f"{case}: a block without {key} is not refused for it")

    def test_a_validator_that_started_to_read_a_new_key_would_fail_the_drift_test(self):
        source = textwrap.dedent(inspect.getsource(validators.validate_nafems_le10)).replace(
            'analytical_spec["reference"]', 'analytical_spec["reference"] + analytical_spec["new_key"]')
        read = spec_keys_read(source)
        self.assertIn("new_key", read)
        self.assertIn("new_key", read - (vbo.KEYS_READ_BY_VALIDATOR[vbo.LE10_CASE]
                                         | vbo.KEYS_SET_BY_RUN[vbo.LE10_CASE]))

    def test_the_runs_dispatch_keys_for_the_plastic_case_are_known(self):
        import run
        tree = ast.parse(textwrap.dedent(inspect.getsource(run._run_core)))
        read = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.If) and "cantilever_plastic_increment" in ast.dump(node.test)
                    and "case ==" in ast.unparse(node.test)):
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == "spec"
                            and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str)):
                        read.add(sub.slice.value)
                    if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "get"
                            and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "spec"
                            and sub.args and isinstance(sub.args[0], ast.Constant)):
                        read.add(sub.args[0].value)
        self.assertIn("target", read)
        known = (vbo.KEYS_READ_BY_VALIDATOR[vbo.PLASTIC_INCREMENT_CASE]
                 | vbo.KEYS_SET_BY_RUN[vbo.PLASTIC_INCREMENT_CASE])
        self.assertEqual(read - known, set(), f"run.py reads keys the check does not know: {sorted(read - known)}")

    def test_the_stress_components_are_the_validators(self):
        self.assertEqual(set(vbo.STRESS_COMPONENTS), set(validators.STRESS_COMPONENTS))

    def test_the_cases_are_in_the_pipelines_case_list(self):
        for case in vbo.CASES:
            self.assertIn(case, setup_config.VALIDATION_CASES)

    def test_the_existing_project_blocks_pass(self):
        import importlib.util
        seen = 0
        for path in sorted((REPO / "projects").glob("*/runs/*/run_config.py")):
            spec = importlib.util.spec_from_file_location("rc_sweep", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            block = getattr(module, "VALIDATION", None)
            if isinstance(block, dict) and str(block.get("case", "")).lower() in vbo.CASES:
                seen += 1
                self.assertIsNone(validation_block_problem(block), str(path))
        # the repository's own plasticity_cantilever runs; zero would mean the sweep found nothing
        if (REPO / "projects" / "plasticity_cantilever").is_dir():
            self.assertGreaterEqual(seen, 1)


if __name__ == "__main__":
    unittest.main()
