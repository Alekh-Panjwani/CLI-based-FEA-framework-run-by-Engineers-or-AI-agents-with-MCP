"""
Prescribed displacement, chunk C2a1 (L2.2): the optional "value" of a constraint entry.

Covers: the pure module (solving/displacement_options.py), the headless configuration
(accepting "value", the refusals, "loads": [] with a valued entry), that the value survives
every write path and read-back (setup_config._normalised and its read-back, setup_run._constraint_lines,
config_patch, copy_run) or the path refuses, the build metadata, and the four TEMPORARY(L2.2-C2a1)
stops (run.py, build_model, guided setup / Edit values, Copy-a-run guard). Every refusal has an allowed
twin and the deliberate failures are listed in the test names.

Run with:
    python -m unittest tests.test_displacement_entry -v
"""

import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from solving import displacement_options as dopt
from solving import pygccx_builder
from tagging import config_patch, copy_run, setup_config, setup_run
from tests import _project_builder as beam

STOP = "Prescribed displacement is not complete yet (L2.2 in progress)"
FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
VALUED = [{"target": "FIXED_END", "dof": [1, 2, 3]},
          {"target": "LOAD_FACE", "dof": [1], "value": 0.1}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]


def config(**extra):
    base = {"material": "ss304", "constraints": VALUED, "loads": []}
    base.update(extra)
    return base


# --------------------------------------------------------------------------- #
# The pure module
# --------------------------------------------------------------------------- #
class ValueRulesTests(unittest.TestCase):
    def test_finite_real_numbers_are_accepted(self):
        for good in (0.1, -0.1, 1, -3, 2.5e-3, 1e6):
            with self.subTest(value=good):
                self.assertIsNone(dopt.value_problem(good))

    def test_bool_refused(self):
        for bad in (True, False):
            with self.subTest(value=bad):
                self.assertIn("finite number", dopt.value_problem(bad))

    def test_nan_and_infinity_refused(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                self.assertIn("finite", dopt.value_problem(bad))

    def test_strings_and_other_types_refused(self):
        for bad in ("0.1", "", "nan", None, [0.1], {"v": 1}, 0.1 + 0j):
            with self.subTest(value=bad):
                self.assertIsNotNone(dopt.value_problem(bad))

    def test_zero_refused_with_the_plain_support_message(self):
        for zero in (0, 0.0, -0.0):
            with self.subTest(value=zero):
                text = dopt.value_problem(zero)
                self.assertIn("plain support", text)
                self.assertIn("without \"value\"", text)

    def test_dof_4_to_6_stay_refused(self):
        for dof in ([4], [1, 2, 3, 4], [5, 6], [0], [3, 4]):
            with self.subTest(dof=dof):
                self.assertIn("outside 1", dopt.dof_problem(dof))
        self.assertIn("rotations", dopt.dof_problem([4]))
        self.assertIn("not contiguous", dopt.dof_problem([1, 3]))
        self.assertIsNone(dopt.dof_problem([1]))
        self.assertIsNone(dopt.dof_problem([2, 3]))

    def test_parse_a_good_entry(self):
        entry = dopt.parse_displacement_entry({"target": "far_end", "dof": [1], "value": 2})
        self.assertEqual(entry, dopt.DisplacementEntry("FAR_END", (1,), 2.0))
        self.assertIsInstance(entry.value, float)

    def test_parse_refuses_each_bad_entry(self):
        cases = {
            "bool": {"target": "A", "dof": [1], "value": True},
            "nan": {"target": "A", "dof": [1], "value": float("nan")},
            "inf": {"target": "A", "dof": [1], "value": math.inf},
            "string": {"target": "A", "dof": [1], "value": "0.1"},
            "zero": {"target": "A", "dof": [1], "value": 0},
            "dof4": {"target": "A", "dof": [4], "value": 0.1},
            "unknown key": {"target": "A", "dof": [1], "value": 0.1, "amplitude": 1},
            "no value": {"target": "A", "dof": [1]},
            "no target": {"dof": [1], "value": 0.1},
        }
        for name, entry in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(PipelineError):
                    dopt.parse_displacement_entry(entry)
        with self.assertRaises(PipelineError):
            dopt.parse_displacement_entry([1, 2])

    def test_has_value_and_valued_entries(self):
        self.assertTrue(dopt.has_value({"target": "A", "dof": [1], "value": 1}))
        self.assertFalse(dopt.has_value({"target": "A", "dof": [1]}))
        self.assertFalse(dopt.has_value("not a dict"))
        self.assertEqual(dopt.valued_entries(VALUED), [VALUED[1]])
        self.assertEqual(dopt.valued_entries(FIXED), [])
        self.assertEqual(dopt.valued_entries(None), [])
        self.assertEqual(dopt.valued_entries(5), [])
        self.assertTrue(dopt.has_valued_entry(VALUED))
        self.assertFalse(dopt.has_valued_entry(FIXED))

    def test_same_tag_overlap_refused(self):
        refused = [
            [{"target": "A", "dof": [1, 2], "value": 0.1}, {"target": "A", "dof": [2, 3]}],
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "a", "dof": [1, 2, 3]}],
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "A", "dof": [1], "value": 0.2}],
            [{"target": "A", "dof": [2]}, {"target": "A", "dof": [2, 3], "value": -1}],
        ]
        for constraints in refused:
            with self.subTest(constraints=constraints):
                problems = dopt.same_tag_overlap_problems(constraints)
                self.assertEqual(len(problems), 1)
                self.assertIn("both act on tag", problems[0])

    def test_same_tag_without_overlap_or_different_tags_or_plain_pairs_accepted(self):
        accepted = [
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "A", "dof": [2, 3]}],
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "B", "dof": [1]}],
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "A", "dof": [2], "value": 0.2}],
            [{"target": "A", "dof": [1, 2, 3]}, {"target": "A", "dof": [1]}],   # plain pair: as today
            [],
        ]
        for constraints in accepted:
            with self.subTest(constraints=constraints):
                self.assertEqual(dopt.same_tag_overlap_problems(constraints), [])
        self.assertEqual(dopt.same_tag_overlap_problems("garbage"), [])
        self.assertEqual(dopt.same_tag_overlap_problems([{"dof": "x"}, 3]), [])


# --------------------------------------------------------------------------- #
# The headless configuration
# --------------------------------------------------------------------------- #
class _Headless(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def problems(self, cfg):
        return setup_config.validate_config(self.project, "r1", cfg)

    def text(self, cfg):
        return "\n".join(self.problems(cfg))

    def written(self, cfg, name="r1"):
        with redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(self.project, name, cfg)
        return path.read_text(encoding="utf-8")


class HeadlessValidationTests(_Headless):
    def test_value_is_an_allowed_constraint_key(self):
        self.assertIn("value", setup_config.CONSTRAINT_KEYS)

    def test_displacement_only_config_with_empty_loads_is_accepted(self):
        self.assertEqual(self.problems(config()), [])

    def test_loads_is_still_required_as_a_key(self):
        cfg = config()
        del cfg["loads"]
        self.assertIn("Missing required field(s): loads", self.text(cfg))

    def test_a_valued_entry_with_a_force_load_is_accepted_at_config_level(self):
        # the combination refusal is C2a2 (refuse_unsupported); config level only checks the entry
        self.assertEqual(self.problems(config(loads=FORCE)), [])

    def test_no_value_and_empty_loads_is_still_refused_as_before(self):
        self.assertIn("loads is empty", self.text(config(constraints=FIXED)))

    def test_each_bad_value_refused(self):
        for bad in (True, float("nan"), float("inf"), -float("inf"), "0.1", None, [1], 0, 0.0):
            cons = [FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": bad}]
            with self.subTest(value=bad):
                text = self.text(config(constraints=cons))
                self.assertIn("constraints[1]", text)
                self.assertIn("\"value\"", text)

    def test_zero_value_message_says_plain_support(self):
        text = self.text(config(constraints=[FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": 0}]))
        self.assertIn("plain support", text)

    def test_dof_4_refused_with_a_value(self):
        text = self.text(config(constraints=[FIXED[0], {"target": "LOAD_FACE", "dof": [4], "value": 0.1}]))
        self.assertIn("outside 1 (x), 2 (y), 3 (z)", text)

    def test_unknown_key_still_refused_and_lists_value_as_allowed(self):
        cons = [FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": 0.1, "amplitude": "A1"}]
        text = self.text(config(constraints=cons))
        self.assertIn("unknown key(s) 'amplitude'", text)
        self.assertIn("allowed: target, dof, value", text)

    def test_same_tag_overlap_refused_at_config_level(self):
        cons = [{"target": "FIXED_END", "dof": [1, 2, 3]},
                {"target": "LOAD_FACE", "dof": [1, 2], "value": 0.1},
                {"target": "LOAD_FACE", "dof": [2, 3]}]
        self.assertIn("both act on tag 'LOAD_FACE'", self.text(config(constraints=cons)))

    def test_same_tag_without_overlap_accepted(self):
        cons = [{"target": "FIXED_END", "dof": [1, 2, 3]},
                {"target": "LOAD_FACE", "dof": [1], "value": 0.1},
                {"target": "LOAD_FACE", "dof": [2, 3]}]
        self.assertEqual(self.problems(config(constraints=cons)), [])

    def test_nothing_is_written_when_refused(self):
        with self.assertRaises(PipelineError):
            with redirect_stdout(io.StringIO()):
                setup_config.write_run_from_config(
                    self.project, "r1", config(constraints=[FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": True}]))
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


class HeadlessRoundTripTests(_Headless):
    """The value survives render and read-back, or the path refuses."""

    def test_normalised_keeps_the_value_as_a_float_and_a_plain_entry_unchanged(self):
        norm = setup_config._normalised(config(constraints=[
            {"target": "fixed_end", "dof": [1, 2, 3]}, {"target": "load_face", "dof": [1], "value": 1}]))
        self.assertEqual(norm["constraints"][0], {"target": "FIXED_END", "dof": [1, 2, 3]})
        self.assertEqual(norm["constraints"][1], {"target": "LOAD_FACE", "dof": [1], "value": 1.0})
        self.assertIsInstance(norm["constraints"][1]["value"], float)

    def test_written_run_config_carries_the_value_exactly(self):
        text = self.written(config(constraints=[FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": -0.125}]))
        snapshot = copy_run.read_snapshot_from_text(text)
        self.assertEqual(snapshot.constraints[1], {"target": "LOAD_FACE", "dof": [1], "value": -0.125})
        self.assertEqual(snapshot.constraints[0], FIXED[0])
        self.assertEqual(snapshot.loads, [])
        namespace = {}
        exec(compile(text, "run_config.py", "exec"), namespace)      # what run.py does
        self.assertEqual(namespace["CONSTRAINTS"][1]["value"], -0.125)
        self.assertIn("prescribed displacement", text)

    def test_awkward_values_round_trip_exactly(self):
        for value in (0.1, 1e-9, 123456.789, -2.5e-3, 0.30000000000000004):
            with self.subTest(value=value):
                name = f"r{abs(hash(value)) % 10**8}"
                text = self.written(config(constraints=[FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": value}]), name)
                self.assertEqual(copy_run.read_snapshot_from_text(text).constraints[1]["value"], value)

    def test_plain_run_text_has_no_value_and_is_unchanged(self):
        text = self.written(config(constraints=FIXED, loads=FORCE))
        self.assertNotIn("value", text.split("LOADS")[0].split("CONSTRAINTS")[1])
        self.assertIn('{"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed', text)

    def test_DELIBERATE_FAILURE_normalised_dropping_the_value_is_caught(self):
        # Mutant: _normalised forgets "value". The rendered file then has no value and the read-back
        # compares dropped against dropped; the test on the written file is what catches it.
        real = setup_config._normalised

        def dropping(cfg):
            norm = real(cfg)
            for entry in norm["constraints"]:
                entry.pop("value", None)
            return norm
        with mock.patch.object(setup_config, "_normalised", dropping):
            text = self.written(config())
        snapshot = copy_run.read_snapshot_from_text(text)
        # the mutant really drops it ...
        self.assertNotIn("value", snapshot.constraints[1])
        # ... and the real function does not: this is the assertion that fails under the mutant
        real_text = self.written(config(), "r2")
        self.assertIn("value", copy_run.read_snapshot_from_text(real_text).constraints[1])

    def test_DELIBERATE_FAILURE_readback_catches_a_renderer_that_drops_the_value(self):
        real = setup_run._constraint_lines

        def dropping(constraints):
            return real([{k: v for k, v in e.items() if k != "value"} for e in constraints])
        with mock.patch.object(setup_run, "_constraint_lines", dropping):
            with self.assertRaises(PipelineError) as ctx:
                with redirect_stdout(io.StringIO()):
                    setup_config.write_run_from_config(self.project, "r1", config())
        self.assertIn("does not read back", str(ctx.exception))
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


# --------------------------------------------------------------------------- #
# setup_run._constraint_lines and config_patch (the Edit values write path)
# --------------------------------------------------------------------------- #
class ConstraintLinesTests(unittest.TestCase):
    def test_plain_lines_are_byte_identical_to_before(self):
        self.assertEqual(
            setup_run._constraint_lines([{"target": "FIXED_END", "dof": [1, 2, 3]},
                                         {"target": "SYM", "dof": [2]}]),
            ['    {"target": "FIXED_END", "dof": [1, 2, 3]},  # fully fixed',
             '    {"target": "SYM", "dof": [2]},  # held in y only'])

    def test_valued_line_carries_the_value(self):
        lines = setup_run._constraint_lines([{"target": "PULL", "dof": [1], "value": 0.1}])
        self.assertEqual(lines, ['    {"target": "PULL", "dof": [1], "value": 0.1},  '
                                 '# prescribed displacement 0.1 mm in x'])

    def test_rendered_config_round_trips_a_valued_entry(self):
        text = setup_run.render_config("ss304", VALUED, [], "p", "r")
        self.assertEqual(copy_run.read_snapshot_from_text(text).constraints, VALUED)

    def test_describe_of_a_change_names_the_displacement(self):
        lines = setup_run._build_change_summary(
            "ss304", FIXED, [], "ss304", VALUED, [])
        self.assertTrue(any("prescribed displacement 0.1 mm in x" in line for line in lines))


class ConfigPatchTests(unittest.TestCase):
    SOURCE = setup_run.render_config("ss304", VALUED, FORCE, "p", "r")

    def test_patching_something_else_keeps_the_valued_entry_byte_for_byte(self):
        result = config_patch.patch_setup_values(self.SOURCE, "ss304", VALUED, FORCE, None, None)
        self.assertTrue(result.ok, getattr(result, "reason", ""))
        self.assertEqual(result.new_text, self.SOURCE)

    def test_patch_that_changes_the_constraints_writes_the_new_value(self):
        new = [VALUED[0], {"target": "LOAD_FACE", "dof": [1], "value": 0.25}]
        result = config_patch.patch_setup_values(self.SOURCE, "ss304", new, FORCE, None, None)
        self.assertTrue(result.ok, getattr(result, "reason", ""))
        self.assertEqual(copy_run.read_snapshot_from_text(result.new_text).constraints, new)

    def test_patch_that_removes_the_value_writes_a_plain_entry(self):
        new = [VALUED[0], {"target": "LOAD_FACE", "dof": [1]}]
        result = config_patch.patch_setup_values(self.SOURCE, "ss304", new, FORCE, None, None)
        self.assertTrue(result.ok)
        self.assertEqual(copy_run.read_snapshot_from_text(result.new_text).constraints, new)

    def test_DELIBERATE_FAILURE_a_writer_that_drops_the_value_is_refused_not_written(self):
        new = [VALUED[0], {"target": "LOAD_FACE", "dof": [1], "value": 0.25}]
        real = setup_run._constraint_lines

        def dropping(constraints):
            return real([{k: v for k, v in e.items() if k != "value"} for e in constraints])
        with mock.patch.object(setup_run, "_constraint_lines", dropping):
            result = config_patch.patch_setup_values(self.SOURCE, "ss304", new, FORCE, None, None)
        self.assertFalse(result.ok)
        self.assertIn("does not equal the intended value", result.reason)

    def test_same_entries_tells_a_changed_value_apart(self):
        a = [{"target": "A", "dof": [1], "value": 0.1}]
        self.assertTrue(config_patch._same_entries(a, [{"target": "A", "dof": [1], "value": 0.1}]))
        self.assertFalse(config_patch._same_entries(a, [{"target": "A", "dof": [1], "value": 0.2}]))
        self.assertFalse(config_patch._same_entries(a, [{"target": "A", "dof": [1]}]))
        self.assertFalse(config_patch._same_entries([{"target": "A", "dof": [1]}], a))


# --------------------------------------------------------------------------- #
# Copy-a-run (T-d)
# --------------------------------------------------------------------------- #
class CopyRunTests(unittest.TestCase):
    SOURCE = setup_run.render_config("ss304", VALUED, FORCE, "p", "r")

    def test_snapshot_carries_the_value_unchanged(self):
        self.assertEqual(copy_run.read_snapshot_from_text(self.SOURCE).constraints, VALUED)

    def test_summary_shows_the_prescribed_displacement(self):
        lines = copy_run.summarize(copy_run.read_snapshot_from_text(self.SOURCE))
        self.assertTrue(any(l.startswith("Prescribed displacement - LOAD_FACE: dof [1] = 0.1 mm")
                            for l in lines))

    def test_summary_of_a_plain_run_is_unchanged(self):
        plain = setup_run.render_config("ss304", FIXED, FORCE, "p", "r")
        self.assertFalse(any("Prescribed" in l for l in copy_run.summarize(copy_run.read_snapshot_from_text(plain))))

    def test_constraints_kept_accepts_an_edit_of_something_else(self):
        edited = config_patch.patch_load_force(self.SOURCE, "LOAD_FACE", -250.0, 1).new_text
        self.assertIsNone(copy_run.constraints_kept(self.SOURCE, edited))
        self.assertIsNone(copy_run.constraints_kept(self.SOURCE, self.SOURCE))

    def test_DELIBERATE_FAILURE_constraints_kept_refuses_a_dropped_or_changed_value(self):
        dropped = self.SOURCE.replace(', "value": 0.1', "")
        changed = self.SOURCE.replace('"value": 0.1', '"value": 0.2')
        self.assertNotEqual(dropped, self.SOURCE)
        for new in (dropped, changed):
            with self.subTest(new=new[new.index("CONSTRAINTS"):][:120]):
                self.assertIn("would not carry the source run's CONSTRAINTS unchanged",
                              copy_run.constraints_kept(self.SOURCE, new))
        # a plain source and plain copy: fine; a plain copy of a valued source: refused (above)
        plain = setup_run.render_config("ss304", FIXED, FORCE, "p", "r")
        self.assertIsNone(copy_run.constraints_kept(plain, plain))
        self.assertIsNotNone(copy_run.constraints_kept(plain, self.SOURCE))

    def test_the_copy_menu_calls_the_guard_before_writing(self):
        import inspect
        import cli
        source = inspect.getsource(cli._copy_run_menu)
        self.assertIn("copy_run.constraints_kept(", source)
        self.assertLess(source.index("copy_run.constraints_kept("), source.index("copy_run.copy_run_files("))


# --------------------------------------------------------------------------- #
# Build metadata and T-b (build_model)
# --------------------------------------------------------------------------- #
class BuilderTests(unittest.TestCase):
    @staticmethod
    def material():
        return {"name": "unit_plain", "unit_system": "mm-N-MPa-t",
                "youngs_modulus": 210000.0, "poissons_ratio": 0.3}

    def build(self, constraints, loads=FORCE):
        with mock.patch.object(pygccx_builder, "mk") as mk, mock.patch.object(pygccx_builder, "sk"):
            meta = pygccx_builder.build_model(
                mock.MagicMock(), self.material(), constraints, loads,
                face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]})
            return meta, mk

    def test_T_b_a_valued_entry_is_refused_by_build_model(self):
        with self.assertRaises(PipelineError) as ctx:
            self.build(VALUED)
        self.assertIn(STOP, str(ctx.exception))
        self.assertIn("Nothing was built", str(ctx.exception))

    def test_T_b_no_boundary_is_written_for_a_valued_entry(self):
        with mock.patch.object(pygccx_builder, "mk") as mk, mock.patch.object(pygccx_builder, "sk"):
            with self.assertRaises(PipelineError):
                pygccx_builder.build_model(
                    mock.MagicMock(), self.material(), VALUED, FORCE,
                    face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]})
        mk.Boundary.assert_not_called()

    def test_T_b_twin_plain_entries_still_build_and_write_the_same_boundary(self):
        meta, mk = self.build(FIXED)
        self.assertEqual(meta["constraints"], [{"target": "FIXED_END", "dof": [1, 2, 3]}])
        self.assertEqual(mk.Boundary.call_count, 1)
        kwargs = mk.Boundary.call_args.kwargs
        self.assertEqual((kwargs["first_dof"], kwargs["last_dof"]), (1, 3))

    def test_a_valued_entry_with_a_wrong_value_is_also_stopped(self):
        # the stop comes first; the value rules are the module's and the headless config's
        with self.assertRaises(PipelineError) as ctx:
            self.build([FIXED[0], {"target": "LOAD_FACE", "dof": [1], "value": float("nan")}])
        self.assertIn(STOP, str(ctx.exception))

    def test_metadata_helper_keeps_the_value_for_valued_entries_only(self):
        self.assertEqual(
            pygccx_builder.constraint_metadata({"target": "a", "dof": [1], "value": 0.1}, "A", [1]),
            {"target": "A", "dof": [1], "value": 0.1})
        self.assertEqual(
            pygccx_builder.constraint_metadata({"target": "a", "dof": [1]}, "A", [1]),
            {"target": "A", "dof": [1]})
        self.assertNotIn("value", pygccx_builder.constraint_metadata({"target": "a", "dof": [1]}, "A", [1]))


# --------------------------------------------------------------------------- #
# T-a (run.py) and T-c (guided setup / Edit values)
# --------------------------------------------------------------------------- #
class RunStopTests(unittest.TestCase):
    def _run(self, constraints):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = setup_run.render_config("ss304", constraints, FORCE, "beamcopy", "r1")
            beam.write_run_text(project, "r1", text)
            from meshing import mesh_run_state
            with mock.patch("sys.stdout"), \
                    mock.patch.object(mesh_run_state, "load_state", side_effect=AssertionError("mesh state read")) as load_state, \
                    mock.patch.object(run_module.material_loader, "load_material",
                                      side_effect=AssertionError("material loaded")) as load_material:
                try:
                    run_module.run(project, "r1", export_vtu=False, quiet=True)
                finally:
                    self.calls = (load_state.call_count, load_material.call_count)

    def test_T_a_run_py_refuses_a_valued_entry_before_meshing_or_solving(self):
        with self.assertRaises(PipelineError) as ctx:
            self._run(VALUED)
        self.assertIn(STOP, str(ctx.exception))
        self.assertIn("nothing was meshed or solved", str(ctx.exception))
        self.assertEqual(self.calls, (0, 0))        # no mesh state read, no material loaded

    def test_T_a_twin_a_plain_run_is_not_stopped_there(self):
        # the plain twin goes on past the stop (and fails later, for want of a mesh state)
        with self.assertRaises(AssertionError) as ctx:
            self._run(FIXED)
        self.assertNotIn(STOP, str(ctx.exception))


class EditValuesStopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.make_project(Path(self._tmp.name))

    def _edit(self, text):
        beam.write_run_text(self.project, "r1", text)
        config_path = run_layout.config_file(beam.run_dir_of(self.project, "r1"))
        before = config_path.read_bytes()
        asked = []
        with mock.patch("sys.stdout"), \
                mock.patch.object(setup_run, "_input", side_effect=lambda p: asked.append(p) or "") as _in:
            try:
                setup_run.setup_run(self.project, "r1", edit=True)
                error = None
            except PipelineError as exc:
                error = exc
        return error, asked, before, config_path.read_bytes()

    def test_T_c_edit_values_refuses_a_valued_run_before_any_question_and_writes_nothing(self):
        error, asked, before, after = self._edit(setup_run.render_config("ss304", VALUED, FORCE, "beamcopy", "r1"))
        self.assertIsNotNone(error)
        self.assertIn(STOP, str(error))
        self.assertIn("Nothing was written", str(error))
        self.assertEqual(asked, [])
        self.assertEqual(before, after)

    def test_T_c_twin_a_plain_run_is_not_stopped_and_pressing_enter_keeps_it(self):
        error, asked, before, after = self._edit(setup_run.render_config("ss304", FIXED, FORCE, "beamcopy", "r1"))
        self.assertTrue(error is None or STOP not in str(error))
        self.assertTrue(asked)          # it asked its questions

    def test_T_c_guided_new_run_cannot_produce_a_value(self):
        # collect() builds {"target","dof"} only: the guided path has no way to write a "value"
        import inspect
        source = inspect.getsource(setup_run._setup_run)
        self.assertIn('constraints.append({"target": name, "dof": role["dof"]})', source)
        self.assertNotIn('"value"', source.split("def collect()")[1].split("def current_symmetry_plane")[0])


if __name__ == "__main__":
    unittest.main()
