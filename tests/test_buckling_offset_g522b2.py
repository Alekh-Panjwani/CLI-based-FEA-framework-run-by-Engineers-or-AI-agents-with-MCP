"""G5.2.2.b2: an offset (eccentric) force on a buckling run is refused (no solver, no mesher).

What is held here (PLAN.md of the leaf with PLAN_AMENDMENT_A A1 to A6; CRITIC_PLAN C-1 to C-6):
  * P1: a buckling configuration whose force has the offset [0, 0, 10] is refused by `fea setup --config`
    (in process and through its JSON body; nothing written) and listed by `fea presolve-check` (its
    check_run, on a hand-written run_config.py) under BUCKLING_WITH_OFFSET_FORCE; the words "offset",
    "eccentric", "centroid of the loaded face", the sentence of the done_test (a linear buckling step
    scales the moment of the offset with the load but does not give the strength lost by an eccentric
    column) and the way on (remove the offset; a LINEAR STATIC run with the offset force, never large
    deflection, A2);
  * A1: an entry typed "Force" and an entry with no type are judged as forces (as the solver-input
    builder reads them); a hand-written run_config.py with a plain force beside {"type": "Force", ...,
    "offset": [0, 0, 10]} is listed; the rule never raises, and a malformed offset ("x", [1, 2]) gives
    the set-up's shape problem only, and nothing at presolve-check (no PRESOLVE_INTERNAL_ERROR);
  * round 2 (ROUND2.md R2-1, CRITIC_WORK C-1): the offset is read as the solver-input builder reads it
    (float() of each value). An offset it reads as three numbers that are not all 0 (["0", "0", "10"],
    [True, 0, 0], "123") is refused on a buckling run: listed by presolve-check on a hand-written
    run_config.py, raised by require_presolve (the list `fea run` reads), refused by the builder and by
    the edit recheck, and listed at set-up beside the shape problem; an offset it reads as three zeros
    (["0", "0", "0"]) is not refused by the rule; one it cannot read as three numbers stays as before;
  * P2: not refused: offset absent, offset [0, 0, 0], a pressure; A6 (C-6): the same offset force on a
    STATIC run is written and passes presolve-check as before;
  * A5 (C-5): an offset force beside a pressure on a buckling run gives both refusals, each with its id;
  * the doors that get the words without an id: the solver-input builder (before any keyword) and the
    recheck of an edited buckling run (copy-run, edit-run, the menu's "Copy a run").

The project fixture is tests/_project_builder.make_project (a STEP file copied, tags from a stored
manifest); nothing is meshed or solved, and no process is started.

Run with:
    python -m unittest tests.test_buckling_offset_g522b2 -v
"""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError
from solving import analysis_options as ao, presolve_checks as pc, pygccx_builder
from tagging import copy_run, setup_config, setup_run
from tests import _project_builder as beam
from tests.test_plasticity_solver import StubModel, plain_material
from tools import presolve_check

PROJECT = "beamcopy"
ID = "BUCKLING_WITH_OFFSET_FORCE"
OWNER = "G5.2.2.b2 buckling offset force"

FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
AXIAL = {"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}
OFFSET = dict(AXIAL, offset=[0, 0, 10])
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5}
BUCK = {"type": "buckling", "modes": 3}
B_OFF = {"material": "ss304", "constraints": [FIXED], "loads": [OFFSET], "analysis": BUCK}

DONE_TEST_SENTENCE = ("a linear buckling step scales the moment of the offset with the load but does not "
                      "give the strength lost by an eccentric column")
WORDS = ("offset", "eccentric", "centroid of the loaded face", DONE_TEST_SENTENCE,
         "Remove the offset for the buckling run", "run a linear static analysis with the offset force")
NEVER = ("large deflection", "large-deflection", "nlgeom")
ECCENTRIC_WITH_PRESSURE = "An offset (eccentric) force load together with a pressure load"
SHAPE_PROBLEM = "loads[0]: 'offset' must be three finite numbers [dx, dy, dz] in mm."
# ROUND2.md R2-1: offsets the solver-input builder reads (float() of each value) as three numbers not all 0
BUILDER_READ = (["0", "0", "10"], [True, 0, 0], "123")


def config(**changes):
    """B_OFF with changes; a value None removes the key."""
    result = copy.deepcopy(B_OFF)
    for key, value in changes.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = copy.deepcopy(value)
    return result


def rule(loads):
    """buckling_problems of a run that is valid but for its loads."""
    return ao.buckling_problems(constraints=[FIXED], loads=loads, symmetry_plane=None,
                                gravity_present=False, validation=None, material_name="ss304",
                                is_plastic=False)


def branches(loads):
    return [branch for branch, _ in rule(loads)]


def run_config_text(values: dict) -> str:
    """A hand-written run_config.py holding the values of a JSON configuration."""
    lines = [f"MATERIAL = {values.get('material')!r}",
             f"CONSTRAINTS = {values.get('constraints', [])!r}",
             f"LOADS = {values.get('loads', [])!r}"]
    if "analysis" in values:
        lines.append(f"ANALYSIS = {values['analysis']!r}")
    return "\n".join(lines) + "\n"


def presolve_ids(loads, analysis=BUCK):
    return [f.id for f in pc.check_presolve(constraints=[FIXED], loads=copy.deepcopy(loads),
                                            symmetry_plane=None, gravity_spec=None, validation_spec=None,
                                            material_name="ss304", analysis_spec=analysis)]


def listing(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(Path(folder).rglob("*"))}


# --------------------------------------------------------------------------- the rule itself
class RuleTests(unittest.TestCase):
    def test_p1_an_offset_force_is_one_problem_with_its_own_words(self):
        found = rule([OFFSET])
        self.assertEqual([b for b, _ in found], ["buckling_with_offset_force"])
        message = found[0][1]
        for words in WORDS + ("'LOAD_FACE'",):
            self.assertIn(words, message)
        for words in NEVER:
            self.assertNotIn(words, message)

    def test_a1_a_force_is_read_as_the_builder_reads_it(self):
        for kind in ("force", "Force", "FORCE", None):
            entry = dict(OFFSET) if kind is not None else {k: v for k, v in OFFSET.items() if k != "type"}
            if kind is not None:
                entry["type"] = kind
            with self.subTest(type=kind):
                self.assertIn("buckling_with_offset_force", branches([entry]))
        # the hand-written case of C-1: a plain force beside a "Force" entry that carries the offset
        self.assertIn("buckling_with_offset_force", branches([AXIAL, dict(OFFSET, type="Force")]))

    def test_p2_no_offset_a_zero_offset_and_a_pressure_are_not_refused(self):
        for loads in ([AXIAL], [dict(AXIAL, offset=[0, 0, 0])], [dict(AXIAL, offset=[0.0, 0.0, 0.0])],
                      [dict(AXIAL, offset=(0, 0, 0))], [PRESSURE], [PRESSURE, AXIAL]):
            with self.subTest(loads=loads):
                self.assertEqual(rule(loads), [])

    def test_a_pressure_entry_with_an_offset_key_is_not_a_force(self):
        self.assertNotIn("buckling_with_offset_force", branches([dict(PRESSURE, offset=[0, 0, 10])]))

    def test_a1_never_raises_and_leaves_an_offset_the_builder_cannot_read_to_the_shape_check(self):
        bad_offsets = ("x", 5, None, [], [1, 2], [1, 2, 3, 4], [None, 0, 0], {"x": 1}, "1e5", "12",
                       ["0", "0", "ten"], object())
        for offset in bad_offsets:
            with self.subTest(offset=offset):
                self.assertNotIn("buckling_with_offset_force", branches([dict(AXIAL, offset=offset)]))
        for loads in (None, 5, "x", {}, {"loads": [OFFSET]}, [None], [5], ["x"], [[OFFSET]],
                      [{"type": None, "offset": [0, 0, 10]}], [{"type": 5, "offset": [0, 0, 10]}],
                      [{"offset": "x"}], [{"type": "force", "offset": 5}]):
            with self.subTest(loads=loads):
                self.assertNotIn("buckling_with_offset_force", branches(loads))

    def test_r2_the_offset_is_read_as_the_builder_reads_it(self):
        # ROUND2.md R2-1: float() of each value, as solving.pygccx_builder.build_model reads it
        for offset in BUILDER_READ + ((0, " -5 ", 0), [float("nan"), 0, 0], [float("inf"), 0, 0]):
            with self.subTest(offset=offset):
                self.assertEqual(branches([dict(AXIAL, offset=offset)]), ["buckling_with_offset_force"])
        for offset in (["0", "0", "0"], [False, 0, 0], "000", [0.0, -0.0, "0"]):
            with self.subTest(offset=offset):
                self.assertEqual(rule([dict(AXIAL, offset=offset)]), [])

    def test_several_offset_forces_give_one_problem_that_names_them_all(self):
        found = rule([OFFSET, dict(OFFSET, target="OTHER_FACE", offset=[5, 0, 0])])
        offsets = [m for b, m in found if b == "buckling_with_offset_force"]
        self.assertEqual(len(offsets), 1)
        self.assertIn("The forces on 'LOAD_FACE', 'OTHER_FACE' have an offset", offsets[0])

    def test_an_unreadable_target_still_gives_the_problem(self):
        found = rule([dict(OFFSET, target=7)])
        self.assertEqual([b for b, _ in found], ["buckling_with_offset_force"])
        self.assertTrue(found[0][1].startswith("A force of this run has an offset"), found[0][1])

    def test_the_branch_comes_last(self):
        found = ao.buckling_problems(constraints=[], loads=[OFFSET], symmetry_plane="XZ",
                                     gravity_present=True, validation={"case": "cantilever_end_load"})
        self.assertEqual([b for b, _ in found][-1], "buckling_with_offset_force")

    def test_a6_the_static_rules_do_not_refuse_the_same_offset_force(self):
        self.assertEqual(ao.unsupported_problems(ao.AnalysisOptions(), [OFFSET], None), [])


# --------------------------------------------------------------------------- the pre-solve check list
class PresolveListTests(unittest.TestCase):
    def test_p1_the_id_its_owner_and_its_place(self):
        failed = pc.check_presolve(constraints=[FIXED], loads=[copy.deepcopy(OFFSET)], symmetry_plane=None,
                                   gravity_spec=None, validation_spec=None, material_name="ss304",
                                   analysis_spec=BUCK)
        self.assertEqual([(f.id, f.owner_feature) for f in failed], [(ID, OWNER)])
        self.assertEqual(failed[0].message, rule([OFFSET])[0][1])
        self.assertEqual(dict(pc.CHECKS)[ID], OWNER)
        ids = list(pc.ALL_CHECK_IDS)
        self.assertEqual(ids.index(ID), ids.index("BUCKLING_WITH_VALIDATION") + 1)

    def test_a1_force_typed_Force_and_without_type(self):
        typeless = {k: v for k, v in OFFSET.items() if k != "type"}
        for loads in ([AXIAL, dict(OFFSET, type="Force")], [typeless]):
            with self.subTest(loads=loads):
                self.assertIn(ID, presolve_ids(loads))

    def test_a1_a_malformed_offset_lists_nothing_and_never_crashes(self):
        for offset in ("x", [1, 2]):
            with self.subTest(offset=offset):
                self.assertEqual(presolve_ids([dict(AXIAL, offset=offset)]), [])
                # `fea run` reaches the same list through require_presolve: no refusal, no crash
                parsed = pc.require_presolve(constraints=[FIXED], loads=[dict(AXIAL, offset=offset)],
                                             symmetry_plane=None, gravity_spec=None, validation_spec=None,
                                             material_name="ss304", analysis_spec=BUCK)
                self.assertEqual(parsed.analysis.type, "buckling")

    def test_a5_beside_a_pressure_both_ids_in_this_order(self):
        self.assertEqual(presolve_ids([PRESSURE, OFFSET]), [ID, "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD"])

    def test_r2_an_offset_the_builder_reads_is_listed_and_stops_require_presolve(self):
        for offset in BUILDER_READ:
            loads = [dict(AXIAL, offset=offset)]
            with self.subTest(offset=offset):
                self.assertEqual(presolve_ids(loads), [ID])
                with self.assertRaises(pc.PresolveRefusal) as caught:
                    pc.require_presolve(constraints=[FIXED], loads=copy.deepcopy(loads), symmetry_plane=None,
                                        gravity_spec=None, validation_spec=None, material_name="ss304",
                                        analysis_spec=BUCK)
                self.assertEqual(caught.exception.check_id, ID)
                self.assertIn(DONE_TEST_SENTENCE, str(caught.exception))
                # static untouched: the same force on a static run is not listed by this rule
                self.assertNotIn(ID, presolve_ids(loads, analysis=None))

    def test_a6_c6_a_static_run_with_the_same_force_passes(self):
        self.assertEqual(presolve_ids([OFFSET], analysis=None), [])
        self.assertEqual(presolve_ids([OFFSET], analysis={"type": "static"}), [])

    def test_p2_buckling_without_offset_or_with_a_zero_offset_passes(self):
        for loads in ([AXIAL], [dict(AXIAL, offset=[0, 0, 0])], [PRESSURE]):
            with self.subTest(loads=loads):
                self.assertEqual(presolve_ids(loads), [])


# --------------------------------------------------------------------------- set-up and presolve-check doors
class _Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.project = beam.make_project(self.tmp / "projects", PROJECT, previous_run="base")

    def write(self, values, run="r1"):
        with redirect_stdout(io.StringIO()):
            return setup_config.write_run_from_config(self.project, run, values,
                                                      physical_defaults=False, notes=[])

    def refused(self, values, run="r1") -> list[str]:
        before = listing(self.project)
        with self.assertRaises(setup_config.ConfigRefused) as caught:
            self.write(values, run)
        self.assertEqual(listing(self.project), before, "a refusal wrote something")
        self.assertFalse(run_layout.run_root(self.project, run).exists())
        self.assertFalse((self.project / f".creating_{run}").exists())
        return caught.exception.problems

    def presolve(self, values, run="hand"):
        beam.write_run_text(self.project, run, run_config_text(values))
        return presolve_check.check_run(self.project, run)

    def offset_problems(self, problems):
        return [p for p in problems if DONE_TEST_SENTENCE in p]


class SetupAndPresolveTests(_Project):
    def test_p1_refused_at_setup_and_listed_by_presolve_check_with_the_same_words(self):
        problems = self.refused(B_OFF)
        hits = self.offset_problems(problems)
        self.assertEqual(len(hits), 1, problems)
        for words in WORDS:
            self.assertIn(words, hits[0])
        checked = self.presolve(B_OFF)
        self.assertEqual(checked["status"], "PRESOLVE_CHECKS_FAILED")
        self.assertEqual([c["id"] for c in checked["failed_checks"]], [ID])
        self.assertEqual(checked["failed_checks"][0]["message"], hits[0])
        self.assertEqual(checked["failed_checks"][0]["owner_feature"], OWNER)

    def test_p1_the_json_door_of_setup_config(self):
        source = self.tmp / "b_off.json"
        source.write_text(json.dumps(B_OFF), encoding="utf-8")
        before = listing(self.project)
        with redirect_stdout(io.StringIO()):
            body = setup_run.config_json_body([str(self.project), "j1", "--config", str(source),
                                               "--no-physical-defaults", "--json"])
        self.assertEqual(body["status"], "refused", body)
        self.assertEqual(len(self.offset_problems(body["problems"])), 1, body["problems"])
        self.assertEqual(listing(self.project), before)

    def test_a1_typed_Force_and_typeless_entries_are_refused_at_setup_too(self):
        typeless = {k: v for k, v in OFFSET.items() if k != "type"}
        for loads in ([AXIAL, dict(OFFSET, type="Force")], [typeless]):
            with self.subTest(loads=loads):
                problems = self.refused(config(loads=loads))
                self.assertEqual(len(self.offset_problems(problems)), 1, problems)
        checked = self.presolve(config(loads=[AXIAL, dict(OFFSET, type="Force")]))
        self.assertIn(ID, [c["id"] for c in checked["failed_checks"]])

    def test_a1_a_malformed_offset_gives_the_shape_problem_only(self):
        for offset in ("x", [1, 2]):
            with self.subTest(offset=offset):
                problems = self.refused(config(loads=[dict(AXIAL, offset=offset)]))
                self.assertEqual(problems,
                                 [SHAPE_PROBLEM])

    def test_r2_an_offset_the_builder_reads_gets_the_shape_problem_and_this_rule_at_setup(self):
        for offset in BUILDER_READ:
            with self.subTest(offset=offset):
                problems = self.refused(config(loads=[dict(AXIAL, offset=offset)]))
                self.assertIn(SHAPE_PROBLEM, problems)
                self.assertEqual(len(self.offset_problems(problems)), 1, problems)

    def test_r2_a_hand_written_offset_the_builder_reads_is_listed_by_presolve_check(self):
        for number, offset in enumerate(BUILDER_READ):
            with self.subTest(offset=offset):
                checked = self.presolve(config(loads=[dict(AXIAL, offset=offset)]), run=f"hand{number}")
                self.assertEqual(checked["status"], "PRESOLVE_CHECKS_FAILED")
                self.assertEqual([c["id"] for c in checked["failed_checks"]], [ID])
                self.assertIn(DONE_TEST_SENTENCE, checked["failed_checks"][0]["message"])

    def test_p2_written_without_offset_with_a_zero_offset_and_with_a_pressure(self):
        for run, loads in (("n1", [AXIAL]), ("n2", [dict(AXIAL, offset=[0, 0, 0])]), ("n3", [PRESSURE])):
            with self.subTest(loads=loads):
                path = self.write(config(loads=loads), run)
                self.assertTrue(path.is_file())
                checked = presolve_check.check_run(self.project, run)
                self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))

    def test_a6_c6_the_same_offset_force_on_a_static_run_is_written_and_passes(self):
        path = self.write(config(analysis=None), "s1")
        self.assertIn('"offset": [0, 0, 10]', path.read_text(encoding="utf-8"))
        checked = presolve_check.check_run(self.project, "s1")
        self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))

    def test_a5_beside_a_pressure_both_refusals_at_setup_and_presolve(self):
        values = config(loads=[PRESSURE, OFFSET])
        problems = self.refused(values)
        self.assertEqual(len(self.offset_problems(problems)), 1, problems)
        self.assertEqual(len([p for p in problems if ECCENTRIC_WITH_PRESSURE in p]), 1, problems)
        checked = self.presolve(values)
        self.assertEqual([c["id"] for c in checked["failed_checks"]], [ID, "ECCENTRIC_FORCE_WITH_PRESSURE_LOAD"])


# --------------------------------------------------------------------------- doors with the words, no id
class OtherDoorTests(unittest.TestCase):
    def build(self, analysis, loads):
        return pygccx_builder.build_model(
            StubModel(), plain_material(), [FIXED], loads,
            face_centroids={"LOAD_FACE": [400.0, 10.0, 10.0]}, analysis=analysis)

    def test_the_builder_refuses_before_any_keyword(self):
        with self.assertRaises(PipelineError) as ctx:
            self.build(ao.parse_analysis(BUCK), [copy.deepcopy(OFFSET)])
        self.assertIn(DONE_TEST_SENTENCE, str(ctx.exception))

    def test_r2_the_builder_refuses_an_offset_it_reads_as_numbers(self):
        for offset in BUILDER_READ:
            with self.subTest(offset=offset):
                with self.assertRaises(PipelineError) as ctx:
                    self.build(ao.parse_analysis(BUCK), [dict(AXIAL, offset=offset)])
                self.assertIn(DONE_TEST_SENTENCE, str(ctx.exception))

    def test_the_builder_takes_the_same_force_on_a_static_run_to_its_first_keyword(self):
        with self.assertRaises(AssertionError) as ctx:
            self.build(ao.parse_analysis(None), [copy.deepcopy(OFFSET)])
        self.assertIn("the guard should have raised before this", str(ctx.exception))

    def test_the_recheck_of_an_edited_buckling_run_names_the_offset(self):
        refusal = copy_run.buckling_edit_refusal(run_config_text(B_OFF))
        self.assertIsNotNone(refusal)
        self.assertIn(DONE_TEST_SENTENCE, refusal)
        self.assertIsNone(copy_run.buckling_edit_refusal(run_config_text(config(loads=[AXIAL]))))

    def test_r2_the_edit_recheck_names_an_offset_the_builder_reads(self):
        for offset in BUILDER_READ:
            with self.subTest(offset=offset):
                refusal = copy_run.buckling_edit_refusal(
                    run_config_text(config(loads=[dict(AXIAL, offset=offset)])))
                self.assertIsNotNone(refusal)
                self.assertIn(DONE_TEST_SENTENCE, refusal)


if __name__ == "__main__":
    unittest.main()
