"""
L2.2 chunk C2a2: the step-level boundary for a prescribed displacement, the node-set level refusal (R3),
and the wiring of the refusals (R1) at EVERY entry point: build_model, run.py, headless setup_config,
the guided setup_run checks, copy_run / the Copy menu. Also has_any_load with constraints and the one
"no loads and no prescribed displacement" text.

A valued constraint is an entry {"target", "dof", "value"} (mm). It is refused together with nlgeom,
plasticity, GRAVITY, any load and a symmetry plane; each combination has its own message and each entry
point has a test per combination, plus allowed twins. A mutant that removes `constraints` from one call
site makes the test of that site fail (checked by hand and recorded in BUILD_3.txt).

Run with:
    python -m unittest tests.test_displacement_build -v
"""

import inspect
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core.logging_setup import PipelineError
from solving import displacement_options as dopt
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions, refuse_unsupported
from solving.gravity_options import NO_LOADS_TEXT, has_any_load, parse_gravity
from tagging import copy_run, setup_config, setup_run
from tests import _project_builder as beam
from tests._scripted import typed
from tests.test_gravity_copy_run_menu import CONFIG as COPY_CONFIG
from tests.test_gravity_copy_run_menu import _Library
from tests.test_gravity_guided_setup import (FORCE_Y, GRAVITY_MINUS_Y, GRAVITY_NO, NO_LOAD,
                                             TAIL_NO_GRAVITY, new_run_answers)
from tests.test_setup_step_back import SetupFixture

PLAIN = {"target": "FIXED_END", "dof": [1, 2, 3]}
DRIVEN = {"target": "LOAD_FACE", "dof": [1], "value": 0.1}
VALUED = [PLAIN, DRIVEN]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]
GRAVITY_DICT = {"direction": [0, 0, -1]}
GRAVITY = parse_gravity(GRAVITY_DICT)
NOLOADS = "The run configuration defines no loads and no prescribed displacement."
PLASTIC = {"model": "von_mises_isotropic", "stress_measure": "true",
           "strain_measure": "equivalent_plastic_logarithmic",
           "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0}]}

# the substring each combination's message carries
NLGEOM = "together with large deflection"
PLASTICITY = "together with plasticity"
GRAV = "together with GRAVITY"
LOAD = "together with a load"
SYMMETRY = "together with a symmetry plane"


def material(plastic=False):
    data = {"name": "unit_plain", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
            "poissons_ratio": 0.3, "density": 7.9e-9}
    if plastic:
        data["plasticity"] = PLASTIC
    return data


# --------------------------------------------------------------------------- #
# The pure rules
# --------------------------------------------------------------------------- #
class CombinationRuleTests(unittest.TestCase):
    def problems(self, constraints=VALUED, options=None, loads=(), symmetry=None, gravity=None):
        return dopt.combination_problems(constraints, options or AnalysisOptions(), list(loads),
                                         symmetry, gravity)

    def test_each_combination_has_its_own_message(self):
        cases = [
            (dict(options=AnalysisOptions(nlgeom=True)), NLGEOM),
            (dict(options=AnalysisOptions(plasticity=True)), PLASTICITY),
            (dict(gravity=GRAVITY), GRAV),
            (dict(loads=FORCE), LOAD),
            (dict(symmetry="XY"), SYMMETRY),
        ]
        for kwargs, expected in cases:
            with self.subTest(expected=expected):
                found = self.problems(**kwargs)
                self.assertEqual(len(found), 1)
                self.assertIn(expected, found[0])
                self.assertIn("LOAD_FACE", found[0])         # names the valued tag

    def test_a_pressure_load_counts_as_a_load(self):
        found = self.problems(loads=[{"target": "TOP", "type": "pressure", "magnitude": 1.0}])
        self.assertIn(LOAD, found[0])

    def test_twins_without_a_value_or_without_a_combination_are_not_refused(self):
        self.assertEqual(self.problems(), [])                                  # valued, nothing else
        for kwargs in (dict(options=AnalysisOptions(nlgeom=True)), dict(loads=FORCE),
                       dict(gravity=GRAVITY), dict(symmetry="XY")):
            self.assertEqual(self.problems(constraints=[PLAIN], **kwargs), [])
            self.assertEqual(self.problems(constraints=None, **kwargs), [])

    def test_several_combinations_give_several_messages(self):
        found = self.problems(options=AnalysisOptions(nlgeom=True), loads=FORCE, symmetry="XY")
        self.assertEqual(len(found), 3)


class RefuseUnsupportedTests(unittest.TestCase):
    def refused(self, **kwargs):
        args = dict(options=AnalysisOptions(), loads=[], symmetry_plane=None, gravity=None,
                    constraints=VALUED)
        args.update(kwargs)
        with self.assertRaises(PipelineError) as ctx:
            refuse_unsupported(args["options"], args["loads"], args["symmetry_plane"],
                               args["gravity"], args["constraints"])
        return str(ctx.exception)

    def test_valued_with_each_combination_is_refused(self):
        self.assertIn(NLGEOM, self.refused(options=AnalysisOptions(nlgeom=True)))
        self.assertIn(PLASTICITY, self.refused(options=AnalysisOptions(plasticity=True)))
        self.assertIn(GRAV, self.refused(gravity=GRAVITY))
        self.assertIn(LOAD, self.refused(loads=FORCE))
        self.assertIn(SYMMETRY, self.refused(symmetry_plane="XY"))

    def test_the_constraints_argument_is_optional_and_a_plain_list_changes_nothing(self):
        refuse_unsupported(AnalysisOptions(), FORCE, None)
        refuse_unsupported(AnalysisOptions(), FORCE, None, None, None)
        refuse_unsupported(AnalysisOptions(), FORCE, "XY", None, [PLAIN])
        refuse_unsupported(AnalysisOptions(nlgeom=True), FORCE, None, None, [PLAIN])
        refuse_unsupported(AnalysisOptions(), [], None, None, VALUED)          # the allowed twin


class HasAnyLoadTests(unittest.TestCase):
    def test_a_valued_constraint_counts_and_the_old_calls_are_unchanged(self):
        self.assertTrue(has_any_load([], None, VALUED))
        self.assertTrue(has_any_load(None, None, VALUED))
        self.assertFalse(has_any_load([], None, [PLAIN]))
        self.assertFalse(has_any_load([], None, None))
        self.assertFalse(has_any_load([], None, "garbage"))
        self.assertFalse(has_any_load([]))
        self.assertTrue(has_any_load(FORCE))
        self.assertTrue(has_any_load([], GRAVITY))
        self.assertTrue(has_any_load(FORCE, GRAVITY, VALUED))

    def test_the_new_text_is_the_one_text(self):
        self.assertEqual(NO_LOADS_TEXT, NOLOADS)


class NodeConflictRuleTests(unittest.TestCase):
    NODES = {"A": {1, 2, 3}, "B": {3, 4}, "C": {5, 6}}

    def conflicts(self, constraints):
        return dopt.node_dof_conflicts(constraints, self.NODES)

    def test_a_shared_node_with_a_shared_dof_is_refused_whatever_the_pairing(self):
        refused = [
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "B", "dof": [1, 2]}],          # valued + plain
            [{"target": "A", "dof": [1], "value": 0.1}, {"target": "B", "dof": [1], "value": 0.2}],  # valued + valued
            [{"target": "A", "dof": [1, 2, 3]}, {"target": "B", "dof": [3], "value": 0.2}],       # plain first
            [{"target": "A", "dof": [2], "value": 0.1}, {"target": "A", "dof": [1, 2, 3]}],       # same tag
        ]
        for constraints in refused:
            with self.subTest(constraints=constraints):
                found = self.conflicts(constraints)
                self.assertEqual(len(found), 1)
                self.assertIn("shared node", found[0])
                self.assertIn("last one wins", found[0])

    def test_the_message_names_the_tags_and_the_dof(self):
        text = self.conflicts([{"target": "A", "dof": [1, 2], "value": 0.1},
                               {"target": "B", "dof": [2, 3]}])[0]
        self.assertIn("'A'", text)
        self.assertIn("'B'", text)
        self.assertIn("[2]", text)
        self.assertIn("node 3", text)

    def test_different_dofs_at_a_shared_node_are_not_a_conflict(self):
        self.assertEqual(self.conflicts([{"target": "A", "dof": [1], "value": 0.1},
                                         {"target": "B", "dof": [2, 3]}]), [])

    def test_the_same_dof_on_disjoint_node_sets_is_not_a_conflict(self):
        self.assertEqual(self.conflicts([{"target": "A", "dof": [1], "value": 0.1},
                                         {"target": "C", "dof": [1, 2, 3]}]), [])

    def test_two_plain_entries_are_never_reported(self):
        self.assertEqual(self.conflicts([{"target": "A", "dof": [1, 2, 3]},
                                         {"target": "B", "dof": [1, 2, 3]}]), [])


# --------------------------------------------------------------------------- #
# build_model: the step-level boundary and the refusals
# --------------------------------------------------------------------------- #
class _NodeSet:
    def __init__(self, name, ids):
        self.name, self.ids = name, tuple(ids)


class BuildModelTests(unittest.TestCase):
    SETS = {"FIXED_END": (1, 2, 3), "LOAD_FACE": (7, 8, 9), "OTHER": (3, 9)}

    def build(self, constraints, loads=(), analysis=None, gravity=None, mat=None, sets=None):
        sets = dict(self.SETS if sets is None else sets)
        model = mock.MagicMock()

        def get_set(name):
            if name not in sets:
                raise ValueError(f"No set with name {name} found.")
            return _NodeSet(name, sets[name])
        model.mesh.get_node_set_by_name.side_effect = get_set
        with mock.patch.object(pygccx_builder, "mk") as mk, mock.patch.object(pygccx_builder, "sk") as sk:
            self.mk, self.sk, self.model = mk, sk, model
            return pygccx_builder.build_model(
                model, mat or material(), constraints, list(loads),
                face_centroids={"LOAD_FACE": [0.0, 0.0, 0.0]}, analysis=analysis, gravity=gravity)

    def refused(self, *args, **kwargs):
        with self.assertRaises(PipelineError) as ctx:
            self.build(*args, **kwargs)
        return str(ctx.exception)

    # ---- the real path
    def test_a_valued_entry_is_written_as_a_step_level_boundary_and_the_plain_one_stays_model_level(self):
        meta = self.build(VALUED)
        self.assertEqual(self.mk.Boundary.call_count, 1)                 # FIXED_END only, model level
        self.assertEqual(self.mk.Boundary.call_args.args[0].name, "FIXED_END")
        self.assertEqual(self.sk.Boundary.call_count, 1)
        args = self.sk.Boundary.call_args.args
        self.assertEqual((args[0].name, args[1], args[2], args[3]), ("LOAD_FACE", 1, 0.1, None))
        self.assertEqual(meta["constraints"][1], {"target": "LOAD_FACE", "dof": [1], "value": 0.1})
        self.assertEqual(meta["constraints"][0], {"target": "FIXED_END", "dof": [1, 2, 3]})

    def test_the_boundary_is_in_the_step_keyword_list_after_static_and_before_the_output(self):
        self.build(VALUED)
        step = self.sk.Step.return_value
        keywords = list(step.add_step_keywords.call_args.args)
        order = [self.sk.Static.return_value, self.sk.Boundary.return_value,
                 self.sk.NodeFile.return_value, self.sk.ElFile.return_value]
        self.assertEqual([k for k in keywords if k in order], order)

    def test_several_valued_entries_share_one_keyword(self):
        sets = {"FIXED_END": (1, 2, 3), "A": (10, 11), "B": (20, 21)}
        self.build([PLAIN, {"target": "A", "dof": [1, 2], "value": 0.1},
                    {"target": "B", "dof": [3], "value": -0.2}], sets=sets)
        self.assertEqual(self.sk.Boundary.call_count, 1)
        first = self.sk.Boundary.call_args.args
        self.assertEqual((first[0].name, first[1], first[2], first[3]), ("A", 1, 0.1, 2))
        added = self.sk.Boundary.return_value.add_condition.call_args.args
        self.assertEqual((added[0].name, added[1], added[2], added[3]), ("B", 3, -0.2, None))

    def test_a_run_without_a_value_writes_no_step_boundary(self):
        meta = self.build([PLAIN], loads=FORCE)
        self.sk.Boundary.assert_not_called()
        self.assertEqual(meta["constraints"], [PLAIN])
        keywords = list(self.sk.Step.return_value.add_step_keywords.call_args.args)
        self.assertNotIn(self.sk.Boundary.return_value, keywords)

    def test_a_negative_value_and_a_multi_dof_entry(self):
        self.build([PLAIN, {"target": "LOAD_FACE", "dof": [1, 2, 3], "value": -0.05}])
        args = self.sk.Boundary.call_args.args
        self.assertEqual((args[1], args[2], args[3]), (1, -0.05, 3))

    # ---- R1 through build_model
    def test_valued_with_nlgeom_is_refused(self):
        self.assertIn(NLGEOM, self.refused(VALUED, analysis=AnalysisOptions(nlgeom=True)))

    def test_valued_with_plasticity_is_refused(self):
        text = self.refused(VALUED, analysis=AnalysisOptions(plasticity=True), mat=material(plastic=True))
        self.assertIn(PLASTICITY, text)

    def test_valued_with_gravity_is_refused(self):
        self.assertIn(GRAV, self.refused(VALUED, gravity=GRAVITY))

    def test_valued_with_a_load_is_refused(self):
        self.assertIn(LOAD, self.refused(VALUED, loads=FORCE))

    def test_a_refused_combination_writes_nothing(self):
        with self.assertRaises(PipelineError):
            self.build(VALUED, loads=FORCE)
        self.mk.Boundary.assert_not_called()
        self.sk.Boundary.assert_not_called()

    def test_a_bad_value_is_refused_before_anything_is_written(self):
        for bad in (0, float("nan"), True, "0.1"):
            with self.subTest(value=bad):
                self.refused([PLAIN, {"target": "LOAD_FACE", "dof": [1], "value": bad}])
                self.mk.Boundary.assert_not_called()

    # ---- R3 through build_model
    def test_a_shared_node_dof_with_a_plain_entry_of_another_tag_is_refused(self):
        text = self.refused([PLAIN, {"target": "OTHER", "dof": [1], "value": 0.1}])   # node 3 is in both
        self.assertIn("'FIXED_END'", text)
        self.assertIn("'OTHER'", text)
        self.assertIn("[1]", text)
        self.assertIn("Nothing was built", text)
        self.mk.Boundary.assert_not_called()
        self.sk.Boundary.assert_not_called()

    def test_a_shared_node_dof_between_two_valued_entries_is_refused(self):
        sets = {"FIXED_END": (1, 2, 3), "A": (10, 11), "B": (11, 12)}
        text = self.refused([PLAIN, {"target": "A", "dof": [1], "value": 0.1},
                             {"target": "B", "dof": [1], "value": 0.2}], sets=sets)
        self.assertIn("shared node", text)

    def test_a_shared_node_with_different_dofs_is_built(self):
        self.build([{"target": "FIXED_END", "dof": [2, 3]}, {"target": "OTHER", "dof": [1], "value": 0.1}])
        self.assertEqual(self.sk.Boundary.call_count, 1)

    def test_two_plain_entries_sharing_a_node_are_built_as_before_when_no_entry_is_valued(self):
        self.build([PLAIN, {"target": "OTHER", "dof": [1, 2, 3]}], loads=FORCE)
        self.assertEqual(self.mk.Boundary.call_count, 2)

    def test_the_same_tag_twice_with_one_dof_is_refused(self):
        text = self.refused([PLAIN, {"target": "FIXED_END", "dof": [1], "value": 0.1}])
        self.assertIn("shared node", text)

    def test_a_valued_entry_whose_tag_has_no_node_set_is_refused(self):
        text = self.refused([PLAIN, {"target": "NOWHERE", "dof": [1], "value": 0.1}])
        self.assertIn("NOWHERE", text)
        self.assertIn("node set", text)

    # ---- the no-load rule
    def test_neither_a_load_nor_gravity_nor_a_value_is_refused_with_the_new_text(self):
        self.assertEqual(self.refused([PLAIN]), NOLOADS)

    def test_a_valued_run_without_any_load_is_not_a_no_load_run(self):
        self.build(VALUED)                       # no PipelineError


# --------------------------------------------------------------------------- #
# run.py: the call site passes the constraints.  L2.2-C2b removed the temporary stop T-a, so the rule at
# run.py's refuse_unsupported call now fires BEHAVIOURALLY: a valued run with each unsupported combination is
# refused with its own text BEFORE any mesh state is read, any mesh is read or any solve starts (the mesh
# state loader is a trap that raises a different error, so a refusal that came after it would show).
# --------------------------------------------------------------------------- #
class RunPyWiringTests(unittest.TestCase):
    def _run(self, constraints, loads=(), analysis=None, extra="", plastic=False):
        from meshing import mesh_run_state
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            text = setup_run.render_config(
                material="ss304", constraints=constraints, loads=list(loads), project="beamcopy",
                run_name="r1", analysis=analysis) + extra
            beam.write_run_text(project, "r1", text)
            patches = [mock.patch("sys.stdout"),
                       mock.patch.object(mesh_run_state, "load_state",
                                         side_effect=AssertionError("mesh state read: the refusal came too late"))]
            if plastic:
                patches.append(mock.patch.object(run_module.material_loader, "load_material",
                                                 return_value=material(plastic=True)))
            for p in patches:
                p.start()
                self.addCleanup(p.stop)
            return run_module.run(project, "r1", export_vtu=False, quiet=True)

    def refused(self, *args, **kwargs):
        with self.assertRaises(PipelineError) as ctx:
            self._run(*args, **kwargs)
        return str(ctx.exception)

    def test_valued_with_nlgeom_is_refused(self):
        self.assertIn(NLGEOM, self.refused(VALUED, analysis={"nlgeom": True}))

    def test_valued_with_plasticity_is_refused(self):
        self.assertIn(PLASTICITY, self.refused(VALUED, analysis={"plasticity": True}, plastic=True))

    def test_valued_with_gravity_is_refused(self):
        self.assertIn(GRAV, self.refused(VALUED, extra='GRAVITY = {"direction": [0, 0, -1]}\n'))

    def test_valued_with_a_load_is_refused(self):
        self.assertIn(LOAD, self.refused(VALUED, loads=FORCE))

    def test_valued_with_a_symmetry_plane_is_refused(self):
        self.assertIn(SYMMETRY, self.refused(VALUED, extra='SYMMETRY_PLANE = "XY"\n'))

    def test_the_call_site_passes_the_constraints_by_source(self):
        # O3.1: run.py no longer calls refuse_unsupported itself; it hands the constraints to the named
        # pre-solve check list, which passes them on to the same rule (unsupported_problems).
        # G5.2.1.b1: since G5.2.2.a check 11 hands None for gravity and constraints on a buckling run
        # only (the buckling ids refuse both, in buckling words); every other run still hands them.
        # G7.1.2.b (a literal moved on purpose, named in its PLAN): check 11 also hands whether a
        # centrifugal load stands on a static run (centrifugal_static).
        from solving import presolve_checks
        source = " ".join(inspect.getsource(run_module._run_core).split())
        self.assertIn("presolve_checks.require_presolve( constraints=constraints,", source)
        rule = " ".join(inspect.getsource(presolve_checks._evaluate).split())
        self.assertIn("unsupported_problems( analysis, loads, symmetry_plane, "
                      "None if buckling else parsed.gravity, None if buckling else constraints, "
                      "centrifugal_present=centrifugal_static):", rule)

    def test_the_temporary_stop_is_gone_a_valued_run_goes_on_to_the_mesh_stage(self):
        # no refusal for a valid valued run: it reaches the mesh-state check (no mesh was built in this
        # scratch project), where the trap above fires
        with self.assertRaises(AssertionError) as ctx:
            self._run(VALUED)
        self.assertIn("mesh state read", str(ctx.exception))
        self.assertNotIn(dopt.TEMPORARY_STOP_TEXT, str(ctx.exception))

    def test_run_py_no_longer_mentions_the_temporary_stop(self):
        self.assertNotIn("TEMPORARY_STOP_TEXT", inspect.getsource(run_module))


# --------------------------------------------------------------------------- #
# headless setup_config
# --------------------------------------------------------------------------- #
class HeadlessRefusalTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def cfg(self, **extra):
        base = {"material": "ss304", "constraints": VALUED, "loads": []}
        base.update(extra)
        return base

    def text(self, cfg):
        return "\n".join(setup_config.validate_config(self.project, "r1", cfg))

    def test_valued_with_nlgeom_is_refused(self):
        self.assertIn(NLGEOM, self.text(self.cfg(analysis={"nlgeom": True})))

    def test_valued_with_plasticity_is_refused(self):
        self.assertIn(PLASTICITY, self.text(self.cfg(analysis={"plasticity": True})))

    def test_valued_with_gravity_alone_is_refused(self):
        # no "analysis" key: the old gate "options is not None or gravity is not None" passed here too,
        # but a valued run must reach the check even with neither
        self.assertIn(GRAV, self.text(self.cfg(gravity=GRAVITY_DICT)))

    def test_valued_with_a_force_load_and_nothing_else_is_refused(self):
        # round 2's hole: no analysis, no gravity, a force load
        self.assertIn(LOAD, self.text(self.cfg(loads=FORCE)))

    def test_valued_with_a_symmetry_plane_and_nothing_else_is_refused(self):
        self.assertIn(SYMMETRY, self.text(self.cfg(symmetry_plane="XY")))

    def test_the_allowed_twin_is_accepted(self):
        self.assertEqual(setup_config.validate_config(self.project, "r1", self.cfg()), [])

    def test_a_plain_run_with_a_force_load_and_a_symmetry_plane_is_accepted_as_before(self):
        cfg = self.cfg(constraints=[PLAIN], loads=FORCE, symmetry_plane="XY")
        self.assertEqual(setup_config.validate_config(self.project, "r1", cfg), [])

    def test_a_refused_config_writes_no_run(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(PipelineError):
            setup_config.write_run_from_config(self.project, "r2", self.cfg(loads=FORCE))
        self.assertFalse((Path(self._tmp.name) / "projects").exists() and
                         any("r2" in str(p) for p in Path(self._tmp.name).rglob("run_config.py")))

    def test_a_displacement_only_config_has_no_no_load_complaint(self):
        self.assertNotIn("loads is empty", self.text(self.cfg()))

    def test_no_load_no_gravity_no_value_gets_the_new_text(self):
        self.assertIn(NOLOADS, self.text(self.cfg(constraints=[PLAIN])))

    def test_one_rule_for_the_empty_load_check(self):
        source = inspect.getsource(setup_config._check_loads)
        # G7.1.2.a (PLAN_AMENDMENT_A A5): the one predicate also counts the centrifugal load
        self.assertIn("has_any_load(loads, gravity, constraints, centrifugal=centrifugal)", source)
        self.assertNotIn("prescribed_displacement", source)


# --------------------------------------------------------------------------- #
# guided setup_run: a guided run cannot create a value (C5), so the wiring is pinned with spies
# --------------------------------------------------------------------------- #
class GuidedWiringTests(SetupFixture):
    def drive(self, answers):
        project = self.make_project()
        calls = []
        real = setup_run.analysis_options.refuse_unsupported

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return real(*args, **kwargs)
        with mock.patch.object(setup_run.analysis_options, "refuse_unsupported", spy), \
                typed(*answers) as (scripted, _out):
            setup_run.setup_run(project)
        return calls

    @staticmethod
    def constraints_of(call):
        args, kwargs = call
        return kwargs.get("constraints", args[4] if len(args) > 4 else None)

    def test_the_gravity_material_check_passes_the_constraints(self):
        calls = self.drive(new_run_answers(NO_LOAD, GRAVITY_MINUS_Y))
        self.assertTrue(calls)
        for call in calls:
            self.assertEqual(self.constraints_of(call), [{"target": "FIXED_END", "dof": [1, 2, 3]}])

    def test_the_large_deflection_check_passes_the_constraints(self):
        calls = self.drive(new_run_answers(FORCE_Y, GRAVITY_NO, tail=["1", "2", "1", "1"]))
        self.assertTrue(calls)
        for call in calls:
            self.assertEqual(self.constraints_of(call), [{"target": "FIXED_END", "dof": [1, 2, 3]}])

    def test_a_valued_run_reaches_the_check_even_without_gravity(self):
        # the third conditional gate (gravity_material_step returned early when gravity was None)
        calls = self.drive_with_forced_valued()
        self.assertTrue(any(call[0][3] is None for call in calls))     # gravity None, check still made

    def drive_with_forced_valued(self):
        project = self.make_project()
        calls = []
        real = setup_run.analysis_options.refuse_unsupported

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return real(*args, **kwargs)
        with mock.patch.object(setup_run.analysis_options, "refuse_unsupported", spy), \
                mock.patch.object(setup_run.displacement_options, "has_valued_entry", lambda c: True), \
                typed(*new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY)) as (scripted, _out):
            try:
                setup_run.setup_run(project)
            except PipelineError:
                pass
        return calls

    def test_the_gravity_free_unvalued_run_keeps_the_early_skip(self):
        calls = self.drive(new_run_answers(FORCE_Y, GRAVITY_NO, tail=TAIL_NO_GRAVITY))
        self.assertEqual(calls, [])             # no gravity, no value, nlgeom "no": no check, as before

    def test_the_no_load_check_passes_the_constraints_and_uses_the_new_text(self):
        seen = []
        real = setup_run.has_any_load

        def spy(*args, **kwargs):
            seen.append((args, kwargs))
            return real(*args, **kwargs)
        project = self.make_project()
        with mock.patch.object(setup_run, "has_any_load", spy), \
                typed(*new_run_answers(NO_LOAD, GRAVITY_NO)) as (_, _out), \
                self.assertRaises(PipelineError) as raised:
            setup_run.setup_run(project)
        self.assertIn(NOLOADS, str(raised.exception))
        self.assertIn("No loads were set", str(raised.exception))
        args, kwargs = seen[0]
        self.assertEqual(kwargs.get("constraints", args[2] if len(args) > 2 else None),
                         [{"target": "FIXED_END", "dof": [1, 2, 3]}])

    def test_every_refuse_unsupported_call_in_setup_run_passes_the_constraints(self):
        source = inspect.getsource(setup_run)
        pieces = source.split("analysis_options.refuse_unsupported(")[1:]
        self.assertEqual(len(pieces), 4)       # C5 added the symmetry question's own call (was 3)
        for piece in pieces:
            call = piece.split("except PipelineError")[0]
            self.assertIn("constraints", call)


# --------------------------------------------------------------------------- #
# Copy a run: validate_new_analysis and the real menu
# --------------------------------------------------------------------------- #
class ValidateNewAnalysisTests(unittest.TestCase):
    NL = {"nlgeom": True, "max_increments": 100}

    def test_valued_with_nlgeom_is_refused(self):
        self.assertIn(NLGEOM, copy_run.validate_new_analysis([], None, self.NL, None, VALUED))

    def test_valued_with_plasticity_is_refused(self):
        self.assertIn(PLASTICITY, copy_run.validate_new_analysis([], None, {"plasticity": True}, None, VALUED))

    def test_valued_with_gravity_is_refused(self):
        self.assertIn(GRAV, copy_run.validate_new_analysis([], None, None, GRAVITY_DICT, VALUED))

    def test_valued_with_a_load_is_refused(self):
        self.assertIn(LOAD, copy_run.validate_new_analysis(FORCE, None, None, None, VALUED))

    def test_valued_with_a_symmetry_plane_is_refused(self):
        self.assertIn(SYMMETRY, copy_run.validate_new_analysis([], "XY", None, None, VALUED))

    def test_twins_accepted(self):
        self.assertIsNone(copy_run.validate_new_analysis([], None, None, None, VALUED))
        self.assertIsNone(copy_run.validate_new_analysis([], None, self.NL, None, [PLAIN]))
        self.assertIsNone(copy_run.validate_new_analysis([], None, self.NL))

    def test_the_production_caller_passes_the_snapshot_constraints(self):
        source = inspect.getsource(cli._copy_run_menu)
        self.assertIn("snapshot.gravity, snapshot.constraints", source)


class CopyMenuValuedTests(_Library):
    """The real cli.copy_run_menu on a source run that carries a prescribed displacement.
    Edit menu without a validation: 1 force, 2 axis, 3 material, 4 large deflection, 5 done."""
    VALUED_CONFIG = COPY_CONFIG.replace(
        '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n',
        '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
        '    {"target": "LOAD_FACE", "dof": [1], "value": 0.1},\n')

    def make(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.projects = Path(tmp.name) / "projects"
        self.project_dir = self.projects / "proj"
        from core import run_layout
        self.run_layout = run_layout
        root = run_layout.run_root(self.project_dir, "r1")
        root.mkdir(parents=True)
        (self.project_dir / "project_config.py").write_text("PROJECT_NAME='proj'\n")
        self.source = run_layout.config_file(root)
        self.text = text
        self.source.write_text(text, encoding="utf-8")
        beam.install_tags(root)
        for patcher in (mock.patch.object(cli, "PROJECTS_DIR", self.projects),
                        mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def copy(self, *answers):
        with typed(*answers) as (_scripted, out):
            cli.copy_run_menu("proj")
        return out.getvalue()

    def new_text(self):
        return self.run_layout.config_file(
            self.run_layout.run_root(self.project_dir, "my_copy")).read_text(encoding="utf-8")

    def test_large_deflection_cannot_be_turned_on_for_a_valued_run(self):
        # round 2's hole: the Copy menu accepted nlgeom on a valued run
        self.make(self.VALUED_CONFIG % "")
        out = self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertIn(NLGEOM, out)
        self.assertNotIn("nlgeom", self.new_text())
        self.assertEqual(self.new_text(), self.text)          # the value is carried unchanged

    def test_the_allowed_twin_a_plain_run_can_turn_it_on(self):
        self.make(COPY_CONFIG % "")
        self.copy("my_copy", "4", "2", "", "5", "1")
        self.assertIn("nlgeom", self.new_text())


class SourceWiringTests(unittest.TestCase):
    """Every call of refuse_unsupported outside the tests passes the constraints, except the one call
    inside an `if buckling:` branch (G5.2.2.a: a buckling run hands None, None; its own ids refuse
    gravity and a prescribed displacement in buckling words), counted apart (G5.2.1.b1)."""

    @staticmethod
    def _inside_if_buckling(source, at):
        """True when the line holding source[at] sits, at any depth, inside a block opened by a line
        that reads exactly `if buckling:` (walking out through the enclosing, less indented lines)."""
        lines = source[:at].split("\n")
        indent = len(lines[-1]) - len(lines[-1].lstrip())
        for line in reversed(lines[:-1]):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            depth = len(line) - len(line.lstrip())
            if depth < indent:
                if stripped == "if buckling:":
                    return True
                indent = depth
        return False

    def test_every_production_call_passes_constraints(self):
        root = Path(__file__).resolve().parent.parent
        calls = 0
        buckling_calls = []
        for name in ("solving/pygccx_builder.py", "run.py", "tagging/setup_config.py",
                     "tagging/setup_run.py", "tagging/copy_run.py"):
            source = (root / name).read_text(encoding="utf-8")
            pieces = source.split("refuse_unsupported(")
            at = len(pieces[0])
            for piece in pieces[1:]:
                head = piece.split("\n\n")[0].split("except")[0]
                if self._inside_if_buckling(source, at) and "None, None)" in head:
                    buckling_calls.append(name)
                else:
                    calls += 1
                    self.assertIn("constraints", head, f"{name}: {head[:80]!r}")
                at += len("refuse_unsupported(") + len(piece)
        self.assertGreaterEqual(calls, 6)
        self.assertEqual(buckling_calls, ["tagging/setup_config.py"])


class StaticDisplacementBehaviourTests(unittest.TestCase):
    """G5.2.1.b1, B3: a static run with a prescribed displacement is judged by the headless setup check
    and by the pre-solve check list exactly as at 6b693bc (before the buckling branch): with a load it is
    refused with the same id and words, alone it is accepted. Config checks only: nothing is meshed or
    solved (a config check has no tet or hex branch)."""

    REFUSAL = ('A prescribed displacement (constraint "value" on LOAD_FACE) is not supported together '
               'with a load (LOADS is not empty): the equilibrium reading for a run driven by a '
               'displacement has been checked without any applied load, so the run is refused rather '
               'than risk a wrong answer. Remove the loads, or remove the "value".')

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = beam.make_project(Path(tmp.name), previous_run="base")

    def judged(self, analysis, loads):
        cfg = {"material": "ss304", "constraints": VALUED, "loads": loads}
        if analysis is not None:
            cfg["analysis"] = analysis
        setup = setup_config.validate_config(self.project, "r1", cfg)
        from solving import presolve_checks
        failed = presolve_checks.check_presolve(constraints=VALUED, loads=loads, material_name="ss304",
                                                analysis_spec=analysis)
        return setup, [(f.id, f.message) for f in failed]

    def test_a_displacement_with_a_load_is_refused_by_both_with_the_same_id_and_words(self):
        for analysis in (None, {"type": "static"}):
            with self.subTest(analysis=analysis):
                setup, presolve = self.judged(analysis, FORCE)
                self.assertEqual(setup, [self.REFUSAL])
                self.assertEqual(presolve, [("DISPLACEMENT_COMBINATION", self.REFUSAL)])

    def test_a_displacement_alone_is_accepted_by_both(self):
        for analysis in (None, {"type": "static"}):
            with self.subTest(analysis=analysis):
                self.assertEqual(self.judged(analysis, []), ([], []))


if __name__ == "__main__":
    unittest.main()
