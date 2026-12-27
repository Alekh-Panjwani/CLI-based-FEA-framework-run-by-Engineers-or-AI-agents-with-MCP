"""G5.2.2.a: a run configuration can ask for a linear buckling analysis (no solver, no mesher).

What is held here (PLAN.md of the leaf with its amendment A; the configurations and rows of PLAN_CASES.md):
  * the block {"type": "buckling", "modes": N}: the SAME key `modes` as a modal run, required, a whole
    number from 1 to 200 (row U1), and every refusal of the block with its own words and its own pre-solve
    check id (U5 nlgeom, plasticity, strain; U9 frequency_range; max_increments);
  * the configurations B1 and B2 (one force; a pressure beside a force) are written by `fea setup
    --config`, read back and pass `fea presolve-check`; the message of a written buckling run carries
    the sentence that all loads are scaled together (row K1b), at the terminal and in the JSON body, and a
    static or a modal run's message does not;
  * the rules of a buckling run against the rest of its configuration (rows U2 to U4, U6 to U8, U10, and
    U11 accepted): refused at set-up with nothing written, and listed under their own id by
    `fea presolve-check` for a hand-written run_config.py; the case F (four faults, all named);
  * the plasticity-curve rule is ONE helper for both eigen types (the modal text is unchanged);
  * the solver-input builder takes a buckling configuration that is valid under every rule up to its
    first keyword (G5.2.2.c builds the deck: tests/test_buckling_deck_g522c.py), as the static control
    does (C-1 of CRITIC_PLAN.md, inverted by G5.2.2.c);
  * `fea run` on an accepted buckling run goes past its pre-solve checks (G5.2.2.f: it solves the run;
    here, with no mesh, the mesh test refuses it);
  * the mesh sizing reads a buckling run as linear (PROVISIONAL) while the resource check before a solve
    gives it the kind "buckling" (C-2; G5.2.2.c); two doors of a static result refuse a buckling run.

The project fixture is tests/_project_builder.make_project: a STEP file is read for the tags; nothing is
meshed or solved. run.py is started as a process only on a run whose refusal comes before the mesh test.

Run with:
    python -m unittest tests.test_buckling_config_g522a -v
"""

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import analysis_options as ao, pygccx_builder
from tagging import config_patch, copy_run, setup_config, setup_run
from tests import _project_builder as beam
from tests.test_plasticity_solver import StubModel, plain_material
from tools import presolve_check
from core.fs_safety import remove_tree

REPO = Path(__file__).resolve().parent.parent
PROJECT = "beamcopy"

FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
AXIAL = {"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}
B1 = {"material": "ss304", "constraints": [FIXED], "loads": [AXIAL],
      "analysis": {"type": "buckling", "modes": 3}}
B2 = {"material": "ss304", "constraints": [FIXED],
      "loads": [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5},
                {"target": "LOAD_FACE", "type": "force", "vector": [-500, 0, 0]}],
      "analysis": {"type": "buckling", "modes": 1}}
K = {"material": "ss304", "constraints": [FIXED], "loads": [AXIAL]}
M1 = {"material": "ss304", "constraints": [FIXED], "analysis": {"type": "modal", "modes": 10}}
VALUED = {"target": "LOAD_FACE", "dof": [1], "value": -0.1}

MODAL_PLASTIC_TEXT = (
    "Material 'benchmark_plastic' has a plasticity curve. A modal analysis in this version is linear "
    "and elastic, and a material with a plasticity curve is not validated for it, so the run is refused. "
    "Choose a material without a plasticity curve for a modal run.")
"""The words G5.1.2.a shipped for a modal run (byte for byte; the shared helper must keep them)."""


def b1(**changes):
    """B1 with changes; a value None removes the key."""
    config = copy.deepcopy(B1)
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = copy.deepcopy(value)
    return config


def buckling(**keys):
    return {"type": "buckling", "modes": 3, **keys}


def run_config_text(config: dict) -> str:
    """A hand-written run_config.py holding the values of a JSON configuration."""
    lines = [f"MATERIAL = {config.get('material')!r}",
             f"CONSTRAINTS = {config.get('constraints', [])!r}",
             f"LOADS = {config.get('loads', [])!r}"]
    for key, name in (("analysis", "ANALYSIS"), ("symmetry_plane", "SYMMETRY_PLANE"),
                      ("gravity", "GRAVITY"), ("validation", "VALIDATION")):
        if key in config:
            lines.append(f"{name} = {config[key]!r}")
    return "\n".join(lines) + "\n"


def without_density(name):
    data = copy.deepcopy(material_loader.load_material(name))
    data.pop("density", None)
    return data


def listing(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(Path(folder).rglob("*"))}


class _Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.projects = self.tmp / "projects"
        self.project = beam.make_project(self.projects, PROJECT, previous_run="base")

    def write(self, config, run="r1"):
        with redirect_stdout(io.StringIO()):
            return setup_config.write_run_from_config(self.project, run, config,
                                                      physical_defaults=False, notes=[])

    def refused(self, config, run="r1") -> list[str]:
        """The problems of a refused configuration; nothing was written."""
        before = listing(self.project)
        with self.assertRaises(setup_config.ConfigRefused) as caught:
            self.write(config, run)
        self.assertEqual(listing(self.project), before, "a refusal wrote something")
        self.assertFalse(run_layout.run_root(self.project, run).exists())
        self.assertFalse((self.project / f".creating_{run}").exists())
        return caught.exception.problems

    def presolve(self, config, run="hand"):
        """`fea presolve-check` (its check_run) on a hand-written run_config.py of these values."""
        beam.write_run_text(self.project, run, run_config_text(config))
        return presolve_check.check_run(self.project, run)

    def one(self, problems, *words):
        hits = [p for p in problems if all(w in p for w in words)]
        self.assertEqual(len(hits), 1, f"not exactly one problem with {words}: {problems}")
        return hits[0]


# --------------------------------------------------------------------------- the block rules
class BlockRuleTests(unittest.TestCase):
    """analysis_options.analysis_problems on a buckling block: each rule with its own branch."""

    def test_u1_modes_must_be_a_whole_number_from_1_to_the_cap(self):
        self.assertEqual(ao.MODES_LIMIT, 200)
        for value in (0, -3, 2.5, "3", True, 201):
            with self.subTest(value=value):
                found = ao.analysis_problems(buckling(modes=value))
                self.assertEqual([b for b, _ in found], ["buckling_modes_invalid"])
                for words in ("'modes'", "1 to 200", f"{value!r} was given", "buckling factors"):
                    self.assertIn(words, found[0][1])
        for value in (1, 200):
            with self.subTest(value=value):
                self.assertEqual(ao.analysis_problems(buckling(modes=value)), [])
                self.assertEqual(ao.parse_analysis(buckling(modes=value)),
                                 ao.AnalysisOptions(type="buckling", modes=value))

    def test_u1_modes_left_out_is_refused_never_defaulted(self):
        found = ao.analysis_problems({"type": "buckling"})
        self.assertEqual([b for b, _ in found], ["buckling_modes_missing"])
        for words in ("'modes'", "1 to 200", "never defaulted", '"buckling"'):
            self.assertIn(words, found[0][1])

    def test_u5_nlgeom_plasticity_strain_each_with_its_own_message(self):
        messages = []
        for key in ("nlgeom", "plasticity", "strain"):
            with self.subTest(key=key):
                found = ao.analysis_problems(buckling(**{key: True}))
                self.assertEqual([b for b, _ in found], [f"buckling_with_{key}"])
                self.assertIn(f"'{key}'", found[0][1])
                self.assertIn("buckling analysis", found[0][1])
                messages.append(found[0][1])
        self.assertEqual(len(set(messages)), 3)

    def test_u9_a_frequency_range_is_refused(self):
        found = ao.analysis_problems(buckling(frequency_range=[50, 2000]))
        self.assertEqual([b for b, _ in found], ["frequency_range_with_buckling"])
        self.assertIn("'frequency_range'", found[0][1])
        self.assertIn("buckling", found[0][1])

    def test_max_increments_is_refused(self):
        found = ao.analysis_problems(buckling(max_increments=50))
        self.assertEqual([b for b, _ in found], ["max_increments_with_buckling"])
        self.assertIn("'max_increments'", found[0][1])
        self.assertIn("buckling analysis", found[0][1])

    def test_the_type_word_is_exact_and_known(self):
        self.assertIn("buckling", ao.ANALYSIS_TYPES)
        self.assertEqual([b for b, _ in ao.analysis_problems({"type": "Buckling", "modes": 3})],
                         ["type_unknown"])
        self.assertIn('"buckling"', ao.analysis_problems({"type": "bukling"})[0][1])

    def test_b1_parses_and_reads_back_its_settings(self):
        options = ao.parse_analysis(B1["analysis"])
        self.assertEqual(options, ao.AnalysisOptions(type="buckling", modes=3))
        self.assertEqual(ao.read_back_settings(options)[:2], ("buckling", 3))

    def test_modes_without_a_type_names_both_eigen_types(self):
        message = ao.analysis_problems({"modes": 3})[0][1]
        self.assertIn('"type": "modal"', message)
        self.assertIn('"type": "buckling"', message)


class SharedPlasticRuleTests(unittest.TestCase):
    """N-2: one helper for the plasticity-curve rule; the modal words are unchanged."""

    def test_modal_text_is_unchanged_and_the_buckling_text_names_buckling(self):
        modal = ao.modal_problems(constraints=[FIXED], loads=[], symmetry_plane=None,
                                  gravity_present=False, validation=None,
                                  material_name="benchmark_plastic", has_density=True, is_plastic=True)
        self.assertEqual(modal, [("modal_material_plastic", MODAL_PLASTIC_TEXT)])
        found = ao.buckling_problems(constraints=[FIXED], loads=[AXIAL], symmetry_plane=None,
                                     gravity_present=False, validation=None,
                                     material_name="benchmark_plastic", is_plastic=True)
        self.assertEqual([b for b, _ in found], ["buckling_material_plastic"])
        self.assertEqual(found[0][1], MODAL_PLASTIC_TEXT.replace("modal", "buckling"))

    def test_has_any_load_is_not_the_buckling_load_rule(self):
        # gravity and a constraint "value" are counted by has_any_load, never by the buckling rule
        for loads in ([], None, [{"target": "X", "type": "gravity"}]):
            with self.subTest(loads=loads):
                found = ao.buckling_problems(constraints=[FIXED], loads=loads, symmetry_plane=None,
                                             gravity_present=False, validation=None)
                self.assertIn("buckling_without_load", [b for b, _ in found])
        for loads in ([AXIAL], [{"target": "X", "type": "pressure", "magnitude": 1.0}]):
            with self.subTest(loads=loads):
                self.assertEqual(ao.buckling_problems(constraints=[FIXED], loads=loads, symmetry_plane=None,
                                                      gravity_present=False, validation=None), [])


# --------------------------------------------------------------------------- set-up: written
class WrittenTests(_Project):
    def test_k1_b1_and_b2_are_written_read_back_and_pass_presolve(self):
        for name, config, line in (("b1", B1, 'ANALYSIS = {"type": "buckling", "modes": 3}'),
                                   ("b2", B2, 'ANALYSIS = {"type": "buckling", "modes": 1}')):
            with self.subTest(config=name):
                path = self.write(config, name)
                text = path.read_text(encoding="utf-8")
                self.assertIn("\n" + line + "\n", text)
                snapshot = copy_run.read_snapshot_from_text(text)
                self.assertEqual(ao.parse_analysis(snapshot.analysis), ao.parse_analysis(config["analysis"]))
                self.assertEqual(len(snapshot.loads), len(config["loads"]))
                checked = presolve_check.check_run(self.project, name)
                self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))
                self.assertEqual(ao.run_analysis_type(path.parent), "buckling")

    def test_k1b_the_message_says_all_loads_are_scaled_together(self):
        sentence = ("All loads of a buckling run are scaled together: each buckling factor multiplies "
                    "every force and pressure of the run.")
        self.assertEqual(ao.BUCKLING_LOADS_SCALED, sentence)
        for name, config, present in (("b1", B1, True), ("b2", B2, True), ("r1", K, False), ("m1", M1, False)):
            with self.subTest(config=name):
                source = self.tmp / f"{name}.json"
                source.write_text(json.dumps(config), encoding="utf-8")
                # the JSON door (`fea setup ... --config FILE --json`, the MCP tool setup_run's command)
                with redirect_stdout(io.StringIO()):
                    body = setup_run.config_json_body([str(self.project), name, "--config", str(source),
                                                       "--no-physical-defaults", "--json"])
                self.assertEqual(body["status"], "written", body)
                self.assertTrue(body["message"].startswith(f"Written: {body['run_config']}"))
                self.assertEqual(sentence in body["message"], present, body["message"])
                # the terminal door prints the same lines
                remove_tree(run_layout.run_root(self.project, name), allowed_root=self.project)
                out = io.StringIO()
                with redirect_stdout(out):
                    code = setup_run.main([str(self.project), name, "--config", str(source)])
                self.assertEqual(code, 0)
                self.assertEqual(sentence in out.getvalue(), present, out.getvalue())
                self.assertIn(f"  Written: {body['run_config']}", out.getvalue())

    def test_u11_a_material_without_density_is_accepted(self):
        bare = without_density("ss304")
        with mock.patch.object(material_loader, "load_material", return_value=bare):
            path = self.write(B1, "u11")
            checked = presolve_check.check_run(self.project, "u11")
        self.assertEqual(checked["failed_checks"], [])
        self.assertIn('ANALYSIS = {"type": "buckling", "modes": 3}', path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- set-up and presolve: refused
# row -> (the configuration, the pre-solve id, words the set-up problem holds, words no problem may hold)
STATIC_WORDS = ("Remove the loads", "switch plasticity on", "an unconstrained part is singular",
                "gravity or a constraint with a \"value\" is required", "this run is not modal")
ROWS = {
    "U1 modes 0": (b1(analysis=buckling(modes=0)), "ANALYSIS_BUCKLING_MODES_INVALID",
                   ("'modes'", "1 to 200", "0 was given"), ()),
    "U1 modes -3": (b1(analysis=buckling(modes=-3)), "ANALYSIS_BUCKLING_MODES_INVALID",
                    ("'modes'", "1 to 200", "-3 was given"), ()),
    "U1 modes 2.5": (b1(analysis=buckling(modes=2.5)), "ANALYSIS_BUCKLING_MODES_INVALID",
                     ("'modes'", "1 to 200", "2.5 was given"), ()),
    "U1 modes text": (b1(analysis=buckling(modes="3")), "ANALYSIS_BUCKLING_MODES_INVALID",
                      ("'modes'", "1 to 200", "'3' was given"), ()),
    "U1 modes true": (b1(analysis=buckling(modes=True)), "ANALYSIS_BUCKLING_MODES_INVALID",
                      ("'modes'", "1 to 200", "True was given"), ()),
    "U1 modes 201": (b1(analysis=buckling(modes=201)), "ANALYSIS_BUCKLING_MODES_INVALID",
                     ("'modes'", "1 to 200", "201 was given"), ()),
    "U1 modes left out": (b1(analysis={"type": "buckling"}), "ANALYSIS_BUCKLING_MODES_MISSING",
                          ("'modes'", "1 to 200", "never defaulted"), ()),
    "U2 empty loads": (b1(loads=[]), "BUCKLING_WITHOUT_LOAD",
                       ("needs at least one load, a force or a pressure",), STATIC_WORDS),
    "U3a value, no load": (b1(loads=[], constraints=[FIXED, VALUED]), "BUCKLING_WITH_PRESCRIBED_DISPLACEMENT",
                           ("a buckling step scales loads, not displacements", "'LOAD_FACE'"), STATIC_WORDS),
    "U3b value beside a force": (b1(constraints=[FIXED, VALUED]), "BUCKLING_WITH_PRESCRIBED_DISPLACEMENT",
                                 ("a buckling step scales loads, not displacements", "'LOAD_FACE'"), STATIC_WORDS),
    "U4 gravity": (b1(gravity={"direction": [0, -1, 0], "g": 9810}), "BUCKLING_WITH_GRAVITY",
                   ("GRAVITY", "not validated for buckling in this version"), STATIC_WORDS),
    "U5 nlgeom": (b1(analysis=buckling(nlgeom=True)), "ANALYSIS_BUCKLING_WITH_NLGEOM",
                  ("'nlgeom'", "buckling analysis"), ()),
    "U5 plasticity": (b1(analysis=buckling(plasticity=True)), "ANALYSIS_BUCKLING_WITH_PLASTICITY",
                      ("'plasticity'", "buckling analysis"), ("switch plasticity on",)),
    "U5 strain": (b1(analysis=buckling(strain=True)), "ANALYSIS_BUCKLING_WITH_STRAIN",
                  ("'strain'", "buckling analysis"), ()),
    "U6 plastic material": (b1(material="benchmark_plastic"), "BUCKLING_MATERIAL_PLASTIC",
                            ("'benchmark_plastic'", "plasticity curve", "buckling analysis"),
                            ("switch plasticity on", '"plasticity": true', '"plasticity": True')),
    "U7 plane": (b1(symmetry_plane="XZ"), "BUCKLING_WITH_SYMMETRY_PLANE",
                 ("'XZ'", "buckling modes that are not symmetric", "would be lost"), ()),
    "U8 free part": (b1(constraints=[]), "BUCKLING_WITHOUT_SUPPORT",
                     ("free part (no support)", "refused"), STATIC_WORDS),
    "U9 range": (b1(analysis=buckling(frequency_range=[50, 2000])), "ANALYSIS_FREQUENCY_RANGE_WITH_BUCKLING",
                 ("'frequency_range'", "buckling"), ()),
    "U10 static case": (b1(validation={"case": "cantilever_end_load"}), "BUCKLING_WITH_VALIDATION",
                        ("'cantilever_end_load'", "buckling"), ()),
    "U10 modal case": (b1(validation={"case": "modal_cantilever"}), "BUCKLING_WITH_VALIDATION",
                       ("'modal_cantilever'", "buckling"), ("this run is not modal",)),
    "A max_increments": (b1(analysis=buckling(max_increments=50)), "ANALYSIS_MAX_INCREMENTS_WITH_BUCKLING",
                         ("'max_increments'", "buckling analysis"), ()),
}


class RefusedTests(_Project):
    def check_row(self, config, check_id, words, never):
        problems = self.refused(config)
        problem = self.one(problems, *words)
        for text in never:
            self.assertFalse(any(text in p for p in problems), f"{text!r} in {problems}")
        checked = self.presolve(config)
        self.assertEqual(checked["status"], "PRESOLVE_CHECKS_FAILED")
        by_id = {c["id"]: c["message"] for c in checked["failed_checks"]}
        self.assertIn(check_id, by_id, checked["failed_checks"])
        self.assertTrue(problem.endswith(by_id[check_id]), (problem, by_id[check_id]))
        for text in never:
            self.assertFalse(any(text in m for m in by_id.values()), f"{text!r} in {by_id}")
        return problems

    def test_each_row_is_refused_at_setup_and_listed_by_presolve_check_with_its_id(self):
        for row, (config, check_id, words, never) in ROWS.items():
            with self.subTest(row=row):
                self.check_row(config, check_id, words, never)
                # the hand-written run of this row makes room for the next row's
                remove_tree(run_layout.run_root(self.project, "hand"), allowed_root=self.project)

    def test_u2_loads_left_out(self):
        problems = self.refused(b1(loads=None))
        self.one(problems, "Missing required field(s): loads")
        self.one(problems, "needs at least one load, a force or a pressure")

    def test_u10_the_problem_stands_whatever_the_block_lacks(self):
        for validation in ({"case": "cantilever_end_load"}, {"case": "modal_cantilever"}, {"case": "nafems_le10"}):
            with self.subTest(validation=validation):
                found = ao.buckling_problems(constraints=[FIXED], loads=[AXIAL], symmetry_plane=None,
                                             gravity_present=False, validation=validation)
                self.assertEqual([b for b, _ in found], ["buckling_with_validation"])
                self.assertIn(repr(validation["case"]), found[0][1])

    def test_rows_have_distinct_ids_and_messages(self):
        by_id = {}
        for row, (config, check_id, words, never) in ROWS.items():
            by_id.setdefault(check_id, row)
        self.assertEqual(len(by_id), 14)

    def test_f_four_faults_all_named_nothing_written(self):
        config = b1(analysis={"type": "buckling", "modes": 0, "frequency_range": [50, 2000], "strain": True},
                    symmetry_plane="XZ")
        setup = self.refused(config, "f1")
        checked = self.presolve(config, "f1hand")
        listed = [c["message"] for c in checked["failed_checks"]]
        for problems in (setup, listed):
            with self.subTest(door="setup" if problems is setup else "presolve"):
                self.assertGreaterEqual(len(problems), 4, problems)
                self.one(problems, "'modes'", "1 to 200")
                self.one(problems, "'frequency_range'", "buckling")
                self.one(problems, "'strain'", "buckling")
                self.one(problems, "'XZ'", "buckling modes that are not symmetric")
                self.assertFalse(any("unrecognised key" in p for p in problems), problems)
                self.assertFalse(any("not a known analysis type" in p for p in problems), problems)


# --------------------------------------------------------------------------- builder, run, sizing, doors
class BuilderRefusalTests(unittest.TestCase):
    """C-1, inverted by G5.2.2.c: a buckling configuration VALID under every rule, handed straight to the
    solver-input builder, reaches the first keyword (the StubModel raises AssertionError on it), never
    "no solver input"; the same call with a static configuration reaches the first keyword (the control)."""

    def build(self, analysis):
        return pygccx_builder.build_model(
            StubModel(), plain_material(), [FIXED], [AXIAL],
            face_centroids={"LOAD_FACE": [400.0, 10.0, 10.0]}, analysis=analysis)

    def test_a_valid_buckling_configuration_reaches_the_first_keyword(self):
        options = ao.parse_analysis({"type": "buckling", "modes": 3})
        self.assertEqual(ao.buckling_problems(constraints=[FIXED], loads=[AXIAL], symmetry_plane=None,
                                              gravity_present=False, validation=None, is_plastic=False), [])
        with self.assertRaises(AssertionError) as ctx:
            self.build(options)
        text = str(ctx.exception)
        self.assertNotIsInstance(ctx.exception, PipelineError)
        self.assertIn("the guard should have raised before this", text)
        self.assertNotIn("no solver input", text)

    def test_the_static_control_reaches_the_first_keyword(self):
        with self.assertRaises(AssertionError) as ctx:
            self.build(ao.parse_analysis(None))
        self.assertIn("the guard should have raised before this", str(ctx.exception))


class RunStopsTests(_Project):
    """Replaced by G5.2.2.f (PLAN_AMENDMENT_A A3): `fea run` no longer stops an accepted buckling run
    after its pre-solve checks; it goes on to the shared start (here: the mesh test, which refuses a run
    with no mesh) as a buckling run, and the stop line of G5.2.2.a is never printed. The solve itself:
    tests/test_buckling_run_g522f.py (stand-in solver)."""

    def test_r1_fea_run_on_b1_goes_past_its_presolve_checks_to_the_mesh_test(self):
        path = self.write(B1)
        run_dir = path.parent
        done = subprocess.run([sys.executable, "run.py", str(self.project), "r1"], cwd=REPO,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("No mesh has been built for beamcopy/r1.", done.stderr)
        self.assertNotIn("Solving a buckling run is not built yet", done.stderr)
        self.assertNotIn("Check id:", done.stderr)
        self.assertNotIn("UNEXPECTED ERROR", done.stderr)
        summary = (run_dir / "run_summary.txt").read_text(encoding="utf-8")
        self.assertIn("Analysis type : Linear buckling", summary)
        self.assertIn("EQUILIBRIUM\n" + "-" * 70 + "\nnot applicable: buckling run", summary)
        self.assertIn("VALIDATION\n" + "-" * 70 + "\nnot applicable: buckling run", summary)
        self.assertNotIn("linear static", summary)
        self.assertNotIn("modal", summary)
        solver_files = [p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta", ".msh")]
        self.assertEqual(solver_files, [])


class SizingTests(unittest.TestCase):
    """C-2: the resource check before a solve gives a buckling run the kind "buckling" (G5.2.2.c); since
    G5.2.2.e (CRITIC_PLAN C-4) the mesh sizing does too (its node target equals the linear one,
    PROVISIONAL): the literal "linear" of this test moved to "buckling"."""

    def test_run_kind_of_a_buckling_run_is_buckling(self):
        from meshing import mesh_sizing
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            config = run_layout.config_file(run_layout.runs_dir(project) / "b1")
            config.parent.mkdir(parents=True)
            config.write_text(run_config_text(B1), encoding="utf-8")
            self.assertEqual(mesh_sizing.run_kind(project, "b1"), "buckling")

    def test_analysis_kind_gives_buckling(self):
        self.assertEqual(policy.analysis_kind(ao.parse_analysis({"type": "buckling", "modes": 3})),
                         "buckling")


class DoorTests(_Project):
    """B-f: two doors that refuse every type word but static refuse a buckling run unchanged."""

    def test_the_static_result_guard_and_the_analysis_patch_refuse_a_buckling_run(self):
        path = self.write(B1, "b1")
        source = path.read_bytes()
        with self.assertRaises(ao.NotStaticRun) as ctx:
            ao.refuse_unless_static(path.parent, "the report", "beamcopy/b1")
        self.assertIn("'buckling'", str(ctx.exception))
        result = config_patch.patch_analysis(source.decode("utf-8"), {"nlgeom": True, "max_increments": 100})
        self.assertEqual((result.ok, result.new_text), (False, None))
        self.assertIn("'buckling'", result.reason)
        self.assertEqual(path.read_bytes(), source)


if __name__ == "__main__":
    unittest.main()
