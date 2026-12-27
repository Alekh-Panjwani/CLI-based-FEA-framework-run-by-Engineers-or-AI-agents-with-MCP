"""G5.1.2.a: a run configuration can ask for a modal analysis (no solver, no mesher).

What is held here (PLAN.md of the leaf with its amendment A; the cases of PLAN_CASES.md):
  * the keys of the ANALYSIS block: "type" ("static", the default, or "modal"), "modes" (required for
    modal, a whole number from 1 to 200) and "frequency_range" ([low, high] in Hz, optional); every
    refusal of the block with its own words and its own pre-solve check id (rows U1 to U3, and the keys
    of another analysis type, A1);
  * the configurations M1 and M2 are written by `fea setup --config` (no "loads" key) and read back;
    K with {"type": "static"} (U0) and the four other blocks the writer leaves out are byte-identical to
    the file of a configuration without an analysis key; the read-back refuses a static text for M1 (A2);
  * the rules of a modal run against the rest of its configuration (rows U4 to U10): refused at set-up
    with nothing written, and listed under their own id by `fea presolve-check` for a hand-written
    run_config.py; the case F (three faults, all named);
  * `fea run` on an accepted modal run without a mesh: since G5.1.2.e it takes the modal path to the
    shared mesh test, which refuses it (exit 1) before any solver work (the stop line of G5.1.2.a is
    taken out);
  * no door rebuilds a modal ANALYSIS (A3): config_patch.patch_analysis, `fea copy-run` and `fea edit-run`
    with --nlgeom, the menu action "Large deflection?" of Copy a run; in each the file is byte-identical
    afterwards. Since G5.1.3.c the guided "Edit this run's values" edits a modal run (its questions are
    held in tests/test_edit_modal_g513c.py); here Enter at each of them keeps the file byte-identical.

The project fixture is tests/_project_builder.make_project: a STEP file is read for the tags; nothing
is meshed or solved. run.py is started as a process only on a run whose refusal comes before the mesh
test.

Run with:
    python -m unittest tests.test_modal_config_g512a -v
"""

import copy
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import analysis_options as ao
from tagging import config_patch, copy_run, setup_config, setup_run
from tests import _project_builder as beam
from tests._scripted import typed
from tools import presolve_check
from core.fs_safety import remove_tree

REPO = Path(__file__).resolve().parent.parent
PROJECT = "beamcopy"

FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
K = {"material": "ss304", "constraints": [FIXED], "loads": [FORCE]}
M1 = {"material": "ss304", "constraints": [FIXED], "analysis": {"type": "modal", "modes": 10}}
M2 = {"material": "ss304", "constraints": [FIXED],
      "analysis": {"type": "modal", "modes": 10, "frequency_range": [50, 2000]}}
INF, NAN = float("inf"), float("nan")


def m1(**changes):
    """M1 with changes; a value None removes the key."""
    config = copy.deepcopy(M1)
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = copy.deepcopy(value)
    return config


def modal(**keys):
    return {"type": "modal", "modes": 10, **keys}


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
        self.projects = Path(tmp.name) / "projects"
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

    def failed_ids(self, config, run="hand"):
        return [c["id"] for c in self.presolve(config, run)["failed_checks"]]

    def one(self, problems, *words):
        hits = [p for p in problems if all(w in p for w in words)]
        self.assertEqual(len(hits), 1, f"not exactly one problem with {words}: {problems}")
        return hits[0]


# --------------------------------------------------------------------------- the rule functions
class BlockRuleTests(unittest.TestCase):
    """analysis_options.analysis_problems: the block's own rules, each with its branch."""

    def branches(self, spec):
        return [b for b, _ in ao.analysis_problems(spec)]

    def test_u1_an_unknown_type_names_the_value_and_the_two_words(self):
        # G5.2.2.a: "buckling" is a known type now; "Buckling" stands for an unknown word (exact lower case)
        for value in ("Buckling", "modl", 5, "Modal", None):
            with self.subTest(value=value):
                found = ao.analysis_problems({"type": value, "modes": 10})
                self.assertEqual([b for b, _ in found], ["type_unknown"])
                message = found[0][1]
                self.assertIn(repr(value), message)
                self.assertIn('"static"', message)
                self.assertIn('"modal"', message)

    def test_u2_modes_must_be_a_whole_number_from_1_to_the_cap(self):
        self.assertEqual(ao.MODES_LIMIT, 200)
        for value in (0, -3, 2.5, 10.0, "10", True, 201):
            with self.subTest(value=value):
                found = ao.analysis_problems(modal(modes=value))
                self.assertEqual([b for b, _ in found], ["modes_invalid"])
                self.assertIn("'modes'", found[0][1])
                self.assertIn("1 to 200", found[0][1])
        for value in (1, 200):
            with self.subTest(value=value):
                self.assertEqual(ao.analysis_problems(modal(modes=value)), [])
                self.assertEqual(ao.parse_analysis(modal(modes=value)).modes, value)

    def test_u3_the_range_is_two_finite_numbers_low_below_high_in_hz(self):
        for value in ([2000, 50], [100, 100], [-1, 100], [50], [50, 2000, 3000], "50-2000",
                      [50, "2000"], [True, 2000], [INF, 2000], [50, INF], [NAN, 2000], None):
            with self.subTest(value=value):
                found = ao.analysis_problems(modal(frequency_range=value))
                self.assertEqual([b for b, _ in found], ["frequency_range_invalid"])
                for words in ("'frequency_range'", "0 <= low < high", "Hz"):
                    self.assertIn(words, found[0][1])
        self.assertEqual(ao.analysis_problems(modal(frequency_range=[0, 2000])), [])
        self.assertEqual(ao.parse_analysis(modal(frequency_range=[0, 2000])).frequency_range, (0.0, 2000.0))

    def test_a1_keys_of_another_analysis_type_are_refused_never_ignored(self):
        for spec, branch, key in (({"modes": 10}, "modes_without_modal", "'modes'"),
                                  ({"type": "static", "modes": 10}, "modes_without_modal", "'modes'"),
                                  ({"frequency_range": [50, 2000]}, "frequency_range_without_modal",
                                   "'frequency_range'"),
                                  (modal(max_increments=50), "max_increments_with_modal",
                                   "'max_increments'")):
            with self.subTest(spec=spec):
                found = ao.analysis_problems(spec)
                self.assertEqual([b for b, _ in found], [branch])
                self.assertIn(key, found[0][1])
        self.assertIn('"type": "modal"', ao.analysis_problems({"modes": 10})[0][1])

    def test_a1_modal_without_modes_names_modes(self):
        found = ao.analysis_problems({"type": "modal"})
        self.assertEqual([b for b, _ in found], ["modes_missing"])
        self.assertIn("'modes'", found[0][1])

    def test_u7_nlgeom_plasticity_strain_each_with_its_own_message(self):
        messages = []
        for key in ("nlgeom", "plasticity", "strain"):
            with self.subTest(key=key):
                found = ao.analysis_problems(modal(**{key: True}))
                self.assertEqual([b for b, _ in found], [f"modal_with_{key}"])
                self.assertIn(f"'{key}'", found[0][1])
                self.assertIn("modal analysis", found[0][1])
                messages.append(found[0][1])
        self.assertEqual(len(set(messages)), 3)

    def test_a_static_block_without_the_new_keys_is_read_as_before(self):
        self.assertEqual(ao.parse_analysis(None), ao.AnalysisOptions())
        self.assertEqual(ao.parse_analysis({"type": "static"}), ao.AnalysisOptions())
        self.assertEqual(ao.parse_analysis({"nlgeom": True}),
                         ao.AnalysisOptions(nlgeom=True, max_increments=100))
        self.assertEqual(self.branches({"nlgeom": "y", "max_increments": 0}), ["nlgeom_not_bool"])
        self.assertEqual(self.branches({"bogus": 1, "modes": 0}), ["unknown_key"])

    def test_m1_and_m2_parse(self):
        self.assertEqual(ao.parse_analysis(M1["analysis"]),
                         ao.AnalysisOptions(type="modal", modes=10))
        self.assertEqual(ao.parse_analysis(M2["analysis"]).frequency_range, (50.0, 2000.0))


# --------------------------------------------------------------------------- set-up: written
class WrittenTests(_Project):
    def test_k1_m1_and_m2_are_written_without_a_loads_key_and_read_back(self):
        for name, config, line in (
                ("m1", M1, 'ANALYSIS = {"type": "modal", "modes": 10}'),
                ("m2", M2, 'ANALYSIS = {"type": "modal", "modes": 10, "frequency_range": [50, 2000]}')):
            with self.subTest(config=name):
                path = self.write(config, name)
                text = path.read_text(encoding="utf-8")
                self.assertIn("\n" + line + "\n", text)
                self.assertIn("LOADS = [\n]", text)
                snapshot = copy_run.read_snapshot_from_text(text)
                self.assertEqual(ao.parse_analysis(snapshot.analysis), ao.parse_analysis(config["analysis"]))
                checked = presolve_check.check_run(self.project, name)
                self.assertEqual((checked["status"], checked["failed_checks"]), ("PRESOLVE_CHECKS_PASSED", []))

    def test_u6_an_empty_load_list_is_accepted(self):
        path = self.write(m1(loads=[]))
        self.assertIn("LOADS = [\n]", path.read_text(encoding="utf-8"))

    def test_a2_u0_and_the_blocks_the_writer_leaves_out_are_byte_identical(self):
        def text(run):
            body = run_layout.config_file(run_layout.run_root(self.project, run)).read_text(encoding="utf-8")
            return body.replace(f"{PROJECT} - {run}\n", f"{PROJECT} - RUN\n", 1)
        self.write(K, "plain")
        blocks = {"empty": {}, "nlgeom_false": {"nlgeom": False}, "strain_false": {"strain": False},
                  "increments": {"max_increments": 50}, "static": {"type": "static"}}
        for run, block in blocks.items():
            with self.subTest(analysis=block):
                self.write({**K, "analysis": block}, run)
                self.assertEqual(text(run), text("plain"))
        self.assertNotIn("ANALYSIS", text("plain"))

    def test_a2_a_static_text_for_m1_does_not_read_back(self):
        static_text = setup_config.render_from_config(self.project, "r1", m1(analysis=None))
        before = listing(self.project)
        with mock.patch.object(setup_config, "render_from_config", return_value=static_text):
            with self.assertRaises(PipelineError) as caught:
                self.write(M1)
        self.assertTrue(str(caught.exception).startswith("Internal check failed"), str(caught.exception))
        self.assertEqual(listing(self.project), before)
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


# --------------------------------------------------------------------------- set-up and presolve: refused
# row -> (the configuration, the pre-solve id, words the set-up problem holds, words it must not hold)
ROWS = {
    "U1 Buckling": (m1(analysis={"type": "Buckling", "modes": 10}), "ANALYSIS_TYPE_UNKNOWN",
                    ("'Buckling'", '"static"', '"modal"'), ()),
    "U1 5": (m1(analysis={"type": 5, "modes": 10}), "ANALYSIS_TYPE_UNKNOWN", ("5", '"static"', '"modal"'), ()),
    "U2 modes 0": (m1(analysis=modal(modes=0)), "ANALYSIS_MODES_INVALID", ("'modes'", "1 to 200"), ()),
    "U2 modes 201": (m1(analysis=modal(modes=201)), "ANALYSIS_MODES_INVALID", ("'modes'", "1 to 200"), ()),
    "U2 modes true": (m1(analysis=modal(modes=True)), "ANALYSIS_MODES_INVALID", ("'modes'", "1 to 200"), ()),
    "U3 reversed": (m1(analysis=modal(frequency_range=[2000, 50])), "ANALYSIS_FREQUENCY_RANGE_INVALID",
                    ("'frequency_range'", "0 <= low < high", "Hz"), ()),
    "U3 text": (m1(analysis=modal(frequency_range="50-2000")), "ANALYSIS_FREQUENCY_RANGE_INVALID",
                ("'frequency_range'", "0 <= low < high", "Hz"), ()),
    "A1 modes without modal": (dict(K, analysis={"modes": 10}), "ANALYSIS_MODES_WITHOUT_MODAL",
                               ("'modes'", '"type": "modal"'), ()),
    "A1 range without modal": (dict(K, analysis={"type": "static", "frequency_range": [50, 2000]}),
                               "ANALYSIS_FREQUENCY_RANGE_WITHOUT_MODAL", ("'frequency_range'", '"type": "modal"'), ()),
    "A1 max_increments with modal": (m1(analysis=modal(max_increments=50)), "ANALYSIS_MAX_INCREMENTS_WITH_MODAL",
                                     ("'max_increments'", "modal analysis"), ()),
    "A1 modal without modes": (m1(analysis={"type": "modal"}), "ANALYSIS_MODES_MISSING", ("'modes'",), ()),
    "U5 plastic material": (m1(material="benchmark_plastic"), "MODAL_MATERIAL_PLASTIC",
                            ("'benchmark_plastic'", "plasticity curve", "modal analysis"),
                            ("switch plasticity on", '"plasticity": true', '"plasticity": True')),
    "U6 load": (m1(loads=[FORCE]), "MODAL_WITH_LOADS", ("frequency step", "ignores loads", "'LOAD_FACE'"), ()),
    "U6 gravity": (m1(gravity={"direction": [0, -1, 0], "g": 9810}), "MODAL_WITH_GRAVITY",
                   ("frequency step", "ignores GRAVITY"), ()),
    "U6 value": (m1(constraints=[{"target": "FIXED_END", "dof": [1, 2, 3], "value": 0.5}]),
                 "MODAL_WITH_PRESCRIBED_DISPLACEMENT", ("frequency step", "prescribed displacement", "'FIXED_END'"), ()),
    "U7 nlgeom": (m1(analysis=modal(nlgeom=True)), "ANALYSIS_MODAL_WITH_NLGEOM", ("'nlgeom'", "modal analysis"), ()),
    "U7 plasticity": (m1(analysis=modal(plasticity=True)), "ANALYSIS_MODAL_WITH_PLASTICITY",
                      ("'plasticity'", "modal analysis"), ("switch plasticity on",)),
    "U7 strain": (m1(analysis=modal(strain=True)), "ANALYSIS_MODAL_WITH_STRAIN", ("'strain'", "modal analysis"), ()),
    "U8 plane": (m1(symmetry_plane="XZ"), "MODAL_WITH_SYMMETRY_PLANE", ("'XZ'", "modal analysis"), ()),
    "U9 free part": (m1(constraints=[]), "MODAL_WITHOUT_SUPPORT", ("rigid-body modes are not validated",),
                     ("an unconstrained part is singular",)),
    "U10 validation": (m1(validation={"case": "cantilever_end_load"}), "MODAL_WITH_VALIDATION",
                       ("'cantilever_end_load'", "modal analysis"), ()),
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
        return problems

    def test_each_row_is_refused_at_setup_and_listed_by_presolve_check_with_its_id(self):
        for row, (config, check_id, words, never) in ROWS.items():
            with self.subTest(row=row):
                self.check_row(config, check_id, words, never)
                # the hand-written run of this row makes room for the next row's
                remove_tree(run_layout.run_root(self.project, "hand"), allowed_root=self.project)

    def test_u4_a_material_without_density(self):
        bare = without_density("ss304")
        with mock.patch.object(material_loader, "load_material", return_value=bare):
            problems = self.check_row(M1, "MODAL_MATERIAL_NO_DENSITY",
                                      ("'ss304'", "has no density", "modal analysis needs one"), ())
        self.assertFalse(any("gravity runs only" in p for p in problems), problems)

    def test_rows_have_distinct_messages_and_ids(self):
        ids = {}
        for row, (config, check_id, words, never) in ROWS.items():
            ids.setdefault(row.split()[0], set()).add(check_id)
        everyone = [i for group, found in ids.items() for i in found if group not in ("A1",)]
        self.assertEqual(len(everyone), len(set(everyone)))

    def test_f_three_faults_all_named_nothing_written(self):
        config = dict(K, symmetry_plane="XZ", analysis={"type": "modal", "modes": 0})
        problems = self.refused(config, "f1")
        self.assertGreaterEqual(len(problems), 3, problems)
        self.one(problems, "'modes'", "1 to 200")
        self.one(problems, "'LOAD_FACE'", "frequency step", "ignores")
        self.one(problems, "'XZ'", "modal analysis")
        self.assertFalse(any("unrecognised key" in p for p in problems), problems)


# --------------------------------------------------------------------------- fea run stops
class RunStopsTests(_Project):
    def test_r1_fea_run_on_m1_takes_the_modal_path_to_the_mesh_test(self):
        # G5.1.2.e took out the stop line of G5.1.2.a (run.MODAL_RUN_NOT_BUILT): an accepted modal run
        # now passes its pre-solve checks and reaches the shared mesh test, which refuses this run
        # (it has no mesh) before any solver work. Never solved as a static run.
        path = self.write(M1)
        run_dir = path.parent
        done = subprocess.run([sys.executable, "run.py", str(self.project), "r1"], cwd=REPO,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertFalse(hasattr(run_module, "MODAL_RUN_NOT_BUILT"))
        self.assertIn(f"No mesh has been built for {PROJECT}/r1", done.stderr)
        self.assertNotIn("Check id:", done.stderr)
        self.assertNotIn("UNEXPECTED ERROR", done.stderr)
        summary = run_dir / "run_summary.txt"
        self.assertIn("Analysis type : modal (frequency step), 10 modes asked", summary.read_text(encoding="utf-8"))
        self.assertNotIn("linear static", summary.read_text(encoding="utf-8"))
        solver_files = [p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta")]
        self.assertEqual(solver_files, [])


# --------------------------------------------------------------------------- no door rebuilds a modal block
class PatchDoorTests(_Project):
    def setUp(self):
        super().setUp()
        self.config_path = self.write(M1, "m1")
        self.source = self.config_path.read_bytes()

    def assertUntouched(self):
        self.assertEqual(self.config_path.read_bytes(), self.source)

    def test_patch_analysis_refuses_on_a_modal_run(self):
        text = self.source.decode("utf-8")
        for wanted in (None, {"nlgeom": True, "max_increments": 100}, {"strain": True}):
            with self.subTest(wanted=wanted):
                result = config_patch.patch_analysis(text, wanted)
                self.assertEqual((result.ok, result.new_text), (False, None))
                self.assertEqual(result.reason, config_patch.MODAL_EDIT_REFUSAL)
        self.assertIsNone(config_patch.analysis_type_refusal({"type": "static", "nlgeom": True}))
        self.assertIsNone(config_patch.analysis_type_refusal(None))
        self.assertIn("'buckling'", config_patch.analysis_type_refusal({"type": "buckling"}))

    def test_a_terminal_copy_run_and_edit_run_with_nlgeom(self):
        for argv in (["copy-run", PROJECT, "m1", "new1", "--nlgeom", "off"],
                     ["copy-run", PROJECT, "m1", "new1", "--nlgeom", "on"],
                     ["edit-run", PROJECT, "m1", "--nlgeom", "off"],
                     ["edit-run", PROJECT, "m1", "--nlgeom", "on"]):
            with self.subTest(argv=argv):
                before = listing(self.project)
                out = io.StringIO()
                with mock.patch.object(cli, "PROJECTS_DIR", self.projects), redirect_stdout(out):
                    code = cli.main(argv)
                self.assertEqual(code, 1, out.getvalue())
                self.assertIn(config_patch.MODAL_EDIT_REFUSAL, out.getvalue())
                self.assertNotIn("Traceback", out.getvalue())
                self.assertEqual(listing(self.project), before)
                self.assertUntouched()

    def test_b_menu_large_deflection_of_copy_a_run(self):
        # name, then the edit list (1 force, 2 axis, 3 material, 4 nlgeom, 5 done), then create
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli, "mesh_menu_run", lambda *a, **k: None), \
                mock.patch.object(cli, "choose_run_from", lambda project, runs: "m1"):
            with typed("new1", "4", "5", "1") as (scripted, menu_out):
                cli.copy_run_menu(PROJECT)
            self.assertEqual(scripted.remaining, [])
        printed = menu_out.getvalue()
        self.assertIn(config_patch.MODAL_EDIT_REFUSAL, printed)
        self.assertNotIn("Large deflection?", printed)
        # no change line (the summary line "Large deflection: off" of copy_run.summarize is G5.1.2.d2's)
        self.assertNotIn(" -> ", printed)
        self.assertIn("No setting changes.", printed)
        self.assertUntouched()
        copied = run_layout.config_file(run_layout.run_root(self.project, "new1")).read_bytes()
        block = self.source[self.source.index(b"ANALYSIS = "):]
        self.assertIn(block, copied)      # the modal block and all after it, byte for byte

    def test_c_guided_edit_this_runs_values(self):
        # G5.1.3.c (clause (7), the moved pin): the guided edit of a modal run no longer refuses; it
        # asks the support roles, the material, the modes and the range, each with the run's answer
        # as the default, and Enter at every question (2 = yes at "Overwrite it?") writes nothing new.
        out = io.StringIO()
        typed_prompts = []

        def enter(prompt):
            typed_prompts.append(prompt)
            return "2" if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1] else ""
        with mock.patch.object(setup_run, "_input", enter), redirect_stdout(out):
            setup_run.setup_run(self.project, "m1", edit=True)
        printed = out.getvalue()
        self.assertNotIn(config_patch.MODAL_EDIT_REFUSAL, printed)
        self.assertIn("What is FIXED_END for?", printed)
        self.assertIn("1. Fully fixed - clamped, cannot move at all (default)", printed)
        self.assertIn("Which material?", printed)
        self.assertIn("  Number of modes to find [10] > ", typed_prompts)
        self.assertIn("  Lowest frequency in Hz (Enter = no range) > ", typed_prompts)
        self.assertNotIn("Carries a force", printed)
        self.assertNotIn("Include the part's own weight (gravity)?", printed)
        self.assertIn("No values were actually changed from the current run.", printed)
        self.assertUntouched()


if __name__ == "__main__":
    unittest.main()
