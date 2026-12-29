"""G7.1.2.b: what a centrifugal load may stand with (PLAN.md of the leaf with its Amendment A; decisions
D-designer-20261230-0025-07 and -08).

Allowed with a CENTRIFUGAL load: supports, forces (an offset force too) and GRAVITY. Refused, each by its
OWN branch, message and pre-solve id: a pressure load, a prescribed displacement, large deflection
(nlgeom), plasticity, a symmetry plane, any validation block (a gravity case too), a modal run
(prestressed modal), a buckling run (buckling under spin) and a load history (spin-up on a curve).

Rows (PLAN C1-C5, E4):
  C1  each refused row: its own words at `fea setup --config` (nothing written), the same text under its
      own id as the FIRST failed check of `fea presolve-check` on a hand-written run_config.py on a TET and
      a HEX project, and `fea run` (run.run) refused by that id before any mesh is read or built; the
      must-fail of done_test (4): `python -m tools.presolve_check ... --json` with each row hand-written
  C2  supports with forces (an offset force too) and with gravity: written at set-up, every pre-solve
      check passed, then the stop line of G7.1.2.a (never solved without its load)
  C3  the modal, buckling and history words: 'prestressed modal', 'buckling under spin', 'spin-up on a
      curve'
  C4  the rule functions without the new keyword are unchanged (their callers that do not pass it yet:
      the solver-input builder, copy-run and the guided setup, which are later leaves)
  E4  the guided modal, buckling and load-history paths ask no centrifugal question

The TET and the HEX project differ only by the stand-in mesh record of run r0 (meshing.mesh_run_state,
mesher "tet" or "hex"); the rules read no mesh. The mesh record reader and the two mesh builders of
tools/mesh_menu.py are patched to raise wherever run.run is driven. Nothing is meshed or solved.

Run with:
    python -m unittest tests.test_centrifugal_combinations_g712b -v
"""

import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import project_files, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from solving import analysis_options as ao
from solving import centrifugal_options as co
from solving import history_options as ho
from solving import presolve_checks as pc
from tagging import fingerprint, run_record, setup_config, setup_run
from tests import _project_builder as beam
from tools import mesh_menu, presolve_check

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "g712b"

ENTRIES = {
    "FIXED_END": fingerprint.make_entry(2, [{"centroid": [0.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [-1.0, 0.0, 0.0]}]),
    "LOAD_FACE": fingerprint.make_entry(2, [{"centroid": [400.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [1.0, 0.0, 0.0]}]),
}
FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
VALUED = {"target": "LOAD_FACE", "dof": [1], "value": 0.1}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
OFFSET_FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0], "offset": [0, 0, 10]}
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}
GRAVITY = {"direction": [0, -1, 0], "g": 9810}
CENT = {"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}
RAMP_FORCE = dict(FORCE, curve="r")
BASE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
             'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')

# the JSON key of `fea setup --config` -> the name in run_config.py
NAMES = {"material": "MATERIAL", "constraints": "CONSTRAINTS", "loads": "LOADS", "analysis": "ANALYSIS",
         "symmetry_plane": "SYMMETRY_PLANE", "validation": "VALIDATION", "gravity": "GRAVITY",
         "curves": "CURVES", "history": "HISTORY", "centrifugal": "CENTRIFUGAL"}


def cfg(**changes) -> dict:
    """A set-up configuration: ss304, the support FIXED_END and the centrifugal load, no "loads" key,
    with `changes` on top."""
    config = {"material": "ss304", "constraints": [FIX], "centrifugal": CENT}
    config.update(changes)
    return copy.deepcopy(config)


def hand_text(config: dict) -> str:
    """The same configuration hand-written into run_config.py (LOADS = [] when it has no loads)."""
    lines = [f"{NAMES[key]} = {value!r}" for key, value in config.items()]
    if "loads" not in config:
        lines.append("LOADS = []")
    return "\n".join(lines) + "\n"


# label -> (the configuration, its own id, the words its message holds). The order is the table of the
# plan; the two validation rows are ONE row of the table ("a static VALIDATION case": every case).
ROWS = {
    "pressure": (cfg(loads=[PRESSURE]), "CENTRIFUGAL_WITH_PRESSURE_LOAD",
                 ("A centrifugal load together with a pressure load", "by magnitude only",
                  "Use a force load instead of the pressure")),
    "prescribed displacement": (cfg(constraints=[FIX, VALUED]), "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT",
                                ("A prescribed displacement (the constraint \"value\" on 'LOAD_FACE')",
                                 "together with a centrifugal load", "driven by the displacement alone")),
    "nlgeom": (cfg(analysis={"nlgeom": True}), "CENTRIFUGAL_WITH_NLGEOM",
               ("not validated with large deflection (nlgeom)", "spin softening and load stiffness")),
    "plasticity": (cfg(material="benchmark_plastic", analysis={"plasticity": True}), "CENTRIFUGAL_WITH_PLASTICITY",
                   ("not validated with plasticity", "no spinning part that yields")),
    "symmetry plane": (cfg(symmetry_plane="XY"), "CENTRIFUGAL_WITH_SYMMETRY_PLANE",
                       ("SYMMETRY_PLANE 'XY'", "contains the rotation axis or is normal to it",
                        "model the whole part")),
    "validation case": (cfg(loads=[FORCE], validation={"case": "cantilever_end_load"}),
                        "CENTRIFUGAL_WITH_VALIDATION_CASE",
                        ("Validation case 'cantilever_end_load'", "judges a spinning body")),
    "gravity validation case": (cfg(gravity=GRAVITY, validation={"case": "hanging_bar_self_weight"}),
                                "CENTRIFUGAL_WITH_VALIDATION_CASE",
                                ("Validation case 'hanging_bar_self_weight'", "judges a spinning body")),
    "modal": (cfg(analysis={"type": "modal", "modes": 10}), "MODAL_WITH_CENTRIFUGAL",
              ("prestressed modal", "not validated in this version", "drop the load in silence")),
    "buckling": (cfg(loads=[FORCE], analysis={"type": "buckling", "modes": 3}), "BUCKLING_WITH_CENTRIFUGAL",
                 ("buckling under spin", "not validated", "drop the load in silence")),
    "history": (cfg(loads=[RAMP_FORCE], curves={"r": {"shape": "ramp", "end": 1}},
                    history={"duration": 1, "output_count": 4}), "HISTORY_WITH_CENTRIFUGAL",
                ("spin-up on a curve", "load history", "remove the centrifugal load")),
}

# The allowed combinations (C2), as set-up configurations
ALLOWED = {
    "force": cfg(loads=[FORCE]),
    "offset force": cfg(loads=[OFFSET_FORCE]),
    "gravity": cfg(gravity=GRAVITY),
    "gravity and an offset force": cfg(gravity=GRAVITY, loads=[OFFSET_FORCE]),
}


def write_hand_run(project: Path, run: str, text: str, mesher: str | None = None) -> Path:
    """A run folder with this run_config.py text, the hand-made tag manifest, a run record and, with
    `mesher`, a stand-in mesh record of that type (no mesh file is made)."""
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.ensure_stage_dirs(run_dir)
    fingerprint.save_manifest(run_layout.manifest_file(run_dir), ENTRIES, geometry_file="beam_400x20x20.step")
    run_record.write_record(run_dir, run_record.KIND_NORMAL, tags_source=run_record.TAGS_NEW)
    run_layout.config_file(run_dir).write_text(text, encoding="utf-8")
    if mesher is not None:
        mesh_run_state.save_state(run_dir, mesher, 10.0, {"stand_in": True})
    return run_dir


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under `folder` (folders by name)."""
    found = {}
    for path in sorted(folder.rglob("*")):
        key = str(path.relative_to(folder))
        found[key] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
    return found


def _raise(*args, **kwargs):
    raise AssertionError("a mesh was read or built")


@contextlib.contextmanager
def no_mesh():
    """The mesh record reader and the two mesh builders patched to raise."""
    with mock.patch.object(mesh_run_state, "load_state", _raise), \
            mock.patch.object(mesh_menu, "build_run_mesh", _raise), \
            mock.patch.object(mesh_menu, "build_run_hex_mesh", _raise):
        yield


class _Fixture(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g712b_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.projects = {mesher: self.make_project(self.tmp / mesher, mesher) for mesher in ("tet", "hex")}
        self.project = self.projects["tet"]

    @staticmethod
    def make_project(parent: Path, mesher: str) -> Path:
        project = parent / "projects" / PROJECT
        project_files.ensure_project_files(project)
        shutil.copy2(beam.step_file("beam"), project / "geometry" / beam.step_file("beam").name)
        write_hand_run(project, "r0", BASE_TEXT, mesher=mesher)
        return project

    def refused(self, run: str, config: dict) -> list:
        """The problems of a configuration `fea setup --config` refuses; nothing was written."""
        before = listing(self.project)
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            setup_config.write_run_from_config(self.project, run, config, notes=[])
        self.assertEqual(listing(self.project), before)
        self.assertFalse(os.path.lexists(self.project / f".creating_{run}"), run)
        return raised.exception.problems

    def run_record(self, project: Path, run: str) -> tuple[Exception, dict]:
        """run.run on a run, with the mesh record reader and the mesh builders patched to raise."""
        record: dict = {}
        with no_mesh(), mock.patch.object(run_module, "setup_logging"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                run_module.run(project, run, record=record)
        return raised.exception, record

    def assert_not_solved(self, project: Path, run: str) -> None:
        run_dir = run_layout.run_root(project, run)
        self.assertEqual([p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta")], [])
        self.assertFalse(run_layout.mesh_file(run_dir).exists())

    def check_row(self, label: str) -> None:
        """C1 for one row: set-up, presolve-check and run.run on the TET and the HEX project."""
        config, check_id, words = ROWS[label]
        problems = self.refused("x", config)
        hits = [p for p in problems if all(word in p for word in words)]
        self.assertEqual(len(hits), 1, problems)
        for mesher, project in self.projects.items():
            with self.subTest(mesher=mesher):
                write_hand_run(project, "hand", hand_text(config), mesher=mesher)
                result = presolve_check.check_run(project, "hand")
                self.assertEqual(result["status"], presolve_check.FAILED, result)
                first = result["failed_checks"][0]
                self.assertEqual(first["id"], check_id, result["failed_checks"])
                self.assertEqual(first["owner_feature"], dict(pc.CHECKS)[check_id])
                self.assertEqual(first["message"], hits[0])            # one rule, one text at both doors
                error, record = self.run_record(project, "hand")
                self.assertIsInstance(error, pc.PresolveRefusal)
                self.assertEqual(error.check_id, check_id)
                self.assertEqual(str(error), hits[0])
                self.assertEqual(record.get("exit_code"), 1)
                self.assert_not_solved(project, "hand")


# ------------------------------------------------------------------------------------- C1: each row
class RefusedRowTests(_Fixture):
    def test_pressure(self):
        """MR-1 (a): no "analysis" key, the rule is reached all the same."""
        self.assertNotIn("analysis", ROWS["pressure"][0])
        self.check_row("pressure")

    def test_prescribed_displacement(self):
        self.check_row("prescribed displacement")

    def test_nlgeom(self):
        self.check_row("nlgeom")

    def test_plasticity(self):
        self.check_row("plasticity")

    def test_symmetry_plane(self):
        """MR-1 (b): no "loads" key."""
        self.assertNotIn("loads", ROWS["symmetry plane"][0])
        self.check_row("symmetry plane")

    def test_validation_case(self):
        self.check_row("validation case")

    def test_gravity_validation_case(self):
        """A gravity case on a run with gravity AND a centrifugal load: the gravity pairing allows it, the
        centrifugal rule refuses it (its closed form knows nothing of the spin)."""
        config = ROWS["gravity validation case"][0]
        self.assertIsNone(pc.gravity_validation_branch(config["validation"], object(), [], True))
        self.check_row("gravity validation case")

    def test_modal(self):
        self.check_row("modal")

    def test_buckling(self):
        self.check_row("buckling")

    def test_history(self):
        self.check_row("history")


class MustFailTests(_Fixture):
    def test_each_row_hand_written_is_stopped_by_presolve_check_json_with_its_own_id(self):
        """Done_test (4): `python -m tools.presolve_check <project> <run> --json` (the command of `fea
        presolve-check --json`) on each row hand-written into run_config.py."""
        for at, (label, (config, check_id, _)) in enumerate(ROWS.items()):
            with self.subTest(label):
                write_hand_run(self.project, f"m{at}", hand_text(config), mesher="tet")
                done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(self.project), f"m{at}",
                                       "--json"], cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                                      env={**os.environ, "FEA_NO_GUI": "1"})
                body = json.loads(done.stdout)
                self.assertEqual((done.returncode, body["status"]), (1, presolve_check.FAILED), done.stderr)
                self.assertEqual(body["failed_checks"][0]["id"], check_id, body["failed_checks"])


# ------------------------------------------------------------------------------------- C1, C3: the ids
class IdTests(unittest.TestCase):
    def test_each_row_of_the_table_has_its_own_id_and_its_own_text(self):
        ids = [check_id for _, check_id, _ in ROWS.values()]
        table_rows = {check_id for check_id in ids}
        self.assertEqual(len(table_rows), 9)          # nine rows of the table refused
        self.assertEqual(table_rows, {
            "CENTRIFUGAL_WITH_PRESSURE_LOAD", "CENTRIFUGAL_WITH_PRESCRIBED_DISPLACEMENT", "CENTRIFUGAL_WITH_NLGEOM",
            "CENTRIFUGAL_WITH_PLASTICITY", "CENTRIFUGAL_WITH_SYMMETRY_PLANE", "CENTRIFUGAL_WITH_VALIDATION_CASE",
            "MODAL_WITH_CENTRIFUGAL", "BUCKLING_WITH_CENTRIFUGAL", "HISTORY_WITH_CENTRIFUGAL"})
        for check_id in table_rows:
            self.assertIn(check_id, pc.ALL_CHECK_IDS)
            self.assertEqual(dict(pc.CHECKS)[check_id], pc.G822B if check_id.startswith("HISTORY_") else pc.G712B)
        texts = {}
        for label, (config, check_id, _) in ROWS.items():
            failed = pc.check_presolve(
                constraints=config["constraints"], loads=config.get("loads", []),
                symmetry_plane=config.get("symmetry_plane"), gravity_spec=config.get("gravity"),
                validation_spec=config.get("validation"), material_name=config["material"],
                analysis_spec=config.get("analysis"), curves_spec=config.get("curves"),
                history_spec=config.get("history"), centrifugal_spec=config["centrifugal"])
            self.assertEqual([f.id for f in failed], [check_id], (label, failed))
            texts.setdefault(check_id, set()).add(failed[0].message.replace("hanging_bar_self_weight",
                                                                            "cantilever_end_load"))
        self.assertTrue(all(len(found) == 1 for found in texts.values()), texts)
        self.assertEqual(len({next(iter(found)) for found in texts.values()}), 9)

    def test_c3_the_words_of_the_modal_buckling_and_history_refusals(self):
        found = {}
        for label in ("modal", "buckling", "history"):
            config, check_id, _ = ROWS[label]
            failed = pc.check_presolve(
                constraints=config["constraints"], loads=config.get("loads", []), material_name="ss304",
                analysis_spec=config.get("analysis"), curves_spec=config.get("curves"),
                history_spec=config.get("history"), centrifugal_spec=CENT)
            found[label] = failed[0].message
        self.assertIn("prestressed modal", found["modal"])
        self.assertIn("buckling under spin", found["buckling"])
        self.assertIn("spin-up on a curve", found["history"])

    def test_the_places_of_the_new_ids(self):
        ids = list(pc.ALL_CHECK_IDS)
        self.assertEqual(ids.index("CENTRIFUGAL_WITH_VALIDATION_CASE"), ids.index("GRAVITY_WITH_NON_GRAVITY_CASE") + 1)
        self.assertEqual(ids.index("MODAL_WITH_CENTRIFUGAL"), ids.index("MODAL_WITH_GRAVITY") + 1)
        self.assertEqual(ids.index("BUCKLING_WITH_CENTRIFUGAL"), ids.index("BUCKLING_WITH_GRAVITY") + 1)
        self.assertEqual(ids.index("BUCKLING_WITH_OFFSET_FORCE"), ids.index("BUCKLING_WITH_VALIDATION") + 1)
        static = [pc._UNSUPPORTED_IDS[branch] for branch in ao.CENTRIFUGAL_COMBINATION_BRANCHES]
        start = ids.index("GRAVITY_WITH_PRESSURE_LOAD") + 1
        self.assertEqual(ids[start:start + len(static)], static)
        self.assertEqual(ids[-1], "HISTORY_WITH_CENTRIFUGAL")
        self.assertEqual(ho.BRANCHES[-1], "with_centrifugal")


# ------------------------------------------------------------------------------------- C2: allowed
class AllowedTests(_Fixture):
    def test_supports_forces_and_gravity_are_accepted_and_pass_every_check(self):
        for label, config in ALLOWED.items():
            for mesher, project in self.projects.items():
                with self.subTest(label, mesher=mesher):
                    run = "a_" + label.replace(" ", "_")
                    path = setup_config.write_run_from_config(project, run, config, notes=[])
                    text = path.read_text(encoding="utf-8")
                    self.assertIn("CENTRIFUGAL = ", text)
                    self.assertEqual(presolve_check.check_run(project, run)["failed_checks"], [])
                    error, record = self.run_record(project, run)
                    self.assertNotIsInstance(error, pc.PresolveRefusal)
                    self.assertEqual(str(error), co.NOT_BUILT_TEXT)        # G7.1.2.a's stop: never solved
                    self.assertEqual(record.get("exit_code"), 1)
                    self.assert_not_solved(project, run)


# ------------------------------------------------------------------------------------- the rules themselves
class RuleTests(unittest.TestCase):
    def test_every_static_combination_at_once_in_order_and_each_alone(self):
        options = ao.AnalysisOptions(nlgeom=True, plasticity=True)
        found = ao.unsupported_problems(options, [FORCE, PRESSURE], "XY", None, [FIX, VALUED],
                                        centrifugal_present=True)
        branches = [b for b, _ in found if b.startswith("centrifugal_")]
        self.assertEqual(tuple(branches), ao.CENTRIFUGAL_COMBINATION_BRANCHES)
        self.assertEqual(len({m for b, m in found if b.startswith("centrifugal_")}), 5)

    def test_the_static_rule_never_raises_and_reads_no_entry_that_is_not_a_dict(self):
        for loads in (["x"], [None, 5], "junk", None, [{"type": 7}]):
            with self.subTest(loads=loads):
                self.assertEqual(ao._centrifugal_combination_problems(ao.AnalysisOptions(), loads, None, "junk"), [])

    def test_a_refused_block_is_still_present_for_the_combinations(self):
        failed = [f.id for f in pc.check_presolve(constraints=[FIX], loads=[PRESSURE], material_name="ss304",
                                                  centrifugal_spec=dict(CENT, speed=0))]
        self.assertEqual(failed, ["CENTRIFUGAL_SPEED_INVALID", "CENTRIFUGAL_WITH_PRESSURE_LOAD"])

    def test_gravity_and_a_centrifugal_load_with_a_pressure_each_say_it(self):
        failed = [f.id for f in pc.check_presolve(constraints=[FIX], loads=[PRESSURE], material_name="ss304",
                                                  gravity_spec=GRAVITY, centrifugal_spec=CENT)]
        self.assertEqual(failed, ["GRAVITY_WITH_PRESSURE_LOAD", "CENTRIFUGAL_WITH_PRESSURE_LOAD"])

    def test_on_a_modal_or_buckling_run_only_the_type_says_it(self):
        modal = [f.id for f in pc.check_presolve(
            constraints=[FIX], loads=[PRESSURE], material_name="ss304", symmetry_plane="XY",
            validation_spec={"case": "cantilever_end_load"}, analysis_spec={"type": "modal", "modes": 10},
            centrifugal_spec=CENT)]
        self.assertIn("MODAL_WITH_CENTRIFUGAL", modal)
        self.assertEqual([i for i in modal if i.startswith("CENTRIFUGAL_")], [])
        buckling = [f.id for f in pc.check_presolve(
            constraints=[FIX], loads=[FORCE, PRESSURE], material_name="ss304",
            validation_spec={"case": "cantilever_end_load"}, analysis_spec={"type": "buckling", "modes": 3},
            centrifugal_spec=CENT)]
        self.assertIn("BUCKLING_WITH_CENTRIFUGAL", buckling)
        self.assertEqual([i for i in buckling if i.startswith("CENTRIFUGAL_")], [])

    def test_the_validation_rule(self):
        self.assertIsNone(ao.centrifugal_validation_problem(None))
        branch, message = ao.centrifugal_validation_problem("abc")
        self.assertEqual(branch, "centrifugal_with_validation_case")
        self.assertTrue(message.startswith("The validation block cannot be used on a run with a centrifugal load"))
        self.assertTrue(ao.centrifugal_validation_problem({"case": "nafems_le10"})[1].startswith(
            "Validation case 'nafems_le10' cannot be used"))

    def test_c4_without_the_new_keyword_the_rules_are_unchanged(self):
        """The callers that do not pass it yet (pygccx_builder, copy_run, the guided setup_run) are
        unchanged: no centrifugal branch is given unless it is asked for."""
        modal = ao.modal_problems(constraints=[FIX], loads=[], symmetry_plane=None, gravity_present=False,
                                  validation=None, material_name="ss304", has_density=True, is_plastic=False)
        self.assertEqual(modal, [])
        buckling = ao.buckling_problems(constraints=[FIX], loads=[FORCE], symmetry_plane=None,
                                        gravity_present=False, validation=None)
        self.assertEqual(buckling, [])
        self.assertEqual(ao.unsupported_problems(ao.AnalysisOptions(nlgeom=True), [PRESSURE], "XY", None, [FIX])[0][0],
                         "nlgeom_unsupported_features")
        history = ho.history_problems(curves={"r": {"shape": "ramp", "end": 1}},
                                      history={"duration": 1, "output_count": 4}, loads=[RAMP_FORCE],
                                      constraints=[FIX], gravity=None)
        self.assertEqual(history, [])
        for function in (ao.unsupported_problems, ao.refuse_unsupported, ao.modal_problems, ao.buckling_problems):
            parameter = inspect.signature(function).parameters["centrifugal_present"]
            self.assertIs(parameter.default, False)
            self.assertEqual(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(inspect.signature(ho.history_problems).parameters["centrifugal"].default)
        with self.assertRaises(PipelineError) as raised:
            ao.refuse_unsupported(ao.AnalysisOptions(), [PRESSURE], None, None, [FIX], centrifugal_present=True)
        self.assertTrue(str(raised.exception).startswith("A centrifugal load together with a pressure load"))


# ------------------------------------------------------------------------------------- E4: the guided paths
class GuidedPathTests(unittest.TestCase):
    def test_the_guided_modal_buckling_and_history_paths_ask_no_centrifugal_question(self):
        source = inspect.getsource(setup_run._setup_run)
        start = source.index("    if modal:\n        # G5.1.3.a: supports, material, modes, range")
        end = source.index("    else:\n        steps += [gravity_use_step", start)
        paths = source[start:end]
        self.assertIn("elif buckling:", paths)
        self.assertIn("elif history_run:", paths)
        self.assertNotIn("centrifugal", paths.lower())


if __name__ == "__main__":
    unittest.main()
