"""G8.2.2.b: the run settings of a load history (solving/history_options.py and its doors).

Driven in process; nothing is meshed or solved and no Gmsh is loaded: the project of each test is a
skeleton (core.project_files) with one tagged run whose manifest is written from hand-made entries
(tagging.fingerprint.save_manifest: FIXED_END, LOAD_FACE, SIDES), so the "replicate" tags of
`fea setup --config` come from it.

Rows (PLAN.md K-1..K-7, R-1..R-15 and Amendment A; PLAN_CASES.md):
  E1-E6  readback() of H1, H2, H2b, H3 against the hand values (1e-12) and the read-back lines
  K      the H runs written by setup_config.write_run_from_config: run_config.py re-read by runpy (not
         the pipeline) equals what was sent; the CSV curve holds the file's points under its comment
         line; the read-back is the message (terminal and --json); h1_tet and h1_hex equal but for
         the run name; presolve-check passes on each, also after the CSV file is gone
  K0     a configuration without the new keys: nothing is added to run_config.py or the message
  K-7    a writer that drops a curve or the response place fails the read-back compare
  U1-U15 each refusal at set-up (nothing written, no staging folder) AND, for a hand-written
         run_config.py with the same change, under its own HISTORY_* id at `fea presolve-check`
         (the branches met only while a CSV file is read: at set-up only, Amendment A2)
  F      four faults at once: one problem list, nothing written, the project unchanged
  R1     run.run on a set-up history run: the ONE line, before the mesh is looked at
  A3     a relative csv path is taken from the folder of the configuration file; refused on stdin
  A4     a default of a curve parameter is filled in under --no-physical-defaults
  A5     plain copy-run keeps run_config.py byte for byte; copy-run and edit-run with --force,
         --axis, --material or --nlgeom refuse a history run in one line; G8.2.3.b1: the guided
         edit asks its questions on a history run with one entry per tag, and still refuses two
         entries on one tag before any question

Run with:
    python -m unittest tests.test_history_settings_g822b -v
"""

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import project_files, run_layout
from core.logging_setup import PipelineError
from solving import history_options as ho
from solving import presolve_checks as pc
from tagging import fingerprint, run_record, setup_config, setup_run
from tools import presolve_check

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "g822b"
TOL = 1e-12

ENTRIES = {
    "FIXED_END": fingerprint.make_entry(2, [{"centroid": [0.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [-1.0, 0.0, 0.0]}]),
    "LOAD_FACE": fingerprint.make_entry(2, [{"centroid": [400.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [1.0, 0.0, 0.0]}]),
    "SIDES": fingerprint.make_entry(2, [
        {"centroid": [200.0, 0.0, 10.0], "size": 8000.0, "direction": [0.0, -1.0, 0.0]},
        {"centroid": [200.0, 20.0, 10.0], "size": 8000.0, "direction": [0.0, 1.0, 0.0]}]),
}
BASE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
             'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')

FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
PULSE = {"shape": "half_sine", "start": 0.25, "duration": 0.5, "value": 3}
WAVE = {"shape": "sine", "amplitude": 0.8, "frequency": 2, "start": 0.25, "mean": 0.1}
FORCE_PULSE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0], "curve": "pulse"}
PRESSURE_WAVE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5, "curve": "wave"}
PRESSURE_SIDES = {"target": "SIDES", "type": "pressure", "magnitude": 0.1}
TAB_POINTS = [[0, 0], [1, 0.5], [3, 1.5], [4, -2.0], [5, 0.25]]
TAB_CSV = "time,factor\n0,0\n1,0.5\n3,1.5\n4,-2.0\n5,0.25\n"
TRI = {"shape": "triangular", "start": 2, "duration": 6, "value": -1, "peak_at": 0.25}
GRAVITY_TAB = {"direction": [0, -1, 0], "g": 9810, "curve": "tab"}
FORCE_TAB = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0], "curve": "tab"}
DRIVEN_TRI = {"target": "LOAD_FACE", "dof": [2], "value": 0.5, "curve": "tri"}


def h1(**changes) -> dict:
    """H1 of the benchmark (D 1, n 4, pulse and wave, the SIDES pressure with no curve), changed."""
    config = {"material": "ss304", "constraints": [FIX],
              "loads": [FORCE_PULSE, PRESSURE_WAVE, PRESSURE_SIDES],
              "curves": {"pulse": PULSE, "wave": WAVE},
              "history": {"duration": 1, "output_count": 4, "response": "LOAD_FACE"}}
    config.update(changes)
    return copy.deepcopy(config)


def h2(csv_path=None, **changes) -> dict:
    """H2 (D 2, n 4, tab on gravity and a force), the curve from a CSV file or as typed points."""
    tab = {"shape": "table", "csv": str(csv_path)} if csv_path else {"shape": "table", "points": TAB_POINTS}
    config = {"material": "ss304", "constraints": [FIX], "loads": [FORCE_TAB], "gravity": GRAVITY_TAB,
              "curves": {"tab": tab}, "history": {"duration": 2, "output_count": 4, "response": "LOAD_FACE"}}
    config.update(changes)
    return copy.deepcopy(config)


def h3(**changes) -> dict:
    """H3 (D 10, n 5, a driven displacement on tri, no load)."""
    config = {"material": "ss304", "constraints": [FIX, DRIVEN_TRI], "loads": [], "curves": {"tri": TRI},
              "history": {"duration": 10, "output_count": 5, "response": "LOAD_FACE"}}
    config.update(changes)
    return copy.deepcopy(config)


def with_curve(config: dict, name: str, spec) -> dict:
    """`config` with the curve `name` replaced by `spec`."""
    config = copy.deepcopy(config)
    config["curves"][name] = spec
    return config


def without_curve_keys(config: dict) -> dict:
    config = copy.deepcopy(config)
    for entry in config["loads"] + config["constraints"]:
        entry.pop("curve", None)
    return config


NAMES = (("material", "MATERIAL"), ("constraints", "CONSTRAINTS"), ("loads", "LOADS"), ("gravity", "GRAVITY"),
         ("analysis", "ANALYSIS"), ("validation", "VALIDATION"), ("symmetry_plane", "SYMMETRY_PLANE"),
         ("curves", "CURVES"), ("history", "HISTORY"))


def source(value) -> str:
    """A value as Python source (a float that is not finite as float("...")), for a hand-written
    run_config.py."""
    if isinstance(value, float) and not math.isfinite(value):
        return f'float("{value}")'
    if isinstance(value, dict):
        return "{" + ", ".join(f"{source(key)}: {source(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(source(item) for item in value) + "]"
    return repr(value)


def source_of(config: dict) -> str:
    """The hand-written run_config.py of a configuration (its keys in upper case)."""
    return "".join(f"{name} = {source(config[key])}\n" for key, name in NAMES if key in config)


def write_hand_run(project: Path, run: str, text: str) -> Path:
    """A run folder with this run_config.py text, the hand-made tag manifest and a run record."""
    run_dir = run_layout.run_root(project, run)
    run_dir.mkdir(parents=True)
    run_layout.ensure_stage_dirs(run_dir)
    fingerprint.save_manifest(run_layout.manifest_file(run_dir), ENTRIES, geometry_file="beam_400x20x20.step")
    run_record.write_record(run_dir, run_record.KIND_NORMAL, tags_source=run_record.TAGS_NEW)
    run_layout.config_file(run_dir).write_text(text, encoding="utf-8")
    return run_dir


def listing(folder: Path) -> dict:
    """{relative path: sha256} of every file under `folder` (folders by name)."""
    found = {}
    for path in sorted(folder.rglob("*")):
        key = str(path.relative_to(folder))
        found[key] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "folder"
    return found


class _Fixture(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g822b_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.projects = self.tmp / "projects"
        self.project = self.projects / PROJECT
        project_files.ensure_project_files(self.project)
        write_hand_run(self.project, "r0", BASE_TEXT)

    def write(self, run: str, config: dict, config_dir=None, physical_defaults=True) -> Path:
        return setup_config.write_run_from_config(self.project, run, config, physical_defaults=physical_defaults,
                                                  notes=[], config_dir=config_dir)

    def refused(self, run: str, config: dict, config_dir=None) -> list:
        """The problems of a configuration `fea setup --config` refuses; nothing was written."""
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            self.write(run, config, config_dir)
        self.assertFalse(os.path.lexists(run_layout.run_root(self.project, run)), run)
        self.assertFalse(os.path.lexists(self.project / f".creating_{run}"), run)
        return raised.exception.problems

    def failed_checks(self, run: str, config: dict) -> list:
        """The failed checks of `fea presolve-check` (tools.presolve_check.check_run) on a
        hand-written run_config.py of `config`."""
        write_hand_run(self.project, run, source_of(config))
        result = presolve_check.check_run(self.project, run)
        self.assertEqual(result["status"], presolve_check.FAILED, result)
        return result["failed_checks"]

    def csv(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return path

    def namespace(self, run: str) -> dict:
        """run_config.py of a run read by runpy, not by the pipeline."""
        return runpy.run_path(str(run_layout.config_file(run_layout.run_root(self.project, run))))


# ------------------------------------------------------------------------------------- the module
class ModuleTests(unittest.TestCase):
    def test_ids_are_the_branches(self):
        self.assertEqual(set(pc._HISTORY_IDS), set(ho.BRANCHES) - {"csv_relative"})
        self.assertEqual(len(set(pc._HISTORY_IDS.values())), len(pc._HISTORY_IDS))
        for branch, check_id in pc._HISTORY_IDS.items():
            self.assertTrue(check_id.startswith("HISTORY_"), check_id)
            self.assertEqual(dict(pc.CHECKS)[check_id], pc.G822B)

    def test_curve_names(self):
        for good in ("a", "pulse", "Tab_2", "x-1", "A" * 40):
            self.assertTrue(ho.is_curve_name(good), good)
        for bad in ("", "a b", "a.b", "A" * 41, "é", 5, None, ["a"]):
            self.assertFalse(ho.is_curve_name(bad), bad)

    def test_nothing_new_gives_nothing(self):
        for loads in ([], [{"target": "X", "type": "force"}], "junk", None, [5]):
            self.assertEqual(ho.history_problems(curves=None, history=None, loads=loads, constraints="junk",
                                                 gravity=[1]), [])
        self.assertFalse(ho.uses_history(None, None, [], [FIX], {"direction": [0, 0, -1]}))
        self.assertTrue(ho.uses_history(None, None, [FORCE_PULSE], [], None))

    def test_a_chain_through_other_curves_names_the_curve(self):
        """corners_merge of output_times ("Curve 1 of the history") is answered with the curve's name."""
        found = ho.history_problems(
            curves={"x": {"shape": "ramp", "start": 0.5, "end": 0.5 + 1.8e-9}, "y": {"shape": "step", "at": 0.5 + 0.9e-9}},
            history={"duration": 1, "output_count": 4},
            loads=[dict(FORCE_PULSE, curve="x"), dict(PRESSURE_WAVE, curve="y")], constraints=[FIX], gravity=None)
        self.assertEqual([branch for branch, _ in found], ["curve_refused"], found)
        self.assertIn("curve 'x': The ramp load curve has corners or peaks at times", found[0][1])
        self.assertIn("(load-curve refusal corners_merge)", found[0][1])
        self.assertNotIn("Curve 1", found[0][1])


# ------------------------------------------------------------------------------------- E1-E6
class ReadbackTests(unittest.TestCase):
    def readback(self, config):
        problems = ho.history_problems(curves=config["curves"], history=config["history"], loads=config["loads"],
                                       constraints=config["constraints"], gravity=config.get("gravity"),
                                       tag_names=list(ENTRIES))
        self.assertEqual(problems, [])
        return ho.readback(curves=config["curves"], history=config["history"], loads=config["loads"],
                           constraints=config["constraints"], gravity=config.get("gravity"))

    def assert_row(self, row, curve, peak, high, low, end):
        self.assertEqual(row["curve"], curve)
        self.assertEqual(len(row["peak"]), len(peak))
        for got, want in zip(row["peak"], peak):
            self.assertLessEqual(abs(got - want), TOL)
        for key, want in (("max", high), ("min", low), ("end", end)):
            self.assertLessEqual(abs(row[key] - want), TOL, key)

    def test_e1_e2_e3_h1(self):
        found = self.readback(h1())
        self.assertEqual(found["steps"], 7)
        self.assertEqual(found["output_times"], [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
        force, wave, sides = found["loads"]
        self.assertEqual((force["kind"], force["target"], wave["kind"], sides["target"]),
                         ("force", "LOAD_FACE", "pressure", "SIDES"))
        self.assert_row(force, "pulse", [3.0], 3.0, 0.0, 0.0)
        self.assert_row(wave, "wave", [0.9], 0.9, -0.7, 0.1)
        self.assert_row(sides, None, [1.0], 1.0, 1.0, 1.0)
        self.assertEqual(found["points_after_duration"], [])
        self.assertEqual(found["response"], "LOAD_FACE")
        self.assertEqual(ho.readback_lines(found), [
            "Load history: duration 1, 4 output times asked -> 7 steps to be solved (one per output time; "
            "corners and peaks of the curves added).",
            "force LOAD_FACE: curve pulse (half_sine), peak 3, end 0",
            "pressure LOAD_FACE: curve wave (sine), peak 0.9, end 0.1",
            "pressure SIDES: no curve, held at full value for the whole history",
            "Response place: LOAD_FACE"])

    def test_e4_h2(self):
        found = self.readback(h2())
        self.assertEqual((found["steps"], found["output_times"]), (4, [0.5, 1.0, 1.5, 2.0]))
        force, gravity = found["loads"]
        self.assertEqual((gravity["kind"], gravity["target"]), ("gravity", None))
        for row in (force, gravity):
            self.assert_row(row, "tab", [1.0], 1.0, 0.25, 1.0)
        [after] = found["points_after_duration"]
        self.assertEqual((after["curve"], after["count"]), ("tab", 3))
        self.assertLessEqual(abs(after["largest_after"] - 2.0), TOL)
        self.assertLessEqual(abs(after["largest_inside"] - 1.0), TOL)
        lines = ho.readback_lines(found)
        self.assertIn("gravity: curve tab (table), peak 1, end 1", lines)
        self.assertIn("Curve tab: 3 points after the duration 2 are not solved (largest |factor| among them 2); "
                      "largest |factor| inside the duration 1.", lines)

    def test_e5_h2b(self):
        found = self.readback(h2(history={"duration": 5, "output_count": 4, "response": "LOAD_FACE"}))
        self.assertEqual((found["steps"], found["output_times"]), (7, [1.0, 1.25, 2.5, 3.0, 3.75, 4.0, 5.0]))
        for row in found["loads"]:
            self.assert_row(row, "tab", [-2.0], 1.5, -2.0, 0.25)
        self.assertEqual(found["points_after_duration"], [])      # the point at t = D is solved
        self.assertFalse(any(line.startswith("Curve ") for line in ho.readback_lines(found)))

    def test_e6_h3(self):
        found = self.readback(h3())
        self.assertEqual((found["steps"], found["output_times"]), (6, [2.0, 3.5, 4.0, 6.0, 8.0, 10.0]))
        [row] = found["loads"]
        self.assertEqual((row["kind"], row["target"]), ("driven displacement", "LOAD_FACE"))
        self.assert_row(row, "tri", [-1.0], 0.0, -1.0, 0.0)
        self.assertIn("driven displacement LOAD_FACE: curve tri (triangular), peak -1, end 0",
                      ho.readback_lines(found))

    def test_a_peak_of_plus_and_minus_a_names_both(self):
        config = h1(curves={"pulse": PULSE, "wave": {"shape": "sine", "amplitude": 0.9, "frequency": 1}})
        found = self.readback(config)
        self.assertEqual(found["loads"][1]["peak"], [0.9, -0.9])
        self.assertTrue(ho.readback_lines(found)[2].startswith(
            "pressure LOAD_FACE: curve wave (sine), peak 0.9 and -0.9, end "), ho.readback_lines(found))

    def test_one_point_after_the_duration(self):
        found = self.readback(h2(curves={"tab": {"shape": "table", "points": [[0, 0], [1, 1], [3, 2]]}}))
        self.assertIn("Curve tab: 1 point after the duration 2 is not solved (largest |factor| among them 2); "
                      "largest |factor| inside the duration 1.5.", ho.readback_lines(found))


# ------------------------------------------------------------------------------------- K: written runs
class WrittenRunTests(_Fixture):
    def test_h1_tet_and_hex_written_read_back_and_equal(self):
        texts = {}
        for run in ("h1_tet", "h1_hex"):
            path = self.write(run, h1())
            self.assertTrue(path.is_file())
            run_dir = path.parent
            self.assertTrue(run_layout.record_file(run_dir).is_file())
            self.assertFalse(run_layout.mesh_file(run_dir).exists())
            texts[run] = path.read_text(encoding="utf-8")
            space = self.namespace(run)
            self.assertEqual(space["CURVES"], {"pulse": PULSE, "wave": WAVE})
            self.assertEqual(space["HISTORY"], {"duration": 1, "output_count": 4, "response": "LOAD_FACE"})
            self.assertEqual([entry.get("curve") for entry in space["LOADS"]], ["pulse", "wave", None])
            self.assertNotIn("curve", space["CONSTRAINTS"][0])
            message = setup_config.written_message(path).splitlines()
            self.assertEqual(message[0], f"Written: {path}")
            self.assertEqual(message[1:], [
                "Load history: duration 1, 4 output times asked -> 7 steps to be solved (one per output time; "
                "corners and peaks of the curves added).",
                "force LOAD_FACE: curve pulse (half_sine), peak 3, end 0",
                "pressure LOAD_FACE: curve wave (sine), peak 0.9, end 0.1",
                "pressure SIDES: no curve, held at full value for the whole history",
                "Response place: LOAD_FACE"])
            self.assertEqual(presolve_check.check_run(self.project, run)["status"], presolve_check.PASSED)
        self.assertEqual(texts["h1_tet"].replace("h1_tet", "h1_hex"), texts["h1_hex"])

    def test_h2_from_csv_stores_the_points_and_names_the_file(self):
        csv_path = self.csv("tab.csv", TAB_CSV)
        path = self.write("h2", h2(csv_path))
        text = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        self.assertIn(f"# curve tab: points read at setup from {csv_path} (sha256 {digest})\nCURVES = {{\n", text)
        self.assertNotIn('"csv"', text)
        space = self.namespace("h2")
        self.assertEqual(space["CURVES"]["tab"], {"shape": "table", "points": TAB_POINTS})
        self.assertTrue(all(type(value) is float for point in space["CURVES"]["tab"]["points"] for value in point))
        self.assertEqual(space["GRAVITY"], {"direction": [0.0, -1.0, 0.0], "g": 9810.0, "curve": "tab"})
        self.assertEqual(space["LOADS"][0]["curve"], "tab")
        message = setup_config.written_message(path)
        self.assertIn("\nCurve tab: 3 points after the duration 2 are not solved (largest |factor| among them 2); "
                      "largest |factor| inside the duration 1.\n", message)
        self.assertIn("\ngravity: curve tab (table), peak 1, end 1\n", message)
        # the typed points of H2b are the same points
        self.write("h2b", h2(history={"duration": 5, "output_count": 4, "response": "LOAD_FACE"}))
        self.assertEqual(self.namespace("h2b")["CURVES"]["tab"]["points"], space["CURVES"]["tab"]["points"])
        # the run never needs the file
        csv_path.rename(self.tmp / "gone.csv")
        self.assertEqual(presolve_check.check_run(self.project, "h2")["status"], presolve_check.PASSED)
        self.assertEqual(self.namespace("h2"), space)

    def test_h3_driven_displacement(self):
        path = self.write("h3", h3())
        space = self.namespace("h3")
        self.assertEqual(space["CONSTRAINTS"][1], {"target": "LOAD_FACE", "dof": [2], "value": 0.5, "curve": "tri"})
        self.assertIn("  # prescribed displacement 0.5 mm in y, curve tri\n", path.read_text(encoding="utf-8"))
        self.assertIn("driven displacement LOAD_FACE: curve tri (triangular), peak -1, end 0",
                      setup_config.written_message(path))
        self.assertEqual(presolve_check.check_run(self.project, "h3")["status"], presolve_check.PASSED)

    def test_the_json_door_carries_the_read_back(self):
        source_file = self.tmp / "h1.json"
        source_file.write_text(json.dumps(h1()), encoding="utf-8")
        body = setup_run.config_json_body([str(self.project), "h1j", "--config", str(source_file), "--json"])
        self.assertEqual(body["status"], "written", body)
        self.assertIn("\nLoad history: duration 1, 4 output times asked -> 7 steps to be solved", body["message"])
        self.assertTrue(body["message"].endswith("\nResponse place: LOAD_FACE"))

    def test_k0_no_new_key_adds_nothing(self):
        for label, config in (
                ("static", {"material": "ss304", "constraints": [FIX], "loads": [dict(PRESSURE_SIDES)]}),
                ("gravity", {"material": "ss304", "constraints": [FIX], "loads": [],
                             "gravity": {"direction": [0, -1, 0], "g": 9810}}),
                ("modal", {"material": "ss304", "constraints": [FIX], "analysis": {"type": "modal", "modes": 10}}),
                ("buckling", {"material": "ss304", "constraints": [FIX],
                              "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}],
                              "analysis": {"type": "buckling", "modes": 3}})):
            with self.subTest(label):
                path = self.write(f"k0_{label}", config)
                text = path.read_text(encoding="utf-8")
                for word in ("CURVES =", "HISTORY =", '"curve"', "# curve ", "Load history"):
                    self.assertNotIn(word, text)
                self.assertNotIn("Load history", setup_config.written_message(path))
                norm = setup_config._normalised(config)
                self.assertEqual(text, setup_run.render_config(
                    material="ss304", constraints=norm["constraints"], loads=norm["loads"], project=PROJECT,
                    run_name=f"k0_{label}", analysis=config.get("analysis"), gravity=config.get("gravity")))

    def test_k7_a_writer_that_drops_a_curve_fails_the_read_back(self):
        for target, value in (("_curve_parts", lambda entry: ("", "")),
                              ("history_block_lines",
                               lambda curves, history, csv_sources=None: ['CURVES = ' + repr(curves),
                                                                          'HISTORY = ' + repr(
                                                                              {k: v for k, v in history.items()
                                                                               if k != "response"})])):
            with self.subTest(target), mock.patch.object(setup_run, target, value):
                with self.assertRaises(PipelineError) as raised:
                    self.write("k7", h1())
                self.assertIn("Internal check failed", str(raised.exception))
                self.assertFalse(run_layout.run_root(self.project, "k7").exists())

    def test_a4_curve_defaults_under_no_physical_defaults(self):
        config = h1(curves={"pulse": {"shape": "half_sine", "start": 0.25, "duration": 0.5}, "wave": WAVE})
        path = self.write("a4", config, physical_defaults=False)
        self.assertEqual(self.namespace("a4")["CURVES"]["pulse"], {"shape": "half_sine", "start": 0.25, "duration": 0.5})
        self.assertIn("force LOAD_FACE: curve pulse (half_sine), peak 1, end 0", setup_config.written_message(path))


class RelativeCsvTests(_Fixture):
    """Amendment A3: a relative csv path from the folder of the configuration FILE; refused on stdin."""

    def test_relative_to_the_configuration_file(self):
        folder = self.tmp / "inputs"
        folder.mkdir()
        (folder / "tab.csv").write_text(TAB_CSV, encoding="utf-8")
        source_file = folder / "h2.json"
        source_file.write_text(json.dumps(h2("tab.csv")), encoding="utf-8")
        path = setup_config.write_run_from_config_file(self.project, "rel", source_file, notes=[])
        self.assertIn(f"# curve tab: points read at setup from {folder / 'tab.csv'} (sha256 ",
                      path.read_text(encoding="utf-8"))
        self.assertEqual(self.namespace("rel")["CURVES"]["tab"]["points"], TAB_POINTS)

    def test_relative_on_standard_input_is_refused(self):
        stream = io.StringIO(json.dumps(h2("tab.csv")))
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            setup_config.write_run_from_config_file(self.project, "rel", Path(setup_config.STDIN_WORD),
                                                    notes=[], stdin=stream)
        [problem] = [p for p in raised.exception.problems if "csv" in p]
        self.assertIn("curve 'tab': the csv path 'tab.csv' is relative", problem)
        self.assertIn("standard input", problem)
        self.assertFalse(os.path.lexists(run_layout.run_root(self.project, "rel")))


# ------------------------------------------------------------------------------------- U1-U15
def _step_on_sides(config):
    config["curves"]["s"] = {"shape": "step", "at": 0.0025}
    config["loads"][2]["curve"] = "s"
    config["history"]["output_count"] = 200
    return config


def _changed(change):
    config = h1()
    change(config)
    return config


# (row, the configuration, the check id at presolve-check, the words of the one problem). None as
# the id: set-up only (a CSV file is read: Amendment A2).
ROWS = (
    ("U1", h1(loads=[FORCE_PULSE, PRESSURE_WAVE, dict(PRESSURE_SIDES, curve="nosuch")]), "HISTORY_UNKNOWN_CURVE",
     ("'nosuch'", "is not defined", "the defined curves: pulse, wave")),
    ("U2", with_curve(h1(), "spare", {"shape": "ramp", "end": 1}), "HISTORY_UNUSED_CURVE",
     ("curve 'spare'", "no load names it")),
    ("U3", {k: v for k, v in h1().items() if k != "history"}, "HISTORY_CURVE_WITHOUT_HISTORY",
     ("no load history", "a curve needs a history")),
    ("U4", {k: v for k, v in without_curve_keys(h1()).items() if k != "curves"}, "HISTORY_WITHOUT_CURVE",
     ("The load history has no curve", "needs at least one curve")),
    ("U5", h1(history={"duration": 1, "output_count": 4, "response": "TIP"}), "HISTORY_RESPONSE_INVALID",
     ("'TIP'", "is not a tag of this run")),
    ("U6 duration 0", h1(history={"duration": 0, "output_count": 4}), "HISTORY_DURATION_INVALID",
     ("duration of the history", "finite number above 0", "it is 0.")),
    ("U6 duration -1", h1(history={"duration": -1, "output_count": 4}), "HISTORY_DURATION_INVALID",
     ("duration of the history", "finite number above 0", "it is -1.")),
    ("U6 duration inf", h1(history={"duration": math.inf, "output_count": 4}), "HISTORY_DURATION_INVALID",
     ("duration of the history", "finite number above 0", "it is inf.")),
    ("U6 duration nan", h1(history={"duration": math.nan, "output_count": 4}), "HISTORY_DURATION_INVALID",
     ("duration of the history", "finite number above 0", "it is nan.")),
    ("U6 duration text", h1(history={"duration": "1", "output_count": 4}), "HISTORY_DURATION_INVALID",
     ("duration of the history must be a number", "'1' (str)")),
    ("U7 not_increasing", with_curve(h1(), "wave", {"shape": "table", "points": [[0, 0], [1, 0], [1, 1], [2, 1]]}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "must increase strictly", "refusal not_increasing")),
    ("U7 negative_time", with_curve(h1(), "wave", {"shape": "table", "points": [[-0.5, 0], [1, 1]]}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "cannot be negative", "refusal negative_time")),
    ("U7 not_finite typed", with_curve(h1(), "wave", {"shape": "table", "points": [[0, 0], [1, math.nan]]}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "finite number", "refusal not_finite")),
    ("U7 too_few", with_curve(h1(), "wave", {"shape": "table", "points": [[0, 0]]}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "has 1 point", "refusal too_few")),
    ("U7 too_many", with_curve(h1(), "wave", {"shape": "table", "points": [[i, 0] for i in range(10_001)]}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "10001 points", "refusal too_many")),
    ("U7 unknown_shape", with_curve(h1(), "wave", {"shape": "cosine"}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "'cosine' is not known", "refusal unknown_shape")),
    ("U7 unknown_parameter", with_curve(h1(), "wave", {"shape": "ramp", "end": 1, "duration": 1}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "has no parameter 'duration'", "refusal unknown_parameter")),
    ("U7 n 201", h1(history={"duration": 1, "output_count": 201}), "HISTORY_OUTPUT_COUNT_INVALID",
     ("asks for 201 output times", "refusal too_many_output_times")),
    ("U7 n 200 merged to 201", _changed(_step_on_sides), "HISTORY_OUTPUT_TIMES_REFUSED",
     ("201 output times after its 200 asked times", "refusal too_many_output_times")),
    ("U7 missing_parameter", with_curve(h1(), "wave", {"shape": "half_sine"}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "needs the parameter 'duration'", "refusal missing_parameter")),
    ("U7 peak_at 1.0", with_curve(h1(), "wave", {"shape": "triangular", "duration": 1, "peak_at": 1.0}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "'peak_at'", "refusal out_of_range")),
    ("U7 frequency 0", with_curve(h1(), "wave", {"shape": "sine", "frequency": 0}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "'frequency'", "must be above 0", "refusal out_of_range")),
    ("U7 n 0", h1(history={"duration": 1, "output_count": 0}), "HISTORY_OUTPUT_COUNT_INVALID",
     ("of at least 1, but it is 0", "refusal out_of_range")),
    ("U7 corners_merge", with_curve(h1(), "wave", {"shape": "rectangular", "start": 0.5, "duration": 5e-10}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "would merge into one output time", "refusal corners_merge")),
    ("U7 points text", with_curve(h1(), "wave", {"shape": "table", "points": "abc"}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "list of [time, factor] pairs", "refusal wrong_type")),
    ("U7 smooth text", with_curve(h1(), "wave", {"shape": "ramp", "end": 1, "smooth": "yes"}),
     "HISTORY_CURVE_REFUSED", ("curve 'wave'", "'smooth'", "true or false", "refusal wrong_type")),
    ("U7 n text", h1(history={"duration": 1, "output_count": "4"}), "HISTORY_OUTPUT_COUNT_INVALID",
     ("must be a whole number, but it is '4' (str)", "refusal wrong_type")),
    ("U8 buckling", h1(analysis={"type": "buckling", "modes": 3}), "HISTORY_WITH_ANALYSIS_TYPE",
     ("static analysis only", "'buckling'")),
    ("U8 modal", h1(analysis={"type": "modal", "modes": 10}), "HISTORY_WITH_ANALYSIS_TYPE",
     ("static analysis only", "'modal'")),
    ("U9", h1(validation={"case": "cantilever_end_load"}), "HISTORY_WITH_VALIDATION",
     ("takes no validation case", "'cantilever_end_load'")),
    ("U10", h1(material="benchmark_plastic", analysis={"plasticity": True}), "HISTORY_WITH_PLASTICITY",
     ("has not validated plasticity on a load history",)),
    ("U11", h1(analysis={"nlgeom": True}), "HISTORY_WITH_NLGEOM",
     ("has not validated large deflection (nlgeom) on a load history",)),
    ("U12", h1(symmetry_plane="XZ"), "HISTORY_WITH_SYMMETRY_PLANE",
     ("has not validated a symmetry plane ('XZ') on a load history",)),
    ("U13", h1(constraints=[dict(FIX, curve="pulse")]), "HISTORY_CURVE_ON_SUPPORT",
     ("support on FIXED_END", "carries no \"value\"", "takes no curve")),
    ("U14 name", h1(curves={"pulse": PULSE, "wave": WAVE, "bad name": {"shape": "ramp", "end": 1}}),
     "HISTORY_CURVE_NAME_INVALID", ("'bad name'", "1 to 40 characters")),
    ("U14 key", h1(loads=[FORCE_PULSE, PRESSURE_WAVE, dict(PRESSURE_SIDES, curve=5)]), "HISTORY_CURVE_NAME_INVALID",
     ("names the curve 5", "1 to 40 characters")),
)


class RefusalTests(_Fixture):
    def one(self, texts, words) -> str:
        hits = [text for text in texts if all(word in text for word in words)]
        self.assertEqual(len(hits), 1, (words, texts))
        return hits[0]

    def test_u_rows_at_setup_and_at_presolve_check(self):
        messages = {}
        for number, (row, config, check_id, words) in enumerate(ROWS):
            with self.subTest(row):
                setup_text = self.one(self.refused(f"u{number}", config), words)
                failed = self.failed_checks(f"p{number}", config)
                own = [check["message"] for check in failed if check["id"] == check_id]
                presolve_text = self.one(own, words)
                self.assertEqual(setup_text, presolve_text)       # one rule, one text at both doors
                self.assertNotIn("Traceback", setup_text)
                messages[row] = setup_text
        self.assertEqual(len(set(messages.values())), len(messages), "two rows share a message")

    def test_u7_csv_branches_at_setup(self):
        rows = (("not_finite", "time,factor\n0,0\n1,nan\n", ("finite number", "refusal not_finite")),
                ("csv_unreadable cell", "time,factor\n0,0\n1,abc\n", ("'abc' is not a number", "refusal csv_unreadable")),
                ("csv_columns", "time,factor\n0,0,1\n1,1\n", ("3 columns on line 2", "refusal csv_columns")))
        for number, (label, text, words) in enumerate(rows):
            with self.subTest(label):
                path = self.csv(f"bad{number}.csv", text)
                problems = self.refused(f"c{number}", with_curve(h1(), "wave", {"shape": "table", "csv": str(path)}))
                self.assertIn("curve 'wave'", self.one(problems, words))
        with self.subTest("csv_unreadable missing file"):
            problems = self.refused("c9", with_curve(h1(), "wave", {"shape": "table", "csv": str(self.tmp / "none.csv")}))
            self.assertIn("curve 'wave'", self.one(problems, ("cannot be read", "refusal csv_unreadable")))

    def test_u15_csv_relative_at_setup_and_stored_csv_at_presolve(self):
        problems = self.refused("u15", with_curve(h1(), "wave", {"shape": "table", "csv": "tab.csv"}))
        self.one(problems, ("curve 'wave'", "is relative", "standard input"))
        failed = self.failed_checks("p15", with_curve(h1(), "wave", {"shape": "table", "csv": "/abs/tab.csv"}))
        self.one([c["message"] for c in failed if c["id"] == "HISTORY_CSV_NOT_STORED"],
                 ("curve 'wave'", "not the points", "fea setup --config"))

    def test_f_four_faults_at_once(self):
        before = listing(self.project)
        config = with_curve(h1(loads=[FORCE_PULSE, PRESSURE_WAVE, dict(PRESSURE_SIDES, curve="nosuch")],
                               history={"duration": 0, "output_count": 4, "response": "TIP"}),
                            "spare", {"shape": "ramp", "end": 1})
        problems = self.refused("f1", config)
        self.one(problems, ("'nosuch'", "is not defined"))
        self.one(problems, ("curve 'spare'", "no load names it"))
        self.one(problems, ("duration of the history", "it is 0."))
        self.one(problems, ("'TIP'", "is not a tag of this run"))
        self.assertEqual(len(problems), 4, problems)
        self.assertEqual(listing(self.project), before)

    def test_the_json_door_of_presolve_check(self):
        config = ROWS[0][1]
        write_hand_run(self.project, "pj", source_of(config))
        done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(self.project), "pj", "--json"],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                              env={**os.environ, "FEA_NO_GUI": "1"})
        body = json.loads(done.stdout)
        self.assertEqual((done.returncode, body["status"]), (1, "PRESOLVE_CHECKS_FAILED"), done.stderr)
        self.assertEqual([c["id"] for c in body["failed_checks"]], ["HISTORY_UNKNOWN_CURVE"])

    def test_a_response_without_readable_tags_is_unchecked(self):
        config = h1()
        run_dir = write_hand_run(self.project, "nr", source_of(config))
        run_layout.manifest_file(run_dir).write_text("{", encoding="utf-8")
        result = presolve_check.check_run(self.project, "nr")
        self.assertEqual([c["id"] for c in result["failed_checks"]], ["HISTORY_RESPONSE_UNCHECKED"])


# ------------------------------------------------------------------------------------- R1: fea run
class RunRefusalTests(_Fixture):
    def test_r1_one_line_before_the_mesh_test(self):
        self.write("h1_tet", h1())

        def no_mesh_read(*args, **kwargs):
            raise AssertionError("mesh state read")

        from meshing import mesh_run_state
        record: dict = {}
        with mock.patch.object(run_module, "find_step_file", return_value=Path("x.step")), \
                mock.patch.object(run_module, "setup_logging"), \
                mock.patch.object(mesh_run_state, "load_state", no_mesh_read), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                run_module.run(self.project, "h1_tet", record=record)
        self.assertNotIsInstance(raised.exception, pc.PresolveRefusal)
        self.assertEqual(str(raised.exception), ho.NOT_BUILT_TEXT)
        self.assertEqual(len(ho.NOT_BUILT_TEXT.splitlines()), 1)
        self.assertEqual(record.get("exit_code"), 1)
        run_dir = run_layout.run_root(self.project, "h1_tet")
        self.assertEqual([p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta")], [])

    def test_a_curve_key_alone_is_a_presolve_refusal(self):
        config = {k: v for k, v in h1().items() if k not in ("curves", "history")}
        write_hand_run(self.project, "ck", source_of(config))
        with mock.patch.object(run_module, "find_step_file", return_value=Path("x.step")), \
                mock.patch.object(run_module, "setup_logging"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(pc.PresolveRefusal) as raised:
                run_module.run(self.project, "ck")
        self.assertEqual(raised.exception.check_id, "HISTORY_CURVE_WITHOUT_HISTORY")


# ------------------------------------------------------------------------------------- A5: copy and edit
class RouteTests(_Fixture):
    def setUp(self):
        super().setUp()
        self.write("h1", h1())
        self.write("plain", {"material": "ss304", "constraints": [FIX],
                             "loads": [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]})
        patcher = mock.patch.object(cli, "PROJECTS_DIR", self.projects)
        patcher.start()
        self.addCleanup(patcher.stop)

    def config_bytes(self, run: str) -> bytes:
        return run_layout.config_file(run_layout.run_root(self.project, run)).read_bytes()

    def fea(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    EDITS = (("--force", "LOAD_FACE=-600"), ("--axis", "LOAD_FACE=x"), ("--material", "le10_steel"),
             ("--nlgeom", "on"))

    def test_plain_copy_keeps_the_file_byte_for_byte(self):
        code, out = self.fea("copy-run", PROJECT, "h1", "c0")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.config_bytes("c0"), self.config_bytes("h1"))

    def test_copy_and_edit_with_an_edit_are_refused(self):
        before = self.config_bytes("h1")
        for number, (flag, value) in enumerate(self.EDITS):
            with self.subTest(command="copy-run", flag=flag):
                code, out = self.fea("copy-run", PROJECT, "h1", f"c{number + 1}", flag, value)
                self.assertEqual(code, 1, out)
                self.assertIn(f"\n  {ho.EDIT_REFUSAL}\n  Nothing was written.\n", out)
                self.assertFalse(os.path.lexists(run_layout.run_root(self.project, f"c{number + 1}")))
            with self.subTest(command="edit-run", flag=flag):
                code, out = self.fea("edit-run", PROJECT, "h1", flag, value)
                self.assertEqual(code, 1, out)
                self.assertIn(f"\n  {ho.EDIT_REFUSAL}\n  Nothing was written.\n", out)
                self.assertEqual(self.config_bytes("h1"), before)
        body = json.loads(self.fea("copy-run", PROJECT, "h1", "cj", "--force", "LOAD_FACE=-600", "--json")[1])
        self.assertEqual(body["status"], "refused")
        self.assertIn(ho.EDIT_REFUSAL, body["message"])

    def test_a_run_without_the_new_keys_is_edited_as_before(self):
        code, out = self.fea("copy-run", PROJECT, "plain", "p1", "--force", "LOAD_FACE=-600")
        self.assertEqual(code, 0, out)
        self.assertNotIn(ho.EDIT_REFUSAL, out)
        self.assertIn("-600", self.config_bytes("p1").decode("utf-8"))

    def test_the_guided_edit_of_a_history_run_is_asked(self):
        """G8.2.3.b1 (PLAN.md P6): replaces the refusal of the guided edit (EDIT_REFUSAL): on a
        history run with one entry per tag the first question is asked; the end of the input then
        cancels, nothing written."""
        self.write("h1one", h1(loads=[FORCE_PULSE, dict(PRESSURE_SIDES, curve="wave")]))
        before = self.config_bytes("h1one")
        asked: list = []

        def first_question(prompt=""):
            asked.append(prompt)
            raise EOFError

        with mock.patch("builtins.input", first_question), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                setup_run.setup_run(self.project, "h1one", edit=True)
        self.assertEqual(str(raised.exception), "Cancelled. Nothing was written.")
        self.assertEqual(len(asked), 1)
        self.assertEqual(self.config_bytes("h1one"), before)

    def test_two_entries_on_one_tag_are_still_refused_before_any_question(self):
        def no_question(*args, **kwargs):
            raise AssertionError("a question was asked")

        before = self.config_bytes("h1")
        with mock.patch("builtins.input", no_question), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                setup_run.setup_run(self.project, "h1", edit=True)
        self.assertIn("LOAD_FACE carries 2 loads (a force and a pressure), and the questions give each "
                      "tag one role.", str(raised.exception))
        self.assertTrue(str(raised.exception).endswith(setup_run.EDIT_WOULD_LOSE))
        self.assertNotIn("\n", str(raised.exception))
        self.assertEqual(self.config_bytes("h1"), before)


if __name__ == "__main__":
    unittest.main()
