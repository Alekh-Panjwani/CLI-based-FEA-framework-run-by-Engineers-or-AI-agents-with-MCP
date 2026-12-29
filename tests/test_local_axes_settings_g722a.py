"""G7.2.2.a: the run settings of local axes (solving/local_axes_options.py and its doors).

Driven in process, with one child process (`python -m tools.presolve_check --json`); nothing is meshed or
solved. Each project is a skeleton (core.project_files) with the beam STEP file copied in (run.py looks
for one) and one run r0 whose tag manifest is written from hand-made entries (FIXED_END, LOAD_FACE, SIDE),
so the "replicate" tags of `fea setup --config` come from it. The TET and the HEX project differ only by
the stand-in mesh record of their runs (meshing.mesh_run_state.save_state, mesher type "tet" or "hex");
the settings read no mesh. Wherever a door could reach a mesh, the mesh record reader and the mesh
builders of tools/mesh_menu.py are patched to raise.

Rows (PLAN.md C1-C6 with Amendment A1-A5; the hand values are written out here, never computed):
  C1  a rectangular and a cylindrical system with a support and a driven displacement (no force names a
      system, A1) written on the TET and the HEX project: run_config.py re-read by runpy, the read-back
      compare carries LOCAL_AXES and "system", TET and HEX byte-identical, a second --config the same;
      a writer that drops "system" or the block fails the read-back compare
  C2  the read-back: x_direction (1, 1, 0), xy_direction (0, 1, 0) -> x' (0.707107, 0.707107, 0),
      y' (-0.707107, 0.707107, 0), z' (0, 0, 1); the held dofs in the system's letters (r, t, z;
      x', y', z'); names matched without regard to letter case, stored upper case (A4); b of a
      cylindrical system scaled (A3); the parallel threshold 1e-3 (A3)
  C3  every refusal of local_axes_options.BRANCHES: its own words at set-up (one test each, nothing
      written) AND its own id with the same message in `fea presolve-check` on a hand-written
      run_config.py; one --json child process
  C4  run.run on a run with local axes stops with the one line (exit 1, no solver file, no mesh read),
      on TET and HEX; the block alone and an entry alone (A4) each meet a refusal; the convergence
      study refuses such a base before any size is meshed (--sizes and --auto, both forms)
  C5  a configuration without local axes: nothing added to run_config.py or to the message

Run with:
    python -m unittest tests.test_local_axes_settings_g722a -v
"""

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import runpy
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
from solving import local_axes_options as lo
from solving import presolve_checks as pc
from tagging import fingerprint, run_record, setup_config, setup_run
from tests import _project_builder as beam
from tools import convergence, mesh_menu, presolve_check

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "g722a"

ENTRIES = {
    "FIXED_END": fingerprint.make_entry(2, [{"centroid": [0.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [-1.0, 0.0, 0.0]}]),
    "LOAD_FACE": fingerprint.make_entry(2, [{"centroid": [400.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [1.0, 0.0, 0.0]}]),
    "SIDE": fingerprint.make_entry(2, [{"centroid": [200.0, 0.0, 10.0], "size": 8000.0,
                                        "direction": [0.0, -1.0, 0.0]}]),
}
FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
RECT = {"type": "rectangular", "x_direction": [1, 1, 0], "xy_direction": [0, 1, 0]}
CYL = {"type": "cylindrical", "axis_point": [0, 10, 10], "axis_direction": [2, 0, 0]}
SIDE_R = {"target": "side", "dof": [1], "system": "bore"}             # letter case on purpose (A4, N-5)
PULL = {"target": "LOAD_FACE", "dof": [1], "value": 0.1, "system": "Frame"}
# C1: a rectangular and a cylindrical system, a support and a driven displacement, no load
GOOD = {"material": "ss304", "constraints": [FIX, SIDE_R, PULL], "loads": [],
        "local_axes": {"frame": RECT, "Bore": CYL}}
# C3: the base of the refusals (accepted itself): a support in the cylindrical system and one force
BASE = {"material": "ss304", "constraints": [FIX, SIDE_R], "loads": [FORCE],
        "local_axes": {"FRAME": RECT, "BORE": CYL}}
CENT = {"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}

# C1, C2: the hand values (written out; x' = (1, 1, 0) / sqrt 2, y' = (-1, 1, 0) / sqrt 2, z' = (0, 0, 1))
GOOD_BLOCK_TEXT = (
    'LOCAL_AXES = {\n'
    '    "FRAME": {"type": "rectangular", "x_direction": [1, 1, 0], "xy_direction": [0, 1, 0]},\n'
    '    "BORE": {"type": "cylindrical", "axis_point": [0, 10, 10], "axis_direction": [2, 0, 0]},\n'
    '}\n')
GOOD_ENTRY_LINES = (
    '    {"target": "SIDE", "dof": [1], "system": "BORE"},  # held in r (radial) only, local axes BORE\n'
    '    {"target": "LOAD_FACE", "dof": [1], "value": 0.1, "system": "FRAME"},  # prescribed displacement 0.1 mm '
    "in x', local axes FRAME\n")
GOOD_READBACK = [
    "Local axes FRAME (rectangular): x_direction (1, 1, 0), xy_direction (0, 1, 0) -> x' (0.707107, 0.707107, 0), "
    "y' (-0.707107, 0.707107, 0), z' (0, 0, 1)",
    "Local axes BORE (cylindrical): axis_point (0, 10, 10) mm, axis_direction (2, 0, 0) -> x' radial, y' "
    "tangential, z' axial along (1, 0, 0)",
    "Support SIDE (constraints[1]): held in r (radial) in local axes BORE",
    "Driven displacement LOAD_FACE (constraints[2]): prescribed 0.1 mm in x' in local axes FRAME",
    "fea run does not solve a run with local axes in this version (the solver input does not carry them yet).",
]
NAMES = (("local_axes", "LOCAL_AXES"), ("analysis", "ANALYSIS"), ("validation", "VALIDATION"),
         ("centrifugal", "CENTRIFUGAL"), ("curves", "CURVES"), ("history", "HISTORY"))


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


def hand_text(config: dict) -> str:
    """The run_config.py a configuration stands for, written by hand (not by the pipeline's writer)."""
    lines = [f"MATERIAL = {source(config['material'])}", f"CONSTRAINTS = {source(config['constraints'])}",
             f"LOADS = {source(config.get('loads', []))}"]
    lines += [f"{name} = {source(config[key])}" for key, name in NAMES if key in config]
    return "\n".join(lines) + "\n"


def changed(base: dict, **changes) -> dict:
    """A deep copy of `base` with `changes` on top; a change to ... removes the key."""
    found = copy.deepcopy(base)
    for key, value in changes.items():
        if value is ...:
            found.pop(key, None)
        else:
            found[key] = copy.deepcopy(value)
    return found


def systems(**replaced) -> dict:
    """BASE's block with the systems `replaced` ({NAME: spec})."""
    block = copy.deepcopy(BASE["local_axes"])
    block.update(copy.deepcopy(replaced))
    return block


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
    MESHER = "tet"

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g722a_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.project = self.make_project(self.tmp / self.MESHER, self.MESHER)

    def make_project(self, parent: Path, mesher: str) -> Path:
        project = parent / "projects" / PROJECT
        project_files.ensure_project_files(project)
        shutil.copy2(beam.step_file("beam"), project / "geometry" / beam.step_file("beam").name)
        write_hand_run(project, "r0", hand_text({"material": "ss304", "constraints": [FIX], "loads": [FORCE]}),
                       mesher=mesher)
        return project

    def write(self, run: str, config: dict, project: Path | None = None) -> Path:
        return setup_config.write_run_from_config(project or self.project, run, copy.deepcopy(config), notes=[])

    def refused(self, run: str, config: dict) -> list:
        """The problems of a configuration `fea setup --config` refuses; nothing was written."""
        before = listing(self.project)
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            self.write(run, config)
        self.assertEqual(listing(self.project), before)
        self.assertFalse(os.path.lexists(self.project / f".creating_{run}"), run)
        return raised.exception.problems

    def namespace(self, run: str, project: Path | None = None) -> dict:
        """run_config.py of a run read by runpy, not by the pipeline."""
        return runpy.run_path(str(run_layout.config_file(run_layout.run_root(project or self.project, run))))


# ------------------------------------------------------------------------------------- C1: written, re-read
class WrittenTests(_Fixture):
    def test_c1_written_on_tet_and_hex_re_read_and_byte_identical(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        texts = {}
        for mesher, project in (("tet", self.project), ("hex", hex_project)):
            with self.subTest(mesher):
                path = self.write("a1", GOOD, project)
                text = path.read_text(encoding="utf-8")
                texts[mesher] = text
                self.assertIn(GOOD_BLOCK_TEXT, text)
                self.assertIn(GOOD_ENTRY_LINES, text)
                space = self.namespace("a1", project)
                self.assertEqual(space["LOCAL_AXES"], {
                    "FRAME": {"type": "rectangular", "x_direction": [1.0, 1.0, 0.0], "xy_direction": [0.0, 1.0, 0.0]},
                    "BORE": {"type": "cylindrical", "axis_point": [0.0, 10.0, 10.0], "axis_direction": [2.0, 0.0, 0.0]}})
                self.assertEqual(space["CONSTRAINTS"], [
                    {"target": "FIXED_END", "dof": [1, 2, 3]}, {"target": "SIDE", "dof": [1], "system": "BORE"},
                    {"target": "LOAD_FACE", "dof": [1], "value": 0.1, "system": "FRAME"}])
                self.assertEqual(space["LOADS"], [])
                message = setup_config.written_message(path)
                self.assertEqual(message.splitlines()[1:], GOOD_READBACK)
                # the block comes after CENTRIFUGAL's place and before the analysis trailer: last but the docstring
                self.assertLess(text.index("LOADS = ["), text.index("LOCAL_AXES = {"))
        self.assertEqual(texts["tet"], texts["hex"])
        again = self.write("a2", GOOD).read_text(encoding="utf-8")
        self.assertEqual(again.replace(f"{PROJECT} - a2", f"{PROJECT} - a1"), texts["tet"])

    def test_c1_the_refusal_base_is_accepted(self):
        path = self.write("b1", BASE)
        self.assertEqual(self.namespace("b1")["CONSTRAINTS"][1], {"target": "SIDE", "dof": [1], "system": "BORE"})
        result = presolve_check.check_run(self.project, "b1")
        self.assertEqual((result["status"], result["failed_checks"]), (presolve_check.PASSED, []), result)
        self.assertIn("Support SIDE (constraints[1]): held in r (radial) in local axes BORE",
                      setup_config.written_message(path))

    def test_c1_a_writer_that_drops_the_system_or_the_block_fails_the_read_back(self):
        """The read-back compare carries LOCAL_AXES and "system": a writer that drops either is caught,
        and nothing is written."""
        real = setup_run._local_constraint_line

        def no_system(entry, local_axes):
            return real(entry, local_axes).replace(f', "system": "{entry["system"]}"', "")

        for label, patch in (("system", mock.patch.object(setup_run, "_local_constraint_line", no_system)),
                             ("block", mock.patch.object(setup_run, "local_axes_lines", lambda block: ["X = 1"]))):
            with self.subTest(label):
                before = listing(self.project)
                with patch, self.assertRaises(PipelineError) as raised:
                    self.write(f"w_{label}", GOOD)
                self.assertIn("does not read back", str(raised.exception))
                self.assertEqual(listing(self.project), before)


# ------------------------------------------------------------------------------------- C2: the module
class ModuleTests(unittest.TestCase):
    def test_c2_the_hand_frame_to_six_digits(self):
        options = lo.parse_local_axes({"frame": RECT})
        self.assertEqual(lo.describe_system(options.get("FRAME")),
                         "FRAME (rectangular): x_direction (1, 1, 0), xy_direction (0, 1, 0) -> x' (0.707107, "
                         "0.707107, 0), y' (-0.707107, 0.707107, 0), z' (0, 0, 1)")
        x, y, z = options.get("frame").rectangular_axes()
        half = math.sqrt(0.5)
        for got, want in zip((x, y, z), ((half, half, 0.0), (-half, half, 0.0), (0.0, 0.0, 1.0))):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_c2_held_dofs_in_the_systems_own_letters(self):
        options = lo.parse_local_axes({"F": RECT, "C": CYL})
        self.assertEqual(lo.held_words([1, 2, 3], options.get("C")), "r (radial), t (tangential), z (axial)")
        self.assertEqual(lo.held_words([2, 3], options.get("F")), "y', z'")
        self.assertEqual(lo.describe_entry({"target": "S", "dof": [2], "system": "c"}, options),
                         "held in t (tangential) in local axes C")
        self.assertEqual(lo.describe_entry({"target": "S", "dof": [3], "value": -0.05, "system": "f"}, options),
                         "prescribed -0.05 mm in z' in local axes F")

    def test_c2_names_match_without_letter_case_and_are_stored_upper_case(self):
        options = lo.parse_local_axes({"Bore_1": CYL})
        self.assertEqual([system.name for system in options.systems], ["BORE_1"])
        self.assertIs(options.get("bore_1"), options.get("BORE_1"))
        self.assertEqual(lo.parse_local_axes({"f": dict(RECT, type="RECTANGULAR")}).get("F").type, "rectangular")
        self.assertEqual([b for b, _ in lo.local_axes_problems(
            {"Bore": CYL}, constraints=[{"target": "S", "dof": [1], "system": "bORE"}])], [])

    def test_c2_the_cylindrical_b_is_scaled_a3(self):
        cases = (([0, 10, 10], [2, 0, 0], (10.0, 10.0, 10.0)),
                 ([0, 0, 0], [0, 0, 5], (0.0, 0.0, 1.0)),
                 ([-500, 3, 0], [0, 0.001, 0], (-500.0, 503.0, 0.0)),
                 ([0.25, 0, 0], [0, -3, 0], (0.25, -1.0, 0.0)))
        for point, direction, b in cases:
            with self.subTest(point=point):
                system = lo.parse_local_axes({"C": {"type": "cylindrical", "axis_point": point,
                                                    "axis_direction": direction}}).get("C")
                letter, a, got = system.calculix_points()
                self.assertEqual((letter, a), ("C", tuple(float(c) for c in point)))
                for g, w in zip(got, b):
                    self.assertAlmostEqual(g, w, delta=1e-12)
        # G7.2.2.c E2 (G7.2.2.b CRITIC_WORK N-1): a rectangular card carries the unit x' and y', no longer
        # the directions as entered (this literal was ("R", (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)) before G7.2.2.c)
        letter, a, b = lo.parse_local_axes({"F": RECT}).get("F").calculix_points()
        half = math.sqrt(0.5)
        self.assertEqual(letter, "R")
        for got, want in zip(a + b, (half, half, 0.0, -half, half, 0.0)):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_c2_the_parallel_threshold_is_1e_3_a3(self):
        def branches(xy):
            return [b for b, _ in lo.block_problems({"F": {"type": "rectangular", "x_direction": [1, 0, 0],
                                                           "xy_direction": xy}})]
        self.assertEqual(branches([1, 0.0009, 0]), ["directions_parallel"])     # sin about 9e-4
        self.assertEqual(branches([-3, 0, 0.0027]), ["directions_parallel"])    # antiparallel, sin about 9e-4
        self.assertEqual(branches([1, 0.0011, 0]), [])                          # sin about 1.1e-3
        self.assertEqual(branches([1, 1e-6, 0]), ["directions_parallel"])       # passes local_axes' 1e-9, not this

    def test_c2_the_axis_zero_is_relative_to_the_point_a3(self):
        def branches(point, direction):
            return [b for b, _ in lo.block_problems({"C": {"type": "cylindrical", "axis_point": point,
                                                           "axis_direction": direction}})]
        self.assertEqual(branches([1000, 0, 0], [1e-7, 0, 0]), ["axis_zero"])
        self.assertEqual(branches([1000, 0, 0], [1e-5, 0, 0]), [])
        self.assertEqual(branches([0, 0, 0], [1e-10, 0, 0]), ["axis_zero"])
        self.assertEqual(branches([0, 0, 0], [1e-8, 0, 0]), [])

    def test_c2_a_run_with_local_axes_is_the_block_or_any_entry_with_system_a4(self):
        self.assertFalse(lo.has_local_axes(None, [FIX], [FORCE]))
        self.assertTrue(lo.has_local_axes({}, [FIX], [FORCE]))
        self.assertTrue(lo.has_local_axes(None, [dict(FIX, system=None)], []))
        self.assertTrue(lo.has_local_axes(None, [FIX], [dict(FORCE, system="F")]))

    def test_c2_nothing_for_a_run_without_local_axes_and_any_value(self):
        for constraints, loads in (([FIX], [FORCE]), ("abc", None), ([1, None], [[2]]), (None, 5)):
            with self.subTest(constraints=constraints):
                self.assertEqual(lo.local_axes_problems(None, constraints=constraints, loads=loads,
                                                        analysis={"type": "modal", "modes": 3},
                                                        validation={"case": "x"}, centrifugal=CENT,
                                                        curves={}, history={}), [])

    def test_c2_branches_and_ids(self):
        self.assertEqual(len(lo.BRANCHES), len(set(lo.BRANCHES)))
        self.assertEqual(list(pc._LOCAL_AXES_IDS), list(lo.BRANCHES))
        self.assertEqual(list(pc._LOCAL_AXES_IDS.values()), [f"LOCAL_AXES_{b.upper()}" for b in lo.BRANCHES])
        ids = list(pc.ALL_CHECK_IDS)
        start = ids.index("CENTRIFUGAL_DIRECTION_ZERO") + 1
        self.assertEqual(ids[start:start + len(lo.BRANCHES)], list(pc._LOCAL_AXES_IDS.values()))
        self.assertTrue(all(dict(pc.CHECKS)[i] == pc.G722A for i in pc._LOCAL_AXES_IDS.values()))


# ------------------------------------------------------------------------------------- C3: every refusal
PLASTIC_HISTORY = {"curves": {"r": {"shape": "ramp", "end": 1}}, "history": {"duration": 1, "output_count": 4},
                   "loads": [dict(FORCE, curve="r")]}
# branch: (the configuration, the words its own message holds)
REFUSALS = {
    "not_dict": (changed(BASE, local_axes=[RECT]), "LOCAL_AXES in run_config.py must be a dictionary of named systems"),
    "empty": (changed(BASE, local_axes={}), "LOCAL_AXES holds no system"),
    "too_many": (changed(BASE, local_axes={f"S{i}": RECT for i in range(33)}),
                 "LOCAL_AXES holds 33 systems; at most 32 are accepted."),
    "name_invalid": (changed(BASE, local_axes=systems(**{"1FRAME": RECT})),
                     "LOCAL_AXES system name '1FRAME' is not valid"),
    "name_repeated": (changed(BASE, local_axes=systems(frame=RECT)),
                      "LOCAL_AXES names the system 'FRAME' more than once ('FRAME', 'frame')"),
    "system_not_dict": (changed(BASE, local_axes=systems(FRAME=[1, 0, 0])),
                        "LOCAL_AXES system 'FRAME' must be a dictionary with a \"type\""),
    "type_missing": (changed(BASE, local_axes=systems(FRAME={"x_direction": [1, 0, 0], "xy_direction": [0, 1, 0]})),
                     "LOCAL_AXES system 'FRAME' needs a \"type\""),
    "type_unknown": (changed(BASE, local_axes=systems(FRAME=dict(RECT, type="spherical"))),
                     "Spherical systems are not offered"),
    "unknown_key": (changed(BASE, local_axes=systems(FRAME=dict(RECT, origin=[0, 0, 0]))),
                    "LOCAL_AXES system 'FRAME' (rectangular) has unrecognised key(s): origin"),
    "key_missing": (changed(BASE, local_axes=systems(BORE={"type": "cylindrical", "axis_point": [0, 0, 0]})),
                    "LOCAL_AXES system 'BORE' (cylindrical) needs \"axis_direction\""),
    "vector_invalid": (changed(BASE, local_axes=systems(FRAME=dict(RECT, x_direction=[1, float("nan"), 0]))),
                       "LOCAL_AXES system 'FRAME': \"x_direction\" must be three finite numbers"),
    "direction_zero": (changed(BASE, local_axes=systems(FRAME=dict(RECT, xy_direction=[0, 0, 0]))),
                       "LOCAL_AXES system 'FRAME': \"xy_direction\" is the zero vector"),
    "directions_parallel": (changed(BASE, local_axes=systems(FRAME=dict(RECT, x_direction=[1, 0, 0],
                                                                        xy_direction=[2, 0.001, 0]))),
                            "\"x_direction\" and \"xy_direction\" are parallel"),
    "axis_zero": (changed(BASE, local_axes=systems(BORE=dict(CYL, axis_direction=[0, 0, 0]))),
                  "LOCAL_AXES system 'BORE': \"axis_direction\" is the zero vector"),
    "system_not_name": (changed(BASE, constraints=[FIX, dict(SIDE_R, system=5)]),
                        "constraints[1] (tag 'SIDE'): \"system\" must be the name of a system of LOCAL_AXES"),
    "system_unknown": (changed(BASE, constraints=[FIX, dict(SIDE_R, system="cone")]),
                       "constraints[1] (tag 'SIDE') names the system 'CONE', which LOCAL_AXES does not define "
                       "(defined: BORE, FRAME)"),
    "system_without_block": (changed(BASE, local_axes=...),
                             "constraints[1] (tag 'SIDE') names the system 'BORE', but the run has no LOCAL_AXES"),
    "force_with_system": (changed(BASE, loads=[dict(FORCE, system="FRAME")]),
                          "loads[0] (tag 'LOAD_FACE'): a force may not name a system of local axes"),
    "pressure_with_system": (changed(BASE, loads=[FORCE, {"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0,
                                                          "system": "FRAME"}]),
                             "loads[1] (tag 'LOAD_FACE'): a pressure may not name a system of local axes"),
    "tag_two_systems": (changed(BASE, constraints=[FIX, SIDE_R, {"target": "SIDE", "dof": [2], "system": "FRAME"}]),
                        "constraints[1] and constraints[2] put tag 'SIDE' in two systems of local axes "
                        "('BORE' and 'FRAME')"),
    "tag_mixed_global": (changed(BASE, constraints=[FIX, SIDE_R, {"target": "SIDE", "dof": [2]}]),
                         "constraints[1] holds tag 'SIDE' in local axes 'BORE' and constraints[2] holds it in "
                         "GLOBAL axes (dof [2])"),
    "force_on_local_tag": (changed(BASE, constraints=[FIX, dict(SIDE_R, target="LOAD_FACE")]),
                           "loads[0] puts a force on tag 'LOAD_FACE', which constraints[1] holds in local axes "
                           "'BORE'"),
    "with_modal": (changed(BASE, analysis={"type": "modal", "modes": 10}, loads=[]),
                   "A modal run with local axes is refused"),
    "with_buckling": (changed(BASE, analysis={"type": "buckling", "modes": 3}),
                      "A buckling run with local axes is refused"),
    "with_nlgeom": (changed(BASE, analysis={"nlgeom": True}),
                    "Large deflection (nlgeom) with local axes is refused"),
    "with_plasticity": (changed(BASE, material="benchmark_plastic", analysis={"plasticity": True}),
                        "Plasticity with local axes is refused"),
    "with_history": (changed(BASE, **PLASTIC_HISTORY), "A load history with local axes is refused"),
    "with_validation": (changed(BASE, validation={"case": "cantilever_end_load", "target": "LOAD_FACE"}),
                        "A validation case with local axes is refused"),
    "with_centrifugal": (changed(BASE, centrifugal=CENT), "A centrifugal load with local axes is refused"),
}


class RefusalTests(_Fixture):
    """C3: one test per branch (made below): its own words at set-up, nothing written; its own id, with
    the same message, in `fea presolve-check` on the configuration written by hand."""

    def check_branch(self, branch: str) -> None:
        config, words = REFUSALS[branch]
        problems = self.refused(f"x_{branch}", config)
        ours = [p for p in problems if p.startswith("local_axes: ") and words in p]
        self.assertEqual(len(ours), 1, problems)
        write_hand_run(self.project, f"h_{branch}", hand_text(config))
        result = presolve_check.check_run(self.project, f"h_{branch}")
        self.assertEqual(result["status"], presolve_check.FAILED, result)
        found = [c for c in result["failed_checks"] if c["id"] == pc._LOCAL_AXES_IDS[branch]]
        self.assertEqual(len(found), 1, result["failed_checks"])
        self.assertEqual(found[0]["message"], ours[0][len("local_axes: "):])
        self.assertEqual(found[0]["owner_feature"], pc.G722A)
        # the branch is the one the rule module names for this message
        named = [b for b, m in lo.local_axes_problems(
            config.get("local_axes"), constraints=config.get("constraints"), loads=config.get("loads"),
            analysis=config.get("analysis"), validation=config.get("validation"),
            centrifugal=config.get("centrifugal"), curves=config.get("curves"), history=config.get("history"))
            if words in m]
        self.assertEqual(named, [branch])

    def test_c3_every_branch_has_a_case(self):
        self.assertEqual(sorted(REFUSALS), sorted(lo.BRANCHES))

    def test_c3_null_block_refused_at_set_up(self):
        problems = self.refused("x_null", changed(BASE, local_axes=None, constraints=[FIX]))
        self.assertIn("local_axes is null", problems[0])

    def test_c3_presolve_check_json_child(self):
        write_hand_run(self.project, "j_bad", hand_text(REFUSALS["directions_parallel"][0]))
        write_hand_run(self.project, "j_good", hand_text(BASE))
        env = {**os.environ, "FEA_NO_GUI": "1"}
        for run, code, status, expected in (("j_bad", 1, presolve_check.FAILED, ["LOCAL_AXES_DIRECTIONS_PARALLEL"]),
                                            ("j_good", 0, presolve_check.PASSED, [])):
            with self.subTest(run):
                done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(self.project), run, "--json"],
                                      cwd=str(ROOT), capture_output=True, text=True, timeout=120, env=env)
                body = json.loads(done.stdout)
                self.assertEqual((done.returncode, body["status"]), (code, status), done.stderr)
                self.assertEqual([c["id"] for c in body["failed_checks"]], expected)


def _branch_test(branch):
    def test(self):
        self.check_branch(branch)
    test.__doc__ = f"C3: the refusal {branch} at set-up and as LOCAL_AXES_{branch.upper()}."
    return test


for _branch in lo.BRANCHES:
    setattr(RefusalTests, f"test_c3_{_branch}", _branch_test(_branch))


# ------------------------------------------------------------------------------------- C4: the stop
class StopTests(_Fixture):
    def run_record(self, run: str, project: Path | None = None) -> tuple[Exception, dict]:
        record: dict = {}
        with no_mesh(), mock.patch.object(run_module, "setup_logging"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                run_module.run(project or self.project, run, record=record)
        return raised.exception, record

    def assert_not_solved(self, run: str, project: Path | None = None) -> None:
        run_dir = run_layout.run_root(project or self.project, run)
        self.assertEqual([p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta")], [])
        self.assertFalse(run_layout.mesh_file(run_dir).exists())

    def test_c4_run_run_stops_with_the_one_line_on_tet_and_hex(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        for mesher, project in (("tet", self.project), ("hex", hex_project)):
            with self.subTest(mesher):
                run_dir = self.write("a1", GOOD, project).parent
                mesh_run_state.save_state(run_dir, mesher, 10.0, {"stand_in": True})
                error, record = self.run_record("a1", project)
                self.assertNotIsInstance(error, pc.PresolveRefusal)
                self.assertEqual(str(error), lo.NOT_BUILT_TEXT)
                self.assertEqual(len(lo.NOT_BUILT_TEXT.splitlines()), 1)
                self.assertNotIn("G7.", lo.NOT_BUILT_TEXT)
                self.assertEqual(record.get("exit_code"), 1)
                self.assert_not_solved("a1", project)
                summary = Path(record["_summary_path"]).read_text(encoding="utf-8")
                self.assertIn(lo.NOT_BUILT_TEXT, summary)
                self.assertIn("Analysis type : static with local axes (not solved in this version)", summary)
                self.assertIn("Local axes     : " + GOOD_READBACK[0][len("Local axes "):]
                              + " (not solved in this version)", summary)
                self.assertIn("  SIDE: dof [1] - held in r (radial) in local axes BORE", summary)
                self.assertIn("  LOAD_FACE: dof [1] - prescribed 0.1 mm in x' in local axes FRAME", summary)
                self.assertIn("  FIXED_END: dof [1, 2, 3]\n", summary)

    def test_c4_the_block_alone_stops(self):
        config = {"material": "ss304", "constraints": [FIX], "loads": [FORCE], "local_axes": {"FRAME": RECT}}
        write_hand_run(self.project, "blk", hand_text(config), mesher="tet")
        error, record = self.run_record("blk")
        self.assertEqual(str(error), lo.NOT_BUILT_TEXT)
        self.assertEqual(record.get("exit_code"), 1)
        self.assert_not_solved("blk")

    def test_c4_an_entry_alone_is_refused_before_the_stop(self):
        config = {"material": "ss304", "constraints": [FIX, dict(SIDE_R, system="BORE")], "loads": [FORCE]}
        write_hand_run(self.project, "ent", hand_text(config), mesher="tet")
        error, record = self.run_record("ent")
        self.assertIsInstance(error, pc.PresolveRefusal)
        self.assertEqual(error.check_id, "LOCAL_AXES_SYSTEM_WITHOUT_BLOCK")
        self.assertEqual(record.get("exit_code"), 1)
        self.assert_not_solved("ent")

    def test_c4_the_convergence_study_is_refused_before_any_mesh(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        auto = convergence.parse_auto(True, False, False, None, None)
        forms = (("block", hand_text(BASE)),
                 ("entry", hand_text(changed(BASE, local_axes=...))))
        for mesher, project in (("tet", self.project), ("hex", hex_project)):
            for form, text in forms:
                write_hand_run(project, f"base_{form}", text, mesher=mesher)
                for label, sizes, given in (("--sizes", [10.0, 8.0], None), ("--auto", [], auto)):
                    with self.subTest(mesher=mesher, form=form, door=label):
                        before = listing(project)
                        with no_mesh(), self.assertRaises(convergence.StudyRefused) as raised:
                            convergence.run_convergence_study(project, f"base_{form}", sizes, auto=given)
                        self.assertEqual(str(raised.exception), lo.study_line(f"{PROJECT}/base_{form}"))
                        self.assertEqual(listing(project), before)
                        self.assertFalse(run_layout.studies_dir(run_layout.run_root(project, f"base_{form}")).exists())
        self.assertFalse(lo.run_has_local_axes(run_layout.run_root(self.project, "r0")))


# ------------------------------------------------------------------------------------- C5: unchanged without
class UnchangedTests(_Fixture):
    def test_c5_a_configuration_without_local_axes_is_written_as_before(self):
        plain = {"material": "ss304", "constraints": [FIX], "loads": [FORCE]}
        valued = {"material": "ss304", "constraints": [FIX, {"target": "LOAD_FACE", "dof": [1], "value": 0.1}],
                  "loads": []}
        gravity = {"material": "ss304", "constraints": [FIX], "gravity": {"direction": [0, -1, 0]}}
        for label, config in (("plain", plain), ("valued", valued), ("gravity", gravity)):
            with self.subTest(label):
                path = self.write(f"u_{label}", config)
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("LOCAL_AXES", text)
                self.assertNotIn('"system"', text)
                self.assertNotIn("Local axes", setup_config.written_message(path))
                norm = setup_config._normalised(config)
                self.assertIsNone(norm["local_axes"])
                self.assertEqual(text, setup_run.render_config(
                    material="ss304", constraints=norm["constraints"], loads=norm["loads"], project=PROJECT,
                    run_name=f"u_{label}", gravity=config.get("gravity")))


if __name__ == "__main__":
    unittest.main()
