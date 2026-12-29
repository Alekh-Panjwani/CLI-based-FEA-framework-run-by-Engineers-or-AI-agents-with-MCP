"""G7.1.2.a: the run settings of a centrifugal load (solving/centrifugal_options.py and its doors).

Driven in process, with two child processes (`python -m tools.presolve_check --json` and `python run.py`);
nothing is meshed or solved and no mesh is built. Each project is a skeleton (core.project_files) with the
beam STEP file copied in (run.py looks for one) and one run r0 whose tag manifest is written from hand-made
entries (tagging.fingerprint.save_manifest), so the "replicate" tags of `fea setup --config` come from it.
The TET and the HEX project differ only by the stand-in mesh record of their runs
(meshing.mesh_run_state.save_state, mesher type "tet" or "hex"); the settings read no mesh. Wherever a door
could reach a mesh, the mesh record reader and the mesh builders of tools/mesh_menu.py are patched to raise.

Rows (PLAN.md U1-U8 with PLAN_AMENDMENT_A A1-A10; the cases A1-A6, X1-X15, MF1, MF2 of PLAN_CASES.md):
  U1  omega_rad_s and omega_squared against the hand values (1e-12 relative); the must-fail of done_test (3):
      3000 fed as rad/s is not 100 pi (A7)
  U2  each refusal at set-up, nothing written, its own words; the same block hand-written into run_config.py
      under its own CENTRIFUGAL_* id of `fea presolve-check` (X1-X11, X13, X14, A6 of the amendment)
  U3  unit_direction: the hand vectors, X12, the sign kept
  U4  A1-A6 written on the TET and the HEX project: run_config.py re-read by runpy, the read-back message
      against the hand values, TET and HEX byte-identical, a second --config byte-identical; no `loads` key
      and `"loads": []` both accepted (done_test 5, A5)
  U5  a writer that drops or changes the block fails the read-back compare (MF2)
  U6  presolve-check --json: A1 passes; an X row gives its id
  U7  run.run stops with the one line, exit_code 1, no .inp, no mesh read; `python run.py` the same; the
      convergence study refused before any mesh (--sizes and --auto) on the TET and the HEX base; X15
  U8  a configuration without the block: nothing added to run_config.py or the message

Run with:
    python -m unittest tests.test_centrifugal_settings_g712a -v
"""

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import re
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
from core.materials import material_loader
from meshing import mesh_run_state
from solving import centrifugal_options as co
from solving import presolve_checks as pc
from tagging import fingerprint, run_record, setup_config, setup_run
from tests import _project_builder as beam
from tools import convergence, mesh_menu, presolve_check

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "g712a"
TOL = 1e-12

ENTRIES = {
    "FIXED_END": fingerprint.make_entry(2, [{"centroid": [0.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [-1.0, 0.0, 0.0]}]),
    "LOAD_FACE": fingerprint.make_entry(2, [{"centroid": [400.0, 10.0, 10.0], "size": 400.0,
                                             "direction": [1.0, 0.0, 0.0]}]),
}
FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}
BASE_TEXT = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
             'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')

# The hand values of PLAN_CASES.md ("Expected values"): written out, never computed here from math.pi.
HAND = {
    #       material      speed  unit     point              direction    omega              omega^2            unit direction                                         density
    "a1": ("ss304", 3000, "rpm", [0, 10, 10], [0, 0, 1], 314.159265358979, 98696.0440108936, (0.0, 0.0, 1.0), 7.9e-9),
    "a2": ("ss304", 50, "Hz", [0, 10, 10], [0, 0, -5], 314.159265358979, 98696.0440108936, (0.0, 0.0, -1.0), 7.9e-9),
    "a3": ("le10_steel", 1500, "rpm", [0, 10, 10], [0, 2, 0], 157.079632679490, 24674.0110027234, (0.0, 1.0, 0.0),
           7.8e-9),
    "a4": ("ss304", 100, "rad/s", [-5, 2.5, 1000], [1, 2, 2], 100.0, 10000.0,
           (0.333333333333333, 0.666666666666667, 0.666666666666667), 7.9e-9),
    "a5": ("ss304", 60, "rpm", [0, 0, 0], [3, 4, 0], 6.28318530717959, 39.4784176043574, (0.6, 0.8, 0.0), 7.9e-9),
    "a6": ("ss304", 1, "Hz", [0, 0, 0], [3, 4, 0], 6.28318530717959, 39.4784176043574, (0.6, 0.8, 0.0), 7.9e-9),
}
CENT = {"speed": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}
BIG = 10 ** 400        # a JSON integer of 401 digits: too large for a float


def close(got: float, want: float, tol: float = TOL) -> bool:
    return abs(got - want) <= tol * max(abs(want), 1.0)


def block(*dropped, **changes) -> dict:
    """CENT (A1) without the keys `dropped`, with `changes` on top."""
    found = {key: value for key, value in CENT.items() if key not in dropped}
    found.update(changes)
    return copy.deepcopy(found)


def config_of(name: str) -> dict:
    """The set-up configuration of a case of HAND: supports and the block, no `loads` key."""
    material, speed, unit, point, direction = HAND[name][:5]
    return {"material": material, "constraints": [FIX],
            "centrifugal": {"speed": speed, "unit": unit, "axis_point": point, "axis_direction": direction}}


def cent_config(spec, **changes) -> dict:
    """A1's configuration with the block replaced by `spec` (the key left out when `spec` is ...)."""
    config = {"material": "ss304", "constraints": [FIX]}
    if spec is not ...:
        config["centrifugal"] = copy.deepcopy(spec)
    config.update(changes)
    return config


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


def hand_text(spec, extra: str = "") -> str:
    """A hand-written run_config.py: BASE_TEXT, CENTRIFUGAL = spec, then `extra`."""
    return BASE_TEXT + f"CENTRIFUGAL = {source(spec)}\n" + extra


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


def numbers(text: str) -> list[float]:
    return [float(item) for item in re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)]


HEAD = re.compile(r"^Centrifugal load \(whole part\): speed (\S+) (\S+) -> omega (\S+) rad/s, omega\^2 (\S+) "
                  r"\(rad/s\)\^2$")


class _Fixture(unittest.TestCase):
    maxDiff = None
    MESHER = "tet"

    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="g712a_")
        self.addCleanup(holder.cleanup)
        self.tmp = Path(os.path.realpath(holder.name))
        self.project = self.make_project(self.tmp / self.MESHER, self.MESHER)

    def make_project(self, parent: Path, mesher: str) -> Path:
        project = parent / "projects" / PROJECT
        project_files.ensure_project_files(project)
        shutil.copy2(beam.step_file("beam"), project / "geometry" / beam.step_file("beam").name)
        write_hand_run(project, "r0", BASE_TEXT, mesher=mesher)
        return project

    def write(self, run: str, config: dict, project: Path | None = None) -> Path:
        return setup_config.write_run_from_config(project or self.project, run, config, notes=[])

    def refused(self, run: str, config: dict) -> list:
        """The problems of a configuration `fea setup --config` refuses; nothing was written."""
        before = listing(self.project)
        with self.assertRaises(setup_config.ConfigRefused) as raised:
            self.write(run, config)
        self.assertEqual(listing(self.project), before)
        self.assertFalse(os.path.lexists(self.project / f".creating_{run}"), run)
        return raised.exception.problems

    def failed_ids(self, run: str, spec, extra: str = "") -> list:
        """The ids of the failed checks of `fea presolve-check` (tools.presolve_check.check_run) on a
        hand-written run_config.py with CENTRIFUGAL = spec."""
        write_hand_run(self.project, run, hand_text(spec, extra))
        result = presolve_check.check_run(self.project, run)
        self.assertEqual(result["status"], presolve_check.FAILED, result)
        return [check["id"] for check in result["failed_checks"]]

    def namespace(self, run: str) -> dict:
        """run_config.py of a run read by runpy, not by the pipeline."""
        return runpy.run_path(str(run_layout.config_file(run_layout.run_root(self.project, run))))


def _raise(*args, **kwargs):
    raise AssertionError("a mesh was read or built")


@contextlib.contextmanager
def no_mesh():
    """The mesh record reader and the two mesh builders patched to raise."""
    with mock.patch.object(mesh_run_state, "load_state", _raise), \
            mock.patch.object(mesh_menu, "build_run_mesh", _raise), \
            mock.patch.object(mesh_menu, "build_run_hex_mesh", _raise):
        yield


# ------------------------------------------------------------------------------------- U1, U3: the module
class ConversionTests(unittest.TestCase):
    def test_u1_omega_against_the_hand_values(self):
        for name, row in HAND.items():
            speed, unit, omega, square = row[1], row[2], row[5], row[6]
            with self.subTest(name):
                self.assertTrue(close(co.omega_rad_s(speed, unit), omega), co.omega_rad_s(speed, unit))
                self.assertTrue(close(co.omega_squared(speed, unit), square), co.omega_squared(speed, unit))
        # 3000 rpm and 50 Hz each give 100 pi and 10^4 pi^2 (done_test 3)
        for speed, unit in ((3000, "rpm"), (50, "Hz")):
            self.assertTrue(close(co.omega_rad_s(speed, unit), 314.159265358979))
            self.assertTrue(close(co.omega_squared(speed, unit), 98696.0440108936))

    def test_u1_must_fail_rpm_fed_as_rad_s(self):
        """Done_test (3), A7: a test that fed 3000 rpm as rad/s would fail: omega is then 3000, 9.55
        times 100 pi, far outside 1e-12."""
        wrong = co.omega_rad_s(3000, "rad/s")
        self.assertEqual(wrong, 3000.0)
        self.assertFalse(close(wrong, 314.159265358979))
        self.assertGreater(wrong / 314.159265358979, 9.0)
        self.assertFalse(close(co.omega_rad_s(50, "rad/s"), 314.159265358979))
        self.assertFalse(close(co.omega_rad_s(3000, "Hz"), 314.159265358979))

    def test_u1_units_any_letter_case_written_canonical(self):
        for word, unit in (("rpm", "rpm"), ("RPM", "rpm"), ("Rpm", "rpm"), ("rad/s", "rad/s"), ("RAD/S", "rad/s"),
                           ("Rad/S", "rad/s"), ("Hz", "Hz"), ("hz", "Hz"), ("HZ", "Hz")):
            self.assertEqual(co.canonical_unit(word), unit, word)
        for word in ("m/s", "", "rad", "rev/min", " rpm", "rpm ", 1, None, ["rpm"]):
            self.assertIsNone(co.canonical_unit(word), word)
        self.assertEqual(co.UNITS, ("rpm", "rad/s", "Hz"))
        with self.assertRaises(PipelineError):
            co.omega_rad_s(3000, "m/s")

    def test_u3_unit_direction(self):
        for name, row in HAND.items():
            with self.subTest(name):
                got = co.unit_direction(row[4])
                for a, b in zip(got, row[7]):
                    self.assertLessEqual(abs(a - b), TOL)
                self.assertLessEqual(abs(math.sqrt(sum(c * c for c in got)) - 1.0), TOL)
        # X12: no overflow, no underflow, never inf, NaN or a zero vector
        big = co.unit_direction([1e200, 1e200, 0])
        for a, b in zip(big, (0.707106781186548, 0.707106781186548, 0.0)):
            self.assertLessEqual(abs(a - b), TOL)
        self.assertEqual(co.unit_direction([1e-200, 0, 0]), (1.0, 0.0, 0.0))
        self.assertEqual(co.unit_direction([5e-324, 0, 0]), (1.0, 0.0, 0.0))
        # the sign is kept; no -0.0 is given
        self.assertEqual(co.unit_direction([0, 0, -5]), (0.0, 0.0, -1.0))
        self.assertEqual(str(co.unit_direction([-0.0, 0, -5])[0]), "0.0")
        for bad in ([0, 0, 0], [0, 0], [float("nan"), 0, 1], [float("inf"), 0, 0], "z", [True, 0, 0], [BIG, 0, 0]):
            with self.assertRaises(PipelineError):
                co.unit_direction(bad)

    def test_parse_and_the_options(self):
        options = co.parse_centrifugal(block(unit="RPM"))
        self.assertEqual(options, co.CentrifugalOptions(3000.0, "rpm", (0.0, 10.0, 10.0), (0.0, 0.0, 1.0)))
        self.assertTrue(close(options.omega, 314.159265358979))
        self.assertEqual(options.block(), {"speed": 3000.0, "unit": "rpm", "axis_point": [0.0, 10.0, 10.0],
                                           "axis_direction": [0.0, 0.0, 1.0]})
        self.assertIsNone(co.parse_centrifugal(None))
        with self.assertRaises(PipelineError):
            co.parse_centrifugal(block("unit"))


# ------------------------------------------------------------------------------------- U2: refusals
# (label, block or ... for null at set-up, branch, words that its message holds)
ROWS = (
    ("X1 unknown key", block(rpm=3000), "unknown_key", ("CENTRIFUGAL has unrecognised key(s): rpm",
                                                         "Allowed keys: axis_direction, axis_point, speed, unit")),
    ("X2 a number", 3000, "not_dict", ("must be a dictionary", "one centrifugal load per run", "got 3000")),
    ("X14 a list of two", [CENT, CENT], "not_dict", ("must be a dictionary", "one centrifugal load per run")),
    ("X3 speed missing", block("speed"), "speed_missing", ("needs a 'speed'", "never defaulted")),
    ("X4 speed 0", block(speed=0), "speed_invalid", ("'speed' must be a finite number greater than zero, got 0",)),
    ("X4 speed -0.0", block(speed=-0.0), "speed_invalid", ("greater than zero, got -0.0",)),
    ("X4 speed -3000", block(speed=-3000), "speed_invalid", ("greater than zero, got -3000",)),
    ("X5 speed NaN", block(speed=float("nan")), "speed_invalid", ("finite number", "got nan")),
    ("X5 speed Infinity", block(speed=float("inf")), "speed_invalid", ("finite number", "got inf")),
    ("X5 speed -Infinity", block(speed=float("-inf")), "speed_invalid", ("finite number", "got -inf")),
    ("X6 speed a text", block(speed="3000"), "speed_invalid", ("finite number", "got '3000'")),
    ("X6 speed true", block(speed=True), "speed_invalid", ("finite number", "got True")),
    ("A6 speed of 401 digits", block(speed=BIG), "speed_invalid", ("finite number", "(401 characters)")),
    ("X7 omega^2 not finite", block(speed=1e200, unit="rad/s"), "omega_too_large",
     ("'speed' 1e+200 rad/s is too large", "omega^2", "not a finite number")),
    ("A6 omega^2 zero", block(speed=1e-200), "omega_too_small",
     ("'speed' 1e-200 rpm is too small", "comes out as 0", "the load would be zero")),
    ("X8 unit missing", block("unit"), "unit_missing", ("needs a 'unit'", "rpm, rad/s, Hz", "never defaulted",
                                                       "2 pi or 60")),
    ("X9 unit m/s", block(unit="m/s"), "unit_unknown", ("'unit' must be one of rpm, rad/s, Hz", "got 'm/s'")),
    ("X9 unit empty", block(unit=""), "unit_unknown", ("must be one of rpm, rad/s, Hz", "got ''")),
    ("X9 unit rad", block(unit="rad"), "unit_unknown", ("must be one of rpm, rad/s, Hz", "got 'rad'")),
    ("X10 point missing", block("axis_point"), "point_missing", ("needs an 'axis_point' [x, y, z] in mm",)),
    ("X10 point of two", block(axis_point=[0, 10]), "point_invalid",
     ("'axis_point' must be a list of three finite numbers [x, y, z] in mm, got [0, 10]",)),
    ("X10 point of four", block(axis_point=[0, 10, 10, 0]), "point_invalid", ("got [0, 10, 10, 0]",)),
    ("X10 point a text", block(axis_point="0,10,10"), "point_invalid", ("got '0,10,10'",)),
    ("X10 point NaN", block(axis_point=[0, float("nan"), 10]), "point_invalid", ("three finite numbers",)),
    ("X10 point Infinity", block(axis_point=[0, float("inf"), 10]), "point_invalid", ("three finite numbers",)),
    ("X10 point true", block(axis_point=[True, 10, 10]), "point_invalid", ("got [True, 10, 10]",)),
    ("A6 point of 401 digits", block(axis_point=[BIG, 10, 10]), "point_invalid", ("three finite numbers",)),
    ("X11 direction missing", block("axis_direction"), "direction_missing", ("needs an 'axis_direction' [a, b, c]",)),
    ("X11 direction zero", block(axis_direction=[0, 0, 0]), "direction_zero", ("is the zero vector",)),
    ("X11 direction of two", block(axis_direction=[0, 0]), "direction_invalid",
     ("'axis_direction' must be a list of three finite numbers [a, b, c], got [0, 0]",)),
    ("X11 direction NaN", block(axis_direction=[float("nan"), 0, 1]), "direction_invalid", ("three finite numbers",)),
    ("X11 direction Infinity", block(axis_direction=[float("inf"), 0, 0]), "direction_invalid",
     ("three finite numbers",)),
    ("X11 direction a text", block(axis_direction="z"), "direction_invalid", ("got 'z'",)),
    ("A6 direction of 401 digits", block(axis_direction=[0, 0, BIG]), "direction_invalid", ("three finite numbers",)),
)


class RefusalTests(_Fixture):
    def test_u2_the_rule_gives_one_branch_with_its_words(self):
        for label, spec, branch, words in ROWS:
            with self.subTest(label):
                found = co.centrifugal_problems(spec)
                self.assertEqual([b for b, _ in found], [branch], found)
                for word in words:
                    self.assertIn(word, found[0][1])
        # every branch has a row, and each branch has a message of its own
        self.assertEqual({row[2] for row in ROWS}, set(co.BRANCHES))
        first = {}
        for _, spec, branch, _ in ROWS:
            first.setdefault(branch, co.centrifugal_problems(spec)[0][1])
        self.assertEqual(len(set(first.values())), len(co.BRANCHES))

    def test_u2_x1_with_the_speed_also_missing_lists_both(self):
        spec = {"rpm": 3000, "unit": "rpm", "axis_point": [0, 10, 10], "axis_direction": [0, 0, 1]}
        self.assertEqual([b for b, _ in co.centrifugal_problems(spec)], ["unknown_key", "speed_missing"])

    def test_u2_refused_at_setup_nothing_written(self):
        for label, spec, branch, words in ROWS:
            with self.subTest(label):
                problems = self.refused("x", cent_config(spec))
                hits = [p for p in problems if p.startswith("centrifugal: ") and all(w in p for w in words)]
                self.assertEqual(len(hits), 1, problems)
                self.assertEqual(len(problems), 1, problems)

    def test_u2_x2_null_at_setup(self):
        problems = self.refused("x", cent_config(None))
        self.assertEqual(problems, ['centrifugal is null: give {"speed": S, "unit": "rpm", "axis_point": [x, y, z], '
                                    '"axis_direction": [a, b, c]} or remove the key.'])

    def test_u2_x9_any_letter_case_accepted(self):
        for word, unit in (("RPM", "rpm"), ("Rad/S", "rad/s"), ("hz", "Hz")):
            with self.subTest(word):
                path = self.write(f"u_{unit.replace('/', '_')}", cent_config(block(unit=word)))
                self.assertIn(f'"unit": "{unit}"', path.read_text(encoding="utf-8"))

    def test_u2_x13_material_without_density(self):
        """X13 (A8): the loaded material is patched to have no density; no library file is changed."""
        without = copy.deepcopy(material_loader.load_material("ss304"))
        without.pop("density")
        with mock.patch.object(setup_config.material_loader, "load_material", return_value=without):
            problems = self.refused("x", cent_config(CENT))
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(problems[0].startswith("The centrifugal load needs the material's density: "), problems)
        self.assertIn("has no density", problems[0])
        self.assertNotIn("gravity runs only", problems[0])
        with mock.patch.object(pc.material_loader, "load_material", return_value=without):
            self.assertEqual(self.failed_ids("x13", CENT), ["CENTRIFUGAL_MATERIAL_DENSITY"])

    def test_u2_each_row_hand_written_has_its_own_presolve_id(self):
        for at, (label, spec, branch, _) in enumerate(ROWS):
            with self.subTest(label):
                self.assertEqual(self.failed_ids(f"p{at}", spec), [pc._CENTRIFUGAL_IDS[branch]])

    def test_u2_the_ids_are_the_branches(self):
        self.assertEqual(set(pc._CENTRIFUGAL_IDS), set(co.BRANCHES))
        for check_id in [*pc._CENTRIFUGAL_IDS.values(), "CENTRIFUGAL_MATERIAL_DENSITY"]:
            self.assertEqual(dict(pc.CHECKS)[check_id], pc.G712A)


# ------------------------------------------------------------------------------------- U4: written runs
class WrittenRunTests(_Fixture):
    def assert_readback(self, lines: list[str], name: str) -> None:
        material, speed, unit, point, _, omega, square, direction, density = HAND[name]
        self.assertEqual(len(lines), 4, lines)
        head, axis, mass, stop = lines
        found = HEAD.match(head)
        self.assertIsNotNone(found, head)
        self.assertEqual(found.group(1, 2), (str(speed), unit))         # the speed as entered
        self.assertTrue(close(float(found.group(3)), omega, 1e-11), head)     # 12 significant digits printed
        self.assertTrue(close(float(found.group(4)), square, 1e-11), head)
        point_text, direction_text = axis.split(" mm, unit direction ")
        self.assertTrue(point_text.startswith("Rotation axis: through ("), axis)
        self.assertEqual(numbers(point_text), [float(c) for c in point])
        for a, b in zip(numbers(direction_text), direction):
            self.assertLessEqual(abs(a - b), 1e-11, axis)
        self.assertTrue(mass.startswith(f"Density of {material}: ") and mass.endswith(" tonne/mm^3"), mass)
        self.assertEqual(float(mass.split(": ")[1].split(" ")[0]), density)
        self.assertEqual(stop, "fea run does not solve a run with a centrifugal load in this version (the solver "
                               "input does not carry it yet).")

    def test_u4_a1_to_a6_on_tet_and_hex(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        for name in HAND:
            with self.subTest(name):
                texts, messages = {}, {}
                for mesher, project in (("tet", self.project), ("hex", hex_project)):
                    path = self.write(name, config_of(name), project)
                    texts[mesher] = path.read_bytes()
                    run_dir = path.parent
                    self.assertTrue(run_layout.record_file(run_dir).is_file())
                    self.assertNotIn("centrifugal", run_layout.record_file(run_dir).read_text(encoding="utf-8").lower())
                    space = runpy.run_path(str(path))
                    _, speed, unit, point, direction = HAND[name][:5]
                    self.assertEqual(space["CENTRIFUGAL"], {"speed": speed, "unit": unit, "axis_point": point,
                                                            "axis_direction": direction})
                    self.assertEqual(space["LOADS"], [])
                    options = co.parse_centrifugal(space["CENTRIFUGAL"])
                    self.assertTrue(close(options.omega, HAND[name][5]))
                    self.assertTrue(close(options.omega_squared, HAND[name][6]))
                    message = setup_config.written_message(path).splitlines()
                    self.assertEqual(message[0], f"Written: {path}")
                    self.assert_readback(message[1:], name)
                    messages[mesher] = message[1:]
                    self.assertEqual(presolve_check.check_run(project, name)["status"], presolve_check.PASSED)
                self.assertEqual(texts["tet"], texts["hex"])         # the settings have no mesh branch
                self.assertEqual(messages["tet"], messages["hex"])

    def test_u4_a_second_config_writes_the_same_bytes(self):
        first = self.write("again", config_of("a4")).read_bytes()
        shutil.rmtree(run_layout.run_root(self.project, "again"))
        self.assertEqual(self.write("again", config_of("a4")).read_bytes(), first)

    def test_u4_loads_absent_or_empty_accepted_and_written_empty(self):
        for label, extra in (("absent", {}), ("empty", {"loads": []})):
            with self.subTest(label):
                path = self.write(f"l_{label}", {**config_of("a1"), **extra})
                self.assertEqual(runpy.run_path(str(path))["LOADS"], [])
        # with a force too
        path = self.write("l_force", {**config_of("a1"), "loads": [FORCE]})
        self.assertEqual(len(runpy.run_path(str(path))["LOADS"]), 1)
        # neither a load nor the block: still refused with the no-load text
        problems = self.refused("l_none", {"material": "ss304", "constraints": [FIX], "loads": []})
        self.assertTrue(any("defines no loads" in p for p in problems), problems)

    def test_u4_the_json_door_carries_the_read_back(self):
        source_file = self.tmp / "a1.json"
        source_file.write_text(json.dumps(config_of("a1")), encoding="utf-8")
        body = setup_run.config_json_body([str(self.project), "a1j", "--config", str(source_file), "--json"])
        self.assertEqual(body["status"], "written", body)
        self.assert_readback(body["message"].splitlines()[1:], "a1")

    def test_u8_a_configuration_without_the_block_adds_nothing(self):
        for label, config in (("static", {"material": "ss304", "constraints": [FIX], "loads": [FORCE]}),
                              ("gravity", {"material": "ss304", "constraints": [FIX],
                                           "gravity": {"direction": [0, -1, 0], "g": 9810}})):
            with self.subTest(label):
                path = self.write(f"k0_{label}", config)
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("CENTRIFUGAL", text)
                self.assertNotIn("Centrifugal", setup_config.written_message(path))
                norm = setup_config._normalised(config)
                self.assertIsNone(norm["centrifugal"])
                self.assertEqual(text, setup_run.render_config(
                    material="ss304", constraints=norm["constraints"], loads=norm["loads"], project=PROJECT,
                    run_name=f"k0_{label}", gravity=config.get("gravity")))


# ------------------------------------------------------------------------------------- U5: read-back
class ReadBackTests(_Fixture):
    def test_u5_a_writer_that_drops_or_changes_the_block_fails(self):
        real = setup_run.centrifugal_lines
        changed = co.CentrifugalOptions(3000.0, "rad/s", (0.0, 10.0, 10.0), (0.0, 0.0, 1.0))
        moved = co.CentrifugalOptions(3000.0, "rpm", (0.0, 10.0, 0.0), (0.0, 0.0, 1.0))
        writers = (("dropped", lambda options: []),
                   ("unit as rad/s", lambda options: real(changed)),
                   ("point [0, 10, 0]", lambda options: real(moved)))
        for label, writer in writers:
            with self.subTest(label):
                with mock.patch.object(setup_run, "centrifugal_lines", writer):
                    before = listing(self.project)
                    with self.assertRaises(PipelineError) as raised:
                        self.write("mf2", config_of("a1"))
                    self.assertIn("Internal check failed", str(raised.exception))
                    self.assertEqual(listing(self.project), before)

    def test_u5_the_compare_by_itself(self):
        sent = co.parse_centrifugal(CENT)
        self.assertTrue(setup_config._centrifugal_reads_back(dict(CENT), sent))
        self.assertTrue(setup_config._centrifugal_reads_back(None, None))
        self.assertFalse(setup_config._centrifugal_reads_back(None, sent))
        self.assertFalse(setup_config._centrifugal_reads_back(dict(CENT), None))
        self.assertFalse(setup_config._centrifugal_reads_back(block(unit="rad/s"), sent))
        self.assertFalse(setup_config._centrifugal_reads_back(block(axis_point=[0, 10, 0]), sent))
        self.assertFalse(setup_config._centrifugal_reads_back(block("unit"), sent))


# ------------------------------------------------------------------------------------- U6: presolve-check
class PresolveCheckTests(_Fixture):
    def child(self, run: str) -> tuple[int, dict]:
        done = subprocess.run([sys.executable, "-m", "tools.presolve_check", str(self.project), run, "--json"],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                              env={**os.environ, "FEA_NO_GUI": "1"})
        return done.returncode, json.loads(done.stdout)

    def test_u6_a1_passes_and_an_x_row_fails_with_its_id(self):
        write_hand_run(self.project, "pa1", hand_text(CENT))
        code, body = self.child("pa1")
        self.assertEqual((code, body["status"], body["failed_checks"]), (0, presolve_check.PASSED, []))
        write_hand_run(self.project, "px7", hand_text(block(speed=1e200, unit="rad/s")))
        code, body = self.child("px7")
        self.assertEqual((code, body["status"]), (1, presolve_check.FAILED))
        self.assertEqual([c["id"] for c in body["failed_checks"]], ["CENTRIFUGAL_OMEGA_TOO_LARGE"])
        self.assertEqual(body["failed_checks"][0]["owner_feature"], pc.G712A)


# ------------------------------------------------------------------------------------- U7: the stop
class StopTests(_Fixture):
    def run_record(self, run: str) -> tuple[Exception, dict]:
        record: dict = {}
        with no_mesh(), mock.patch.object(run_module, "setup_logging"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(PipelineError) as raised:
                run_module.run(self.project, run, record=record)
        return raised.exception, record

    def assert_not_solved(self, run: str) -> None:
        run_dir = run_layout.run_root(self.project, run)
        self.assertEqual([p.name for p in run_dir.rglob("*") if p.suffix in (".inp", ".frd", ".dat", ".sta")], [])
        self.assertFalse(run_layout.mesh_file(run_dir).exists())

    def test_u7_run_run_stops_with_the_one_line_on_tet_and_hex(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        for mesher, project in (("tet", self.project), ("hex", hex_project)):
            with self.subTest(mesher):
                # A1 as set-up writes it: supports, no load but the centrifugal one
                write_hand_run(project, "a1", BASE_TEXT.replace(
                    'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}]', "LOADS = []")
                    + f"CENTRIFUGAL = {source(CENT)}\n", mesher=mesher)
                self.project = project
                error, record = self.run_record("a1")
                self.assertNotIsInstance(error, pc.PresolveRefusal)
                self.assertEqual(str(error), co.NOT_BUILT_TEXT)
                self.assertEqual(len(co.NOT_BUILT_TEXT.splitlines()), 1)
                self.assertNotIn("G7.", co.NOT_BUILT_TEXT)
                self.assertEqual(record.get("exit_code"), 1)
                self.assert_not_solved("a1")
                summary = Path(record["_summary_path"]).read_text(encoding="utf-8")
                self.assertIn(co.NOT_BUILT_TEXT, summary)
                self.assertIn("  none (the only load is the centrifugal load, below)", summary)
                self.assertIn("Centrifugal    : 3000 rpm (omega 314.159 rad/s) about the axis through (0, 10, 10) mm "
                              "along (0, 0, 1) (whole part; not solved in this version)", summary)

    def test_u7_x15_modal_buckling_and_history_runs_with_the_block_stop(self):
        """CHANGED ON PURPOSE (G7.1.2.b, PLAN Amendment A4): such a run now ends on the pre-solve id of
        its type (MODAL_/BUCKLING_/HISTORY_WITH_CENTRIFUGAL), before the stop lines; still exit 1, no
        solver file, no mesh read or built."""
        modal = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\nLOADS = []\n'
                 'ANALYSIS = {"type": "modal", "modes": 10}\n')
        buckling = BASE_TEXT + 'ANALYSIS = {"type": "buckling", "modes": 3}\n'
        history = ('MATERIAL = "ss304"\nCONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]\n'
                   'LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0], "curve": "r"}]\n'
                   'CURVES = {"r": {"shape": "ramp", "end": 1}}\nHISTORY = {"duration": 1, "output_count": 4}\n')
        for label, text, check_id in (("modal", modal, "MODAL_WITH_CENTRIFUGAL"),
                                      ("buckling", buckling, "BUCKLING_WITH_CENTRIFUGAL"),
                                      ("history", history, "HISTORY_WITH_CENTRIFUGAL")):
            with self.subTest(label):
                write_hand_run(self.project, label, text + f"CENTRIFUGAL = {source(CENT)}\n", mesher="tet")
                error, record = self.run_record(label)
                self.assertIsInstance(error, pc.PresolveRefusal)
                self.assertEqual(error.check_id, check_id)
                self.assertEqual(record.get("exit_code"), 1)
                self.assert_not_solved(label)

    def test_u7_run_py_process(self):
        write_hand_run(self.project, "a1p", hand_text(CENT), mesher="tet")
        done = subprocess.run([sys.executable, "run.py", str(self.project), "a1p"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=120, env={**os.environ, "FEA_NO_GUI": "1"})
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual(done.stderr, "\n" + "=" * 70 + "\nPIPELINE ERROR\n" + "=" * 70 + "\n"
                         + co.NOT_BUILT_TEXT + "\n\n")
        self.assert_not_solved("a1p")

    def test_u7_the_convergence_study_is_refused_before_any_mesh(self):
        hex_project = self.make_project(self.tmp / "hex", "hex")
        auto = convergence.parse_auto(True, False, False, None, None)
        for mesher, project in (("tet", self.project), ("hex", hex_project)):
            write_hand_run(project, "base", hand_text(CENT), mesher=mesher)
            for label, sizes, given in (("--sizes", [10.0, 8.0], None), ("--auto", [], auto)):
                with self.subTest(mesher=mesher, door=label):
                    before = listing(project)
                    with no_mesh(), self.assertRaises(convergence.StudyRefused) as raised:
                        convergence.run_convergence_study(project, "base", sizes, auto=given)
                    self.assertEqual(str(raised.exception), co.study_line(f"{PROJECT}/base"))
                    self.assertEqual(listing(project), before)
                    self.assertFalse(run_layout.studies_dir(run_layout.run_root(project, "base")).exists())

    def test_u7_a_study_of_a_run_without_the_block_is_not_refused_by_it(self):
        self.assertFalse(co.run_has_centrifugal(run_layout.run_root(self.project, "r0")))
        write_hand_run(self.project, "c1", hand_text(CENT))
        self.assertTrue(co.run_has_centrifugal(run_layout.run_root(self.project, "c1")))
        write_hand_run(self.project, "c_none", BASE_TEXT + "CENTRIFUGAL = None\n")
        self.assertFalse(co.run_has_centrifugal(run_layout.run_root(self.project, "c_none")))


if __name__ == "__main__":
    unittest.main()
