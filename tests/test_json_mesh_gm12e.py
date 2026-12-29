"""GM.1.2.e: --json on `fea mesh` (tools.mesh_cli and its door in cli.py).

Every case is a REAL child process on a throw-away workspace (tests/_gm12e_cases.py), stdout and
stderr on separate pipes. Two exceptions, named in the plan: M10 (the child of the `fea` door is
faked, to test cli.py's safety net) and M17 (in process: it reads the two attributes of the
exception; there is no body). Cases that need the state an earlier case left run as one chain per
run, and each chain asserts the starting state BEFORE its command. Expected numbers of the fixture
(box x 0..400, y 0..20, z 0..20 mm, volume 160,000 mm3) are written out here; node counts are read
from the mesh file by this file's own reader (_gm12e_cases.read_msh), never by a pipeline function.
"""

import contextlib
import hashlib
import io
import json
import math
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from tests import _gm12e_cases as cases
from tests import _project_builder as beam

MESH_FIELDS = ("mesher", "kind", "size", "nodes", "iterations", "thinnest", "volume",
               "elements_across", "divisions", "note")
STOP_KEYS = {"reason", "message", "before_build", "record_written", "detail"}
KEYS = {"command", "status", "exit_code", "read_only", "project", "run", "run_folder", "mesh_path",
        "mesh_state_path", "message", "error", *MESH_FIELDS, "stop", "stop_reason", "child_exit_code",
        "reason", "nearest_below", "nearest_above"}
EXIT = {"ok": 0, "resource_stop": 3, "error": 1, "usage_error": 2, "unknown_project": 1,
        "unknown_run": 1, "ambiguous_run": 1, "locked": 1, "target_undecided": 3}
THICKNESS_DETAIL = {"size", "thinnest", "elements_across", "needed_size", "needed_nodes", "ceiling",
                    "kind", "mesher"}
PREDICTED_DETAIL = {"mesher", "kind", "nodes", "ceiling"}
CHECK_DETAIL = {"nodes", "mesher", "kind", "ceiling", "ram_bytes", "budget_bytes", "estimate_bytes"}

_state: dict = {}


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    workspace = cases.new_workspace(tmp.name)
    projects = cases.build_fixture(workspace)
    _state.update(tmp=tmp, workspace=workspace, projects=projects, memo={})


def tearDownModule():
    _state["tmp"].cleanup()
    _state.clear()


def memo(name: str, make):
    """The records of a chain, made once; a chain that failed fails again with the same error."""
    if name not in _state["memo"]:
        try:
            _state["memo"][name] = make()
        except BaseException as fault:  # noqa: BLE001 - kept and raised again in every test that needs it
            _state["memo"][name] = fault
    if isinstance(_state["memo"][name], BaseException):
        raise _state["memo"][name]
    return _state["memo"][name]


def project() -> Path:
    return _state["projects"] / cases.P_NAME


def run_dir(run: str) -> Path:
    return beam.run_dir_of(project(), run)


def state_file(run: str) -> Path:
    return run_layout.mesh_state_file(run_dir(run))


def mesh_file(run: str) -> Path:
    return run_layout.mesh_file(run_dir(run))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def stop_on_disk(run: str):
    """The "stop" record of the run's mesh_state.json; None without a file or without a record."""
    if not state_file(run).is_file():
        return None
    return json.loads(state_file(run).read_text(encoding="utf-8")).get("stop")


def close(got, expected) -> bool:
    return abs(got - expected) <= 1e-6 * max(1.0, abs(expected))


def need(condition, text: str) -> None:
    if not condition:
        raise AssertionError(f"starting state: {text}")


def call(door: str, words: list[str]) -> dict:
    """One real process and what stood around it: the start time and its outputs."""
    before = time.time()
    done = cases.start(_state["workspace"], door, cases.words_for(_state["projects"], words))
    return {"words": words, "t0": before, "code": done.returncode, "stdout": done.stdout,
            "stderr": done.stderr.decode("utf-8")}


def fea(*words: str) -> dict:
    return call(cases.FEA, ["mesh", *words])


def faked_door(words: list[str], returncode: int, stdout: bytes) -> dict:
    """cli.main in process with the child of the `fea` door faked (M10): what cli.py writes itself."""
    import cli
    out, err = io.StringIO(), io.StringIO()
    child = mock.Mock(returncode=returncode, stdout=stdout)
    with mock.patch.object(cli, "PROJECTS_DIR", _state["projects"]), \
            mock.patch.object(cli.subprocess, "run", return_value=child) as started, \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(words)
    return {"words": words, "code": code, "stdout": out.getvalue().encode("ascii"),
            "stderr": err.getvalue(), "started": started}


def well_formed_ok_body() -> bytes:
    """A body with every key of the schema and status ok, written by this file (not by mesh_json)."""
    body = {"command": "mesh", "status": "ok", "exit_code": 0, "read_only": False, "project": "mbeam",
            "run": "r1", "run_folder": "/x/r1", "mesh_path": "/x/r1/mesh/mesh.msh",
            "mesh_state_path": "/x/r1/mesh/mesh_state.json", "message": "", "error": None,
            "mesher": "tet", "kind": "linear", "size": 10.0, "nodes": 1234, "iterations": 1,
            "thinnest": 20.0, "volume": 160000.0, "elements_across": 2.0, "divisions": None,
            "note": "size given by the caller", "stop": None, "stop_reason": None,
            "child_exit_code": None, "reason": None, "nearest_below": None, "nearest_above": None}
    return (json.dumps(body, indent=2) + "\n").encode("ascii")


# --------------------------------------------------------------------------- #
# The chains (each made once)
# --------------------------------------------------------------------------- #

def chain_r1() -> dict:
    """M1, M10 b/c, M3, M5, M6, M16, M10 a, M13, M11 on run r1, in that order."""
    got = {}
    need(not mesh_file("r1").exists() and not state_file("r1").exists(), "r1 was never meshed")
    got["m1"] = fea(cases.P_NAME, "r1", "--size", "10", "--json")
    got["m1_stop"] = stop_on_disk("r1")
    got["m1_mesh"] = (mesh_file("r1").stat().st_mtime, state_file("r1").stat().st_mtime,
                      cases.read_msh(mesh_file("r1")))
    need(mesh_file("r1").is_file() and stop_on_disk("r1") is None, "after M1: an accepted mesh")
    json_words = ["mesh", cases.P_NAME, "r1", "--size", "10", "--json"]
    got["m10b"] = faked_door(json_words, 0, b"")
    got["m10c"] = faked_door(json_words, 3, well_formed_ok_body())
    got["m10_relay"] = faked_door(json_words, 0, well_formed_ok_body())
    got["m3"] = fea(cases.P_NAME, "r1", "--size", "15", "--json")
    got["m3_stop"] = stop_on_disk("r1")
    got["m3_mtime"] = state_file("r1").stat().st_mtime
    need((stop_on_disk("r1") or {}).get("reason") == "thickness", "after M3: a thickness record")
    record = sha(state_file("r1"))
    got["m5"] = fea(cases.P_NAME, "r1", "--size", "10", "--target-nodes", "9000", "--json")
    got["m6"] = fea(cases.P_NAME, "r1", "--size", "abc", "--json")
    got["m16"] = fea(cases.P_NAME, "--json", "r1", "--size", "abc")
    got["m10a"] = faked_door(json_words, 3, b"")
    got["m5_m6_m16_unchanged"] = sha(state_file("r1")) == record
    need(stop_on_disk("r1") == got["m3_stop"] and "before_build" not in got["m3_stop"],
         "before M13: the tet thickness record of M3 stands")
    mesh_before = sha(mesh_file("r1"))
    got["m13"] = fea(cases.P_NAME, "r1", "--hex", "--size", "15", "--json")
    got["m13_unchanged"] = (sha(state_file("r1")) == record, sha(mesh_file("r1")) == mesh_before)
    need((stop_on_disk("r1") or {}).get("reason") == "thickness", "before M11: the record of M3")
    got["m11"] = fea(cases.P_NAME, "r1", "--size", "10", "--json")
    got["m11_stop"] = stop_on_disk("r1")
    got["m11_mesh"] = (mesh_file("r1").stat().st_mtime, state_file("r1").stat().st_mtime,
                       cases.read_msh(mesh_file("r1")))
    return got


def chain_h1() -> dict:
    """M2 then M4 on run h1."""
    got = {}
    need(not mesh_file("h1").exists() and not state_file("h1").exists(), "h1 was never meshed")
    got["m2"] = fea(cases.P_NAME, "h1", "--hex", "--size", "10", "--json")
    got["m2_stop"] = stop_on_disk("h1")
    got["m2_mesh"] = (mesh_file("h1").stat().st_mtime, state_file("h1").stat().st_mtime,
                      cases.read_msh(mesh_file("h1")))
    need(mesh_file("h1").is_file() and stop_on_disk("h1") is None, "after M2: an accepted hex mesh")
    mesh_before = sha(mesh_file("h1"))
    got["m4"] = fea(cases.P_NAME, "h1", "--hex", "--size", "1", "--json")
    got["m4_stop"] = stop_on_disk("h1")
    got["m4_mtime"] = state_file("h1").stat().st_mtime
    got["m4_mesh_unchanged"] = sha(mesh_file("h1")) == mesh_before
    return got


def chain_h2() -> dict:
    """M12: a real human hex build on h2, then the 15 mm request with --json."""
    got = {"prep": fea(cases.P_NAME, "h2", "--hex", "--size", "10")}
    need(got["prep"]["code"] == 0 and mesh_file("h2").is_file() and state_file("h2").is_file()
         and stop_on_disk("h2") is None, "h2 holds an accepted hex mesh (exit 0, no stop record)")
    before = (sha(mesh_file("h2")), sha(state_file("h2")))
    got["m12"] = fea(cases.P_NAME, "h2", "--hex", "--size", "15", "--json")
    got["m12_unchanged"] = (sha(mesh_file("h2")), sha(state_file("h2"))) == before
    got["m12_stop"] = stop_on_disk("h2")
    return got


def chain_s1() -> dict:
    """M13b: the same hex 15 mm request twice on s1; between the calls THIS FILE plants a stop-only
    mesh_state.json that holds call 1's own reason and message."""
    from meshing import mesh_run_state
    got = {}
    need(not state_file("s1").exists() and not mesh_file("s1").exists(), "s1 was never meshed")
    got["one"] = fea(cases.P_NAME, "s1", "--hex", "--size", "15", "--json")
    got["absent_after_one"] = not state_file("s1").exists()
    first = json.loads(got["one"]["stdout"])["stop"]
    planted = {"state_version": mesh_run_state.MESH_STATE_VERSION, "built": False,
               "stop": {"reason": first["reason"], "message": first["message"]}}
    state_file("s1").parent.mkdir(parents=True, exist_ok=True)
    state_file("s1").write_text(json.dumps(planted, indent=2) + "\n", encoding="utf-8")
    need(json.loads(state_file("s1").read_text(encoding="utf-8")) == planted
         and mesh_run_state.load_state(run_dir("s1")) == planted,
         "s1's mesh_state.json holds exactly the planted stop-only record, and the pipeline reads it")
    stored = sha(state_file("s1"))
    got["two"] = fea(cases.P_NAME, "s1", "--hex", "--size", "15", "--json")
    got["unchanged_after_two"] = sha(state_file("s1")) == stored
    return got


def chain_t2() -> dict:
    """M14 on run t2."""
    need(not state_file("t2").exists() and not mesh_file("t2").exists(), "t2 was never meshed")
    got = {"m14": fea(cases.P_NAME, "t2", "--size", "1", "--json")}
    got["m14_stop"] = stop_on_disk("t2")
    got["m14_mtime"] = state_file("t2").stat().st_mtime if state_file("t2").is_file() else None
    got["m14_files"] = sorted(str(p.relative_to(run_dir("t2"))) for p in run_dir("t2").rglob("*")
                              if p.is_file())
    return got


def chain_p0() -> dict:
    """M1 in its second form: the module itself on the project without project_config.py."""
    config = _state["projects"] / cases.P0_NAME / "project_config.py"
    need(not config.exists(), "mbeam0 has no project_config.py")
    got = {"m1": call(cases.MESH, ["<P0>", "r1", "--size", "10", "--json"])}
    got["config_created"] = config.is_file()
    return got


def chain_refusals() -> dict:
    """M7, M8, M9, M15, M18 and two guards: none of them may write anything."""
    got = {}
    need(sorted(run_layout.list_runs(project())) == sorted(cases.RUNS) and len(cases.RUNS) > 1,
         "mbeam has exactly the runs it was built with, more than one")
    need(sorted(p.name for p in _state["projects"].iterdir()) == [cases.P_NAME, cases.P0_NAME],
         "the workspace holds mbeam and mbeam0 and no project named nosuch")
    for name, door, words in (
            ("m7", cases.FEA, ["mesh", "nosuch", "r1", "--json"]),
            ("m8", cases.FEA, ["mesh", cases.P_NAME, "nope", "--json"]),
            ("m9", cases.FEA, ["mesh", cases.P_NAME, "--json"]),
            ("m15", cases.FEA, ["mesh", "--json"]),
            ("m18", cases.MESH, ["<P>/nosuch", "r1", "--json"]),
            ("help", cases.MESH, ["--help", "--json"]),
            ("prefix", cases.MESH, ["<P>", "nope", "--js"])):
        before = tree(_state["projects"])
        got[name] = call(door, words)
        got[name]["unchanged"] = tree(_state["projects"]) == before
    return got


def human() -> dict:
    """The HUMAN commands of the golden, run on this tree on a workspace of their own."""
    return memo("human", lambda: cases.human_cases(cases.ROOT))


class _Case(unittest.TestCase):
    maxDiff = None

    def body(self, record: dict, status: str) -> dict:
        """The clauses every case shares: the WHOLE stdout is one object and a newline, the key set,
        the exit code, error == message, the ten mesh fields and stop null where they belong."""
        text = record["stdout"].decode("ascii")
        body = json.loads(text)
        self.assertEqual(text, json.dumps(body, indent=2) + "\n")
        self.assertEqual(set(body), KEYS)
        self.assertEqual((body["command"], body["read_only"]), ("mesh", False))
        self.assertEqual(body["status"], status, body["message"])
        self.assertEqual(body["exit_code"], EXIT[status])
        self.assertEqual(record["code"], body["exit_code"])
        self.assertNotIn("Traceback", record["stderr"])
        if status == "ok":
            self.assertEqual((body["message"], body["error"]), ("", None))
        else:
            self.assertTrue(body["message"])
            self.assertEqual(body["error"], body["message"])
            for key in MESH_FIELDS:
                self.assertIsNone(body[key], key)
            self.assertIsNone(body["mesh_path"])
        if status == "resource_stop":
            self.assertEqual(set(body["stop"]), STOP_KEYS)
            self.assertEqual(body["stop_reason"], body["stop"]["reason"])
            self.assertEqual(body["stop"]["message"], body["message"])
            self.assertNotIn("Exit code 3", body["stop"]["message"])
            self.assertIn("RESOURCE STOP", record["stderr"])
        else:
            self.assertIsNone(body["stop"])
            self.assertIsNone(body["stop_reason"])
        if "started" not in record:
            self.assertIsNone(body["child_exit_code"])
        return body

    def same_code_as_human(self, record: dict, name: str):
        self.assertEqual(record["code"], human()[name]["code"], name)

    def known_run(self, body: dict, run: str):
        self.assertEqual((body["project"], body["run"], body["run_folder"]),
                         (cases.P_NAME, run, str(run_dir(run))))

    def thickness_15(self, body: dict, mesher: str):
        stop = body["stop"]
        self.assertEqual(stop["reason"], "thickness")
        detail = stop["detail"]
        self.assertEqual(set(detail), THICKNESS_DETAIL)
        for key, expected in (("size", 15), ("thinnest", 20), ("needed_size", 10)):
            self.assertTrue(close(detail[key], expected), (key, detail[key]))
        self.assertTrue(close(detail["elements_across"], 20 / 15), detail["elements_across"])
        self.assertFalse(close(detail["elements_across"], 1.3333), "a rounded value")
        self.assertEqual((detail["mesher"], detail["kind"], detail["ceiling"]),
                         (mesher, "linear", 100000))
        # Round 2 (B1): needed_nodes is a forecast of the TET relation. On hex no forecast is
        # established and the key is null; on tet it is the pipeline's whole number (not gated).
        if mesher == "hex":
            self.assertIsNone(detail["needed_nodes"])
        else:
            self.assertIs(type(detail["needed_nodes"]), int)
            self.assertGreater(detail["needed_nodes"], 0)
        self.assertIn("1.33 elements across", stop["message"])
        self.assertIn("--size 10", stop["message"])

    def not_recorded(self, body: dict):
        """R2: THIS command wrote no record."""
        self.assertIs(body["stop"]["record_written"], False)
        self.assertIs(body["stop"]["before_build"], True)
        self.assertIsNone(body["mesh_state_path"])


class TetTests(_Case):
    """Run r1: M1, M3, M5, M6, M16, M13, M11 (real processes) and M10 (faked child)."""

    @classmethod
    def setUpClass(cls):
        cls.got = memo("r1", chain_r1)

    def ok_tet(self, name: str, human_name: str | None):
        record = self.got[name]
        body = self.body(record, "ok")
        self.known_run(body, "r1")
        self.assertEqual((body["mesher"], body["kind"], body["divisions"]), ("tet", "linear", None))
        self.assertEqual((body["size"], body["iterations"]), (10, 1))
        self.assertTrue(close(body["thinnest"], 20), body["thinnest"])
        self.assertTrue(close(body["volume"], 160000), body["volume"])
        self.assertTrue(close(body["elements_across"], 2.0), body["elements_across"])
        self.assertEqual((body["mesh_path"], body["mesh_state_path"]),
                         (str(mesh_file("r1")), str(state_file("r1"))))
        mesh_mtime, state_mtime, read = self.got[name + "_mesh"]
        self.assertGreaterEqual(mesh_mtime, record["t0"])
        self.assertGreaterEqual(state_mtime, record["t0"])
        self.assertIsNone(self.got[name + "_stop"], "the state has no stop key")
        self.assertIs(type(body["nodes"]), int)
        self.assertEqual(body["nodes"], read["nodes"])
        self.assertTrue(675 <= body["nodes"] <= 6075, body["nodes"])
        self.assertEqual(set(cases.solid_elements(read)), {11})
        self.assertIn(f"Mesh: element size 10 mm, {body['nodes']:,} nodes", record["stderr"])
        if human_name:
            self.same_code_as_human(record, human_name)

    def test_m1_tet_build_is_one_object_with_the_file_node_count(self):
        self.ok_tet("m1", "m1_tet_10")

    def test_m11_a_passing_build_after_a_stop_is_ok_and_clears_the_record(self):
        self.ok_tet("m11", None)

    def test_m3_thickness_stop_after_the_build_is_recorded_by_this_command(self):
        record = self.got["m3"]
        body = self.body(record, "resource_stop")
        self.known_run(body, "r1")
        self.thickness_15(body, "tet")
        self.assertIs(body["stop"]["record_written"], True)
        self.assertEqual(body["mesh_state_path"], str(state_file("r1")))
        on_disk = self.got["m3_stop"]
        self.assertEqual((on_disk["reason"], on_disk["message"]),
                         (body["stop"]["reason"], body["stop"]["message"]))
        self.assertIs(body["stop"]["before_build"], on_disk.get("before_build", False))
        self.assertIs(body["stop"]["before_build"], False)
        self.assertGreaterEqual(self.got["m3_mtime"], record["t0"])
        self.same_code_as_human(record, "m3_tet_15")

    def test_m5_m6_m16_refusals_never_report_the_old_stop_record(self):
        m5 = self.body(self.got["m5"], "error")
        self.known_run(m5, "r1")
        self.assertIn("--size", m5["error"])
        self.assertIn("--target-nodes", m5["error"])
        m6 = self.body(self.got["m6"], "usage_error")
        self.assertIn("--size", m6["error"])
        m16 = self.body(self.got["m16"], "usage_error")
        self.assertEqual((m16["status"], m16["exit_code"], m16["error"]),
                         (m6["status"], m6["exit_code"], m6["error"]))
        for body in (m5, m6, m16):
            self.assertIsNone(body["mesh_state_path"])
        self.assertTrue(self.got["m5_m6_m16_unchanged"], "mesh_state.json bytes changed")
        self.same_code_as_human(self.got["m5"], "m5_size_and_target")
        self.same_code_as_human(self.got["m6"], "m6_size_abc")
        self.same_code_as_human(self.got["m16"], "m6_size_abc")

    def test_m13_hex_thickness_stop_on_a_run_that_holds_a_tet_stop_wrote_no_record(self):
        record = self.got["m13"]
        body = self.body(record, "resource_stop")
        self.known_run(body, "r1")
        self.thickness_15(body, "hex")
        self.not_recorded(body)
        self.assertEqual(self.got["m13_unchanged"], (True, True))
        self.same_code_as_human(record, "m13_hex_15_on_tet_stop")

    def test_m10_the_net_never_takes_a_status_from_the_return_code(self):
        for name, returncode in (("m10a", 3), ("m10b", 0), ("m10c", 3)):
            with self.subTest(name):
                record = self.got[name]
                self.assertEqual(record["started"].call_count, 1)
                command = record["started"].call_args.args[0]
                self.assertEqual(command[1:3], ["-m", "tools.mesh_cli"])
                self.assertEqual(command[3:], [str(project()), "r1", "--size", "10", "--json"])
                body = self.body(record, "error")
                self.assertEqual(body["child_exit_code"], returncode)
                self.assertIsNone(body["nodes"])
                self.assertEqual((body["project"], body["run"], body["run_folder"]),
                                 (None, None, None))
        self.assertEqual(self.got["m10c"]["stderr"], well_formed_ok_body().decode("ascii"))

    def test_the_net_passes_a_matching_body_on_byte_for_byte_without_a_banner(self):
        record = self.got["m10_relay"]
        self.assertEqual((record["code"], record["stdout"], record["stderr"]),
                         (0, well_formed_ok_body(), ""))


class HexTests(_Case):
    """Runs h1 (M2, M4), h2 (M12) and s1 (M13b)."""

    def test_m2_hex_build_node_count_is_the_20_node_brick_formula_and_the_file_count(self):
        got = memo("h1", chain_h1)
        record = got["m2"]
        body = self.body(record, "ok")
        self.known_run(body, "h1")
        self.assertEqual((body["mesher"], body["kind"], body["size"]), ("hex", "linear", 10))
        self.assertTrue(close(body["thinnest"], 20), body["thinnest"])
        self.assertTrue(close(body["volume"], 160000), body["volume"])
        self.assertTrue(close(body["elements_across"], 2.0), body["elements_across"])
        axial, b, b_other = body["divisions"]
        self.assertEqual((axial, b_other), (40, b))
        self.assertGreaterEqual(b, 2)
        mesh_mtime, state_mtime, read = got["m2_mesh"]
        self.assertEqual(body["nodes"], 163 * b * b + 244 * b + 81)
        self.assertEqual(body["nodes"], cases.hex20_nodes(40, b, b))
        self.assertEqual(body["nodes"], read["nodes"])
        self.assertEqual(cases.solid_elements(read), {17: 40 * b * b})
        for axis, expected in ((0, 81), (1, 2 * b + 1), (2, 2 * b + 1)):
            self.assertEqual(len({round(c[axis], 6) for c in read["coords"]}), expected, axis)
        self.assertGreaterEqual(mesh_mtime, record["t0"])
        self.assertGreaterEqual(state_mtime, record["t0"])
        self.assertIsNone(got["m2_stop"])
        self.assertEqual((body["mesh_path"], body["mesh_state_path"]),
                         (str(mesh_file("h1")), str(state_file("h1"))))
        self.same_code_as_human(record, "m2_hex_10")

    def test_m4_hex_predicted_node_ceiling_is_recorded_and_builds_nothing(self):
        got = memo("h1", chain_h1)
        record = got["m4"]
        body = self.body(record, "resource_stop")
        self.known_run(body, "h1")
        stop = body["stop"]
        self.assertEqual(stop["reason"], "node_ceiling")
        self.assertIs(stop["before_build"], True)
        self.assertIs(stop["record_written"], True)
        self.assertEqual(body["mesh_state_path"], str(state_file("h1")))
        detail = stop["detail"]
        self.assertEqual(set(detail), PREDICTED_DETAIL)
        self.assertEqual((detail["mesher"], detail["kind"], detail["ceiling"]),
                         ("hex", "linear", 100000))
        self.assertIs(type(detail["nodes"]), int)
        m = [m for m in range(20, 2000) if 1603 * m * m + 2404 * m + 801 == detail["nodes"]]
        self.assertEqual(len(m), 1, detail["nodes"])
        self.assertEqual(detail["nodes"], cases.hex20_nodes(400, m[0], m[0]))
        on_disk = got["m4_stop"]
        self.assertEqual((on_disk["reason"], on_disk["message"], on_disk.get("before_build", False)),
                         (stop["reason"], stop["message"], True))
        self.assertGreaterEqual(got["m4_mtime"], record["t0"])
        self.assertTrue(got["m4_mesh_unchanged"], "M2's mesh file changed")
        self.same_code_as_human(record, "m4_hex_1")

    def test_m12_hex_thickness_stop_on_an_accepted_mesh_wrote_no_record(self):
        got = memo("h2", chain_h2)
        body = self.body(got["m12"], "resource_stop")
        self.known_run(body, "h2")
        self.thickness_15(body, "hex")
        self.not_recorded(body)
        self.assertTrue(got["m12_unchanged"], "h2's mesh file or mesh_state.json changed")
        self.assertIsNone(got["m12_stop"], "still no stop key")
        self.same_code_as_human(got["m12"], "m12_hex_15")

    def test_m13b_a_record_on_disk_with_this_stops_own_text_is_not_taken_as_written(self):
        got = memo("s1", chain_s1)
        one = self.body(got["one"], "resource_stop")
        self.thickness_15(one, "hex")
        self.not_recorded(one)
        self.assertTrue(got["absent_after_one"], "call 1 created a mesh_state.json")
        two = self.body(got["two"], "resource_stop")
        self.assertEqual((two["stop"]["reason"], two["stop"]["message"]),
                         (one["stop"]["reason"], one["stop"]["message"]))
        self.not_recorded(two)
        self.assertTrue(got["unchanged_after_two"], "the planted mesh_state.json changed")
        self.assertEqual(two["stop"], one["stop"])


class TetPredictedTests(_Case):
    def test_m14_tet_predicted_node_ceiling_carries_the_forecast_as_computed(self):
        got = memo("t2", chain_t2)
        record = got["m14"]
        body = self.body(record, "resource_stop")
        self.known_run(body, "t2")
        stop = body["stop"]
        self.assertEqual(stop["reason"], "node_ceiling")
        self.assertIs(stop["before_build"], True)
        self.assertIs(stop["record_written"], True)
        self.assertEqual(body["mesh_state_path"], str(state_file("t2")))
        on_disk = got["m14_stop"]
        self.assertEqual((on_disk["reason"], on_disk["message"], on_disk.get("before_build", False)),
                         (stop["reason"], stop["message"], True))
        self.assertGreaterEqual(got["m14_mtime"], record["t0"])
        detail = stop["detail"]
        self.assertEqual(set(detail), PREDICTED_DETAIL)
        self.assertEqual((detail["mesher"], detail["kind"], detail["ceiling"]),
                         ("tet", "linear", 100000))
        nodes = detail["nodes"]
        self.assertIn(type(nodes), (int, float))
        self.assertTrue(math.isfinite(nodes) and nodes > 100000, nodes)
        # The text prints the same forecast with `:,.0f`; the body does not copy that rounding.
        said = re.search(r"about ([0-9,]+) nodes predicted", stop["message"])
        self.assertEqual(said.group(1), f"{nodes:,.0f}")
        self.assertFalse([f for f in got["m14_files"] if f.endswith(".msh") or ".attempt" in f],
                         got["m14_files"])
        self.same_code_as_human(record, "m14_tet_1")


class DoorTests(_Case):
    """M1 on the module itself, and the refusals M7, M8, M9, M15, M18."""

    def test_m1_module_form_keeps_the_created_line_off_stdout(self):
        got = memo("p0", chain_p0)
        body = self.body(got["m1"], "ok")
        self.assertEqual((body["project"], body["run"], body["mesher"]), (cases.P0_NAME, "r1", "tet"))
        self.assertIn("  Created project_config.py in mbeam0", got["m1"]["stderr"])
        self.assertTrue(got["config_created"])
        self.assertEqual(body["nodes"], cases.read_msh(Path(body["mesh_path"]))["nodes"])
        self.assertNotIn("stop", json.loads(Path(body["mesh_state_path"]).read_text("utf-8")))

    def test_m7_m8_m9_m15_m18_refusals_are_one_object_and_write_nothing(self):
        got = memo("refusals", chain_refusals)
        m7 = self.body(got["m7"], "unknown_project")
        self.assertIn("nosuch", m7["error"])
        m8 = self.body(got["m8"], "unknown_run")
        self.assertIn("nope", m8["error"])
        self.assertEqual((m8["project"], m8["run"], m8["run_folder"]), (cases.P_NAME, None, None))
        m9 = self.body(got["m9"], "ambiguous_run")
        for run in cases.RUNS:
            self.assertIn(run, m9["error"])
        self.assertEqual((m9["project"], m9["run"]), (cases.P_NAME, None))
        m15 = self.body(got["m15"], "unknown_project")
        m18 = self.body(got["m18"], "unknown_project")
        self.assertIn("nosuch", m18["error"])
        for body in (m7, m15, m18):
            for key in ("project", "run", "run_folder", "mesh_path", "mesh_state_path"):
                self.assertIsNone(body[key], key)
        for name in ("m7", "m8", "m9", "m15", "m18"):
            self.assertTrue(got[name]["unchanged"], f"{name} wrote under the projects folder")
        self.assertFalse((project() / "nosuch").exists())
        self.same_code_as_human(got["m7"], "unknown_project")
        self.same_code_as_human(got["m8"], "m8_unknown_run")
        self.same_code_as_human(got["m9"], "m9_which_run")
        self.same_code_as_human(got["m15"], "no_project_word")

    def test_help_with_json_is_usage_error_and_no_abbreviation_selects_json(self):
        got = memo("refusals", chain_refusals)
        self.body(got["help"], "usage_error")
        self.assertIn("usage: fea mesh", got["help"]["stderr"])
        self.assertNotIn("--json", got["help"]["stderr"].split("nothing was run")[0])
        self.assertEqual((got["prefix"]["code"], got["prefix"]["stdout"]), (2, b""))
        self.assertIn("unrecognized arguments: --js", got["prefix"]["stderr"])
        self.assertTrue(got["help"]["unchanged"] and got["prefix"]["unchanged"])

    def test_main_in_process_does_not_know_the_word(self):
        from tools import mesh_cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as stopped:
            mesh_cli.main([str(project()), "nope", "--json"])
        self.assertEqual((stopped.exception.code, out.getvalue()), (2, ""))
        self.assertIn("unrecognized arguments: --json", err.getvalue())


class ExceptionFactsTests(unittest.TestCase):
    """M17 (in process, real build, 1 GiB of RAM stated) and the two defaults."""

    def test_m17_a_ram_minimum_stop_stores_no_record_of_itself(self):
        from core.resource_policy import ResourceStop
        from meshing import mesh_sizing
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            made = beam.make_project(root, "m17beam")
            for run in ("t3", "h3"):
                beam.write_run(made, run)
            tet_state = run_layout.mesh_state_file(beam.run_dir_of(made, "t3"))
            hex_state = run_layout.mesh_state_file(beam.run_dir_of(made, "h3"))
            self.assertFalse(tet_state.exists() or hex_state.exists(), "starting state: never meshed")
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ResourceStop) as tet:
                    mesh_sizing.size_tet_mesh(made, "t3", size=8.0, ram_bytes=2 ** 30)
                with self.assertRaises(ResourceStop) as hexa:
                    mesh_sizing.size_hex_mesh(made, "h3", size=8.0, ram_bytes=2 ** 30)
            self.assertEqual(tet.exception.reason, "ram_minimum")
            self.assertIs(tet.exception.record_written, False)
            self.assertIs(tet.exception.before_build, False)
            stored = json.loads(tet_state.read_text(encoding="utf-8"))["stop"]
            self.assertEqual(stored["reason"], "sizing_unfinished")
            self.assertTrue(run_layout.mesh_file(beam.run_dir_of(made, "t3")).is_file())
            self.assertEqual(hexa.exception.reason, "ram_minimum")
            self.assertIs(hexa.exception.record_written, False)
            self.assertIs(hexa.exception.before_build, True)
            self.assertFalse(hex_state.exists())
            self.assertEqual((tet.exception.detail, hexa.exception.detail), ({}, {}))

    def test_a_stop_built_anywhere_else_has_both_facts_not_established(self):
        from core import mesh_json
        from core.resource_policy import ResourceStop
        stop = ResourceStop("TEXT\n  Exit code 3: stopped.", reason="node_ceiling")
        self.assertIsNone(stop.before_build)
        self.assertIsNone(stop.record_written)
        fields = mesh_json.stop_fields(stop)
        self.assertEqual(fields, {"reason": "node_ceiling", "message": "TEXT", "before_build": None,
                                  "record_written": None, "detail": {}})
        body = mesh_json.build_body("resource_stop", 3, "TEXT", project="p", run="r",
                                    run_folder="/p/r", stop=fields)
        self.assertIsNone(body["mesh_state_path"])


class SchemaTests(unittest.TestCase):
    def test_the_docstring_of_build_body_is_the_schema(self):
        from core import mesh_json
        text = mesh_json.build_body.__doc__
        self.assertEqual(mesh_json.EXIT_CODES, EXIT)
        self.assertEqual((set(mesh_json.KEYS), set(mesh_json.STOP_KEYS)), (KEYS, STOP_KEYS))
        self.assertEqual(len(mesh_json.KEYS), len(KEYS))
        for key in KEYS:
            self.assertRegex(text, rf"(?m)^        {key}\s", key)
        for key in STOP_KEYS:
            self.assertRegex(text, rf"(?m)^        {key}\s", key)
        for status, code in EXIT.items():
            self.assertEqual(len(re.findall(rf"(?m)^        {status}\s+\({code}\)", text)), 1, status)
        self.assertIn("--json", text)
        for key in THICKNESS_DETAIL | PREDICTED_DETAIL | CHECK_DETAIL:
            self.assertIn(key, text.split("        detail ")[1].split("Status words")[0], key)
        flat = " ".join(text.split())
        self.assertIn("elements_across thinnest / size: a ratio of two lengths", flat)
        self.assertIn("It is NOT taken from the mesh", flat)
        self.assertIn("the element size asked for (--size) or found by the sizing loop", flat)
        self.assertIn("mesh_state.json stores the mean edge length", flat)
        self.assertIn("the smaller side of the rectangular cross-section only", flat)
        self.assertIn("nodes is a FORECAST", flat)
        self.assertIn("false or null does NOT mean that nothing was written", flat)
        self.assertIn("sizing_unfinished", flat)
        for wrong in ("elements across the mesh", "count of the built mesh", "elements_across is the number"):
            self.assertNotIn(wrong, flat)

    def test_the_docstring_says_what_needed_nodes_a_hex_stop_text_and_an_older_mesh_are(self):
        """Round 2 (B1, B2): the words this test looks for are "needed_nodes", "null on hex",
        "PROVISIONAL" and "older", each inside the sentence that carries it."""
        from core import mesh_json
        text = mesh_json.build_body.__doc__
        flat = " ".join(text.split())
        detail = " ".join(text.split("        detail ")[1].split("Status words")[0].split())
        for words in ("needed_nodes", "null on hex", "PROVISIONAL", "older"):
            self.assertIn(words, flat, words)
        # B1: needed_nodes is the forecast of the tet relation on tet and null on hex.
        self.assertIn("needed_nodes (on tet: the forecast of the tet relation", detail)
        self.assertIn("null on hex, where no forecast is established", detail)
        self.assertIn("The stop text still prints the tet number on hex", detail)
        # B2 (a): what a stored and a not stored predicted stop do to an OLDER accepted mesh.
        self.assertIn("an older accepted mesh of the run stays accepted", flat)
        self.assertIn("an OLDER accepted mesh of the run is refused by `fea run` from then on, "
                      "until a later build passes", flat)
        # B2 (b): "elements across" in a hex stop text is a ratio, not a count of the hex mesh.
        self.assertIn("are the ratio thinnest / size, not a count of elements of a hex mesh", detail)
        # B2 (c): the ceiling is a PROVISIONAL constant.
        self.assertIn("a PROVISIONAL constant of the pipeline", detail)

    def test_a_body_cannot_contradict_itself(self):
        from core import mesh_json
        build = mesh_json.build_body
        run = {"project": "p", "run": "r", "run_folder": "/p/r"}
        mesh = dict.fromkeys(MESH_FIELDS, 1)
        stop = {"reason": "thickness", "message": "m", "before_build": True, "record_written": False,
                "detail": {}}
        wrong = [
            lambda: build("ok", 3, ""),
            lambda: build("resource_stop", 0, "m", stop=stop, **run),
            lambda: build("stopped", 3, "m"),
            lambda: build("ok", 0, "", **run),
            lambda: build("ok", 0, "", mesh=mesh, mesh_path="/m", **run),
            lambda: build("ok", 0, "", mesh=mesh, mesh_path="/m", mesh_state_path="/s", stop=stop, **run),
            lambda: build("error", 1, ""),
            lambda: build("error", 1, "m", stop=stop, **run),
            lambda: build("error", 1, "m", mesh_state_path="/s", **run),
            lambda: build("error", 1, "m", mesh=mesh, **run),
            lambda: build("resource_stop", 3, "m", **run),
            lambda: build("resource_stop", 3, "m", stop=stop, mesh_state_path="/s", **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, record_written=True), **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, record_written=1), **run),
            lambda: build("resource_stop", 3, "other", stop=stop, **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, detail={"x": float("nan")}), **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, extra=1), **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, before_build=0.0), **run),
            lambda: build("resource_stop", 3, "m", stop=dict(stop, record_written=0.0), **run),
            lambda: build("unknown_project", 1, "m", project="p"),
            lambda: build("unknown_run", 1, "m"),
            lambda: build("ambiguous_run", 1, "m", **run),
            lambda: build("ok", 0, "", mesh=mesh, mesh_path="/m", mesh_state_path="/s",
                          child_exit_code=0, **run),
            lambda: build("error", 1, "m", run="r"),
        ]
        for number, make in enumerate(wrong):
            with self.subTest(number), self.assertRaises(ValueError):
                make()
        good = build("resource_stop", 3, "m", stop=dict(stop, record_written=True),
                     mesh_state_path="/s", **run)
        self.assertEqual((set(good), good["stop_reason"]), (KEYS, "thickness"))
        self.assertEqual(set(build("error", 1, "m", child_exit_code=-9)), KEYS)

    def test_a_number_that_is_not_finite_is_never_written(self):
        from core import mesh_json
        body = mesh_json.build_body(
            "ok", 0, "", project="p", run="r", run_folder="/p/r", mesh_path="/m", mesh_state_path="/s",
            mesh=dict(dict.fromkeys(MESH_FIELDS, 1), size=float("inf")))
        with self.assertRaises(ValueError):
            mesh_json.dumps(body)

    def test_the_net_reads_a_child_body_strictly(self):
        from core import mesh_json
        good = well_formed_ok_body()
        self.assertEqual(mesh_json.read_child_body(good, 0)["status"], "ok")
        other = json.loads(good)
        other.pop("note")
        for data, code in ((good, 3), (b"", 0), (good + good, 0), (b"text\n" + good, 0),
                           (json.dumps(other).encode(), 0),
                           (good.replace(b'"mesh"', b'"run"'), 0),
                           (good.replace(b'"ok"', b'"resource_stop"'), 0)):
            with self.subTest(data=data[:12], code=code):
                self.assertIsNone(mesh_json.read_child_body(data, code))


class HumanGoldenTests(unittest.TestCase):
    """The commands WITHOUT --json give what the parent commit gave, byte for byte (exit code,
    stdout, stderr; the projects path normalised). ONE case of the golden is not a capture of
    8b8050e: stdout and stdout_sha256 of `no_project_word` (the case that prints cli.USAGE) were set
    by hand when the entry `fea status` joined USAGE, and the same case was set by hand a second
    time when the USAGE entry's wording was corrected; the key `commit` was kept. The same case was
    set by hand a third time when the entry `fea materials` joined USAGE, and a fourth time when
    the wording of that entry was corrected; the key `commit` was kept. Set by hand a fifth time in
    GM.6.2.b, when the entry `fea mcp` joined USAGE: the text had not followed the USAGE changes of
    the leaves before it (the entries start-run, run-status, stop-run and others) and the case was red.
    Set a sixth time in G-H.14.1.b1, from a real call of the door: the entry `fea converge` of USAGE
    had got `[--json]` in GM.20.2.b and the case was red. Set a seventh time in GM.20.2.b2, as text:
    the entry `fea start-study` joined USAGE (stdout and stdout_sha256). Set an eighth time in
    G8.2.2.c, as text: the status lists of `fea view ... --report --json` and `fea view-picture`
    gained load_history (stdout and stdout_sha256). Set a ninth time in G6.5.2.a, as text: the
    entry `fea converge` of USAGE gained `[--watch KIND:TAG,...]` and three lines under it (stdout
    and stdout_sha256); the live compare of this case meshes and was not run then. Set a tenth time
    in G6.5.2.d, as text: the entry `fea converge` of USAGE shows `[--sizes 5,4,3,2.5]` as optional
    and gained two lines under it (stdout and stdout_sha256); the text was compared live with ONE
    call of the door for this case alone (`fea mesh` with no project word), which meshes nothing.
    Set again in G7.1.2.f, as text: the entries `fea copy-run` and `fea edit-run` of USAGE gained the
    four --centrifugal-... words and three lines (stdout and stdout_sha256; the text is
    "Which project? Try:  fea list" and cli.USAGE, checked equal before the digest was set)."""

    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(cases.GOLDEN_FILE.read_text(encoding="utf-8"))

    def test_golden_is_the_record_of_the_parent_commit(self):
        self.assertEqual(self.golden["commit"], "8b8050e259420e22de98974cbf1cef4264a27776")
        self.assertEqual(tuple(self.golden["cases"]), cases.HUMAN_NAMES)
        for name, saved in self.golden["cases"].items():
            with self.subTest(name):
                self.assertEqual(saved["stdout_sha256"], cases.digest(saved["stdout"]))
                self.assertEqual(saved["stderr_sha256"], cases.digest(saved["stderr"]))
        codes = {name: saved["code"] for name, saved in self.golden["cases"].items()}
        self.assertEqual(codes, {
            "no_project_word": 1, "unknown_project": 1, "m8_unknown_run": 1, "m9_which_run": 1,
            "m1_tet_10": 0, "m3_tet_15": 3, "m5_size_and_target": 1, "m6_size_abc": 2,
            "m13_hex_15_on_tet_stop": 3, "m2_hex_10": 0, "m4_hex_1": 3, "m12_prep_hex_10": 0,
            "m12_hex_15": 3, "m14_tet_1": 3, "mesh_cli_help": 0})
        self.assertNotIn("--json", self.golden["cases"]["mesh_cli_help"]["stdout"])

    def test_every_human_case_is_unchanged(self):
        now = human()
        for name in cases.HUMAN_NAMES:
            saved = self.golden["cases"][name]
            with self.subTest(name):
                self.assertEqual(now[name]["code"], saved["code"])
                if name in cases.ARGPARSE_CASES and not cases.same_python(self.golden):
                    continue
                self.assertEqual(now[name]["stdout"], saved["stdout"])
                self.assertEqual(now[name]["stderr"], saved["stderr"])


if __name__ == "__main__":
    unittest.main()
