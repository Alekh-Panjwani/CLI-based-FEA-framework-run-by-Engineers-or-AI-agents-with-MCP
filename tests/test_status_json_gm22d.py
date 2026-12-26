"""GM.2.2.d: `fea status <project> --json` (cli.status_json) and the MCP tool project_status.

One test per row id of the leaf's case table. Door D is the command as a REAL child process
(`python cli.py status ...`, FEA_NO_GUI=1, stdin closed) on fixture W of tests/_gm22b_fixture.py
(project mbeam: rt tet solved, rh hex solved, rm meshed only, r0 and rbad never meshed; project
zeta: z1 never meshed; a second, empty workspace). The expected values are what the fixture DID to
each run, never a listing. Rows that change a file work on their own copy of the workspace.

Every row reads the command's stdout through ONE helper (one_object), which FAILS BY ASSERTION when
the text is not exactly one JSON object, and the exit code is asserted BEFORE the body is read.
"exit N" in a row means: the process code is N AND the body's exit_code is N.
The manifest of the WHOLE workspace (path, size, sha256, mtime_ns) is taken around every status call
(the helper `status`, and test_x2 which reads the raw stdout): a status call is a read in every row.
"""

import asyncio
import contextlib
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

from core import run_layout
from mcp_server import coverage
from mcp_server.server import build_server
from tests import _gm12d_cases as cases
from tests import _gm22b_fixture as fixture
from tests import _project_builder as beam
from tests import test_mcp_tools_gm22b as gm22b    # its launch spy, used not copied

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["command", "status", "exit_code", "read_only", "message", "project"]
PROJECT_KEYS = ["name", "has_geometry", "has_manifest", "runs"]
MESH_KEYS = ["mesh_state", "mesh_reason", "mesh_previous", "mesh_before_build", "mesh_error"]
TYPE_KEYS = ["analysis_type", "analysis_type_error"]      # G5.1.2.d3 (cli.run_type_keys), right after marks
RUN_KEYS = ["name", "marks", *TYPE_KEYS, *MESH_KEYS]
STATIC = {"analysis_type": "static", "analysis_type_error": None}     # every run of fixture W has no ANALYSIS
MARK_WORDS = ("meshed", "solved", "summary", "report")
STATUS_WORDS = {"ok": 0, "unknown_project": 1, "usage_error": 2, "error": 1}
ENVELOPE_KEYS = ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"]
# The tools of the server at the parent commit, in the order of a listing.
TOOLS_BEFORE = ["server_info", "list_projects", "list_geometry", "find_entity", "presolve_check",
                "run_summary", "reaction"]
STATE_WORDS = ("NO_STATE", "FILE_MISSING", "STALE", "CANNOT_CHECK", "CURRENT", "STOPPED")
# The ONE schema line of the docstring of cli.status_json that lists the keys of the project entry
# and of a run in it (row U7).
ENTRY_LINE = "name, has_geometry, has_manifest, runs: [{name, marks}]"
# The word a counted run_config.py writes to stderr each time the code of the file runs (rows W1 to W5).
RC_WORD = "RC_RAN_GM22D"
# What the fixture did to each run of mbeam (the test's own knowledge): run -> (a mesh was built, it was solved).
DID = {"rt": (True, True), "rh": (True, True), "rm": (True, False), "r0": (False, False), "rbad": (False, False)}
# Rows M1 to M6: (project, run) -> (mesh_state, mesh_previous).
STATES = {("mbeam", "rt"): ("CURRENT", "tet, 10 mm"), ("mbeam", "rh"): ("CURRENT", "hex, 40x4x4 divisions"),
          ("mbeam", "rm"): ("CURRENT", "tet, 10 mm"), ("mbeam", "r0"): ("NO_STATE", ""),
          ("mbeam", "rbad"): ("NO_STATE", ""), ("zeta", "z1"): ("NO_STATE", "")}
MESH_STATUS_CODE = (
    "import json, sys, cli\n"
    "found = cli.mesh_status(sys.argv[1], sys.argv[2])\n"
    "print(json.dumps({'mesh_state': found.state, 'mesh_reason': found.reason, "
    "'mesh_previous': found.previous, 'mesh_before_build': found.before_build}))\n")


class FX:
    """The module's fixture (setUpModule): fixture W, built once; the rows that only read share it."""
    bodies = {}
    copies = 0


def setUpModule():
    FX.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(FX.tmp.cleanup)
    built = fixture.build(FX.tmp.name)
    FX.workspace, FX.projects, FX.empty = built["workspace"], built["projects"], built["empty"]
    FX.scratch = Path(FX.tmp.name).resolve() / "scratch"
    FX.scratch.mkdir()
    FX.bodies = {}


class _Rows(unittest.TestCase):
    maxDiff = None

    def start(self, workspace, words) -> tuple:
        """(exit code, stdout, stderr) of the real child process `python cli.py <words>`."""
        done = cases.start(workspace, cases.FEA, list(words))
        return done.returncode, done.stdout.decode("utf-8"), done.stderr.decode("utf-8", "replace")

    def one_object(self, text: str) -> dict:
        """The ONE reader of a stdout: the text is exactly one JSON object, or the row FAILS (an
        assertion, never an error raised out of the test)."""
        try:
            body, end = json.JSONDecoder().raw_decode(text)
        except ValueError as error:
            self.fail(f"stdout is not one JSON object ({error}):\n{text[:1500]!r}")
        self.assertEqual(text[end:].strip(), "", "stdout holds more than the one JSON object")
        self.assertIsInstance(body, dict, "stdout is JSON but no object")
        return body

    def status(self, workspace, words, code: int, word: str, absent: str | None = None) -> dict:
        """The body of `fea status <words>`: exit code first, then the one object, then what holds
        in EVERY body (the six keys, command, status, exit_code == the process code, read_only,
        message and project as the status word asks). The manifest of the whole workspace is taken
        around the call and must be equal; the child's stderr is kept in self.last_stderr."""
        before = fixture.manifest(workspace)
        got, out, err = self.start(workspace, ["status", *words])
        after = fixture.manifest(workspace)
        self.last_stderr = err
        self.assertEqual(got, code, f"exit code of fea status {' '.join(words)}\nstdout: {out[:800]}\nstderr: {err[-800:]}")
        self.assertEqual(after, before, f"fea status {' '.join(words)} changed the workspace")
        if absent is not None:
            self.assertNotIn(absent, out)
        body = self.one_object(out)
        self.assertEqual(list(body), KEYS)
        self.assertEqual(body["command"], "status")
        self.assertEqual(body["status"], word)
        self.assertEqual(body["exit_code"], code)
        self.assertEqual(STATUS_WORDS[word], code)
        self.assertIs(body["read_only"], True)
        if word == "ok":
            self.assertIsNone(body["message"])
            self.assertEqual(list(body["project"]), PROJECT_KEYS)
            for run in body["project"]["runs"]:
                self.assertEqual(list(run), RUN_KEYS)
        else:
            self.assertIsInstance(body["message"], str)
            self.assertTrue(body["message"].strip(), "the message is empty")
            self.assertIsNone(body["project"])
        return body

    def w_body(self, project: str) -> dict:
        """The ok body of `status <project> --json` on fixture W (read once, then shared)."""
        if project not in FX.bodies:
            FX.bodies[project] = self.status(FX.workspace, [project, "--json"], 0, "ok")
        return FX.bodies[project]

    def run_of(self, body: dict, name: str) -> dict:
        found = [run for run in body["project"]["runs"] if run["name"] == name]
        self.assertEqual(len(found), 1, f"the run {name} stands {len(found)} times in the body")
        return found[0]

    def yes_no(self, run: dict) -> tuple:
        """THE one table: (mesh yes, result yes) = ("meshed" in marks, "solved" in marks); marks is a
        list of the four mark words, none twice; anything else fails the row."""
        marks = run["marks"]
        self.assertIsInstance(marks, list)
        for mark in marks:
            self.assertIn(mark, MARK_WORDS)
        self.assertEqual(len(marks), len(set(marks)))
        return "meshed" in marks, "solved" in marks

    def mesh_status_child(self, workspace, project: str, run: str) -> dict:
        """cli.mesh_status(project, run) called in a child `python -c` bound to the workspace."""
        env = dict(os.environ, FEA_WORKSPACE=str(workspace), FEA_NO_GUI="1", PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, "-c", MESH_STATUS_CODE, project, run], cwd=str(ROOT), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-1500:])
        return self.one_object(done.stdout.decode("utf-8"))

    def copy(self) -> tuple:
        """(workspace, mbeam folder) of a copy of fixture W of this row's own."""
        FX.copies += 1
        workspace = FX.scratch / f"copy_{FX.copies}" / "ws"
        shutil.copytree(FX.workspace, workspace, symlinks=True)
        return workspace, workspace / "projects" / "mbeam"

    def others_as_d0(self, body: dict, changed: str) -> None:
        """Every run of mbeam but `changed` is in the body exactly as on the untouched fixture."""
        for name in DID:
            if name != changed:
                self.assertEqual(self.run_of(body, name), self.run_of(self.w_body("mbeam"), name), name)

    def tool_inproc(self, workspace, arguments: dict) -> tuple:
        """(the protocol result, the launch calls the spy saw) of tool door (i) bound to `workspace`:
        the server object's call_tool("project_status", arguments) in process; the manifest of the
        whole workspace is equal around the call."""
        server = build_server()
        before = fixture.manifest(workspace)
        with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(workspace)}), gm22b.launch_spy() as launches:
            result = asyncio.run(asyncio.wait_for(server.call_tool("project_status", arguments),
                                                  fixture.CALL_LIMIT))
        self.assertEqual(fixture.manifest(workspace), before, "the tool call changed the workspace")
        return result, launches

    def envelope_of(self, result) -> dict:
        answer = result.structuredContent
        self.assertIsInstance(answer, dict)
        self.assertEqual(list(answer), ENVELOPE_KEYS)
        self.assertNotIn("Traceback", json.dumps(answer))
        return answer


class DoorD(_Rows):
    """Rows D0, S2*, A1, M1 to M6 and D1 to D5: the command on fixture W; nothing is changed."""

    def test_d0(self):
        before = fixture.manifest(FX.workspace)
        body = self.status(FX.workspace, ["mbeam", "--json"], 0, "ok")
        self.assertEqual(fixture.manifest(FX.workspace), before, "the command changed the workspace")
        self.assertEqual(body["project"]["name"], "mbeam")
        self.assertIs(body["project"]["has_geometry"], True)
        self.assertIs(body["project"]["has_manifest"], True)
        # --json may stand before the project word: the same body
        self.assertEqual(self.status(FX.workspace, ["--json", "mbeam"], 0, "ok"), body)

    def test_s2n(self):
        names = [run["name"] for run in self.w_body("mbeam")["project"]["runs"]]
        self.assertEqual(len(names), 5)
        self.assertEqual(sorted(names), sorted(DID))

    def marks_row(self, run: str) -> None:
        self.assertEqual(self.yes_no(self.run_of(self.w_body("mbeam"), run)), DID[run], run)

    def test_s2t(self):
        self.marks_row("rt")

    def test_s2h(self):
        self.marks_row("rh")

    def test_s2m(self):
        self.marks_row("rm")
        self.assertEqual(self.run_of(self.w_body("mbeam"), "rm")["marks"], ["meshed"])

    def test_s20(self):
        self.marks_row("r0")

    def test_s2b(self):
        self.marks_row("rbad")

    def test_s2z(self):
        before = fixture.manifest(FX.workspace)
        body = self.status(FX.workspace, ["zeta", "--json"], 0, "ok")
        self.assertEqual(fixture.manifest(FX.workspace), before)
        self.assertEqual(body["project"]["name"], "zeta")
        self.assertEqual([run["name"] for run in body["project"]["runs"]], ["z1"])
        self.assertEqual(self.yes_no(self.run_of(body, "z1")), (False, False))

    def test_a1(self):
        code, out, err = self.start(FX.workspace, ["list", "--json"])
        self.assertEqual(code, 0, err[-800:])
        listed = {entry["name"]: entry for entry in self.one_object(out)["projects"]}
        self.assertEqual(sorted(listed), ["mbeam", "zeta"])
        for project in ("mbeam", "zeta"):
            entry = json.loads(json.dumps(self.w_body(project)["project"]))
            for run in entry["runs"]:
                for key in MESH_KEYS:
                    del run[key]
            self.assertEqual(entry, listed[project], project)

    def state_row(self, project: str, run: str) -> None:
        state, previous = STATES[(project, run)]
        got = self.run_of(self.w_body(project), run)
        expected = {"mesh_state": state, "mesh_reason": "", "mesh_previous": previous,
                    "mesh_before_build": False, "mesh_error": None}
        self.assertEqual({key: got[key] for key in MESH_KEYS}, expected)
        self.assertEqual({key: got[key] for key in TYPE_KEYS}, STATIC)      # G5.1.2.d3
        child = self.mesh_status_child(FX.workspace, project, run)
        self.assertEqual({key: got[key] for key in child}, child)

    def test_m1(self):
        self.state_row("mbeam", "rt")

    def test_m2(self):
        self.state_row("mbeam", "rh")

    def test_m3(self):
        self.state_row("mbeam", "rm")

    def test_m4(self):
        self.state_row("mbeam", "r0")

    def test_m5(self):
        self.state_row("mbeam", "rbad")

    def test_m6(self):
        self.state_row("zeta", "z1")

    def test_d1(self):
        before = fixture.manifest(FX.workspace)
        body = self.status(FX.workspace, ["nosuch", "--json"], 1, "unknown_project")
        self.assertEqual(fixture.manifest(FX.workspace), before)
        self.assertIn("nosuch", body["message"])

    def test_d2(self):
        for words in (["mbeam", "--json", "extra"], ["mbeam", "extra", "--json"]):
            with self.subTest(words=words):
                self.status(FX.workspace, words, 2, "usage_error")

    def test_d3(self):
        self.status(FX.workspace, ["--json"], 2, "usage_error")

    def test_d4(self):
        body = self.status(FX.workspace, ["mbeam"], 2, "usage_error")
        self.assertIn("--json", body["message"])

    def test_d5(self):
        self.status(FX.empty, ["mbeam", "--json"], 1, "unknown_project")


class OwnCopy(_Rows):
    """Rows M7 to M11 and X1 to X4: each changes a file, each on its own copy of fixture W."""

    def rm_body(self, workspace, absent=None) -> tuple:
        body = self.status(workspace, ["mbeam", "--json"], 0, "ok", absent=absent)
        return body, self.run_of(body, "rm")

    def test_m7(self):
        workspace, mbeam = self.copy()
        beam.write_run(mbeam, "rs15", loads=fixture.LOAD)
        code, meshed = fixture.direct(workspace, ["mesh", "mbeam", "rs15", "--size", "15", "--json"])
        self.assertEqual((code, meshed["status"], meshed["stop_reason"]), (3, "resource_stop", "thickness"))
        body = self.status(workspace, ["mbeam", "--json"], 0, "ok")
        self.assertEqual(self.run_of(body, "rs15"), {
            "name": "rs15", "marks": ["meshed"], **STATIC, "mesh_state": "STOPPED", "mesh_reason": "thickness",
            "mesh_previous": "tet, 15 mm", "mesh_before_build": False, "mesh_error": None})

    def test_m8(self):
        from meshing import mesh_run_state
        workspace, mbeam = self.copy()
        mesh_run_state.set_stop(run_layout.run_root(mbeam, "rm"), "thickness", "stop written by row M8",
                                before_build=True)
        child = self.mesh_status_child(workspace, "mbeam", "rm")
        self.assertEqual((child["mesh_state"], child["mesh_before_build"]), ("STOPPED", True))
        _, rm = self.rm_body(workspace)
        self.assertEqual((rm["mesh_state"], rm["mesh_before_build"], rm["mesh_error"]), ("STOPPED", True, None))
        self.assertEqual({key: rm[key] for key in child}, child)

    def test_m9(self):
        workspace, mbeam = self.copy()
        mesh = run_layout.mesh_file(run_layout.run_root(mbeam, "rm"))
        self.assertTrue(mesh.is_file())
        shutil.move(str(mesh), str(FX.scratch / "m9_mesh_moved_away.msh"))
        _, rm = self.rm_body(workspace)
        self.assertEqual((rm["marks"], rm["mesh_state"], rm["mesh_previous"], rm["mesh_error"]),
                         ([], "FILE_MISSING", "tet, 10 mm", None))

    def test_m10(self):
        workspace, mbeam = self.copy()
        run_layout.mesh_state_file(run_layout.run_root(mbeam, "rm")).write_text("{}", encoding="utf-8")
        _, rm = self.rm_body(workspace)
        self.assertEqual((rm["marks"], rm["mesh_state"], rm["mesh_error"]), (["meshed"], "CANNOT_CHECK", None))
        self.assertIn("version", rm["mesh_reason"])

    def test_m11(self):
        workspace, mbeam = self.copy()
        manifest = run_layout.manifest_file(run_layout.run_root(mbeam, "rt"))
        with open(manifest, "a", encoding="utf-8") as handle:
            handle.write("\n")
        body = self.status(workspace, ["mbeam", "--json"], 0, "ok")
        rt = self.run_of(body, "rt")
        self.assertIn("meshed", rt["marks"])
        self.assertEqual((rt["mesh_state"], rt["mesh_error"]), ("STALE", None))
        self.assertIn("tagged faces and edges", rt["mesh_reason"])

    def test_x1(self):
        workspace, mbeam = self.copy()
        run_layout.mesh_state_file(run_layout.run_root(mbeam, "rm")).write_text("[]", encoding="utf-8")
        body, rm = self.rm_body(workspace)
        self.assertIsNone(rm["mesh_state"])
        self.assertIsInstance(rm["mesh_error"], str)
        self.assertTrue(rm["mesh_error"].startswith("AttributeError"), rm["mesh_error"])
        self.assertEqual((rm["mesh_reason"], rm["mesh_previous"], rm["mesh_before_build"]), (None, None, None))
        self.assertEqual(rm["marks"], ["meshed"])
        self.others_as_d0(body, "rm")

    def append_to_rm_config(self, mbeam: Path, line: str) -> None:
        with open(run_layout.config_file(run_layout.run_root(mbeam, "rm")), "a", encoding="utf-8") as handle:
            handle.write(f"\n{line}\n")

    def test_x2(self):
        workspace, mbeam = self.copy()
        self.append_to_rm_config(mbeam, 'print("NOISE_GM22D")')
        before = fixture.manifest(workspace)
        got, out, err = self.start(workspace, ["status", "mbeam", "--json"])
        self.assertEqual(got, 0, err[-800:])
        self.assertEqual(fixture.manifest(workspace), before, "the command changed the workspace")
        self.assertNotIn("NOISE_GM22D", out)
        body = self.one_object(out)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        # the configuration WAS executed (the row can fail): its print went to stderr
        self.assertIn("NOISE_GM22D", err)

    def test_x3(self):
        workspace, mbeam = self.copy()
        self.append_to_rm_config(mbeam, 'raise RuntimeError("BOOM_GM22D")')
        body, rm = self.rm_body(workspace)
        self.assertIsNone(rm["mesh_state"])
        self.assertIsInstance(rm["mesh_error"], str)
        self.assertIn("RuntimeError", rm["mesh_error"])
        self.assertIn("BOOM_GM22D", rm["mesh_error"])
        # G5.1.2.d3: the type reader ran the same file: null with its error, never static
        self.assertIsNone(rm["analysis_type"])
        self.assertIn("BOOM_GM22D", rm["analysis_type_error"])
        self.others_as_d0(body, "rm")

    def test_x4(self):
        workspace, mbeam = self.copy()
        self.append_to_rm_config(mbeam, "raise SystemExit(7)")
        _, rm = self.rm_body(workspace)
        self.assertIsNone(rm["mesh_state"])
        self.assertEqual(rm["mesh_error"], "SystemExit: 7")
        self.assertEqual((rm["analysis_type"], rm["analysis_type_error"]), (None, "SystemExit: 7"))   # G5.1.2.d3

    def tool_ok(self, workspace) -> dict:
        """The envelope of tool door (i) for mbeam on this row's copy: launch count exactly 1, and
        the envelope's status is asserted BEFORE its data is read by the row."""
        result, launches = self.tool_inproc(workspace, {"project": "mbeam"})
        self.assertEqual(len(launches), 1)
        answer = self.envelope_of(result)
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0), answer)
        self.assertIs(result.isError, False)
        return answer

    def test_x2_tool(self):
        """Row X2 through tool door (i) on its own copy: data == the door-D body of that copy."""
        workspace, mbeam = self.copy()
        self.append_to_rm_config(mbeam, 'print("NOISE_GM22D")')
        door_d = self.status(workspace, ["mbeam", "--json"], 0, "ok", absent="NOISE_GM22D")
        answer = self.tool_ok(workspace)
        self.assertEqual(answer["data"], door_d)
        self.assertNotIn("NOISE_GM22D", json.dumps(answer["data"]))
        # the configuration WAS executed in the tool's child (the row can fail): its print stands in
        # the end of the child's stderr, which the envelope gives as stdout_tail when a body was read
        self.assertIn("NOISE_GM22D", answer["stdout_tail"])

    def test_x3_tool(self):
        """Row X3 through tool door (i) on its own copy: data == the door-D body of that copy."""
        workspace, mbeam = self.copy()
        self.append_to_rm_config(mbeam, 'raise RuntimeError("BOOM_GM22D")')
        door_d = self.status(workspace, ["mbeam", "--json"], 0, "ok")
        answer = self.tool_ok(workspace)
        self.assertEqual(answer["data"], door_d)
        rm = self.run_of(answer["data"], "rm")
        self.assertIsNone(rm["mesh_state"])
        self.assertIn("RuntimeError", rm["mesh_error"])
        self.assertIn("BOOM_GM22D", rm["mesh_error"])

    # Rows W1 to W5: the facts of the manual's `writes` cell of the `status` row. How often the code
    # of rm's run_config.py ran is COUNTED by the word that file writes to stderr, never by a file.
    # G5.1.2.d3: the type reader (cli.run_type_keys) imports every run's run_config.py ONCE more,
    # whatever the mesh record holds: each count below is the mesh check's count + TYPE_READ.
    TYPE_READ = 1

    def counted(self, mbeam: Path) -> Path:
        """rm's run folder, after its run_config.py gained a line that writes RC_WORD to stderr."""
        self.append_to_rm_config(mbeam, f'__import__("sys").stderr.write("{RC_WORD}\\n")')
        return run_layout.run_root(mbeam, "rm")

    def rm_and_count(self, workspace) -> tuple:
        """(rm in the body of `status mbeam --json`, how many times the code of rm's run_config.py ran)."""
        _, rm = self.rm_body(workspace)
        return rm, self.last_stderr.count(RC_WORD)

    def test_w1(self):
        """An intact mesh record: the state check is called and rm's run_config.py runs ONCE in it
        (and once more for its analysis type)."""
        workspace, mbeam = self.copy()
        self.counted(mbeam)
        rm, count = self.rm_and_count(workspace)
        self.assertEqual((rm["mesh_state"], rm["mesh_error"]), ("CURRENT", None))
        self.assertEqual(count, 1 + self.TYPE_READ, self.last_stderr[-800:])

    def test_w2(self):
        """The mesh record is `{}` (a mesh file, no stop record): run_config.py runs 0 times."""
        workspace, mbeam = self.copy()
        run_layout.mesh_state_file(self.counted(mbeam)).write_text("{}", encoding="utf-8")
        rm, count = self.rm_and_count(workspace)
        self.assertEqual((rm["marks"], rm["mesh_state"], rm["mesh_error"]), (["meshed"], "CANNOT_CHECK", None))
        self.assertEqual(count, 0 + self.TYPE_READ, self.last_stderr[-800:])

    def test_w3(self):
        """The mesh record is `{"state_version": 1}`: mesh_state null, run_config.py runs 0 times."""
        workspace, mbeam = self.copy()
        run_layout.mesh_state_file(self.counted(mbeam)).write_text('{"state_version": 1}', encoding="utf-8")
        rm, count = self.rm_and_count(workspace)
        self.assertIsNone(rm["mesh_state"])
        self.assertIsInstance(rm["mesh_error"], str)
        self.assertTrue(rm["mesh_error"].startswith("TypeError"), rm["mesh_error"])
        self.assertEqual(count, 0 + self.TYPE_READ, self.last_stderr[-800:])

    def test_w4(self):
        """The record of the mesh's inputs is moved away: the check is called and ends before the
        configuration is loaded: STALE, run_config.py runs 0 times."""
        workspace, mbeam = self.copy()
        record = run_layout.mesh_inputs_for_mesh(run_layout.mesh_file(self.counted(mbeam)))
        self.assertTrue(record.is_file())
        shutil.move(str(record), str(FX.scratch / "w4_mesh_inputs_moved_away.json"))
        rm, count = self.rm_and_count(workspace)
        self.assertEqual((rm["mesh_state"], rm["mesh_error"]), ("STALE", None))
        self.assertIn("rebuild once to record the mesh inputs", rm["mesh_reason"])
        self.assertEqual(count, 0 + self.TYPE_READ, self.last_stderr[-800:])

    def test_w5(self):
        """A stop-only record WITHOUT the key before_build, written by the pipeline's own writer on
        a run with no mesh record (the mesh file stays): STOPPED with mesh_before_build TRUE,
        mesh_previous "", the mark "meshed", and run_config.py runs 0 times."""
        from meshing import mesh_run_state
        workspace, mbeam = self.copy()
        run_dir = self.counted(mbeam)
        state_file = run_layout.mesh_state_file(run_dir)
        shutil.move(str(state_file), str(FX.scratch / "w5_mesh_state_moved_away.json"))
        mesh_run_state.set_stop(run_dir, "thickness", "stop written by row W5", create=True)
        written = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertNotIn("element_size", written)
        self.assertEqual(sorted(written["stop"]), ["message", "reason"])
        rm, count = self.rm_and_count(workspace)
        self.assertEqual(rm, {"name": "rm", "marks": ["meshed"], **STATIC, "mesh_state": "STOPPED", "mesh_reason": "thickness",
                              "mesh_previous": "", "mesh_before_build": True, "mesh_error": None})
        self.assertEqual(count, 0 + self.TYPE_READ, self.last_stderr[-800:])


class Unit(_Rows):
    """Row E1: the branch no command line reaches (anything raised outside one run's state check)."""

    def test_e1(self):
        import cli
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", FX.projects), \
                mock.patch.object(cli, "list_runs", side_effect=RuntimeError("E1_BOOM")), \
                contextlib.redirect_stdout(out):
            code = cli.main(["status", "mbeam", "--json"])
        self.assertEqual(code, 1)
        body = self.one_object(out.getvalue())
        self.assertEqual(list(body), KEYS)
        self.assertEqual((body["command"], body["status"], body["exit_code"], body["project"]),
                         ("status", "error", 1, None))
        self.assertIn("E1_BOOM", body["message"])
        self.assertIn("RuntimeError", body["message"])


class ToolDoor(_Rows):
    """Rows T1, T1z, T2, T2z, F2a and F2b: the MCP tool project_status at door (i), the server object
    in process with the runner's launch calls counted by the spy of tests/test_mcp_tools_gm22b.py,
    and at door (ii), ONE real `python -m mcp_server` stdio session."""

    @classmethod
    def setUpClass(cls):
        cls.session = fixture.StdioSession(FX.workspace, FX.scratch / "gm22d_stdio_stderr.txt")
        cls.addClassCleanup(cls.session.close)

    def inproc(self, arguments: dict) -> tuple:
        """(the protocol result, the launch calls the spy saw) of door (i); the manifest of the
        whole workspace is equal around the call."""
        return self.tool_inproc(FX.workspace, arguments)

    def stdio(self, arguments: dict):
        """The protocol result of door (ii); manifest equal around the call, no traceback on the
        server's stderr."""
        before = fixture.manifest(FX.workspace)
        result = self.session.call("project_status", arguments)
        self.assertEqual(fixture.manifest(FX.workspace), before, "the tool call changed the workspace")
        self.assertNotIn("Traceback", self.session.stderr())
        return result

    def ok_row(self, result, project: str) -> None:
        answer = self.envelope_of(result)
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0), answer)
        self.assertEqual(answer["data"], self.w_body(project))
        self.assertIs(result.isError, False)

    def refused_row(self, result, word: str) -> None:
        answer = self.envelope_of(result)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("refused", False, None), answer)
        self.assertEqual(answer["data"], {})
        # the words of the names guard's own unknown-project branch (mcp_server.names_guard.project_folder)
        for words in (f"{word!r} is not a project of", "(the exact, full name is needed)"):
            self.assertIn(words, answer["summary"])
        self.assertIs(result.isError, True)

    def test_t1(self):
        result, launches = self.inproc({"project": "mbeam"})
        self.assertEqual(len(launches), 1)
        self.ok_row(result, "mbeam")

    def test_t1z(self):
        result, launches = self.inproc({"project": "zeta"})
        self.assertEqual(len(launches), 1)
        self.ok_row(result, "zeta")
        self.assertEqual([run["name"] for run in self.envelope_of(result)["data"]["project"]["runs"]], ["z1"])

    def test_t2(self):
        self.ok_row(self.stdio({"project": "mbeam"}), "mbeam")

    def test_t2z(self):
        result = self.stdio({"project": "zeta"})
        self.ok_row(result, "zeta")
        self.assertEqual([run["name"] for run in self.envelope_of(result)["data"]["project"]["runs"]], ["z1"])

    def test_f2a_inproc(self):
        result, launches = self.inproc({"project": "zet"})
        self.assertEqual(len(launches), 0, "a process was started for the prefix 'zet'")
        self.refused_row(result, "zet")

    def test_f2a_stdio(self):
        self.refused_row(self.stdio({"project": "zet"}), "zet")

    def test_f2b_inproc(self):
        result, launches = self.inproc({"project": "nosuch"})
        self.assertEqual(len(launches), 0, "a process was started for the unknown project 'nosuch'")
        self.refused_row(result, "nosuch")

    def test_f2b_stdio(self):
        self.refused_row(self.stdio({"project": "nosuch"}), "nosuch")


class Surface(_Rows):
    """Rows U2, U4 and U7: the coverage entry, the tool list at both doors, the schema docstring."""

    def test_u2(self):
        import cli
        entry = coverage.load()["status"]
        self.assertEqual(entry["tool"], "project_status")
        self.assertIs(entry["writes"], False)
        self.assertEqual(entry["parameters"], {"project": {"type": "project", "required": True}})
        self.assertEqual(entry["argv"], ["status", {"value": "project"}, "--json"])
        self.assertEqual(entry["body"], {"command": "status", "status_key": "status", "exit_code_key": "exit_code"})
        self.assertEqual(entry["path_keys"], [])
        self.assertEqual(entry["statuses"], {
            "ok": {"exit_code": 0, "envelope": "ok"},
            "unknown_project": {"exit_code": 1, "envelope": "error"},
            "usage_error": {"exit_code": 2, "envelope": "error"},
            "error": {"exit_code": 1, "envelope": "error"}})
        self.assertEqual({word: spec["exit_code"] for word, spec in entry["statuses"].items()},
                         dict(cli.STATUS_EXIT_CODES))
        self.assertEqual(dict(cli.STATUS_EXIT_CODES), STATUS_WORDS)

    def test_u4(self):
        expected = [*TOOLS_BEFORE, "project_status", "list_materials", "new_project", "setup_run", "mesh_run",
                    "render_report", "start_run", "run_status", "stop_run",
                    "copy_run", "rename_run", "rename_project", "edit_run", "untag", "start_convergence_study",
                    "render_picture",     # GM.20.2.c1
                    "start_determinism_check"]     # GM.20.2.c
        listed = asyncio.run(build_server().list_tools())
        self.assertEqual([tool.name for tool in listed], expected)
        own = [tool for tool in listed if tool.name == "project_status"]      # taken by name
        self.assertEqual(len(own), 1)
        self.assertEqual(own[0].inputSchema, {"type": "object", "properties": {"project": {"type": "string"}},
                                              "required": ["project"], "additionalProperties": False})
        session = fixture.StdioSession(FX.workspace, FX.scratch / "gm22d_u4_stderr.txt")
        try:
            names = [tool.name for tool in session.list_tools()]
        finally:
            stderr = session.close()
        self.assertEqual(names, expected)
        self.assertNotIn("Traceback", stderr)

    def test_u7(self):
        import cli
        doc = cli.status_json.__doc__
        lines = [line.strip() for line in doc.splitlines()]
        # The lines that DEFINE a key, not any occurrence of the word. The six keys of every body
        # and the five mesh_ keys of a run: each stands at the START of exactly one schema line (the
        # key, then at least two blanks, then its meaning).
        for key in [*KEYS, *MESH_KEYS]:
            own = [line for line in lines if line.startswith(key + "  ")]
            self.assertEqual(len(own), 1, f"{len(own)} schema lines of the docstring define the key {key!r}: {own}")
        # The keys of the project entry and of a run in it: the ONE schema line that lists them.
        self.assertEqual(lines.count(ENTRY_LINE), 1, "the schema line of the project entry's keys")
        for key in [*PROJECT_KEYS, "name", "marks"]:
            self.assertIn(key, ENTRY_LINE.replace(":", ",").replace("[{", " ").replace("}]", "").replace(",", " ").split())
        for word in [*STATUS_WORDS, *STATE_WORDS, *MARK_WORDS]:
            self.assertIn(f'"{word}"', doc)


if __name__ == "__main__":
    unittest.main()
