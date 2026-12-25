"""
GM.20.2.b: `fea converge <project> [run] --sizes a,b[,c] [--force] --json` answers with ONE JSON
object on stdout (core/study_json.py).

No mesher and no solver: the two mesh build doors (tools.mesh_menu.build_run_mesh and
build_run_hex_mesh), run.run, the base run's mesh state, the hex geometry reader and the STEP
lookup are stand-ins (those of tests/test_convergence_exit_code.py and
tests/test_convergence_hex_g682a.py). Scratch: the folder named by FEA_TEST_SCRATCH when it is
set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_converge_json_gm202b -v
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import resource_policy as policy
from core import run_layout, study_json
from core.logging_setup import PipelineError
from tests.test_convergence_exit_code import BASE_RUN, _fake_run, _make_project
from tests.test_convergence_hex_g682a import BEAM, GIB, HEX_STATE, TET_STATE, _hex_record, _tet_record
from tools import convergence

PIPELINE_ROOT = Path(cli.__file__).resolve().parent


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


class Door:
    """One call of the --json door of tools.convergence with stand-ins; what it wrote and returned."""

    def __init__(self, state=TET_STATE, exit_codes=None, run_effect=None, tet_effect=None):
        self.tet = mock.Mock(name="build_run_mesh", side_effect=tet_effect)
        self.hex = mock.Mock(name="build_run_hex_mesh")
        self.run = mock.Mock(name="run.run", side_effect=run_effect or _fake_run(exit_codes or {}))
        self.state = state
        self.stdout = self.stderr = ""
        self.code = None

    def call(self, project, words, run=BASE_RUN):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("run.run", self.run), \
             mock.patch("tools.mesh_menu.build_run_mesh", self.tet), \
             mock.patch("tools.mesh_menu.build_run_hex_mesh", self.hex), \
             mock.patch("meshing.mesh_sizing.hex_geometry", return_value=dict(BEAM)), \
             mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                        return_value={"step_path": Path("beam.step")}), \
             mock.patch("meshing.mesh_run_state.load_state", return_value=self.state), \
             mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
             mock.patch("core.logging_setup.setup_logging"), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.code = convergence.main([str(project), run, *words, "--json"])
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return self.body()

    def body(self) -> dict:
        """stdout is exactly ONE JSON object and one newline; it agrees with the return code."""
        body = json.loads(self.stdout)
        assert self.stdout == study_json.dumps(body), "stdout is not one body and one newline"
        assert study_json.read_child_body(self.stdout.encode(), self.code) == body
        return body


def _manifest_file(project: Path) -> Path:
    return run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN))


def _children(project: Path) -> list[str]:
    studies = run_layout.studies_dir(run_layout.run_root(project, BASE_RUN))
    return sorted(p.name for p in studies.iterdir()) if studies.is_dir() else []


class ProjectCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(self._tmp.cleanup)
        self.project = _make_project(Path(self._tmp.name))


class B1B2RecordedStudy(ProjectCase):

    def test_b1_tet_two_sizes_ok(self):
        door = Door()
        body = door.call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"], door.code, body["message"]), ("ok", 0, 0, ""))
        self.assertEqual((body["command"], body["project"], body["run"]), ("converge", "proj", BASE_RUN))
        self.assertEqual(body["sizes"], [5.0, 4.0])
        self.assertEqual(body["failed"], [])
        self.assertEqual(body["manifest"], json.loads(_manifest_file(self.project).read_text()))
        self.assertEqual(self.project.resolve() / body["manifest_path"], _manifest_file(self.project).resolve())
        self.assertEqual([r["element_size"] for r in body["manifest"]["records"]], [5.0, 4.0])
        self.assertNotIn("hex_plan", body)
        self.assertNotIn("divisions", body["manifest"]["records"][0])
        self.assertEqual((door.tet.call_count, door.run.call_count, door.hex.call_count), (2, 2, 0))
        # The human text of the study went to stderr, the report included.
        self.assertIn("MESH CONVERGENCE", door.stderr)
        self.assertIn("RESULT", door.stderr)
        self.assertEqual(sorted(body), sorted(["command", "status", "exit_code", "message", "project",
                                               "run", "sizes", "failed", "manifest_path", "manifest",
                                               "displacement_verdict", "stress_verdict"]))

    def test_b1_manifest_holds_sizes_of_an_earlier_call(self):
        Door().call(self.project, ["--sizes", "5,4"])
        body = Door().call(self.project, ["--sizes", "3"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["sizes"], [3.0])
        self.assertEqual([r["element_size"] for r in body["manifest"]["records"]], [5.0, 4.0, 3.0])

    def test_b2_hex_base_plan_divisions_and_not_established(self):
        door = Door(HEX_STATE)
        body = door.call(self.project, ["--sizes", "10,5"])
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        self.assertEqual(body["hex_plan"], [{"size": 10.0, "divisions": [40, 4, 4], "nodes": 3665},
                                            {"size": 5.0, "divisions": [80, 4, 4], "nodes": 7265}])
        self.assertEqual([(r["mesher_type"], r["divisions"]) for r in body["manifest"]["records"]],
                         [("hex", [40, 4, 4]), ("hex", [80, 4, 4])])
        self.assertEqual(body["manifest"], json.loads(_manifest_file(self.project).read_text()))
        self.assertEqual((door.tet.call_count, door.hex.call_count), (0, 2))
        # Refined along the length only (40 -> 80, 4 x 4 across in both); the stand-in moves the
        # displacement by 1 percent (10.1 -> 10.2 mm), inside the threshold: not "converged".
        self.assertEqual(body["displacement_verdict"], "not_established")
        self.assertIn("DISPLACEMENT: CONVERGENCE NOT ESTABLISHED", door.stderr)
        records = body["manifest"]["records"]
        self.assertEqual(body["displacement_verdict"], convergence.displacement_verdict(records))


class B3B4B6FailedSizes(ProjectCase):

    def test_b3_one_size_returns_non_zero(self):
        body = Door(exit_codes={4.0: 2}).call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("size_failed", 2))
        self.assertEqual(body["failed"], [{"element_size": 4.0, "exit_code": 2,
                                           "run_name": run_layout.child_ref(BASE_RUN, 4)}])
        self.assertEqual([r["element_size"] for r in body["manifest"]["records"]], [5.0])
        self.assertIsNone(body["displacement_verdict"])
        self.assertIsNone(body["stress_verdict"])
        self.assertIn("4 mm", body["message"])

    def test_b3_every_size_failed_no_manifest(self):
        body = Door(exit_codes={5.0: 2, 4.0: 2}).call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("size_failed", 2))
        self.assertIsNone(body["manifest"])
        self.assertIsNone(body["manifest_path"])
        self.assertEqual(len(body["failed"]), 2)
        self.assertFalse(_manifest_file(self.project).exists())

    def test_b4_shape_one_a_size_stopped_inside_the_study(self):
        fake = _fake_run({})

        def run(project_dir, run_name, **kwargs):
            if run_layout.child_size(run_name) == 4.0:
                raise policy.ResourceStop("the mesh of 4 mm is above the ceiling", "node_ceiling")
            return fake(project_dir, run_name, **kwargs)

        body = Door(run_effect=run).call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("resource_stop", 3))
        self.assertEqual([(f["element_size"], f["exit_code"]) for f in body["failed"]], [(4.0, 3)])
        self.assertEqual([r["element_size"] for r in body["manifest"]["records"]], [5.0])

    def test_b4_shape_two_a_stop_with_no_outcome(self):
        # A resource stop that LEAVES the study (the loop of the study catches those of a build
        # and of run.run itself): no outcome exists, so the study keys are null, not empty.
        stop = policy.ResourceStop("the study was stopped: not enough memory", "ram_minimum")
        door = Door()
        with mock.patch.object(convergence, "run_convergence_study", side_effect=stop):
            body = door.call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("resource_stop", 3))
        self.assertEqual(body["message"], "the study was stopped: not enough memory")
        self.assertEqual(body["sizes"], [5.0, 4.0])
        for key in ("failed", "manifest_path", "manifest", "displacement_verdict", "stress_verdict"):
            self.assertIsNone(body[key], key)
        self.assertIn("RESOURCE STOP", door.stderr)

    def test_b4_shape_one_a_build_stopped_for_every_size(self):
        stop = policy.ResourceStop("the mesh build was stopped", "memory_budget")
        body = Door(tet_effect=stop).call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("resource_stop", 3))
        self.assertEqual([(f["element_size"], f["exit_code"]) for f in body["failed"]], [(5.0, 3), (4.0, 3)])
        self.assertIsNone(body["manifest"])

    def test_b4_shape_two_built_by_the_body_function(self):
        body = study_json.build_body("resource_stop", 3, "stopped", project="p", run="r",
                                     sizes=[5.0, 4.0], failed=None, manifest_path=None,
                                     manifest=None, displacement_verdict=None, stress_verdict=None)
        self.assertIsNone(body["failed"])
        self.assertEqual(body["sizes"], [5.0, 4.0])
        with self.assertRaises(ValueError):      # never an empty list while a size was stopped
            study_json.build_body("resource_stop", 3, "stopped", sizes=[5.0], failed=[],
                                  manifest_path=None, manifest=None, displacement_verdict=None,
                                  stress_verdict=None)

    def test_b6_a_pipeline_error_after_the_first_size_began(self):
        fake = _fake_run({})

        def run(project_dir, run_name, **kwargs):
            if run_layout.child_size(run_name) == 4.0:
                raise PipelineError("the solver input of 4 mm could not be written")
            return fake(project_dir, run_name, **kwargs)

        door = Door(run_effect=run)
        body = door.call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"], door.code), ("error", 1, 1))
        self.assertEqual(body["message"], "the solver input of 4 mm could not be written")
        self.assertNotIn("manifest", body)
        self.assertIn("PIPELINE ERROR", door.stderr)


class B5Refused(ProjectCase):
    """Every StudyRefused site: `refused`, 1, the line of the human door, nothing made."""

    def refused(self, words, state=TET_STATE, **patches):
        door = Door(state)
        with contextlib.ExitStack() as stack:
            for target, value in patches.items():
                stack.enter_context(mock.patch(target.replace("__", "."), value))
            body = door.call(self.project, words)
            # The human door: the same input raises a StudyRefused with the same text.
            human = Door(state)
            with mock.patch("run.run", human.run), \
                 mock.patch("tools.mesh_menu.build_run_mesh", human.tet), \
                 mock.patch("tools.mesh_menu.build_run_hex_mesh", human.hex), \
                 mock.patch("meshing.mesh_sizing.hex_geometry", return_value=dict(BEAM)), \
                 mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                            return_value={"step_path": Path("beam.step")}), \
                 mock.patch("meshing.mesh_run_state.load_state", return_value=state), \
                 mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
                 mock.patch("core.logging_setup.setup_logging"), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(convergence.StudyRefused) as caught:
                convergence.main([str(self.project), BASE_RUN, *words])
        self.assertEqual((body["status"], body["exit_code"], door.code), ("refused", 1, 1))
        self.assertEqual(body["message"], str(caught.exception))
        self.assertEqual(sorted(body), ["command", "exit_code", "message", "project", "run", "status"])
        for used in (door, human):
            self.assertEqual((used.tet.call_count, used.hex.call_count, used.run.call_count), (0, 0, 0))
        self.assertEqual(_children(self.project), [])
        self.assertFalse(_manifest_file(self.project).exists())
        return body

    def test_tet_zero_size(self):
        body = self.refused(["--sizes", "5,0"])
        self.assertEqual(body["message"],
                         "No size run was built: an element size must be positive, got 0 mm.")

    def test_tet_negative_size(self):
        body = self.refused(["--sizes", "5,-2"])
        self.assertIn("got -2 mm", body["message"])

    def test_hex_zero_size(self):
        body = self.refused(["--sizes", "10,0"], state=HEX_STATE)
        self.assertIn("must be positive, got 0 mm", body["message"])

    def test_sizes_that_are_no_numbers(self):
        body = self.refused(["--sizes", "5,abc"])
        self.assertIn("--sizes must be a comma-separated list of numbers", body["message"])

    def test_no_size_at_all(self):
        self.assertIn("at least one mesh size", self.refused(["--sizes", ","])["message"])

    def test_one_size_and_no_record(self):
        self.assertIn("at least two distinct", self.refused(["--sizes", "5"])["message"])

    def test_no_mesh_built(self):
        self.assertIn("has no mesh built yet", self.refused(["--sizes", "5,4"], state=None)["message"])

    def test_no_usable_mesher_type(self):
        body = self.refused(["--sizes", "5,4"], state={"element_size": 3.5})
        self.assertIn("no usable mesher_type", body["message"])

    def test_hex_two_sizes_with_the_same_divisions(self):
        body = self.refused(["--sizes", "10,9.9"], state=HEX_STATE)
        self.assertIn("No size run was built", body["message"])

    def test_hex_planned_count_above_the_ceiling(self):
        body = self.refused(["--sizes", "10,1"], state=HEX_STATE, tools__convergence__NODE_CEILING=10_000)
        self.assertIn("ceiling", body["message"])


class B5RefusedWithARecord(ProjectCase):

    def test_study_on_record_of_the_other_mesher(self):
        Door().call(self.project, ["--sizes", "5,4"])
        before = _manifest_file(self.project).read_bytes()
        door = Door(HEX_STATE)
        body = door.call(self.project, ["--sizes", "10"])
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
        self.assertIn("The study on record was made with tet meshes", body["message"])
        self.assertEqual(_manifest_file(self.project).read_bytes(), before)
        self.assertEqual((door.hex.call_count, door.run.call_count), (0, 0))


class B7B8UsageAndNames(ProjectCase):

    def test_b7_sizes_missing(self):
        door = Door()
        body = door.call(self.project, [])
        self.assertEqual((body["status"], body["exit_code"], door.code), ("usage_error", 2, 2))
        self.assertIn("--sizes", body["message"])
        self.assertIn("usage:", door.stderr)

    def test_b7_unknown_option(self):
        body = Door().call(self.project, ["--sizes", "5,4", "--nonsense"])
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2))
        self.assertEqual(_children(self.project), [])

    def test_b7_json_not_written_in_full_is_a_usage_error_of_the_human_door(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            convergence.main([str(self.project), BASE_RUN, "--sizes", "5,4", "--js"])
        self.assertEqual(caught.exception.code, 2)

    def test_b8_unknown_run_from_the_module(self):
        door = Door()
        body = door.call(self.project, ["--sizes", "5,4"], run="nope")
        self.assertEqual((body["status"], body["exit_code"], body["run"]), ("unknown_run", 1, None))
        self.assertEqual(body["project"], "proj")

    def cli_door(self, words, **patches):
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(cli, name, value))
            started = stack.enter_context(mock.patch.object(cli.subprocess, "run"))
            stack.enter_context(contextlib.redirect_stdout(out))
            code = cli.converge_json_command(words)
        body = json.loads(out.getvalue())
        self.assertEqual(out.getvalue(), study_json.dumps(body))
        self.assertEqual(code, body["exit_code"])
        self.assertEqual(started.call_count, 0)
        return body

    def test_b8_no_project_word(self):
        body = self.cli_door(["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("unknown_project", 1))
        self.assertNotIn("Which project?", json.dumps(body))

    def test_b8_unknown_project(self):
        refuse = mock.Mock(side_effect=SystemExit("No project named 'zz'.\nAvailable: none"))
        body = self.cli_door(["zz", "--sizes", "5,4"], resolve_project=refuse)
        self.assertEqual((body["status"], body["exit_code"]), ("unknown_project", 1))
        self.assertIn("No project named 'zz'", body["message"])

    def test_b8_no_run_named_and_two_runs(self):
        body = self.cli_door(["proj", "--sizes", "5,4"], resolve_project=mock.Mock(return_value="proj"),
                             list_runs=mock.Mock(return_value=["a", "b"]))
        self.assertEqual((body["status"], body["exit_code"], body["project"]), ("ambiguous_run", 1, "proj"))
        self.assertEqual(body["message"], "Which run? proj has: a, b")

    def test_b8_main_answers_above_which_project(self):
        out = io.StringIO()
        with mock.patch.object(cli.subprocess, "run") as started, contextlib.redirect_stdout(out):
            code = cli.main(["converge", "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual((code, body["status"], started.call_count), (1, "unknown_project", 0))


class B9B10OneObjectOnStdout(ProjectCase):

    DRIVER = """
import os, sys
from pathlib import Path
from unittest import mock
from tests.test_convergence_exit_code import _fake_run
from tools import convergence
fake = _fake_run({})
def run(project_dir, run_name, **kwargs):
    os.write(1, b"RAW-FD1-FROM-RUN\\n")
    print("PRINT-FROM-RUN")
    return fake(project_dir, run_name, **kwargs)
def build(*args, **kwargs):
    os.write(1, b"RAW-FD1-FROM-BUILD\\n")
    os.system("echo CHILD-PROCESS-STDOUT")
with mock.patch("run.run", run), mock.patch("tools.mesh_menu.build_run_mesh", build), \\
     mock.patch("meshing.mesh_run_state.load_state", return_value={"element_size": 3.5, "mesher_type": "tet"}), \\
     mock.patch("core.logging_setup.setup_logging"):
    sys.exit(convergence.main([sys.argv[1], "base", "--sizes", "5,4", "--json"]))
"""

    def test_b9_no_byte_of_a_stand_in_reaches_stdout(self):
        done = subprocess.run([sys.executable, "-c", self.DRIVER, str(self.project)],
                              cwd=str(PIPELINE_ROOT), capture_output=True)
        body = study_json.read_child_body(done.stdout, done.returncode)
        self.assertIsNotNone(body, done.stdout[:400])
        self.assertEqual((body["status"], done.returncode), ("ok", 0))
        self.assertEqual(done.stdout.decode(), study_json.dumps(body))
        for word in (b"RAW-FD1-FROM-RUN", b"PRINT-FROM-RUN", b"RAW-FD1-FROM-BUILD", b"CHILD-PROCESS-STDOUT"):
            self.assertNotIn(word, done.stdout)
            self.assertIn(word, done.stderr)

    def relay(self, stdout: bytes, returncode: int):
        out, err = io.StringIO(), io.StringIO()
        done = subprocess.CompletedProcess(["x"], returncode, stdout=stdout)
        with mock.patch.object(cli.subprocess, "run", return_value=done), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.execute_module("tools.convergence", ["p", "r", "--sizes", "5,4", "--json"])
        return code, out.getvalue(), err.getvalue()

    def test_b10_a_child_with_no_body(self):
        code, out, _ = self.relay(b"", -9)
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["exit_code"], body["child_exit_code"]), (1, "error", 1, -9))
        self.assertEqual(out, study_json.dumps(body))

    def test_b10_stray_text_and_a_body_that_does_not_match(self):
        good = study_json.dumps(study_json.build_body("refused", 1, "no")).encode()
        for data, returncode in ((b"progress\n" + good, 1), (good, 0), (b'{"command": "run"}', 0)):
            code, out, err = self.relay(data, returncode)
            body = json.loads(out)
            self.assertEqual((code, body["status"], body["child_exit_code"]), (1, "error", returncode))
            self.assertIn(data.decode(), err)
        code, out, _ = self.relay(good, 1)                 # a matching body passes unchanged
        self.assertEqual((code, out), (1, good.decode()))
        self.assertNotIn("$ python", out)


class B11VerdictWords(unittest.TestCase):
    """Each verdict word against the headline text of the report (ONE decision)."""

    HEADLINES = {"displacement": {"converged": "DISPLACEMENT HAS CONVERGED",
                                  "not_settled": "DISPLACEMENT HAS NOT SETTLED",
                                  "not_established": "DISPLACEMENT: CONVERGENCE NOT ESTABLISHED"},
                 "stress": {"converged": "PEAK STRESS HAS CONVERGED",
                            "not_settled": "PEAK STRESS HAS NOT SETTLED",
                            "not_established": "PEAK STRESS: CONVERGENCE NOT ESTABLISHED"}}

    def check(self, records, displacement, stress):
        report = convergence.build_report(records)
        self.assertEqual(convergence.displacement_verdict(records), displacement)
        self.assertEqual(convergence.stress_verdict(records), stress)
        for kind, word in (("displacement", displacement), ("stress", stress)):
            for name, headline in self.HEADLINES[kind].items():
                self.assertEqual(headline in report, name == word, (kind, name, word))

    @staticmethod
    def stress(record, value):
        record.update(peak_mises=value, peak_node=1, peak_on_boundaries=[])
        return record

    def test_tet_words(self):
        self.check([_tet_record(5, 10.0), _tet_record(4, 10.1)], "converged", None)
        self.check([_tet_record(5, 10.0), _tet_record(4, 11.0)], "not_settled", None)
        self.check([self.stress(_tet_record(5, 10.0), 100.0), self.stress(_tet_record(4, 10.1), 101.0)],
                   "converged", "converged")
        self.check([self.stress(_tet_record(5, 10.0), 100.0), self.stress(_tet_record(4, 10.1), 120.0)],
                   "converged", "not_settled")

    def test_hex_words(self):
        along = [self.stress(_hex_record(10, [40, 4, 4], 10.0), 100.0),
                 self.stress(_hex_record(5, [80, 4, 4], 10.1), 101.0)]
        self.check(along, "not_established", "not_established")
        every = [self.stress(_hex_record(10, [40, 4, 4], 10.0), 100.0),
                 self.stress(_hex_record(5, [80, 8, 8], 10.1), 101.0)]
        self.check(every, "converged", "converged")
        moved = [self.stress(_hex_record(10, [40, 4, 4], 10.0), 100.0),
                 self.stress(_hex_record(5, [80, 4, 4], 11.0), 120.0)]
        self.check(moved, "not_settled", "not_settled")

    def test_fewer_than_two_records(self):
        self.assertIsNone(convergence.displacement_verdict([_tet_record(5, 10.0)]))
        self.assertIsNone(convergence.stress_verdict([_tet_record(5, 10.0)]))


class BodyTable(unittest.TestCase):

    def test_nine_words_and_their_codes(self):       # ten since GM.20.2.b2 (`locked`: the base run is held)
        self.assertEqual(study_json.EXIT_CODES, {
            "ok": 0, "size_failed": 2, "resource_stop": 3, "refused": 1, "error": 1,
            "usage_error": 2, "unknown_project": 1, "unknown_run": 1, "ambiguous_run": 1, "locked": 1})

    def test_a_pair_outside_the_table_is_refused(self):
        with self.assertRaises(ValueError):
            study_json.build_body("ok", 2, "")
        with self.assertRaises(ValueError):
            study_json.build_body("refused", 1, "no", sizes=[5.0])
        with self.assertRaises(ValueError):
            study_json.build_body("ok", 0, "", sizes=[5.0], failed=[], manifest_path=None,
                                  manifest=None, displacement_verdict="settled", stress_verdict=None)


if __name__ == "__main__":
    unittest.main()
