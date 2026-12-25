"""G2.33.1.a: `fea run` refuses a mesh state record whose `mesher_type` is not a value of
meshing.mesh_run_state.VALID_MESHER_TYPES (absent, null, another word, another type) instead of
reading it as 'tet'. One test per row id of the plan (Amendment A).

Unit rows (F1u, F2u, F3, F4, F7, C1u, C2u, C3u): run.run on a configured, NEVER MESHED run of a
beam project with mesh_run_state.load_state replaced by a hand-made record; the solver launch
and the model build are spied. A control record ("tet" / "hex") therefore ends in the NEXT
precondition (the mesh file is missing), after the record of the run got its `mesher`.

Live rows (F1, F2, F5, F6, R1, C1, C2, C3): real child processes of `fea ... --json` on fixture
W of tests/_gm22b_fixture.py (mbeam/rt tet 10 mm and mbeam/rh hex 10 mm, both solved; r0 never
meshed), built ONCE; every row works on its OWN copy of that workspace.

The closed-form band of C1 and C2 (P L^3 / (3 E I) = 1.658031 mm, +/- 1.0 %) is a literal of the
plan, written before the build: 1.641451 to 1.674611 mm.
"""
import hashlib
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import resource_policy, run_layout
from core.logging_setup import PipelineError
from core.resource_policy import ResourceStop
from meshing import mesh_run_state
from tests import _gm12d_cases
from tests import _gm22b_fixture as fixture
from tests import _project_builder as beam

PROJECT = "mbeam"
PHRASES = ("has no usable mesher_type", "does not guess", "fea mesh")
ACCEPTED_PHRASE = 'the pipeline accepts "tet" or "hex"'
FORBIDDEN = ("UNEXPECTED ERROR", "KeyError", "Traceback")
BAND_MM = (1.641451, 1.674611)          # the plan's closed-form band, fixed before the build
# PROVISIONAL (no measured basis; the value direct() of tests/_gm22b_fixture.py uses): seconds a
# row waits for ONE child process before it gives up.
CHILD_LIMIT_S = 1800.0
STOP_ONLY = {"state_version": 1, "built": False,
             "stop": {"reason": "node_ceiling", "message": "x", "before_build": True}}
ABSENT = object()                       # "the key is not in the record"


def refusal_text(run: str, found: str) -> str:
    """The one line the plan fixed (AA1) for project mbeam."""
    return (f"The mesh state record of {PROJECT}/{run} has no usable mesher_type (found: {found}): "
            f'the pipeline accepts "tet" or "hex" and does not guess. '
            f"Build the mesh again: fea mesh {PROJECT} {run}")


def record_with(value, hex_shaped: bool = False) -> dict:
    """A hand-made version-1 record of a built mesh; `value` is its mesher_type (ABSENT: no key).
    The node counts are invented: nothing on the path these rows take reads them."""
    record = {"state_version": 1, "built": True, "element_size": 10.0, "curvature_elements": 0,
              "stats": ({"n_nodes": 3665, "divisions": [40, 4, 4]} if hex_shaped
                        else {"n_nodes": 3000})}
    if value is not ABSENT:
        record["mesher_type"] = value
    return record


def unit_run(record: dict, run: str = "rt") -> dict:
    """run.run on a configured run whose mesh state record is `record`. Returns the exception (or
    None), the record of the run, the call counts of the two spies and the summary text."""
    with tempfile.TemporaryDirectory() as tmp:
        project = beam.make_project(Path(tmp), PROJECT)
        beam.write_run(project, run, loads=fixture.LOAD)
        rec, caught = {}, None
        with mock.patch.object(mesh_run_state, "load_state", return_value=record), \
             mock.patch.object(run_module, "log_sweep_classification"), \
             mock.patch("solving.solve_runner.solve") as solve, \
             mock.patch("solving.pygccx_builder.create_model",
                        side_effect=PipelineError("stub: the model build was reached")) as model, \
             mock.patch("sys.stdout"):
            try:
                run_module.run(project, run, export_vtu=False, quiet=True, record=rec)
            except Exception as exc:  # noqa: BLE001 - the rows assert the exact class themselves
                caught = exc
        summary_path = rec.get("_summary_path")
        summary = Path(summary_path).read_text(encoding="utf-8") if summary_path else ""
        return {"exc": caught, "rec": rec, "solve_calls": solve.call_count,
                "model_calls": model.call_count, "summary": summary}


class UnitRows(unittest.TestCase):
    def assert_refused(self, out: dict, run: str, found: str):
        exc = out["exc"]
        self.assertIsNotNone(exc, "no exception was raised: the record was accepted")
        self.assertIs(type(exc), PipelineError, f"{type(exc).__name__}: {exc}")
        self.assertEqual(str(exc), refusal_text(run, found))
        for phrase in (*PHRASES, f"{PROJECT}/{run}", f"(found: {found})"):
            self.assertIn(phrase, str(exc))
        self.assertNotIn("mesher", out["rec"], "the record of the run got a mesher before the refusal")
        self.assertEqual(out["rec"].get("exit_code"), 1)
        self.assertEqual(out["solve_calls"], 0)
        self.assertEqual(out["model_calls"], 0)
        self.assertRegex(out["summary"], r"(?m)^Mesh type\s*: not reached$")

    def assert_accepted(self, out: dict, word: str):
        text = "" if out["exc"] is None else str(out["exc"])
        self.assertNotIn("has no usable mesher_type", text)
        self.assertEqual(out["rec"].get("mesher"), word)
        self.assertRegex(out["summary"], rf"(?m)^Mesh type\s*: {word}$")

    def test_F1u_tet_shaped_record_without_the_key(self):
        self.assert_refused(unit_run(record_with(ABSENT), "rt"), "rt", "missing")

    def test_F2u_hex_shaped_record_without_the_key(self):
        out = unit_run(record_with(ABSENT, hex_shaped=True), "rh")
        self.assert_refused(out, "rh", "missing")
        self.assertIsNone(re.search(r"\btet\b", out["summary"].replace(ACCEPTED_PHRASE, "")),
                          "the summary of the refused hex run says 'tet' outside the fixed phrase")

    def test_F3_null(self):
        self.assert_refused(unit_run(record_with(None)), "rt", "None")

    def test_F4_another_word(self):
        out = unit_run(record_with("banana"))
        self.assert_refused(out, "rt", "'banana'")
        self.assertIn("banana", str(out["exc"]))

    def test_F7_a_list_is_refused_not_an_unexpected_error(self):
        self.assert_refused(unit_run(record_with(["tet"])), "rt", "['tet']")

    def test_C1u_tet_is_accepted(self):
        self.assert_accepted(unit_run(record_with("tet")), "tet")

    def test_C2u_hex_is_accepted(self):
        self.assert_accepted(unit_run(record_with("hex", hex_shaped=True), "rh"), "hex")

    def test_C3u_stop_only_record_is_still_the_mesh_stop(self):
        out = unit_run(json.loads(json.dumps(STOP_ONLY)), "r0")
        exc = out["exc"]
        self.assertIsNotNone(exc, "no exception was raised for a stop-only record")
        self.assertIsInstance(exc, ResourceStop, f"{type(exc).__name__}: {exc}")
        self.assertEqual(exc.reason, resource_policy.REASON_MESH_STOPPED)
        self.assertNotIn("has no usable mesher_type", str(exc))
        self.assertEqual(out["rec"].get("exit_code"), 3)
        self.assertEqual(out["solve_calls"], 0)


class LiveRows(unittest.TestCase):
    """Real child processes on fixture W; each row copies the solved workspace for itself."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.master = fixture.build(Path(cls.tmp.name) / "master", solve=True)["workspace"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def own_copy(self, name: str) -> Path:
        workspace = Path(self.tmp.name).resolve() / name / "ws"
        shutil.copytree(self.master, workspace)      # copy2: contents and mtimes
        return workspace

    @staticmethod
    def run_dir(workspace: Path, run: str) -> Path:
        return run_layout.run_root(workspace / "projects" / PROJECT, run)

    def fea(self, workspace: Path, words: list) -> tuple:
        """(exit code, the ONE JSON body, stderr text) of a real `fea <words>` process."""
        done = _gm12d_cases.start(workspace, _gm12d_cases.FEA, words, timeout=CHILD_LIMIT_S)
        out = done.stdout.decode("utf-8", "replace")
        err = done.stderr.decode("utf-8", "replace")
        try:
            body = json.loads(out)
        except ValueError:
            self.fail(f"fea {' '.join(words)}: stdout is not ONE JSON body (exit {done.returncode}):\n"
                      f"{out[-1500:]}\n{err[-1500:]}")
        self.assertIsInstance(body, dict)
        return done.returncode, body, err

    def edit_record(self, workspace: Path, run: str, value) -> None:
        path = run_layout.mesh_state_file(self.run_dir(workspace, run))
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn(record.get("mesher_type"), ("tet", "hex"), "the fixture's record has no mesher")
        if value is ABSENT:
            del record["mesher_type"]
        else:
            record["mesher_type"] = value
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    def raw_files(self, workspace: Path, run: str) -> dict:
        """sha256 and mtime_ns of every file under results/raw/ of the run, except the pipeline
        log and the run summary (a refused call rewrites those two)."""
        folder = self.run_dir(workspace, run)
        raw = run_layout.raw_dir(folder)
        skip = {run_layout.pipeline_log_file(folder, run).resolve(),
                run_layout.summary_file(folder).resolve()}
        found = {}
        for path in sorted(raw.rglob("*")):
            if path.is_file() and path.resolve() not in skip:
                found[str(path.relative_to(raw))] = (hashlib.sha256(path.read_bytes()).hexdigest(),
                                                     path.stat().st_mtime_ns)
        return found

    def summary_of(self, body: dict) -> str:
        self.assertTrue(body.get("summary_path"), f"the body names no summary: {body}")
        return Path(body["summary_path"]).read_text(encoding="utf-8")

    def refused(self, name: str, run: str, value, found: str) -> Path:
        """Rows F1, F2, F5, F6: the edited record is refused; no solver file stands under raw/
        after it and the marker of a run not completed stands. Until G-H.14.2.b1 the row was
        "nothing under raw/ changes": since then a run start removes the files of the earlier
        solve before the refusal is raised (DECISIONS D-designer-20261225-1515-08)."""
        workspace = self.own_copy(name)
        self.edit_record(workspace, run, value)
        before = self.raw_files(workspace, run)
        self.assertTrue(any(key.endswith(".frd") for key in before),
                        f"the earlier solve left no result file under raw/: {sorted(before)}")
        code, body, err = self.fea(workspace, ["run", PROJECT, run, "--json"])
        message = body.get("message") or ""
        self.assertEqual(body.get("status"), "error", body)
        self.assertEqual(code, 1)
        self.assertEqual(body.get("exit_code"), 1)
        self.assertIsNone(body.get("check_id"))
        self.assertIn(refusal_text(run, found), message)
        for phrase in (*PHRASES, f"{PROJECT}/{run}", f"(found: {found})"):
            self.assertIn(phrase, message)
        self.assertIn("PIPELINE ERROR", err)
        for bad in FORBIDDEN:
            self.assertNotIn(bad, err)
            self.assertNotIn(bad, message)
        summary = self.summary_of(body)
        self.assertRegex(summary, r"(?m)^Mesh type\s*: not reached$")
        self.assertEqual(self.raw_files(workspace, run), {},
                         "a file stands under results/raw/: the refused call ran the solver")
        marker = run_layout.solve_failed_file(run_layout.results_dir(self.run_dir(workspace, run)))
        self.assertTrue(marker.read_text(encoding="utf-8").startswith("RUN NOT COMPLETED: "))
        self.refused_summary = summary
        return workspace

    def solved(self, workspace: Path, run: str) -> tuple:
        code, body, _ = self.fea(workspace, ["run", PROJECT, run, "--json"])
        self.assertEqual(body.get("status"), "ok", body)
        self.assertEqual(code, 0)
        return body, self.summary_of(body)

    def control(self, name: str, run: str, word: str):
        """Rows C1, C2: the real record is solved; the closed form and the label hold."""
        _, summary = self.solved(self.own_copy(name), run)
        peak = re.search(r"(?m)^Peak displacement\s*:\s*([0-9.eE+-]+) mm", summary)
        self.assertIsNotNone(peak, f"no 'Peak displacement' line in the summary:\n{summary}")
        value = float(peak.group(1))
        self.assertTrue(BAND_MM[0] <= value <= BAND_MM[1],
                        f"tip deflection {value} mm is outside {BAND_MM[0]} to {BAND_MM[1]} mm")
        self.assertRegex(summary, rf"(?m)^Mesh type\s*: {word}$")

    def remedy(self, name: str, run: str, value, found: str, mesh_words: list, word: str):
        """Row R1: after the refusal, the command the text names builds a mesh that solves."""
        workspace = self.refused(name, run, value, found)
        code, body, _ = self.fea(workspace, ["mesh", PROJECT, run, *mesh_words, "--json"])
        self.assertEqual(body.get("status"), "ok", body)
        self.assertEqual(code, 0)
        record = json.loads(run_layout.mesh_state_file(self.run_dir(workspace, run))
                            .read_text(encoding="utf-8"))
        self.assertEqual(record.get("mesher_type"), word)
        _, summary = self.solved(workspace, run)
        self.assertRegex(summary, rf"(?m)^Mesh type\s*: {word}$")

    # --------------------------------------------------------------------- rows
    def test_F1_tet_run_without_the_key(self):
        self.refused("F1", "rt", ABSENT, "missing")

    def test_F2_hex_run_without_the_key(self):
        self.refused("F2", "rh", ABSENT, "missing")
        self.assertIsNone(re.search(r"\btet\b", self.refused_summary.replace(ACCEPTED_PHRASE, "")),
                          "the summary of the refused hex run says 'tet' outside the fixed phrase")

    def test_F5_another_word(self):
        self.refused("F5", "rt", "banana", "'banana'")

    def test_F6_null(self):
        self.refused("F6", "rt", None, "None")

    def test_R1_the_remedy_of_the_text_works_tet_and_hex(self):
        self.remedy("R1t", "rt", ABSENT, "missing", ["--size", "10"], "tet")
        self.remedy("R1h", "rh", ABSENT, "missing", ["--hex", "--size", "10"], "hex")

    def test_C1_tet_control_solves_inside_the_closed_form_band(self):
        self.control("C1", "rt", "tet")

    def test_C2_hex_control_solves_inside_the_closed_form_band(self):
        self.control("C2", "rh", "hex")

    def test_C3_stop_only_record_is_still_the_mesh_stop(self):
        workspace = self.own_copy("C3")
        path = run_layout.mesh_state_file(self.run_dir(workspace, "r0"))
        self.assertFalse(path.exists(), "run r0 of the fixture already has a mesh state record")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(STOP_ONLY, indent=2) + "\n", encoding="utf-8")
        code, body, err = self.fea(workspace, ["run", PROJECT, "r0", "--json"])
        self.assertEqual(body.get("status"), "resource_stop", body)
        self.assertEqual(code, 3)
        self.assertEqual(body.get("exit_code"), 3)
        self.assertEqual(body.get("stop_reason"), "mesh_stopped")
        self.assertNotIn("has no usable mesher_type", body.get("message") or "")
        self.assertNotIn("has no usable mesher_type", err)


if __name__ == "__main__":
    unittest.main()
