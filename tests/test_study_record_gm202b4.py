"""
GM.20.2.b4: the study record never shows or carries a point of a size whose size run does not hold
the solve the record describes.

The ONE read side (tools.convergence.read_study_record) and the ONE write side
(write_study_record, called (a) before the folder of a recorded size is removed, (b) after each
size whose point is made, (c) at the end of the study).

NO mesher and NO solver: the stand-ins of tests/test_convergence_exit_code.py and
tests/test_convergence_hex_g682a.py (the two mesh build doors, run.run, the base run's mesh state,
the hex geometry reader, the STEP lookup). The state of the criterion: a study A that ended ok,
then a study B that ended INSIDE its first size, which was on record. Tet: A = 5,4 and B = 5,3.
Hex: A = 10,5 and B = 10,4. B is ended by each ending: Ctrl-C (KeyboardInterrupt), every asked
size failing, SIGKILL and SIGTERM of a study in a process of its own (no code of the study runs
afterwards), and `fea stop-run` on a study job.

What no test here reaches: the real `fea view --report` door and the MCP tool render_report (both
end in viewing.report_writer._data_convergence and _html_convergence, which are called here), the
real run.run and the real mesh doors inside a study, and the menu beyond its first screen.

Scratch: the folder named by FEA_TEST_SCRATCH when it is set, else the system's temporary folder.

Run with:
    python -m unittest tests.test_study_record_gm202b4 -v
"""

import contextlib
import html
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import cli
from core import resource_policy as policy
from core import run_job, run_layout, run_lock
from tests import test_study_job_gm202b2 as job_tests
from tests.test_converge_json_gm202b import Door
from tests.test_convergence_exit_code import BASE_RUN, _fake_run, _make_project
from tests.test_convergence_hex_g682a import BEAM, GIB, HEX_STATE, TET_STATE
from tools import convergence
from viewing import report_writer

PIPELINE = Path(__file__).resolve().parents[1]
KEY = "replaced_not_completed"
ME = "import sys; from tests import test_study_record_gm202b4 as t; "
LIMIT = 60          # PROVISIONAL: seconds a test waits for a stand-in before it fails

# kind: (mesh state of the base run, study A, study B, the size B ends in, the size that stays,
#        the size a later study adds)
KINDS = {
    "tet": (TET_STATE, [5.0, 4.0], [5.0, 3.0], 5.0, 4.0, 3.0),
    "hex": (HEX_STATE, [10.0, 5.0], [10.0, 4.0], 10.0, 5.0, 4.0),
}
TET_KEYS = ["base_element_size", "created_at", "displacement_extrapolation",
            "displacement_extrapolation_reason", "plots", "records", "run_name", "sizes",
            "stress_extrapolation", "stress_extrapolation_reason", "updated_at"]   # G6.5.2.e: + 2


def _scratch() -> str | None:
    folder = os.environ.get("FEA_TEST_SCRATCH")
    if folder:
        os.makedirs(folder, exist_ok=True)
    return folder or None


def _base(project: Path) -> Path:
    return run_layout.run_root(project, BASE_RUN)


def _child(project: Path, size: float) -> Path:
    return run_layout.run_root(project, run_layout.child_ref(BASE_RUN, size))


def _file(project: Path) -> Path:
    return run_layout.study_manifest_file(_base(project))


def _raw(project: Path) -> dict:
    """The manifest as it stands on disk (no reader in between)."""
    return json.loads(_file(project).read_text(encoding="utf-8"))


def _marker(project: Path, run_name: str) -> None:
    """What run.run does at its start: the marker of a run not completed."""
    marker = run_layout.solve_failed_file(run_layout.results_dir(run_layout.run_root(project, run_name)))
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("RUN NOT COMPLETED: stand-in of a solve that was begun\n", encoding="utf-8")


@contextlib.contextmanager
def _standins(state, run):
    with mock.patch("run.run", run), \
            mock.patch("tools.mesh_menu.build_run_mesh"), \
            mock.patch("tools.mesh_menu.build_run_hex_mesh"), \
            mock.patch("meshing.mesh_sizing.hex_geometry", return_value=dict(BEAM)), \
            mock.patch("meshing.mesh_state.current_fingerprint_for_run",
                       return_value={"step_path": Path("beam.step")}), \
            mock.patch("meshing.mesh_run_state.load_state", return_value=state), \
            mock.patch.object(policy, "installed_ram_bytes", return_value=16 * GIB), \
            mock.patch("core.logging_setup.setup_logging"):
        yield


def _study(project: Path, sizes, state=TET_STATE, exit_codes=None, run=None):
    """One study through the one door, in this process, with stand-ins; its print is swallowed."""
    with _standins(state, run or _fake_run(exit_codes or {})), contextlib.redirect_stdout(io.StringIO()):
        return convergence.run_convergence_study(project, BASE_RUN, list(sizes))


def _interrupted_in(size: float, error=KeyboardInterrupt):
    """run.run that begins the solve of `size` (the marker stands) and is then interrupted."""
    plain = _fake_run({})

    def fake(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        if run_layout.child_size(run_name) == size:
            _marker(Path(project_dir), run_name)
            raise error()
        return plain(project_dir, run_name, export_vtu, verbose, quiet)
    return fake


def standin(project_dir: str, sizes: str, kind: str, mode: str) -> None:
    """A study in a process of its own: the real door tools.convergence.main with stand-ins.
    mode sleep: the FIRST solve writes the marker as run.run does, takes its child's lock, writes
    the file `asleep` and sleeps (the test then ends the process). With `json` in mode the door
    is the --json door (a study job)."""
    project = Path(project_dir)
    plain = _fake_run({})

    def solve(project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        if mode.startswith("sleep"):
            _marker(Path(project_dir), run_name)
            run_lock.take(run_layout.run_root(Path(project_dir), run_name), run_lock.WHAT_RUN)
            (project / "asleep").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(600)
        return plain(project_dir, run_name, export_vtu, verbose, quiet)

    words = [str(project), BASE_RUN, "--sizes", sizes] + (["--json"] if mode.endswith("json") else [])
    with _standins(KINDS[kind][0], solve):
        code = convergence.main(words)
    sys.stdout.flush()
    sys.exit(code)


def leader(*words: str) -> None:
    """The leading process of a study job: starts the study process and relays its stdout."""
    done = subprocess.run([sys.executable, "-c", ME + "t.standin(*sys.argv[1:])", *words],
                          stdout=subprocess.PIPE)
    sys.stdout.buffer.write(done.stdout)
    sys.stdout.flush()
    sys.exit(done.returncode)


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=_scratch())
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.project = _make_project(self.root)

    def twin(self, sizes, state=TET_STATE) -> dict:
        """The manifest of a study that recorded exactly `sizes`, in a project of its own. A first
        study needs two sizes: with one size, a second size (8 mm) is asked and fails."""
        with tempfile.TemporaryDirectory(dir=_scratch()) as folder:
            project = _make_project(Path(folder).resolve())
            if len(sizes) < 2:
                _study(project, [8.0, *sizes], state, exit_codes={8.0: 2})
            else:
                _study(project, sizes, state)
            return _raw(project)

    def section(self):
        section = report_writer._data_convergence(_base(self.project))
        if section is not None:
            json.dumps(section, allow_nan=False)             # the data of `fea view --report --json`
        return section

    def menu_text(self) -> str:
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.root), \
                mock.patch.object(cli, "choose", return_value=None), contextlib.redirect_stdout(out):
            cli.convergence_menu(self.project.name, BASE_RUN)
        return out.getvalue()

    def doors(self, dropped: list, kept: list, withheld: bool, state=TET_STATE):
        """Every door: the sizes of `dropped` are absent WITH the one line; the sizes of `kept`
        stand as a study of exactly those sizes recorded them."""
        twin = self.twin(kept, state) if kept else {"records": [], "sizes": []}
        line = convergence.replaced_line(dropped, withheld)
        before = _file(self.project).read_bytes()

        # the ONE read side
        record = convergence.read_study_record(_base(self.project))
        self.assertEqual(record["records"], twin["records"])
        self.assertEqual(record["sizes"], twin["sizes"])
        self.assertEqual(record[KEY], dropped)
        self.assertEqual(convergence.derived_withheld(record), withheld)

        # `fea view --report`: the data (--json, the MCP tool render_report) and the page
        section = self.section()
        data = section["data"]
        self.assertEqual(data["sizes_mm"], kept)
        self.assertEqual(data["nodes"], [r["nodes"] for r in twin["records"]])
        self.assertEqual(data["max_displacement_mm"], [r["max_displacement"] for r in twin["records"]])
        self.assertEqual(data[KEY], dropped)
        self.assertIn(line, section["narrative"]["detail"])
        self.assertEqual(section["narrative"]["detail"].count("Not a point of this study"), 1)
        page = report_writer._html_convergence(section)
        self.assertIn(html.escape(line), page)
        for size in dropped:
            self.assertNotIn(f"<tr><td>{size:g}</td>", page)
        if withheld or not kept:
            # stored values made with a dropped point are not shown: null, with the line
            for key in ("displacement_extrapolated_mm", "stress_extrapolated_mpa",
                        "displacement_plot_path", "stress_plot_path"):
                self.assertIsNone(data[key], key)
            self.assertNotIn("<img", page)
            if state is TET_STATE:
                self.assertIsNone(data["stress_extrapolation_null_reason"])
        else:
            # the study wrote them anew from the points it kept: those of the twin
            raw = _raw(self.project)
            for key in ("displacement_extrapolation", "stress_extrapolation", "plots"):
                self.assertEqual(raw[key], twin[key], key)
            self.assertEqual(raw.get("refinement_note"), twin.get("refinement_note"))
        twin_verdict = convergence.displacement_verdict(twin["records"])
        self.assertEqual(data["displacement_converged"],
                         None if twin_verdict is None else twin_verdict == "converged")

        # the menu: "solve again?" and "View individual result"
        self.assertEqual(convergence.existing_study_sizes(self.project, BASE_RUN), set(kept))
        with mock.patch.object(cli, "PROJECTS_DIR", self.root):
            shown = cli._convergence_manifest(self.project.name, BASE_RUN)
        self.assertEqual([entry["size"] for entry in shown["sizes"]], kept)
        self.assertIn(line, self.menu_text())

        # readers write nothing
        self.assertEqual(_file(self.project).read_bytes(), before)
        self.assertEqual([p.name for p in _file(self.project).parent.glob("*.tmp")], [])

    def later_study(self, add: float, dropped: list, kept: list, state=TET_STATE):
        """The carry of a later study and `manifest` of `fea converge --json`: the dropped size is
        not carried as a point, the list is carried, verdicts and estimates are of the points."""
        body = Door(state=state).call(self.project, ["--sizes", f"{add:g}"])
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0))
        manifest = body["manifest"]
        self.assertEqual(manifest, _raw(self.project))
        twin = self.twin(sorted(kept + [add], reverse=True), state)
        self.assertEqual(manifest["records"], twin["records"])
        self.assertEqual(manifest[KEY], dropped)
        for key in ("displacement_extrapolation", "stress_extrapolation", "plots"):
            self.assertEqual(manifest[key], twin[key], key)
        self.assertEqual(body["displacement_verdict"], convergence.displacement_verdict(twin["records"]))
        self.assertEqual(body["stress_verdict"], convergence.stress_verdict(twin["records"]))


class K3EveryEnding(Case):
    """Study A ok, then study B ended inside its first size (which was on record)."""

    def state_by(self, ending: str, kind: str):
        state, a, b, inside, stays, _ = KINDS[kind]
        _study(self.project, a, state)
        self.assertNotIn(KEY, _raw(self.project))
        if ending == "ctrl_c":
            with self.assertRaises(KeyboardInterrupt):
                _study(self.project, b, state, run=_interrupted_in(inside))
        elif ending == "every_size_fails":
            outcome = _study(self.project, b, state, exit_codes={size: 2 for size in b})
            self.assertEqual([entry["element_size"] for entry in outcome["failed"]], b)
            self.assertIn(convergence.replaced_line([inside]), outcome["report"])
        else:
            process = subprocess.Popen(
                [sys.executable, "-c", ME + "t.standin(*sys.argv[1:])", str(self.project),
                 ",".join(f"{size:g}" for size in b), kind, "sleep"],
                cwd=str(PIPELINE), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
            self.addCleanup(lambda: process.poll() is None and process.kill())
            deadline = time.monotonic() + LIMIT
            while not (self.project / "asleep").exists():
                self.assertLess(time.monotonic(), deadline, "the first solve of study B")
                self.assertIsNone(process.poll(), "study B ended before its first solve")
                time.sleep(0.05)
            process.send_signal(getattr(signal, ending))
            self.assertEqual(process.wait(timeout=30), -getattr(signal, ending))
        return state, inside, stays

    def check(self, ending: str, kind: str):
        state, inside, stays = self.state_by(ending, kind)
        raw = _raw(self.project)                       # the WRITE side: the file itself is true
        self.assertEqual([r["element_size"] for r in raw["records"]], [stays])
        self.assertEqual([entry["size"] for entry in raw["sizes"]], [stays])
        self.assertEqual(raw[KEY], [inside])
        self.doors([inside], [stays], withheld=False, state=state)
        return state, inside, stays

    def test_ctrl_c_tet(self):
        state, inside, stays = self.check("ctrl_c", "tet")
        self.later_study(KINDS["tet"][5], [inside], [stays], state)

    def test_ctrl_c_hex(self):
        state, inside, stays = self.check("ctrl_c", "hex")
        self.later_study(KINDS["hex"][5], [inside], [stays], state)

    def test_every_asked_size_fails_tet(self):
        self.check("every_size_fails", "tet")

    def test_every_asked_size_fails_hex(self):
        self.check("every_size_fails", "hex")

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_sigkill_tet(self):
        self.check("SIGKILL", "tet")

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_sigkill_hex(self):
        self.check("SIGKILL", "hex")

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_sigterm_tet(self):
        self.check("SIGTERM", "tet")

    @unittest.skipIf(sys.platform == "win32", "POSIX signals")
    def test_sigterm_hex(self):
        self.check("SIGTERM", "hex")

    def test_the_size_leaves_the_list_when_a_later_study_records_it(self):
        state, inside, stays = self.check("ctrl_c", "tet")
        _study(self.project, [inside], state)
        raw = _raw(self.project)
        self.assertEqual(sorted(raw), TET_KEYS)                    # no new key
        self.assertEqual(raw["records"], self.twin([inside, stays])["records"])
        self.assertNotIn(KEY, self.section()["data"])


class K3StopOfAStudyJob(job_tests._Base):
    """`fea stop-run` on a study job that is inside a size that was on record."""

    def fea(self, argv, mode="tet"):
        def command(words):
            assert words[0] == "converge" and words[3].startswith("--sizes="), words
            return [sys.executable, "-c", ME + "t.leader(*sys.argv[1:])",
                    str(Path(self.projects) / words[1]), words[3][len("--sizes="):], mode, "sleep_json"]
        out = io.StringIO()
        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(run_job, "job_command", command), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(argv)
        return code, out.getvalue()

    def stopped_inside(self, kind: str):
        state, a, b, inside, stays, _ = KINDS[kind]
        _study(self.project, a, state)
        start, _record = self.start(",".join(f"{size:g}" for size in b), kind)
        self.assertEqual(start["status"], "started")
        self.until((self.project / "asleep").exists, "the first solve of the study job")
        stopped = self.body(["stop-run", job_tests.PROJECT, BASE_RUN])
        self.assertEqual((stopped["status"], stopped["exit_code"]), ("stopped", 0))
        self.assertIn(KEY, stopped["message"])
        self.assertNotIn("no study manifest", stopped["message"])
        after = self.body(["run-status", job_tests.PROJECT, BASE_RUN])
        self.assertEqual(after["status"], "stopped")
        self.assertIn(KEY, after["message"])
        self.assertNotIn("no study manifest", after["message"])
        raw = _raw(self.project)
        self.assertEqual([r["element_size"] for r in raw["records"]], [stays])
        self.assertEqual(raw[KEY], [inside])
        check = Case("doors")
        check.root, check.project = self.projects, self.project
        check.doors([inside], [stays], withheld=False, state=state)

    def test_stop_tet(self):
        self.stopped_inside("tet")

    def test_stop_hex(self):
        self.stopped_inside("hex")


class E2ReadSideAlone(Case):
    """A record as the code before this leaf wrote it (ONE write, at the end), and a size run
    that does not hold the solve the record describes: the reader drops the point."""

    def good(self):
        _study(self.project, [5.0, 4.0, 3.0])
        self.assertEqual(sorted(_raw(self.project)), TET_KEYS)
        self.assertEqual(convergence.read_study_record(_base(self.project)), _raw(self.project))

    def test_marker_of_a_run_not_completed(self):
        self.good()
        _marker(self.project, run_layout.child_ref(BASE_RUN, 5.0))
        self.doors([5.0], [4.0, 3.0], withheld=True)

    def test_folder_missing(self):
        self.good()
        os.rename(_child(self.project, 4.0), self.root / "moved_away")
        self.doors([4.0], [5.0, 3.0], withheld=True)

    def test_parsed_results_file_missing(self):
        self.good()
        os.remove(run_layout.parsed_results_file(run_layout.results_dir(_child(self.project, 3.0))))
        self.doors([3.0], [5.0, 4.0], withheld=True)

    def test_state_r_folder_made_again_after_the_record_was_written(self):
        # The folder of 5 was replaced and solved anew AFTER the record was written, by a study
        # that wrote no record (code before this leaf, ended in a later size): the run record of
        # the folder is younger than the study record.
        self.good()
        record_file = run_layout.record_file(_child(self.project, 5.0))
        record = json.loads(record_file.read_text(encoding="utf-8"))
        later = datetime.fromisoformat(_raw(self.project)["updated_at"]) + timedelta(seconds=5)
        record["created_at"] = later.isoformat(timespec="seconds")
        record_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        self.doors([5.0], [4.0, 3.0], withheld=True)

    def test_every_point_dropped_still_gives_the_line(self):
        _study(self.project, [5.0, 4.0])
        for size in (5.0, 4.0):
            _marker(self.project, run_layout.child_ref(BASE_RUN, size))
        self.doors([5.0, 4.0], [], withheld=True)

    def test_a_later_study_carries_what_the_reader_dropped(self):
        self.good()
        _marker(self.project, run_layout.child_ref(BASE_RUN, 5.0))
        self.later_study(2.5, [5.0], [4.0, 3.0])
        self.doors([5.0], [4.0, 3.0, 2.5], withheld=False)


class E1WriteSide(Case):

    def test_e4_a_new_completed_solve_that_was_not_recorded_is_no_point(self):
        _study(self.project, [5.0, 4.0])

        def after_the_solve(results_dir):
            raise KeyboardInterrupt()
        with mock.patch.object(convergence, "_plastic_fields", after_the_solve), \
                self.assertRaises(KeyboardInterrupt):
            _study(self.project, [5.0, 3.0])
        results = run_layout.results_dir(_child(self.project, 5.0))
        self.assertTrue(run_layout.parsed_results_file(results).is_file())      # the new solve completed
        self.assertFalse(run_layout.solve_failed_file(results).exists())
        self.doors([5.0], [4.0], withheld=False)

    def test_three_sizes_keep_two_points_with_their_own_verdict(self):
        _study(self.project, [5.0, 4.0, 3.0])
        with self.assertRaises(KeyboardInterrupt):
            _study(self.project, [5.0], run=_interrupted_in(5.0))
        self.doors([5.0], [4.0, 3.0], withheld=False)

    def test_ended_in_a_later_size_after_the_replaced_size_was_recorded_anew(self):
        _study(self.project, [5.0, 4.0])
        with self.assertRaises(KeyboardInterrupt):
            _study(self.project, [5.0, 3.0], run=_interrupted_in(3.0))
        raw = _raw(self.project)
        self.assertEqual(sorted(raw), TET_KEYS)                    # 5 was recorded anew: no key
        twin = self.twin([5.0, 4.0])
        for key in ("records", "sizes", "plots", "displacement_extrapolation", "stress_extrapolation"):
            self.assertEqual(raw[key], twin[key], key)
        self.assertNotIn(KEY, self.section()["data"])
        self.assertNotIn("Not a point of this study", self.menu_text())

    def test_m7_every_size_of_the_record_fails(self):
        _study(self.project, [5.0, 4.0])
        body = Door(exit_codes={5.0: 2, 4.0: 2}).call(self.project, ["--sizes", "5,4"])
        self.assertEqual((body["status"], body["exit_code"]), ("size_failed", 2))
        self.assertEqual(body["manifest"], _raw(self.project))
        self.assertEqual((body["manifest"]["records"], body["manifest"]["sizes"], body["manifest"][KEY]),
                         ([], [], [5.0, 4.0]))
        self.assertEqual((body["manifest"]["plots"], body["manifest"]["displacement_extrapolation"]), ({}, None))
        self.assertEqual((body["displacement_verdict"], body["stress_verdict"]), (None, None))
        self.doors([5.0, 4.0], [], withheld=False)

    def test_m8_first_study_ended_after_one_size_was_recorded(self):
        with self.assertRaises(KeyboardInterrupt):
            _study(self.project, [5.0, 4.0], run=_interrupted_in(4.0))
        raw = _raw(self.project)
        self.assertEqual(sorted(raw), TET_KEYS)
        self.assertEqual([r["element_size"] for r in raw["records"]], [5.0])
        section = self.section()
        self.assertEqual(section["data"]["sizes_mm"], [5.0])
        self.assertIsNone(section["data"]["displacement_converged"])
        # G6.5.5.a: the headline is the menu's verdict block (one size: no verdict)
        self.assertTrue(section["narrative"]["headline"].startswith(
            "Largest displacement: no verdict: fewer than two sizes are recorded."),
            section["narrative"]["headline"])
        self.assertNotIn(KEY, section["data"])
        self.assertNotIn("Not a point of this study", section["narrative"]["detail"])

    def test_a_study_that_ends_well_is_key_for_key_as_before(self):
        _study(self.project, [5.0, 4.0, 3.0])
        _study(self.project, [4.0])                               # a recorded size solved again, ok
        raw = _raw(self.project)
        self.assertEqual(sorted(raw), TET_KEYS)
        twin = self.twin([5.0, 4.0, 3.0])
        for key in sorted(set(TET_KEYS) - {"created_at", "updated_at"}):
            self.assertEqual(raw[key], twin[key], key)
        self.assertEqual(convergence.read_study_record(_base(self.project)), raw)
        self.assertNotIn(KEY, self.section()["data"])
        self.assertEqual([p.name for p in _file(self.project).parent.glob("*.tmp")], [])

    def test_a_write_that_is_cut_leaves_the_earlier_whole_record(self):
        _study(self.project, [5.0, 4.0])
        before = _file(self.project).read_bytes()
        with mock.patch.object(convergence.os, "replace", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            _study(self.project, [5.0, 3.0])
        self.assertEqual(_file(self.project).read_bytes(), before)  # never a cut file
        self.assertTrue(_child(self.project, 5.0).is_dir())          # (a) is before the folder goes
        self.assertEqual(convergence.read_study_record(_base(self.project)), json.loads(before))


if __name__ == "__main__":
    unittest.main()
