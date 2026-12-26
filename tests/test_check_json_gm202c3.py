"""GM.20.2.c3: the determinism check at the terminal made fit to be a job. The solver is always a
stand-in; nothing is meshed or solved.

Run with:
    python -m unittest tests.test_check_json_gm202c3 -v
"""

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
import run as run_module
import view
from core import check_json, run_layout, run_lock
from tools import check_solver_determinism as tool

from tests import _project_builder as beam

PIPELINE = Path(__file__).resolve().parents[1]

# The human text of `--threads 2 --trials 2` as the parent commit (20a47a6) printed it.
HUMAN_TWO_TRIALS = """
====================================================================
SOLVER DETERMINISM SELF-TEST
====================================================================
Input      : job.inp
Solver     : /fake/ccx

A correct solver reproduces its own result exactly. Any variation
between identical runs is a data race, and a race produces wrong
answers silently - CalculiX will still exit cleanly.
Equation solver pinned to {pinned} thread(s),
matching how the pipeline actually solves.

  2 thread(s), 2 trials..  reproducible

====================================================================
RESULT: reproducible at 2 thread(s)
====================================================================

"""


def same(inp, threads, trial, pin_solver=True):
    return {"displacement": np.ones((2, 3)), "max_magnitude": 1.0}


def holder_check(project_dir: str, go: str) -> None:
    """A child that runs the real check and stays inside its first stand-in solve until `go`."""
    def solve(inp, threads, trial, pin_solver=True):
        print("HELD", file=sys.__stdout__, flush=True)
        limit = time.monotonic() + 120               # never a child left behind
        while not os.path.exists(go) and time.monotonic() < limit:
            time.sleep(0.01)
        return same(inp, threads, trial)

    with mock.patch.object(tool, "check_solver_available", return_value="/fake/ccx"), \
            mock.patch.object(tool, "_solve_once", side_effect=solve), \
            contextlib.redirect_stdout(io.StringIO()):
        sys.exit(tool.main([project_dir, "r1", "--trials", "1"]))


def files(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes() if p.is_file() else "dir")
            for p in sorted(folder.rglob("*"))}


class _Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name).resolve()
        self.projects = self.tmp / "projects"
        self.project = beam.make_project(self.projects)                 # "beamcopy"
        self.run_dir = beam.write_run(self.project, "r1")
        self.lock = run_layout.lock_file(self.run_dir)

    def solver_input(self) -> Path:
        inp = run_layout.inp_file(run_layout.results_dir(self.run_dir), "job")
        run_layout.ensure_parent(inp).write_text("*NODE\n", encoding="utf-8")
        return inp

    def check(self, *words, solve=same):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(tool, "check_solver_available", return_value="/fake/ccx"), \
                mock.patch.object(tool, "_solve_once", side_effect=solve), \
                mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main([str(self.project), "r1", *words])
        return code, out.getvalue(), err.getvalue()

    def assert_no_lock(self):
        self.assertFalse(os.path.lexists(run_layout.job_dir(self.run_dir)), "the lock's folder is left")

    def env(self, ccx) -> dict:
        return dict(os.environ, FEA_NO_GUI="1", FEA_WORKSPACE=str(self.tmp), CCX_PATH=str(ccx))

    def fea(self, ccx, *words):
        return subprocess.run([sys.executable, "cli.py", "check", "beamcopy", "r1", *words],
                              cwd=str(PIPELINE), env=self.env(ccx), capture_output=True, text=True,
                              timeout=120)

    def script(self, body: str) -> Path:
        path = self.tmp / "fake_ccx"
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path


class ReaderTests(_Base):
    def test_the_body_comes_back_key_for_key(self):
        self.solver_input()
        code, out, _ = self.check("--json", "--threads", "1", "--trials", "2")
        body = check_json.read_child_body(out.encode("utf-8"), code)
        self.assertEqual(body, json.loads(out))
        self.assertEqual((body["status"], body["solves_run"]), ("deterministic", 2))

    def test_empty_cut_off_or_not_matching_stdout_is_none(self):
        good = json.dumps({"command": "check", "status": "deterministic", "exit_code": 0}).encode()
        self.assertIsNotNone(check_json.read_child_body(good, 0))
        for label, data, code in (("empty", b"", 0), ("cut off", good[:-7], 0), ("two", good + good, 0),
                                  ("stray text", b"x\n" + good, 0), ("other code", good, 1),
                                  ("other command", good.replace(b"check", b"run"), 0),
                                  ("unknown word", good.replace(b"deterministic", b"fine"), 0),
                                  ("word of another code", good.replace(b'"deterministic"', b'"locked"'), 0),
                                  ("not UTF-8", b"\xff", 0)):
            with self.subTest(label):
                self.assertIsNone(check_json.read_child_body(data, code))


class NeverSolvedTests(_Base):
    def test_no_verdict_no_trial_folder_no_file_changed(self):
        before = files(self.project)
        code, out, _ = self.check("--json", "--threads", "1", "--trials", "2")
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["exit_code"], body["solves_run"]), (1, "error", 1, 0))
        self.assertIn("Run the analysis once first.", body["message"])
        self.assertEqual(files(self.project), before)


class HumanTextTests(_Base):
    def setUp(self):
        super().setUp()
        self.solver_input()

    def test_two_trials_are_byte_equal_to_the_parent_commit(self):
        code, out, _ = self.check("--threads", "2", "--trials", "2")
        self.assertEqual(code, 0)
        self.assertEqual(out, HUMAN_TWO_TRIALS.format(pinned=tool.cfg.CCX_EQUATION_SOLVER_THREADS))

    def test_one_trial_calls_the_solver_neither_reproducible_nor_deterministic(self):
        for words in (["--threads", "2"], ["--sweep"]):
            with self.subTest(words=words):
                code, out, _ = self.check(*words, "--trials", "1")
                self.assertEqual(code, 0)
                self.assertNotIn("reproducible", out.lower())
                self.assertNotIn("deterministic", out.lower())
                self.assertIn("RESULT: not compared", out)


class LockEndTests(_Base):
    def setUp(self):
        super().setUp()
        self.solver_input()

    def test_the_lock_stands_during_each_solve_and_not_after_ok(self):
        seen = []

        def solve(inp, threads, trial, pin_solver=True):
            seen.append(json.loads(self.lock.read_text(encoding="utf-8"))["what"])
            return same(inp, threads, trial)

        for words in ([], ["--json"]):
            with self.subTest(words=words):
                self.assertEqual(self.check(*words, "--trials", "2", solve=solve)[0], 0)
                self.assert_no_lock()
        self.assertEqual(seen, ["check"] * 4)

    def test_no_lock_after_an_error_or_an_interrupt(self):
        def fails(*args, **kwargs):
            raise RuntimeError("boom")

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        self.assertEqual(self.check("--json", solve=fails)[0], 1)
        self.assert_no_lock()
        for words in ([], ["--json"]):
            with self.subTest(words=words):
                with self.assertRaises(KeyboardInterrupt):
                    self.check(*words, solve=interrupted)
                self.assert_no_lock()

    def test_a_job_check_adopts_its_own_lock(self):
        token = "j" * 32
        run_layout.job_dir(self.run_dir).mkdir()
        self.lock.write_bytes(run_lock._record_bytes(run_lock.WHAT_JOB, os.getppid(), "x", token))
        with mock.patch.object(run_lock, "_JOB_TOKEN", [token]):
            code, out, _ = self.check("--json", "--trials", "2")
        self.assertEqual((code, json.loads(out)["status"]), (0, "deterministic"))
        self.assert_no_lock()


def frd_text(rows) -> str:
    """A hand-made ASCII .frd with one DISP block: one (D1, D2, D3) row per node, fixed columns."""
    head = [f"    1PSTEP{1:26d}{1:12d}{1:12d}",
            f"  100CL  101{1.0:12.9f}{len(rows):12d}{'':20}{0:2d}{1:5d}{'':10}{1:2d}",
            " -4  DISP        4    1"]
    head += [f" -5  D{i}          1    2    {i}    0" for i in (1, 2, 3)]
    head.append(" -5  ALL         1    2    0    0    1ALL")
    nodes = [f" -1{n:10d}" + "".join(f"{v:12.5E}" for v in row) for n, row in enumerate(rows, 1)]
    return "\n".join(head + nodes + [" -3"]) + "\n"


NAN, INF = float("nan"), float("inf")
FINITE = [[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]]
ONE_NAN = [[0.0, 0.0, 0.0], [1.0, NAN, 2.0]]


@unittest.skipIf(sys.platform == "win32", "a shell stand-in")
class NotFiniteTests(_Base):
    """W-1: displacements that are not finite, read by the real parser from a stand-in's .frd."""

    def setUp(self):
        super().setUp()
        inp = self.solver_input()
        inp.write_text("*NODE\n1, 0.0, 0.0, 0.0\n2, 1.0, 0.0, 0.0\n", encoding="utf-8")

    def stand_in(self, *trials) -> str:
        """A ccx whose trial N writes trials[N]; a later trial writes the last one given."""
        for n in range(8):
            (self.tmp / f"{n}.frd").write_text(frd_text(trials[min(n, len(trials) - 1)]), encoding="utf-8")
        return str(self.script(f'cp "{self.tmp}/${{PWD##*_}}.frd" "$2.frd"\n'))

    def run_tool(self, ccx, *words):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(tool, "check_solver_available", return_value=ccx), \
                mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main([str(self.project), "r1", *words])
        return code, out.getvalue()

    def assert_difference(self, *trials):
        ccx = self.stand_in(*trials)
        code, out = self.run_tool(ccx, "--json", "--threads", "1", "--trials", "2")
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["exit_code"]), (2, "non_deterministic", 2), out)
        self.assertEqual((body["safe_threads"], body["unsafe_threads"]), ([], [1]))
        result = body["results"][0]
        self.assertEqual((result["deterministic"], result["max_deviation"], result["magnitude_spread"]),
                         (False, "inf", "inf"))
        code, out = self.run_tool(ccx, "--threads", "1", "--trials", "2")
        self.assertEqual(code, 2, out)
        self.assertIn("RESULT: NON-DETERMINISTIC AT 1 thread(s)", out)
        self.assert_no_lock()

    def assert_nothing_established(self, trials, *frds):
        ccx = self.stand_in(*frds)
        words = ("--threads", "3", "--trials", str(trials))
        code, out = self.run_tool(ccx, "--json", *words)
        body = json.loads(out)
        self.assertEqual((code, body["status"], body["exit_code"]), (1, "error", 1), out)
        self.assertIn("displacements are not finite", body["message"])
        self.assertIn("at 3 thread(s)", body["message"])
        self.assertEqual((body["results"], body["safe_threads"], body["unsafe_threads"],
                          body["solves_run"]), ([], [], [], trials))
        with self.assertRaisesRegex(tool.PipelineError, r"not finite.*3 thread\(s\)|3 thread\(s\).*not finite"):
            self.run_tool(ccx, *words)
        self.assert_no_lock()

    def test_nan_in_the_second_trial_only(self):
        self.assert_difference(FINITE, ONE_NAN)

    def test_nan_in_the_first_trial_only(self):
        self.assert_difference(ONE_NAN, FINITE)

    def test_nan_at_another_place_or_another_kind_or_beside_a_finite_difference(self):
        for label, second in (("place", [[NAN, 0.0, 0.0], [1.0, 2.0, 2.0]]),
                              ("kind", [[0.0, 0.0, 0.0], [1.0, INF, 2.0]]),
                              ("finite value", [[0.0, 0.0, 0.0], [1.5, NAN, 2.0]])):
            with self.subTest(label):
                self.assert_difference(ONE_NAN, second)

    def test_the_same_nan_in_every_trial(self):
        self.assert_nothing_established(2, ONE_NAN)

    def test_nan_with_one_trial(self):
        self.assert_nothing_established(1, ONE_NAN)

    def test_the_same_infinity_in_every_trial(self):
        self.assert_nothing_established(2, [[0.0, 0.0, 0.0], [INF, 2.0, 2.0]])

    def test_finite_displacements_are_judged_as_before(self):
        other = [[0.0, 0.0, 0.0], [1.0, 2.0, 2.5]]
        for trials, expected in (((FINITE,), (0, "deterministic", True, 0.0)),
                                 ((FINITE, other), (2, "non_deterministic", False, 0.5))):
            with self.subTest(expected=expected):
                code, out = self.run_tool(self.stand_in(*trials), "--json", "--trials", "2")
                body = json.loads(out)
                result = body["results"][0]
                self.assertEqual((code, body["status"], result["deterministic"], result["max_deviation"]),
                                 expected)

    def test_one_trial_calls_no_thread_count_safe(self):
        for trials, verdict, safe, flag in ((1, "not_compared", [], None), (2, "deterministic", [3], True)):
            with self.subTest(trials=trials):
                words = ("--threads", "3", "--trials", str(trials))
                ccx = self.stand_in(FINITE)
                code, out = self.run_tool(ccx, "--json", *words)
                body = json.loads(out)
                self.assertEqual((code, body["status"], body["solves_run"]), (0, verdict, trials), out)
                self.assertEqual((body["safe_threads"], body["unsafe_threads"],
                                  body["results"][0]["deterministic"]), (safe, [], flag))
                code, out = self.run_tool(ccx, *words)
                self.assertEqual(code, 0, out)
                self.assertNotIn("NON-DETERMINISTIC", out)
                self.assertIn("RESULT: not compared: one solve per thread count, at 3 thread(s)"
                              if trials == 1 else "RESULT: reproducible at 3 thread(s)", out)

    def test_the_fea_door_human_and_json(self):
        ccx = self.stand_in(ONE_NAN)
        done = self.fea(ccx, "--json", "--trials", "2")
        body = json.loads(done.stdout)
        self.assertEqual((done.returncode, body["status"]), (1, "error"), done.stderr)
        self.assertIn("not finite", body["message"])
        done = self.fea(ccx, "--trials", "2")
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("PIPELINE ERROR", done.stderr)
        self.assertIn("not finite", done.stderr)
        self.assertNotIn("RESULT", done.stdout)


@unittest.skipIf(sys.platform == "win32", "the identity of a process is read with ps")
class HeldRunTests(_Base):
    """A check is held in a child process; every other door of the run is refused."""

    def setUp(self):
        super().setUp()
        self.solver_input()
        frd = run_layout.frd_file(run_layout.results_dir(self.run_dir),
                                  run_layout.jobname(self.project, "r1"))
        run_layout.ensure_parent(frd).write_text("hand-made frd\n", encoding="utf-8")
        run_layout.vtu_for_frd(frd).write_text("<VTKFile/>\n", encoding="utf-8")
        self.go = self.tmp / "go"
        code = "import sys; from tests import test_check_json_gm202c3 as t; t.holder_check(*sys.argv[1:])"
        self.holder = subprocess.Popen(
            [sys.executable, "-c", code, str(self.project), str(self.go)], cwd=str(PIPELINE), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env("/nonexistent/ccx"))
        self.addCleanup(self._end)
        line = self.holder.stdout.readline()
        if line.strip() != "HELD":
            self.fail(f"the held check did not start: {line!r} {self.holder.stderr.read()}")
        self.named = f"is in use: check (process {self.holder.pid} on "
        self.before = files(self.project)

    def _end(self):
        if self.holder.poll() is None:
            self.holder.kill()
        self.holder.communicate(timeout=30)

    def assert_refused(self, body):
        self.assertEqual((body["status"], body["exit_code"]), ("locked", 1), body)
        self.assertIn(self.named, body["message"])
        self.assertEqual(files(self.project), self.before)

    def test_second_check_run_report_and_menu_are_refused_and_no_lock_stays(self):
        code, out, _ = self.check("--json", "--trials", "2")                       # a second check
        body = json.loads(out)
        self.assert_refused(body)
        self.assertEqual((body["solves_run"], body["results"], body["trial_folders_left"]), (0, [], []))

        done = self.fea("/nonexistent/ccx", "--json")                              # through the net
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assert_refused(json.loads(done.stdout))

        done = self.fea("/nonexistent/ccx")                                        # the human door
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("PIPELINE ERROR", done.stderr)
        self.assertIn(self.named, done.stderr)

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(run_module, "_run_core") as core:
            run_body = run_module.json_body([str(self.project), "r1"])
            report_body = view.json_body([str(self.project), "r1", "--report", "--no-open"])
        core.assert_not_called()
        self.assert_refused(run_body)
        self.assert_refused(report_body)

        real_run, said = subprocess.run, []                                        # the menu entry

        def captured(command, **kwargs):
            done = real_run(command, capture_output=True, text=True, timeout=120, **kwargs)
            said.append((done.returncode, done.stderr))
            return done

        with mock.patch.object(cli, "PROJECTS_DIR", self.projects), \
                mock.patch.object(cli.subprocess, "run", side_effect=captured), \
                mock.patch.object(cli, "choose", side_effect=["check", None]), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.run_menu("beamcopy", "r1")
        self.assertEqual([code for code, _ in said], [1])
        self.assertIn(self.named, said[0][1])
        self.assertEqual(files(self.project), self.before)

        self.go.write_text("go", encoding="utf-8")
        self.holder.communicate(timeout=60)
        self.assertEqual(self.holder.returncode, 0)
        self.assert_no_lock()

    def test_a_check_on_a_run_held_by_another_door_is_refused_before_anything_is_made(self):
        self.go.write_text("go", encoding="utf-8")
        self.holder.communicate(timeout=60)
        other = subprocess.Popen(
            [sys.executable, "-c", "import sys; from tests import test_run_lock_gm42a as t; "
             "t.holder_main(*sys.argv[1:])", str(self.run_dir), "report"],
            cwd=str(PIPELINE), text=True, stdout=subprocess.PIPE)
        self.addCleanup(lambda: (other.kill(), other.communicate(timeout=30)))
        self.assertEqual(other.stdout.readline().strip(), "HELD")
        before, solve = files(self.project), mock.Mock()
        code, out, _ = self.check("--json", solve=solve)
        self.assertEqual((code, json.loads(out)["status"]), (1, "locked"))
        with self.assertRaises(run_lock.RunLocked):
            self.check(solve=solve)
        solve.assert_not_called()
        self.assertEqual(files(self.project), before)


@unittest.skipIf(sys.platform == "win32", "signals and a shell stand-in")
class SignalTests(_Base):
    """The stand-in solver kills its parent, the check process."""

    def setUp(self):
        super().setUp()
        self.inp = self.solver_input()

    def test_one_error_object_then_the_next_check_replaces_the_stale_lock(self):
        done = self.fea(self.script("kill -9 $PPID\n"), "--json", "--trials", "2")
        body = json.loads(done.stdout)
        self.assertEqual((done.returncode, body["status"], body["exit_code"], body["child_exit_code"]),
                         (1, "error", 1, -9), done.stderr)
        self.assertEqual((body["results"], body["solves_run"], body["trial_folders_left"]),
                         ([], None, None))
        self.assertIsNone(check_json.read_child_body(b"", -9))
        self.assertTrue(self.lock.is_file())
        self.assertTrue((self.inp.parent / "_determinism_trial_0").is_dir())

        ccx = str(self.script('echo "1.0 2.0 2.0" > "$2.frd"\n'))

        def parse(path):
            values = np.array([[float(x) for x in Path(path).read_text().split()]])
            return {"displacement": values, "disp_magnitude": np.linalg.norm(values, axis=1)}

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(tool, "check_solver_available", return_value=ccx), \
                mock.patch.object(tool.frd_parser, "parse_frd", parse), \
                mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            code = tool.main([str(self.project), "r1", "--json", "--trials", "2"])
        self.assertEqual((code, json.loads(out.getvalue())["status"]), (0, "deterministic"))
        self.assertIn("was left by a process that no longer exists (check,", err.getvalue())
        self.assert_no_lock()
        self.assertEqual(list(self.inp.parent.glob("_determinism_trial_*")), [])


if __name__ == "__main__":
    unittest.main()
