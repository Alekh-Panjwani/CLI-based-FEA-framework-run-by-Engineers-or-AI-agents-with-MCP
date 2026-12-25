"""
The memory guard of the solve compares the solver's real memory (solving/solve_runner.py):
on macOS the LARGER of the physical footprint and the RSS of `ps`, never less than `ps`.

Cases T1 to T10 of the plan. No mesh is built, no geometry is read and no solver is started:
the "solver" is a Python child that holds nothing and sleeps (T6: one that holds 64 MiB).
Both readings are stubbed by their module name unless a case says REAL.

Run with:
    python -m unittest tests.test_memory_guard_gh342a -v
"""

import contextlib
import ctypes
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from postprocessing import run_summary
from solving import solve_runner

MIB = 1024 ** 2
GIB = 1024 ** 3
LIMIT = 300 * MIB
SLEEPER = "import time; time.sleep(20)"
LOGGER = "solving.solve_runner"


def follow(footprint, ps, platform="darwin", code=SLEEPER, **limits):
    """One followed child under stubbed readings: (result, footprint stub, ps stub)."""
    limits.setdefault("memory_limit_bytes", LIMIT)
    with mock.patch.object(solve_runner, "_guard_platform", return_value=platform), \
         mock.patch.object(solve_runner, "physical_footprint_bytes", side_effect=footprint) as fp, \
         mock.patch.object(solve_runner, "ps_rss_bytes", side_effect=ps) as rss, \
         contextlib.redirect_stdout(io.StringIO()):
        result = solve_runner._run_with_elapsed_indicator(
            [sys.executable, "-c", code], cwd=".", env=dict(os.environ),
            quiet=True, **limits)
    return result, fp, rss


def always(value):
    return lambda pid: value


def sequence(*values):
    """A reading that gives the values in turn and then repeats the last one."""
    calls = []

    def read(pid):
        calls.append(pid)
        return values[min(len(calls), len(values)) - 1]
    return read


class Model:
    ccx_path = "ccx"

    def __init__(self, results):
        self.results = results

    def write_ccx_input_file(self):
        run_layout.ensure_parent(run_layout.inp_file(self.results, "job")).write_text(
            "*HEADING\n", encoding="utf-8")


def run_folder(tmp):
    run_dir = Path(tmp) / "P" / "runs" / "r1"
    results = run_layout.results_dir(run_dir)
    results.mkdir(parents=True)
    return run_dir, results


def solve_with_child(tmp, footprint, ps, code=SLEEPER):
    """solve_runner.solve itself, the solver replaced by a Python child that holds nothing:
    (the exception solve raised, the result of the followed child, run folder, results folder)."""
    run_dir, results = run_folder(tmp)
    real = solve_runner._run_with_elapsed_indicator
    seen = []

    def stand_in(command, **kwargs):
        seen.append(real([sys.executable, "-c", code], **kwargs))
        return seen[-1]

    with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
         mock.patch.object(solve_runner, "_run_with_elapsed_indicator", side_effect=stand_in), \
         mock.patch.object(solve_runner, "_guard_platform", return_value="darwin"), \
         mock.patch.object(solve_runner, "physical_footprint_bytes", side_effect=footprint), \
         mock.patch.object(solve_runner, "ps_rss_bytes", side_effect=ps) as rss, \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            solve_runner.solve(Model(results), results, "job", quiet=True,
                               time_limit_s=300, memory_limit_bytes=LIMIT)
            raised = None
        except PipelineError as exc:
            raised = exc
    return raised, seen[0], run_dir, results, rss


def mocked_stop(tmp, reason, peak=5 * GIB, figure=solve_runner.FIGURE_FOOTPRINT_AND_PS):
    """solve() on a mocked result (no child): (the ResourceStop, run folder, results folder)."""
    run_dir, results = run_folder(tmp)
    stopped = subprocess.CompletedProcess(args=[], returncode=-15, stdout="", stderr="")
    stopped.total_elapsed, stopped.stopped_reason, stopped.peak_memory_bytes = 301.0, reason, peak
    stopped.memory_figure, stopped.ps_only_passes, stopped.no_figure_passes = figure, 0, 0
    with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
         mock.patch.object(solve_runner, "_run_with_elapsed_indicator", return_value=stopped), \
         contextlib.redirect_stdout(io.StringIO()):
        try:
            solve_runner.solve(Model(results), results, "job", time_limit_s=300,
                               memory_limit_bytes=4 * GIB)
            raised = None
        except policy.ResourceStop as exc:
            raised = exc
    return raised, run_dir, results


def summary_of(run_dir):
    return run_summary.build_text({"status": run_summary.STATUS_STOP, "exit_code": 3}, run_dir)


class LargerOfTheTwoFigures(unittest.TestCase):
    def test_t1_footprint_above_the_limit_ends_the_solver_without_ps(self):
        result, fp, rss = follow(always(400 * MIB), always(10 * MIB))
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertLess(result.total_elapsed, 10)
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        self.assertEqual(result.memory_figure, solve_runner.FIGURE_FOOTPRINT_AND_PS)
        self.assertEqual((result.ps_only_passes, result.no_figure_passes), (0, 0))
        self.assertGreaterEqual(fp.call_count, 1)
        self.assertEqual(rss.call_count, 0)      # W6: the footprint alone was above the limit

    def test_t2_ps_above_the_limit_ends_the_solver(self):
        result, _, rss = follow(always(10 * MIB), always(400 * MIB))
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertLess(result.total_elapsed, 10)
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        self.assertGreaterEqual(rss.call_count, 1)

    def test_t3_both_under_the_limit_leave_the_solver_alone(self):
        result, _, _ = follow(always(10 * MIB), always(10 * MIB))
        self.assertIsNone(result.stopped_reason)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.peak_memory_bytes, 10_485_760)
        self.assertEqual((result.ps_only_passes, result.no_figure_passes), (0, 0))

    def test_a_figure_equal_to_the_limit_is_not_a_breach(self):
        result, _, _ = follow(sequence(LIMIT, LIMIT, LIMIT + 1), always(10 * MIB))
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertEqual(result.peak_memory_bytes, LIMIT + 1)


class AReadingThatFails(unittest.TestCase):
    def test_t4_footprint_unreadable_ps_alone_still_ends_the_solver_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs(LOGGER, "WARNING") as logs:
            raised, result, run_dir, results, _ = solve_with_child(
                tmp, always(None), always(400 * MIB))
            log = run_layout.solver_log_file(results, "job").read_text(encoding="utf-8")
            summary = summary_of(run_dir)
        self.assertIsInstance(raised, policy.ResourceStop)
        self.assertEqual(raised.reason, "memory_exceeded")
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertGreaterEqual(result.ps_only_passes, 1)
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        line = f"{result.ps_only_passes} compared ps alone (footprint unreadable), 0 with no figure"
        self.assertIn(f"\nmemory passes: {line}\n", log)
        self.assertIn(f"\nMemory passes : {line}\n", summary)
        self.assertEqual(len([r for r in logs.records if "physical footprint" in r.getMessage()]), 1)

    def test_t5_footprint_unreadable_throughout_is_counted_at_every_pass_with_one_warning(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertLogs(LOGGER, "WARNING") as logs:
            raised, result, run_dir, results, rss = solve_with_child(
                tmp, always(None), always(10 * MIB))
            log = run_layout.solver_log_file(results, "job").read_text(encoding="utf-8")
            summary = summary_of(run_dir)
        self.assertNotIsInstance(raised, policy.ResourceStop)     # the child ended by itself
        self.assertIsNone(result.stopped_reason)
        self.assertEqual(result.returncode, 0)
        self.assertGreaterEqual(result.ps_only_passes, 2)
        self.assertEqual(result.ps_only_passes, rss.call_count)   # every pass compared ps alone
        self.assertEqual(result.no_figure_passes, 0)
        self.assertEqual(result.peak_memory_bytes, 10_485_760)
        line = f"{result.ps_only_passes} compared ps alone (footprint unreadable), 0 with no figure"
        self.assertIn(f"\nmemory passes: {line}\n", log)
        self.assertIn("\nmemory figure: the larger of physical footprint and ps RSS (macOS)\n", log)
        self.assertIn(f"\nMemory passes : {line}\n", summary)
        warnings = [r for r in logs.records if r.levelname == "WARNING"
                    and r.getMessage().startswith("Memory guard")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("ps figure alone", warnings[0].getMessage())

    def test_the_warning_of_the_guard_thread_reaches_the_collector_of_the_run_summary(self):
        import logging
        import run as run_module
        collector = run_module._WarningCollector()
        logging.getLogger().addHandler(collector)
        try:
            result, _, _ = follow(always(None), always(400 * MIB))
        finally:
            logging.getLogger().removeHandler(collector)
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertEqual(result.ps_only_passes, 1)
        self.assertEqual([m for m in collector.messages if "Memory guard" in m], [
            "WARNING: Memory guard: the physical footprint of the solver could not be read; such a "
            "pass compares the ps figure alone, which does not show compressed or swapped memory. "
            "The solver log counts these passes."])

    def test_w3_ps_without_a_figure_compares_the_footprint_alone_and_is_not_counted(self):
        result, _, rss = follow(sequence(10 * MIB, 10 * MIB, 400 * MIB), always(None))
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        self.assertEqual(rss.call_count, 2)
        self.assertEqual((result.ps_only_passes, result.no_figure_passes), (0, 0))

    def test_w3_no_figure_while_the_solver_is_alive_is_counted_and_warned_once(self):
        with self.assertLogs(LOGGER, "WARNING") as logs:
            result, _, _ = follow(sequence(None, None, 400 * MIB), always(None))
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertEqual(result.no_figure_passes, 2)
        self.assertEqual(result.ps_only_passes, 0)
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        self.assertEqual(len([r for r in logs.records if "no memory figure" in r.getMessage()]), 1)


@unittest.skipUnless(sys.platform == "darwin",
                     "the physical footprint is read through libproc, which exists on macOS only")
class RealReadingOnMacOS(unittest.TestCase):
    HELD = 64 * MIB

    def test_t6_a_child_that_holds_64_mib_reads_64_mib_more(self):
        code = (
            "import sys\n"
            "print('ready', flush=True)\n"
            "sys.stdin.readline()\n"
            f"x = bytearray({self.HELD})\n"
            "for i in range(0, len(x), 4096): x[i] = 1\n"
            "print('held', flush=True)\n"
            "sys.stdin.readline()\n"
        )
        child = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(child.stdout.readline().strip(), "ready")
            before = solve_runner.physical_footprint_bytes(child.pid)
            child.stdin.write("\n")
            child.stdin.flush()
            self.assertEqual(child.stdout.readline().strip(), "held")
            after = solve_runner.physical_footprint_bytes(child.pid)
        finally:
            child.communicate("\n", timeout=30)
        self.assertIsInstance(before, int)
        self.assertIsInstance(after, int)
        ratio = (after - before) / self.HELD
        self.assertGreaterEqual(ratio, 0.98, (before, after))
        self.assertLessEqual(ratio, 1.05, (before, after))

    def test_t6_a_pid_that_does_not_exist_is_unreadable_and_raises_nothing(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait(timeout=30)
        self.assertIsNone(solve_runner.physical_footprint_bytes(gone.pid))
        self.assertIsNone(solve_runner.ps_rss_bytes(gone.pid))


class LogKeyAndSummary(unittest.TestCase):
    def test_t7_the_peak_written_to_the_log_is_read_back_into_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            raised, run_dir, results = mocked_stop(tmp, "time_limit", peak=123_456_789)
            log = run_layout.solver_log_file(results, "job").read_text(encoding="utf-8")
            summary = summary_of(run_dir)
        self.assertEqual(raised.reason, "time_limit")
        self.assertIn("\npeak memory MB: 118\n", log)
        self.assertIn("\nPeak memory   : 118 MB (solver process)\n", summary)
        self.assertIn("\nMemory figure : the larger of physical footprint and ps RSS (macOS)\n", summary)
        self.assertIn("\nMemory passes : 0 compared ps alone (footprint unreadable), "
                      "0 with no figure\n", summary)

    def test_a_log_with_only_the_old_key_shows_no_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, results = run_folder(tmp)
            run_layout.ensure_parent(run_layout.solver_log_file(results, "job")).write_text(
                "exit status: 0\nelapsed seconds: 1.000\npeak resident MB: 118\n", encoding="utf-8")
            summary = summary_of(run_dir)
        self.assertIn("\nPeak memory   : not available MB (solver process)\n", summary)
        self.assertIn("\nMemory figure : not available\n", summary)

    def test_every_figure_has_its_words(self):
        for platform, figure in (("darwin", "footprint_and_ps"), ("linux", "ps"), ("win32", "none")):
            self.assertEqual(solve_runner.memory_figure_of(platform), figure)
            self.assertIn(figure, solve_runner.MEMORY_FIGURE_TEXT)


class StopTexts(unittest.TestCase):
    MUST = ("no setting or flag of `fea run` changes it", "Measured", "Limit", "Options for the user",
            "(a)", "(b)", "Exit code 3: NOT SOLVED", "The choice is the user's.")
    MUST_NOT = ("resource_policy.py", ".py", "edit ", "in the code", "approve a", "larger fraction",
                "--accept-resource-risk", "Report this stop", "Do not retry", "choosing an option",
                "STOP AND ASK", "never swaps", "resident")

    def test_t8_the_memory_stop_names_the_measured_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            raised, _, _ = mocked_stop(tmp, "memory")
        self.assertEqual(raised.reason, "memory_exceeded")
        text = str(raised)
        self.assertIn("MEMORY BUDGET EXCEEDED: the solver was stopped. The run is INCOMPLETE.", text)
        self.assertIn("\n  Measured : 5.00 GiB, the larger of physical footprint and ps RSS (macOS)\n",
                      text)
        self.assertIn("\n  Limit    : 4.00 GiB solver budget\n", text)
        for needed in self.MUST:
            self.assertIn(needed, text)
        for bad in self.MUST_NOT:
            self.assertNotIn(bad, text)
        self.assertNotIn("override", text.lower())

    def test_t8_the_measured_line_follows_the_figure_of_the_system(self):
        with tempfile.TemporaryDirectory() as tmp:
            raised, _, _ = mocked_stop(tmp, "memory", figure=solve_runner.FIGURE_PS)
        self.assertIn("\n  Measured : 5.00 GiB, ps RSS alone (no footprint reading on this system)\n",
                      str(raised))

    def test_t8_the_forecast_twin_makes_no_claim_about_swap(self):
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10_000_000):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(250_000, "hex", "linear", 8 * GIB, command="`fea mesh`",
                                   step=policy.STEP_MESH)
        self.assertEqual(ctx.exception.reason, "memory_budget")
        self.assertIn("MEMORY BUDGET EXCEEDED. ", str(ctx.exception))
        self.assertNotIn("never swaps", str(ctx.exception))


class OtherSystems(unittest.TestCase):
    def test_t9_linux_never_reads_the_footprint(self):
        result, fp, rss = follow(always(400 * MIB), sequence(10 * MIB, 400 * MIB), platform="linux")
        self.assertEqual(fp.call_count, 0)
        self.assertEqual(rss.call_count, 2)
        self.assertEqual(result.stopped_reason, "memory_exceeded")
        self.assertEqual(result.memory_figure, solve_runner.FIGURE_PS)
        self.assertEqual(result.peak_memory_bytes, 419_430_400)
        self.assertEqual((result.ps_only_passes, result.no_figure_passes), (0, 0))

    def test_t9_win32_samples_nothing(self):
        result, fp, rss = follow(always(400 * MIB), always(400 * MIB), platform="win32",
                                 time_limit_s=1)
        self.assertEqual((fp.call_count, rss.call_count), (0, 0))
        self.assertEqual(result.stopped_reason, "time_limit")
        self.assertEqual(result.memory_figure, solve_runner.FIGURE_NONE)
        self.assertIsNone(result.peak_memory_bytes)
        self.assertEqual((result.ps_only_passes, result.no_figure_passes), (0, 0))


class TheFieldTheFlavorAndTheRecordSize(unittest.TestCase):
    def test_t10_the_reading_is_the_field_at_72_of_flavor_4_in_a_record_of_296_bytes(self):
        seen = {}

        def call(pid, flavor, record):
            seen.update(pid=pid, flavor=flavor, size=ctypes.sizeof(record))
            for k in range(0, 296, 8):
                struct.pack_into("=Q", record, k, k)
            return 0

        with mock.patch.object(solve_runner, "_proc_pid_rusage", return_value=call):
            self.assertEqual(solve_runner.physical_footprint_bytes(4321), 72)
        self.assertEqual(seen["pid"], 4321)
        self.assertEqual(seen["flavor"], 4)
        self.assertGreaterEqual(seen["size"], 296)

    def test_a_call_that_fails_or_a_library_that_is_missing_reads_unreadable(self):
        with mock.patch.object(solve_runner, "_proc_pid_rusage", return_value=lambda *a: -1):
            self.assertIsNone(solve_runner.physical_footprint_bytes(4321))
        with mock.patch.object(solve_runner, "_proc_pid_rusage", return_value=None):
            self.assertIsNone(solve_runner.physical_footprint_bytes(4321))


if __name__ == "__main__":
    unittest.main()
