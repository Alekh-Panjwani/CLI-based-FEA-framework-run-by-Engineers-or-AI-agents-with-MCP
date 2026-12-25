"""
G-H.14.2.b2: the SOLVER block of run_summary.txt never shows an earlier solve's figures.

A run start removes the solver log of the earlier solve (G-H.14.2.b1), so a solver log in the run
is the log of THIS run. When there is none (the start was refused before the solve, or the solve
was interrupted) the whole SOLVER block is the one sentence "No solve ran to its end in this run."
A solve that ran to its end, also one that failed, prints its own time, memory and status.

Case T10 of the plan, on the runs of T2 and T5 of tests/test_restart_gh142b1.py (hand-made solved
run; the solver is a shell script that ends with status 7; NO solver and NO mesher is started).

Run with:
    python -m unittest tests.test_summary_solver_block_gh142b2 -v
"""

import re
import unittest

from core import run_layout
from core.logging_setup import PipelineError
from postprocessing import run_summary

from tests import test_restart_gh142b1 as b1

SENTENCE = "No solve ran to its end in this run."
LABELS = ("Solver time", "Peak memory", "Memory figure", "Memory passes", "Solver status")


def solver_block(text: str) -> list:
    """The lines under the heading SOLVER up to the next blank line."""
    lines = text.splitlines()
    start = lines.index("SOLVER")
    block = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        block.append(line)
    return [line for line in block if set(line.strip()) - set("-=")]      # the rule under the heading apart


class RefusedStartSummaryTests(b1._Base):
    material = "no_such_material"

    def test_t10_a_start_refused_before_the_solve_says_that_no_solve_ran(self):
        self.assertIn("elapsed seconds: 2.0", b1.EARLIER_LOG)          # the earlier solve had figures
        caught, _, _ = self.start()
        self.assertIsInstance(caught, PipelineError)
        text = run_layout.summary_file(self.run_dir).read_text(encoding="utf-8")
        self.assertEqual([line.strip() for line in solver_block(text)], [SENTENCE])
        for line in text.splitlines():
            if line.startswith(("Solver time", "Peak memory", "Solver status")):
                self.assertIsNone(re.search(r"\d", line), line)
        for label in LABELS:
            self.assertNotIn(label, text)
        self.assertNotIn("11.0", text)                                  # the earlier peak memory
        self.assertEqual(text.count(SENTENCE), 1)


class FailedSolveSummaryTests(b1._Base):
    def test_t10_a_solve_that_failed_prints_its_own_status_and_time(self):
        solver = self.script(b1.STATUS_7)
        with b1.stand_in_core(self.project, "r1", solver=solver):
            caught, _, _ = self.start()
        self.assertIsInstance(caught, PipelineError)
        text = run_layout.summary_file(self.run_dir).read_text(encoding="utf-8")
        block = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip() for line in solver_block(text)}
        self.assertEqual(sorted(block), sorted(LABELS))
        self.assertEqual(block["Solver status"], "7")
        log = run_layout.solver_log_file(self.res, self.job).read_text(encoding="utf-8")
        own = re.search(r"^elapsed seconds:\s*([\d.]+)\s*$", log, re.MULTILINE).group(1)
        self.assertEqual(block["Solver time"], f"{own} s")              # its own time, read from its own log
        self.assertNotEqual(block["Solver time"], "2.0 s")              # not the earlier solve's
        self.assertNotIn(SENTENCE, text)


class BuildTextTests(b1._Base):
    def test_the_call_form_is_unchanged_and_follows_the_log_on_disk(self):
        record = {"project": "beamcopy", "run": "r1", "status": run_summary.STATUS_ERROR, "exit_code": 1}
        with_log = run_summary.build_text(record, self.run_dir)        # the hand-made earlier log stands
        self.assertIn("Solver time   : 2.0 s", with_log)
        run_layout.solver_log_file(self.res, self.job).unlink()
        without = run_summary.build_text(record, self.run_dir)
        self.assertEqual([line.strip() for line in solver_block(without)], [SENTENCE])


if __name__ == "__main__":
    unittest.main()
