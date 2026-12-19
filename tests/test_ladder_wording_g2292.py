"""
Wording of the tet mesher's attempt messages (G2.29.2.a). Expected text is built
from the fake worker's inputs. Run with:
    python -m unittest tests.test_ladder_wording_g2292 -v
"""

import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.logging_setup import PipelineError
from meshing import mesher
from tests.test_mesh_ladder import ok_result

BANNED = ["rung", "highorderoptimize", "fallback ladder", "mesh attempt", "mesh built",
          "smaller element size", "smaller size", "pass"]


def fail(msg):
    return {"ok": False, "retryable": True, "message": msg}


class Base(unittest.TestCase):
    def run_ladder(self, results, ladder, curvature=12):
        calls = []

        def fake(job):
            calls.append(job)
            Path(job["mesh_path"]).write_text("mesh")
            return results[len(calls) - 1]

        out, err = None, None
        with tempfile.TemporaryDirectory() as tmp, \
                self.assertLogs(mesher.log, level="DEBUG") as cap, \
                mock.patch.object(mesher, "_run_worker", side_effect=fake):
            try:
                out = mesher.build_mesh(Path("x.step"), Path(tmp), Path(tmp) / "m" / "mesh.msh",
                                        {"FIX"}, 30.0, curvature, ladder=ladder)
            except PipelineError as exc:
                err = exc
        warn = [r.getMessage() for r in cap.records if r.levelname == "WARNING"]
        return out, err, warn

    def no_banned(self, text):
        low = text.lower()
        for word in BANNED:
            self.assertNotIn(word, low, word)
        for line in text.splitlines():
            self.assertIsNone(re.match(r"[A-Z]{5,}", line.strip()), line)


LB = (("a", 1, 1), ("b", 2, 2), ("c", 2, 3))


class CaseA(Base):
    def test_a_single_retry_names_only_optimisation(self):
        out, _, warn = self.run_ladder([fail("boom A"), ok_result(nodes=12345)],
                                       (("a", 1, 1), ("b", 2, 1)))
        self.assertEqual(len(warn), 2)
        self.assertIn("attempt 1 of 2", warn[0])
        self.assertIn("curvature refinement 12", warn[0])
        self.assertIn("optimisation mode 1", warn[0])
        self.assertIn("boom A", warn[0])
        self.assertIn("different settings", warn[0])
        self.assertIn("optimisation mode 1 -> 2", warn[1])
        self.assertNotIn("curvature refinement 12 ->", warn[1])
        self.assertIn("12,345 nodes", warn[1])
        self.assertIn("1.5 mm", warn[1])
        self.assertIn("0.500", warn[1])
        self.assertEqual(out["mesh_rung"], "b")
        self.no_banned("\n".join(warn))


class CaseB(Base):
    def test_b_failed_lines_carry_each_attempts_own_settings(self):
        out, _, warn = self.run_ladder([fail("boom A"), fail("boom B"), ok_result()], LB)
        self.assertEqual(len(warn), 3)               # 2 failed + 1 success
        self.assertIn("curvature refinement 12", warn[0]); self.assertIn("boom A", warn[0])
        self.assertIn("curvature refinement 24", warn[1]); self.assertIn("boom B", warn[1])
        self.assertNotIn("refinement 12", warn[1])
        self.assertIn("optimisation mode 1", warn[0])
        self.assertIn("optimisation mode 2", warn[1])
        self.assertIn("curvature refinement 12 -> curvature refinement 36", warn[2])
        self.assertIn("optimisation mode 1 -> 2", warn[2])
        self.assertIn("attempt 3 of 3", warn[2])
        self.assertNotIn("failed", warn[2])
        self.assertEqual(out["mesh_rung"], "c")
        self.assertEqual(out["effective_curvature_elements"], 36)
        self.assertEqual([a["rung"] for a in out["attempts"]], ["a", "b", "c"])
        self.assertEqual(out["attempts"][0]["message"], "boom A")
        self.no_banned("\n".join(warn))


class CaseC(Base):
    def test_c_all_failed_lists_each_attempt(self):
        _, err, warn = self.run_ladder([fail("r1"), fail("r2"), fail("r3")], LB)
        text = str(err)
        lines = text.splitlines()
        self.assertEqual(lines[0], "Meshing at 30 mm failed: every setting tried failed. "
                                   "No mesh was written.")
        self.assertEqual(len(lines), 4)
        for line, reason, curv in zip(lines[1:], ["r1", "r2", "r3"], [12, 24, 36]):
            self.assertIn(reason, line)
            self.assertIn(f"curvature refinement {curv}", line)
        self.assertEqual(len(warn), 3)
        self.assertNotIn("Trying", warn[2])           # nothing left to try
        self.assertIn("Trying", warn[0])
        self.no_banned(text)
        self.no_banned("\n".join(warn))

    def test_c_refused_attempt_in_all_failed_list_is_labelled_refused(self):
        _, err, warn = self.run_ladder(
            [ok_result(sj=0.001), fail("r2"), fail("r3")], LB)
        lines = str(err).splitlines()
        self.assertIn("refused by the mesh quality check", lines[1])
        self.assertNotIn("failed:", lines[1])
        self.assertIn("failed: r2", lines[2])
        self.assertIn("refused by the mesh quality check", warn[0])
        self.no_banned(str(err))

    def test_c_curvature_zero_prints_off(self):
        _, err, warn = self.run_ladder([fail("r1"), fail("r2")],
                                       (("a", 1, 1), ("b", 2, 2)), curvature=0)
        self.assertIn("curvature refinement off", warn[0])
        self.assertIn("curvature refinement off", str(err))
        self.assertNotIn("curvature refinement 0", str(err) + "".join(warn))


class CaseD(Base):
    def test_d_refused_first_attempt_is_not_called_a_crash(self):
        out, _, warn = self.run_ladder([ok_result(sj=0.001), ok_result(nodes=2000)], LB)
        self.assertIn("refused by the mesh quality check", warn[0])
        self.assertIn("0.0010", warn[0])
        self.assertNotIn("Use a smaller", warn[0])
        self.assertNotIn("..", warn[0])
        self.assertNotIn("failed", warn[1])
        self.assertIn("attempt 2 of 3", warn[1])
        self.assertIn("curvature refinement 12 -> curvature refinement 24", warn[1])
        self.assertIn("2,000 nodes", warn[1])
        self.assertEqual(out["attempts"][0]["message"][-len("It is refused."):], "It is refused.")
        self.no_banned("\n".join(warn))


class CaseE(Base):
    def test_e_deliberate_refusal_raises_worker_message_only(self):
        refusal = {"ok": False, "retryable": False, "message": "no volume"}
        _, err, warn = self.run_ladder([refusal, ok_result()], LB)
        self.assertEqual(str(err), "no volume")
        self.assertEqual(warn, [])


class SameSettingsLater(Base):
    def test_later_attempt_equal_to_request_is_truthful(self):
        out, _, warn = self.run_ladder([fail("x"), ok_result()], (("a", 1, 1), ("b", 1, 1)))
        self.assertIn("Trying the next attempt.", warn[0])
        self.assertNotIn("different settings", warn[0])
        self.assertIn("attempt 2 of 2", warn[1])
        self.assertIn("earlier attempts did not succeed", warn[1])
        self.assertNotIn("->", warn[1])
        self.assertNotIn("different setting", warn[1])


if __name__ == "__main__":
    unittest.main()
