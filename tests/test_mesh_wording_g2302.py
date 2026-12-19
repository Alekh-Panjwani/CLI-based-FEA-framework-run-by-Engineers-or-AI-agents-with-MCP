"""
Last code words in the mesh attempt text (G2.30.2.a), P1-P7b. Run with:
    python -m unittest tests.test_mesh_wording_g2302 -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from meshing import mesh_quality, mesh_worker, mesher
from postprocessing import run_summary
from tests.test_ladder_wording_g2292 import Base, fail
from tests.test_mesh_ladder import ok_result


def worker_message(exc):
    with tempfile.TemporaryDirectory() as tmp:
        job, res = Path(tmp) / "job.json", Path(tmp) / "res.json"
        job.write_text("{}")
        with mock.patch.object(mesh_worker, "run_job", side_effect=exc):
            mesh_worker.main(["w", str(job), str(res)])
        return json.loads(res.read_text())


def summary(rec):
    text = run_summary.build_text(rec, Path("projects/p/runs/r"))
    start = text.index("MESH")
    return text[start:text.index("SOLVER", start)] if "SOLVER" in text[start:] else text[start:]


def rec_for(rung, fallback):
    return {"mesher": "tet", "element_size": 30.0, "nodes": "1,000", "mesh_rung": rung,
            "mesh_fallback_used": fallback, "mesh_min_element_size": 0.3,
            "mesh_min_scaled_jacobian": 0.07, "mesh_effective_curvature": 12}


class QualityText(unittest.TestCase):
    def test_p1_refusal_has_no_file_path(self):
        q = {"n_inverted": 0, "min_det": 1.0, "min_scaled_jacobian": 0.0005}
        with self.assertRaises(mesh_quality.PipelineError) as ctx:
            mesh_quality.check_quality(q, 0.01)
        msg = str(ctx.exception)
        for bad in ("mesh_quality.py", ".py", "meshing/"):
            self.assertNotIn(bad, msg)
        self.assertIn("0.0005", msg)
        self.assertIn("0.01", msg)
        self.assertTrue(msg.endswith("It is refused."))


class WorkerText(unittest.TestCase):
    def test_p2_gmsh_reason_verbatim(self):
        r = worker_message(Exception("Invalid boundary mesh (overlapping facets)"))
        self.assertEqual(r["message"], "Gmsh: Invalid boundary mesh (overlapping facets)")
        self.assertTrue(r["retryable"])
        self.assertNotIn("Exception", r["message"])

    def test_p3_blank_reason(self):
        self.assertEqual(worker_message(Exception(""))["message"],
                         "Gmsh stopped without giving a reason")

    def test_p3b_other_class_keeps_name(self):
        self.assertEqual(worker_message(KeyError("x"))["message"],
                         "internal error in the mesh step (KeyError): 'x'")


class LadderText(Base):
    def test_p4_attempt_text_has_reason_only(self):
        reason = worker_message(Exception("Invalid boundary mesh (overlapping facets)"))["message"]
        out, _, warn = self.run_ladder([fail(reason), ok_result()], (("a", 1, 1), ("b", 2, 1)))
        text = "\n".join(warn)
        self.assertIn("Gmsh: Invalid boundary mesh (overlapping facets)", text)
        self.assertNotIn("Exception:", text)
        self.assertNotIn("Error:", text)
        self.assertNotIn("rung", text.lower())
        self.assertEqual(out["attempts"][0]["message"], reason)


class SummaryText(unittest.TestCase):
    def test_p5_as_requested_full_lines(self):
        block = summary(rec_for("requested", False))
        self.assertIn("Mesh settings : as requested", block)
        self.assertIn("Smallest elem : 0.3 mm; min scaled Jacobian 0.07; curvature elements 12", block)
        self.assertNotIn("rung", block.lower())

    def test_p6_fallback_mode_number(self):
        block = summary(rec_for("high_order_optimize_2", True))
        self.assertIn("fallback, curved-element optimisation mode 2", block)
        self.assertIn("see mesh_state.json", block)
        self.assertNotIn("rung", block.lower())
        self.assertNotIn("high_order_optimize", block)

    def test_p6b_mode_read_from_ladder_not_name(self):
        ladder = (("requested", 1, 1), ("high_order_optimize_2", 3, 1))
        with mock.patch.object(mesher, "FALLBACK_LADDER", ladder):
            block = summary(rec_for("high_order_optimize_2", True))
        self.assertIn("mode 3", block)
        self.assertNotIn("mode 2", block)

    def test_p7_unknown_rung_and_flag_mismatch(self):
        block = summary(rec_for("xyz", True))
        self.assertIn("fallback", block)
        self.assertNotIn("xyz", block)
        block = summary(rec_for("requested", True))
        self.assertIn("fallback", block)
        self.assertNotIn("as requested", block)

    def test_p7b_hex_has_no_mesh_settings_line(self):
        rec = {"mesher": "hex", "element_size": 30.0, "nodes": "1,000"}
        self.assertNotIn("Mesh settings", summary(rec))


if __name__ == "__main__":
    unittest.main()
