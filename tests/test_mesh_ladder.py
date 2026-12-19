"""
The meshing fallback ladder (meshing/mesher.py), the subprocess worker
(meshing/mesh_worker.py) and the independent quality check
(meshing/mesh_quality.py).

Run with:
    python -m unittest tests.test_mesh_ladder -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_quality, mesher

from tests import _project_builder as beam


def good_tet10():
    """A unit-ish straight-sided tet10 in Gmsh node order."""
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    pairs = [(0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)]
    mids = [(corners[a] + corners[b]) / 2 for a, b in pairs]
    return np.vstack([corners, mids])[None]


class QualityTests(unittest.TestCase):
    def test_straight_tet_is_perfect(self):
        q = mesh_quality.tet10_quality(good_tet10())
        self.assertEqual(q["n_inverted"], 0)
        self.assertAlmostEqual(q["min_scaled_jacobian"], 1.0, places=9)
        mesh_quality.check_quality(q)

    def test_inverted_mesh_refused(self):
        bad = good_tet10().copy()
        bad[0, [1, 2]] = bad[0, [2, 1]]          # swap two corners: negative volume
        q = mesh_quality.tet10_quality(bad)
        self.assertGreater(q["n_inverted"], 0)
        with self.assertRaises(PipelineError) as ctx:
            mesh_quality.check_quality(q)
        self.assertIn("inverted", str(ctx.exception))

    def test_folded_midside_node_refused(self):
        bad = good_tet10().copy()
        bad[0, 4] = bad[0, 4] + np.array([0, 0, 2.0])   # midside node thrown far out
        with self.assertRaises(PipelineError):
            mesh_quality.check_quality(mesh_quality.tet10_quality(bad))

    def test_below_threshold_refused(self):
        with self.assertRaises(PipelineError):
            mesh_quality.check_quality(
                {"n_inverted": 0, "min_det": 1.0, "min_scaled_jacobian": 0.001})


def ok_result(nodes=100, sj=0.5):
    return {"ok": True, "stats": {
        "nodes": nodes, "tet10_elements": 50,
        "entity_tags": {"FIX": [2, [1]]},
        "quality": {"min_scaled_jacobian": sj, "min_det": 1.0, "n_inverted": 0,
                    "min_edge_mm": 1.5, "n_elements": 50}}}


CRASH = {"ok": False, "retryable": True, "message": "the meshing process died with return code -6"}


class LadderTests(unittest.TestCase):
    def build(self, results, tmp, ladder=None):
        calls = []

        def fake(job):
            calls.append(job)
            Path(job["mesh_path"]).write_text("mesh")
            return results[len(calls) - 1]

        with mock.patch.object(mesher, "_run_worker", side_effect=fake):
            out = mesher.build_mesh(Path("x.step"), Path(tmp), Path(tmp) / "m" / "mesh.msh",
                                    {"FIX"}, 30.0, 12, ladder=ladder)
        return out, calls

    def test_first_rung_success_is_not_a_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self.build([ok_result()], tmp)
            self.assertEqual(len(calls), 1)
            self.assertFalse(out["fallback_used"])
            self.assertEqual(out["mesh_rung"], "requested")
            self.assertEqual(out["requested_element_size"], 30.0)
            self.assertTrue((Path(tmp) / "m" / "mesh.msh").is_file())

    def test_crash_walks_the_ladder_in_order_and_records_rung(self):
        ladder = (("a", 1, 1), ("b", 2, 1), ("c", 2, 2))
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self.build([CRASH, CRASH, ok_result(nodes=777)], tmp, ladder)
            self.assertEqual([(c["high_order_optimize"], c["curvature_elements"]) for c in calls],
                             [(1, 12), (2, 12), (2, 24)])
            self.assertEqual(out["mesh_rung"], "c")
            self.assertTrue(out["fallback_used"])
            self.assertEqual(out["nodes"], 777)
            self.assertEqual(out["min_element_size_mm"], 1.5)
            self.assertEqual([a["ok"] for a in out["attempts"]], [False, False, True])

    def test_default_ladder_starts_with_requested_settings(self):
        self.assertEqual(mesher.FALLBACK_LADDER[0], ("requested", 1, 1))

    def test_all_rungs_fail_is_a_hard_stop_and_writes_no_mesh(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError) as ctx:
                self.build([CRASH, CRASH], tmp, (("a", 1, 1), ("b", 2, 1)))
            self.assertIn("every setting tried failed", str(ctx.exception))
            self.assertFalse((Path(tmp) / "m" / "mesh.msh").exists())
            self.assertEqual(list((Path(tmp) / "m").iterdir()), [])  # attempt file removed or never kept

    def test_poor_quality_result_is_refused_and_ladder_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self.build([ok_result(sj=0.001), ok_result(sj=0.4)], tmp,
                                    (("a", 3, 1), ("b", 2, 1)))
            self.assertEqual(out["mesh_rung"], "b")

    def test_only_poor_quality_results_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError):
                self.build([ok_result(sj=0.001)], tmp, (("a", 3, 1),))

    def test_deliberate_refusal_is_not_retried(self):
        refusal = {"ok": False, "retryable": False, "message": "no volume"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PipelineError) as ctx:
                self.build([refusal, ok_result()], tmp)
            self.assertEqual(str(ctx.exception), "no volume")


class SummaryRecordTests(unittest.TestCase):
    def test_run_summary_names_the_fallback_rung(self):
        from postprocessing import run_summary
        rec = {"mesher": "tet", "element_size": 30.0, "nodes": "1,000",
               "mesh_rung": "high_order_optimize_2", "mesh_fallback_used": True,
               "mesh_min_element_size": 0.3, "mesh_min_scaled_jacobian": 0.07,
               "mesh_effective_curvature": 12}
        text = run_summary.build_text(rec, Path("projects/p/runs/r"))
        self.assertIn("Mesh settings : fallback, curved-element optimisation mode 2", text)
        self.assertIn("min scaled Jacobian 0.07", text)


class WorkerProcessTests(unittest.TestCase):
    def test_crashing_worker_becomes_structured_failure(self):
        # a worker killed by a signal, standing in for Gmsh's C++ abort. SIGKILL rather than
        # os.abort(): SIGABRT makes macOS show a "Python quit unexpectedly" dialog on every suite run
        fake_cmd = [mesher.sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]
        real_run = mesher.subprocess.run

        def run(cmd, **kw):
            return real_run(fake_cmd, **kw)

        with mock.patch.object(mesher.subprocess, "run", side_effect=run):
            result = mesher._run_worker({"x": 1})
        self.assertFalse(result["ok"])
        self.assertTrue(result["retryable"])
        self.assertIn("died with return code", result["message"])

    def test_real_beam_mesh_through_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1")
            run_dir = run_layout.run_root(project, "r1") if hasattr(run_layout, "run_root") \
                else beam.run_dir_of(project, "r1")
            out = mesher.build_mesh(
                step_path=next((project / "geometry").glob("*.step")), run_dir=run_dir,
                mesh_path=run_layout.mesh_file(run_dir),
                required_tags={"FIXED_END", "LOAD_FACE"}, element_size=8.0)
            self.assertFalse(out["fallback_used"])
            self.assertGreater(out["nodes"], 0)
            self.assertGreater(out["min_scaled_jacobian"], 0.1)
            self.assertTrue(run_layout.mesh_file(run_dir).is_file())


if __name__ == "__main__":
    unittest.main()
