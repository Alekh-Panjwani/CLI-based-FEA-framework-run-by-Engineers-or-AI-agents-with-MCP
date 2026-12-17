"""
G2.23.2.a: a memory_budget / node_ceiling mesh stop is stored in mesh_state.json with its
real reason and numbers, shown in plain words, and refuses an older mesh on disk. Limits are
patched small; real small meshes through the pipeline's own sizing paths; no solve, no ccx.

Run with:
    python -m unittest tests.test_mesh_resource_stop_g23_2a -v
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state, mesh_sizing as sizing

from tests import _project_builder as beam

GIB = 1024 ** 3
TOKENS = ("sizing_unfinished", "memory_budget", "node_ceiling", "target_unreachable", "mesh_stopped")


def _project(tmp):
    project = beam.make_project(Path(tmp))
    beam.write_run(project, "r1")
    return project, run_layout.run_root(project, "r1")


def _ceiling(n):
    return mock.patch.object(policy, "node_ceiling", return_value=n)


def _tet(project, **kw):
    with mock.patch("sys.stdout"):
        return sizing.size_tet_mesh(project, "r1", ram_bytes=8 * GIB, **kw)


def _hex(project, **kw):
    with mock.patch("sys.stdout"):
        return sizing.size_hex_mesh(project, "r1", ram_bytes=8 * GIB, **kw)


def _run(project):
    with mock.patch("sys.stdout"), \
         mock.patch("solving.pygccx_builder.create_model", side_effect=PipelineError("stub")):
        return run_module.run(project, "r1", export_vtu=False, quiet=True)


def _stop_of(run_dir):
    return mesh_run_state.stop_of(mesh_run_state.load_state(run_dir))


def _plain(label):
    return re.sub(r"r1|beam\w*", "", label)


class RecordedReasons(unittest.TestCase):
    def test_b1_reasons_are_storable(self):
        for reason in ("memory_budget", "node_ceiling"):
            self.assertIn(reason, mesh_run_state.STOP_REASONS_RECORDED)

    def test_b2_tet_post_build_node_ceiling_is_stored_with_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with _ceiling(3500):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    _tet(project, size=8.0)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            stop = _stop_of(run_dir)
            self.assertEqual(stop["reason"], "node_ceiling")
            self.assertIn("3,820", stop["message"])
            self.assertIn("3,500", stop["message"])

    def test_b2_tet_predicted_stop_over_older_mesh_is_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _tet(project, size=8.0)
            self.assertIsNone(_stop_of(run_dir))
            with _ceiling(100):
                with self.assertRaises(policy.ResourceStop):
                    _tet(project, size=8.0)
            self.assertEqual(_stop_of(run_dir)["reason"], "node_ceiling")
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            self.assertEqual(ctx.exception.reason, "mesh_stopped")

    def test_b2_tet_memory_budget_is_stored(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch.object(policy, "memory_estimate_bytes", return_value=500 * GIB):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    _tet(project, size=8.0)
            self.assertEqual(ctx.exception.reason, "memory_budget")
            self.assertEqual(_stop_of(run_dir)["reason"], "memory_budget")

    def test_b3_hex_stop_over_older_mesh_is_stored_and_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _hex(project, target_nodes=7_000)
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.CURRENT)
            with _ceiling(6000):
                with self.assertRaises(policy.ResourceStop) as ctx:
                    _hex(project, target_nodes=7_000)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            stop = _stop_of(run_dir)
            self.assertEqual(stop["reason"], "node_ceiling")
            self.assertIn("6,185", stop["message"])
            self.assertIn("6,000", stop["message"])
            self.assertEqual(mesh_run_state.mesh_status(run_dir).state, mesh_run_state.STOPPED)
            with self.assertRaises(policy.ResourceStop) as run_ctx:
                _run(project)
            self.assertEqual(run_ctx.exception.reason, "mesh_stopped")
            # a later passing build clears it
            _hex(project, target_nodes=7_000)
            self.assertIsNone(_stop_of(run_dir))

    def test_b3_hex_stop_without_any_mesh_writes_no_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with _ceiling(6000):
                with self.assertRaises(policy.ResourceStop):
                    _hex(project, target_nodes=7_000)
            self.assertFalse(run_layout.mesh_state_file(run_dir).exists())

    def test_b8_other_failure_keeps_pending_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with mock.patch.object(sizing.policy, "check_nodes", side_effect=PipelineError("boom")):
                with self.assertRaises(PipelineError):
                    _tet(project, size=8.0)
            self.assertEqual(_stop_of(run_dir)["reason"], mesh_run_state.STOP_PENDING)


class Wording(unittest.TestCase):
    def test_b4_run_message_quotes_stored_numbers_and_resource_stop_file_has_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            with _ceiling(3500):
                with self.assertRaises(policy.ResourceStop):
                    _tet(project, size=8.0)
            with self.assertRaises(policy.ResourceStop) as ctx:
                _run(project)
            text = str(ctx.exception)
            self.assertIn("3,820", text)
            self.assertIn("3,500", text)
            record = json.loads(run_layout.resource_stop_file(run_dir).read_text(encoding="utf-8"))
            self.assertEqual(record["reason"], "mesh_stopped")
            self.assertEqual(record["detail"]["mesh_stop_reason"], "node_ceiling")
            self.assertIn("3,820", record["detail"]["measured"])
            self.assertIn("3,500", record["detail"]["limit"])

    def test_b5_b6_menu_line_has_no_code_word(self):
        for reason in ("memory_budget", "node_ceiling", "target_unreachable",
                       mesh_run_state.STOP_PENDING):
            status = mesh_run_state.MeshStatus(mesh_run_state.STOPPED, reason, "tet")
            label = _plain(mesh_run_state.mesh_label(status))
            for token in TOKENS:
                self.assertNotIn(token, label)
            self.assertIsNone(re.search(r"[a-z]+_[a-z]+", label), label)

    def test_b7_thickness_label_is_the_head_line(self):
        status = mesh_run_state.MeshStatus(mesh_run_state.STOPPED, "thickness", "tet")
        self.assertEqual(mesh_run_state.mesh_label(status),
                         "STOPPED (tet): the mesh was rejected (thickness) and is not solved; "
                         "build a new mesh")

    def test_b11_risk_text_with_empty_detail_is_one_plain_line_no_keyerror(self):
        for reason in ("memory_budget", "node_ceiling"):
            for stop in ({"reason": reason, "detail": {}}, {"reason": reason}):
                text = cli.resource_risk_text(stop)
                self.assertIn("not recorded", text)
                self.assertNotIn("Traceback", text)

    def test_b11_risk_text_with_full_detail_unchanged(self):
        d = {"nodes": 10, "mesher": "tet", "kind": "static", "ceiling": 5}
        self.assertIn("Measured : 10 nodes (tet, static run)",
                      cli.resource_risk_text({"reason": "node_ceiling", "detail": d}))

    def test_f1_unlisted_reason_is_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, run_dir = _project(tmp)
            _tet(project, size=8.0)
            with self.assertRaises(PipelineError):
                mesh_run_state.set_stop(run_dir, "bogus", "x")


if __name__ == "__main__":
    unittest.main()
