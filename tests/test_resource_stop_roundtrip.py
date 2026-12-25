"""G2.7.2.a: the resource stop record run.py writes is the record cli.py reads (real writer, real reader)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cli
import run as run_module
from core import resource_policy as policy, run_layout


def _make_run(project: Path, ref: str) -> Path:
    base = ref.split("/", 1)[0]
    run_layout.config_file(run_layout.run_root(project, base)).parent.mkdir(parents=True, exist_ok=True)
    run_layout.config_file(run_layout.run_root(project, base)).write_text("# stub\n", encoding="utf-8")
    folder = run_layout.run_root(project, ref)
    folder.mkdir(parents=True, exist_ok=True)
    if "/" in ref:
        run_layout.config_file(folder).write_text("# stub\n", encoding="utf-8")
    # G-H.14.2.b1: run.run refuses a run without its tag manifest BEFORE anything of it is changed
    # (it used to refuse it inside _run_core, which this test replaces), so the stub run has one.
    run_layout.ensure_parent(run_layout.manifest_file(folder)).write_text("{}\n", encoding="utf-8")
    return folder


class ResourceStopRoundTrip(unittest.TestCase):
    DETAIL = {"nodes": 1234, "estimate_bytes": 99, "budget_bytes": 50}

    def _stop_and_read(self, ref, reader_ref=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name) / "proj"
        folder = _make_run(project, ref)
        stop = policy.ResourceStop("stub stop", reason="memory_budget", detail=dict(self.DETAIL))
        with mock.patch.object(run_module, "_run_core", side_effect=stop), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(policy.ResourceStop):
                run_module.run(project, ref, export_vtu=False, quiet=True)
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent):
            return folder, cli.read_resource_stop("proj", reader_ref or ref)

    def test_plain_run_round_trip(self):
        folder, got = self._stop_and_read("r1")
        self.assertEqual(got, {"reason": "memory_budget", "detail": self.DETAIL})
        self.assertEqual(run_layout.resource_stop_file(folder), folder / "resource_stop.json")   # P4: unchanged place
        self.assertTrue((folder / "resource_stop.json").is_file())

    def test_study_child_round_trip(self):
        folder, got = self._stop_and_read("r1/10mm")
        self.assertEqual(got, {"reason": "memory_budget", "detail": self.DETAIL})
        self.assertEqual(run_layout.resource_stop_file(folder), folder / "resource_stop.json")

    def test_deliberate_failure_a_record_at_another_name_is_not_found(self):
        # prove the round trip can fail: the writer's file renamed -> the reader must not find it
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name) / "proj"
        folder = _make_run(project, "r1")
        (folder / "resource_stop_other.json").write_text('{"reason": "node_ceiling", "detail": {}}', encoding="utf-8")
        with mock.patch.object(cli, "PROJECTS_DIR", project.parent):
            self.assertIsNone(cli.read_resource_stop("proj", "r1"))

    def test_the_run_of_another_name_has_no_record(self):
        folder, got = self._stop_and_read("r1")
        self.assertIsNotNone(got)
        with mock.patch.object(cli, "PROJECTS_DIR", folder.parents[2].parent):
            self.assertIsNone(cli.read_resource_stop("proj", "r2"))


if __name__ == "__main__":
    unittest.main()
