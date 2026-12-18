"""
G2.26.2.a: stop-text residue after G2.18.2.a (wording only). Every text comes out of the REAL
raising function (check_nodes, sizing_loop, thickness_stop, size_tet_mesh / size_hex_mesh,
run.run on a stopped mesh, solve_runner.solve); no text is mocked. Q1 no override talk in
the footer, Q2 the accept path stays only where it is real, Q3 each "no setting/flag"
phrase names its true command, Q4 mesh headlines claim nothing about the disk or `fea run`,
Q5 docstrings.

Run with:
    python -m unittest tests.test_stop_residue_g2262 -v
"""

import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run as run_module
from core import resource_policy as policy, run_layout
from meshing import mesh_sizing as sizing
from solving import solve_runner

from tests import _project_builder as beam
from tests.test_mesh_stop_gate_g2192 import _project, _run, _stop_tet
from tests.test_stop_wording import stop_text
from tests.test_stop_wording_g2182 import _measure

GIB = 1024 ** 3
NEUTRAL = ("Report this stop and the options above to the user. Do not retry or change a "
           "limit; choosing an option is the user's step.")
FORBIDDEN = ("override until", "until the user has decided", "decision is the user's",
             "add an override", "asks the user")
FLAG = "--accept-resource-risk"


def _check(nodes, mesher, ram, ceiling=None, **kw):
    with mock.patch.object(policy, "NODE_CEILING_LINEAR", ceiling or policy.NODE_CEILING_LINEAR):
        with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(nodes, mesher, "linear", ram, **kw)
    return str(ctx.exception)


def _unreachable(mesher="tet"):
    with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
        sizing.sizing_loop(lambda h: int(50_000 + 2_000 / h), 10_000, 1000.0, 3.0,
                           max_size=100.0, mesher=mesher)
    return str(ctx.exception)


def _thickness(mesher="tet"):
    with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
        sizing.thickness_stop(160_000.0, 20.0, 15.0, "linear", mesher)
    return str(ctx.exception)


def _ram_minimum():
    return _check(1, "tet", 1 * GIB)


def _mesh_node_ceiling():
    with tempfile.TemporaryDirectory() as tmp:
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
            sizing.size_tet_mesh(project, "r1", size=1.0, ram_bytes=8 * GIB, measure=_measure(),
                                 build=lambda h: 1)
    return str(ctx.exception)


def _solver_stop(reason):
    class Model:
        ccx_path = "ccx"

        def __init__(self, folder):
            self.folder = folder

        def write_ccx_input_file(self):
            run_layout.ensure_parent(run_layout.inp_file(self.folder, "job")).write_text(
                "*HEADING\n", encoding="utf-8")

    stopped = subprocess.CompletedProcess(args=[], returncode=-15, stdout="", stderr="")
    stopped.total_elapsed, stopped.stopped_reason, stopped.peak_rss_bytes = 301.0, reason, 5 * GIB
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with mock.patch.object(solve_runner, "check_solver_available", return_value="ccx"), \
             mock.patch.object(solve_runner, "_run_with_elapsed_indicator", return_value=stopped):
            with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
                solve_runner.solve(Model(folder), folder, "job", time_limit_s=300,
                                   memory_limit_bytes=4 * GIB)
    return str(ctx.exception)


def _mesh_stopped_refusal():
    with tempfile.TemporaryDirectory() as tmp:
        project, _ = _project(tmp)
        _stop_tet(project)
        with unittest.TestCase().assertRaises(policy.ResourceStop) as ctx:
            _run(project)
    assert ctx.exception.reason == "mesh_stopped"
    return str(ctx.exception)


def _no_accept_texts():
    return {
        "thickness_tet": _thickness("tet"), "thickness_hex": _thickness("hex"),
        "target_unreachable": _unreachable(), "ram_minimum": _ram_minimum(),
        "mesh_node_ceiling": _mesh_node_ceiling(),
        "mesh_memory_budget": _check(250_000, "tet", 8 * GIB, 10_000_000,
                                     step=policy.STEP_MESH, command="`fea mesh`"),
        "mesh_node_ceiling_policy": _check(500_000, "tet", 64 * GIB, 100_000,
                                           step=policy.STEP_MESH, command="`fea mesh`"),
        "time_limit": _solver_stop("time_limit"), "memory_exceeded": _solver_stop("memory"),
        "mesh_stopped": _mesh_stopped_refusal(),
    }


class Q1NoAcceptPath(unittest.TestCase):
    def test_footer_is_neutral_and_free_of_override_talk(self):
        for name, text in _no_accept_texts().items():
            with self.subTest(name):
                self.assertIn(NEUTRAL, text)
                for bad in FORBIDDEN:
                    self.assertNotIn(bad, text)
                self.assertNotIn("override", text.lower())

    def test_footer_starts_with_the_prefix_the_stored_record_cut_relies_on(self):
        for name, text in _no_accept_texts().items():
            with self.subTest(name):
                self.assertIn("\n  Exit code 3: ", text)


class Q2AcceptPathOnlyWhereReal(unittest.TestCase):
    def test_run_preflight_with_a_command_keeps_the_flag(self):
        from core import workspace
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(workspace, "projects_dir", return_value=Path(tmp)):
                for reason in ("node_ceiling", "memory_budget"):
                    text, _ = stop_text(reason, Path(tmp) / "P", "r1")
                    self.assertIn(f"{FLAG} {reason}", text)
                    self.assertIn("./fea run P r1", text)
                    self.assertIn(NEUTRAL, text)                  # one footer for every stop

    def test_no_flag_in_any_text_whose_command_does_not_accept_it(self):
        for name, text in _no_accept_texts().items():
            with self.subTest(name):
                self.assertNotIn(FLAG, text)


class Q3NoSettingPhrasesNameTheirCommand(unittest.TestCase):
    def test_ram_minimum_spans_every_command(self):
        text = _ram_minimum()
        self.assertIn("no setting or flag of any command lowers it", text)
        self.assertNotIn(FLAG, text)

    def test_run_branch_separates_the_limit_from_this_one_run(self):
        for reason in ("node_ceiling", "memory_budget"):
            text, _ = stop_text(reason)
            self.assertNotIn("no setting changes it", text)
            self.assertRegex(text, r"no setting of `fea run` changes the (ceiling|budget) itself, only "
                                   r"option \(c\) skips it for this one run")
            self.assertIn("`fea run`", text.split("no setting")[1].split(",")[0])
            self.assertIn("(c) solve anyway", text)            # (c) exists where (c) is named

    def test_solver_stops_name_fea_run(self):
        self.assertIn("no setting or flag of `fea run` raises it", _solver_stop("time_limit"))
        self.assertIn("no setting or flag of `fea run` changes it", _solver_stop("memory"))

    def test_mesh_sites_name_fea_mesh(self):
        self.assertIn("no setting or flag of `fea mesh` accepts the nearest achievable mesh",
                      _unreachable())
        self.assertIn("no setting or flag of `fea mesh` accepts a mesh that fails this check",
                      _thickness())
        self.assertIn("no setting or flag of `fea mesh` raises it", _mesh_node_ceiling())

    def test_mesh_stopped_names_fea_run_and_offers_no_flag(self):
        text = _mesh_stopped_refusal()
        self.assertIn("no setting or flag of `fea run` accepts this mesh", text)
        self.assertNotIn(FLAG, text)

    def test_no_text_denies_a_flag_for_a_command_and_offers_it_for_the_same_command(self):
        texts = list(_no_accept_texts().values()) + [stop_text("node_ceiling")[0],
                                                     stop_text("memory_budget")[0]]
        for text in texts:
            denies_run = bool(re.search(r"no setting or flag of `fea run`", text))
            self.assertFalse(denies_run and FLAG in text)


class Q4MeshHeadlinesClaimNothingAboutDisk(unittest.TestCase):
    def test_headlines_have_no_disk_or_fea_run_claim(self):
        for name, text in (("unreachable_tet", _unreachable("tet")),
                           ("unreachable_hex", _unreachable("hex")),
                           ("thickness_tet", _thickness("tet")),
                           ("thickness_hex", _thickness("hex"))):
            headline = text.split("\n  Measured")[0]
            with self.subTest(name):
                self.assertNotIn("on disk", headline)
                self.assertNotIn("`fea run`", headline)
                self.assertNotIn("LAST one built", headline)
                self.assertNotIn("No hex mesh was built", headline)
                self.assertNotIn("checks it as usual", headline)

    def test_thickness_headline_still_says_not_accepted(self):
        self.assertIn("The mesh is NOT accepted for solving.", _thickness())


class Q5Docstrings(unittest.TestCase):
    def test_no_asks_the_user_in_docstrings(self):
        for mod in (policy, sizing):
            self.assertNotIn("asks the user", mod.__doc__ or "")
            src = Path(mod.__file__).read_text(encoding="utf-8")
            self.assertNotIn("asks the user", src)
            self.assertNotIn("asks\nthe user", src)
            self.assertNotIn("is asked to make", src)


if __name__ == "__main__":
    unittest.main()
