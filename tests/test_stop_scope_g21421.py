"""
G2.14.2.a: each offer_override=False stop names the command it applies to (or makes no claim).
Callers: tools/convergence.py (`fea converge`), meshing/mesh_sizing.py tet after build and hex
predicted (`fea mesh`). Default caller: no command, no "no setting or flag" claim.
Run with: python -m unittest tests.test_stop_scope_g21421 -v
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy
from tools import convergence, mesh_menu
from tests import _project_builder as beam
from tests.test_exit_three import mesh_cli_code
from tests.test_stop_wording import GIB, LOADS, stop_text

CONV = "no setting or flag of `fea converge` "
MESH = "no setting or flag of `fea mesh` "


class CheckNodesScopeTests(unittest.TestCase):
    def _stop(self, reason, mesher, **kw):
        nodes, ram, ceil = (500_000, 64 * GIB, 100_000) if reason == "node_ceiling" \
            else (250_000, 8 * GIB, 10_000_000)
        with mock.patch.object(policy, "NODE_CEILING_LINEAR", ceil):
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(nodes, mesher, "linear", ram, **kw)
        self.assertEqual(ctx.exception.reason, reason)
        return str(ctx.exception)

    def test_named_command_is_in_both_texts_tet_and_hex(self):
        for mesher in ("tet", "hex"):
            for cmd, short in (("`fea converge`", CONV), ("`fea mesh`", MESH)):
                t = self._stop("node_ceiling", mesher, command=cmd)
                self.assertIn(f"(provisional); {short}raises it", t)
                t = self._stop("memory_budget", mesher, command=cmd)
                self.assertIn(f"fixed in the pipeline; {short}changes it)", t)
                other = MESH if short == CONV else CONV
                self.assertNotIn(other, t)
                self.assertNotIn("solve anyway", t)

    def test_default_makes_no_command_claim(self):
        for reason in ("node_ceiling", "memory_budget"):
            for mesher in ("tet", "hex"):
                t = self._stop(reason, mesher)
                self.assertNotIn("no setting", t)
                self.assertNotIn("flag", t)
                self.assertNotIn("`fea", t)
        self.assertIn("the budget fraction is fixed in the pipeline)", self._stop("memory_budget", "tet"))

    def test_run_path_texts_unchanged(self):
        # fea run (offer_override=True) is byte-identical to 1995a74; a command argument is ignored.
        for reason in ("node_ceiling", "memory_budget"):
            text, _ = stop_text(reason)
            if reason == "node_ceiling":
                self.assertIn("the node ceiling is fixed in the pipeline (provisional); no setting of `fea run` changes the ceiling itself, only option (c) skips it for this one run", text)
            else:
                self.assertIn("(the budget fraction is fixed in the pipeline; no setting of `fea run` changes the budget itself, only option (c) skips it for this one run)", text)
            self.assertNotIn("no setting or flag", text)


class CallerScopeTests(unittest.TestCase):
    def _project(self, tmp):
        project = beam.make_project(Path(tmp))
        beam.write_run(project, "r1")
        return project

    def test_convergence_caller_names_fea_converge(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp))
            beam.write_run(project, "r1", loads=LOADS)
            mesh_menu.build_run_mesh(project, "r1", "tet", 10.0)
            with mock.patch.object(policy, "NODE_CEILING_LINEAR", 10), \
                 contextlib.redirect_stdout(io.StringIO()):
                outcome = convergence.run_convergence_study(project, "r1", [5.0, 4.0])
        self.assertTrue(outcome["failed"])
        for entry in outcome["failed"]:
            self.assertIn(CONV + "raises it", entry["reason"])
            self.assertNotIn(MESH, entry["reason"])

    def test_mesh_tet_after_build_names_fea_mesh(self):                 # mesh_sizing.py:466
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB), \
                 mock.patch.object(policy, "KIB_PER_NODE_TET", 1_000_000):
                code, err = mesh_cli_code([str(project), "r1", "--size", "10"])
            self.assertEqual(code, 3, err)
            self.assertIn("MEMORY BUDGET", err)
            self.assertIn(MESH + "changes it)", err)
            self.assertNotIn(CONV, err)

    def test_mesh_hex_predicted_names_fea_mesh(self):                   # mesh_sizing.py:569
        with tempfile.TemporaryDirectory() as tmp:
            project = self._project(tmp)
            with mock.patch.object(policy, "installed_ram_bytes", return_value=8 * GIB), \
                 mock.patch.object(policy, "KIB_PER_NODE_HEX", 100_000_000):
                code, err = mesh_cli_code([str(project), "r1", "--hex", "--size", "10"])
            self.assertEqual(code, 3, err)
            self.assertIn("MEMORY BUDGET", err)
            self.assertIn(MESH + "changes it)", err)
            self.assertNotIn(CONV, err)

    def test_the_two_parsers_really_have_no_accepting_flag(self):
        # READ premise behind the texts: neither parser has an override flag, and convergence
        # --force only bypasses the size warning (convergence.py:800), not the guard (:821).
        root = Path(policy.__file__).parent.parent
        for rel in ("tools/mesh_cli.py", "tools/convergence.py"):
            self.assertNotIn("accept-resource-risk", (root / rel).read_text(encoding="utf-8"), rel)


if __name__ == "__main__":
    unittest.main()
