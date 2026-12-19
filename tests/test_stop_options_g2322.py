"""G2.32.2.a: `fea run` node_ceiling / memory_budget show exactly two options ((a) coarser mesh
or smaller model, (b) solve anyway with the exact --accept-resource-risk command); every stop
ends in the one short footer "Exit code 3: <verdict> The choice is the user's."; all other stop
options are unchanged. Hex and tet are both mesher arguments of the same text (unit level)."""
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy
from tests.test_stop_residue_g2262 import (GIB, _check, _mesh_node_ceiling, _mesh_stopped_refusal,
                                           _no_accept_texts, _ram_minimum, _solver_stop,
                                           _thickness, _unreachable)
from tests.test_stop_wording import stop_text

FLAG = "--accept-resource-risk"
FOOTER_PHRASES = ("Report this stop", "Do not retry", "choosing an option", "STOP AND ASK")
RUN_OPTION_FORBIDDEN = ("no setting of", "fixed in the pipeline", "more RAM")
OPTION_LINE = re.compile(r"^\s+\([a-z]\) ", re.M)


def _all_kinds():
    """name -> (text, expected flag kind or None). Every stop_message caller kind."""
    from core import workspace
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(workspace, "projects_dir", return_value=Path(tmp)):
            for mesher in ("tet", "hex"):
                for reason in ("node_ceiling", "memory_budget"):
                    out[f"run_{reason}_{mesher}"] = (
                        stop_text(reason, Path(tmp) / "P", "r1", mesher=mesher)[0], reason)
    out["mesh_node_ceiling"] = (_mesh_node_ceiling(), None)
    out["mesh_memory_budget"] = (_check(250_000, "tet", 8 * GIB, 10_000_000,
                                        step=policy.STEP_MESH, command="`fea mesh`"), None)
    out["predicted_size"] = (_check(500_000, "tet", 64 * GIB, 100_000,
                                    step=policy.STEP_MESH, command="`fea mesh`"), None)
    out["ram_minimum"] = (_ram_minimum(), None)
    out["time_limit"] = (_solver_stop("time_limit"), None)
    out["memory_exceeded"] = (_solver_stop("memory"), None)
    out["mesh_stopped"] = (_mesh_stopped_refusal(), None)
    out["thickness_tet"] = (_thickness("tet"), None)
    out["thickness_hex"] = (_thickness("hex"), None)
    out["target_unreachable"] = (_unreachable(), None)
    return out


class P9SweepOverEveryStopKind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kinds = _all_kinds()

    def test_footer_everywhere_and_flag_only_on_the_two_run_kinds(self):
        for name, (text, kind) in self.kinds.items():
            with self.subTest(name):
                self.assertRegex(text, r"\n  Exit code 3: (NOT SOLVED\.|mesh NOT accepted\.) "
                                       r"The choice is the user's\.$")
                for bad in FOOTER_PHRASES:
                    self.assertNotIn(bad, text)
                if kind is None:
                    self.assertNotIn(FLAG, text)
                else:
                    self.assertIn(f"{FLAG} {kind}", text)
                    self.assertEqual(text.count(FLAG), 1)

    def test_run_kinds_have_exactly_two_options_and_the_right_text(self):
        for name, (text, kind) in self.kinds.items():
            if kind is None:
                continue
            with self.subTest(name):
                options = OPTION_LINE.findall(text)
                self.assertEqual(len(options), 2, text)
                lines = [ln for ln in text.splitlines() if OPTION_LINE.match(ln)]
                self.assertIn("coarser mesh or a smaller model", lines[0])
                self.assertIn("solve anyway", lines[1])
                self.assertIn("the override is recorded", lines[1])
                self.assertIn("./fea run P r1 " + f"{FLAG} {kind}", lines[1])
                for bad in RUN_OPTION_FORBIDDEN:
                    self.assertNotIn(bad, text)
                for needed in ("Measured", "Limit", "Exit code 3", "NOT SOLVED", "(provisional)"
                               if kind == "node_ceiling" else "solver budget"):
                    self.assertIn(needed, text)

    def test_other_stops_keep_their_non_flag_options(self):
        # S3: stops without an override path are unchanged apart from the footer.
        self.assertIn("no setting or flag of any command lowers it", self.kinds["ram_minimum"][0])
        self.assertIn("no setting or flag of `fea run` raises it", self.kinds["time_limit"][0])
        self.assertIn("no setting or flag of `fea run` changes it", self.kinds["memory_exceeded"][0])
        self.assertIn("fixed in the pipeline", self.kinds["mesh_node_ceiling"][0])

    def test_run_path_without_a_command_still_two_options_and_no_placeholder(self):
        text, _ = stop_text("node_ceiling")      # project_dir None: no command can be built
        self.assertEqual(len(OPTION_LINE.findall(text)), 2)
        self.assertNotIn(FLAG, text)
        self.assertNotIn("None", text)
        self.assertIn("the override is recorded", text)


class P4MeshStoppedText(unittest.TestCase):
    """The stored mesh stop text keeps its (a) line and cut, so run.py's re-parse still works."""

    def test_stored_cut_and_reparse_on_new_text(self):
        import run as run_module
        text = _mesh_node_ceiling()
        stored = text.split("\n  Exit code 3")[0]
        self.assertNotIn("Exit code 3", stored)
        self.assertIn("\n    (a) ", stored)
        measured, limit, option_a = run_module.mesh_stop_remedy(
            "P", "r1", {"reason": "node_ceiling", "message": stored})
        self.assertIn("nodes", measured)
        self.assertIn("ceiling", limit)
        self.assertIn("the node ceiling is fixed in the pipeline", option_a)
        self.assertNotIn("run `fea mesh", option_a)   # parsed, not the unreadable-record fallback

    def test_mesh_stopped_equals_old_text_except_footer(self):
        golden = (Path(__file__).parent / "data" / "g2322_mesh_stopped_6523804.txt").read_text(
            encoding="utf-8")
        new = _mesh_stopped_refusal()
        old_body, old_footer = golden.split("\n  Exit code 3")
        new_body, new_footer = new.split("\n  Exit code 3")
        self.assertEqual(new_body, old_body)
        self.assertIn("Report this stop", old_footer)   # the golden really is the old text
        self.assertEqual(new_footer, ": NOT SOLVED. The choice is the user's.")


if __name__ == "__main__":
    unittest.main()
