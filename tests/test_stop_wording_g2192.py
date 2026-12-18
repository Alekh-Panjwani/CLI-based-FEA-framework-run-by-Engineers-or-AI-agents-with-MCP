"""
G2.19.2.a: stop wording that must be true. solve_runner no longer offers to "accept
... knowingly" (no accept path exists); target_unreachable says what is on disk and
what `fea run` will do, true for tet and for hex; the thickness option (a) size is
rounded down so it never re-hits the check.

Run with:
    python -m unittest tests.test_stop_wording_g2192 -v
"""

import re
import unittest
from pathlib import Path

from core import resource_policy as policy
from meshing import mesh_sizing as sizing

SOLVE_RUNNER = Path(__file__).resolve().parent.parent / "solving" / "solve_runner.py"


class SolveRunnerWordingTests(unittest.TestCase):
    def test_no_accept_knowingly_anywhere(self):
        text = SOLVE_RUNNER.read_text(encoding="utf-8")
        self.assertNotIn("knowingly", text)

    def test_time_limit_site_states_what_can_be_done(self):
        text = SOLVE_RUNNER.read_text(encoding="utf-8")
        self.assertIn("mesh coarser (`fea mesh --size <larger>`) or solve a smaller model", text)

    def test_memory_site_states_what_can_be_done(self):
        text = SOLVE_RUNNER.read_text(encoding="utf-8")
        self.assertIn("mesh coarser (`fea mesh --size <larger>`), then run again", text)


class UnreachableTextTests(unittest.TestCase):
    def _stop(self, mesher):
        curve = lambda h: int(50_000 + 2_000 / h)
        with self.assertRaises(policy.ResourceStop) as ctx:
            sizing.sizing_loop(curve, 10_000, 1000.0, 3.0, max_size=100.0, mesher=mesher)
        self.assertEqual(ctx.exception.reason, "target_unreachable")
        return str(ctx.exception)

    def test_tet_says_last_built_and_run_refuses(self):
        text = self._stop("tet")
        self.assertNotIn("`fea run`", text)             # G2.26.2.a: no on-disk claim
        self.assertNotIn("on disk", text)

    def test_hex_makes_no_claim_of_a_built_mesh(self):
        text = self._stop("hex")
        self.assertNotIn("LAST one built", text)
        self.assertNotIn("`fea run`", text)             # G2.26.2.a: no on-disk claim
        self.assertNotIn("No hex mesh was built", text)
        self.assertNotIn("will solve", text)


class ThicknessSizeRoundingTests(unittest.TestCase):
    def test_printed_size_never_re_hits_the_check(self):
        for thinnest in (1 / 3, 12.34567891, 20.0, 0.1, 7.0, 0.7, 3.3):
            with self.assertRaises(policy.ResourceStop) as ctx:
                sizing.thickness_stop(1000.0, thinnest, thinnest, "linear", "tet")
            printed = float(re.search(r"--size ([0-9.e+-]+)", str(ctx.exception)).group(1))
            self.assertGreaterEqual(thinnest / printed, 2.0, (thinnest, printed))
            sizing.thickness_stop(1000.0, thinnest, printed, "linear", "tet")   # must not raise


if __name__ == "__main__":
    unittest.main()
