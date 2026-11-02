"""
Golden-text tests for postprocessing.equilibrium.check_equilibrium on NON-gravity
input (L1.2 chunk C4). The expected texts in tests/fixtures/equilibrium_golden/
were captured from the function BEFORE the gravity change; every later edit must
leave them byte-identical. The fourth case pins a KNOWN DEFECT: with an
eccentric load plus a plain force, the moment check omits the plain force's moment.

Run with:
    python -m unittest tests.test_equilibrium_golden -v
"""

import unittest
from pathlib import Path

from postprocessing import equilibrium
from tests import equilibrium_cases as ec

FIXTURES = Path(__file__).parent / "fixtures" / "equilibrium_golden"


class GoldenTextTests(unittest.TestCase):
    def test_every_case_matches_its_captured_text(self):
        for name, args in ec.golden_cases().items():
            with self.subTest(case=name):
                expected = (FIXTURES / f"{name}.txt").read_text(encoding="utf-8")
                self.assertEqual(equilibrium.check_equilibrium(*args), expected)

    def test_known_defect_is_pinned(self):
        text = (FIXTURES / "eccentric_plus_force.txt").read_text(encoding="utf-8")
        self.assertIn("*** MOMENT DOES NOT BALANCE ***", text)


if __name__ == "__main__":
    unittest.main()
