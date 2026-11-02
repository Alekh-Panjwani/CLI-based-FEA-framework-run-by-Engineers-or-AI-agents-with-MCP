"""
Report moment section intro (L1.2 Session B, B2b; BN-9, approved one-liner N-3).

The static sentence "At least one load has an off-centroid pilot node ..." must not be shown
for a gravity-present moment text; the text's own explanation is shown instead. A non-gravity
moment text parses and reads exactly as before. Golden strings below are written by hand from
the sentences in postprocessing/equilibrium.py.

Run with:
    python -m unittest tests.test_report_moment_intro -v
"""

import unittest

from viewing import report_writer
from tests import equilibrium_cases as ec
from tests.test_equilibrium_gravity import D_AXIAL, HANG, run

NON_GRAVITY_MOMENT = """EQUILIBRIUM

  MOMENT section follows.

At least one load has an off-centroid pilot node, which introduces
a moment as well as a force. Checked the same way as force above,
about the global origin.

Applied moment (about origin)  (           0,            0,          -80) N*mm
Reaction moment                (           0,            0,           80) N*mm
Moment residual                (           0,            0,            0) N*mm

  MOMENT BALANCED - residual is 0.00% of the applied moment.
"""


class MomentIntroTests(unittest.TestCase):
    def test_gravity_only_does_not_get_the_off_centroid_sentence(self):
        moment = report_writer._parse_equilibrium_moment(run(D_AXIAL, HANG))
        detail = moment["narrative"]["detail"]
        self.assertNotIn("off-centroid", detail)
        self.assertIn("Gravity is present, so the moment is checked too", detail)
        self.assertIn("body centroid", detail)
        self.assertNotEqual(detail, report_writer._MOMENT_INTRO)
        self.assertTrue(moment["narrative"]["headline"].startswith("MOMENT BALANCED"))

    def test_gravity_plus_eccentric_force_says_gravity_is_included(self):
        force = ec.force_load((0.0, 0.0, -30.0), pilot_position=(2.0, 0.7, 0.5), offset=(0.0, 0.2, 0.0))
        text = run(D_AXIAL, HANG, loads=[force])
        self.assertIn("off-centroid pilot node", text)       # an eccentric load really is present
        moment = report_writer._parse_equilibrium_moment(text)
        detail = moment["narrative"]["detail"]
        self.assertIn("Gravity is present", detail)
        self.assertIn("weight at the body centroid", detail)
        self.assertNotEqual(detail, report_writer._MOMENT_INTRO)

    def test_non_gravity_text_is_unchanged(self):
        moment = report_writer._parse_equilibrium_moment(NON_GRAVITY_MOMENT)
        self.assertEqual(moment["narrative"]["detail"], report_writer._MOMENT_INTRO)
        self.assertEqual(moment["narrative"]["headline"],
                         "MOMENT BALANCED - residual is 0.00% of the applied moment.")
        self.assertEqual(moment["data"]["applied_moment_Nmm"], [0.0, 0.0, -80.0])
        self.assertIs(moment["data"]["passed"], True)

    def test_the_static_intro_still_says_off_centroid(self):
        self.assertIn("off-centroid pilot node", report_writer._MOMENT_INTRO)


if __name__ == "__main__":
    unittest.main()
