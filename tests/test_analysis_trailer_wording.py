"""
N3 (L2 follow-up TEST_1): the fixed trailer comment after the VALIDATION preamble names what the
ANALYSIS block switches on. A strain-only block says strain output; a block with large deflection
keeps the original wording byte for byte; a run with no ANALYSIS block has no trailer at all.

Run with:
    python -m unittest tests.test_analysis_trailer_wording -v
"""

import unittest

from tagging import config_patch, setup_run

CONSTRAINTS = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}]

LD = "# ANALYSIS (above) switches on large deflection for this run. Absent,"
LD_BLOCK = (LD + "\n# it means the standard, geometrically linear analysis - see\n"
            "# solving/analysis_options.py.\n")
STRAIN = "# ANALYSIS (above) switches on the strain output for this run. Absent,"


def render(analysis=None):
    return setup_run.render_config("ss304", CONSTRAINTS, LOADS, "proj", "run_01", analysis=analysis)


class TrailerWordingTests(unittest.TestCase):
    def test_strain_only_file_does_not_claim_large_deflection(self):
        text = render({"strain": True})
        self.assertIn(STRAIN, text)
        self.assertNotIn("switches on large deflection", text)
        self.assertNotIn("geometrically linear", text)

    def test_large_deflection_file_keeps_the_original_trailer_bytes(self):
        for analysis in ({"nlgeom": True, "max_increments": 100},
                         {"nlgeom": True, "max_increments": 100, "strain": True}):
            text = render(analysis)
            self.assertIn(LD_BLOCK + "\n", text + "\n")
            self.assertNotIn("strain output for this run", text)

    def test_no_analysis_has_no_trailer(self):
        self.assertNotIn("ANALYSIS (above)", render(None))

    def test_patch_inserting_strain_only_writes_strain_trailer(self):
        result = config_patch.patch_analysis(render(None), {"strain": True})
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render({"strain": True}))

    def test_patch_inserting_large_deflection_matches_render(self):
        analysis = {"nlgeom": True, "max_increments": 100}
        result = config_patch.patch_analysis(render(None), analysis)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(analysis))

    def test_patch_strain_to_large_deflection_and_back_swaps_the_trailer_once(self):
        ld = {"nlgeom": True, "max_increments": 100}
        result = config_patch.patch_analysis(render({"strain": True}), ld)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(ld))
        back = config_patch.patch_analysis(result.new_text, {"strain": True})
        self.assertTrue(back.ok, back.reason)
        self.assertEqual(back.new_text, render({"strain": True}))
        self.assertEqual(back.new_text.count("ANALYSIS (above)"), 1)

    def test_removing_a_strain_only_block_removes_its_trailer(self):
        result = config_patch.patch_analysis(render({"strain": True}), None)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, render(None))


if __name__ == "__main__":
    unittest.main()
