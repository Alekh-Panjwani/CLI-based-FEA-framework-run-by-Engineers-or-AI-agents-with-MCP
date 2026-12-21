"""Pins the new-run flow after the Gmsh tag pick (owner's decision, 2026-10-09).

In "Set up a new run" with new tags, the Gmsh window of the pick is the only window: when it is
closed, the table "TAGGED IN THIS SESSION" and "Enter to save all" follow, then the per-tag
questions ("What is FIXED_END for?"). No review window opens in between - the user has just
closed the tagging window. So the number of Gmsh launches of the flow equals the number of Gmsh
picks.

The real tag session runs against a real STEP file and a real fingerprint; only the launches
(the pick and any viewer) are replaced by recorders.

Run with:
    python -m unittest tests.test_new_run_pick_launches -v
"""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from core import run_layout
from tagging import interactive, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.fixtures import specs
from tests.test_setup_step_back import STRAIGHT

# name; (no earlier run, so no tags question) the review of the pick: Enter saves all; then the
# questions of STRAIGHT from "What is FIXED_END for?" on.
ANSWERS = ["my_run", ""] + STRAIGHT[2:]


class NewRunPickLaunchTests(unittest.TestCase):
    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises the launch path
        # (Gmsh itself is stubbed), which FEA_NO_GUI now skips (G2.36.2.a).
        import os
        from unittest import mock as _mock
        _patch = _mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def flow(self, answers=ANSWERS):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.make_project(Path(tmp.name), "proj")        # a part, no run yet
        tags = specs.CASES["beam"]["tags"]
        groups = {name: (2, [tag["entity"]]) for name, tag in tags.items()}
        self.picks, self.viewers, self.background = [], [], []
        with ExitStack() as stack:
            stack.enter_context(mock.patch("viewing.native_gmsh.find_native_gmsh",
                                           lambda: "gmsh"))
            stack.enter_context(mock.patch.object(interactive, "_stdin_is_terminal",
                                                  lambda: True))
            stack.enter_context(mock.patch("viewing.native_gmsh.launch",
                                           lambda *a: self.picks.append(a)))
            stack.enter_context(mock.patch("viewing.native_gmsh.launch_background",
                                           lambda *a: self.background.append(a)))
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_geometry",
                                           lambda **k: self.viewers.append(k)))
            stack.enter_context(mock.patch.object(interactive, "_write_tagging_geo",
                                                  lambda *a, **k: None))
            stack.enter_context(mock.patch.object(interactive, "_existing_group_lines",
                                                  lambda *a: []))
            stack.enter_context(mock.patch.object(interactive, "parse_physical_groups",
                                                  lambda path: groups))
            scripted, out = stack.enter_context(typed(*answers))
            path = setup_run.setup_run(project)
        self.assertEqual(scripted.remaining, [])
        return path, out.getvalue()

    def test_the_launches_of_the_flow_are_the_picks_and_nothing_else(self):
        path, _ = self.flow()
        self.assertTrue(path.is_file())
        self.assertEqual(len(self.picks), 1, "one Gmsh pick, one launch")
        self.assertEqual(self.viewers, [], "no review or reference window after the pick")
        self.assertEqual(self.background, [], "no background window after the pick")

    def test_the_review_is_text_only_and_comes_before_the_per_tag_questions(self):
        _, text = self.flow()
        review = text.index("TAGGED IN THIS SESSION")
        questions = text.index("What is FIXED_END for?")
        self.assertLess(review, questions)
        self.assertNotIn("Opened alongside this session", text)
        self.assertEqual(text.count("TAGGED IN THIS SESSION"), 1)

    def test_a_flow_that_picks_twice_launches_twice(self):
        # dropping everything in the review is refused (nothing to save); a second pick is a second
        # launch of the same kind: the count follows the picks, it is not a constant.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.make_project(Path(tmp.name), "proj")
        picks = []
        run_dir = run_layout.run_root(project, "r1")
        run_dir.mkdir(parents=True)
        groups = {"FIXED_END": (2, [1])}
        with ExitStack() as stack:
            stack.enter_context(mock.patch("viewing.native_gmsh.find_native_gmsh",
                                           lambda: "gmsh"))
            stack.enter_context(mock.patch.object(interactive, "_stdin_is_terminal",
                                                  lambda: True))
            stack.enter_context(mock.patch("viewing.native_gmsh.launch",
                                           lambda *a: picks.append(a)))
            stack.enter_context(mock.patch.object(interactive, "_write_tagging_geo",
                                                  lambda *a, **k: None))
            stack.enter_context(mock.patch.object(interactive, "_existing_group_lines",
                                                  lambda *a: []))
            stack.enter_context(mock.patch.object(interactive, "parse_physical_groups",
                                                  lambda path: groups))
            stack.enter_context(typed("", ""))
            interactive.tag_interactively(project, run_dir)
            interactive.tag_interactively(project, run_dir)
        self.assertEqual(len(picks), 2)


if __name__ == "__main__":
    unittest.main()
