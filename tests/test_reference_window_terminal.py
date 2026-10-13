"""The reference window of the setup chains (the tagged-geometry view opened in the background
beside the questions of "Edit this run's values" and of a run that replicates its tags) is opened
only at a terminal. Without one it is skipped and nothing about it is printed. At a terminal the
behaviour is unchanged. The terminal check is core.prompts.stdin_is_terminal, the one the /g command
and the Gmsh pick use.

Run with:
    python -m unittest tests.test_reference_window_terminal -v
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from core import prompts, run_layout
from tagging import setup_run
from tests import _project_builder as builder
from tests.test_edit_run_validation import BASE_CONFIG


class ReferenceWindowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = Path(self._tmp.name) / "proj"
        self.run_dir = run_layout.run_root(self.project, "r1")
        self.run_dir.mkdir(parents=True)
        builder.install_tags(self.run_dir)
        (self.project / "geometry").mkdir()
        (self.project / "geometry" / "p.step").write_text("x")
        run_layout.config_file(self.run_dir).write_text(BASE_CONFIG, encoding="utf-8")

    def edit(self, terminal):
        calls, out = [], io.StringIO()

        def viewer(**kwargs):
            calls.append(kwargs)
            return None

        def fake_input(prompt):
            return "2" if "Overwrite it?" in out.getvalue().rsplit("\n\n", 1)[-1] else ""

        with mock.patch("viewing.gmsh_viewer.view_geometry", viewer), \
                mock.patch.object(prompts, "stdin_is_terminal", lambda: terminal), \
                mock.patch.object(setup_run, "_input", fake_input), redirect_stdout(out):
            setup_run.setup_run(self.project, "r1", edit=True)
        return calls, out.getvalue()

    def test_at_a_terminal_the_window_is_opened_as_before(self):
        calls, _ = self.edit(terminal=True)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["show_tags"])
        self.assertTrue(calls[0]["background"])

    def test_without_a_terminal_it_is_skipped_and_the_edit_carries_on(self):
        calls, text = self.edit(terminal=False)
        self.assertEqual(calls, [])
        self.assertNotIn("Continuing with text only", text)
        self.assertNotIn("geometry view", text)

    def test_the_edit_gives_the_same_file_with_and_without_the_window(self):
        self.edit(terminal=True)
        with_window = run_layout.config_file(self.run_dir).read_bytes()
        self.edit(terminal=False)
        self.assertEqual(run_layout.config_file(self.run_dir).read_bytes(), with_window)


if __name__ == "__main__":
    unittest.main()
