"""
The tag review prompt (tagging/interactive.py): saving needs the explicit
answer (Enter); an interrupt, end of input, /b or /q discards what was
captured and writes nothing.

Run with:
    python -m unittest tests.test_tag_review -v
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from core import prompts, run_layout
from tagging import interactive
from tests._scripted import typed

ENTRIES = {"A": {"dim": 2}, "B": {"dim": 2}}


class ReviewPromptTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(interactive, "_describe", lambda n, e: n)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_enter_saves_everything(self):
        with typed(""):
            self.assertEqual(set(interactive.review(ENTRIES)), {"A", "B"})

    def test_dropping_one_then_enter_saves_the_rest(self):
        with typed("1", ""):
            self.assertEqual(set(interactive.review(ENTRIES)), {"B"})

    def test_commands_discard_instead_of_saving(self):
        for command in ("/b", "/q", "/BACK", "/quit"):
            with typed(command), self.assertRaises(prompts.ChainCancelled):
                interactive.review(ENTRIES)

    def test_plain_words_are_not_commands_here(self):
        with typed("q", "b", ""):
            self.assertEqual(set(interactive.review(ENTRIES)), {"A", "B"})

    def test_end_of_input_discards(self):
        with typed(), self.assertRaises(prompts.ChainCancelled):
            interactive.review(ENTRIES)

    def test_keyboard_interrupt_discards(self):
        with mock.patch("builtins.input", side_effect=KeyboardInterrupt), \
                mock.patch("sys.stdout"):
            with self.assertRaises(prompts.ChainCancelled):
                interactive.review(ENTRIES)


class TagSessionWritesNothingWhenDiscardedTests(unittest.TestCase):
    """The whole click-to-tag session, with Gmsh and the geometry replaced:
    the manifest is saved only after the explicit answer."""

    def setUp(self):
        super().setUp()
        # tests/__init__.py sets FEA_NO_GUI=1 suite-wide; this class exercises the launch path
        # (Gmsh itself is stubbed), which FEA_NO_GUI now skips (G2.36.2.a).
        import os
        from unittest import mock as _mock
        _patch = _mock.patch.dict(os.environ, {"FEA_NO_GUI": ""})
        _patch.start()
        self.addCleanup(_patch.stop)

    def session(self, *answers):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name) / "proj"
        (project / "geometry").mkdir(parents=True)
        run_dir = run_layout.run_root(project, "r1")
        run_layout.setup_dir(run_dir).mkdir(parents=True)
        (project / "geometry" / "p.step").write_text("x")
        fake_model = SimpleNamespace(model=SimpleNamespace(getEntities=lambda dim: [(2, 1)]))
        saved = self.saved = []
        with mock.patch("viewing.native_gmsh.find_native_gmsh", lambda: "gmsh"), \
                mock.patch.object(interactive, "_stdin_is_terminal", lambda: True), \
                mock.patch("viewing.native_gmsh.launch", lambda *a: None), \
                mock.patch.object(interactive, "_write_tagging_geo", lambda *a, **k: None), \
                mock.patch.object(interactive, "_existing_group_lines", lambda *a: []), \
                mock.patch.object(interactive, "parse_physical_groups",
                                  lambda p: {"A": (2, [1])}), \
                mock.patch.object(interactive, "_describe", lambda n, e: n), \
                mock.patch("meshing.gmsh_import.import_step", lambda p: fake_model), \
                mock.patch("meshing.gmsh_import.finalize_gmsh", lambda: None), \
                mock.patch("tagging.fingerprint.compute_fingerprint", lambda *a: {"m": 1}), \
                mock.patch("tagging.fingerprint.make_entry", lambda dim, members: {"dim": dim}), \
                mock.patch("tagging.fingerprint.save_manifest",
                           lambda *a, **k: saved.append(a)), \
                typed(*answers):
            interactive.tag_interactively(project, run_dir)
        return saved

    def test_enter_saves_the_manifest(self):
        self.assertEqual(len(self.session("")), 1)

    def test_commands_and_end_of_input_save_nothing(self):
        for answers in (("/b",), ("/q",), ()):
            with self.assertRaises(prompts.ChainCancelled):
                self.session(*answers)
            self.assertEqual(self.saved, [], answers)


if __name__ == "__main__":
    unittest.main()
