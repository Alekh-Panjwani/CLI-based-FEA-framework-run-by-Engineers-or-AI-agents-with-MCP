"""/g at every prompt of the setup chains: the review prompt of a Gmsh tag pick, the mesh questions
and Copy a run (the guided setup and "Edit this run's values" are covered by test_geometry_command).

Typed at one of these prompts, /g opens the part in the geometry viewer, waits until its window is
closed and asks the SAME prompt again; what the chain writes is unchanged. The viewer is a recorder:
no window is opened.

Run with:
    python -m unittest tests.test_geometry_command_everywhere -v
"""

import hashlib
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import cli
from core import prompts, run_layout
from meshing import mesh_run_state
from tagging import fingerprint, interactive
from tests import _project_builder as builder
from tests import test_mesh_auto_view as auto
from tests._scripted import typed

GEOMETRY_HINT = "/b back      /q quit      /g geometry"


class Viewer:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


class ReviewPromptTests(unittest.TestCase):
    def entries(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = builder.make_project(Path(tmp.name), "proj", previous_run="prev")
        manifest = run_layout.manifest_file(run_layout.run_root(project, "prev"))
        return fingerprint.load_manifest(manifest)["tags"]

    def review(self, answers, opener=None):
        entries = self.entries()
        with mock.patch.object(prompts, "stdin_is_terminal", lambda: True), typed(*answers) as (scripted, out):
            if opener is None:
                result = interactive.review(entries)
            else:
                with prompts.geometry_offered(opener):
                    result = interactive.review(entries)
        return entries, result, out.getvalue(), scripted

    def test_the_review_prompt_offers_g_inside_a_setup_chain(self):
        opened = []
        entries, result, text, scripted = self.review(["/g", ""], opener=lambda: opened.append(1))
        self.assertEqual(opened, [1])
        self.assertEqual(result, entries)                       # /g saved and dropped nothing
        self.assertEqual(scripted.prompts[0], scripted.prompts[1])   # the same prompt again
        self.assertIn(GEOMETRY_HINT, text)

    def test_outside_a_chain_the_review_prompt_is_unchanged(self):
        _, _, text, _ = self.review([""])
        self.assertNotIn("/g geometry", text)


class MeshQuestionTests(auto._Menu):
    # run screen: 2 Mesh (Create/Edit); mesh screen: 1 Build the mesh; mesher type Enter = tet;
    # element size 10; "/b" leaves the run screen again.
    BASE = ("2", "1", "", "10", "/b")

    def geometry_drive(self, *answers):
        viewer = Viewer()
        out = self.drive(*answers, extra=[mock.patch("viewing.gmsh_viewer.view_geometry", viewer)])
        return out, viewer

    def test_the_mesher_type_and_the_element_size_offer_g(self):
        (base_text, _, _), _ = self.geometry_drive(*self.BASE)
        for position in (2, 3):
            with self.subTest(position=position):
                answers = list(self.BASE)
                answers.insert(position, "/g")
                (text, _, scripted), viewer = self.geometry_drive(*answers)
                self.assertEqual(len(viewer.calls), 1)
                self.assertEqual(scripted.prompts[position], scripted.prompts[position + 1])
                self.assertEqual(self.built[-1], self.built[0])          # the same mesh was asked for
                self.assertEqual(text.count(GEOMETRY_HINT), base_text.count(GEOMETRY_HINT) + 1)

    def test_the_mesh_screen_menu_itself_does_not_offer_g(self):
        (text, _, _), _ = self.geometry_drive(*self.BASE)
        screen = text[text.index("Build the mesh"):text.index("Mesher type")]
        self.assertNotIn("/g geometry", screen)


class CopyRunTests(unittest.TestCase):
    # name, (mesh question: skipped, the source has no mesh), the edit menu (Enter = Done), create,
    # then the mesh screen the copy opens: "/b".
    BASE = ["", "", "", "/b"]

    def drive(self, answers):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        project = builder.make_project(root, "proj", previous_run="prev")
        viewer = Viewer()
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", root))
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_geometry", viewer))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: True))
            scripted, out = stack.enter_context(typed(*answers))
            cli.copy_run_menu("proj")
        written = run_layout.config_file(run_layout.run_root(project, "prev_2"))
        self.last_config = written
        digest = hashlib.sha256(written.read_bytes()).hexdigest() if written.is_file() else None
        self.last_text = written.read_text(encoding="utf-8") if written.is_file() else ""
        return digest, out.getvalue(), viewer, scripted

    def test_every_prompt_of_copy_a_run_offers_g(self):
        base, base_text, _, _ = self.drive(self.BASE)
        self.assertIsNotNone(base)
        for position in range(len(self.BASE) - 1):             # name, edit menu, create
            with self.subTest(position=position):
                answers = list(self.BASE)
                answers.insert(position, "/g")
                digest, text, viewer, scripted = self.drive(answers)
                self.assertEqual(len(viewer.calls), 1)
                self.assertEqual(scripted.prompts[position], scripted.prompts[position + 1])
                self.assertEqual(digest, base)                 # /g changed nothing that was written

    def test_the_edit_menu_questions_offer_g_too(self):
        # "Change a force", then its value prompt, with /g before the value; Done; create.
        answers = ["", "1", "/g", "-50", "", "", "/b"]
        # edit menu: 1 force (a single target skips the target picker), new value, then Done, create.
        digest, text, viewer, scripted = self.drive(answers)
        self.assertEqual(len(viewer.calls), 1)
        self.assertEqual(scripted.remaining, [])
        self.assertIn("-50", self.last_text)

    def test_the_command_is_switched_off_again_when_the_chain_ends(self):
        self.drive(self.BASE)
        self.assertIsNone(prompts._active_geometry)
        with self.assertRaises(prompts.BackAtStart):       # "/b" at the first question; the project
            self.drive(["/b"])                             # screen's guard turns it into "Cancelled."
        self.assertIsNone(prompts._active_geometry)

    def test_the_hint_of_every_copy_prompt_offers_g(self):
        _, text, _, _ = self.drive(self.BASE)
        copy_part = text[:text.index("Created 'prev_2'")]
        hints = {line.strip() for line in copy_part.splitlines() if line.strip().startswith("/b back")}
        self.assertEqual(hints, {GEOMETRY_HINT})


if __name__ == "__main__":
    unittest.main()
