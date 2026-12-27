"""The /g command: open the geometry in the middle of the run setup chains.

Typed at a prompt of "Set up a new run" or "Edit this run's values", /g opens the part in the
geometry viewer (the same function as the project screen's "View geometry, with face numbers
labelled"), waits until the window is closed and asks the SAME question again. It is neither an
answer nor a step: what the chain writes is byte for byte what it writes without /g. It is
offered only where it works (the hint line says so); it is off on every other prompt. Without a
terminal it refuses with one line; a viewer that cannot be opened costs one line and the question
is asked again.

The chains are driven for real against a temporary project; the viewer function is replaced by a
recorder, so no window is ever opened.

Run with:
    python -m unittest tests.test_geometry_command -v
"""

import hashlib
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import cli
from core import prompts
from core.logging_setup import PipelineError
from tagging import setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_setup_step_back import STEPPED, STRAIGHT

GEOMETRY_HINT = "/b back      /q quit      /g geometry"
UNCHANGED_HINT = "/b back      /q quit"

# "Edit this run's values", every question kept, then "Overwrite it?" yes, "Write it?" yes.
# The order: FIXED_END role, LOAD_FACE role, force axis, force (a typed number), through,
# gravity (yes/no), material, symmetry, large deflection, strain (D2), overwrite, write.
EDIT = [""] * 10 + ["2", ""]
EDIT_FORCE, EDIT_SYMMETRY = 3, 7
# "Set up a new run": name, analysis type, where the tags come from, then as in tests.test_setup_step_back.
NEW_NAME, NEW_FORCE, NEW_SYMMETRY = 0, 6, 12


def with_g(answers, *before):
    """The answers with "/g" typed in front of each listed position (repeat a position to type
    it twice in a row)."""
    result = []
    for index, answer in enumerate(answers):
        result += ["/g"] * before.count(index)
        result.append(answer)
    return result


class Viewer:
    """Stands in for viewing.gmsh_viewer.view_geometry. The guided setup also opens its own tagged
    reference view (show_tags=True, in the background); a /g call is the plain one."""

    def __init__(self, fail=None):
        self.calls = []
        self.fail = fail

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail is not None and not kwargs.get("show_tags"):
            raise self.fail
        return None

    @property
    def geometry_calls(self):
        return [c for c in self.calls if not c.get("show_tags") and not c.get("background")]


class _Chains(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.count = 0

    def drive(self, answers, *, edit=False, terminal=True, viewer=None):
        """Run one chain in a fresh project that holds a tagged run "prev" and a STEP file.
        Returns (sha256 of the written run_config.py, the printed text, the viewer recorder,
        the scripted input)."""
        self.count += 1
        project = builder.make_project(self.root / f"case{self.count}", "proj",
                                       previous_run="prev")
        viewer = viewer if viewer is not None else Viewer()
        with ExitStack() as stack:
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_geometry", viewer))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal",
                                                  lambda: terminal))
            scripted, out = stack.enter_context(typed(*answers))
            path = setup_run.setup_run(project, "prev" if edit else None, edit=edit)
        self.assertEqual(scripted.remaining, [])
        return hashlib.sha256(path.read_bytes()).hexdigest(), out.getvalue(), viewer, scripted

    def assert_same_prompt_again(self, scripted, answers):
        """After every "/g" the very same prompt (with the same default) is asked again."""
        asked = scripted.prompts
        positions = [i for i, answer in enumerate(answers) if answer == "/g"]
        self.assertTrue(positions)
        for i in positions:
            self.assertEqual(asked[i], asked[i + 1], f"after /g at answer {i}")


class NewRunChainTests(_Chains):
    def setUp(self):
        super().setUp()
        self.base, self.base_text, self.base_viewer, _ = self.drive(STRAIGHT)

    def check(self, *before):
        answers = with_g(STRAIGHT, *before)
        digest, text, viewer, scripted = self.drive(answers)
        self.assertEqual(len(viewer.geometry_calls), len(before))
        self.assertEqual(digest, self.base, "the written run_config.py differs")
        self.assert_same_prompt_again(scripted, answers)
        return text, viewer

    def test_without_g_the_plain_viewer_is_never_opened(self):
        self.assertEqual(self.base_viewer.geometry_calls, [])

    def test_at_the_symmetry_question(self):
        text, _ = self.check(NEW_SYMMETRY)
        # the question and its options are shown again after the viewer closes
        self.assertEqual(text.count("Is this run symmetric about a plane?"),
                         self.base_text.count("Is this run symmetric about a plane?") + 1)

    def test_at_a_typed_value_prompt(self):
        answers = with_g(STRAIGHT, NEW_FORCE)
        _, _, viewer, scripted = self.drive(answers)
        force = [i for i, asked in enumerate(scripted.prompts) if "Total force in newtons" in asked]
        self.assertEqual(len(force), 2)
        self.assertEqual(force[1], force[0] + 1)
        self.check(NEW_FORCE)

    def test_twice_in_a_row(self):
        _, viewer = self.check(NEW_SYMMETRY, NEW_SYMMETRY)
        self.assertEqual(len(viewer.geometry_calls), 2)

    def test_at_the_first_prompt_of_the_chain(self):
        self.check(NEW_NAME)

    def test_at_every_prompt_of_the_chain(self):
        self.check(*range(len(STRAIGHT)))

    def test_the_viewer_gets_the_plain_geometry_view(self):
        _, viewer = self.check(NEW_SYMMETRY)
        call = viewer.geometry_calls[0]
        self.assertFalse(call["show_tags"])
        self.assertTrue(call["show_labels"])
        self.assertIsNone(call["run_dir"])
        self.assertEqual(call["step_path"].suffix.lower(), ".step")

    def test_every_hint_of_the_chain_offers_g(self):
        hints = [line.strip() for line in self.base_text.splitlines()
                 if line.strip().startswith("/b back")]
        self.assertGreaterEqual(len(hints), len(STRAIGHT))
        self.assertEqual(set(hints), {GEOMETRY_HINT})

    def test_g_is_not_a_step_stepping_back_still_gives_the_same_file(self):
        straight, _, _, _ = self.drive(STRAIGHT)
        stepped = with_g(STEPPED, 0, 2, 3, 3, 6, 10, 14, 20, 28)
        digest, _, viewer, _ = self.drive(stepped)
        self.assertEqual(digest, straight)
        self.assertEqual(len(viewer.geometry_calls), stepped.count("/g"))
        self.assertEqual(stepped.count("/g"), 9)

    def test_cancelling_after_g_still_cancels_and_writes_nothing(self):
        project = builder.make_project(self.root / "cancel", "proj", previous_run="prev")
        before = sorted(str(p) for p in project.rglob("*"))
        with ExitStack() as stack:
            stack.enter_context(mock.patch("viewing.gmsh_viewer.view_geometry", Viewer()))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: True))
            stack.enter_context(typed("my_run", "/g", "/q"))
            with self.assertRaises(prompts.ChainCancelled):
                setup_run.setup_run(project)
        self.assertEqual(sorted(str(p) for p in project.rglob("*")), before)


class EditChainTests(_Chains):
    def setUp(self):
        super().setUp()
        self.base, self.base_text, _, _ = self.drive(EDIT, edit=True)

    def check(self, *before):
        answers = with_g(EDIT, *before)
        digest, text, viewer, scripted = self.drive(answers, edit=True)
        self.assertEqual(len(viewer.geometry_calls), len(before))
        self.assertEqual(digest, self.base, "the written run_config.py differs")
        self.assert_same_prompt_again(scripted, answers)
        return text

    def test_at_the_symmetry_question(self):
        text = self.check(EDIT_SYMMETRY)
        self.assertEqual(text.count("Is this run symmetric about a plane?"),
                         self.base_text.count("Is this run symmetric about a plane?") + 1)

    def test_at_a_typed_value_prompt(self):
        self.check(EDIT_FORCE)

    def test_twice_in_a_row(self):
        self.check(EDIT_SYMMETRY, EDIT_SYMMETRY)

    def test_at_the_first_prompt_of_the_chain(self):
        self.check(0)

    def test_at_every_prompt_of_the_chain(self):
        self.check(*range(len(EDIT)))

    def test_every_hint_offers_g(self):
        hints = {line.strip() for line in self.base_text.splitlines()
                 if line.strip().startswith("/b back")}
        self.assertEqual(hints, {GEOMETRY_HINT})


class FailureAndSafetyTests(_Chains):
    def test_a_viewer_that_cannot_be_opened_costs_one_line_and_the_chain_goes_on(self):
        base, _, _, _ = self.drive(STRAIGHT)
        viewer = Viewer(fail=PipelineError("No STEP file in /x/geometry.\nSecond line."))
        digest, text, viewer, scripted = self.drive(with_g(STRAIGHT, NEW_SYMMETRY), viewer=viewer)
        self.assertEqual(digest, base)
        self.assertEqual(text.count("The geometry viewer could not be opened:"), 1)
        self.assertIn("The geometry viewer could not be opened: No STEP file in /x/geometry.",
                      text)
        self.assertNotIn("Second line.", text)
        self.assertEqual(len(viewer.geometry_calls), 1)

    def test_any_failure_of_the_viewer_is_one_line(self):
        viewer = Viewer(fail=OSError("no display"))
        _, text, _, _ = self.drive(with_g(STRAIGHT, NEW_SYMMETRY), viewer=viewer)
        self.assertIn("The geometry viewer could not be opened: no display", text)

    def test_without_a_terminal_nothing_is_opened_and_the_chain_goes_on(self):
        base, _, _, _ = self.drive(STRAIGHT)
        digest, text, viewer, scripted = self.drive(with_g(STRAIGHT, NEW_SYMMETRY, NEW_FORCE),
                                                    terminal=False)
        self.assertEqual(digest, base)
        self.assertEqual(viewer.geometry_calls, [])
        self.assertEqual(text.count("The geometry viewer needs a terminal."), 2)
        self.assert_same_prompt_again(scripted, with_g(STRAIGHT, NEW_SYMMETRY, NEW_FORCE))

    def test_the_terminal_check_is_the_standard_input_check(self):
        with mock.patch("sys.stdin") as stdin:
            stdin.isatty.return_value = True
            self.assertTrue(prompts.stdin_is_terminal())
            stdin.isatty.return_value = False
            self.assertFalse(prompts.stdin_is_terminal())
            stdin.isatty.side_effect = ValueError("closed file")
            self.assertFalse(prompts.stdin_is_terminal())
        with mock.patch("sys.stdin", None):
            self.assertFalse(prompts.stdin_is_terminal())

    def test_the_command_is_switched_off_again_when_the_chain_ends(self):
        self.drive(STRAIGHT)
        self.assertIsNone(setup_run._chain_geometry)
        project = builder.make_project(self.root / "cancelled", "proj", previous_run="prev")
        with typed("/q"), self.assertRaises(prompts.ChainCancelled):
            setup_run.setup_run(project)
        self.assertIsNone(setup_run._chain_geometry)

    def test_the_prompt_helpers_outside_a_chain_do_not_offer_it(self):
        with typed("/g", "name") as (scripted, out):
            self.assertEqual(setup_run.ask_text("Name for the copy"), "/g")
        self.assertNotIn("/g geometry", out.getvalue())


class HelperTests(unittest.TestCase):
    """core.prompts: the optional `geometry` argument, off by default."""

    @staticmethod
    def shown(function, *answers):
        with mock.patch.object(prompts, "stdin_is_terminal", lambda: True), \
                typed(*answers) as (scripted, out):
            result = function()
        return result, out.getvalue(), scripted

    def test_the_hint_lines_are_unchanged_by_default(self):
        self.assertEqual(prompts.hint_line(), UNCHANGED_HINT)
        self.assertEqual(prompts.hint_line(show_back=False), "/q quit")
        self.assertEqual(prompts.hint_line(show_geometry=True), GEOMETRY_HINT)
        self.assertEqual(prompts.hint_line(show_back=False, show_geometry=True),
                         "/q quit      /g geometry")

    def test_off_by_default_g_is_an_ordinary_answer(self):
        result, text, _ = self.shown(lambda: prompts.ask_text("Name"), "/g")
        self.assertEqual(result, "/g")
        self.assertNotIn("/g geometry", text)
        result, _, _ = self.shown(lambda: prompts.read_answer("  > "), "/G")
        self.assertEqual(result, "/G")

    def test_off_by_default_a_menu_does_not_know_it(self):
        options = [("a", "A"), ("b", "B")]
        result, text, _ = self.shown(lambda: prompts.choose("Pick", options), "/g", "2")
        self.assertEqual(result, "b")
        self.assertIn("Enter 1 to 2", text)
        self.assertNotIn("/g geometry", text)

    def test_the_hint_of_every_helper_is_the_old_one_when_it_is_off(self):
        for function in (lambda: prompts.ask_text("T"), lambda: prompts.ask_number("N"),
                         lambda: prompts.read_answer("  > ")):
            _, text, _ = self.shown(function, "1")
            self.assertEqual(text.strip(), UNCHANGED_HINT)

    def test_g_calls_the_opener_once_and_asks_again(self):
        opened = []
        result, text, scripted = self.shown(
            lambda: prompts.ask_text("Name", "dflt", geometry=lambda: opened.append(1)),
            "/g", "typed")
        self.assertEqual(result, "typed")
        self.assertEqual(opened, [1])
        self.assertEqual(scripted.prompts, ["  Name [dflt] > "] * 2)
        self.assertEqual(text.count(GEOMETRY_HINT), 2)

    def test_the_default_is_kept_after_g(self):
        result, _, scripted = self.shown(
            lambda: prompts.ask_number("Size", 5, geometry=lambda: None), "/g", "")
        self.assertEqual(result, 5.0)
        self.assertEqual(scripted.prompts, ["  Size [5] > "] * 2)

    def test_long_form_and_any_case_and_spaces(self):
        for word in ("/g", "/G", "/geometry", "  /Geometry "):
            opened = []
            self.shown(lambda: prompts.ask_text("Name", geometry=lambda: opened.append(1)),
                       word, "x")
            self.assertEqual(opened, [1], word)

    def test_g_never_raises_a_back_or_a_cancel(self):
        for command, exception in (("/b", prompts.GoBack), ("/q", prompts.ChainCancelled)):
            with self.assertRaises(exception):
                self.shown(lambda: prompts.ask_text("Name", geometry=lambda: None),
                           "/g", command)

    def test_redraw_prints_the_question_again(self):
        redrawn = []
        self.shown(lambda: prompts.read_answer("  > ", geometry=lambda: None,
                                               redraw=lambda: redrawn.append(1)), "/g", "x")
        self.assertEqual(redrawn, [1])

    def test_a_refusal_without_a_terminal_opens_nothing(self):
        opened = []
        with mock.patch.object(prompts, "stdin_is_terminal", lambda: False), \
                typed("/g", "x") as (_, out):
            prompts.ask_text("Name", geometry=lambda: opened.append(1))
        self.assertEqual(opened, [])
        self.assertEqual(out.getvalue().count("The geometry viewer needs a terminal."), 1)

    def test_a_failing_opener_is_one_line_and_the_question_is_asked_again(self):
        def broken():
            raise PipelineError("It broke.\nMore.")
        result, text, scripted = self.shown(
            lambda: prompts.ask_text("Name", geometry=broken), "/g", "ok")
        self.assertEqual(result, "ok")
        self.assertEqual(text.count("The geometry viewer could not be opened: It broke."), 1)
        self.assertNotIn("More.", text)
        self.assertEqual(len(scripted.prompts), 2)


class WhereItIsOffTests(unittest.TestCase):
    """The hint of the screens before a part exists, and of the main and project screens, does not
    list /g."""

    def test_the_main_menu_and_the_prompt_before_a_step_file_do_not_offer_it(self):
        with typed("/q") as (_, out), self.assertRaises(SystemExit):
            with mock.patch.object(cli, "list_projects", lambda: []):
                cli.interactive()
        self.assertNotIn("/g", out.getvalue())
        with typed("/q") as (_, out), self.assertRaises(prompts.ChainCancelled):
            prompts.ask_text("Name for the new project")
        self.assertNotIn("/g", out.getvalue())

    def test_the_project_screen_does_not_offer_it(self):
        from tests.test_menu_workflow import full_project
        with tempfile.TemporaryDirectory() as tmp:
            proj = full_project(Path(tmp))
            with mock.patch.object(cli, "PROJECTS_DIR", proj.root), typed("/b") as (_, out):
                cli.project_menu("proj")
        self.assertNotIn("/g", out.getvalue())


if __name__ == "__main__":
    unittest.main()
