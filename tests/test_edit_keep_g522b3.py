"""
G5.2.2.b3: the guided "Edit this run's values" (`fea setup <project> <run> --edit`, the menu's Edit setup >
Edit this run's values) never changes a run's file in silence. ONE function,
tagging.setup_run._guided_edit_problem, decides before the first question of a static, modal or buckling edit
whether the questions can keep the run: a round trip per tag (the entries the questions write from their
default answers must equal the run's own; a dof compared as a set). What they cannot keep is refused before
the first question, in one line naming the tag, nothing written, ending "Edit values would lose part of it,
so nothing was changed. Edit run_config.py by hand. Nothing was written.".

Driven headless (no mesh, no solver): runs written by `fea setup --config` (setup_config.write_run_from_config),
each with a tet and a hex mesh record (meshing.mesh_run_state, a stand-in); the edit in process
(setup_run.setup_run(edit=True), the code the menu runs) and through the terminal door (`cli.py setup <p> <r>
--edit`, a child process).

  * PRE_MEASURE.md's rows that changed or were refused late at 6589b89 (the must-fail: at the parent each was
    rewritten after Enter + Yes, force_two_axes in silence) and the modal rows of PLAN_AMENDMENT_A A2 (BUILD.md):
    refused before the first question, file and project tree untouched (RefusedTests, TerminalDoorTests);
  * a support written [3, 2, 1] (static, modal, buckling) edited with Enter is byte-identical (A4, KeptTests);
  * the byte-identical rows of PRE_MEASURE stay so, and the buckling-only rules do not reach a static run (A1:
    a non-zero offset, gravity, a prescribed displacement, a symmetry plane; KeptTests, RoundTripTests);
  * the round trip itself on module stand-ins (RoundTripTests) and the patcher's set reading of a dof
    (ConfigPatchTests).

Run with:
    FEA_NO_GUI=1 python -m unittest tests.test_edit_keep_g522b3 -v
"""

import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError
from meshing import mesh_run_state
from solving import analysis_options
from tagging import config_patch, fingerprint, setup_config, setup_run
from tests import _project_builder as builder
from tests._scripted import typed
from tests.test_edit_modal_g513c import guided_edit
from tests.test_setup_step_back import SetupFixture

PIPELINE = Path(__file__).resolve().parents[1]
MESHERS = ("tet", "hex")
LOSE = ("Edit values would lose part of it, so nothing was changed. Edit run_config.py by hand. "
        "Nothing was written.")
ONE_ROLE = "and the questions give each tag one role."
TWO_WAYS = "and the questions hold a tag in all three directions or in one."
NO_CHANGE = "No values were actually changed from the current run."

FIX = {"target": "FIXED_END", "dof": [1, 2, 3]}
FX = {"target": "LOAD_FACE", "type": "force", "vector": [-300.0, 0.0, 0.0]}
FY = {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -200.0, 0.0]}
PR = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}
HELD_Y = {"target": "LOAD_FACE", "dof": [2]}
MODAL = {"type": "modal", "modes": 6}
BUCKLING = {"type": "buckling", "modes": 5}


def cfg(constraints, loads, **extra):
    """The JSON of `fea setup --config` (ss304)."""
    return {"material": "ss304", "constraints": constraints, "loads": loads, **extra}


# PRE_MEASURE.md's rows that CHANGED or were refused late at 6589b89, and the modal rows of A2 (measured at
# 6589b89 before any code: BUILD.md), with the words each is now refused in.
REFUSED = {
    "two_forces_one_face": (cfg([FIX], [FX, FY]),
                            f"LOAD_FACE carries 2 loads (a force and a force), {ONE_ROLE}"),
    "force_and_pressure_one_face": (cfg([FIX], [FX, PR]),
                                    f"LOAD_FACE carries 2 loads (a force and a pressure), {ONE_ROLE}"),
    "support_and_force_one_tag": (cfg([FIX, HELD_Y], [FX]),
                                  f"LOAD_FACE carries a support and a force, {ONE_ROLE}"),
    "support_and_pressure_one_tag": (cfg([FIX, HELD_Y], [PR]),
                                     f"LOAD_FACE carries a support and a pressure, {ONE_ROLE}"),
    "three_supports_one_tag": (cfg([{"target": "FIXED_END", "dof": [1]}, {"target": "FIXED_END", "dof": [2]},
                                    {"target": "FIXED_END", "dof": [3]}], [FX]),
                               f"FIXED_END carries 3 supports, {ONE_ROLE}"),
    "support_two_dof": (cfg([FIX, {"target": "LOAD_FACE", "dof": [2, 3]}], [FY]),
                        f"LOAD_FACE carries a support and a force, {ONE_ROLE} "
                        f"the support on LOAD_FACE holds dof [2, 3], {TWO_WAYS}"),
    "support_two_dof_alone": (cfg([{"target": "FIXED_END", "dof": [2, 3]}], [FX]),
                              f"the support on FIXED_END holds dof [2, 3], {TWO_WAYS}"),
    "force_two_axes": (cfg([FIX], [{"target": "LOAD_FACE", "type": "force", "vector": [-300.0, -200.0, 0.0]}]),
                       "the force on LOAD_FACE has the vector [-300, -200, 0], with a part along more than "
                       "one axis, and the questions give a force one direction."),
    "modal_two_supports_one_tag": (cfg([FIX, HELD_Y, {"target": "LOAD_FACE", "dof": [3]}], [], analysis=MODAL),
                                   f"LOAD_FACE carries 2 supports, {ONE_ROLE}"),
    "modal_support_two_dof": (cfg([FIX, {"target": "LOAD_FACE", "dof": [2, 3]}], [], analysis=MODAL),
                              f"the support on LOAD_FACE holds dof [2, 3], {TWO_WAYS}"),
}

# Runs the questions CAN keep: Enter at every question (and Yes at "Overwrite it?") leaves the bytes.
KEPT = {
    "control": cfg([FIX], [FX]),
    "force_zero_offset": cfg([FIX], [dict(FX, offset=[0.0, 0.0, 0.0])]),   # --config writes no offset
    "force_offset_nonzero": cfg([FIX], [dict(FX, offset=[0.0, 5.0, 0.0])]),
    "gravity": cfg([FIX], [FX], gravity={"direction": [0, -1, 0], "g": 9810.0}),
    "prescribed_displacement": cfg([FIX, {"target": "LOAD_FACE", "dof": [2], "value": -0.5}], []),
    "support_dof_321": cfg([{"target": "FIXED_END", "dof": [3, 2, 1]}], [FX]),
    "modal_control": cfg([FIX], [], analysis=MODAL),
    "modal_dof_321": cfg([{"target": "FIXED_END", "dof": [3, 2, 1]}], [], analysis=MODAL),
    "buckling_dof_321": cfg([{"target": "FIXED_END", "dof": [3, 2, 1]}], [FX], analysis=BUCKLING),
}


class _Run(SetupFixture):
    def run_b(self, config, mesher, root=None):
        """A project ("proj", its earlier run "prev" with the beam's tags FIXED_END and LOAD_FACE) with the
        run "b" written by `fea setup --config` and a `mesher` mesh record. `root`: the folder that holds
        the project (default: a temporary one)."""
        if root is None:
            project = self.make_project()
        else:
            project = builder.bare_project(root, "proj")
            builder.write_run(project, "prev")
        with redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(project, "b", config)
        run_dir = run_layout.run_root(project, "b")
        mesh_run_state.save_state(run_dir, mesher, 5.0, {"nodes": 1})
        self.assertEqual(mesh_run_state.load_state(run_dir)["mesher_type"], mesher)
        return project, path


# --------------------------------------------------------------------------- in process (the menu's code)
class RefusedTests(_Run):
    def test_each_row_is_refused_before_the_first_question_and_nothing_is_written(self):
        for case, (config, words) in REFUSED.items():
            for mesher in MESHERS:
                with self.subTest(case=case, mesher=mesher):
                    project, path = self.run_b(config, mesher)
                    before_bytes, before_tree = path.read_bytes(), self.tree(project)
                    with typed() as (scripted, out), self.assertRaises(PipelineError) as raised:
                        setup_run.setup_run(project, "b", edit=True)
                    self.assertEqual(scripted.prompts, [])          # no question was asked
                    self.assertEqual(out.getvalue(), "")             # not even the EDIT RUN header
                    self.assertEqual(path.read_bytes(), before_bytes)
                    self.assertEqual(self.tree(project), before_tree)
                    message = str(raised.exception)
                    self.assertNotIn("\n", message)
                    self.assertEqual(message, f"Run 'b': {words} {LOSE}")


class KeptTests(_Run):
    def test_enter_and_yes_leave_every_kept_run_byte_identical(self):
        for case, config in KEPT.items():
            for mesher in MESHERS:
                with self.subTest(case=case, mesher=mesher):
                    project, path = self.run_b(config, mesher)
                    before = path.read_bytes()
                    text, asked = guided_edit(project, "b")     # Enter everywhere, "Overwrite it?" 2 (Yes)
                    self.assertIn("Overwrite it?", asked)
                    self.assertIn(NO_CHANGE, text)
                    self.assertNotIn("  CHANGES", text)
                    self.assertEqual(path.read_bytes(), before)

    def test_a_support_written_321_is_fully_fixed_and_keeps_its_order(self):
        # A4 / A5 (ii): at 6589b89 it was read as a z-only hold and rewritten to [3] (PRE_MEASURE.md;
        # the modal row: BUILD.md); a buckling run with it was refused (G5.2.3.a2)
        for case in ("support_dof_321", "modal_dof_321", "buckling_dof_321"):
            with self.subTest(case=case):
                project, path = self.run_b(KEPT[case], "hex")
                self.assertIn('"dof": [3, 2, 1]', path.read_text(encoding="utf-8"))
                text, _ = guided_edit(project, "b")
                block = text.split("What is FIXED_END for?", 1)[1].split("/b back", 1)[0]
                self.assertIn("1. Fully fixed - clamped, cannot move at all (default)", block)
                self.assertNotIn("Held in which direction?", text.split("What is LOAD_FACE for?", 1)[0])
                self.assertIn('"dof": [3, 2, 1]', path.read_text(encoding="utf-8"))

    def test_a_change_elsewhere_still_writes_and_keeps_the_clamp(self):
        project, path = self.run_b(KEPT["support_dof_321"], "tet")
        guided_edit(project, "b", {"Total force": ["-450"]})
        module = setup_run.load_config_module(path, "_g522b3_changed")
        self.assertEqual(config_patch.dof_multiset(module.CONSTRAINTS[0]["dof"]), [1, 2, 3])
        self.assertEqual(module.LOADS, [dict(FX, vector=[-450.0, 0.0, 0.0])])


# --------------------------------------------------------------------------- the terminal door
class TerminalDoorTests(_Run):
    """`fea setup proj b --edit` (cli.py, which starts tagging.setup_run as a child), standard input empty:
    a question would end in "Cancelled. Nothing was written."; the refusal comes first."""

    def test_each_row_is_refused_at_the_terminal_door(self):
        for case, (config, words) in REFUSED.items():
            for mesher in MESHERS:
                with self.subTest(case=case, mesher=mesher):
                    tmp = tempfile.TemporaryDirectory()
                    self.addCleanup(tmp.cleanup)
                    workspace = Path(tmp.name)
                    project, path = self.run_b(config, mesher, root=workspace / "projects")
                    before_bytes, before_tree = path.read_bytes(), self.tree(project)
                    env = dict(os.environ, FEA_WORKSPACE=str(workspace), FEA_NO_GUI="1")
                    done = subprocess.run([sys.executable, "cli.py", "setup", "proj", "b", "--edit"],
                                          cwd=PIPELINE, env=env, input="", capture_output=True, text=True,
                                          timeout=120)
                    screen = done.stdout + done.stderr
                    self.assertEqual(done.returncode, 1, screen)
                    self.assertIn(f"\n  Run 'b': {words} {LOSE}\n", screen)
                    for absent in ("EDIT RUN", "What is", "Cancelled", "Traceback"):
                        self.assertNotIn(absent, screen)
                    self.assertEqual(path.read_bytes(), before_bytes)
                    self.assertEqual(self.tree(project), before_tree)


# --------------------------------------------------------------------------- the one function
def module(constraints, loads, **extra):
    return types.SimpleNamespace(CONSTRAINTS=constraints, LOADS=loads, **extra)


class RoundTripTests(_Run):
    def setUp(self):
        project = self.make_project()
        self.tags = fingerprint.load_manifest(
            run_layout.require_manifest(run_layout.run_root(project, "prev")))["tags"]
        self.edge_tags = {"FIXED_END": self.tags["FIXED_END"],
                          "LOAD_FACE": dict(self.tags["LOAD_FACE"], dim=fingerprint.DIM_EDGE)}

    def problem(self, kind, constraints, loads, tags="beam", **extra):
        return setup_run._guided_edit_problem(module(constraints, loads, **extra), kind, None,
                                              self.tags if tags == "beam" else tags)

    def test_what_the_questions_keep_is_none_and_the_buckling_only_rules_stay_off_a_static_run(self):
        static = analysis_options.STATIC
        for label, constraints, loads, extra in (
                ("control", [FIX], [FX], {}),
                ("ints", [FIX], [dict(FX, vector=[-300, 0, 0])], {}),
                ("offset", [FIX], [dict(FX, offset=[0, 5, 0])], {}),
                ("gravity", [FIX], [FX], {"GRAVITY": {"direction": [0, -1, 0], "g": 9810.0}}),
                ("symmetry plane", [FIX], [FX], {"SYMMETRY_PLANE": "XY"}),
                ("prescribed displacement", [FIX, {"target": "LOAD_FACE", "dof": [2], "value": -0.5}], [], {}),
                ("321", [{"target": "FIXED_END", "dof": [3, 2, 1]}], [FX], {}),
                ("tuple clamp", [{"target": "FIXED_END", "dof": (1, 2, 3)}], [FX], {}),
                ("tuple lists", ({"target": "FIXED_END", "dof": [1, 2, 3]},), (FX,), {}),
                ("pressure", [FIX], [PR], {}),
                ("zero force", [FIX], [dict(FX, vector=[0, 0, 0])], {})):
            with self.subTest(label):
                self.assertIsNone(self.problem(static, constraints, loads, **extra))
        self.assertIsNone(self.problem(analysis_options.MODAL, [FIX, HELD_Y], []))
        # a buckling force of 0 is asked again in place (G5.2.3.a2), not refused before the first question
        self.assertIsNone(self.problem(analysis_options.BUCKLING, [FIX], [dict(FX, vector=[0, 0, 0])]))

    def test_shapes_the_questions_would_write_back_otherwise_are_named(self):
        static, modal = analysis_options.STATIC, analysis_options.MODAL
        rows = (
            ("tuple two dof (C-4)", static, [{"target": "FIXED_END", "dof": (2, 3)}], [FX], self.tags,
             f"the support on FIXED_END holds dof [2, 3], {TWO_WAYS}"),
            ("a dof twice", static, [{"target": "FIXED_END", "dof": [1, 1]}], [FX], self.tags,
             f"the support on FIXED_END holds dof [1, 1], {TWO_WAYS}"),
            ("tuple vector", static, [FIX], [dict(FX, vector=(-300, -200, 0))], self.tags,
             "the force on LOAD_FACE has the vector [-300, -200, 0], with a part along more than one axis, "
             "and the questions give a force one direction."),
            ("a type word", static, [FIX], [{"target": "LOAD_FACE", "type": "moment", "vector": [0, 0, 1]}],
             self.tags, "the load on LOAD_FACE has the type 'moment', and the questions write \"force\" or "
                        "\"pressure\"."),
            ("a zero offset entry (C-6)", static, [FIX], [dict(FX, offset=[0.0, 0.0, 0.0])], self.tags,
             "LOAD_FACE holds [{'type': 'force', 'vector': [-300.0, 0.0, 0.0], 'offset': [0.0, 0.0, 0.0]}], "
             "and the questions would write it back as [{'type': 'force', 'vector': [-300.0, 0.0, 0.0]}]."),
            ("an offset along two axes", static, [FIX], [dict(FX, offset=[3.0, 5.0, 0.0])], self.tags,
             "LOAD_FACE holds [{'type': 'force', 'vector': [-300.0, 0.0, 0.0], 'offset': [3.0, 5.0, 0.0]}], "
             "and the questions would write it back as [{'type': 'force', 'vector': [-300.0, 0.0, 0.0], "
             "'offset': [3.0, 0.0, 0.0]}]."),
            ("a key the questions do not write", static, [dict(FIX, note="x")], [FX], self.tags,
             "FIXED_END holds [{'dof': [1, 2, 3], 'note': 'x'}], and the questions would write it back as "
             "[{'dof': [1, 2, 3]}]."),
            ("a tag that is not the run's", static, [FIX, {"target": "OTHER", "dof": [1, 2, 3]}], [FX],
             self.tags, "OTHER carries a support, and OTHER is not one of this run's tags, so no question "
                        "asks it."),
            ("a pressure on an edge", static, [FIX], [PR], self.edge_tags,
             "LOAD_FACE carries a pressure, and the questions of a static run do not offer that for an edge."),
            ("a force on a modal run", modal, [FIX], [FX], self.tags,
             "LOAD_FACE carries a force, and the questions of a modal run do not offer that for a face."),
            ("a prescribed displacement on a modal run", modal,
             [FIX, {"target": "LOAD_FACE", "dof": [2], "value": -0.5}], [], self.tags,
             "LOAD_FACE carries a prescribed displacement, and the questions of a modal run do not offer "
             "that for a face."),
            ("a string number", static, [FIX], [dict(FX, vector=["-300", 0, 0])], self.tags,
             "LOAD_FACE holds [{'type': 'force', 'vector': ['-300', 0, 0]}], and the questions would write "
             "it back as [{'type': 'force', 'vector': [-300.0, 0.0, 0.0]}]."),
            ("an entry with no target", static, [FIX, {"dof": [1]}], [FX], self.tags,
             "CONSTRAINTS holds the entry {'dof': [1]} with no \"target\", and the questions write each "
             "entry for one tag."),
        )
        for label, kind, constraints, loads, tags, words in rows:
            with self.subTest(label):
                self.assertEqual(self.problem(kind, constraints, loads, tags=tags), f"{words} {LOSE}")

    def test_the_buckling_only_offset_rule_and_the_buckling_name(self):
        loads = [dict(FX, offset=[0, 0, 0])]
        self.assertIn("carries an \"offset\" entry",
                      self.problem(analysis_options.BUCKLING, [FIX], loads))
        self.assertEqual(setup_run._buckling_edit_problem(module([FIX], loads, ANALYSIS=BUCKLING), None),
                         setup_run._guided_edit_problem(module([FIX], loads, ANALYSIS=BUCKLING),
                                                        analysis_options.BUCKLING, None, None))

    def test_an_unknown_type_word_is_an_internal_error(self):
        with self.assertRaises(PipelineError) as raised:
            self.problem("dynamic", [FIX], [FX])
        self.assertIn("Internal error", str(raised.exception))


# --------------------------------------------------------------------------- config_patch: dof as a set
class ConfigPatchTests(unittest.TestCase):
    def test_dof_multiset_and_same_entry(self):
        self.assertEqual(config_patch.dof_multiset([3, 2, 1]), [1, 2, 3])
        self.assertEqual(config_patch.dof_multiset((1, 2, 3)), [1, 2, 3])
        self.assertEqual(config_patch.dof_multiset([1, 1]), [1, 1])
        self.assertIsNone(config_patch.dof_multiset([True, 2, 3]))
        self.assertIsNone(config_patch.dof_multiset("123"))
        self.assertTrue(config_patch.same_entry({"target": "A", "dof": [3, 2, 1]}, {"target": "A", "dof": [1, 2, 3]}))
        self.assertFalse(config_patch.same_entry({"target": "A", "dof": [1, 1]}, {"target": "A", "dof": [1]}))
        self.assertFalse(config_patch.same_entry({"target": "A", "dof": [1]}, {"target": "A", "dof": [1], "value": 1}))
        self.assertFalse(config_patch.same_entry({"vector": [True, 0, 0]}, {"vector": [1, 0, 0]}))

    def test_a_clamp_written_321_is_not_rewritten(self):
        source = setup_run.render_config("ss304", [{"target": "FIXED_END", "dof": [3, 2, 1]}], [FX], "proj", "b")
        result = config_patch.patch_setup_values(source, "ss304", [FIX], [FX], None, None)
        self.assertTrue(result.ok, result.reason)
        self.assertEqual(result.new_text, source)
        held = config_patch.patch_setup_values(source, "ss304", [{"target": "FIXED_END", "dof": [3]}], [FX],
                                               None, None)
        self.assertTrue(held.ok, held.reason)
        self.assertIn('{"target": "FIXED_END", "dof": [3]}', held.new_text)


if __name__ == "__main__":
    unittest.main()
