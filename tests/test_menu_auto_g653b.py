"""
G6.5.3.b: "Refine until settled" on the Mesh Convergence screen (cli.refine_in_menu,
start_background_auto, StudyQuestions with auto, convergence_menu; the ended line of a background
--auto study, study_ended_lines / _auto_ended_line; tools.convergence.auto_stop_head,
auto_detail_clause, auto_held_text).

NO mesher and NO solver: the stand-ins of tests/test_converge_auto_g652f.py (Auto: run.run, both
build doors, the base run's mesh state, the hex geometry; the run guard is the real one on a 16 GiB
stub) on its project (_make_project of tests/test_convergence_exit_code.py, run "base"). NO process
is started: the background entry's command (cli.job_command) is a recorder, and the study that job
would run is the door tools.convergence.main called in this process with the recorded words. Each
menu path is compared with its TWIN, `fea converge --auto ... --json` on a twin project, by the
study manifest (created_at and updated_at masked, the project folder replaced by one token), and
its stop text with the twin's human output.

Run with:
    python -m unittest tests.test_menu_auto_g653b -v
"""

import contextlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import job_json, prompts, run_job, run_layout
from core import resource_policy as policy
from tests import test_converge_auto_g652f as g652f
from tests._scripted import typed
from tests.test_convergence_exit_code import BASE_RUN, _make_project
from tools import convergence

OFFERED = cli.background_run_offered()
REFINE = "3" if OFFERED else "2"
REFINE_BACKGROUND = "4"
TITLE = "Mesh Convergence  -  proj / base"
CANCELLED = "Cancelled - nothing was changed."
RATIO_TET = ("  Refinement ratio: each step divides the element size by it (your current run uses 10 "
             "mm; 1.5 gives 6.67, 4.44, 2.96, ... mm).")
RATIO_HEX = ("  Refinement ratio: each step multiplies the divisions by it, rounded up (your current "
             "mesh has 8 x 4 x 4 divisions; 1.5 gives 12 x 6 x 6, 18 x 9 x 9, ...).")
RATIO_ENTER = "  1.3 or more. Enter = 1.5, the provisional default:"
STEPS = "  At most how many finer meshes to solve, 2 to 10? Enter = 5, the provisional default:"
STOP_RULE = ("  The study stops when the largest displacement and every judged watched quantity are "
             "within their limits; the peak stress is judged but does not stop it (to steer by a "
             "stress, watch one away from supports and loads: mises:TAG).")
HELD = ("  This run already holds a convergence study. Refine until settled starts a new one: take "
        "'Delete study' first, then this entry.")


def joined(text: str) -> str:
    """A screen capture with every continuation line (6 spaces) joined to its line by one space."""
    return re.sub(r"\n {6}(?=\S)", " ", text)


def entries(text: str) -> list[str]:
    """The titles of the LAST Mesh Convergence screen of a capture, in their order."""
    block = text.rsplit(TITLE, 1)[1].split("/b back", 1)[0]
    return [match.group(2) for match in re.finditer(r"\n\s+(\d+)\. (.*)", block)]


def refused(ratio, steps) -> str:
    """The door's line of a refused ratio or number of steps, as the menu prints it in place."""
    try:
        convergence.parse_auto(True, False, False, ratio, steps)
    except convergence.StudyRefused as exc:
        return f"  Not accepted: {exc}"
    raise AssertionError((ratio, steps))


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.count = 0

    def project(self, base=g652f.TET_BASE) -> Path:
        """A fresh project "proj" (run "base") in a folder of its own; a tet base gets the node
        ids of its results (step 0 of a tet --auto study)."""
        self.count += 1
        project = _make_project(self.root / f"p{self.count}")
        if base.get("mesher_type") == "tet":
            results = run_layout.results_dir(run_layout.run_root(project, BASE_RUN))
            run_layout.parsed_results_file(results).parent.mkdir(parents=True, exist_ok=True)
            np.savez(run_layout.parsed_results_file(results), node_ids=np.arange(100))
        return project

    def menu(self, project: Path, *answers: str, auto=None) -> str:
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", project.parent))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: False))
            stack.enter_context(mock.patch.object(cli, "execute", lambda script, arguments: 0))
            if auto is not None:
                stack.enter_context(auto.active())
            scripted, out = stack.enter_context(typed(*answers))
            cli.convergence_menu(project.name, BASE_RUN)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [], out.getvalue())
        return out.getvalue()

    def manifest(self, project: Path) -> dict:
        path = run_layout.study_manifest_file(run_layout.run_root(project, BASE_RUN))
        text = path.read_text(encoding="utf-8")
        for folder in {str(project), str(project.resolve())}:
            text = text.replace(folder, "<PROJECT>")
        manifest = json.loads(text)
        manifest["created_at"] = manifest["updated_at"] = "<T>"
        return manifest

    def twin_stop(self, base, ratio, words) -> tuple[dict, str]:
        """(the manifest of the twin `fea converge --auto ... --json`, the stop text of the twin's
        human output from "  Stopped:" on, without the newline print adds)."""
        twin = self.project(base)
        body = g652f.json_door(twin, ["--auto", *words], g652f.Auto(base=base, ratio=ratio))
        self.assertEqual(body["status"], "ok", body["message"])
        human = self.project(base)
        code, text = g652f.human_door(human, ["--auto", *words], g652f.Auto(base=base, ratio=ratio))
        self.assertEqual(code, 0, text)
        return self.manifest(twin), text[text.index("  Stopped:"):-1]

    def no_study(self, project: Path, auto):
        self.assertEqual(auto.calls, [])
        self.assertFalse(run_layout.studies_dir(run_layout.run_root(project, BASE_RUN)).exists())


class Foreground(Workspace):
    """P1, P2: the foreground entry equals `fea converge --auto` by manifest and by stop text."""

    def check(self, base, ratio, answers, words, ratio_line):
        project = self.project(base)
        auto = g652f.Auto(base=base, ratio=ratio)
        text = self.menu(project, REFINE, *answers, "", "", "b", auto=auto)
        twin, stop = self.twin_stop(base, ratio, words)
        self.assertEqual(self.manifest(project), twin)
        self.assertEqual(text.count(stop), 1, text)
        # printed once, after the verdict block, just above the entries
        at = text.index(stop)
        verdict = convergence.study_verdict_lines(
            convergence.read_study_record(run_layout.run_root(project, BASE_RUN)))
        self.assertTrue(verdict)
        self.assertLess(text.rindex(verdict[-1]), at)
        self.assertEqual(text[at + len(stop):text.index(TITLE, at)].strip(" \n-="), "")
        screen = joined(text)
        for line in (ratio_line, STOP_RULE):
            self.assertIn(line + "\n", screen)
        self.assertNotIn("Not accepted", text)
        return text

    def test_p1_tet(self):
        text = self.check(g652f.TET_BASE, "1.5", ("", "3"), ["--max-steps", "3"], RATIO_TET)
        self.assertIn(RATIO_ENTER + "\n", text)
        self.assertIn(STEPS + "\n", joined(text))
        self.assertIn("  Stopped: max_steps, after 3 steps (ratio 1.5).", text)

    def test_p2_hex(self):
        self.check(g652f.HEX_A, "1.3", ("1.3", "2"), ["--ratio", "1.3", "--max-steps", "2"], RATIO_HEX)

    def test_settled_and_a_refusal_after_the_questions(self):
        project = self.project()
        auto = g652f.Auto()
        text = self.menu(project, REFINE, "", "10", "", "", "b", auto=auto)
        self.assertIn("  Stopped: settled at step 4 (ratio 1.5): the displacement and every judged "
                      "watched quantity changed within their limits on the last refinement.\n", text)
        # the door's AUTO_HELD is now met only by the held line of the screen: no question asked
        text = self.menu(project, str(len(entries(text)) - (1 if OFFERED else 0)), "b", auto=auto)
        self.assertIn(HELD + "\n", joined(text))
        self.assertNotIn("Refinement ratio", text)                    # no question asked

    def test_a_base_with_no_results_is_refused_after_the_questions(self):
        project = self.project(g652f.HEX_A)            # a tet base without node ids
        auto = g652f.Auto(base=g652f.TET_BASE)
        text = self.menu(project, REFINE, "", "", "", "", "b", auto=auto)
        self.assertIn("has no results file to give that count for step 0", text)
        self.no_study(project, auto)


class Refusals(Workspace):
    """P5 (MUST FAIL at 6c1148d: no such entry there), P6: refused in place with the door's line,
    the same question again, nothing started."""

    def test_p5_ratio_1(self):
        project = self.project()
        auto = g652f.Auto()
        text = self.menu(project, REFINE, "1", "/q", "b", auto=auto)
        line = refused("1", None)
        self.assertEqual(line, "  Not accepted: --ratio 1 is below 1.3, the lowest refinement ratio "
                               "--auto takes (Celik et al. 2008 ask for a refinement factor above 1.3); "
                               "nothing was built.")
        self.assertEqual(text.count(line + "\n"), 1)
        self.assertEqual(text.count(RATIO_ENTER), 2)
        self.assertLess(text.index(line), text.rindex(RATIO_ENTER))
        self.assertIn(CANCELLED, text)
        self.no_study(project, auto)

    def test_p6_other_refusals(self):
        project = self.project()
        auto = g652f.Auto()
        ratios, steps = ["abc", "nan", "1.29"], ["1", "11", "2.5", "x"]
        text = self.menu(project, REFINE, *ratios, "", *steps, "/q", "b", auto=auto)
        expected = [refused(r, None) for r in ratios] + [refused(None, s) for s in steps]
        for line in expected:
            self.assertEqual(text.count(line + "\n"), 1, line)
        self.assertEqual(text.count(RATIO_ENTER), 4)
        self.assertEqual(joined(text).count(STEPS), 5)
        self.no_study(project, auto)


class StepBack(Workspace):
    """P8: /b back one question, each offering its earlier answer; /b at the first and /q cancel."""

    def test_p8_back_through_every_question(self):
        project = self.project()
        auto = g652f.Auto()
        text = self.menu(project, REFINE, "1.4", "3", "disp=1.5", "/b", "/b", "/b", "", "", "", "",
                         "b", auto=g652f.Auto(ratio="1.4"))
        screen = joined(text)
        self.assertIn("  1.3 or more. Enter = 1.4 (your earlier answer):\n", screen)
        self.assertIn("  At most how many finer meshes to solve, 2 to 10? Enter = 3 (your earlier "
                      "answer):\n", screen)
        self.assertIn("  Enter = disp=1.5 (your earlier answer); type keep to keep them, or type new "
                      "ones:\n", screen)
        twin = self.project()
        body = g652f.json_door(twin, ["--auto", "--ratio", "1.4", "--max-steps", "3", "--allow",
                                      "disp=1.5"], g652f.Auto(ratio="1.4"))
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertEqual(self.manifest(project), self.manifest(twin))

    def test_p8_enter_through_gives_p1(self):
        project = self.project()
        self.menu(project, REFINE, "", "3", "", "/b", "", "", "b", auto=g652f.Auto())
        twin, _ = self.twin_stop(g652f.TET_BASE, "1.5", ["--max-steps", "3"])
        self.assertEqual(self.manifest(project), twin)

    def test_back_at_the_first_question_and_quit(self):
        for answers in (("/b",), ("", "/q"), ("", "3", "", "/q")):
            with self.subTest(answers=answers):
                project = self.project()
                auto = g652f.Auto()
                text = self.menu(project, REFINE, *answers, "b", auto=auto)
                self.assertIn(CANCELLED, text)
                self.no_study(project, auto)

    def test_not_static_is_refused_before_the_first_question(self):
        project = self.project()
        auto = g652f.Auto()
        with mock.patch.object(cli, "refused_not_static", lambda *a: True):
            text = self.menu(project, REFINE, "b", auto=auto)
        self.assertNotIn("Refinement ratio", text)
        self.no_study(project, auto)


class Entries(Workspace):
    """P7: third and fourth with no study (win32: second, no background entry); last with one."""

    def test_p7(self):
        first = ["Add mesh sizes to study"] + (["Add mesh sizes in the background"] if OFFERED else [])
        refine = ["Refine until settled"] + (["Refine until settled in the background"] if OFFERED else [])
        self.assertEqual(entries(self.menu(self.project(), "b")), first + refine)
        with mock.patch.object(cli, "background_run_offered", return_value=False):
            self.assertEqual(entries(self.menu(self.project(), "b")),
                             ["Add mesh sizes to study", "Refine until settled"])

    def test_p7_held_on_a_study_screen(self):
        project = self.project()
        g652f.json_door(project, ["--auto", "--max-steps", "2"], g652f.Auto())
        shown = entries(self.menu(project, "b"))
        self.assertEqual(shown[-len(["x"] * (2 if OFFERED else 1)):],
                         ["Refine until settled"] + (["Refine until settled in the background"]
                                                     if OFFERED else []))
        before = self.manifest(project)
        for title in [t for t in shown if t.startswith("Refine until settled")]:
            with self.subTest(title=title):
                text = self.menu(project, str(shown.index(title) + 1), "b")
                self.assertEqual(joined(text).count(HELD + "\n"), 1)
                self.assertNotIn("Refinement ratio", text)
        self.assertEqual(self.manifest(project), before)


@unittest.skipUnless(OFFERED, "a background job needs a POSIX process group")
class Background(Workspace):
    """P3: the job's words, the study those words make against the twin, the Started line."""

    JOB = "job-20261229-160000-abcdef"

    def start(self, project, *answers, busy=False) -> tuple[str, list]:
        sent = []

        def command(door, words, give_body=False):
            sent.append((door, list(words)))
            return job_json.build_body(door, job_json.STARTED, "started", project="proj",
                                       run=BASE_RUN, job=self.JOB)

        def state(_project, _run):
            return {"status": job_json.RUNNING, "job": self.JOB} if sent else None

        with mock.patch.object(cli, "job_command", command), \
                mock.patch.object(cli, "job_state", state), \
                mock.patch.object(cli, "print_busy_line", lambda *a: busy), \
                mock.patch.object(cli, "STUDY_START_WAIT_S", 0.0):
            text = self.menu(project, REFINE_BACKGROUND, *answers)
        studies = [words for door, words in sent if door == "start-study"]
        return text, studies

    def check(self, base, ratio, answers, words, described):
        project = self.project(base)
        text, studies = self.start(project, *answers, "", "")
        self.assertEqual(len(studies), 1, text)
        self.assertEqual(studies[0][:2], ["proj", BASE_RUN])
        self.assertEqual(studies[0][2:], words)
        self.assertIn(f"\n  Started in the background: convergence study, {described}. It keeps "
                      f"running when the menu is closed.", text)
        body = g652f.json_door(project, studies[0][2:], g652f.Auto(base=base, ratio=ratio))
        self.assertEqual(body["status"], "ok", body["message"])
        twin, _ = self.twin_stop(base, ratio, [w.replace("=", " ").split(" ")[i]
                                               for w in words[1:] for i in (0, 1)])
        self.assertEqual(self.manifest(project), twin)

    def test_p3_tet(self):
        self.check(g652f.TET_BASE, "1.5", ("", "3"), ["--auto", "--max-steps=3"],
                   "refining until settled (ratio 1.5, at most 3 steps)")

    def test_p3_hex(self):
        self.check(g652f.HEX_A, "1.3", ("1.3", "2"), ["--auto", "--ratio=1.3", "--max-steps=2"],
                   "refining until settled (ratio 1.3, at most 2 steps)")

    def test_busy_before_the_first_question(self):
        text, studies = self.start(self.project(), "b", busy=True)
        self.assertEqual(studies, [])
        self.assertNotIn("Refinement ratio", text)


class EndedLines(Workspace):
    """P4: the ended line of an --auto job that ended ok names its stop with the door's head."""

    law = staticmethod(g652f.tet_settled)

    def ended(self, words, base=g652f.TET_BASE, ratio="1.5", env=None, record=None) -> str:
        project = self.project(base)
        with mock.patch.dict("os.environ", env or {}):
            body = g652f.json_door(project, ["--auto", *words], g652f.Auto(base=base, ratio=ratio,
                                                                           law=self.law))
        self.assertEqual(body["status"], "ok", body["message"])
        self.body = body
        described = run_job.study_description(record or {"auto": True})
        lines = cli.study_ended_lines({"status": "ended", "result": body, "message": ""}, "",
                                      described)
        self.assertEqual(len(lines), 1)
        return lines[0]

    def test_settled(self):
        line = self.ended(["--max-steps", "10"], record={"auto": True, "max_steps": "10"})
        self.assertEqual(line, "Background study, refining until settled (ratio 1.5, at most 10 steps), "
                               "finished: settled at step 4 (ratio 1.5): the displacement and every "
                               "judged watched quantity changed within their limits on the last "
                               "refinement. Its verdict: \"Check mesh convergence\".")

    def test_max_steps(self):
        self.law = g652f.must_fail
        line = self.ended([])
        self.assertTrue(line.startswith("Background study, refining until settled (ratio 1.5, at most "
                                        "5 steps), finished: max_steps, after 5 steps (ratio 1.5). "
                                        "The study did not settle: displacement changed 12.9347% on "
                                        "the last refinement (limit 2%). Its verdict"), line)

    def test_node_ceiling(self):
        self.law = g652f.must_fail
        line = self.ended(["--max-steps", "10"], env={policy.TEST_NODE_CEILING_ENV: "2000"})
        self.assertIn("finished: node_ceiling after step 3: step 4 would have 2,700 nodes (predicted), "
                      "above the run guard's node ceiling of 2,000 nodes; nothing of that step was "
                      "built. The study did not settle: displacement changed", line)

    def test_memory_budget_in_bytes(self):
        self.law = g652f.must_fail
        line = self.ended(["--max-steps", "10"], env={policy.TEST_MEMORY_BUDGET_ENV: "285"})
        limit = self.body["auto"]["stop_detail"]["limit"]
        self.assertIn(f"finished: memory_budget after step 2: step 3 would have 1,350 nodes "
                      f"(predicted), above the run guard's memory budget of {limit:,} bytes; nothing "
                      f"of that step was built.", line)

    def test_a_tet_prediction_is_rounded_up(self):
        auto = {"stop": "node_ceiling", "steps": 1, "ratio": 1.5, "max_steps": 5,
                "predicted_nodes": [337.5, 2000.25],
                "stop_detail": {"which": "guard", "limit": 2000, "predicted": 2000.25}}
        self.assertIn("step 2 would have 2,001 nodes (predicted), above the run guard's node ceiling "
                      "of 2,000 nodes", convergence.auto_stop_head(auto))

    def test_a_sizes_job_is_as_before(self):
        result = {"status": "ok", "sizes": [5, 4]}
        self.assertEqual(cli.study_ended_lines({"status": "ended", "result": result, "message": ""},
                                               "5,4"),
                         ["Background study (sizes 5,4) finished: every size was solved and recorded. "
                          "Its verdict: \"Check mesh convergence\"."])


if __name__ == "__main__":
    unittest.main()
