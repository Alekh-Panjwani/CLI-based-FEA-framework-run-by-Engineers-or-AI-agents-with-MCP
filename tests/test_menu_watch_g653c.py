"""
G6.5.3.c: the Mesh Convergence screen asks what to watch (cli.StudyQuestions, ask_study_sizes,
study_in_menu, start_background_study, watch_another_quantity).

Both "Add mesh sizes" entries ask, after the sizes and the re-solve questions, the limits of the
largest displacement and the peak stress, then what to watch besides them, then an allowable change
for each typed quantity without @PCT; the study's stored watched quantities and limits are kept. A
new entry "Watch another quantity (no solve)" stands third on a screen whose record holds points and
calls the add form. Every answer is judged in place by the study's own functions, and /b steps back
one question (06 D36).

NO mesher and NO solver. The size runs are the stand-ins of tests/test_menu_verdict_g653a.py
(Series: a closed per-size table, fail closed) on the base of tests/test_converge_watch_g652a.py
(make_base with the tags FIXED, LOAD and MID, all faces; FIXED is held, LOAD is loaded). NO process
is started: the background entry's command (cli.job_command) is a recorder, and the study that job
would run is the door tools.convergence.main called in this process with the recorded words. Each
menu path is compared with its TWIN, `fea converge --json` (g652a.json_door) on a twin project, by
the study manifest (created_at and updated_at masked, the project folder replaced by one token).

Run with:
    python -m unittest tests.test_menu_watch_g653c -v
"""

import contextlib
import json
import re
import unittest
from pathlib import Path
from unittest import mock

import cli
from core import job_json, prompts, run_layout
from tests import test_converge_watch_g652a as g652a
from tests import test_menu_verdict_g653a as g653a
from tests._scripted import typed
from tools import convergence

RUN = g653a.RUN
TITLE = g653a.TITLE
OFFERED = cli.background_run_offered()
CREATE = "1"
BACKGROUND = "2"
WATCH = "3" if OFFERED else "2"           # "Watch another quantity (no solve)", with a study

# size (mm) -> (largest displacement mm, peak stress MPa); MID: (displacement mm, mises MPa)
TET = {6: (3.800, 100.0), 5: (3.900, 110.0), 4: (3.950, 118.0), 3: (3.970, 120.0)}
TET_MID = {6: (2.0, 50.0), 5: (2.1, 52.0), 4: (2.12, 53.0), 3: (2.13, 53.5)}
HEX = {5: (3.60, 200.0), 3.33: (3.90, 204.0), 2.5: (3.96, 205.0), 2: (3.98, 205.5)}
HEX_MID = {5: (2.0, 50.0), 3.33: (2.1, 52.0), 2.5: (2.12, 53.0), 2: (2.13, 53.5)}
CASES = {"tet": ("6,5,4", "3", TET, TET_MID), "hex": ("5,3.33,2.5", "2", HEX, HEX_MID)}

QUESTION = "  Watch anything besides the largest displacement and the peak stress?"
TAGS = "    Tags of this run: FIXED (face, support), LOAD (face), MID (face)"
DEFAULTS = "  Limits of the largest displacement and the peak stress: 2% and 5% (provisional defaults)."
UNKNOWN_TAG = ("  Not accepted: the --watch tag 'NOPE' (in 'uy:NOPE') is not a tag of proj/r1 (its "
               "tags: FIXED, LOAD, MID).")
CANCELLED = "Cancelled - nothing was changed."


def joined(text: str) -> str:
    """A screen capture with every continuation line (6 spaces) joined to its line by one space."""
    return re.sub(r"\n {6}(?=\S)", " ", text)


def tail(exc: Exception) -> str:
    """The door's line as the menu prints it in place."""
    return "  Not accepted: " + str(exc)[len(cli.NOT_BUILT_LEAD):]


def entries(text: str) -> list[str]:
    """The titles of the LAST Mesh Convergence screen of a capture, in their order."""
    block = text.rsplit(TITLE, 1)[1].split("/b back", 1)[0]
    return [match.group(2) for match in re.finditer(r"\n\s+(\d+)\. (.*)", block)]


class Workspace(g653a.Workspace):
    def menu(self, project: Path, *answers: str, series=None, manifest=None) -> str:
        """Drive cli.convergence_menu of `project` with typed answers, every one of them used; the
        screen text (the prompts given to input() are kept in self.prompts)."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", project.parent))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: False))
            stack.enter_context(mock.patch.object(cli, "execute", lambda script, arguments: 0))
            if manifest is not None:
                stack.enter_context(mock.patch.object(cli, "_convergence_manifest",
                                                      lambda p, r: manifest))
            if series is not None:
                stack.enter_context(series.active())
            scripted, out = stack.enter_context(typed(*answers))
            cli.convergence_menu(project.name, RUN)
        self.prompts = scripted.prompts
        self.assertEqual(scripted.remaining, [], out.getvalue())
        return out.getvalue()

    def series(self, case: str) -> g653a.Series:
        _, _, table, mid = CASES[case]
        return g653a.Series(table, "hex" if case == "hex" else "tet", mid=mid)

    def stored(self, name: str, case: str = "tet", words=()) -> Path:
        """A fresh base with a stored study of the case's three sizes (and `words`)."""
        project = self.base(name)
        body = g652a.json_door(project, RUN, ["--sizes", CASES[case][0], *words], self.series(case))
        self.assertEqual(body["status"], "ok", body["message"])
        return project

    def twin(self, case: str, *calls, stored=None) -> Path:
        """A twin project: the stored study of `stored` words (if given), then each call of
        `fea converge --json`, all through the stand-ins."""
        self.twins = getattr(self, "twins", 0) + 1
        name = f"twin{self.twins}"
        project = self.stored(name, case, stored) if stored is not None else self.base(name)
        for words in calls:
            body = g652a.json_door(project, RUN, list(words), self.series(case))
            self.assertIn(body["status"], ("ok", "size_failed"), body["message"])
        return project

    def manifest(self, project: Path) -> dict:
        path = run_layout.study_manifest_file(run_layout.run_root(project, RUN))
        text = path.read_text(encoding="utf-8")
        # longest form first, in a fixed order: a set's order follows the hash seed, and with the
        # short '/var/...' replaced first the '/private/var/...' form was left as '/private<PROJECT>'
        for folder in sorted({str(project), str(project.resolve())}, key=lambda f: (-len(f), f)):
            text = text.replace(folder, "<PROJECT>")
        manifest = json.loads(text)
        manifest["created_at"] = manifest["updated_at"] = "<T>"
        return manifest

    def assertSameStudy(self, project: Path, twin: Path):
        self.assertEqual(self.manifest(project), self.manifest(twin))

    def watched(self, project: Path) -> list[tuple[str, float]]:
        return [(entry["quantity"], entry["limit"]) for entry in self.manifest(project)["watched"]]


class FreshStudy(Workspace):
    """P1, P2: typed "uy:LOAD, reaction:FIXED", limits Enter and 1.5, on a fresh tet and hex base."""

    def check(self, case: str):
        sizes = CASES[case][0]
        project = self.base("menu")
        series = self.series(case)
        text = self.menu(project, CREATE, sizes, "", "uy:LOAD, reaction:FIXED", "", "1.5", "b",
                         series=series)
        self.assertEqual(series.solves(), sorted((float(s) for s in sizes.split(",")), reverse=True))
        twin = self.twin(case, ["--sizes", sizes, "--watch", "uy:LOAD", "--watch", "reaction:FIXED@1.5"])
        self.assertSameStudy(project, twin)
        self.assertEqual(self.watched(project), [("uy:LOAD", 0.02), ("reaction:FIXED", 0.015)])
        self.assertNotIn("displacement_limit", self.manifest(project))
        screen = joined(text)
        for line in (DEFAULTS, QUESTION, TAGS,
                     "  Type KIND:TAG, several separated by commas (for example uy:LOAD, "
                     "reaction:FIXED). Enter = nothing more.",
                     "  Allowable change of uy:LOAD in percent (Enter = 2%, the provisional default):",
                     "  Allowable change of reaction:FIXED in percent (Enter = 2%, the provisional "
                     "default):"):
            self.assertIn(line + "\n", screen)
        self.assertNotIn("Not accepted", text)
        self.assertNotIn("This study already watches", text)
        self.assertLess(screen.index(DEFAULTS), screen.index(QUESTION))  # the limits come first
        for line in text.splitlines():
            if "Allowable change" in line or "Watch anything" in line or "Tags of" in line:
                self.assertLessEqual(len(line), convergence.VERDICT_WIDTH, line)

    def test_p1_tet(self):
        self.check("tet")

    def test_p2_hex(self):
        self.check("hex")


class Unchanged(Workspace):
    """P8: Enter at the limits and the watch question with nothing stored gives the call of before."""

    def test_p8_the_study_call_of_before(self):
        project = self.base("menu")
        calls = []
        with mock.patch.object(convergence, "run_convergence_study",
                               lambda **kw: calls.append(kw) or {"failed": []}):
            self.menu(project, CREATE, "6,5,4", "", "", "b")
        self.assertEqual(calls, [{"project_dir": project.parent / "proj", "run_name": RUN,
                                  "sizes": [6.0, 5.0, 4.0]}])


class Keep(Workspace):
    """P5, P12, N-3: the stored watched quantity and limits are kept; typed again, it keeps its
    place and its limit question offers its present limit."""

    STORED = ["--watch", "uy:LOAD@1.5", "--allow", "disp=1.5", "--allow", "stress=3"]

    def test_p5_enter_keeps_the_watched_list_and_the_limits(self):
        project = self.stored("menu", words=self.STORED)
        series = self.series("tet")
        text = self.menu(project, CREATE, "3", "", "", "b", series=series)
        self.assertEqual(series.solves(), [3.0])
        twin = self.twin("tet", ["--sizes", "3", *self.STORED], stored=self.STORED)
        self.assertSameStudy(project, twin)
        self.assertEqual(self.watched(project), [("uy:LOAD", 0.015)])
        manifest = self.manifest(project)
        self.assertEqual((manifest["displacement_limit"], manifest["stress_limit"]), (0.015, 0.03))
        screen = joined(text)
        self.assertIn("  Limits of the largest displacement and the peak stress: 1.5% and 3% (this "
                      "study's own).\n", screen)
        self.assertIn("    This study already watches (kept): uy:LOAD (1.5%). Type one again to "
                      "change its limit.\n", screen)

    def test_p12_typed_again_at_add_mesh_sizes(self):
        for answer, limit in (("", "1.5"), ("1.2", "1.2")):
            with self.subTest(answer=answer):
                project = self.stored(f"menu{limit}", words=self.STORED)
                text = self.menu(project, CREATE, "3", "", "uy:LOAD", answer, "b",
                                 series=self.series("tet"))
                self.assertNotIn("Not accepted", text)
                self.assertIn("  Allowable change of uy:LOAD in percent (Enter = 1.5%, its present "
                              "limit):", text)
                twin = self.twin("tet", ["--sizes", "3", "--watch", f"uy:LOAD@{limit}", "--allow",
                                         "disp=1.5", "--allow", "stress=3"], stored=self.STORED)
                self.assertSameStudy(project, twin)
                self.assertEqual(self.watched(project), [("uy:LOAD", float(limit) / 100)])

    def test_p12_typed_again_at_watch_another_quantity(self):
        project = self.stored("menu", words=self.STORED)
        series = self.series("tet")
        text = self.menu(project, WATCH, "uy:LOAD", "", "b", series=series)
        self.assertEqual(series.calls, [])
        self.assertIn("  Added from the stored results of 3 sizes (6, 5, 4 mm); nothing was meshed "
                      "or solved.", text)
        twin = self.twin("tet", ["--watch", "uy:LOAD@1.5"], stored=self.STORED)
        self.assertSameStudy(project, twin)
        self.assertEqual(self.watched(project), [("uy:LOAD", 0.015)])

    def test_n3_a_limit_not_typed_keeps_its_stored_value(self):
        project = self.stored("menu", words=self.STORED)
        self.menu(project, CREATE, "3", "disp=1", "", "b", series=self.series("tet"))
        twin = self.twin("tet", ["--sizes", "3", "--watch", "uy:LOAD@1.5", "--allow", "disp=1",
                                 "--allow", "stress=3"], stored=self.STORED)
        self.assertSameStudy(project, twin)
        manifest = self.manifest(project)
        self.assertEqual((manifest["displacement_limit"], manifest["stress_limit"]), (0.01, 0.03))


class AddForm(Workspace):
    """P4: 'Watch another quantity (no solve)' is the add form: no mesh, no solve."""

    def check(self, case: str):
        project = self.stored("menu", case)
        series = self.series(case)
        text = self.menu(project, WATCH, "mises:MID", "", "b", series=series)
        self.assertEqual(series.calls, [])
        sizes = ", ".join(f"{float(s):g}" for s in CASES[case][0].split(","))
        self.assertIn(f"\n  Added from the stored results of 3 sizes ({sizes} mm); nothing was "
                      f"meshed or solved.\n", text)
        self.assertIn("  Allowable change of mises:MID in percent (Enter = 5%, the provisional "
                      "default):", text)
        twin = self.twin(case, ["--watch", "mises:MID"], stored=[])
        self.assertSameStudy(project, twin)

    def test_p4_tet(self):
        self.check("tet")

    def test_p4_hex(self):
        self.check("hex")

    def test_enter_adds_nothing_and_slash_b_cancels(self):
        project = self.stored("menu")
        path = run_layout.study_manifest_file(run_layout.run_root(project, RUN))
        before = path.read_bytes()
        text = self.menu(project, WATCH, "", "b", series=self.series("tet"))
        self.assertIn("\n  Nothing was added.\n", text)
        text = self.menu(project, WATCH, "/b", "b", series=self.series("tet"))
        self.assertIn(CANCELLED, text)
        self.assertEqual(path.read_bytes(), before)


class NewQuantity(Workspace):
    """P13 (A2, C-3): a quantity new to a stored study, typed at 'Add mesh sizes to study' with a
    limit of 3 %: the sizes study, then the add form; every size gets its value."""

    def check(self, case: str):
        sizes, more, _, _ = CASES[case]
        project = self.stored("menu", case)
        series = self.series(case)
        text = self.menu(project, CREATE, more, "", "mises:MID", "3", "b", series=series)
        self.assertEqual(series.solves(), [float(more)])
        listed = ", ".join(f"{float(s):g}" for s in [*sizes.split(","), more])
        self.assertIn(f"\n  Added from the stored results of 4 sizes ({listed} mm); nothing was "
                      f"meshed or solved.\n", text)
        twin = self.twin(case, ["--sizes", more, "--watch", "mises:MID@3"],
                         ["--watch", "mises:MID@3"], stored=[])
        self.assertSameStudy(project, twin)
        entry = self.manifest(project)["watched"][0]
        self.assertEqual((entry["quantity"], entry["limit"]), ("mises:MID", 0.03))
        self.assertTrue(all(row["value"] is not None for row in entry["rows"]), entry["rows"])

    def test_p13_tet(self):
        self.check("tet")

    def test_p13_hex(self):
        self.check("hex")


class Limits(Workspace):
    """P14: the limits question, judged in place by parse_allow."""

    def test_p14_typed_limits_and_a_refusal(self):
        project = self.base("menu")
        text = self.menu(project, CREATE, "6,5,4", "disp=0", "disp=1.5, stress=3", "", "b",
                         series=self.series("tet"))
        with self.assertRaises(convergence.StudyRefused) as caught:
            convergence.parse_allow(["disp=0"])
        self.assertEqual(text.count(tail(caught.exception) + "\n"), 1)
        self.assertEqual(joined(text).count(DEFAULTS), 2)             # asked again
        twin = self.twin("tet", ["--sizes", "6,5,4", "--allow", "disp=1.5", "--allow", "stress=3"])
        self.assertSameStudy(project, twin)
        manifest = self.manifest(project)
        self.assertEqual((manifest["displacement_limit"], manifest["stress_limit"]), (0.015, 0.03))


class Refusals(Workspace):
    """P6 (MUST FAIL at d8d91bd: there is no such question there), P7: refused in place with the
    door's line, the same question asked again, nothing started."""

    def no_study(self, project, series):
        self.assertEqual(series.calls, [])
        self.assertFalse(run_layout.study_manifest_file(run_layout.run_root(project, RUN)).exists())

    def test_p6_an_unknown_tag(self):
        project = self.base("menu")
        series = self.series("tet")
        text = self.menu(project, CREATE, "6,5,4", "", "uy:NOPE", "/q", "b", series=series)
        self.assertEqual(text.count(UNKNOWN_TAG + "\n"), 1, text)
        self.assertEqual(text.count(QUESTION), 2)
        self.assertLess(text.index(UNKNOWN_TAG), text.rindex(QUESTION))
        self.assertIn(CANCELLED, text)
        self.no_study(project, series)

    def test_p7_other_refusals(self):
        project = self.base("menu")
        series = self.series("tet")
        watch = ["foo:LOAD", "uy:LOAD, uy:LOAD", "reaction:LOAD"]
        percents = ["nan", "0", "100", "1e1", "abc"]
        text = self.menu(project, CREATE, "6,5,4", "", *watch, "uy:LOAD", *percents, "/q", "b",
                         series=series)
        expected = []
        for answer in watch:
            try:
                items = convergence.parse_watch([answer])
                convergence.watch_plan(run_layout.run_root(project, RUN), "proj/r1", items)
            except convergence.StudyRefused as exc:
                expected.append(tail(exc))
        for answer in percents:
            with self.assertRaises(convergence.StudyRefused) as caught:
                convergence.allowable_change(answer, "the --watch item", f"uy:LOAD@{answer}")
            expected.append(tail(caught.exception))
        self.assertEqual(len(expected), 8)
        self.assertIn("reaction:LOAD", expected[2])
        for line in expected:
            self.assertEqual(text.count(line + "\n"), 1, line)
        self.assertEqual(text.count(QUESTION), 4)
        self.assertEqual(text.count("  Allowable change of uy:LOAD in percent"), 6)
        self.no_study(project, series)


class StepBack(Workspace):
    """P15 (A4, C-2): /b goes to the question just before, which offers its earlier answer."""

    def test_p15_a_fresh_study(self):
        project = self.base("menu")
        text = self.menu(project, CREATE, "6,5,4", "", "/b", "/b", "", "", "uy:LOAD, reaction:FIXED",
                         "", "/b", "", "1.5", "b", series=self.series("tet"))
        self.assertIn("  Enter = 6,5,4 (your earlier answer)\n", text)
        self.assertEqual(joined(text).count(DEFAULTS), 3)
        self.assertEqual(text.count("  Allowable change of uy:LOAD in percent"), 2)
        self.assertNotIn(CANCELLED, text)
        twin = self.twin("tet", ["--sizes", "6,5,4", "--watch", "uy:LOAD", "--watch",
                                 "reaction:FIXED@1.5"])
        self.assertSameStudy(project, twin)

    def test_p15_a_stored_study_steps_back_to_the_re_solve_question(self):
        project = self.stored("menu")
        series = self.series("tet")
        self.menu(project, CREATE, "4,3", "y", "/b", "", "", "", "b", series=series)
        asked = [p for p in self.prompts if "Re-solve" in p]
        self.assertEqual(asked, [
            "  This run already has a 4mm result. Re-solve and overwrite it? [y/N] > ",
            "  This run already has a 4mm result. Re-solve and overwrite it? [Y/n] > "])
        self.assertEqual(series.solves(), [4.0, 3.0])

    def test_earlier_answers_offered_at_the_watch_and_limits_questions(self):
        project = self.base("menu")
        text = self.menu(project, CREATE, "6,5,4", "disp=1.5", "mises:MID", "/b", "/b", "", "", "",
                         "b", series=self.series("tet"))
        screen = joined(text)
        self.assertIn("  Enter = disp=1.5 (your earlier answer); type keep to keep them, or type new "
                      "ones:\n", screen)
        self.assertIn("Enter = mises:MID (your earlier answer); type none for nothing more.\n", screen)
        twin = self.twin("tet", ["--sizes", "6,5,4", "--watch", "mises:MID", "--allow", "disp=1.5"])
        self.assertSameStudy(project, twin)


class Entries(Workspace):
    """P9: 'Watch another quantity (no solve)' stands third, only with a record that holds points."""

    def test_p9(self):
        first = ["Add mesh sizes to study"] + (["Add mesh sizes in the background"] if OFFERED else [])
        rest = ["Delete study", "View results", "View individual result"]
        # G6.5.3.b: "Refine until settled" (and its background twin) third on a screen with no
        # study, last on a screen with one
        refine = ["Refine until settled"] + (["Refine until settled in the background"] if OFFERED else [])
        self.assertEqual(entries(self.menu(self.base("none"), "b")), first + refine)
        no_points = {"sizes": [{"run_name": run_layout.child_ref(RUN, 5), "size": 5}]}
        self.assertEqual(entries(self.menu(self.root / "proj", "b", manifest=no_points)),
                         first + rest + refine)
        with_points = g653a.record_of(*g653a.tet_points())
        self.assertEqual(entries(self.menu(self.root / "proj", "b", manifest=with_points)),
                         first + ["Watch another quantity (no solve)"] + rest + refine)


@unittest.skipUnless(OFFERED, "a background job needs a POSIX process group")
class Background(Workspace):
    """P3, P3-HEX: the job's words and the study those words make, against the twin."""

    JOB = "job-20261229-150000-abcdef"

    def start(self, project, *answers) -> tuple[str, list]:
        sent = []

        def command(door, words, give_body=False):
            sent.append((door, list(words)))
            return job_json.build_body(door, job_json.STARTED, "started", project="proj", run=RUN,
                                       job=self.JOB)

        def state(_project, _run):
            return {"status": job_json.RUNNING, "job": self.JOB} if sent else None

        with mock.patch.object(cli, "job_command", command), \
                mock.patch.object(cli, "job_state", state), \
                mock.patch.object(cli, "print_busy_line", lambda *a: False), \
                mock.patch.object(cli, "STUDY_START_WAIT_S", 0.0):
            text = self.menu(project, BACKGROUND, *answers)
        studies = [words for door, words in sent if door == "start-study"]
        self.assertEqual(len(studies), 1, text)
        self.assertEqual(studies[0][:2], ["proj", RUN])
        return text, studies[0][2:]

    def check(self, case: str):
        sizes = CASES[case][0]
        project = self.base("menu")
        text, words = self.start(project, sizes, "", "uy:LOAD, reaction:FIXED", "", "1.5")
        self.assertEqual(words, [f"--sizes={sizes}", "--watch=uy:LOAD", "--watch=reaction:FIXED@1.5"])
        self.assertIn(f"\n  Started in the background: convergence study, sizes {sizes}; watching "
                      f"uy:LOAD, reaction:FIXED@1.5. It keeps running when the menu is closed.", text)
        body = g652a.json_door(project, RUN, words, self.series(case))   # what the job's study runs
        self.assertEqual(body["status"], "ok", body["message"])
        twin = self.twin(case, ["--sizes", sizes, "--watch", "uy:LOAD", "--watch", "reaction:FIXED@1.5"])
        self.assertSameStudy(project, twin)

    def test_p3_tet(self):
        self.check("tet")

    def test_p3_hex(self):
        self.check("hex")

    def test_sizes_alone_is_the_one_word_of_before(self):
        text, words = self.start(self.base("menu"), "6,5,4", "", "")
        self.assertEqual(words, ["--sizes=6,5,4"])
        self.assertIn('\n  Started in the background: convergence study, sizes 6,5,4. It keeps running '
                      'when the menu is closed. To see how far it is: "Follow the background '
                      'study".\n', text)

    def test_a_new_quantity_is_named_before_the_job_starts(self):
        project = self.stored("menu", words=["--allow", "stress=3"])
        text, words = self.start(project, "3", "", "mises:MID", "")
        self.assertEqual(words, ["--sizes=3", "--watch=mises:MID", "--allow=disp=2",
                                 "--allow=stress=3"])
        line = ("  mises:MID is new to this study: the sizes already solved (6, 5, 4 mm) get no value "
                "of it from this job. Choose 'Watch another quantity' when the job has ended (no "
                "solve).")
        screen = joined(text)
        self.assertEqual(screen.count(line + "\n"), 1)
        self.assertLess(screen.index(line), screen.index("Starting the background study"))


class Words(unittest.TestCase):
    """The percent word of a stored limit is read back as exactly that limit (N-2)."""

    def test_percent_word(self):
        for fraction, text in ((0.015, "1.5"), (0.02, "2"), (0.03, "3"), (0.1, "10"), (0.0123, "1.23")):
            self.assertEqual(cli._percent_word(fraction), text)
        # every limit the study stores was read by allowable_change from a typed percent
        for typed_text in ("12.3456789012345", "33.333333333333333", "0.07", "1.10"):
            fraction = convergence.allowable_change(typed_text, "", "")
            word = cli._percent_word(fraction)
            self.assertEqual(convergence.allowable_change(word, "", ""), fraction, word)
        # a fraction that no percent text gives back exactly is refused, never rounded
        with self.assertRaises(cli.PipelineError):
            cli._percent_word(1 / 3)


if __name__ == "__main__":
    unittest.main()
