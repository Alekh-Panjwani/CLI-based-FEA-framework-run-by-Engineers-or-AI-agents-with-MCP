"""
G6.5.3.a: the verdict block of the menu's Mesh Convergence screen (cli.convergence_menu;
tools/convergence.py: study_verdict_lines, last_refinement).

Each time the screen is shown with a stored study whose record holds points, a block above the
title gives the largest displacement and the peak stress, each by displacement_verdict /
stress_verdict (the decision of `fea converge` and its --json) under the limits the record stores
or the two PROVISIONAL defaults, and one line per stored watched quantity (watch_verdict_line).
The expected lines are the hand values of the leaf's plan, written out below (the first check);
the words, percents and sizes of --json on a twin project are the second check.

NO mesher and NO solver. The size runs are stand-ins (Series) that give a closed per-size table:
the largest displacement and the peak stress at node 17, the values of the watched tag MID at
node 8; a size that is not in the table raises (fail closed). The mesh build doors, run.run, the
base run's mesh state, the hex geometry reader and the STEP lookup are replaced as in
tests/test_converge_watch_g652a.py, whose base run (make_base) is used. With clean=True the clean
peak stress (which needs the mesh's coordinates) is replaced by the peak of the size run's results,
with no node on a boundary condition. Hand-made records reach the screen with
cli._convergence_manifest replaced; View results runs nothing (cli.execute is a recorder).

Run with:
    python -m unittest tests.test_menu_verdict_g653a -v
"""

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import cli
from core import prompts, run_layout
from core.logging_setup import PipelineError
from tests import test_converge_watch_g652a as g652a
from tests._scripted import typed
from tools import convergence

HINT = "/b back      /q quit"
RUN = "r1"
TITLE = "Mesh Convergence  -  proj / r1"
SETS = {"FIXED": (1, 2, 3), "LOAD": (4, 5, 6), "MID": (7, 8, 9)}
CONFIG = ('MATERIAL = "ss304"\n'
          'CONSTRAINTS = [{"target": "FIXED", "dof": [1, 2, 3]}]\n'
          'LOADS = [{"target": "LOAD", "type": "force", "vector": [0.0, -500.0, 0.0]}]\n')
NODE_COUNT, PEAK_NODE, MID_NODE = 18, 17, 8
# "View results" on a screen with a study whose record holds points: one lower since G6.5.3.c
# ("Watch another quantity (no solve)" stands third)
VIEW = "5" if cli.background_run_offered() else "4"
WORDS = {"converged": "CONVERGED", "not_settled": "NOT SETTLED",
         "not_established": "CONVERGENCE NOT ESTABLISHED", None: "no verdict"}

# The per-size tables of the hand values: size (mm) -> (largest displacement mm, peak stress MPa)
P1 = {6: (3.800, 100.0), 5: (3.900, 110.0), 4: (3.950, 118.0)}
P2 = {5: (3.60, 200.0), 3.33: (3.90, 204.0), 2.5: (3.96, 205.0)}        # 80x4x4, 120x6x6, 160x8x8
P2B = {5: (3.60, 200.0), 3.33: (3.90, 204.0), 3: (3.96, 205.0)}         # 80x4x4, 120x6x6, 133x6x6
P3 = {6: (3.70, 100.0), 5: (3.80, 104.0), 4: (3.866, 108.0)}
P3_MID = {6: (2.0, 50.0), 5: (2.1, 52.0), 4: (2.12, 53.0)}              # the tag MID: (disp, mises)
P4 = {6: (3.0, 100.0), 5: (3.5, 101.0), 4: (3.8, 102.0)}

HEAD_TET = "  Verdict of this study (3 sizes: 6, 5, 4 mm):"
HEAD_HEX = "  Verdict of this study (3 sizes: 5, 3.33, 2.5 mm):"
HEAD_HEX_B = "  Verdict of this study (3 sizes: 5, 3.33, 3 mm):"
NOT_FOUND = (" Where the peak sits was not found: on a boundary condition it never settles; in "
             "open material, refine further and repeat.")
DISP_P1 = ("    Largest displacement: CONVERGED: the last refinement (5 -> 4 mm) moved it by 1.28%, "
           "within the 2% limit (provisional default).")
STRESS_P1 = ("    Peak stress: NOT SETTLED: the last refinement (5 -> 4 mm) moved it by 7.27%, above "
             "the 5% limit (provisional default).")
STRESS_P1_UNKNOWN = STRESS_P1 + NOT_FOUND
STRESS_P1_OPEN = STRESS_P1 + " Refine further and repeat."
STRESS_P6 = STRESS_P1 + (" The peak sits on FIX, which carries a boundary condition: a peak there "
                         "never settles, so refining will not help; read the stress away from FIX.")
DISP_P2 = ("    Largest displacement: CONVERGED: the last refinement (3.33 -> 2.5 mm) moved it by "
           "1.54%, within the 2% limit (provisional default).")
STRESS_P2 = ("    Peak stress: CONVERGED: the last refinement (3.33 -> 2.5 mm) moved it by 0.49%, "
             "within the 5% limit (provisional default).")
NOT_ALL = (", but did not refine all three directions. Add a size whose mesh refines all three "
           "directions.")
DISP_P2B = ("    Largest displacement: CONVERGENCE NOT ESTABLISHED: the last refinement (3.33 -> 3 mm) "
            "moved it by 1.54%, within the 2% limit (provisional default)" + NOT_ALL)
STRESS_P2B = ("    Peak stress: CONVERGENCE NOT ESTABLISHED: the last refinement (3.33 -> 3 mm) moved "
              "it by 0.49%, within the 5% limit (provisional default)" + NOT_ALL)
DISP_P3 = ("    Largest displacement: NOT SETTLED: the last refinement (5 -> 4 mm) moved it by 1.74%, "
           "above the 1.5% limit. Refine further and repeat.")
STRESS_P3 = ("    Peak stress: NOT SETTLED: the last refinement (5 -> 4 mm) moved it by 3.85%, above "
             "the 3% limit." + NOT_FOUND)
WATCH_P3 = ["    disp:MID: CONVERGED: the last refinement (5 -> 4 mm) moved it by 0.95%, within the "
            "2% limit.",
            "    mises:MID: CONVERGED: the last refinement (5 -> 4 mm) moved it by 1.92%, within the "
            "5% limit."]
DISP_P4 = ("    Largest displacement: NOT SETTLED: the last refinement (5 -> 4 mm) moved it by 8.57%, "
           "above the 2% limit (provisional default). Refine further and repeat.")
STRESS_P4 = ("    Peak stress: CONVERGED: the last refinement (5 -> 4 mm) moved it by 0.99%, within "
             "the 5% limit (provisional default).")
BAD_LIMIT = ("  The study manifest holds displacement_limit 5, which is not a fraction above 0 and "
             "below 1; the verdict cannot be given.")


class Series:
    """The stand-ins of one study: `table` gives each size its largest displacement and peak
    stress, `mid` the values of the tag MID (displacement, mises); a size that is not in the table
    raises. clean=True: the clean peak stress is the peak of the size run's results with no node
    on a boundary condition (peak_on_boundaries []); else the study takes the raw peak
    (peak_on_boundaries null), as the stand-in results hold no coordinates."""

    def __init__(self, table, mesher="tet", clean=False, mid=None):
        self.table = {float(size): values for size, values in table.items()}
        self.mid = {float(size): values for size, values in (mid or {}).items()}
        self.mesher, self.clean = mesher, clean
        self.calls: list[tuple] = []

    def _size(self, run_name: str) -> float:
        size = run_layout.child_size(run_name)
        if size not in self.table:
            raise AssertionError(f"stand-in: no size run {run_name} is planned")
        return size

    def solve(self, project_dir, run_name, export_vtu=True, verbose=False, quiet=False):
        size = self._size(run_name)
        self.calls.append(("solve", size))
        disp, stress = self.table[size]
        mid_disp, mid_mises = self.mid.get(size, (1.0, 10.0))
        vectors = np.zeros((NODE_COUNT, 3))
        vectors[:, 1] = -0.01
        vectors[PEAK_NODE - 1, 1] = -disp
        vectors[MID_NODE - 1, 1] = -mid_disp
        mises = np.full(NODE_COUNT, 1.0)
        mises[PEAK_NODE - 1] = stress
        mises[MID_NODE - 1] = mid_mises
        results = run_layout.results_dir(run_layout.run_root(Path(project_dir), run_name))
        g652a.write_results(results, np.arange(1, NODE_COUNT + 1), vectors, mises,
                            g652a.deck_text(lambda k: k, SETS),
                            run_layout.jobname(project_dir, run_name))
        return 0

    def tet(self, project_dir, run_name, mesher, size, *args, **kwargs):
        if self.mesher != "tet" or mesher != "tet" or float(size) != self._size(run_name):
            raise AssertionError(f"stand-in: no tet build of {run_name} at {size} is planned")
        self.calls.append(("tet", float(size)))

    def hex(self, project_dir, run_name, along, across_a, across_b, tag_a, tag_b):
        if self.mesher != "hex" or (tag_a, tag_b) != (1, 2):
            raise AssertionError(f"stand-in: no hex build of {run_name} is planned")
        self.calls.append(("hex", self._size(run_name), [along, across_a, across_b]))

    def geometry(self, step_path):
        if self.mesher != "hex":
            raise AssertionError("stand-in: no geometry read is planned")
        return dict(g652a.BEAM)

    def step(self, project_dir, run_name):
        if self.mesher != "hex":
            raise AssertionError("stand-in: no STEP lookup is planned")
        return {"step_path": Path("beam.step")}

    @staticmethod
    def clean_peak(run_dir, results_dir, element_size):
        mises = np.load(run_layout.parsed_results_file(results_dir))["mises"]
        return {"all_excluded": False, "peak_clean": float(np.max(mises)),
                "peak_clean_node": PEAK_NODE}

    @contextlib.contextmanager
    def active(self):
        state = g652a.HEX_STATE if self.mesher == "hex" else g652a.TET_STATE
        with contextlib.ExitStack() as stack:
            for patcher in (
                    mock.patch("run.run", self.solve),
                    mock.patch("tools.mesh_menu.build_run_mesh", self.tet),
                    mock.patch("tools.mesh_menu.build_run_hex_mesh", self.hex),
                    mock.patch("meshing.mesh_sizing.hex_geometry", self.geometry),
                    mock.patch("meshing.mesh_state.current_fingerprint_for_run", self.step),
                    mock.patch("meshing.mesh_run_state.load_state", return_value=dict(state)),
                    mock.patch.object(g652a.policy, "installed_ram_bytes",
                                      return_value=16 * g652a.GIB),
                    mock.patch("core.logging_setup.setup_logging")):
                stack.enter_context(patcher)
            if self.clean:
                stack.enter_context(mock.patch.object(convergence, "_clean_peak_stress",
                                                      self.clean_peak))
            yield self

    def solves(self) -> list[float]:
        return [call[1] for call in self.calls if call[0] == "solve"]


def blocks(text: str) -> list[list[str]]:
    """Every verdict block of a screen capture, in order, each as its logical lines: a line joined
    to its continuation lines (6 spaces) by one space."""
    found = []
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if not line.startswith("  Verdict of this study ("):
            continue
        block: list[str] = []
        for item in lines[index:]:
            if not item.strip():
                break
            if item.startswith(" " * 6) and block:
                block[-1] += " " + item.strip()
            else:
                block.append(item)
        found.append(block)
    return found


def raw_block_lines(text: str) -> list[str]:
    """The printed lines of every verdict block (not joined)."""
    raw, inside = [], False
    for line in text.split("\n"):
        if line.startswith("  Verdict of this study ("):
            inside = True
        elif not line.strip():
            inside = False
        if inside:
            raw.append(line)
    return raw


def word_of(line: str) -> str:
    """The verdict words of a block line: the text between its quantity and the next colon."""
    return line.split(": ", 1)[1].split(":", 1)[0]


def point(size, disp, stress, on_boundaries=None, divisions=None) -> dict:
    """A hand-made record of one size."""
    made = {"element_size": float(size), "run_name": run_layout.child_ref(RUN, size), "nodes": 100,
            "max_displacement": disp, "peak_mises": stress,
            "peak_node": PEAK_NODE if stress is not None else None,
            "peak_on_boundaries": on_boundaries}
    if divisions is not None:
        made.update(mesher_type="hex", divisions=list(divisions))
    return made


def record_of(*points, **keys) -> dict:
    """A hand-made study record (the dict of read_study_record)."""
    return {"records": list(points),
            "sizes": [{"size": p["element_size"], "run_name": p["run_name"]} for p in points],
            "plots": {}, **keys}


def tet_points(disp=(3.8, 3.9, 3.95), stress=(100.0, 110.0, 118.0), on_boundaries=None):
    return [point(size, d, s, on_boundaries) for size, d, s in zip((6, 5, 4), disp, stress)]


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls: list[tuple] = []

    def base(self, name: str) -> Path:
        """A fresh solved-looking base run r1 of the project <root>/<name>/proj."""
        return g652a.make_base(self.root / name, RUN, CONFIG, sets=SETS)

    def menu(self, project: Path, *answers: str, series: Series | None = None,
             manifest: dict | None = None) -> str:
        """Drive cli.convergence_menu of `project` with typed answers; the screen text."""
        def record(script, arguments):
            self.calls.append((script, list(arguments)))
            return 0

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(cli, "PROJECTS_DIR", project.parent))
            stack.enter_context(mock.patch.object(prompts, "stdin_is_terminal", lambda: False))
            stack.enter_context(mock.patch.object(cli, "execute", record))
            if manifest is not None:
                stack.enter_context(mock.patch.object(cli, "_convergence_manifest",
                                                      lambda p, r: manifest))
            if series is not None:
                stack.enter_context(series.active())
            _, out = stack.enter_context(typed(*answers))
            cli.convergence_menu(project.name, RUN)
        return out.getvalue()

    def assertPrinted(self, text: str):
        """Every printed line of a block is at most 90 columns; a continuation line is indented
        6 spaces and a first line 2 (the head) or 4."""
        for line in raw_block_lines(text):
            self.assertLessEqual(len(line), convergence.VERDICT_WIDTH, line)
            indent = len(line) - len(line.lstrip(" "))
            self.assertIn(indent, (2, 4, 6), line)

    def assertSameAsJson(self, block: list[str], body: dict):
        """The second check: the words of the two lines equal --json's verdicts, and each printed
        percent and pair of sizes is the change between the records --json holds. G6.5.2.b2: where
        the older value of the pair is 0, --json gives null with the reason zero_value and the line
        names the size of that zero (no division); elsewhere --json has no reason key."""
        self.assertEqual(body["status"], "ok", body["message"])
        self.assertEqual(word_of(block[1]), WORDS[body["displacement_verdict"]])
        self.assertEqual(word_of(block[2]), WORDS[body["stress_verdict"]])
        records = body["manifest"]["records"]
        stressed = [r for r in records if r.get("peak_mises") is not None]
        for line, key, (older, newer, field) in (
                (block[1], "displacement_verdict", (records[-2], records[-1], "max_displacement")),
                (block[2], "stress_verdict", (stressed[-2], stressed[-1], "peak_mises"))):
            if older[field] == 0:
                self.assertEqual((body[key], body.get(f"{key}_reason")), (None, "zero_value"))
                self.assertIn(f"no verdict: its value at {older['element_size']:g} mm is zero", line)
                continue
            self.assertNotIn(f"{key}_reason", body)
            change = abs((newer[field] - older[field]) / older[field])
            self.assertIn(f"({older['element_size']:g} -> {newer['element_size']:g} mm) moved it by "
                          f"{change:.2%}", line)


class AfterAStudy(Workspace):
    """P1, P2, P2b, P4: "Add mesh sizes to study" on a fresh base; the screen that follows holds
    the block (one of each line), equal to the hand values and to --json of a twin project."""

    def study(self, table, sizes: str, expected: list[str], mesher="tet", clean=False):
        project = self.base("menu")
        series = Series(table, mesher, clean)
        # G6.5.3.c: Enter at the limits question and at the watch question after the sizes
        text = self.menu(project, "1", sizes, "", "", "b", series=series)
        self.assertEqual(series.solves(), sorted((float(s) for s in table), reverse=True))
        self.assertEqual(text.count("Largest displacement:"), 1, text)
        self.assertEqual(text.count("Peak stress:"), 1, text)
        self.assertEqual(blocks(text), [expected])
        self.assertPrinted(text)
        # the block stands above the title of the screen that follows the study
        self.assertLess(text.index(expected[0]), text.rindex(TITLE))
        body = g652a.json_door(self.base("twin"), RUN, ["--sizes", sizes],
                               Series(table, mesher, clean))
        self.assertSameAsJson(expected, body)
        return text, body

    def test_p1_tet_raw_peak(self):
        self.study(P1, "6,5,4", [HEAD_TET, DISP_P1, STRESS_P1_UNKNOWN])

    def test_p1_tet_peak_in_open_material(self):
        _, body = self.study(P1, "6,5,4", [HEAD_TET, DISP_P1, STRESS_P1_OPEN], clean=True)
        self.assertEqual(body["manifest"]["records"][-1]["peak_on_boundaries"], [])

    def test_p2_hex_refined_in_all_three_directions(self):
        _, body = self.study(P2, "5,3.33,2.5", [HEAD_HEX, DISP_P2, STRESS_P2], mesher="hex")
        self.assertEqual([r["divisions"] for r in body["manifest"]["records"]],
                         [[80, 4, 4], [120, 6, 6], [160, 8, 8]])

    def test_p2b_hex_last_step_along_the_length_only(self):
        _, body = self.study(P2B, "5,3.33,3", [HEAD_HEX_B, DISP_P2B, STRESS_P2B], mesher="hex")
        self.assertEqual([r["divisions"] for r in body["manifest"]["records"]],
                         [[80, 4, 4], [120, 6, 6], [133, 6, 6]])
        self.assertEqual((body["displacement_verdict"], body["stress_verdict"]),
                         ("not_established", "not_established"))

    def test_p4_a_change_above_the_limit_is_not_settled(self):
        text, _ = self.study(P4, "6,5,4", [HEAD_TET, DISP_P4, STRESS_P4])
        self.assertIn("Refine further and repeat.", blocks(text)[0][1])


class ViewResults(Workspace):
    """P3, P5, P5z, P6, P7: the screen of a stored study, before and after View results."""

    def test_p3_stored_study_with_two_watched_quantities_and_allow(self):
        project = self.base("p3")
        body = g652a.json_door(project, RUN, ["--sizes", "6,5,4", "--watch", "disp:MID,mises:MID",
                                              "--allow", "disp=1.5,stress=3"],
                               Series(P3, mid=P3_MID))
        self.assertEqual((body["manifest"]["displacement_limit"], body["manifest"]["stress_limit"]),
                         (0.015, 0.03))
        text = self.menu(project, VIEW, "b")
        self.assertEqual(self.calls[-1][0], "view.py")
        self.assertIn("--report-only", self.calls[-1][1])
        expected = [HEAD_TET, DISP_P3, STRESS_P3, *WATCH_P3]
        self.assertEqual(blocks(text), [expected, expected])     # before and after View results
        self.assertEqual(expected[3:], ["    " + convergence.watch_verdict_line(entry)
                                        for entry in body["watched"]])
        self.assertSameAsJson(expected, body)
        self.assertNotIn("provisional default", "".join(expected[1:3]))
        self.assertPrinted(text)
        self.assertEqual(text.count(HINT), 2)

    def test_p5_stress_pairs_and_no_verdicts(self):
        cases = (((100.0, None, 103.0),
                  "    Peak stress: CONVERGED: the last refinement (6 -> 4 mm) moved it by 3.00%, "
                  "within the 5% limit (provisional default)."),
                 ((100.0, 104.0, None),
                  "    Peak stress: no verdict: the finest size (4 mm) has no peak stress."),
                 ((None, None, 103.0),
                  "    Peak stress: no verdict: fewer than two sizes have a peak stress."))
        for stress, line in cases:
            with self.subTest(stress=stress):
                manifest = record_of(*tet_points(stress=stress))
                text = self.menu(self.root / "proj", VIEW, "b", manifest=manifest)
                self.assertEqual(blocks(text), [[HEAD_TET, DISP_P1, line]] * 2)
                self.assertNotIn("Traceback", text)

    def test_p5z_an_older_value_of_zero_gives_no_verdict(self):
        manifest = record_of(*tet_points(disp=(3.0, 0.0, 3.9), stress=(100.0, 0.0, 103.0)))
        text = self.menu(self.root / "proj", "b", manifest=manifest)
        self.assertEqual(blocks(text), [[
            HEAD_TET,
            "    Largest displacement: no verdict: its value at 5 mm is zero, so no relative change "
            "can be taken.",
            "    Peak stress: no verdict: its value at 5 mm is zero, so no relative change can be "
            "taken."]])
        self.assertNotIn("%", "".join(blocks(text)[0]))

    def test_p6_a_peak_on_a_boundary_condition(self):
        manifest = record_of(*tet_points(on_boundaries=["FIX"]))
        text = self.menu(self.root / "proj", "b", manifest=manifest)
        self.assertEqual(blocks(text), [[HEAD_TET, DISP_P1, STRESS_P6]])
        self.assertNotIn("Refine further", blocks(text)[0][2])

    def test_p7_a_dropped_point(self):
        points = tet_points()
        manifest = record_of(points[0], points[2], plots=None, watched=None,
                             replaced_not_completed=[5.0])
        text = self.menu(self.root / "proj", VIEW, "b", manifest=manifest)
        replaced = convergence.replaced_line([5.0], True)
        self.assertEqual(text.count(replaced), 2)
        self.assertEqual(blocks(text), [[
            "  Verdict of this study (2 sizes: 6, 4 mm):",
            "    Largest displacement: NOT SETTLED: the last refinement (6 -> 4 mm) moved it by "
            "3.95%, above the 2% limit (provisional default). Refine further and repeat.",
            "    Peak stress: NOT SETTLED: the last refinement (6 -> 4 mm) moved it by 18.00%, above "
            "the 5% limit (provisional default)." + NOT_FOUND]] * 2)
        self.assertLess(text.index(replaced), text.index("  Verdict of this study"))
        self.assertNotIn("Traceback", text)

    def test_p7_a_bad_stored_limit_prints_one_line_and_the_screen_comes_back(self):
        manifest = record_of(*tet_points(), displacement_limit=5)
        text = self.menu(self.root / "proj", VIEW, "b", manifest=manifest)
        self.assertEqual(text.count(BAD_LIMIT), 2)
        self.assertEqual(text.count(TITLE), 2)
        self.assertEqual(self.calls[-1][0], "view.py")
        self.assertEqual(blocks(text), [])
        self.assertLess(text.index(BAD_LIMIT), text.index(TITLE))


class NoStudy(Workspace):
    """P9: no block without a study, or with a record that holds no points."""

    def test_no_study(self):
        text = self.menu(self.base("none"), "b")
        self.assertNotIn("Verdict of this study", text)
        self.assertEqual(text.count(HINT), 1)
        self.assertEqual(text.count(TITLE), 1)
        self.assertTrue(text.startswith("\n" + TITLE + "\n"), text[:80])

    def test_a_record_without_points(self):
        for manifest in ({"sizes": [{"run_name": run_layout.child_ref(RUN, 5), "size": 5}]},
                         {"records": [], "sizes": []}):
            with self.subTest(manifest=manifest):
                text = self.menu(self.root / "proj", "b", manifest=manifest)
                self.assertNotIn("Verdict of this study", text)
                self.assertTrue(text.startswith("\n" + TITLE + "\n"), text[:80])


class Lines(unittest.TestCase):
    """study_verdict_lines and last_refinement on hand-made records (no disk)."""

    def test_no_record_no_points_no_block(self):
        for manifest in (None, {}, {"sizes": []}, {"records": []}, {"records": None}):
            self.assertEqual(convergence.study_verdict_lines(manifest), [], manifest)

    def test_one_size(self):
        lines = convergence.study_verdict_lines(record_of(point(6, 3.8, 100.0)))
        self.assertEqual(lines, [
            "  Verdict of this study (1 size: 6 mm):",
            "    Largest displacement: no verdict: fewer than two sizes are recorded.",
            "    Peak stress: no verdict: fewer than two sizes have a peak stress."])

    def test_wrapped_at_90_columns_and_joined_by_one_space(self):
        lines = convergence.study_verdict_lines(record_of(*tet_points(on_boundaries=["FIX"])))
        self.assertTrue(all(len(line) <= 90 for line in lines), lines)
        self.assertGreater(len(lines), 3)
        self.assertEqual(blocks("\n".join(lines) + "\n"), [[HEAD_TET, DISP_P1, STRESS_P6]])

    def test_a_stored_limit_equal_to_a_default_is_named_provisional(self):
        lines = blocks("\n".join(convergence.study_verdict_lines(
            record_of(*tet_points(), displacement_limit=0.02, stress_limit=0.06))) + "\n")[0]
        self.assertEqual(lines[1], DISP_P1)
        self.assertEqual(lines[2], "    Peak stress: NOT SETTLED: the last refinement (5 -> 4 mm) "
                                   "moved it by 7.27%, above the 6% limit." + NOT_FOUND)

    def test_a_bad_stored_limit_is_the_pipeline_error(self):
        with self.assertRaises(PipelineError) as caught:
            convergence.study_verdict_lines(record_of(*tet_points(), stress_limit=True))
        self.assertIn("stress_limit True", str(caught.exception))

    def test_watched_entries_in_stored_order_and_incomplete_ones(self):
        good = {"quantity": "uy:TIP", "kind": "uy", "tag": "TIP", "limit": 0.02, "unit": "mm",
                "verdict": "not_settled", "reason": None,
                "rows": [{"element_size": 5.0, "value": -3.5, "change": None},
                         {"element_size": 4.0, "value": -3.8, "change": 0.0857142857}]}
        manifest = record_of(*tet_points(), watched=[
            good, {"quantity": "mises:MID", "verdict": "converged"}, "not an entry",
            {"quantity": "disp:MID", "kind": "disp", "limit": 0.02, "verdict": "converged",
             "rows": [{"element_size": 4.0, "value": 1.0, "change": None}]}])
        lines = blocks("\n".join(convergence.study_verdict_lines(manifest)) + "\n")[0]
        self.assertEqual(lines[3:], [
            "    " + convergence.watch_verdict_line(good),
            "    mises:MID: no verdict: its stored entry is incomplete.",
            "    A watched quantity: no verdict: its stored entry is incomplete.",
            "    disp:MID: no verdict: its stored entry is incomplete."])
        self.assertEqual(lines[3], "    uy:TIP: NOT SETTLED: the last refinement (5 -> 4 mm) moved "
                                   "it by 8.57%, above the 2% limit. Refine further and repeat.")

    def test_watched_null_gives_no_watched_line(self):
        lines = convergence.study_verdict_lines(record_of(*tet_points(), watched=None))
        self.assertEqual(blocks("\n".join(lines) + "\n"), [[HEAD_TET, DISP_P1, STRESS_P1_UNKNOWN]])

    def test_last_refinement_pairs(self):
        records = tet_points(stress=(100.0, None, 103.0))
        change, older, newer = convergence.last_refinement(records, convergence.FIELD_DISPLACEMENT)
        self.assertEqual((older["element_size"], newer["element_size"]), (5.0, 4.0))
        self.assertAlmostEqual(change, 0.05 / 3.9)
        change, older, newer = convergence.last_refinement(records, convergence.FIELD_STRESS)
        self.assertEqual((older["element_size"], newer["element_size"]), (6.0, 4.0))
        self.assertAlmostEqual(change, 0.03)
        self.assertIsNone(convergence.last_refinement(records[:1], convergence.FIELD_DISPLACEMENT))
        self.assertIsNone(convergence.last_refinement(tet_points(stress=(1.0, 2.0, None)),
                                                      convergence.FIELD_STRESS))
        self.assertIsNone(convergence.last_refinement(tet_points(stress=(None, None, 2.0)),
                                                      convergence.FIELD_STRESS))
        zero = tet_points(disp=(3.0, 0.0, 3.9), stress=(100.0, 0.0, 103.0))
        for field in (convergence.FIELD_DISPLACEMENT, convergence.FIELD_STRESS):
            self.assertIsNone(convergence.last_refinement(zero, field)[0])

    def test_the_decision_gives_no_verdict_for_an_older_value_of_zero(self):
        # G6.5.2.b2: the decision withholds the word too (it read "converged" before), so the
        # block and `fea converge` agree.
        zero = tet_points(disp=(3.0, 0.0, 3.9), stress=(100.0, 0.0, 103.0))
        self.assertIsNone(convergence.displacement_verdict(zero))
        self.assertIsNone(convergence.stress_verdict(zero))

    def test_hex_not_established_and_words(self):
        points = [point(5, 3.6, 200.0, [], (80, 4, 4)), point(3.33, 3.9, 204.0, [], (120, 6, 6)),
                  point(3, 3.96, 205.0, [], (133, 6, 6))]
        lines = blocks("\n".join(convergence.study_verdict_lines(record_of(*points))) + "\n")[0]
        self.assertEqual(lines, [HEAD_HEX_B, DISP_P2B, STRESS_P2B])


if __name__ == "__main__":
    unittest.main()
