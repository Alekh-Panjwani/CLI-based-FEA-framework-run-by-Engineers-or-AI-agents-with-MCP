"""
G6.5.2.d: `fea converge <project> <run> --watch KIND:TAG[,...] [--allow ...] [--json]` with NO
--sizes adds watched quantities to a finished study from the stored results and solver input of
its recorded size runs: nothing is meshed or solved (tools/convergence.py: add_watched_quantities,
merged_watch_items, _unusable_cause, ADD_CAUSES; core/study_json.py: added_from_stored).

NO mesher and NO solver. The fail-closed stand-ins of tests/test_converge_watch_g652a.py make the
STORED study (three builds and three solves through the stand-ins); the call log is then cleared,
and every add call must leave it empty: no mesh build, no solve, no hex geometry read and no STEP
lookup (U1). Each case makes a fresh stored study of its own; a TWIN is a study made from the start
with the same --sizes and the whole watched list after the add call, in a second folder.

Units of PLAN.md (G6.5.2.d): U1 spies, U2 each refusal cause, U3 KEEP order and limits, U4 a
quantity given again, U5 limits carried and replaced (by the verdict word), U6 created_at, U7 the
usage refusals, U8 the 'earlier call' nulls filled, U9 a stored mises guarded beside an added one.

Run with:
    python -m unittest tests.test_converge_add_watch_g652d -v
"""

import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout, run_lock, study_json
from tests import test_converge_watch_g652a as g652a
from tools import convergence

R_TET, R_HEX = g652a.R_TET, g652a.R_HEX
STUDIES = g652a.STUDIES
EXPECTED = g652a.EXPECTED
NJ, TC = g652a.NJ, g652a.TC


class Spy(g652a.Standins):
    """The stand-ins of g652a with the STEP lookup written to the call log too."""

    def step(self, project_dir, run_name):
        self.calls.append(("step", run_name))
        return super().step(project_dir, run_name)


def normalised(manifest: dict) -> dict:
    """The manifest with its two time stamps replaced (N1); nothing else is changed."""
    manifest = copy.deepcopy(manifest)
    manifest["created_at"] = manifest["updated_at"] = "<T>"
    return manifest


def comparable(body: dict) -> dict:
    """The --json body without the two keys an add call may differ in (N5) and the times (N1)."""
    body = {key: value for key, value in body.items() if key not in ("added_from_stored", "hex_plan")}
    if body.get("manifest") is not None:
        body["manifest"] = normalised(body["manifest"])
    return body


def watch_words(watch) -> list[str]:
    words = []
    for text in watch:
        words += ["--watch", text]
    return words


class AddCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=g652a._scratch())
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.count = 0

    def folder(self, label: str) -> Path:
        self.count += 1
        return self.root / f"{label}{self.count}"

    def stored(self, name="TET", watch=(), extra=(), disp=None):
        """A fresh stored study (W1): (project, run, spy) with the call log cleared."""
        run, mesher, sizes = STUDIES[name]
        project = g652a.make_base(self.folder("w1_"), run)
        spy = Spy(sizes, mesher, disp=disp)
        body = g652a.json_door(project, run, ["--sizes", g652a.sizes_word(sizes),
                                              *watch_words(watch), *extra], spy)
        self.assertEqual((body["status"], body["exit_code"]), ("ok", 0), body["message"])
        spy.calls.clear()
        return project, run, spy

    def twin(self, name="TET", watch=(), extra=(), disp=None) -> dict:
        """The twin study (W2): the --json body of a study made from the start."""
        run, mesher, sizes = STUDIES[name]
        project = g652a.make_base(self.folder("w2_"), run)
        return g652a.json_door(project, run, ["--sizes", g652a.sizes_word(sizes),
                                              *watch_words(watch), *extra], Spy(sizes, mesher, disp=disp))

    def add(self, project, run, spy, words) -> dict:
        body = g652a.json_door(project, run, words, spy)
        self.assertEqual(spy.calls, [], "an add call met a mesh build, a solve or a geometry read")
        return body

    def manifest_file(self, project, run) -> Path:
        return run_layout.study_manifest_file(run_layout.run_root(project, run))

    def child(self, project, run, size) -> Path:
        return run_layout.run_root(project, run_layout.child_ref(run, size))


class U1NothingIsBuilt(AddCase):
    def check(self, name):
        project, run, spy = self.stored(name)
        body = self.add(project, run, spy, ["--watch", "disp:LOAD,uy:LOAD"])
        self.assertEqual((body["status"], body["exit_code"], body["message"]), ("ok", 0, ""))
        self.assertIs(body["added_from_stored"], True)
        self.assertNotIn("hex_plan", body)
        self.assertEqual(body["sizes"], list(STUDIES[name][2]))
        self.assertEqual(body["manifest"]["watched"], body["watched"])
        hex_b = name == "HEX-B"
        for entry in body["watched"]:
            values, changes, verdict, verdict_b, reason, _ = EXPECTED[entry["quantity"]]
            with self.subTest(study=name, quantity=entry["quantity"]):
                for row, value in zip(entry["rows"], values):
                    self.assertAlmostEqual(row["value"], value, delta=1e-9 * abs(value))
                self.assertEqual(entry["verdict"], verdict_b if hex_b else verdict)
                self.assertEqual(entry["limit"], 0.02)
        twin = self.twin(name, ["disp:LOAD,uy:LOAD"])
        self.assertEqual(comparable(body), comparable(twin))

    def test_tet(self):
        self.check("TET")

    def test_hex_a(self):
        self.check("HEX-A")

    def test_hex_b(self):
        self.check("HEX-B")

    def test_no_call_of_the_build_doors(self):
        project, run, spy = self.stored("HEX-A")
        with mock.patch("run.run") as solve, \
                mock.patch("tools.mesh_menu.build_run_mesh") as tet, \
                mock.patch("tools.mesh_menu.build_run_hex_mesh") as hexa, \
                mock.patch("meshing.mesh_sizing.hex_geometry") as geometry, \
                mock.patch("meshing.mesh_state.current_fingerprint_for_run") as step, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            outcome = convergence.add_watched_quantities(
                project, run, convergence.parse_watch(["disp:LOAD"]))
        self.assertTrue(outcome["added_from_stored"])
        for spied in (solve, tet, hexa, geometry, step):
            spied.assert_not_called()

    def test_the_human_report_is_the_twin_s(self):
        project, run, spy = self.stored("TET")
        out = io.StringIO()
        with spy.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = convergence.main([str(project), run, "--watch", g652a.WATCH])
        self.assertEqual((code, spy.calls), (0, []))
        twin = g652a.make_base(self.folder("w2_"), run)
        _, twin_text = g652a.human_door(twin, run, ["--sizes", "10,5,2.5", "--watch", g652a.WATCH],
                                        Spy((10.0, 5.0, 2.5)))
        text = out.getvalue()
        line = ("  Added from the stored results of 3 sizes (10, 5, 2.5 mm); nothing was meshed or "
                "solved.")
        self.assertIn(line + "\n", text)
        self.assertLess(text.index(line), text.index("  RESULT"))
        self.assertEqual(text[text.index("  RESULT"):], twin_text[twin_text.index("  RESULT"):])
        self.assertNotIn("Sizes to solve", text)


class U2StoredSizeUnusable(AddCase):
    """Each cause: refused naming the size, nothing written (every file under the base run
    unchanged by sha256), no lock left, no call."""

    def refused(self, damage, cause: str, size: float = 5.0, name: str = "TET"):
        project, run, spy = self.stored(name, ["disp:LOAD"])
        damage(project, run, size)
        base = run_layout.run_root(project, run)
        before = g652a.sha_tree(base)
        body = self.add(project, run, spy, ["--watch", "uy:LOAD"])
        self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
        self.assertTrue(body["message"].startswith(
            f"refused (stored_size_unusable, cause {cause}): the {size:g} mm size run of the study "
            f"of proj/{run} "), body["message"])
        self.assertEqual(g652a.sha_tree(base), before)
        self.assertFalse(run_layout.lock_file(base).exists())
        self.assertNotIn("added_from_stored", body)
        return body

    def test_no_folder(self):
        def damage(project, run, size):
            folder = self.child(project, run, size)
            folder.rename(self.root / "moved_away")
        self.refused(damage, "no_folder")

    def test_solve_failed(self):
        def damage(project, run, size):
            results = run_layout.results_dir(self.child(project, run, size))
            run_layout.solve_failed_file(results).write_text("stopped\n", encoding="utf-8")
        self.refused(damage, "solve_failed")

    def test_no_results(self):
        def damage(project, run, size):
            results = run_layout.results_dir(self.child(project, run, size))
            run_layout.parsed_results_file(results).unlink()
        self.refused(damage, "no_results")
        self.refused(damage, "no_results", 2.5, "HEX-A")

    def test_no_input(self):
        def damage(project, run, size):
            results = run_layout.results_dir(self.child(project, run, size))
            for deck in run_layout.inp_files(results):
                deck.unlink()
        self.refused(damage, "no_input", 10.0)
        self.refused(damage, "no_input", 20.0, "HEX-B")

    def test_two_inputs(self):
        def damage(project, run, size):
            results = run_layout.results_dir(self.child(project, run, size))
            run_layout.inp_file(results, "second").write_text("*NODE\n", encoding="utf-8")
        body = self.refused(damage, "no_input")
        self.assertIn("2 solver inputs", body["message"])

    def test_remade(self):
        def damage(project, run, size):
            record_path = run_layout.record_file(self.child(project, run, size))
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["created_at"] = "2999-01-01T00:00:00+00:00"
            record_path.write_text(json.dumps(record), encoding="utf-8")
        self.refused(damage, "remade")

    def test_config_changed(self):
        def damage(project, run, size):
            config = run_layout.config_file(self.child(project, run, size))
            config.write_text(config.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
        self.refused(damage, "config_changed")

    def test_locked(self):
        real = run_lock.refuse_if_locked
        held = {}

        def damage(project, run, size):
            held["folder"] = self.child(project, run, size)

        def refuse(folder):
            # Both paths resolved: the system's temporary folder can be reached through a link
            # (/var -> /private/var on macOS), so the two spellings of one folder must compare equal.
            target = held.get("folder")
            if target is not None and Path(folder).resolve() == Path(target).resolve():
                raise run_lock.RunLocked("The run is in use by another process (pid 1).")
            return real(folder)

        with mock.patch.object(run_lock, "refuse_if_locked", refuse):
            body = self.refused(damage, "locked")
        self.assertIn("pid 1", body["message"])

    def test_every_cause_word_is_listed(self):
        self.assertEqual(convergence.ADD_CAUSES, ("no_folder", "locked", "solve_failed", "no_results",
                                                  "no_input", "remade", "config_changed"))

    def test_the_read_side_would_have_dropped_it(self):
        # the refusal pre-empts the quiet drop of read_study_record (M1)
        project, run, spy = self.stored("TET", ["disp:LOAD"])
        run_layout.parsed_results_file(run_layout.results_dir(self.child(project, run, 5.0))).unlink()
        before = self.manifest_file(project, run).read_bytes()
        body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        self.assertEqual(body["status"], "refused")
        self.assertEqual(self.manifest_file(project, run).read_bytes(), before)
        self.assertNotIn(convergence.REPLACED_NOT_COMPLETED, json.loads(before))


class U3U4Keep(AddCase):
    def test_u3_stored_then_added_in_order_with_its_limit(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"])
        body = self.add(project, run, spy, ["--watch", "uy:LOAD@4"])
        disp, uy = body["watched"]
        self.assertEqual((disp["quantity"], disp["limit"], disp["verdict"]), ("disp:LOAD", 0.02, "converged"))
        self.assertEqual((uy["quantity"], uy["limit"], uy["verdict"]), ("uy:LOAD", 0.04, "converged"))
        self.assertEqual(comparable(body), comparable(self.twin("TET", ["disp:LOAD,uy:LOAD@4"])))

    def test_u4_a_quantity_given_again_takes_the_new_limit_in_its_place(self):
        project, run, spy = self.stored("TET", ["disp:LOAD,uy:LOAD@4"])
        body = self.add(project, run, spy, ["--watch", "disp:load@0.5"])
        disp, uy = body["watched"]
        self.assertEqual((disp["quantity"], disp["limit"], disp["verdict"]),
                         ("disp:LOAD", 0.005, "not_settled"))
        self.assertEqual((uy["quantity"], uy["limit"]), ("uy:LOAD", 0.04))
        self.assertEqual(comparable(body), comparable(self.twin("TET", ["disp:LOAD@0.5,uy:LOAD@4"])))

    def test_u4_given_again_without_pct_takes_the_default(self):
        project, run, spy = self.stored("TET", ["disp:LOAD@0.5"])
        body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        self.assertEqual([(e["quantity"], e["limit"]) for e in body["watched"]], [("disp:LOAD", 0.02)])
        self.assertEqual(comparable(body), comparable(self.twin("TET", ["disp:LOAD"])))

    def test_records_are_made_anew_never_merged(self):
        # A4 / MR-3: a later --sizes call replaced the list; the older record keeps an orphan key
        run, mesher, sizes = STUDIES["TET"]
        project = g652a.make_base(self.folder("w1_"), run)
        spy = Spy(sizes, mesher)
        g652a.json_door(project, run, ["--sizes", "10,5,2.5", "--watch", "disp:LOAD"], spy)
        g652a.json_door(project, run, ["--sizes", "2.5", "--watch", "uy:LOAD"], spy)
        stored = json.loads(self.manifest_file(project, run).read_text(encoding="utf-8"))
        self.assertIn("disp:LOAD", stored["records"][0]["watched_values"])   # the orphan, before
        spy.calls.clear()
        body = self.add(project, run, spy, ["--watch", "uz:LOAD"])
        self.assertEqual([e["quantity"] for e in body["watched"]], ["uy:LOAD", "uz:LOAD"])
        for record in body["manifest"]["records"]:
            self.assertEqual(sorted(record["watched_values"]), ["uy:LOAD", "uz:LOAD"])
            self.assertNotIn("watched_problems", record)
        self.assertEqual(comparable(body), comparable(self.twin("TET", ["uy:LOAD,uz:LOAD"])))

    def test_merged_items(self):
        stored = [{"kind": "disp", "tag": "LOAD", "limit": 0.02, "quantity": "disp:LOAD"},
                  {"kind": "uy", "tag": "LOAD", "limit": 0.04, "quantity": "uy:LOAD"}]
        typed = convergence.parse_watch(["mises:SYM,UY:load@1"])
        items = convergence.merged_watch_items(stored, typed, "p/r")
        self.assertEqual([(i["kind"], i["typed_tag"], i.get("limit")) for i in items],
                         [("disp", "LOAD", 0.02), ("uy", "load", 0.01), ("mises", "SYM", None)])
        with self.assertRaises(convergence.PipelineError):
            convergence.merged_watch_items([{"kind": "disp", "tag": "LOAD"}], typed, "p/r")


# node 17 holds the largest displacement: 9, 9.1, 9.2365 mm, so the last change is 1.5 %, between
# a stored 1 % and the default 2 % (C-2 / U5)
DISP_15 = dict(g652a.DISP)
DISP_15[17] = [(0.0, -9.0, 0.0), (0.0, -9.1, 0.0), (0.0, -9.2365, 0.0)]


class U5U6Limits(AddCase):
    def test_u5_limits_carried_without_allow(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"], ["--allow", "disp=1"], disp=DISP_15)
        body = self.add(project, run, spy, ["--watch", "uy:LOAD"])
        self.assertEqual((body["displacement_limit"], body["stress_limit"]), (0.01, 0.05))
        self.assertEqual(body["displacement_verdict"], "not_settled")
        self.assertEqual((body["manifest"]["displacement_limit"], body["manifest"]["stress_limit"]),
                         (0.01, 0.05))
        twin = self.twin("TET", ["disp:LOAD,uy:LOAD"], ["--allow", "disp=1"], disp=DISP_15)
        self.assertEqual(comparable(body), comparable(twin))

    def test_u5_limits_replaced_with_allow(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"], ["--allow", "disp=1"], disp=DISP_15)
        body = self.add(project, run, spy, ["--watch", "uy:LOAD", "--allow", "disp=4"])
        self.assertEqual((body["displacement_limit"], body["stress_limit"]), (0.04, 0.05))
        self.assertEqual(body["displacement_verdict"], "converged")
        twin = self.twin("TET", ["disp:LOAD,uy:LOAD"], ["--allow", "disp=4"], disp=DISP_15)
        self.assertEqual(comparable(body), comparable(twin))

    def test_u5_no_limits_stay_absent(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"], disp=DISP_15)
        body = self.add(project, run, spy, ["--watch", "uy:LOAD"])
        self.assertNotIn("displacement_limit", body)
        self.assertNotIn("displacement_limit", body["manifest"])
        self.assertEqual(body["displacement_verdict"], "converged")

    def test_u5_the_human_report_judges_with_the_carried_limit(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"], ["--allow", "disp=1"], disp=DISP_15)
        out = io.StringIO()
        with spy.active(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            convergence.main([str(project), run, "--watch", "uy:LOAD"])
        self.assertIn("DISPLACEMENT HAS NOT SETTLED", out.getvalue())
        self.assertIn("above the 1% threshold", out.getvalue())

    def test_u6_created_at_kept_updated_at_new(self):
        project, run, spy = self.stored("TET", ["disp:LOAD"])
        before = json.loads(self.manifest_file(project, run).read_text(encoding="utf-8"))
        body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        after = body["manifest"]
        self.assertEqual(after["created_at"], before["created_at"])
        self.assertNotEqual(after["updated_at"], before["updated_at"])
        self.assertGreater(convergence._time_of(after["updated_at"]),
                           convergence._time_of(before["updated_at"]))
        # A3: the same quantity again leaves the normalised manifest as it was
        self.assertEqual(normalised(after), normalised(before))


class U7UsageAndNoStudy(AddCase):
    def test_force_without_sizes(self):
        project, run, spy = self.stored("TET")
        before = self.manifest_file(project, run).read_bytes()
        body = self.add(project, run, spy, ["--watch", "disp:LOAD", "--force"])
        self.assertEqual((body["status"], body["exit_code"], body["message"]),
                         ("refused", 1, convergence.ADD_FORCE))
        with spy.active(), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(convergence.StudyRefused):
            convergence.main([str(project), run, "--watch", "disp:LOAD", "--force"])
        self.assertEqual(self.manifest_file(project, run).read_bytes(), before)

    def test_neither_word_is_a_usage_error(self):
        project = g652a.make_base(self.folder("w1_"), R_TET)
        err = io.StringIO()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = convergence.main([str(project), R_TET, "--json"])
        body = json.loads(out.getvalue())
        self.assertEqual((body["status"], body["exit_code"], code), ("usage_error", 2, 2))
        self.assertIn("--sizes", body["message"])
        self.assertIn("usage:", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            convergence.main([str(project), R_TET, "--allow", "disp=1"])
        self.assertEqual(caught.exception.code, 2)

    def test_no_study(self):
        for run, mesher in ((R_TET, "tet"), (R_HEX, "hex")):
            with self.subTest(run=run):
                project = g652a.make_base(self.folder("w1_"), run)
                spy = Spy((10.0, 5.0, 2.5), mesher)
                base = run_layout.run_root(project, run)
                before = g652a.sha_tree(base)
                body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
                self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                self.assertTrue(body["message"].startswith("refused (no_study): the run proj/" + run))
                self.assertIn("--sizes", body["message"])
                self.assertFalse(run_layout.studies_dir(base).exists())
                self.assertEqual(g652a.sha_tree(base), before)

    def test_a_manifest_without_records_is_no_study(self):
        project, run, spy = self.stored("TET")
        path = self.manifest_file(project, run)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["records"] = []
        path.write_text(json.dumps(manifest), encoding="utf-8")
        body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        self.assertTrue(body["message"].startswith("refused (no_study)"), body["message"])

    def test_todays_refusals_hold(self):
        project, run, spy = self.stored("TET")
        base = run_layout.run_root(project, run)
        before = g652a.sha_tree(base)
        for words, piece in ((["--watch", "BOGUS:LOAD"], "kind"), (["--watch", "disp:NOPE"], "NOPE"),
                             (["--watch", "disp:LOAD,disp:LOAD"], "twice"),
                             (["--watch", "disp:LOAD@0"], "0 or less"),
                             (["--watch", "disp:LOAD", "--allow", "x=1"], "--allow key")):
            with self.subTest(words=words):
                body = self.add(project, run, spy, words)
                self.assertEqual((body["status"], body["exit_code"]), ("refused", 1))
                self.assertIn(piece, body["message"])
        self.assertEqual(g652a.sha_tree(base), before)

    def test_locked_base_run(self):
        project, run, spy = self.stored("TET")
        before = self.manifest_file(project, run).read_bytes()
        with mock.patch.object(run_lock, "take",
                               side_effect=run_lock.RunLocked("The run is in use (pid 1).")):
            body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        self.assertEqual((body["status"], body["exit_code"]), ("locked", 1))
        self.assertEqual(self.manifest_file(project, run).read_bytes(), before)


class U8EarlierCallNullsFilled(AddCase):
    def test_every_size_gets_its_value(self):
        run, mesher, sizes = STUDIES["TET"]
        project = g652a.make_base(self.folder("w1_"), run)
        spy = Spy(sizes, mesher)
        g652a.json_door(project, run, ["--sizes", "10,5"], spy)
        second = g652a.json_door(project, run, ["--sizes", "2.5", "--watch", "disp:LOAD"], spy)
        self.assertIn("earlier call", second["watched"][0]["problem"])
        spy.calls.clear()
        body = self.add(project, run, spy, ["--watch", "disp:LOAD"])
        entry = body["watched"][0]
        self.assertEqual([row["value"] is None for row in entry["rows"]], [False, False, False])
        self.assertEqual((entry["verdict"], entry["reason"]), ("converged", None))
        self.assertEqual(comparable(body), comparable(self.twin("TET", ["disp:LOAD"])))

    def test_the_remedy_names_both_ways(self):
        watch = convergence.WatchPlan([], [])
        line = convergence._missing_line({"element_size": 5.0}, "disp:LOAD", watch)
        self.assertIn("earlier call", line)
        self.assertIn("solve it again with this --watch", line)
        self.assertIn("without --sizes", line)


class U9StoredStressGuarded(AddCase):
    def check(self, name):
        project, run, spy = self.stored(name, ["mises:ROOT"])
        body = self.add(project, run, spy, ["--watch", "uy:LOAD"])
        root, uy = body["watched"]
        self.assertEqual((root["quantity"], root["verdict"], root["reason"]), ("mises:ROOT", NJ, TC))
        self.assertEqual(root["condition"]["tag"], "FIXED")
        self.assertEqual(uy["verdict"], "not_settled")
        self.assertEqual(comparable(body), comparable(self.twin(name, ["mises:ROOT,uy:LOAD"])))

    def test_tet(self):
        self.check("TET")

    def test_hex_a(self):
        self.check("HEX-A")


class SchemaOfTheNewKey(unittest.TestCase):
    STUDY = dict(sizes=[10.0, 5.0], failed=[], manifest_path="m.json", manifest={},
                 displacement_verdict=None, stress_verdict=None)

    def test_true_or_absent(self):
        body = study_json.build_body("ok", 0, "", added_from_stored=True, **self.STUDY)
        self.assertIs(body["added_from_stored"], True)
        self.assertNotIn("added_from_stored", study_json.build_body("ok", 0, "", **self.STUDY))
        with self.assertRaises(ValueError):
            study_json.build_body("ok", 0, "", added_from_stored=False, **self.STUDY)
        with self.assertRaises(ValueError):
            study_json.build_body("refused", 1, "no", added_from_stored=True)
        with self.assertRaises(ValueError):
            study_json.build_body("ok", 0, "", added_from_stored=True, hex_plan=[], **self.STUDY)

    def test_the_docstring_names_it(self):
        self.assertIn("added_from_stored", study_json.build_body.__doc__)
        self.assertIn("stored_size_unusable", study_json.build_body.__doc__)


if __name__ == "__main__":
    unittest.main()
