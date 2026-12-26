"""GM.20.2.c1: the command word `view-picture`, proved without a mesh or a solve.

The rows that need a real solved run are in tests/test_picture_door_gm202c1.py. Here: the refusals
of the word and of `fea view ... --picture` (real processes of cli.py on a hand-made project), and
the short form (no --results, no --picture) through view.py with the result reader and the
renderer replaced by stand-ins.

Run with:
    python -m unittest tests.test_picture_word_gm202c1 -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import view
from core import picture_json, run_layout
from tests import _gm12d_cases
from tests import _project_builder as beam

LIMIT = 120.0       # PROVISIONAL (no measured basis): seconds one process without a render may take


class Word(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.workspace = _gm12d_cases.new_workspace(tmp.name)
        cls.mbeam = beam.make_project(cls.workspace / "projects", "mbeam")
        beam.write_run(cls.mbeam, "r1")

    def start(self, words):
        return _gm12d_cases.start(self.workspace, _gm12d_cases.FEA, words, timeout=LIMIT)

    def answer(self, words):
        done = self.start(words)
        body = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual(list(body), list(picture_json.KEYS))
        self.assertEqual((body["command"], body["exit_code"]), ("view-picture", done.returncode))
        return body

    def test_the_short_form_reaches_the_door(self):
        body = self.answer(["view-picture", "mbeam", "r1", "--field", "U", "--json"])
        self.assertEqual((body["status"], body["field"]), ("no_results", "U"), body)

    def test_a_route_word_still_has_no_picture_route(self):
        body = self.answer(["view-picture", "mbeam", "r1", "--mesh", "--json"])
        self.assertEqual(body["status"], "no_picture_route", body)

    def test_without_json_it_is_a_usage_error_that_names_the_screenshot_route(self):
        done = self.start(["view-picture", "mbeam", "r1", "--field", "U"])
        self.assertEqual((done.returncode, done.stdout), (2, b""))
        self.assertIn("--screenshot FILE", done.stderr.decode("utf-8"))

    def refused(self, words, *named):
        run = run_layout.run_root(self.mbeam, "r1")
        before = sorted(run.rglob("*"))
        body = self.answer(["view-picture", "mbeam", "r1", *words, "--json"])
        self.assertEqual((body["status"], body["exit_code"]), ("usage_error", 2), body)
        for word in named:
            self.assertIn(word, body["message"])
        self.assertEqual(sorted(run.rglob("*")), before)

    def test_the_report_word_fields_is_refused_in_every_spelling(self):
        for words in (["--fields", "U"], ["--fields=U"], ["--fields="],
                      ["--field", "U", "--fields", "U"]):
            with self.subTest(words=words):
                self.refused(words, "--fields", "--field F")

    def test_a_call_without_a_field_is_refused(self):
        self.refused([], "--field F is required")

    def test_the_words_the_picture_does_not_read_are_refused(self):
        for word, named in (("--quality", "--quality"), ("--no-open", "--no-open"),
                            ("--qual", "--quality"), ("--no-op", "--no-open")):
            with self.subTest(word=word):
                self.refused(["--field", "U", word], named)

    def test_the_other_view_routes_keep_the_default_field_and_take_fields(self):
        """No result file: the answer is no_results, so the words were accepted."""
        for words in (["--report"], ["--report", "--fields", "U"]):
            with self.subTest(words=words):
                done = self.start(["view", "mbeam", "r1", *words, "--json"])
                self.assertEqual(json.loads(done.stdout.decode("utf-8"))["status"], "no_results")
        for words in (["--results", "--screenshot", "unused.png"], ["--results", "--report-only"]):
            with self.subTest(words=words):
                with self.assertRaises(view.NoResults):
                    view.main([str(self.mbeam), "r1", *words])

    def test_fea_view_with_the_picture_word_names_the_door(self):
        body = self.answer(["view", "mbeam", "r1", "--results", "--field", "U", "--picture", "--json"])
        self.assertEqual(body["status"], "usage_error", body)
        self.assertIn("fea view-picture", body["message"])

    def test_the_short_form_writes_the_picture_at_its_place_with_a_stand_in_render(self):
        """No real result file and no real render: what is shown here is the command line and the
        body, not the picture."""
        import pyvista as pv

        from viewing import increments, quick_view, vtu_export

        folder = run_layout.run_root(self.mbeam, "r1")
        results = run_layout.results_dir(folder)
        results.mkdir(parents=True, exist_ok=True)
        picture = run_layout.picture_file(folder, "U")
        summary = {"peak_value": 1.5, "peak_unit": "mm", "scale_factor": 2.0, "scale_mode": "auto"}

        def render(**kwargs):
            Path(kwargs["screenshot"]).write_bytes(b"stand-in")
            return summary

        mesh = mock.Mock(point_data={"U": None})
        with mock.patch.object(vtu_export, "find_vtu", return_value=results / "stand_in.vtu"), \
                mock.patch.object(vtu_export, "find_vtu_for_increment", return_value=results / "stand_in.vtu"), \
                mock.patch.object(increments, "increment_caption", return_value=None), \
                mock.patch.object(increments, "resolve_increment", return_value=1), \
                mock.patch.object(view, "find_frd", return_value=results / "stand_in.frd"), \
                mock.patch.object(pv, "read", return_value=mesh), \
                mock.patch.object(quick_view, "quick_view", side_effect=render) as called:
            body = view.json_picture_body([str(self.mbeam), "r1", "--field", "U", "--picture"])
        self.assertEqual(body["status"], "ok", body)
        self.assertEqual((body["command"], body["picture_path"]), ("view-picture", str(picture.resolve())))
        self.assertEqual(called.call_count, 1)


if __name__ == "__main__":
    unittest.main()
