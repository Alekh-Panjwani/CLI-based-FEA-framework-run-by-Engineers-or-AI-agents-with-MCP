"""
Tests for the "gravity" key of the headless configuration (tagging/setup_config.py):
validation, the optional "loads" rule, the refusals, and the round trip headless config ->
run_config.py -> the parse run.py performs.

Run with:
    python -m unittest tests.test_gravity_setup_config -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import run_layout
from core.materials import material_loader
from tagging import setup_config

from tests import _project_builder as beam

FIXED = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]
PRESSURE = [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 1.0}]
GRAVITY = {"direction": [0, -1, 0]}
VALIDATION = {"case": "cantilever_end_load", "target": "LOAD_FACE", "direction": 1,
              "force": -500.0, "length": 400.0, "width": 20.0, "height": 20.0}


def config(**extra):
    base = {"material": "ss304", "constraints": FIXED}
    base.update(extra)
    return base


class GravityConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.project = beam.make_project(Path(self._tmp.name), previous_run="base")

    def tearDown(self):
        self._tmp.cleanup()

    def problems(self, cfg):
        return setup_config.validate_config(self.project, "r1", cfg)

    def text(self, cfg):
        return "\n".join(self.problems(cfg))

    def test_gravity_is_an_optional_key(self):
        self.assertIn("gravity", setup_config.OPTIONAL_KEYS)
        self.assertNotIn("gravity", setup_config.REQUIRED_KEYS)

    def test_gravity_with_loads_absent_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY)), [])

    def test_gravity_with_loads_empty_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY, loads=[])), [])

    def test_gravity_with_a_force_load_is_accepted(self):
        self.assertEqual(self.problems(config(gravity=GRAVITY, loads=FORCE)), [])
        self.assertEqual(self.problems(config(gravity={"direction": [1, 1, 0], "g": 1000}, loads=FORCE)), [])

    def test_neither_loads_nor_gravity_refused_as_before(self):
        self.assertIn("Missing required field(s): loads.", self.text(config()))
        self.assertIn("loads is empty", self.text(config(loads=[])))
        self.assertIn("defines no loads and no prescribed displacement", self.text(config(loads=[])))

    def test_bad_gravity_refused_with_the_parser_reason(self):
        for bad in ({"direction": [0, 0, 0]}, {"g": 9810}, {"direction": [0, 0, -1], "g": 0},
                    {"direction": [0, 0, -1], "x": 1}, [0, 0, -1], "down"):
            with self.subTest(bad=bad):
                self.assertIn("gravity:", self.text(config(gravity=bad, loads=FORCE)))

    def test_null_gravity_refused(self):
        self.assertIn("gravity is null", self.text(config(gravity=None, loads=FORCE)))

    def test_gravity_without_density_refused(self):
        plain = {k: v for k, v in material_loader.load_material("ss304").items() if k != "density"}
        with mock.patch.object(material_loader, "load_material", return_value=plain):
            text = self.text(config(gravity=GRAVITY, loads=FORCE))
            self.assertIn("density", text)
            self.assertEqual(self.problems(config(loads=FORCE)), [])    # twin: not needed without gravity

    def test_gravity_with_pressure_refused(self):
        self.assertIn("pressure", self.text(config(gravity=GRAVITY, loads=PRESSURE)))
        self.assertEqual(self.problems(config(loads=PRESSURE)), [])    # twin

    def test_gravity_with_nlgeom_or_plasticity_refused(self):
        self.assertIn("GRAVITY is not supported together with",
                      self.text(config(gravity=GRAVITY, loads=FORCE, analysis={"nlgeom": True})))
        self.assertIn("GRAVITY is not supported together with",
                      self.text(config(gravity=GRAVITY, loads=[], analysis={"nlgeom": True})))
        self.assertEqual(self.problems(config(loads=FORCE, analysis={"nlgeom": True})), [])    # twin

    # The Session A temporary stop T-c is replaced on purpose by the pairing rules of Session B (BN-8),
    # the same rules as run.py (one shared function, solving.gravity_options).
    def test_gravity_with_an_existing_validation_case_is_refused_naming_the_reason(self):
        text = self.text(config(gravity=GRAVITY, loads=FORCE, validation=VALIDATION))
        self.assertIn("cantilever_end_load", text)
        self.assertIn("cannot be used on a run with GRAVITY", text)
        self.assertNotIn("TEMPORARY", text)
        self.assertEqual(self.problems(config(loads=FORCE, validation=VALIDATION)), [])    # twin

    def test_gravity_validation_cases_are_accepted_with_gravity_and_no_loads(self):
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            with self.subTest(case=case):
                self.assertEqual(self.problems(config(
                    gravity=GRAVITY, validation={"case": case, "target": "LOAD_FACE"})), [])
                self.assertEqual(self.problems(config(
                    gravity=GRAVITY, loads=[], validation={"case": case, "target": "LOAD_FACE"})), [])

    def test_gravity_validation_case_without_gravity_is_refused(self):
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            with self.subTest(case=case):
                text = self.text(config(loads=FORCE, validation={"case": case, "target": "LOAD_FACE"}))
                self.assertIn("needs a GRAVITY block", text)

    def test_gravity_validation_case_with_loads_is_refused(self):
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            with self.subTest(case=case):
                text = self.text(config(gravity=GRAVITY, loads=FORCE,
                                        validation={"case": case, "target": "LOAD_FACE"}))
                self.assertIn("LOADS must be empty", text)

    def test_gravity_validation_case_with_a_bad_spec_shape_is_refused(self):
        for key in ("force", "direction", "pressure"):
            with self.subTest(key=key):
                text = self.text(config(gravity=GRAVITY, validation={"case": "hanging_bar_self_weight", key: 1}))
                self.assertIn("takes only the keys", text)
        self.assertIn("needs \"target\"", self.text(config(
            gravity=GRAVITY, validation={"case": "cantilever_self_weight"})))
        self.assertIn("non-empty tag name", self.text(config(
            gravity=GRAVITY, validation={"case": "hanging_bar_self_weight", "target": ""})))

    def test_available_cases_text_lists_the_gravity_cases(self):
        text = setup_config.available_cases_text()
        for case in ("hanging_bar_self_weight", "cantilever_self_weight"):
            self.assertIn(case, text)
        self.assertIn("needs GRAVITY and no loads", text)

    def test_unknown_validation_case_still_refused_with_the_available_list(self):
        text = self.text(config(gravity=GRAVITY, validation={"case": "cantilever_self_weigth"}))
        self.assertIn("is not implemented", text)
        self.assertIn("hanging_bar_self_weight", text)

    def test_unknown_top_level_key_still_refused(self):
        self.assertIn("Unknown top-level key(s): gravitee", self.text(config(loads=FORCE, gravitee=1)))

    def _written(self, cfg, name="r1"):
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()):
            path = setup_config.write_run_from_config(self.project, name, cfg)
        return path.read_text(encoding="utf-8")

    def _run_config_gravity(self, text):
        """What run.py does: execute the file and parse GRAVITY with the pipeline's parser."""
        from solving.gravity_options import parse_gravity
        namespace = {}
        exec(compile(text, "run_config.py", "exec"), namespace)
        return parse_gravity(namespace.get("GRAVITY")), namespace

    def test_round_trip_gravity_only_loads_absent(self):
        from solving.gravity_options import parse_gravity
        cfg = config(gravity={"direction": [0, -2, 0], "g": 9000.0})
        gravity, ns = self._run_config_gravity(self._written(cfg))
        self.assertEqual(gravity, parse_gravity(cfg["gravity"]))
        self.assertEqual(gravity.unit_direction, (0.0, -1.0, 0.0))
        self.assertEqual(gravity.g, 9000.0)
        self.assertEqual(ns["LOADS"], [])

    def test_round_trip_gravity_only_loads_empty_list(self):
        from solving.gravity_options import parse_gravity
        cfg = config(gravity={"direction": [1, 1, 0]}, loads=[])
        gravity, ns = self._run_config_gravity(self._written(cfg))
        self.assertEqual(gravity, parse_gravity({"direction": [1, 1, 0]}))
        self.assertEqual(gravity.g, 9810.0)
        self.assertEqual(ns["LOADS"], [])

    def test_round_trip_gravity_with_a_force_load(self):
        cfg = config(gravity=GRAVITY, loads=FORCE)
        gravity, ns = self._run_config_gravity(self._written(cfg))
        self.assertEqual(gravity.unit_direction, (0.0, -1.0, 0.0))
        self.assertEqual(ns["LOADS"][0]["vector"], [0.0, -500.0, 0.0])

    def test_round_trip_oblique_direction_exact(self):
        cfg = config(gravity={"direction": [0.1, -0.3, 0.7], "g": 9810.5})
        gravity, _ = self._run_config_gravity(self._written(cfg))
        self.assertEqual(gravity.direction, (0.1, -0.3, 0.7))
        self.assertEqual(gravity.g, 9810.5)

    def test_run_without_gravity_has_no_gravity_block(self):
        text = self._written(config(loads=FORCE))
        self.assertNotIn("GRAVITY", text)
        self.assertNotIn("gravity", text.lower().replace("gravity_options", ""))

    def test_render_config_is_unchanged_apart_from_the_gravity_block(self):
        from tagging import setup_run
        args = dict(material="ss304", constraints=[{"target": "FIXED_END", "dof": [1, 2, 3]}],
                    loads=[{"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}],
                    project="p", run_name="r", symmetry_plane="XY")
        plain = setup_run.render_config(**args)
        self.assertEqual(plain, setup_run.render_config(**args, gravity=None))
        with_g = setup_run.render_config(**args, gravity={"direction": [0, -1, 0], "g": 9810.0})
        block = "\n" + "\n".join(setup_run._gravity_lines({"direction": [0, -1, 0], "g": 9810.0})) + "\n"
        self.assertIn(block, with_g)
        self.assertEqual(with_g.replace(block, "", 1), plain)

    def test_written_gravity_run_reads_back_as_summary_line(self):
        from tagging import copy_run
        snap = copy_run.read_snapshot_from_text(self._written(config(gravity=GRAVITY)))
        self.assertTrue(any(l.startswith("Gravity: direction (0, -1, 0)")
                            for l in copy_run.summarize(snap)))

    def test_deliberate_failure_readback_catches_a_dropped_gravity(self):
        # The old behaviour (render_config ignoring gravity) must be caught by the read-back
        # check, not written: simulate it and see the run is refused and nothing written.
        real = setup_config.render_from_config

        def dropping(project_dir, run_name, cfg):
            return real(project_dir, run_name, {k: v for k, v in cfg.items() if k != "gravity"})
        with mock.patch.object(setup_config, "render_from_config", dropping):
            with self.assertRaises(Exception) as ctx:
                setup_config.write_run_from_config(self.project, "r1", config(gravity=GRAVITY, loads=FORCE))
        self.assertIn("does not read back", str(ctx.exception))
        self.assertFalse(run_layout.run_root(self.project, "r1").exists())


if __name__ == "__main__":
    unittest.main()
