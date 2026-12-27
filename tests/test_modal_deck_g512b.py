"""
G5.1.2.b: the solver input of a modal run and the resource check of a modal run. No mesher and no
solver: the decks are written by the pipeline's own builder on one hand-made C3D10 element (tet)
and one hand-made C3D20R element (hex) and read back as text; the resource rows use a node count,
a .msh header and a mesh state written by hand.

Rows (PLAN.md and PLAN_AMENDMENT_A.md of AGENTS/runs/designer-20261227-0042/G5.1.2.b/; the
Critic's words in CRITIC_PLAN.md C-1 to C-3): Q1 the cards, their order and data lines, the
forbidden cards; Q2 the no-loads refusal of a static run; Q3 the resource check (C-1, C-2);
Q4 the STORAGE seam; Q5 F and F2 (C-3) on the StubModel of tests/test_plasticity_solver.py.

Run with:
    python -m unittest tests.test_modal_deck_g512b -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pygccx import enums

from core import pipeline_config as cfg, resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from solving.gravity_options import NO_LOADS_TEXT, parse_gravity
from tests.test_plasticity_solver import StubModel

REPO = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3

M1 = {"type": "modal", "modes": 10}
M2 = {"type": "modal", "modes": 10, "frequency_range": [50, 2000]}
LE10 = {"name": "le10_steel", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
        "poissons_ratio": 0.3, "density": 7.8e-9}
NO_DENSITY = {"name": "unit_plain", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
              "poissons_ratio": 0.3}
CLAMP = [{"target": "FIXED_END", "dof": [1, 2, 3]}]
FORCE = [{"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]}]

TET = (enums.EEtypes.C3D10, "C3D10", 10)
HEX = (enums.EEtypes.C3D20R, "C3D20R", 20)

FORBIDDEN = ("*STATIC", "*CLOAD", "*DLOAD", "*COUPLING", "NLGEOM", "STORAGE", "*EL FILE", "*SURFACE")
MODEL_CARDS = ["*HEADING", "*MATERIAL,NAME=LE10_STEEL", "*ELASTIC,TYPE=ISO", "*DENSITY",
               "*SOLID SECTION,MATERIAL=LE10_STEEL,ELSET=BODY", "*BOUNDARY",
               "*STEP", "*FREQUENCY", "*NODE FILE", "*END STEP"]


def write_deck(element, analysis, material=LE10, loads=(), constraints=None, gravity=None):
    """Build one element of `element` type into a real pygccx model, write the deck into a temporary
    folder and return (its text, the names of the .inp files left there, the error or None)."""
    etype, _, count = element
    with tempfile.TemporaryDirectory() as tmp:
        error = None
        with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
            mesh = model.mesh
            for nid in range(1, count + 1):
                mesh.add_node((float(nid), float(nid % 3), float(nid % 5)), id=nid)
            body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
            mesh.add_element(etype, tuple(range(1, count + 1)), el_set=body)
            mesh.add_set("FIXED_END", enums.ESetTypes.NODE, [1, 2, 3])
            # one whole element face (corners and midside nodes), so a static force has a surface
            face = [1, 2, 3, 5, 6, 7] if count == 10 else [1, 2, 3, 4, 9, 10, 11, 12]
            mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE, face)
            try:
                pygccx_builder.build_model(
                    model, material, CLAMP if constraints is None else constraints, list(loads),
                    face_centroids={"LOAD_FACE": [1.0, 1.0, 1.0]}, analysis=analysis,
                    gravity=gravity)
                model.write_ccx_input_file()
            except PipelineError as exc:
                error = exc
        left = sorted(p.name for p in Path(tmp).glob("*.inp"))
        text = (Path(tmp) / "t.inp").read_text() if "t.inp" in left else ""
    return text, left, error


def cards(text):
    return [line.strip() for line in text.splitlines() if line.startswith("*") and not line.startswith("**")]


def data_line(text, card):
    lines = [line.strip() for line in text.splitlines()]
    return lines[lines.index(card) + 1]


class ModalDeckTests(unittest.TestCase):
    """Q1: the cards, their order and data lines on tet and hex; the forbidden cards are absent."""

    def check(self, element, spec, frequency_line):
        _, type_name, _ = element
        text, left, error = write_deck(element, parse_analysis(spec))
        self.assertIsNone(error)
        self.assertEqual(left, ["t.inp"])
        found = cards(text)
        self.assertEqual(found[:2], ["*NODE", f"*ELEMENT,TYPE={type_name}"])
        model_part = found[found.index("*HEADING"):]
        self.assertEqual(model_part, MODEL_CARDS)
        self.assertEqual(found.count("*STEP"), 1)
        self.assertEqual(data_line(text, "*FREQUENCY"), frequency_line)
        self.assertEqual(data_line(text, "*DENSITY"), "7.8000000e-09,2.9400000e+02")
        self.assertEqual(data_line(text, "*BOUNDARY"), "FIXED_END,1,3")
        self.assertEqual(data_line(text, "*NODE FILE"), "U")
        self.assertEqual(data_line(text, "*HEADING"), "FEA_pipeline_modal_frequency")
        for word in FORBIDDEN:
            self.assertNotIn(word, text.upper(), word)

    def test_tet_count_only(self):
        self.check(TET, M1, "10")

    def test_hex_count_only(self):
        self.check(HEX, M1, "10")

    def test_tet_count_and_range(self):
        self.check(TET, M2, "10,5.0000000e+01,2.0000000e+03")

    def test_hex_count_and_range(self):
        self.check(HEX, M2, "10,5.0000000e+01,2.0000000e+03")

    def test_density_follows_the_material(self):
        other = dict(LE10, name="unit_dense", density=7.9e-9)
        text, _, error = write_deck(TET, parse_analysis(M1), material=other)
        self.assertIsNone(error)
        self.assertEqual(data_line(text, "*DENSITY"), "7.9000000e-09,2.9400000e+02")

    def test_the_log_line_says_modal(self):
        with self.assertLogs(pygccx_builder.log, "INFO") as logs:
            write_deck(HEX, parse_analysis(M2))
        assembled = [line for line in logs.output if "Model assembled" in line]
        self.assertEqual(len(assembled), 1)
        self.assertIn("modal", assembled[0])
        self.assertIn("10 modes", assembled[0])
        self.assertIn("50 to 2000 Hz", assembled[0])
        self.assertNotIn("linear static", assembled[0])


class StaticPathTests(unittest.TestCase):
    """Q2 (part held by unit tests): the no-loads refusal still fires for a static run, not for a
    modal one; a static deck still has its static cards. The byte identity with the parent commit is
    measured on the stored meshes, outside the suite (BUILD.md)."""

    def test_no_loads_refusal_fires_for_a_static_run(self):
        for element in (TET, HEX):
            _, left, error = write_deck(element, None)
            self.assertIsInstance(error, PipelineError)
            self.assertEqual(str(error), NO_LOADS_TEXT)
            self.assertEqual(left, [])

    def test_no_loads_refusal_does_not_fire_for_a_modal_run(self):
        for element in (TET, HEX):
            _, left, error = write_deck(element, parse_analysis(M1))
            self.assertIsNone(error)
            self.assertEqual(left, ["t.inp"])

    def test_static_deck_keeps_its_cards(self):
        text, _, error = write_deck(TET, AnalysisOptions(), loads=FORCE)
        self.assertIsNone(error)
        self.assertIn("*STEP,NLGEOM=NO", cards(text))
        for card in ("*STATIC", "*CLOAD", "*EL FILE"):
            self.assertIn(card, cards(text))
        self.assertTrue(any(card.startswith("*COUPLING,") for card in cards(text)))
        self.assertEqual(data_line(text, "*HEADING"), "FEA_pipeline_linear_static")
        self.assertEqual(data_line(text, "*NODE FILE"), "U,RF")
        self.assertNotIn("*DENSITY", text)
        self.assertNotIn("*FREQUENCY", text)


def stub_build(material, analysis, loads=(), constraints=None, gravity=None):
    return pygccx_builder.build_model(
        StubModel(), material, CLAMP if constraints is None else constraints, list(loads),
        face_centroids={}, analysis=analysis, gravity=gravity)


class RefusalTests(unittest.TestCase):
    """Q5 (F, F2; C-3, C-5): a modal configuration that reaches the builder with something a frequency
    step ignores is refused with PipelineError BEFORE the first keyword is added (the StubModel
    raises AssertionError on add_model_keywords), in G5.1.2.a's words, every problem in one error."""

    def refused(self, *args, **kwargs):
        with self.assertRaises(PipelineError) as ctx:
            stub_build(*args, **kwargs)
        return str(ctx.exception)

    def test_f_a_load_is_refused_with_its_name_and_the_modal_type(self):
        text = self.refused(LE10, parse_analysis(M1), loads=FORCE)
        self.assertIn("LOAD_FACE", text)
        self.assertIn("modal analysis", text)

    def test_f_gravity_is_refused(self):
        text = self.refused(LE10, parse_analysis(M1), gravity=parse_gravity({"direction": [0, -1, 0]}))
        self.assertIn("GRAVITY", text)
        self.assertIn("modal analysis", text)

    def test_f_a_constraint_value_is_refused(self):
        valued = [{"target": "FIXED_END", "dof": [1, 2, 3]}, {"target": "LOAD_FACE", "dof": [2], "value": 0.5}]
        text = self.refused(LE10, parse_analysis(M1), constraints=valued)
        self.assertIn("prescribed displacement", text)
        self.assertIn("'LOAD_FACE'", text)

    def test_f_no_input_file_is_left_on_tet_and_hex(self):
        for element in (TET, HEX):
            _, left, error = write_deck(element, parse_analysis(M1), loads=FORCE)
            self.assertIsInstance(error, PipelineError)
            self.assertIn("LOAD_FACE", str(error))
            self.assertEqual(left, [])

    def test_f2_a_material_without_density_is_refused(self):
        text = self.refused(NO_DENSITY, parse_analysis(M1))
        self.assertIn("'unit_plain' has no density", text)
        self.assertIn("modal analysis needs one", text)
        self.assertNotIn("gravity", text.lower())

    def test_every_problem_in_one_error(self):
        text = self.refused(NO_DENSITY, parse_analysis(M1), loads=FORCE,
                            gravity=parse_gravity({"direction": [0, -1, 0]}))
        for words in ("has no density", "ignores loads", "ignores GRAVITY"):
            self.assertIn(words, text)

    def test_a_free_part_is_refused(self):
        self.assertIn("needs at least one support", self.refused(LE10, parse_analysis(M1), constraints=[]))

    def test_a_plastic_material_is_refused_in_modal_words(self):
        from tests.test_plasticity_solver import plastic_material
        material = dict(plastic_material(), density=7.8e-9)
        text = self.refused(material, parse_analysis(M1))
        self.assertIn("has a plasticity curve. A modal analysis", text)

    def test_settings_built_by_hand_are_judged_by_the_block_rules(self):
        for options, words in (
                (AnalysisOptions(type="modal", modes=10, nlgeom=True), "large deflection (nlgeom)"),
                (AnalysisOptions(type="modal", modes=10, plasticity=True), "together with plasticity"),
                (AnalysisOptions(type="modal", modes=10, strain=True), "the strain output (strain)"),
                (AnalysisOptions(type="modal"), "needs 'modes'"),
                (AnalysisOptions(type="modal", modes=0), "ANALYSIS 'modes' must be a whole number"),
                (AnalysisOptions(type="modal", modes=10, max_increments=50), "'max_increments'"),
                # G5.2.2.a: a type other than static, modal and (G5.2.2.c) buckling is refused by the
                # builder's whitelist (DECK_NOT_BUILT_TEXT) before any rule; "Buckling" stands for an
                # unknown word
                (AnalysisOptions(type="Buckling"), "'Buckling' (ANALYSIS \"type\") has no solver input")):
            self.assertIn(words, self.refused(LE10, options))


class StorageSeamTests(unittest.TestCase):
    """Q4: ONE named place, nothing sets it, the written card carries no STORAGE."""

    def test_the_seam_is_off_and_the_card_has_no_storage(self):
        self.assertIs(pygccx_builder.MODAL_FREQUENCY_STORAGE, False)
        for element in (TET, HEX):
            text, _, _ = write_deck(element, parse_analysis(M2))
            self.assertIn("*FREQUENCY\n", text)
            self.assertNotIn("STORAGE", text)

    def test_the_seam_is_the_one_place(self):
        with mock.patch.object(pygccx_builder, "MODAL_FREQUENCY_STORAGE", True):
            text, _, _ = write_deck(TET, parse_analysis(M1))
        self.assertIn("*FREQUENCY,STORAGE=YES", cards(text))

    def test_nothing_in_the_pipeline_sets_it(self):
        holders = []
        for path in REPO.rglob("*.py"):
            if ".venv" in path.parts or "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if "MODAL_FREQUENCY_STORAGE" in text:
                holders.append((path.relative_to(REPO).as_posix(), text.count("MODAL_FREQUENCY_STORAGE =")))
        self.assertEqual(holders, [("solving/pygccx_builder.py", 1)])


class ResourceKindTests(unittest.TestCase):
    """Q3 (C-1): the kind word of a modal run, the linear values, and the refusals."""

    def test_analysis_kind(self):
        self.assertEqual(policy.analysis_kind(parse_analysis(M1)), "modal")
        self.assertEqual(policy.analysis_kind(parse_analysis({"type": "static"})), "linear")
        self.assertEqual(policy.analysis_kind(parse_analysis({"nlgeom": True})), "nonlinear")
        self.assertEqual(policy.analysis_kind(None), "linear")
        # G5.2.2.c: "buckling" is a kind of its own; the one-line refusal is kept for an unknown word
        self.assertEqual(policy.analysis_kind(AnalysisOptions(type="buckling", modes=3)), "buckling")
        with self.assertRaises(PipelineError) as ctx:
            policy.analysis_kind(AnalysisOptions(type="thermal"))
        self.assertIn("'thermal'", str(ctx.exception))
        self.assertEqual(len(str(ctx.exception).splitlines()), 1)

    def test_modal_takes_the_linear_values(self):
        self.assertEqual(policy.node_ceiling("modal"), 100_000)
        self.assertEqual(policy.target_nodes("modal"), 20_000)
        self.assertEqual(policy.time_limit_seconds("modal"), 300)

    def test_an_unknown_kind_is_refused(self):
        # G5.2.2.c: "thermal" in place of "buckling", which joined KINDS
        for function in (policy.node_ceiling, policy.target_nodes, policy.time_limit_seconds):
            with self.assertRaises(PipelineError) as ctx:
                function("thermal")
            self.assertIn("'thermal'", str(ctx.exception))
        with self.assertRaises(PipelineError):
            policy.check_nodes(10, "tet", "thermal", 64 * GIB)

    def test_mesh_sizing_reads_modal_from_run_config(self):
        from meshing import mesh_sizing
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            config = run_layout.config_file(run_layout.runs_dir(project) / "m1")
            config.parent.mkdir(parents=True)
            config.write_text('MATERIAL = "ss304"\nANALYSIS = {"type": "modal", "modes": 10}\n',
                              encoding="utf-8")
            kind = mesh_sizing.run_kind(project, "m1")
        self.assertEqual(kind, "modal")
        self.assertEqual(policy.target_nodes(kind), 20_000)


def expected_estimate(nodes, per_node_kib, modes):
    return int(0.25 * GIB) + nodes * per_node_kib * 1024 + nodes * modes * 144


class ModalCheckTests(unittest.TestCase):
    """Q3 (C-2): P1 to P3 on tet and hex: kind modal, modes 10, 64 GiB."""

    def test_ceiling_estimate_time_limit_and_summary(self):
        for mesher, per_node in (("tet", 30), ("hex", 50)):
            result = policy.check_nodes(100_000, mesher, "modal", 64 * GIB, modes=10)
            self.assertEqual(result.estimate_bytes, expected_estimate(100_000, per_node, 10))
            self.assertEqual(result.time_limit_s, 300)
            self.assertEqual(result.ceiling, 100_000)
            text = result.summary()
            self.assertIn("ceiling 100,000", text)
            self.assertIn(f"memory estimate {result.estimate_bytes / GIB:.2f} GiB", text)
            self.assertIn("time limit 5 min", text)
            self.assertTrue(text.endswith(
                "Modal run: the ceiling, the time limit and the term of 10 modes (0.13 GiB) are "
                "PROVISIONAL (not measured for a modal run)."), text)
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(100_001, mesher, "modal", 64 * GIB, modes=10)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            message = str(ctx.exception)
            self.assertTrue(message.startswith("NODE CEILING EXCEEDED. The mesh is NOT solved."))
            self.assertIn("100,000-node ceiling (provisional)", message)
            self.assertIn("Exit code 3", message)
            self.assertEqual(policy.EXIT_CODE_RESOURCE_STOP, 3)

    def test_preflight_for_run_passes_the_mode_count(self):
        for mesher, per_node in (("tet", 30), ("hex", 50)):
            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "r"
                msh = run_layout.mesh_file(run_dir)
                msh.parent.mkdir(parents=True)
                msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 100000 1 100000\n",
                               encoding="utf-8")
                run_layout.mesh_state_file(run_dir).write_text(json.dumps(
                    {"state_version": 1, "built": True, "mesher_type": mesher, "element_size": 3.0}),
                    encoding="utf-8")
                result = policy.preflight_for_run(run_dir, parse_analysis(M1), ram_bytes=64 * GIB)
                self.assertEqual((result.kind, result.mesher, result.modes), ("modal", mesher, 10))
                self.assertEqual(result.estimate_bytes, expected_estimate(100_000, per_node, 10))
                msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 100001 1 100001\n",
                               encoding="utf-8")
                with self.assertRaises(policy.ResourceStop) as ctx:
                    policy.preflight_for_run(run_dir, parse_analysis(M1), ram_bytes=64 * GIB)
                self.assertEqual(ctx.exception.reason, "node_ceiling")

    def test_static_decision_and_text_are_those_of_the_parent(self):
        # Hand-derived: 0.25 GiB + 20,000 x 30 KiB = 0.82 GiB; 0.25 GiB + 100,000 x 50 KiB = 5.02 GiB.
        tet = policy.check_nodes(20_000, "tet", "linear", 8 * GIB)
        self.assertEqual(tet.summary(),
                         "Resource check: 20,000 nodes (tet, linear); ceiling 100,000; memory estimate "
                         "0.82 GiB of a 5.6 GiB budget (installed 8.0 GiB); time limit 5 min.")
        hexa = policy.check_nodes(100_000, "hex", "linear", 8 * GIB)
        self.assertEqual(hexa.summary(),
                         "Resource check: 100,000 nodes (hex, linear); ceiling 100,000; memory estimate "
                         "5.02 GiB of a 5.6 GiB budget (installed 8.0 GiB); time limit 5 min.")
        self.assertEqual(hexa.estimate_bytes, expected_estimate(100_000, 50, 0))
        self.assertEqual(policy.memory_estimate_bytes(1000, "tet"), int(0.25 * GIB) + 1000 * 30 * 1024)

    def test_the_modal_term_is_provisional_in_the_source(self):
        text = (REPO / "core" / "resource_policy.py").read_text(encoding="utf-8")
        start = text.index("\nMODAL_BYTES_PER_NODE_PER_MODE = 144\n")
        self.assertIn("PROVISIONAL", text[start:start + 700])
        self.assertIn("PROVISIONAL", policy.memory_estimate_bytes.__doc__)


if __name__ == "__main__":
    unittest.main()
