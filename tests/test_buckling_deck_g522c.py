"""
G5.2.2.c: the solver input of a buckling run and the resource check of a buckling run. No mesher and
no solver: the decks are written by the pipeline's own builder on one hand-made C3D10 element (tet) and
one hand-made C3D20R element (hex) (the helper of tests/test_modal_deck_g512b.py) and read back as
text; the resource rows use a node count, a .msh header and a mesh state written by hand. The stored
meshes of gm32a_cli are the Tester's (rows R1 to R3 and N2 of the leaf).

Rows (PLAN.md, PLAN_AMENDMENT_A.md and the annex PLAN_CASES.md of
AGENTS/runs/designer-20261227-0042/G5.2.2.c/; the Critic's words in CRITIC_PLAN.md C-1, C-2, N-3):
  R1/R2 B1 (force [-1000, 0, 0] N on LOAD_FACE, 3 factors) and R3 B2 (pressure 2.5 MPa and force
  [-500, 0, 0] N, 1 factor) on tet and hex: the cards in the order O2, the card details, the load blocks
  byte-identical to the static deck of the same loads (L1); T1 the forbidden words; N1 the no-load
  refusal; F, F2 the must-fail cases on the StubModel of tests/test_plasticity_solver.py; N-3 the stops
  in the buckling branch; P1/P2 the resource check (C-1).

Run with:
    python -m unittest tests.test_buckling_deck_g522c -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import resource_policy as policy, run_layout
from core.logging_setup import PipelineError
from core.materials import material_loader
from solving import analysis_options as ao, pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from solving.gravity_options import NO_LOADS_TEXT, parse_gravity
from tests.test_modal_deck_g512b import HEX, TET, cards, write_deck
from tests.test_plasticity_solver import StubModel, plain_material, plastic_material

GIB = 1024 ** 3

FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
B1_LOADS = [{"target": "LOAD_FACE", "type": "force", "vector": [-1000, 0, 0]}]
B2_LOADS = [{"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.5},
            {"target": "LOAD_FACE", "type": "force", "vector": [-500, 0, 0]}]
B1 = {"type": "buckling", "modes": 3}
B2 = {"type": "buckling", "modes": 1}
M1 = {"type": "modal", "modes": 10}
DRIVEN = {"target": "LOAD_FACE", "dof": [1], "value": -0.1}

MESH_KEYWORDS = ("*NODE", "*ELEMENT", "*NSET", "*ELSET", "*SURFACE", "*HEADING")
ORDER_B1 = ["*MATERIAL", "*ELASTIC", "*SOLID SECTION", "*BOUNDARY", "*COUPLING", "*DISTRIBUTING",
            "*STEP", "*BUCKLE", "*CLOAD", "*NODE FILE", "*END STEP"]
FORBIDDEN = ("*STATIC", "*FREQUENCY", "NLGEOM", "PERTURBATION", "*DENSITY", "STORAGE", "*EL FILE",
             "*NODE PRINT", "*AMPLITUDE")
LOAD_KEYWORDS = ("*SURFACE", "*COUPLING", "*DISTRIBUTING", "*CLOAD", "*DLOAD")


def ss304():
    return material_loader.load_material("ss304")


def keyword(card):
    return card.split(",")[0].strip().upper()


def blocks(text, keywords):
    """Every block (keyword line and the data lines up to the next keyword line) whose keyword is
    one of `keywords`, in deck order, as text."""
    found, current = [], None
    for line in text.splitlines():
        if line.startswith("*") and not line.startswith("**"):
            if current is not None:
                found.append("\n".join(current))
            current = [line] if keyword(line) in keywords else None
        elif current is not None:
            current.append(line)
    if current is not None:
        found.append("\n".join(current))
    return found


def data_lines(text, card):
    """The data lines under the keyword line `card` (exact match). Blank lines are not data lines:
    pygccx writes one after every keyword whose text ends with a line break (*NODE FILE of the static
    deck too)."""
    lines = [line.strip() for line in text.splitlines()]
    start = lines.index(card) + 1
    out = []
    for line in lines[start:]:
        if line.startswith("*"):
            break
        if line:
            out.append(line)
    return out


def buckling_deck(element, spec, loads):
    text, left, error = write_deck(element, parse_analysis(spec), material=ss304(), loads=loads,
                                   constraints=[FIXED])
    return text, left, error


def static_deck(element, loads):
    text, left, error = write_deck(element, AnalysisOptions(), material=ss304(), loads=loads,
                                   constraints=[FIXED])
    return text, left, error


class BucklingDeckTests(unittest.TestCase):
    """R1, R2, R3 and T1 on the hand-made tet and hex element."""

    def check(self, element, spec, loads, factors, load_order):
        _, type_name, _ = element
        text, left, error = buckling_deck(element, spec, loads)
        self.assertIsNone(error)
        self.assertEqual(left, ["t.inp"])
        found = cards(text)
        self.assertEqual(found[:2], ["*NODE", f"*ELEMENT,TYPE={type_name}"])
        # O2: the mesh cards and ONE *HEADING before *MATERIAL; then exactly the reference order.
        first_material = [keyword(c) for c in found].index("*MATERIAL")
        head = found[:first_material]
        self.assertEqual([keyword(c) for c in head].count("*HEADING"), 1)
        for card in head:
            self.assertIn(keyword(card), MESH_KEYWORDS, card)
        expected = ORDER_B1[:8] + load_order + ORDER_B1[9:]
        self.assertEqual([keyword(c) for c in found[first_material:]], expected)
        # Card details.
        self.assertEqual(found[first_material], "*MATERIAL,NAME=SS304")
        self.assertIn("*STEP", found)
        self.assertIn("*BUCKLE", found)
        self.assertEqual(data_lines(text, "*BUCKLE"), [str(factors)])
        self.assertEqual(data_lines(text, "*BOUNDARY"), ["FIXED_END,1,3"])
        self.assertEqual(data_lines(text, "*NODE FILE"), ["U"])
        self.assertEqual(data_lines(text, "*HEADING"), ["FEA_pipeline_linear_buckling"])
        elastic = [c for c in found if keyword(c) == "*ELASTIC"][0]
        fields = data_lines(text, elastic)[0].split(",")
        self.assertEqual((float(fields[0]), float(fields[1])), (193000.0, 0.29))
        # T1: whole text, case-insensitive.
        upper = text.upper()
        for word in FORBIDDEN:
            self.assertNotIn(word, upper, word)
        self.assertEqual([keyword(c) for c in found].count("*STEP"), 1)
        self.assertEqual([keyword(c) for c in found].count("*END STEP"), 1)
        self.assertEqual([keyword(c) for c in found].count("*BUCKLE"), 1)
        for card in found:
            if keyword(card) == "*BOUNDARY":
                for line in data_lines(text, card):
                    self.assertLessEqual(len(line.rstrip(",").split(",")), 3, line)
        # L1: the load blocks are byte-identical to those of the static deck of the same loads.
        static, static_left, static_error = static_deck(element, loads)
        self.assertIsNone(static_error)
        self.assertEqual(static_left, ["t.inp"])
        self.assertEqual(blocks(text, LOAD_KEYWORDS), blocks(static, LOAD_KEYWORDS))
        self.assertTrue(blocks(text, ("*CLOAD",)))
        return text

    def test_r1_b1_tet(self):
        text = self.check(TET, B1, B1_LOADS, 3, ["*CLOAD"])
        cload = data_lines(text, "*CLOAD")
        self.assertEqual(len(cload), 1)
        fields = cload[0].split(",")
        self.assertEqual((fields[1].strip(), float(fields[2])), ("1", -1000.0))

    def test_r2_b1_hex(self):
        text = self.check(HEX, B1, B1_LOADS, 3, ["*CLOAD"])
        fields = data_lines(text, "*CLOAD")[0].split(",")
        self.assertEqual((fields[1].strip(), float(fields[2])), ("1", -1000.0))

    def test_r3_b2_tet_and_hex(self):
        for element in (TET, HEX):
            with self.subTest(element=element[1]):
                static, _, _ = static_deck(element, B2_LOADS)
                order = [keyword(c) for c in cards(static) if keyword(c) in ("*CLOAD", "*DLOAD")]
                self.assertEqual(sorted(order), ["*CLOAD", "*DLOAD"])
                text = self.check(element, B2, B2_LOADS, 1, order)
                dload = data_lines(text, "*DLOAD")
                self.assertEqual(len(dload), 1)
                surface, kind, value = dload[0].split(",")
                self.assertEqual((surface, kind, float(value)), ("LOAD_FACE_PSURF", "P", 2.5))
                fields = data_lines(text, "*CLOAD")[0].split(",")
                self.assertEqual((fields[1].strip(), float(fields[2])), ("1", -500.0))

    def test_the_static_deck_is_not_the_buckling_deck(self):
        """The check can fail: S1's static deck reads "not equal" under O2 (first difference *STEP)."""
        static, _, _ = static_deck(TET, B1_LOADS)
        found = cards(static)
        first_material = [keyword(c) for c in found].index("*MATERIAL")
        self.assertNotEqual([keyword(c) for c in found[first_material:]], ORDER_B1)
        self.assertIn("*STEP,NLGEOM=NO", found)
        self.assertIn("*STATIC", found)
        self.assertEqual(data_lines(static, "*NODE FILE"), ["U,RF"])

    def test_the_log_line_says_buckling(self):
        with self.assertLogs(pygccx_builder.log, "INFO") as logs:
            buckling_deck(HEX, B1, B1_LOADS)
        assembled = [line for line in logs.output if "Model assembled" in line]
        self.assertEqual(len(assembled), 1)
        self.assertIn("Model assembled: linear buckling (buckle step), 3 buckling factors, loads scaled "
                      "together, nlgeom not written, unit system ", assembled[0])
        self.assertNotIn("linear static", assembled[0])

    def test_metadata_names_the_load_and_the_pilot_node(self):
        options = parse_analysis(B1)
        with tempfile.TemporaryDirectory() as tmp:
            from core import pipeline_config as cfg
            from pygccx import enums
            with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
                mesh = model.mesh
                for nid in range(1, 11):
                    mesh.add_node((float(nid), float(nid % 3), float(nid % 5)), id=nid)
                body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
                mesh.add_element(enums.EEtypes.C3D10, tuple(range(1, 11)), el_set=body)
                mesh.add_set("FIXED_END", enums.ESetTypes.NODE, [1, 2, 3])
                mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE, [1, 2, 3, 5, 6, 7])
                metadata = pygccx_builder.build_model(
                    model, ss304(), [FIXED], B1_LOADS, face_centroids={"LOAD_FACE": [1.0, 1.0, 1.0]},
                    analysis=options)
        self.assertEqual([load["target"] for load in metadata["loads"]], ["LOAD_FACE"])
        self.assertIn("LOAD_FACE", metadata["pilot_nodes"])
        self.assertEqual(metadata["constraints"], [{"target": "FIXED_END", "dof": [1, 2, 3]}])


def stub_build(analysis, loads=(), constraints=None, material=None, gravity=None):
    return pygccx_builder.build_model(
        StubModel(), plain_material() if material is None else material,
        [FIXED] if constraints is None else constraints, list(loads),
        face_centroids={}, analysis=analysis, gravity=gravity)


class NoLoadTests(unittest.TestCase):
    """N1 (C-2): the buckling words for a buckling run, NO_LOADS_TEXT for a static one, none for modal."""

    def test_n1_buckling_without_load(self):
        with self.assertRaises(PipelineError) as ctx:
            stub_build(AnalysisOptions(type="buckling", modes=3), loads=[])
        text = str(ctx.exception)
        expected = [message for branch, message in ao.buckling_problems(
            constraints=[FIXED], loads=[], symmetry_plane=None, gravity_present=False, validation=None,
            material_name="unit_plain", is_plastic=False) if branch == "buckling_without_load"]
        self.assertEqual([text], expected)
        self.assertTrue(text.startswith(
            "A buckling analysis needs at least one load, a force or a pressure: "), text)
        self.assertNotIn(NO_LOADS_TEXT, text)
        self.assertNotIn("no solver input", text)

    def test_n1_static_without_load_on_tet_and_hex(self):
        for element in (TET, HEX):
            _, left, error = write_deck(element, AnalysisOptions(), material=ss304(), constraints=[FIXED])
            self.assertIsInstance(error, PipelineError)
            self.assertEqual(str(error), NO_LOADS_TEXT)
            self.assertEqual(left, [])

    def test_n1_modal_without_load_is_not_refused(self):
        for element in (TET, HEX):
            _, left, error = write_deck(element, parse_analysis(M1), material=ss304(), constraints=[FIXED])
            self.assertIsNone(error)
            self.assertEqual(left, ["t.inp"])


class MustFailTests(unittest.TestCase):
    """F and F2 (C-2): refused by the builder before any card (the StubModel raises AssertionError on
    its first keyword), and no .inp is left on the hand-made tet and hex element."""

    def refused(self, *args, **kwargs):
        with self.assertRaises(PipelineError) as ctx:
            stub_build(*args, **kwargs)
        return str(ctx.exception)

    def test_f_a_prescribed_displacement(self):
        text = self.refused(parse_analysis(B1), loads=B1_LOADS, constraints=[FIXED, DRIVEN])
        self.assertIn("'LOAD_FACE'", text)
        self.assertIn("a buckling step scales loads, not displacements", text)
        for element in (TET, HEX):
            _, left, error = write_deck(element, parse_analysis(B1), material=ss304(), loads=B1_LOADS,
                                        constraints=[FIXED, DRIVEN])
            self.assertIsInstance(error, PipelineError)
            self.assertIn("a buckling step scales loads, not displacements", str(error))
            self.assertEqual(left, [])

    def test_f2_nlgeom(self):
        options = AnalysisOptions(type="buckling", modes=3, nlgeom=True)
        text = self.refused(options, loads=B1_LOADS)
        self.assertIn("ANALYSIS asks for a buckling analysis together with large deflection (nlgeom)", text)
        for element in (TET, HEX):
            _, left, error = write_deck(element, options, material=ss304(), loads=B1_LOADS,
                                        constraints=[FIXED])
            self.assertIsInstance(error, PipelineError)
            self.assertIn("large deflection (nlgeom)", str(error))
            self.assertEqual(left, [])

    def test_a_plastic_material_is_refused_in_buckling_words(self):
        text = self.refused(parse_analysis(B1), loads=B1_LOADS, material=plastic_material())
        self.assertIn("has a plasticity curve. A buckling analysis", text)
        self.assertNotIn("does not switch plasticity on", text)

    def test_gravity_and_a_free_part_are_refused(self):
        text = self.refused(parse_analysis(B1), loads=B1_LOADS,
                            gravity=parse_gravity({"direction": [0, -1, 0]}))
        self.assertIn("not validated for buckling", text)
        text = self.refused(parse_analysis(B1), loads=B1_LOADS, constraints=[])
        self.assertIn("A buckling analysis needs at least one support", text)

    def test_every_problem_in_one_error(self):
        text = self.refused(parse_analysis(B1), loads=[], constraints=[FIXED, DRIVEN],
                            gravity=parse_gravity({"direction": [0, -1, 0]}))
        for words in ("needs at least one load", "not displacements", "not validated for buckling"):
            self.assertIn(words, text)

    def test_hand_made_settings_are_judged_by_the_block_rules(self):
        for options, words in (
                (AnalysisOptions(type="buckling"), "needs 'modes'"),
                (AnalysisOptions(type="buckling", modes=0), "buckling factors to find"),
                (AnalysisOptions(type="buckling", modes=3, strain=True), "the strain output (strain)"),
                (AnalysisOptions(type="buckling", modes=3, plasticity=True), "together with plasticity")):
            self.assertIn(words, self.refused(options, loads=B1_LOADS))

    def test_an_unknown_type_keeps_the_whitelist_words(self):
        text = self.refused(AnalysisOptions(type="thermal"), loads=B1_LOADS)
        self.assertTrue(text.startswith(
            "The analysis type 'thermal' (ANALYSIS \"type\") has no solver input in this version"), text)
        self.assertNotIn("G5.2.2.c", text)


class BranchStopTests(unittest.TestCase):
    """N-3: should a refusal ever be bypassed, a prescribed displacement or element output that reaches
    the buckling step stops the build with a PipelineError and no .inp is written."""

    def test_a_driven_boundary_stops_the_buckling_step(self):
        with mock.patch.object(pygccx_builder, "buckling_problems", return_value=[]), \
                mock.patch.object(pygccx_builder, "refuse_unsupported", return_value=None):
            for element in (TET, HEX):
                _, left, error = write_deck(element, parse_analysis(B1), material=ss304(),
                                            loads=B1_LOADS, constraints=[DRIVEN])
                self.assertIsInstance(error, PipelineError)
                self.assertIn("A prescribed displacement reached the solver input of a buckling run",
                              str(error))
                self.assertEqual(left, [])

    def test_element_output_stops_the_buckling_step(self):
        with mock.patch.object(pygccx_builder, "analysis_problems", return_value=[]):
            for element in (TET, HEX):
                _, left, error = write_deck(element, AnalysisOptions(type="buckling", modes=3, strain=True),
                                            material=ss304(), loads=B1_LOADS, constraints=[FIXED])
                self.assertIsInstance(error, PipelineError)
                self.assertIn("Element output (plasticity or strain) reached the solver input", str(error))
                self.assertEqual(left, [])


def expected_estimate(nodes, per_node_kib, factors):
    return int(0.25 * GIB) + nodes * per_node_kib * 1024 + nodes * factors * 144


SENTENCE = ("\n  Buckling run: the ceiling, the time limit and the term of 3 buckling factors (0.04 GiB) "
            "are PROVISIONAL (not measured for a buckling run).")


class BucklingResourceTests(unittest.TestCase):
    """P1/P2 (C-1) on tet and hex: kind buckling, 3 factors, 64 GiB."""

    def test_kind_and_linear_values(self):
        self.assertEqual(policy.KIND_BUCKLING, "buckling")
        self.assertEqual(policy.KINDS, ("linear", "nonlinear", "modal", "buckling"))
        self.assertEqual(policy.analysis_kind(parse_analysis(B1)), "buckling")
        self.assertEqual(policy.node_ceiling("buckling"), 100_000)
        self.assertEqual(policy.target_nodes("buckling"), 20_000)
        self.assertEqual(policy.time_limit_seconds("buckling"), 300)

    def test_an_unknown_kind_is_refused_in_one_line(self):
        for function in (policy.node_ceiling, policy.target_nodes, policy.time_limit_seconds):
            with self.assertRaises(PipelineError) as ctx:
                function("thermal")
            self.assertIn("'thermal'", str(ctx.exception))
            self.assertEqual(len(str(ctx.exception).splitlines()), 1)
        with self.assertRaises(PipelineError) as ctx:
            policy.check_nodes(10, "tet", "thermal", 64 * GIB)
        self.assertEqual(len(str(ctx.exception).splitlines()), 1)
        with self.assertRaises(PipelineError) as ctx:
            policy.analysis_kind(AnalysisOptions(type="thermal"))
        message = str(ctx.exception)
        self.assertEqual(len(message.splitlines()), 1)
        for word in ('"static"', '"modal"', '"buckling"'):
            self.assertIn(word, message)

    def test_p1_p2_check_nodes(self):
        for mesher, per_node in (("tet", 30), ("hex", 50)):
            result = policy.check_nodes(100_000, mesher, "buckling", 64 * GIB, modes=3)
            self.assertEqual(result.kind, "buckling")
            self.assertEqual(result.ceiling, 100_000)
            self.assertEqual(result.time_limit_s, 300)
            self.assertEqual(result.estimate_bytes, expected_estimate(100_000, per_node, 3))
            text = result.summary()
            self.assertIn("ceiling 100,000", text)
            self.assertIn(f"memory estimate {result.estimate_bytes / GIB:.2f} GiB", text)
            self.assertIn("time limit 5 min", text)
            self.assertTrue(text.endswith(SENTENCE), text)
            with self.assertRaises(policy.ResourceStop) as ctx:
                policy.check_nodes(100_001, mesher, "buckling", 64 * GIB, modes=3)
            self.assertEqual(ctx.exception.reason, "node_ceiling")
            self.assertTrue(str(ctx.exception).startswith("NODE CEILING EXCEEDED. The mesh is NOT solved."))
            with self.assertRaises(policy.ResourceStop) as linear:
                policy.check_nodes(100_001, mesher, "linear", 64 * GIB)
            self.assertEqual(linear.exception.reason, "node_ceiling")
            self.assertEqual(str(ctx.exception).splitlines()[0], str(linear.exception).splitlines()[0])

    def test_p1_p2_preflight_for_run(self):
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
                result = policy.preflight_for_run(run_dir, parse_analysis(B1), ram_bytes=64 * GIB)
                self.assertEqual((result.kind, result.mesher, result.modes), ("buckling", mesher, 3))
                self.assertEqual(result.estimate_bytes, expected_estimate(100_000, per_node, 3))
                self.assertTrue(result.summary().endswith(SENTENCE))
                msh.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 100001 1 100001\n",
                               encoding="utf-8")
                with self.assertRaises(policy.ResourceStop) as ctx:
                    policy.preflight_for_run(run_dir, parse_analysis(B1), ram_bytes=64 * GIB)
                self.assertEqual(ctx.exception.reason, "node_ceiling")
                self.assertIn("NODE CEILING EXCEEDED", str(ctx.exception))

    def test_static_and_modal_text_are_those_of_the_parent(self):
        # Hand-derived: 0.25 GiB + 20,000 x 30 KiB = 0.82 GiB; 0.25 GiB + 100,000 x 50 KiB = 5.02 GiB;
        # modal: 0.25 GiB + 100,000 x 30 KiB + 100,000 x 10 x 144 B = 3.25 GiB, term 0.13 GiB.
        tet = policy.check_nodes(20_000, "tet", "linear", 8 * GIB)
        self.assertEqual(tet.summary(),
                         "Resource check: 20,000 nodes (tet, linear); ceiling 100,000; memory estimate "
                         "0.82 GiB of a 5.6 GiB budget (installed 8.0 GiB); time limit 5 min.")
        hexa = policy.check_nodes(100_000, "hex", "linear", 8 * GIB)
        self.assertEqual(hexa.summary(),
                         "Resource check: 100,000 nodes (hex, linear); ceiling 100,000; memory estimate "
                         "5.02 GiB of a 5.6 GiB budget (installed 8.0 GiB); time limit 5 min.")
        modal = policy.check_nodes(100_000, "tet", "modal", 64 * GIB, modes=10)
        self.assertEqual(modal.summary(),
                         "Resource check: 100,000 nodes (tet, modal); ceiling 100,000; memory estimate "
                         "3.25 GiB of a 44.8 GiB budget (installed 64.0 GiB); time limit 5 min.\n"
                         "  Modal run: the ceiling, the time limit and the term of 10 modes (0.13 GiB) are "
                         "PROVISIONAL (not measured for a modal run).")
        with self.assertRaises(policy.ResourceStop) as ctx:
            policy.check_nodes(100_001, "tet", "modal", 64 * GIB, modes=10)
        self.assertEqual(ctx.exception.reason, "node_ceiling")

    def test_the_mesh_sizing_reads_buckling_as_buckling(self):
        # G5.2.2.e (CRITIC_PLAN C-4): the literal "linear" moved to "buckling" (TARGET_NODES_BUCKLING)
        from meshing import mesh_sizing
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "p"
            config = run_layout.config_file(run_layout.runs_dir(project) / "b1")
            config.parent.mkdir(parents=True)
            config.write_text('MATERIAL = "ss304"\nANALYSIS = {"type": "buckling", "modes": 3}\n',
                              encoding="utf-8")
            self.assertEqual(mesh_sizing.run_kind(project, "b1"), "buckling")

    def test_the_buckling_term_is_provisional_in_the_source(self):
        doc = (Path(policy.__file__)).read_text(encoding="utf-8")
        start = doc.index("\nMODAL_BYTES_PER_NODE_PER_MODE = 144\n")
        block = doc[start:start + 1400]
        self.assertIn("A buckling run (G5.2.2.c) takes the same 144 bytes per node per buckling factor", block)
        self.assertIn("PROVISIONAL until\nG5.2.2.k.", block)


if __name__ == "__main__":
    unittest.main()
