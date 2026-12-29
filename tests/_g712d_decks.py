"""
G7.1.2.d: the hand-made meshes and the deck writer of tests/test_centrifugal_deck_g712d.py, and the
eight kinds of golden deck in tests/fixtures/g712d_decks/.

No mesher and no solver: each mesh is built node by node into a real pygccx model, the pipeline's own
builder (solving.pygccx_builder.build_model) fills the model, pygccx writes the deck into a temporary
folder, and the text is read back.

The golden decks were written by golden_texts() of THIS file at the parent commit of the leaf,
ca9f657, from a `git archive` copy with this file copied in (AGENTS/runs/designer-20261230-0025/
G7.1.2.d/BUILD.md): a run without a centrifugal load must give the same text after the leaf as
before it. This file passes `centrifugal` to build_model only when it is given, so it runs on the
parent unchanged.

Meshes (every Jacobian positive; the box BOX_SIZE = 2 x 1.5 x 1 mm, its corner at the origin, three
different sides so that a swap of two axes shows):
  C3D10   the box cut into 6 tetrahedra around its diagonal from (0, 0, 0) to (2, 1.5, 1) (the cut of
          Kuhn: every face of the box is cut into 2 triangles, so the faces x = 0 and x = 2 are
          whole element faces), mid-side nodes at the middles of the edges: 27 nodes, 6 elements.
  C3D4    the same 6 tetrahedra, corners only: 8 nodes.
  C3D20R, C3D20   one brick with its mid-side nodes: 20 nodes.
  C3D8, C3D8R, C3D8I   one brick: 8 nodes.
  C3D6    one wedge (only to be refused).
Node sets: FIXED_END = the nodes at x = 0, LOAD_FACE = the nodes at x = 2 (two faces with no node in
common, so a prescribed displacement on LOAD_FACE beside the support on FIXED_END builds).
G7.2.2.c (tests/test_transform_deck_g722c.py) adds two keywords, each passed or made ONLY when a test
gives it, so that the golden decks stay as they are (its CRITIC_PLAN.md N-4): `local_axes` (handed to
build_model) and `extra_sets` ({name: rule(x, y, z) -> bool}: more node sets, made after the two
above); and the Deck field `transforms` (the *TRANSFORM keywords of the model, read back).

Run the tests with:
    python -m unittest tests.test_centrifugal_deck_g712d -v
"""

import itertools
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pygccx import enums
from pygccx.model_keywords.transform import Transform
from pygccx.step_keywords.dload import Dload

from core import pipeline_config as cfg
from core.logging_setup import PipelineError
from solving import pygccx_builder
from solving.analysis_options import AnalysisOptions, parse_analysis
from solving.gravity_options import parse_gravity

BOX_SIZE = (2.0, 1.5, 1.0)
BOX_VOLUME = 3.0
BOX_CENTROID = (1.0, 0.75, 0.5)

GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "g712d_decks"
GOLDEN_TYPES = ("C3D10", "C3D20R")
GOLDEN_KINDS = ("force", "pressure", "gravity", "driven", "nlgeom", "plastic", "modal", "buckling")

MATERIAL = {"name": "g712d_steel", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
            "poissons_ratio": 0.3, "density": 7.85e-9}
NO_DENSITY = {"name": "g712d_plain", "unit_system": "mm-N-MPa-t", "youngs_modulus": 210000.0,
              "poissons_ratio": 0.3}
PLASTIC = {"name": "g712d_plastic", "unit_system": "mm-N-MPa-t", "youngs_modulus": 21000.0,
           "poissons_ratio": 0.3, "yield_strength": 24.0, "density": 7.85e-9,
           "plasticity": {"model": "von_mises_isotropic", "stress_measure": "true",
                          "strain_measure": "equivalent_plastic_logarithmic",
                          "hardening_curve": [{"plastic_strain": 0.0, "true_stress": 24.0},
                                              {"plastic_strain": 0.01, "true_stress": 76.5}]}}

FIXED = {"target": "FIXED_END", "dof": [1, 2, 3]}
DRIVEN = {"target": "LOAD_FACE", "dof": [1], "value": 0.1}
FORCE = {"target": "LOAD_FACE", "type": "force", "vector": [0.0, -500.0, 0.0]}
PUSH = {"target": "LOAD_FACE", "type": "force", "vector": [-1000.0, 0.0, 0.0]}
PRESSURE = {"target": "LOAD_FACE", "type": "pressure", "magnitude": 2.0}

_CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_BRICK_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7)]        # CalculiX C3D20 mid-side nodes 9-20
_TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]   # CalculiX C3D10 mid-side nodes 5-10


def _scaled(unit_point) -> tuple[float, float, float]:
    return tuple(float(u) * size for u, size in zip(unit_point, BOX_SIZE))


def _middle(a, b) -> tuple[float, float, float]:
    return tuple((p + q) / 2.0 for p, q in zip(a, b))


def _det3(u, v, w) -> float:
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0]))


def brick_mesh(quadratic: bool) -> tuple[dict[int, tuple], list[tuple[int, ...]]]:
    """(node id -> xyz, [node ids of the one brick]) in CalculiX node order."""
    points = [_scaled(c) for c in _CORNERS]
    if quadratic:
        points += [_middle(points[a], points[b]) for a, b in _BRICK_EDGES]
    nodes = {i: p for i, p in enumerate(points, 1)}
    return nodes, [tuple(nodes)]


def tet_mesh(quadratic: bool) -> tuple[dict[int, tuple], list[tuple[int, ...]]]:
    """The box in 6 tetrahedra (Kuhn), each with a positive volume, in CalculiX node order; with
    `quadratic` one shared mid-side node per edge."""
    corner_ids = {}
    nodes: dict[int, tuple] = {}
    for bits in itertools.product((0, 1), repeat=3):
        unit = (bits[2], bits[1], bits[0])           # x fastest
        corner_ids[unit] = len(nodes) + 1
        nodes[corner_ids[unit]] = _scaled(unit)
    elements = []
    middles: dict[tuple[int, int], int] = {}
    for order in itertools.permutations(range(3)):
        path = [(0, 0, 0)]
        for axis in order:
            step = list(path[-1])
            step[axis] = 1
            path.append(tuple(step))
        ids = [corner_ids[p] for p in path]
        x = [nodes[i] for i in ids]
        edges = [tuple(b - a for a, b in zip(x[0], x[k])) for k in (1, 2, 3)]
        if _det3(*edges) < 0:
            ids[1], ids[2] = ids[2], ids[1]
        if quadratic:
            for a, b in _TET_EDGES:
                key = tuple(sorted((ids[a], ids[b])))
                if key not in middles:
                    middles[key] = len(nodes) + 1
                    nodes[middles[key]] = _middle(nodes[key[0]], nodes[key[1]])
                ids.append(middles[key])
        elements.append(tuple(ids))
    return nodes, elements


def wedge_mesh() -> tuple[dict[int, tuple], list[tuple[int, ...]]]:
    points = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0),
              (0.0, 0.0, 1.0), (2.0, 0.0, 1.0), (0.0, 1.0, 1.0)]
    nodes = {i: p for i, p in enumerate(points, 1)}
    return nodes, [tuple(nodes)]


MESHES = {
    "C3D10": lambda: tet_mesh(True), "C3D4": lambda: tet_mesh(False),
    "C3D20R": lambda: brick_mesh(True), "C3D20": lambda: brick_mesh(True),
    "C3D8": lambda: brick_mesh(False), "C3D8R": lambda: brick_mesh(False),
    "C3D8I": lambda: brick_mesh(False), "C3D6": wedge_mesh,
}


@dataclass
class Deck:
    """What one build gave: the deck text ("" when none was written), the .inp files left in the
    folder, the PipelineError raised (or None), the build metadata (or None), every (load type name,
    params) of the Dload keywords of the model's steps, the number of steps and the number of model
    keywords added to the model; G7.2.2.c: every *TRANSFORM keyword of the model as (node set name,
    pnt_a, pnt_b, type letter), the points as handed to pygccx (unrounded)."""

    text: str
    left: list
    error: Any
    metadata: Any
    dloads: list
    steps: int
    keywords: int
    transforms: list = None


def build_deck(type_name: str, analysis=None, material=None, loads=(), constraints=None,
               gravity=None, centrifugal=None, local_axes=None, extra_sets=None) -> Deck:
    """Build the mesh of `type_name` into a real pygccx model, fill it with the pipeline's builder
    (keywords `centrifugal` and `local_axes` passed only when given; the node sets of `extra_sets`
    made only when given), write the deck into a temporary folder and read it back. A PipelineError
    is caught and returned; any other error is raised."""
    nodes, elements = MESHES[type_name]()
    etype = getattr(enums.EEtypes, type_name)
    kwargs = {"analysis": analysis, "gravity": gravity}
    if centrifugal is not None:
        kwargs["centrifugal"] = centrifugal
    if local_axes is not None:
        kwargs["local_axes"] = local_axes
    with tempfile.TemporaryDirectory() as tmp:
        error = metadata = None
        with pygccx_builder.create_model(cfg.CCX_PATH, cfg.CGX_PATH, "t", Path(tmp)) as model:
            mesh = model.mesh
            for nid in sorted(nodes):
                mesh.add_node(nodes[nid], id=nid)
            body = mesh.add_set("BODY", enums.ESetTypes.ELEMENT, [])
            for ids in elements:
                mesh.add_element(etype, ids, el_set=body)
            mesh.add_set("FIXED_END", enums.ESetTypes.NODE, [n for n, p in nodes.items() if p[0] == 0.0])
            mesh.add_set("LOAD_FACE", enums.ESetTypes.NODE,
                         [n for n, p in nodes.items() if p[0] == BOX_SIZE[0]])
            for name, rule in (extra_sets or {}).items():
                mesh.add_set(name, enums.ESetTypes.NODE, [n for n, p in nodes.items() if rule(*p)])
            try:
                metadata = pygccx_builder.build_model(
                    model, MATERIAL if material is None else material,
                    [FIXED] if constraints is None else constraints, list(loads),
                    face_centroids={"LOAD_FACE": [BOX_SIZE[0], BOX_SIZE[1] / 2, BOX_SIZE[2] / 2]},
                    **kwargs)
                model.write_ccx_input_file()
            except PipelineError as exc:
                error = exc
            dloads = [(load[1].name, tuple(load[2])) for step in model.steps
                      for keyword in step.step_keywords if isinstance(keyword, Dload)
                      for load in keyword.loads]
            steps = len(model.steps)
            keywords = len(model.model_keywords)
            transforms = [(k.nset.name, tuple(k.pnt_a), tuple(k.pnt_b), k.system.value[0])
                          for k in model.model_keywords if isinstance(k, Transform)]
        left = sorted(p.name for p in Path(tmp).glob("*.inp"))
        # WINDOWS-UNTESTED [W-089]: pygccx writes the deck with open(..., 'w') (os line ends) and it is read back here with read_text() (universal newlines), as the golden files are by the tests, so '\r\n' on Windows reads as '\n' on both sides | RISK: LOW | VERIFY: on Windows tests.test_centrifugal_deck_g712d GoldenDeckTests passes
        text = (Path(tmp) / "t.inp").read_text() if "t.inp" in left else ""
    return Deck(text, left, error, metadata, dloads, steps, keywords, transforms)


def golden_cases() -> dict[str, dict[str, Any]]:
    """The eight kinds of deck of a run WITHOUT a centrifugal load (the keyword arguments of
    build_deck, the element type left out)."""
    return {
        "force": {"loads": [FORCE]},
        "pressure": {"loads": [PRESSURE]},
        "gravity": {"loads": [FORCE], "gravity": parse_gravity({"direction": [0, -1, 0]})},
        "driven": {"constraints": [FIXED, DRIVEN]},
        "nlgeom": {"analysis": AnalysisOptions(nlgeom=True), "loads": [FORCE]},
        "plastic": {"analysis": AnalysisOptions(plasticity=True), "material": PLASTIC, "loads": [FORCE]},
        "modal": {"analysis": parse_analysis({"type": "modal", "modes": 5})},
        "buckling": {"analysis": parse_analysis({"type": "buckling", "modes": 3}), "loads": [PUSH]},
    }


def golden_name(kind: str, type_name: str) -> str:
    return f"{kind}_{type_name}.inp"


def golden_texts() -> dict[str, str]:
    """File name -> deck text of every golden case on every type of GOLDEN_TYPES. Raises when a case
    does not build (a golden is never written from a refusal)."""
    out = {}
    cases = golden_cases()
    for kind in GOLDEN_KINDS:
        for type_name in GOLDEN_TYPES:
            deck = build_deck(type_name, **cases[kind])
            if deck.error is not None or deck.left != ["t.inp"]:
                raise RuntimeError(f"golden {kind} {type_name} did not build: {deck.error!r} {deck.left}")
            out[golden_name(kind, type_name)] = deck.text
    return out
