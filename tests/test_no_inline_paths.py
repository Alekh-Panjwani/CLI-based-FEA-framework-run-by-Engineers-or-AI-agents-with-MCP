"""Guard: no production code outside core/run_layout.py builds a run-level path or names a file the
layout helper owns. Every place that does is listed below with its reason; a NEW inline literal
fails this test (and a stale entry fails it too), so the layout stays in one place.

What counts as an inline path piece: a string (or the text parts of an f-string) that is an operand of
the / operator or an argument of joinpath, glob, rglob, with_name, with_suffix, Path(...) or
os.path.join, and is a run-level folder name (setup, mesh, results, raw, report, runs, studies,
tagging, convergence), contains such a folder as a piece of a "a/b" path, names a file the helper owns,
or looks like a file name (an extension of a file this pipeline writes).

Run with:
    python -m unittest tests.test_no_inline_paths -v
"""

import ast
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".venv", "tests", "tests_windows", ".git", "__pycache__", "fixtures", "docs", "projects"}
LAYOUT_MODULE = "core/run_layout.py"

FOLDERS = {"setup", "mesh", "results", "raw", "report", "runs", "studies", "tagging", "convergence"}
OWNED_NAMES = (
    "run_config.py", "run_summary.txt", "tag_manifest.json", "run_meta.json", "setup.log", "_tagging.geo",
    "_hex_cross_section.geo", "_view_mesh.geo", "mesh.msh", "mesh_inputs", "mesh_state.json", "mesh.building.msh",
    "convergence_study.json", "report_", "pipeline_", "render_", "view_settings.json", "SOLVE_FAILED.txt",
    "parsed_results.npz", "solve_report.json", "plasticity_report.json", "summary.txt", "equilibrium.txt",
    "symmetry.txt", "validation.txt", "resource_stop", "validation_report.json", "spooles.out", "_solver.log",
)
FILE_LIKE = re.compile(r"\.(geo|json|txt|log|png|html|msh|npz|py|inp|frd|vtu|pvd|out|sta|cvg|dat|12d)$")
PATH_CALLS = {"joinpath", "glob", "rglob", "with_name", "with_suffix", "Path", "join"}

# (file, literal) -> why it is not a run-level path. Whole files are listed with literal None.
ALLOWED = {
    ("tools/hex_solve_benchmark.py", None):
        "a benchmark script for a removed project (left alone by the layout step's plan); it names its own old files",
    ("tools/hex_transfinite_proof.py", "_hex_transfinite_proof_output.msh"):
        "scratch output of a proof tool (tools/_hex_* is git-ignored), not a run file",
    ("view.py", "missing.frd"):
        "a placeholder name used only to build an error message when no result file exists",
    ("viewing/gmsh_viewer.py", "_view_tags.geo"):
        "scratch .geo for the geometry window (written to a temp folder), not a run file",
    ("viewing/gmsh_viewer.py", "_view_geometry.geo"):
        "scratch .geo for the geometry window (written to a temp folder), not a run file",
    ("core/materials/material_loader.py", ".json"): "the material library, not a run",
    ("core/materials/material_loader.py", "*.json"): "the material library, not a run",
    ("meshing/mesher.py", "job.json"): "temp hand-off file in a throw-away folder, not a run file",
    ("meshing/mesher.py", "result.json"): "temp hand-off file in a throw-away folder, not a run file",
    ("cli.py", "project_config.py"): "a project-level file, not a run-level one",
    ("meshing/mesh_state.py", "project_config.py"): "a project-level file, not a run-level one",
    ("run.py", "sweep_classifier.py"): "a tools script, not a run file",
    ("tagging/config_patch.py", "_old.py"): "temporary names used to diff two texts of a config",
    ("tagging/config_patch.py", "_new.py"): "temporary names used to diff two texts of a config",
    ("tools/convergence.py", "convergence_displacement.png"):
        "study plot name; the folder it is written to comes from run_layout.study_dir (open item: a helper for plot names)",
    ("tools/convergence.py", "convergence_stress.png"):
        "study plot name; the folder it is written to comes from run_layout.study_dir (open item: a helper for plot names)",
    ("tools/convergence.py", "convergence_peeq.png"):
        "study plot name; the folder it is written to comes from run_layout.study_dir (open item: a helper for plot names)",
}


def _strings(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.JoinedStr):
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                yield part.value
    elif isinstance(node, ast.IfExp):
        yield from _strings(node.body)
        yield from _strings(node.orelse)


def _is_inline_path_piece(text: str) -> bool:
    if text in FOLDERS or FILE_LIKE.search(text) or any(name in text for name in OWNED_NAMES):
        return True
    pieces = text.replace("\\", "/").split("/")
    return len(pieces) > 1 and any(piece in FOLDERS for piece in pieces)


def inline_path_pieces(source: str) -> list[tuple[int, str]]:
    """(line, text) of every inline path piece in a module's source."""
    found = []
    for node in ast.walk(ast.parse(source)):
        operands = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            operands = [node.left, node.right]
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in PATH_CALLS:
                operands = list(node.args)
        for operand in operands:
            for text in _strings(operand):
                if _is_inline_path_piece(text):
                    found.append((node.lineno, text))
    return found


def production_files():
    for path in sorted(REPO.rglob("*.py")):
        relative = path.relative_to(REPO)
        if any(part in SKIP_DIRS for part in relative.parts) or relative.as_posix() == LAYOUT_MODULE:
            continue
        yield relative.as_posix(), path


class NoInlinePathsTests(unittest.TestCase):
    def test_production_code_has_no_inline_run_paths_outside_the_allowlist(self):
        unexpected = []
        seen = set()
        for relative, path in production_files():
            for line, text in inline_path_pieces(path.read_text(encoding="utf-8")):
                if (relative, None) in ALLOWED:
                    seen.add((relative, None))
                elif (relative, text) in ALLOWED:
                    seen.add((relative, text))
                else:
                    unexpected.append(f"{relative}:{line}: {text!r}")
        self.assertEqual(unexpected, [], "an inline run-level path: build it through core/run_layout.py")
        self.assertEqual(sorted(set(ALLOWED) - seen, key=str), [], "a stale allowlist entry: remove it")

    def test_the_scanner_flags_an_inline_literal(self):
        for source in ('x = run_dir / "results" / "a.frd"', 'x = Path(d).joinpath("setup")',
                       'x = run_dir.glob("*.frd")', 'x = d / f"{job}.inp"', 'x = d / "tagging/tag_manifest.json"',
                       'x = d / ("mesh" if a else "b")', 'x = d / "report_r.html"', 'x = d / "resource_stop.json"'):
            with self.subTest(source):
                self.assertTrue(inline_path_pieces(source), source)

    def test_the_scanner_passes_helper_calls(self):
        self.assertEqual(inline_path_pieces("x = run_layout.results_dir(run_dir) / name"), [])
        self.assertEqual(inline_path_pieces('print("results are in", folder)'), [])


if __name__ == "__main__":
    unittest.main()
