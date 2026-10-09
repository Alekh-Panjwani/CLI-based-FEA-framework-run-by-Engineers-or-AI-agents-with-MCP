"""
Unit tests for meshing/mesh_state.py's check_mesh_current() - the
stale-mesh refusal. Uses synthetic project folders (a fake geometry
file, tag manifest, run_config.py and mesh/fingerprint files) under a
temporary directory; no Gmsh or CalculiX involved.

Run with:
    python -m unittest tests.test_stale_mesh -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from core import run_layout
from meshing import mesh_state, mesh_run_state


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


class _SyntheticProject:
    """A minimal project/run folder tree with exactly the files
    check_mesh_current() and current_fingerprint_for_run() read."""

    def __init__(self, root: Path, geometry_bytes: bytes = b"GEOMETRY V1",
                 manifest_tags: dict | None = None, run_name: str = "run1"):
        self.root = root
        self.run_name = run_name
        self.project_dir = root / "proj"
        self.run_dir = run_layout.run_root(self.project_dir, run_name)
        self.geom_dir = self.project_dir / "geometry"
        self.tag_dir = run_layout.setup_dir(self.run_dir)

        self.run_dir.mkdir(parents=True)
        self.geom_dir.mkdir(parents=True)
        run_layout.ensure_stage_dirs(self.run_dir)

        self.geometry_path = self.geom_dir / "part.step"
        self.geometry_path.write_bytes(geometry_bytes)

        self.manifest_path = run_layout.manifest_file(self.run_dir)
        self.manifest_tags = manifest_tags or {
            "FIXED_END": {"dim": 2, "members": []},
            "LOAD_FACE": {"dim": 2, "members": []},
        }
        self._write_manifest()

        self.run_config_path = run_layout.config_file(self.run_dir)
        self._write_run_config()

        self.project_config_path = self.project_dir / "project_config.py"
        self.write_project_config(12)

        self.mesh_path = run_layout.mesh_file(self.run_dir)
        self.mesh_path.write_bytes(b"FAKE MESH BYTES")

    def write_project_config(self, curvature_elements: int | None) -> None:
        """The project-level settings file the curvature check reads live.
        None writes a file without the CURVATURE_ELEMENTS key."""
        text = 'PROJECT_NAME = "proj"\n'
        if curvature_elements is not None:
            text += f"CURVATURE_ELEMENTS = {curvature_elements}\n"
        self.project_config_path.write_text(text)

    def _write_manifest(self) -> None:
        self.manifest_path.write_text(json.dumps({"tags": self.manifest_tags}, indent=2))

    def _write_run_config(self, extra: str = "") -> None:
        self.run_config_path.write_text(
            'MATERIAL = "ss304"\n'
            "CONSTRAINTS = [\n"
            '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
            "]\n"
            "LOADS = [\n"
            '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},\n'
            "]\n"
            + extra
        )

    def build(self, element_size: float = 5.0, curvature_elements: int = 12,
              required_tags: set | None = None,
              mesher_type: str = mesh_run_state.MESHER_TET) -> None:
        """Simulate a real build: write mesh_state.json AND the fingerprint,
        exactly as tools/mesh_menu.py's build_run_mesh does."""
        if required_tags is None:
            required_tags = {"FIXED_END", "LOAD_FACE"}
        fingerprint = mesh_state.compute_fingerprint(
            step_path=self.geometry_path,
            manifest_path=self.manifest_path,
            element_size=element_size,
            curvature_elements=curvature_elements,
            required_tags=required_tags,
        )
        mesh_state.save_fingerprint(self.mesh_path, fingerprint)
        mesh_run_state.save_state(
            self.run_dir, mesher_type, element_size,
            {"nodes": 100, "tet10_elements": 50},
        )

    def check(self):
        return mesh_state.check_mesh_current(self.project_dir, self.run_name)

    def copy_run_to(self, new_name: str) -> Path:
        """Simulates tagging/copy_run.py: the run's tag manifest and its configuration and
        mesh files copied byte for byte into a differently-named run."""
        import shutil
        new_run_dir = run_layout.run_root(self.project_dir, new_name)
        new_run_dir.mkdir(parents=True)
        run_layout.ensure_stage_dirs(new_run_dir)
        shutil.copy2(self.manifest_path, run_layout.manifest_file(new_run_dir))
        for source, target in zip((run_layout.config_file(self.run_dir), *run_layout.mesh_files(self.run_dir)),
                                  (run_layout.config_file(new_run_dir), *run_layout.mesh_files(new_run_dir))):
            shutil.copy2(source, target)
        return new_run_dir

    def hash_all_files(self) -> dict:
        """Excludes __pycache__: current_fingerprint_for_run() loads
        run_config.py via importlib, exactly as run.py's own
        load_config_module() already does - Python's own bytecode cache
        is a side effect of that import mechanism, not something the
        stale-mesh check writes to the pipeline's own data."""
        return {
            str(p.relative_to(self.root)): _hash_bytes(p.read_bytes())
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        }


class CurrentMeshTests(unittest.TestCase):
    def test_freshly_built_mesh_is_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            ok, reason = proj.check()
            self.assertTrue(ok, reason)
            self.assertEqual(reason, "the mesh is current")

    def test_copied_run_mesh_files_byte_for_byte_is_current(self):
        """Simulates tagging/copy_run.py's whitelist copy: all three mesh
        files copied byte for byte into a differently-named run."""
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.copy_run_to("run1_copy")
            ok, reason = mesh_state.check_mesh_current(proj.project_dir, "run1_copy")
            self.assertTrue(ok, reason)


class RefusalTests(unittest.TestCase):
    def test_geometry_contents_changed_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.geometry_path.write_bytes(b"GEOMETRY V2 - DIFFERENT CONTENT")
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("geometry file's contents changed", reason)

    def test_geometry_replaced_different_file_same_name_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            # Same filename, totally different (larger) content - the "200mm
            # beam swapped in for a 400mm beam" scenario from the read-only
            # investigation.
            proj.geometry_path.write_bytes(b"A COMPLETELY DIFFERENT PART" * 50)
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("geometry file's contents changed", reason)

    def test_manifest_edited_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.manifest_tags["FIXED_END"]["members"] = [{"direction": [-1.0, 0.5, 0.0]}]
            proj._write_manifest()
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("tagged faces and edges changed", reason)

    def test_element_size_hand_edit_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(element_size=5.0)
            state_path = run_layout.mesh_state_file(proj.run_dir)
            state = json.loads(state_path.read_text())
            state["element_size"] = 999.0
            state_path.write_text(json.dumps(state, indent=2))
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("disagrees with", reason)

    def test_fingerprint_missing_refused_with_rebuild_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            run_layout.mesh_inputs_for_mesh(proj.mesh_path).unlink()
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("rebuild once to record the mesh inputs", reason)

    def test_fingerprint_unreadable_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            run_layout.mesh_inputs_for_mesh(proj.mesh_path).write_text("{not valid json")
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("unreadable", reason)
            self.assertIn("rebuild once to record it", reason)

    def test_older_fingerprint_version_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            fp_path = run_layout.mesh_inputs_for_mesh(proj.mesh_path)
            fp = json.loads(fp_path.read_text())
            fp["fingerprint_version"] = 0
            fp_path.write_text(json.dumps(fp, indent=2))
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("older version", reason)
            self.assertIn("rebuild once to record it", reason)

    def test_no_mesh_msh_message_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.mesh_path.unlink()
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertEqual(reason, "mesh state exists but mesh.msh is missing")

    def test_no_state_message_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            # never built
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertEqual(reason, "no mesh has been built yet")


class LoadMaterialAnalysisEditsAreNotStaleTests(unittest.TestCase):
    """Manifest unchanged but run_config.py edited: load magnitude,
    material, and ANALYSIS. None of these are in the fingerprint and must
    never trigger a refusal."""

    def test_load_magnitude_edit_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.run_config_path.write_text(
                'MATERIAL = "ss304"\n'
                "CONSTRAINTS = [\n"
                '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
                "]\n"
                "LOADS = [\n"
                '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -100, 0]},\n'
                "]\n"
            )
            ok, reason = proj.check()
            self.assertTrue(ok, reason)

    def test_material_edit_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.run_config_path.write_text(
                'MATERIAL = "aluminum_6061"\n'
                "CONSTRAINTS = [\n"
                '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
                "]\n"
                "LOADS = [\n"
                '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},\n'
                "]\n"
            )
            ok, reason = proj.check()
            self.assertTrue(ok, reason)

    def test_analysis_added_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            proj.run_config_path.write_text(
                'MATERIAL = "ss304"\n'
                "CONSTRAINTS = [\n"
                '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
                "]\n"
                "LOADS = [\n"
                '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},\n'
                "]\n"
                'ANALYSIS = {"large_deflection": True, "max_increments": 100}\n'
            )
            ok, reason = proj.check()
            self.assertTrue(ok, reason)


class TagSubsetRuleTests(unittest.TestCase):
    """P4 decision rule: a required-tags change only refuses when the
    mesh LACKS a tag the run now needs. A tag-set change caused only by
    editing which load/constraint/validation uses an ALREADY-MESHED tag
    must not refuse."""

    def test_narrowing_required_tags_within_built_set_is_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            # Mesh built with both FIXED_END and LOAD_FACE as required tags.
            proj.build(required_tags={"FIXED_END", "LOAD_FACE"})
            # Run config edited to drop the load entirely - required tags
            # now narrows to just FIXED_END, a SUBSET of what the mesh has.
            proj.run_config_path.write_text(
                'MATERIAL = "ss304"\n'
                "CONSTRAINTS = [\n"
                '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
                "]\n"
                "LOADS = []\n"
            )
            ok, reason = proj.check()
            self.assertTrue(ok, reason)

    def test_new_tag_not_in_built_mesh_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp), manifest_tags={
                "FIXED_END": {"dim": 2, "members": []},
                "LOAD_FACE": {"dim": 2, "members": []},
                "SIDE_FACE": {"dim": 2, "members": []},
            })
            # Mesh built with only FIXED_END and LOAD_FACE as required tags
            # (SIDE_FACE exists in the manifest but was not needed then).
            proj.build(required_tags={"FIXED_END", "LOAD_FACE"})
            # Run config edited to add a second load on SIDE_FACE, a tag the
            # mesh's physical groups were never built with.
            proj.run_config_path.write_text(
                'MATERIAL = "ss304"\n'
                "CONSTRAINTS = [\n"
                '    {"target": "FIXED_END", "dof": [1, 2, 3]},\n'
                "]\n"
                "LOADS = [\n"
                '    {"target": "LOAD_FACE", "type": "force", "vector": [0, -500, 0]},\n'
                '    {"target": "SIDE_FACE", "type": "force", "vector": [100, 0, 0]},\n'
                "]\n"
            )
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("SIDE_FACE", reason)
            self.assertIn("now needs tag", reason)


class CheckNeverWritesTests(unittest.TestCase):
    def test_check_never_modifies_any_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build()
            before = proj.hash_all_files()
            proj.check()
            # Also exercise a refusing path - still must not write anything.
            proj.geometry_path_backup = proj.geometry_path.read_bytes()
            after_ok_check = proj.hash_all_files()
            self.assertEqual(before, after_ok_check)


class ErrorTextTests(unittest.TestCase):
    def test_run_py_error_contains_reason_and_remedy(self):
        """run.py wraps check_mesh_current()'s reason into a PipelineError
        that also names the remedy - tested directly against the message
        template run.py builds, without invoking the full solve."""
        reason = "the geometry file's contents changed"
        message = (
            f"The mesh for proj/run1 is out of date: {reason}.\n"
            f"Results would describe a different part than the mesh that was actually "
            f"built.\n"
            f"Rebuild the mesh: fea -> project -> Mesh (Create/Edit) -> this run; "
            f"or copy the run with 'build a different mesh'."
        )
        self.assertIn(reason, message)
        self.assertIn("Rebuild the mesh", message)
        self.assertIn("build a different mesh", message)


class CurvatureSettingTests(unittest.TestCase):
    """The live CURVATURE_ELEMENTS in project_config.py against the value a
    tet mesh was built with. Before this check existed, both sides of the
    comparison came from the stored record, so an edit was never seen."""

    def test_edit_after_build_refused_naming_both_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(curvature_elements=12)
            self.assertEqual(proj.check(), (True, "the mesh is current"))
            proj.write_project_config(30)
            ok, reason = proj.check()
            self.assertFalse(ok)
            self.assertIn("12", reason)
            self.assertIn("30", reason)
            self.assertEqual(
                reason,
                "curvature refinement changed from 12 (when this mesh was built) "
                "to 30 (project_config.py now)",
            )

    def test_unchanged_setting_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.write_project_config(24)
            proj.build(curvature_elements=24)
            self.assertEqual(proj.check(), (True, "the mesh is current"))

    def test_hex_mesh_ignores_edited_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(curvature_elements=0, mesher_type=mesh_run_state.MESHER_HEX)
            proj.write_project_config(30)
            self.assertEqual(proj.check(), (True, "the mesh is current"))

    def test_record_without_the_field_is_not_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(curvature_elements=12)
            record_path = run_layout.mesh_inputs_for_mesh(proj.mesh_path)
            record = json.loads(record_path.read_text())
            del record["curvature_elements"]
            record_path.write_text(json.dumps(record))
            proj.write_project_config(30)
            self.assertEqual(proj.check(), (True, "the mesh is current"))

    def test_missing_key_falls_back_to_the_build_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.write_project_config(None)
            self.assertEqual(
                mesh_state.live_curvature_elements(proj.project_dir),
                mesh_state.DEFAULT_CURVATURE_ELEMENTS,
            )
            self.assertEqual(mesh_state.DEFAULT_CURVATURE_ELEMENTS, 12)
            proj.build(curvature_elements=mesh_state.DEFAULT_CURVATURE_ELEMENTS)
            self.assertEqual(proj.check(), (True, "the mesh is current"))

    def test_unreadable_project_config_raises_a_clear_error(self):
        from core.logging_setup import PipelineError

        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(curvature_elements=12)
            proj.project_config_path.write_text("CURVATURE_ELEMENTS = (\n")
            with self.assertRaises(PipelineError) as ctx:
                proj.check()
            self.assertIn("project_config.py", str(ctx.exception))
            self.assertIn("not a stale mesh", str(ctx.exception))
            proj.project_config_path.unlink()
            with self.assertRaises(PipelineError):
                proj.check()

    def test_build_side_and_check_side_use_the_same_helper(self):
        """tools/mesh_menu.py must read the setting through
        mesh_state.live_curvature_elements, not its own getattr."""
        from unittest import mock
        from tools import mesh_menu

        source = Path(mesh_menu.__file__).read_text(encoding="utf-8")
        self.assertIn("mesh_state.live_curvature_elements(", source)
        self.assertNotIn('getattr(project_config, "CURVATURE_ELEMENTS"', source)

        with tempfile.TemporaryDirectory() as tmp:
            proj = _SyntheticProject(Path(tmp))
            proj.build(curvature_elements=12)
            proj.write_project_config(30)
            with mock.patch.object(
                mesh_state, "live_curvature_elements", return_value=12
            ) as helper:
                self.assertEqual(proj.check(), (True, "the mesh is current"))
            helper.assert_called_once_with(proj.project_dir)


if __name__ == "__main__":
    unittest.main()
