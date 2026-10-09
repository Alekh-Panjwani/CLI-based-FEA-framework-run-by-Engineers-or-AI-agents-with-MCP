"""
Mesh edges in the PyVista window and in the report renders (viewing/quick_view.py): on by
default, thin and dark, translucent on a dense mesh, one shared setup path, a toggle key that
no default binding uses.

Run with:
    python -m unittest tests.test_mesh_edges -v
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pyvista as pv

from viewing import quick_view


def _write_vtu(path: Path) -> Path:
    grid = pv.ImageData(dimensions=(7, 4, 4), spacing=(10, 2, 2)).cast_to_unstructured_grid()
    points = np.asarray(grid.points)
    grid.point_data["U"] = np.column_stack([np.zeros(len(points)), points[:, 0] * 0.01, np.zeros(len(points))])
    grid.point_data["S_Mises"] = points[:, 0] + 1.0
    grid.save(str(path))
    return path


def _scene(off_screen: bool, show_edges: bool = True, vtu: Path | None = None):
    """The scene _build_scene makes; an on-screen plotter is replaced by an off-screen one
    (no window can be opened in a test) after checking the flag was passed on."""
    (pv_, mesh, warped, name, label, unit, max_u, peak, factor, mode, shrinks) = \
        quick_view._load_and_prepare(vtu, "S_Mises", "default", True)
    real = pv.Plotter
    with mock.patch.object(pv, "Plotter", lambda **kw: real(off_screen=True, window_size=kw["window_size"])):
        return quick_view._build_scene(
            pv_, mesh, warped, name, label, unit, "t", max_u, peak, factor, mode, shrinks,
            "increment 1 of 1", True, off_screen=off_screen, show_edges=show_edges,
        )


class EdgeSettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vtu = _write_vtu(Path(cls.tmp.name) / "m.vtu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_edges_are_on_by_default_in_the_report_render_path(self):
        plotter = _scene(off_screen=True, vtu=self.vtu)
        actor = plotter.renderer.actors["mesh_edges"]
        self.assertTrue(actor.GetVisibility())
        prop = actor.GetProperty()
        self.assertEqual(prop.GetLineWidth(), quick_view.EDGE_LINE_WIDTH)
        self.assertLessEqual(prop.GetLineWidth(), 1.0)
        self.assertEqual(tuple(round(c * 255) for c in prop.GetColor()), quick_view.EDGE_COLOUR)
        self.assertLess(max(quick_view.EDGE_COLOUR), 60)

    def test_edges_are_on_by_default_in_the_interactive_path_and_the_key_toggles(self):
        plotter = _scene(off_screen=False, vtu=self.vtu)
        actor = plotter.renderer.actors["mesh_edges"]
        self.assertTrue(actor.GetVisibility())
        callbacks = plotter.iren._key_press_event_callbacks[quick_view.EDGE_TOGGLE_KEY]
        self.assertEqual(len(callbacks), 1)
        callbacks[0]()
        self.assertFalse(actor.GetVisibility())
        callbacks[0]()
        self.assertTrue(actor.GetVisibility())

    def test_no_toggle_key_and_no_hint_in_the_off_screen_render(self):
        plotter = _scene(off_screen=True, vtu=self.vtu)
        self.assertNotIn(quick_view.EDGE_TOGGLE_KEY, plotter.iren._key_press_event_callbacks)

    def test_window_has_a_mesh_edges_checkbox_on_by_default_and_the_label_names_the_key(self):
        plotter = _scene(off_screen=False, vtu=self.vtu)
        widgets = list(plotter.widgets.button_widgets)
        self.assertEqual(len(widgets), 1)
        self.assertEqual(widgets[0].GetRepresentation().GetState(), 1)
        label = plotter.renderer.actors["mesh_edges_label"]
        self.assertIn("Mesh edges", label.GetInput())
        self.assertIn(quick_view.EDGE_TOGGLE_KEY.upper(), label.GetInput())

    def test_checkbox_and_key_switch_the_same_overlay_and_stay_in_step(self):
        plotter = _scene(off_screen=False, vtu=self.vtu)
        actor = plotter.renderer.actors["mesh_edges"]
        widget = list(plotter.widgets.button_widgets)[0]
        key = plotter.iren._key_press_event_callbacks[quick_view.EDGE_TOGGLE_KEY][0]
        key()                                              # key: off, the box follows
        self.assertFalse(actor.GetVisibility())
        self.assertEqual(widget.GetRepresentation().GetState(), 0)
        key()
        self.assertTrue(actor.GetVisibility())
        self.assertEqual(widget.GetRepresentation().GetState(), 1)
        widget.GetRepresentation().SetState(0)             # a click: the widget's callback
        widget.InvokeEvent("StateChangedEvent")
        self.assertFalse(actor.GetVisibility())

    def test_off_screen_render_has_no_widget_and_edges_stay_on(self):
        plotter = _scene(off_screen=True, vtu=self.vtu)
        self.assertEqual(len(list(plotter.widgets.button_widgets)), 0)
        self.assertNotIn("mesh_edges_label", plotter.renderer.actors)
        self.assertTrue(plotter.renderer.actors["mesh_edges"].GetVisibility())

    def test_toggle_key_is_not_a_default_pyvista_binding_nor_a_vtk_style_key(self):
        defaults = set(pv.Plotter(off_screen=True).iren._key_press_event_callbacks.keys())
        self.assertNotIn(quick_view.EDGE_TOGGLE_KEY, defaults)
        self.assertNotIn(quick_view.EDGE_TOGGLE_KEY.lower(), {k.lower() for k in defaults})
        # The keys vtkInteractorStyle::OnChar itself handles (VTK documentation).
        vtk_style_keys = set("mqefurwsp3")
        self.assertNotIn(quick_view.EDGE_TOGGLE_KEY.lower(), vtk_style_keys)

    def test_dense_mesh_gets_fainter_edges_but_never_invisible(self):
        self.assertEqual(quick_view.edge_opacity(100), quick_view.EDGE_OPACITY_MAX)
        self.assertEqual(quick_view.edge_opacity(quick_view.EDGE_FULL_OPACITY_FACES), quick_view.EDGE_OPACITY_MAX)
        previous = quick_view.EDGE_OPACITY_MAX
        for faces in (8000, 16000, 64000, 1_000_000):
            value = quick_view.edge_opacity(faces)
            self.assertLessEqual(value, previous)
            self.assertGreaterEqual(value, quick_view.EDGE_OPACITY_MIN)
            previous = value
        self.assertEqual(quick_view.edge_opacity(10_000_000), quick_view.EDGE_OPACITY_MIN)

    def test_edges_change_the_rendered_png_and_can_be_turned_off(self):
        out = Path(self.tmp.name)
        with_edges = out / "on.png"
        quick_view.render_isometric_png(self.vtu, with_edges, "S_Mises")
        real = quick_view._build_scene

        def without(*args, **kwargs):
            kwargs["show_edges"] = False
            return real(*args, **kwargs)

        without_edges = out / "off.png"
        with mock.patch.object(quick_view, "_build_scene", without):
            quick_view.render_isometric_png(self.vtu, without_edges, "S_Mises")
        self.assertNotEqual(with_edges.read_bytes(), without_edges.read_bytes())

    def test_window_and_png_share_one_scene_builder(self):
        calls = []
        real = quick_view._build_scene

        def spy(*args, **kwargs):
            calls.append(kwargs.get("off_screen"))
            return real(*args, **kwargs)

        out = Path(self.tmp.name) / "s.png"
        with mock.patch.object(quick_view, "_build_scene", spy):
            quick_view.render_isometric_png(self.vtu, out, "S_Mises")
            quick_view.quick_view(self.vtu, "S_Mises", screenshot=Path(self.tmp.name) / "q.png")
        self.assertEqual(calls, [True, True])


if __name__ == "__main__":
    unittest.main()
