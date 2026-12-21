"""
FEA_NO_GUI is honoured by the ParaView launcher, the PyVista results window, `fea view`
(--paraview / --results) and every browser open of a report (G2.38.2.a). With it set and
non-empty no Popen, no `open -a`, no Plotter.show and no webbrowser.open is ever called;
unset or empty each opener is called exactly once. All openers are spies: no window opens.

Run with:
    python -m unittest tests.test_no_gui_windows -v
"""

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pyvista as pv

import cli
import view
from core import run_layout
from core.logging_setup import PipelineError
from viewing import paraview_launcher as pl
from viewing import increments, quick_view, report_writer, view_settings, vtu_export

from tests import _project_builder as beam

APP = Path("/Applications/ParaView-5.12.app")
VTU = Path("/tmp/not_a_real/result.vtu")


def _flag(value):
    patch = mock.patch.dict(os.environ, {"FEA_NO_GUI": value})
    patch.start()
    return patch


class _FlagCase(unittest.TestCase):
    FLAG = "1"

    def setUp(self):
        patch = _flag(self.FLAG)
        self.addCleanup(patch.stop)


class ParaViewLauncherGuard(_FlagCase):
    def test_no_popen_and_no_open_call_under_the_flag(self):
        runner, popen = mock.Mock(), mock.Mock()
        for platform, found in (("darwin", (APP, "bundle")), ("linux", (Path("/x/paraview"), "exe")),
                                ("win32", (Path("C:/p/paraview.exe"), "exe"))):
            with mock.patch.object(pl, "find_paraview", return_value=found) as finder:
                ok, message = pl.launch(VTU, platform=platform, runner=runner, popen=popen,
                                        sleep=lambda s: None)
            self.assertFalse(ok)
            self.assertIn("FEA_NO_GUI", message)
            self.assertNotIn("Sent to ParaView", message)
            finder.assert_not_called()      # the check comes before any launcher lookup
        runner.assert_not_called()
        popen.assert_not_called()

    def test_real_subprocess_entry_points_never_called(self):
        with mock.patch.object(subprocess, "Popen") as popen, \
                mock.patch.object(subprocess, "run") as run:
            ok, _ = pl.launch(VTU)
        self.assertFalse(ok)
        popen.assert_not_called()
        run.assert_not_called()


class ParaViewLauncherUnset(_FlagCase):
    FLAG = ""

    def test_each_platform_calls_its_opener_exactly_once(self):
        runner = mock.Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
        with mock.patch.object(pl, "find_paraview", return_value=(APP, "bundle")):
            ok, _ = pl.launch(VTU, platform="darwin", runner=runner, popen=mock.Mock(), sleep=lambda s: None)
        self.assertTrue(ok)
        runner.assert_called_once()
        popen = mock.Mock()
        popen.return_value.poll.return_value = None
        with mock.patch.object(pl, "find_paraview", return_value=(Path("/x/paraview"), "exe")):
            ok, _ = pl.launch(VTU, platform="linux", runner=mock.Mock(), popen=popen, sleep=lambda s: None)
        self.assertTrue(ok)
        popen.assert_called_once()


def _project_with_results(tmp):
    project = beam.make_project(Path(tmp), previous_run="t0")
    results = run_layout.results_dir(run_layout.run_root(project, "t0"))
    results.mkdir(parents=True, exist_ok=True)
    return project, results


class ViewCommandGuard(_FlagCase):
    def _main(self, project, extra):
        out = io.StringIO()
        with mock.patch.object(increments, "resolve_increment", return_value=1), \
                mock.patch.object(increments, "increment_caption", return_value="increment 1 of 1"), \
                redirect_stdout(out):
            code = view.main([str(project), "t0", *extra])
        return code, out.getvalue()

    def test_view_paraview_refuses_with_exit_1_and_no_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _ = _project_with_results(tmp)
            with mock.patch.object(vtu_export, "find_vtu", return_value=VTU), \
                    mock.patch.object(subprocess, "Popen") as popen, \
                    mock.patch.object(subprocess, "run") as run:
                code, out = self._main(project, ["--paraview"])
        self.assertEqual(code, 1)
        self.assertIn("FEA_NO_GUI", out)
        self.assertNotIn("Once open", out)
        self.assertNotIn("Sent to ParaView", out)
        popen.assert_not_called()
        run.assert_not_called()

    def test_view_results_without_screenshot_refuses_and_saves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _ = _project_with_results(tmp)
            with mock.patch.object(vtu_export, "find_vtu", return_value=VTU), \
                    mock.patch.object(quick_view, "quick_view") as qv, \
                    mock.patch.object(view_settings, "save_field_settings") as save:
                code, out = self._main(project, ["--results"])
        self.assertEqual(code, 1)
        self.assertIn("FEA_NO_GUI", out)
        qv.assert_not_called()
        save.assert_not_called()

    def test_view_results_refusal_without_saved_view_line(self):
        saved = {"scale": 2.0, "show_undeformed": True}
        with tempfile.TemporaryDirectory() as tmp:
            project, _ = _project_with_results(tmp)
            with mock.patch.object(vtu_export, "find_vtu", return_value=VTU), \
                    mock.patch.object(view_settings, "field_settings", return_value=saved), \
                    mock.patch.object(quick_view, "quick_view") as qv:
                code, out = self._main(project, ["--results"])
        self.assertEqual(code, 1)
        self.assertIn("FEA_NO_GUI", out)
        self.assertNotIn("Using the saved view", out)
        qv.assert_not_called()

    def test_view_results_with_screenshot_still_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _ = _project_with_results(tmp)
            with mock.patch.object(vtu_export, "find_vtu", return_value=VTU), \
                    mock.patch.object(quick_view, "quick_view", return_value={}) as qv, \
                    mock.patch.object(view_settings, "save_field_settings") as save:
                code, _ = self._main(project, ["--results", "--screenshot", str(Path(tmp) / "a.png")])
        self.assertEqual(code, 0)
        qv.assert_called_once()
        save.assert_not_called()      # off-screen render is never recorded as "looked at"


class ViewCommandUnset(_FlagCase):
    FLAG = ""

    def test_paraview_launch_called_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            project, _ = _project_with_results(tmp)
            with mock.patch.object(vtu_export, "find_vtu", return_value=VTU), \
                    mock.patch.object(pl, "launch", return_value=(True, "  Sent to ParaView (x).")) as launch, \
                    redirect_stdout(io.StringIO()) as out:
                code = view.main([str(project), "t0", "--paraview"])
        self.assertEqual(code, 0)
        launch.assert_called_once()
        self.assertIn("Once open", out.getvalue())


def _write_vtu(path: Path) -> Path:
    grid = pv.ImageData(dimensions=(4, 3, 3), spacing=(10, 2, 2)).cast_to_unstructured_grid()
    points = np.asarray(grid.points)
    grid.point_data["U"] = np.column_stack([np.zeros(len(points)), points[:, 0] * 0.01, np.zeros(len(points))])
    grid.point_data["S_Mises"] = points[:, 0] + 1.0
    grid.save(str(path))
    return path


class QuickViewGuard(_FlagCase):
    def test_no_plotter_and_no_show_under_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            vtu = _write_vtu(Path(tmp) / "m.vtu")
            with mock.patch.object(pv, "Plotter") as plotter_class, \
                    mock.patch.object(pv.Plotter, "show", create=True) as show:
                with self.assertRaises(PipelineError) as caught:
                    quick_view.quick_view(vtu)
        self.assertIn("FEA_NO_GUI", str(caught.exception))
        plotter_class.assert_not_called()
        show.assert_not_called()

    def test_screenshot_still_writes_the_png_under_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            vtu = _write_vtu(Path(tmp) / "m.vtu")
            png = Path(tmp) / "out" / "shot.png"
            real = pv.Plotter
            made = []

            def off_screen_plotter(**kw):
                made.append(kw.get("off_screen"))
                return real(off_screen=True, window_size=kw.get("window_size", [400, 300]))

            with mock.patch.object(pv, "Plotter", off_screen_plotter), \
                    mock.patch.object(real, "show") as show:
                summary = quick_view.quick_view(vtu, screenshot=png)
            self.assertTrue(png.is_file())
            self.assertEqual(summary["screenshot"], str(png))
            self.assertEqual(made, [True])
            show.assert_not_called()


class QuickViewUnset(_FlagCase):
    FLAG = ""

    def test_show_called_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            vtu = _write_vtu(Path(tmp) / "m.vtu")
            real = pv.Plotter
            with mock.patch.object(pv, "Plotter",
                                   lambda **kw: real(off_screen=True, window_size=kw.get("window_size", [400, 300]))), \
                    mock.patch.object(real, "show") as show, redirect_stdout(io.StringIO()):
                quick_view.quick_view(vtu)
            show.assert_called_once()


class ReportBrowserGuard(_FlagCase):
    def _saved(self, tmp):
        project = beam.make_project(Path(tmp), previous_run="t0")
        path = run_layout.ensure_parent(run_layout.report_file(run_layout.run_root(project, "t0"), "t0"))
        path.write_text("<html></html>", encoding="utf-8")
        return project, path

    def test_open_saved_report_skips_with_one_line_and_never_calls_any_opener(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, path = self._saved(tmp)
            injected = mock.Mock()
            out = io.StringIO()
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                    mock.patch("webbrowser.open") as real_open, redirect_stdout(out):
                self.assertIsNone(cli.open_saved_report("beamcopy", "t0", opener=injected))
                self.assertIsNone(cli.open_saved_report("beamcopy", "t0"))
            injected.assert_not_called()
            real_open.assert_not_called()
            self.assertEqual(out.getvalue().count("FEA_NO_GUI"), 2)
            self.assertNotIn("Opened", out.getvalue())
            self.assertTrue(path.is_file())

    def test_open_report_command_exits_1_and_names_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._saved(tmp)
            out = io.StringIO()
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                    mock.patch("webbrowser.open") as real_open, redirect_stdout(out):
                code = cli.main(["open-report", "beamcopy", "t0"])
            self.assertEqual(code, 1)
            real_open.assert_not_called()
            self.assertIn("FEA_NO_GUI", out.getvalue())
            self.assertNotIn("Opened", out.getvalue())

    def test_report_auto_open_prints_one_line_and_writes_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="t0")
            html_path = run_layout.report_file(run_layout.run_root(project, "t0"), "t0")
            out = io.StringIO()
            with mock.patch.object(report_writer.webbrowser, "open") as opener, redirect_stdout(out):
                self._write(project, auto_open=True)
            opener.assert_not_called()
            self.assertEqual(out.getvalue().count("FEA_NO_GUI"), 1)
            self.assertTrue(html_path.is_file())

    def _write(self, project, auto_open):
        run_dir = run_layout.run_root(project, "t0")
        with mock.patch.object(report_writer, "build_report", return_value=("<html></html>", {})):
            return report_writer.write_report("beamcopy", "t0", run_dir,
                                              run_layout.results_dir(run_dir), auto_open=auto_open)


class ReportBrowserUnset(ReportBrowserGuard):
    FLAG = ""

    def test_open_saved_report_skips_with_one_line_and_never_calls_any_opener(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, path = self._saved(tmp)
            injected = mock.Mock()
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), redirect_stdout(io.StringIO()):
                self.assertEqual(cli.open_saved_report("beamcopy", "t0", opener=injected), path)
            injected.assert_called_once()

    def test_open_report_command_exits_1_and_names_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._saved(tmp)
            with mock.patch.object(cli, "PROJECTS_DIR", Path(tmp)), \
                    mock.patch("webbrowser.open", return_value=True) as real_open, \
                    redirect_stdout(io.StringIO()):
                code = cli.main(["open-report", "beamcopy", "t0"])
            self.assertEqual(code, 0)
            real_open.assert_called_once()

    def test_report_auto_open_prints_one_line_and_writes_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = beam.make_project(Path(tmp), previous_run="t0")
            with mock.patch.object(report_writer.webbrowser, "open") as opener, \
                    redirect_stdout(io.StringIO()):
                self._write(project, auto_open=True)
            opener.assert_called_once()


if __name__ == "__main__":
    unittest.main()
