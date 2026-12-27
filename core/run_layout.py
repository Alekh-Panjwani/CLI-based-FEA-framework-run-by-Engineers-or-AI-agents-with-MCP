"""Where everything of a run lives - the ONE place that knows the folder layout.

Every reader and writer of a run's files builds its paths with the functions below, so a change
of where a file lives is a change of the table at the top of this module and nowhere else.

Words used here:
  project folder   projects/<project>
  run folder       the RUN ROOT, projects/<project>/runs/<run>
  ref              the name a person types for a run ("r_lin"); one string everywhere a run name is
                   accepted
  jobname          the CalculiX job name, "<project>_<run>"; every solver file starts with it

The table _LAYOUT maps a file key to (folder parts below the run root, file name). The file name may
contain {stem} (the run's file stem), {job} (the jobname) or {field} (a result field).
"""

import os
import re
from pathlib import Path

RUNS_FOLDER = "runs"

# key -> (folder parts below the run root, file name)
_LAYOUT = {
    "config":            ((), "run_config.py"),
    "summary":           ((), "run_summary.txt"),
    "resource_stop":     ((), "resource_stop.json"),
    "report":            (("report",), "report_{stem}.html"),
    "report_data":       (("report",), "report_data_{stem}.json"),
    "pipeline_log":      (("results", "raw"), "pipeline_{stem}.log"),
    "render":            (("report",), "render_{stem}_{field}.png"),
    "render_whole":      (("report",), "render_{stem}.png"),
    "view_settings":     (("results", "raw"), "view_settings.json"),
    # The pictures of the machine door `fea view-picture <project> <run> --field F --json`
    # (GM.20.2.c1): one PNG per field, a second one per field and increment when an increment was
    # named. They lie under results/, so a run start removes them with the results they show. The
    # file name holds no run name: a rename of the run leaves nothing to rename here.
    "picture":           (("results", "pictures"), "{field}.png"),
    "picture_increment": (("results", "pictures"), "{field}_inc{increment}.png"),
    "record":            (("setup",), "run_meta.json"),
    "manifest":          (("setup",), "tag_manifest.json"),
    "tagging_geo":       (("setup",), "_tagging.geo"),
    "setup_log":         (("setup",), "setup.log"),
    "hex_geo":           (("mesh",), "_hex_cross_section.geo"),
    "mesh":              (("mesh",), "mesh.msh"),
    "mesh_inputs":       (("mesh",), "mesh.mesh_inputs.json"),
    "mesh_state":        (("mesh",), "mesh_state.json"),
    "mesh_building":     (("mesh",), "mesh.building.msh"),
    "mesh_view_geo":     (("mesh",), "_view_mesh.geo"),
    "study_manifest":    (("studies", "convergence"), "convergence_study.json"),
    # The lock of the ONE writer of a run (core/run_lock.py, GM.4.2.a). The folder and the file stand
    # only while a door writes into the run; after a door has ended normally neither is left.
    "lock":              ((".job",), "lock.json"),
    # The guard of that lock (GM.4.2.b1): a file a door holds a kernel lock (flock) on while it
    # removes a stale lock or changes the lock file for a job. It holds no record.
    "lock_guard":        ((".job",), "lock.guard"),
    # The background job of a run (core/run_job.py, GM.4.2.b): its record, the ONE JSON body its
    # `fea run --json` wrote (the job's standard output) and what it wrote on standard error. They
    # outlive the job, and are removed by the next door that takes the run's lock and writes.
    "job_record":        ((".job",), "job.json"),
    "job_result":        ((".job",), "result.json"),
    "job_log":           ((".job",), "job.log"),
    # RESERVED, not built: a later category "exports" (files made for use outside the pipeline) will get
    # its own folder under the run root and its own entries here. No folder, function or menu line yet.
}
# The folder inside results/ for the files nobody reads (solver input and output, logs, machine state)
RAW_FOLDER = "raw"
# key -> file name, for the files that a person reads or uses, directly inside the results folder
_RESULT_FILES = {
    "solve_failed": "SOLVE_FAILED.txt",
    "solve_report": "solve_report.json",
    "plasticity_report": "plasticity_report.json",
    "plasticity_boundary_report": "plasticity_boundary_report.json",
    "results_summary": "summary.txt",
    "equilibrium": "equilibrium.txt",
    "symmetry": "symmetry.txt",
    "validation": "validation.txt",
    "validation_report": "validation_report.json",
    # A modal run (G5.1.2.e): the mode table and the mode shapes, under names no static reader opens
    "mode_table": "mode_table.json",
    "mode_shapes": "mode_shapes.npz",
    # A buckling run (G5.2.2.f): the factor table, the buckled shapes and the static answer, under names
    # no static and no modal reader opens (never mode_table.json or mode_shapes.npz)
    "buckling_factors": "buckling_factors.json",
    "buckled_shapes": "buckled_shapes.npz",
    "buckling_static": "buckling_static.npz",
}
# key -> file name, for the files in results/raw/ (their names are the same in every layout)
_RAW_FILES = {
    "parsed_results": "parsed_results.npz",
    "inp": "{job}.inp",
    "frd": "{job}.frd",
    # The solver's printed tables (*NODE PRINT, *EL PRINT; for a frequency step the eigenvalue,
    # participation and effective-mass tables read by postprocessing/modal_results.py, G5.1.2.c)
    "dat": "{job}.dat",
    "sta": "{job}.sta",
    "cvg": "{job}.cvg",
    "solver_log": "{job}_solver.log",
}
# key -> folder parts below the run root, for the folders themselves
_FOLDERS = {
    "setup":   ("setup",),
    "mesh":    ("mesh",),
    "results": ("results",),
    "raw":     ("results", RAW_FOLDER),
    "report":  ("report",),
    "studies": ("studies",),
    "study":   ("studies", "convergence"),
    "job":     (".job",),
}


def _file(run_root, key: str, **names) -> Path:
    parts, name = _LAYOUT[key]
    return Path(run_root).joinpath(*parts, name.format(**names))


def _result(results_folder, key: str, **names) -> Path:
    return Path(results_folder) / _RESULT_FILES[key].format(**names)


def _raw(results_folder, key: str, **names) -> Path:
    return Path(results_folder) / RAW_FOLDER / _RAW_FILES[key].format(**names)


def frd_in_raw(raw_folder, job: str) -> Path:
    """The .frd of `job` inside a folder that IS the solver's working folder
    (a raw folder, or a scratch folder where ccx ran). `frd_file` builds on it."""
    return Path(raw_folder) / _RAW_FILES["frd"].format(job=job)


# ----------------------------------------------------------------------------- project level
def runs_dir(project_dir) -> Path:
    """The folder that holds every run of a project."""
    return Path(project_dir) / RUNS_FOLDER


def run_root(project_dir, ref: str) -> Path:
    """The run folder of a run reference (the folder may not exist yet). A reference is a run name
    ("r_lin") or a convergence-study child of a run ("r_lin/10mm"), which lives inside its base run."""
    if "/" in ref:
        base, child = ref.split("/", 1)
        return study_dir(runs_dir(project_dir) / base) / child
    return runs_dir(project_dir) / ref


def list_runs(project_dir) -> list[str]:
    """The names of the runs of a project (folders that hold a run_config.py), sorted."""
    folder = runs_dir(project_dir)
    if not folder.is_dir():
        return []
    return sorted(d.name for d in folder.iterdir() if d.is_dir() and config_file(d).is_file())


def run_folders(project_dir) -> list[Path]:
    """Every folder directly under the project's runs folder, sorted (a run, or a leftover)."""
    folder = runs_dir(project_dir)
    return sorted(folder.iterdir()) if folder.is_dir() else []


def _is_child_root(run_folder: Path) -> bool:
    parts = Path(run_folder).parts
    study = _FOLDERS["study"]
    n = len(study)
    return (len(parts) > n + 3 and tuple(parts[-n - 1:-1]) == study and parts[-n - 3] == RUNS_FOLDER
            and parts[-1].endswith("mm"))


def is_child_root(run_folder) -> bool:
    """True for the folder of a convergence-study child run."""
    return _is_child_root(Path(run_folder))


def project_dir_of(run_folder) -> Path:
    """The project folder a run folder belongs to."""
    run_folder = Path(run_folder)
    if _is_child_root(run_folder):
        return run_folder.parents[len(_FOLDERS["study"]) + 2]
    return run_folder.parent.parent


def ref_of(run_folder) -> str:
    """The run reference of a run folder."""
    run_folder = Path(run_folder)
    if _is_child_root(run_folder):
        return f"{run_folder.parents[len(_FOLDERS['study'])].name}/{run_folder.name}"
    return run_folder.name


def projects_root_of(run_folder) -> Path:
    """The folder that holds all projects."""
    return project_dir_of(run_folder).parent


def run_of_results(results_folder) -> Path:
    """The run folder a results folder belongs to."""
    return Path(results_folder).parents[len(_FOLDERS["results"]) - 1]


def run_of_raw(raw_folder) -> Path:
    """The run folder a raw folder (results/raw) belongs to."""
    return Path(raw_folder).parents[len(_FOLDERS["raw"]) - 1]


def all_solver_logs(projects_root) -> list[Path]:
    """The solver log of every solved run of every project under a projects folder (unordered)."""
    results = "/".join(_FOLDERS["results"])
    study = "/".join(_FOLDERS["study"])
    log = _RAW_FILES["solver_log"].format(job="*")
    root = Path(projects_root)
    return (list(root.glob(f"*/{RUNS_FOLDER}/*/{results}/{RAW_FOLDER}/{log}"))
            + list(root.glob(f"*/{RUNS_FOLDER}/*/{study}/*/{results}/{RAW_FOLDER}/{log}")))


def child_ref(base_ref: str, size: float) -> str:
    """The run reference of the convergence-study child of a run at an element size (mm)."""
    return f"{base_ref}/{size:g}mm"


def child_size(ref: str) -> float:
    """The element size (mm) a convergence-study child reference stands for."""
    return float(ref.rsplit("/", 1)[1][:-2])


def file_stem(ref: str) -> str:
    """The part of a file name that stands for the run (report_<stem>.html and the like). A child
    reference "r_lin/10mm" gives "r_lin_converge_10mm", so the files inside a child keep the names
    they always had."""
    if "/" in ref:
        base, child = ref.split("/", 1)
        return f"{base}_converge_{child}"
    return ref


def jobname(project_dir, ref: str) -> str:
    """The CalculiX job name of a run: the one construction every writer and reader of solver
    files uses, so a result file's own name and a caller's expectation of it cannot drift apart."""
    return f"{Path(project_dir).name}_{file_stem(ref)}"


def stem_of(run_folder, ref: str | None = None) -> str:
    """The file stem of a run folder; ref is the run reference when the caller has it (it need not
    be the folder's own name)."""
    return file_stem(ref if ref is not None else ref_of(run_folder))


def setup_log_file(run_folder) -> Path:
    """The log the setup chain appends its notes to (one per run)."""
    return _file(run_folder, "setup_log")


# ----------------------------------------------------------------------------- folders
def setup_folder_name() -> str:
    """The name of the folder directly under a run folder that holds the run's setup files."""
    return _FOLDERS["setup"][0]


def setup_dir(run_folder) -> Path:
    return Path(run_folder).joinpath(*_FOLDERS["setup"])


def mesh_dir(run_folder) -> Path:
    return Path(run_folder).joinpath(*_FOLDERS["mesh"])


def results_dir(run_folder) -> Path:
    return Path(run_folder).joinpath(*_FOLDERS["results"])


def raw_dir(run_folder) -> Path:
    """The folder inside results/ for the files nobody reads: the solver's input and output, the
    logs and the viewer's saved settings. The solver runs in this folder."""
    return Path(run_folder).joinpath(*_FOLDERS["raw"])


def report_dir(run_folder) -> Path:
    """The folder of a run's report: the HTML, its data file and the render images."""
    return Path(run_folder).joinpath(*_FOLDERS["report"])


def studies_dir(run_folder) -> Path:
    return Path(run_folder).joinpath(*_FOLDERS["studies"])


def study_dir(run_folder) -> Path:
    """The folder of a run's convergence study: its manifest and its plots."""
    return Path(run_folder).joinpath(*_FOLDERS["study"])


def job_dir(run_folder) -> Path:
    """The folder of a run's lock (core/run_lock.py) and of its background job (core/run_job.py).
    It exists while a door writes into the run, after a door was killed (the lock in it is then
    stale), and from the start of a background job until the next door that writes into the run
    (the job's record, result and log stand in it). No reader of a run lists it."""
    return Path(run_folder).joinpath(*_FOLDERS["job"])


def lock_file(run_folder) -> Path:
    """The lock file of a run: who writes into the run folder now (core/run_lock.py)."""
    return _file(run_folder, "lock")


def lock_guard_file(run_folder) -> Path:
    """The guard file beside the lock of a run (core/run_lock.py, `_guard`): the door that holds
    the kernel lock (flock) on it is the only one that may remove a stale lock or change the lock
    file for a job. It holds no record and is removed by the door that held it."""
    return _file(run_folder, "lock_guard")


def job_record_file(run_folder) -> Path:
    """The record of a run's background job (core/run_job.py): job id, pid and identity of the
    job's leading process, start time."""
    return _file(run_folder, "job_record")


def job_result_file(run_folder) -> Path:
    """The standard output of a run's background job: the ONE JSON body of its `fea run --json`."""
    return _file(run_folder, "job_result")


def job_log_file(run_folder) -> Path:
    """The standard error of a run's background job (the human text of the run)."""
    return _file(run_folder, "job_log")


def job_record_temp_file(run_folder, own: str) -> Path:
    """The name a job record or a lock record is written under before it is moved into place."""
    return job_dir(run_folder) / f"write.{own}.json"


def lock_moved_file(run_folder, own: str) -> Path:
    """NO LONGER USED by core/run_lock.py since GM.4.2.b1 (a stale lock is removed in place, under
    the guard, and never moved); kept because tests/test_run_lock_gm42a.py names it. It was the
    name a door moved a STALE lock to before it removed it; `own` is a text only that door has."""
    return job_dir(run_folder) / f"lock.stale.{own}.json"


# ----------------------------------------------------------------------------- run root
def config_file(run_folder) -> Path:
    return _file(run_folder, "config")


def summary_file(run_folder) -> Path:
    return _file(run_folder, "summary")


def resource_stop_file(run_folder) -> Path:
    """The machine-readable record of the last resource stop, next to run_summary.txt."""
    return _file(run_folder, "resource_stop")


def report_file(run_folder, ref: str | None = None) -> Path:
    return _file(run_folder, "report", stem=stem_of(run_folder, ref))


def report_data_file(run_folder, ref: str | None = None) -> Path:
    return _file(run_folder, "report_data", stem=stem_of(run_folder, ref))


def pipeline_log_file(run_folder, ref: str | None = None) -> Path:
    return _file(run_folder, "pipeline_log", stem=stem_of(run_folder, ref))


def render_file(run_folder, field: str, ref: str | None = None) -> Path:
    return _file(run_folder, "render", stem=stem_of(run_folder, ref), field=field)


def render_whole_file(run_folder, ref: str | None = None) -> Path:
    return _file(run_folder, "render_whole", stem=stem_of(run_folder, ref))


def picture_file(run_folder, field: str, increment: int | None = None) -> Path:
    """The ONE place of a result picture made without a window (GM.20.2.c1): inside the run folder,
    results/pictures/<field>.png, or results/pictures/<field>_inc<k>.png when the caller NAMED the
    increment k. A second picture of the same field and increment replaces the first. Never the
    report's render file (render_file): the report folder is not touched by a picture."""
    if increment is None:
        return _file(run_folder, "picture", field=field)
    return _file(run_folder, "picture_increment", field=field, increment=int(increment))


def link_from_report(run_folder, path) -> str:
    """The text the report (an HTML file in the report folder) uses to link to a file inside the
    run folder: the path relative to the report folder, with forward slashes."""
    # WINDOWS-UNTESTED [W-051]: os.path.relpath raises ValueError when the two paths are on different drives on Windows; report links point to files inside the run folder, so the drive is the same, and no link target on another drive is created by this code | RISK: LOW | VERIFY: on a real Windows machine generate a report and confirm every link in the HTML resolves; if a link target outside the run is ever added, handle the different-drive ValueError
    return Path(os.path.relpath(path, report_dir(run_folder))).as_posix()


def view_settings_file(run_folder) -> Path:
    return _file(run_folder, "view_settings")


# ----------------------------------------------------------------------------- setup
def record_file(run_folder) -> Path:
    return _file(run_folder, "record")


def manifest_file(run_folder) -> Path:
    return _file(run_folder, "manifest")


def tagging_geo_file(run_folder) -> Path:
    return _file(run_folder, "tagging_geo")


# ----------------------------------------------------------------------------- mesh
def mesh_file(run_folder) -> Path:
    return _file(run_folder, "mesh")


def mesh_inputs_file(run_folder) -> Path:
    return _file(run_folder, "mesh_inputs")


def mesh_inputs_for_mesh(mesh_path) -> Path:
    """The record of what a mesh was built from, next to the mesh file."""
    return Path(mesh_path).with_suffix(".mesh_inputs.json")


def mesh_building_for_mesh(mesh_path) -> Path:
    """The temporary file a mesh is written to before it replaces the mesh file."""
    mesh_path = Path(mesh_path)
    return mesh_path.with_name(f"{mesh_path.stem}.building{mesh_path.suffix}")


def mesh_view_geo_for_mesh(mesh_path) -> Path:
    """The scratch .geo file the native Gmsh window opens to show a mesh, next to the mesh file."""
    return Path(mesh_path).parent / "_view_mesh.geo"


def mesh_state_file(run_folder) -> Path:
    return _file(run_folder, "mesh_state")


def mesh_building_file(run_folder) -> Path:
    return _file(run_folder, "mesh_building")


def mesh_view_geo_file(run_folder) -> Path:
    return _file(run_folder, "mesh_view_geo")


def hex_geo_file(run_folder) -> Path:
    return _file(run_folder, "hex_geo")


def mesh_files(run_folder) -> list[Path]:
    """The files a copy of a run's mesh carries (mesh, its input record, its state)."""
    return [mesh_file(run_folder), mesh_inputs_file(run_folder), mesh_state_file(run_folder)]


# ----------------------------------------------------------------------------- results
# The functions of this section take the RESULTS folder (results_dir(run_folder)).
def solve_failed_file(results_folder) -> Path:
    """The marker of a run NOT COMPLETED (G-H.14.2.b1; the file keeps its name). run.py writes it
    when a run is started and removes it only where a solve has completed and its results were
    saved; a solve that fails writes its failure text into it. While it stands no solve has
    completed since the last start of the run: it failed, was ended, was refused before its
    solve, or is still running."""
    return _result(results_folder, "solve_failed")


def parsed_results_file(results_folder) -> Path:
    return _raw(results_folder, "parsed_results")


def solve_report_file(results_folder) -> Path:
    return _result(results_folder, "solve_report")


def plasticity_report_file(results_folder) -> Path:
    return _result(results_folder, "plasticity_report")


def plasticity_boundary_report_file(results_folder) -> Path:
    return _result(results_folder, "plasticity_boundary_report")


def results_summary_file(results_folder) -> Path:
    return _result(results_folder, "results_summary")


def equilibrium_file(results_folder) -> Path:
    return _result(results_folder, "equilibrium")


def symmetry_file(results_folder) -> Path:
    return _result(results_folder, "symmetry")


def validation_file(results_folder) -> Path:
    return _result(results_folder, "validation")


def validation_report_file(results_folder) -> Path:
    return _result(results_folder, "validation_report")


def mode_table_file(results_folder) -> Path:
    """The mode table of a modal run (G5.1.2.e): JSON, one entry per mode, written by run.py."""
    return _result(results_folder, "mode_table")


def mode_shapes_file(results_folder) -> Path:
    """The mode shapes of a modal run (G5.1.2.e): numpy .npz (modes, frequency_hz, node_ids,
    displacement), written by run.py. Never parsed_results.npz: no static reader opens it."""
    return _result(results_folder, "mode_shapes")


def buckling_factors_file(results_folder) -> Path:
    """The buckling factor table of a buckling run (G5.2.2.f): JSON (factors_asked, factors_found,
    factors [{number, factor}] in file order, applied_loads), written by run.py."""
    return _result(results_folder, "buckling_factors")


def buckled_shapes_file(results_folder) -> Path:
    """The buckled shapes of a buckling run (G5.2.2.f): numpy .npz (modes, factors, node_ids,
    displacement), written by run.py. Never mode_shapes.npz: a buckling result never reads as modal."""
    return _result(results_folder, "buckled_shapes")


def buckling_static_file(results_folder) -> Path:
    """The static answer of a buckling run to its applied load (G5.2.2.f): numpy .npz (node_ids,
    displacement in mm, value), written by run.py; never an entry of the buckled shapes."""
    return _result(results_folder, "buckling_static")


def misplaced_equilibrium_file(run_folder) -> Path:
    """KNOWN DEFECT (manual D12): where postprocessing/validation.py looks for the equilibrium text.
    It looks in the RUN FOLDER, but run.py writes equilibrium.txt into the results folder
    (equilibrium_file), so the file is never found and the validator's reported-only
    equilibrium_residual_rel is always None. This function pins the wrong location on purpose so
    that no validator number changes; fixing it is a separate task."""
    return Path(run_folder) / "equilibrium.txt"


def inp_file(results_folder, job: str) -> Path:
    return _raw(results_folder, "inp", job=job)


def frd_file(results_folder, job: str) -> Path:
    return frd_in_raw(Path(results_folder) / RAW_FOLDER, job)


def dat_file(results_folder, job: str) -> Path:
    """The solver's .dat file of `job` (printed tables; the mode table of a modal run)."""
    return _raw(results_folder, "dat", job=job)


def sta_file(results_folder, job: str) -> Path:
    return _raw(results_folder, "sta", job=job)


def cvg_file(results_folder, job: str) -> Path:
    return _raw(results_folder, "cvg", job=job)


def solver_log_file(results_folder, job: str) -> Path:
    return _raw(results_folder, "solver_log", job=job)


def solver_log_files(results_folder) -> list[Path]:
    """Every solver log of a results folder (there is one per solve)."""
    return sorted((Path(results_folder) / RAW_FOLDER).glob(_RAW_FILES["solver_log"].format(job="*")))


def frd_files(results_folder) -> list[Path]:
    """Every .frd result file of a results folder."""
    return sorted((Path(results_folder) / RAW_FOLDER).glob(_RAW_FILES["frd"].format(job="*")))


DETERMINISM_TRIAL_PREFIX = "_determinism_trial_"
"""The folders `fea check` solves in, beside the run's solver input: this prefix and the trial's
number (tools/check_solver_determinism.py makes them, `fea stop-run` on a check job removes them)."""


def inp_files(results_folder) -> list[Path]:
    """Every solver input deck of a results folder."""
    return sorted((Path(results_folder) / RAW_FOLDER).glob(_RAW_FILES["inp"].format(job="*")))


def vtu_for_frd(frd_path) -> Path:
    """The .vtu a .frd converts to when ccx2paraview writes one file (it writes next to the .frd)."""
    return Path(frd_path).with_suffix(".vtu")


def vtu_siblings(frd_path) -> list[Path]:
    """The numbered .vtu files (job.1.vtu ...) ccx2paraview writes next to a multi-increment .frd."""
    frd_path = Path(frd_path)
    return list(frd_path.parent.glob(f"{frd_path.stem}*.vtu"))


def inp_for_frd(frd_path) -> Path:
    """The solver input deck that belongs to a .frd."""
    return Path(frd_path).with_suffix(".inp")


def vtu_pattern(job: str) -> "re.Pattern[str]":
    """Matches the .vtu file names of one jobname: <job>.vtu and <job>.<increment>.vtu."""
    return re.compile(rf"^{re.escape(job)}(?:\.(\d+))?\.vtu$")


def raw_of_results(results_folder) -> Path:
    """The raw folder (results/raw) of a results folder."""
    return Path(results_folder) / RAW_FOLDER


def vtu_files(results_folder) -> list[Path]:
    """Every .vtu file of a results folder (they live in raw/), unsorted (the caller orders them by increment)."""
    return list(raw_of_results(results_folder).glob("*.vtu"))


# ----------------------------------------------------------------------------- studies
def study_manifest_file(run_folder) -> Path:
    return _file(run_folder, "study_manifest")


# ----------------------------------------------------------------------------- guards
def ensure_stage_dirs(run_folder) -> None:
    """Create the setup, mesh and results folders of a run (any that exist are left alone)."""
    for folder in (setup_dir(run_folder), mesh_dir(run_folder), results_dir(run_folder)):
        folder.mkdir(parents=True, exist_ok=True)


def ensure_parent(path) -> Path:
    """Create the folder a file is about to be written into; returns the path."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return Path(path)


# Names that mark a run folder made with the OLD layout (everything at the run root, tags in a
# folder called "tagging"). They never appear at the root of a run with the current layout.
_OLD_LAYOUT_MARKERS = ("tagging", "mesh.msh", "mesh_state.json", "mesh.mesh_inputs.json", "run_meta.json",
                       "tag_manifest.json", "convergence_study.json")


def is_old_layout(run_folder) -> bool:
    return any((Path(run_folder) / name).exists() for name in _OLD_LAYOUT_MARKERS)


# What a screen shows beside a run made with the old layout (decided by is_old_layout)
OLD_LAYOUT_LABEL = "OLD LAYOUT - create a new run"


def old_layout_message(run_folder) -> str:
    """The one message every screen and command gives for a run made with the old layout."""
    return (
        f"The run {Path(run_folder).name!r} was made with the old folder layout (tags, mesh and results "
        f"together in the run folder, {Path(run_folder)}).\n"
        f"This version cannot use it, and it is not converted. Create a new run: its tags are "
        f"replicated from an earlier run (or picked in Gmsh) and its mesh is built again."
    )


def require_current_layout(run_folder) -> None:
    """Raise PipelineError (the one old-layout message) for a run made with the old layout."""
    if is_old_layout(run_folder):
        from core.logging_setup import PipelineError

        raise PipelineError(old_layout_message(run_folder))


# ----------------------------------------------------------------------------- existing runs
def study_sizes(run_folder) -> list[str]:
    """The folder names (like "10mm") of the convergence-study children of a run, smallest size first."""
    folder = study_dir(run_folder)
    if not folder.is_dir():
        return []
    names = [d.name for d in folder.iterdir() if d.is_dir() and d.name.endswith("mm") and config_file(d).is_file()]
    return sorted(names, key=lambda name: float(name[:-2]) if name[:-2].replace(".", "", 1).isdigit() else 0.0)


def require_existing_run(project_dir, ref: str, hint: str = "") -> Path:
    """The run folder of a run reference, or a PipelineError when no such run exists (a run exists when its
    folder holds a run_config.py). The ONE refusal every command that reads or acts on an existing run
    makes BEFORE it creates anything; only the creators (setup, convergence) create run folders.
    hint: a sentence appended to the message (how to create a run)."""
    from core.logging_setup import PipelineError

    project_dir = Path(project_dir)
    base = ref.split("/", 1)[0]
    base_folder = runs_dir(project_dir) / base
    if not config_file(base_folder).is_file():
        available = list_runs(project_dir)
        raise PipelineError(
            f"Run {base!r} does not exist as a complete run (no run_config.py in {base_folder}).\n"
            + (f"Runs of {project_dir.name}: {', '.join(available)}." if available
               else f"{project_dir.name} has no runs yet.")
            + (f"\n{hint}" if hint else ""))
    if "/" in ref:
        folder = run_root(project_dir, ref)
        if not config_file(folder).is_file():
            sizes = study_sizes(base_folder)
            raise PipelineError(
                f"The convergence study of run {base!r} has no size {ref.split('/', 1)[1]!r} "
                f"(no run_config.py in {folder}).\n"
                + (f"Sizes of {base}: {', '.join(f'{base}/{size}' for size in sizes)}." if sizes
                   else f"Run {base!r} has no convergence study."))
        return folder
    return base_folder


# ----------------------------------------------------------------------------- tags
NO_MANIFEST_REASON = "this run has no tag manifest (tags live inside each run)"


def manifest_exists(run_folder) -> bool:
    """True when the run has a tag manifest file."""
    return manifest_file(run_folder).is_file()


def require_manifest(run_folder) -> Path:
    """The run's manifest path, or a clear PipelineError when the run has none.

    There is deliberately no fallback to a project-level manifest: a run made with the
    older layout (one manifest for the whole project) has no tags of its own and is
    refused here rather than read through a file that no longer belongs to it.
    """
    from core.logging_setup import PipelineError

    path = manifest_file(run_folder)
    if not path.is_file():
        raise PipelineError(
            f"The run {Path(run_folder).name!r} has no tag manifest (expected {path}).\n"
            f"Tags live inside each run. A run with the older layout (tags at the project level) or "
            f"whose tag folder was removed has none; a project-level file is never used.\n"
            f"Create a new run: its tags are replicated from an earlier run, or picked in Gmsh."
        )
    return path
