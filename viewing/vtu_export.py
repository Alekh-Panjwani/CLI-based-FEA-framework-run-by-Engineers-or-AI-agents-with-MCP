"""
Result conversion for ParaView.

CalculiX writes its own `.frd` format, which ParaView cannot read. `ccx2paraview`
converts it to VTU, computing von Mises and principal stresses on the way and
carrying across the CalculiX error estimate.

Fields present in the converted file:

    U            displacement vector, mm
    S            stress tensor, 6 components, MPa
    S_Mises      von Mises equivalent stress, MPa
    S_Principal  principal stresses, MPa
    RF           reaction force vector, N
    ERROR        CalculiX stress error estimate, %

Only when the run asked for strain (ANALYSIS "strain", O1.1; MEASURED, ccx2paraview 3.2.0):

    E            total strain tensor, 6 components XX YY ZZ XY YZ ZX (tensor shear)
    E_Mises      ccx2paraview's stress-form "Mises" of the strain: no factor 2/3 (the catalogue's
                 equivalent strain E_eq is this times 2/3, see viewing/fields.py)
    E_Principal  principal strains, columns Min Mid Max Worst

The `ERROR` field deserves attention. It estimates the discretisation error in
the stress field element by element. High values mark regions where the mesh is
too coarse for the stress result to be believed - which is exactly the
information a contour plot alone will not give you.
"""

import re
from pathlib import Path

from core import run_layout
from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

_VTU_INCREMENT_PATTERN = re.compile(r"\.(\d+)\.vtu$")


def vtu_increment_key(p) -> tuple[int, str]:
    """
    Sort key for a multi-increment ccx2paraview output file.

    ccx2paraview names per-increment files job.1.vtu ... job.N.vtu with NO
    zero padding, so a plain lexicographic sort picks job.9.vtu over
    job.12.vtu - wrong by 3 increments on anything past job.9.vtu. This
    parses the actual increment number out of the filename and sorts on
    that instead; a name with no "<digits>.vtu" suffix (a single-increment
    linear run's own un-numbered output) sorts first via -1, which is
    irrelevant in practice since that case never has more than one
    candidate to sort among.
    """
    match = _VTU_INCREMENT_PATTERN.search(Path(p).name)
    return (int(match.group(1)) if match else -1, Path(p).name)


# --------------------------------------------------------------------------- #
# Upstream bug workaround
# --------------------------------------------------------------------------- #

def _patch_ccx2paraview_principal_stress() -> bool:
    """
    Work around a crash in ccx2paraview 3.2.0 when computing principal stresses.

    THE BUG
    -------
    `FRD.calculate_principal` computes principal stresses with
    `sorted(np.linalg.eigvals(tensor).tolist())`. `eigvals` is the general
    non-symmetric eigenvalue solver, so it may return a complex dtype even
    when every imaginary part is zero - and Python cannot sort complex
    numbers at all, so the conversion raises:

        TypeError: '<' not supported between instances of 'complex' and 'complex'

    Whether it triggers depends on the LAPACK backend. macOS builds of numpy
    use Apple's Accelerate framework, which returns complex here; the OpenBLAS
    builds common on Linux return real values and never trip it. That is why
    this reproduces reliably on one machine and not at all on another.

    THE FIX
    -------
    A stress tensor is symmetric by construction, so `np.linalg.eigvalsh` is
    the correct solver: it exploits symmetry, is faster, and is guaranteed to
    return real eigenvalues already sorted in ascending order. The patched
    function is otherwise identical to the original, and produces identical
    numbers where the original runs at all.

    This is a third-party defect, not a pipeline one. The patch is applied at
    the point of use and touches nothing on disk. Remove it once a fixed
    ccx2paraview is released.

    Returns:
        True if the patch was applied, False if it was not needed.
    """
    import numpy as np

    from ccx2paraview import common as ccx_common

    frd_class = getattr(ccx_common, "FRD", None)
    block_class = getattr(ccx_common, "NodalResultsBlock", None)
    if frd_class is None or block_class is None:
        log.warning(
            "ccx2paraview internals have changed; the principal-stress patch was "
            "not applied. If conversion crashes on complex eigenvalues, the "
            "workaround in viewing/vtu_export.py needs updating."
        )
        return False

    if getattr(frd_class.calculate_principal, "_pipeline_patched", False):
        return True

    def calculate_principal(self, b):
        """Append the tensor's eigenvalues. Patched: symmetric solver."""
        b1 = block_class()
        b1.name = b.name + "_Principal"
        b1.components = ("Min", "Mid", "Max", "Worst")
        b1.ncomps = len(b1.components)
        b1.inc = b.inc
        b1.step = b.step

        for node_num in b.node_block.get_node_numbers():
            data = b.results[node_num]
            t_xx, t_yy, t_zz, t_xy, t_yz, t_xz = (float(v) for v in data[:6])
            tensor = np.array(
                [[t_xx, t_xy, t_xz],
                 [t_xy, t_yy, t_yz],
                 [t_xz, t_yz, t_zz]],
                dtype=float,
            )

            # eigvalsh: symmetric solver, real results, ascending order.
            eigenvalues = np.linalg.eigvalsh(tensor).tolist()

            if abs(eigenvalues[0]) > abs(eigenvalues[-1]):
                eigenvalues.append(eigenvalues[0])
            else:
                eigenvalues.append(eigenvalues[-1])
            b1.results[node_num] = eigenvalues

        b1.get_some_log()
        return b1

    calculate_principal._pipeline_patched = True
    frd_class.calculate_principal = calculate_principal
    log.info(
        "Applied workaround for ccx2paraview principal-stress complex-eigenvalue bug."
    )
    return True


def frd_to_vtu(frd_path: Path) -> Path:
    """
    Convert a CalculiX result file to VTU.

    Args:
        frd_path: Path to the .frd file.

    Returns:
        Path to the written .vtu file.

    Raises:
        PipelineError: If ccx2paraview is not installed, the input is missing,
            or no output was produced.
    """
    try:
        from ccx2paraview import Converter
    except ImportError as exc:
        raise PipelineError(
            "ccx2paraview is not installed, so results cannot be converted for "
            "ParaView.\nInstall it with:\n    pip install ccx2paraview"
        ) from exc

    frd_path = Path(frd_path)
    if not frd_path.is_file():
        raise PipelineError(f"Result file not found: {frd_path}")

    _patch_ccx2paraview_principal_stress()

    log.info("Converting %s to VTU...", frd_path.name)
    # WINDOWS-UNTESTED [W-023]: ccx2paraview conversion of a .frd file works on Windows: verified headless on Windows Server 2025 and 2022 (T18, run 10): frd_to_vtu converted the real .frd of the 5 mm tet case in 1.8 s into a 2590324 byte .vtu with 13165 points and the fields U, S, S_Mises, S_Principal, RF and ERROR; pyvista read it without a window and the largest displacement in it equals the pipeline's own result (relative 1e-4); ParaView opening the file is unchecked | RISK: LOW | VERIFY: open the .vtu in ParaView on a real Windows desktop (checklist item D7)
    Converter(str(frd_path), ["vtu"]).run()

    vtu_path = run_layout.vtu_for_frd(frd_path)
    if not vtu_path.is_file():
        # Multi-step results are numbered (job.1.vtu ... job.N.vtu, no zero
        # padding) - sort by the actual parsed increment number, not
        # lexicographically, or job.9.vtu would be picked over job.12.vtu.
        # WINDOWS-UNTESTED [W-030]: .sta/.cvg column layout and ccx2paraview file naming
        # assumed identical on the Windows CalculiX build | RISK: LOW | VERIFY: run the
        # large-deflection benchmark on Windows and compare .sta rows and vtu names
        candidates = sorted(run_layout.vtu_siblings(frd_path), key=vtu_increment_key)
        if not candidates:
            raise PipelineError(
                f"ccx2paraview ran but produced no .vtu file alongside {frd_path}."
            )
        vtu_path = candidates[-1]

    log.info("VTU written: %s (%.1f MB)", vtu_path.name, vtu_path.stat().st_size / 1e6)
    return vtu_path


def find_vtu(results_dir: Path, jobname: str | None = None) -> Path:
    """
    Locate the VTU file in a results directory.

    Args:
        jobname: When given, only files named exactly "<jobname>.vtu" or
            "<jobname>.<N>.vtu" are considered - a results/raw/ folder can hold
            output from more than one jobname (e.g. a copied run folder
            whose results/ was never cleaned, or an earlier solve under a
            different run name reusing the same results directory), and
            without this filter the increment-number sort below would pick
            whichever file has the globally highest increment number across
            EVERY jobname present, not necessarily this run's own.
            When None, behaves exactly as before this parameter existed
            (every *.vtu in the folder is a candidate) - a pure extension,
            not a behaviour change for an existing caller that omits it.

    Raises:
        PipelineError: If no file of the expected jobname is present (when
            jobname is given) or none at all (when it is not).
    """
    results_dir = Path(results_dir)

    if jobname is not None:
        pattern = run_layout.vtu_pattern(jobname)
        all_vtu = run_layout.vtu_files(results_dir)
        candidates = [p for p in all_vtu if pattern.match(p.name)]
        others = sorted(p.name for p in all_vtu if not pattern.match(p.name))
        if others:
            log.warning(
                "%s also contains .vtu file(s) from a different jobname, "
                "ignored (possible leftovers from copying a run folder): %s",
                run_layout.raw_of_results(results_dir), ", ".join(others),
            )
            print(
                f"  Note: ignoring {len(others)} .vtu file(s) in "
                f"{run_layout.raw_of_results(results_dir)} that do not belong to this run's own jobname "
                f"('{jobname}') - possible leftovers from copying a run "
                f"folder: {', '.join(others)}"
            )
        if not candidates:
            raise PipelineError(
                f"No .vtu file matching '{jobname}.vtu' or '{jobname}.<N>.vtu' "
                f"in {run_layout.raw_of_results(results_dir)}. Re-run the analysis, or convert an "
                f"existing result with:  python view.py <project> <run> --export-vtu"
            )
        return sorted(candidates, key=vtu_increment_key)[-1]

    # Sort by the actual parsed increment number - see vtu_increment_key()'s
    # own docstring for why a plain lexicographic sort is wrong here.
    candidates = sorted(run_layout.vtu_files(results_dir), key=vtu_increment_key)
    if not candidates:
        raise PipelineError(
            f"No .vtu file in {run_layout.raw_of_results(results_dir)}. Re-run the analysis, or convert an "
            f"existing result with:  python view.py <project> <run> --export-vtu"
        )
    return candidates[-1]


def find_vtu_for_increment(results_dir: Path, jobname: str,
                           increment: int) -> Path:
    """
    Locate a specific increment's VTU file for a given jobname.

    Raises:
        PipelineError: naming the increments actually available, if the
            requested one does not exist.
    """
    results_dir = Path(results_dir)
    pattern = run_layout.vtu_pattern(jobname)
    found: dict[int, Path] = {}
    for p in run_layout.vtu_files(results_dir):
        match = pattern.match(p.name)
        if not match:
            continue
        number = int(match.group(1)) if match.group(1) else 1
        found[number] = p

    if increment not in found:
        available = ", ".join(str(n) for n in sorted(found)) or "none"
        raise PipelineError(
            f"Increment {increment} has no .vtu file for jobname '{jobname}' "
            f"in {run_layout.raw_of_results(results_dir)}. Available increments: {available}"
        )
    return found[increment]


def list_increments(results_dir: Path, jobname: str) -> list[int]:
    """Every increment number with a .vtu file for this jobname, ascending."""
    results_dir = Path(results_dir)
    pattern = run_layout.vtu_pattern(jobname)
    numbers = []
    for p in run_layout.vtu_files(results_dir):
        match = pattern.match(p.name)
        if match:
            numbers.append(int(match.group(1)) if match.group(1) else 1)
    return sorted(numbers)
