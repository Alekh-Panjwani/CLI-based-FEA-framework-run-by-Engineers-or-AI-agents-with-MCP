"""
Mesh convergence study.

THE GAP THIS FILLS
------------------
A finite element result depends on the mesh. Too coarse, and the answer is
wrong - not obviously wrong, just wrong, with no indication in the output. The
only way to know is to solve the same problem on a finer mesh and see whether
the answer moves.

Every textbook says so. Almost nobody does it, because doing it by hand means
editing a configuration, re-running, writing numbers down, and repeating. This
turns that into one command.

WHAT CONVERGES AND WHAT DOES NOT
--------------------------------
Displacement converges cleanly. It is an integral of the solution over the whole
body, so local mesh detail matters little and successive refinements close in
quickly.

Peak stress often does NOT converge, and it is important to understand that this
is not a failure of the mesh. Where a load or a constraint meets a sharp corner,
the mathematical model has a stress singularity: the true elastic stress there
is infinite. Refine the mesh and the computed peak simply climbs, indefinitely.
Chasing it is chasing a number that does not exist.

So the two are judged differently. Displacement is expected to settle and is
reported as converged or not. Stress is reported with its location, and if the
peak sits on a constrained or loaded face the report says plainly that no amount
of refinement will settle it and that the value should not be quoted.

Stress away from boundary conditions converges normally and is judged normally.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.logging_setup import PipelineError, get_logger

log = get_logger(__name__)

DISPLACEMENT_TOLERANCE = 0.02
"""Change below 2% between successive refinements counts as converged."""

STRESS_TOLERANCE = 0.05
"""Stress converges more slowly than displacement, so it gets more room."""

STUDY_MANIFEST_NAME = "convergence_study.json"
"""Lives inside the base run's own folder (runs/<run_name>/), not a temporary
location - Prompts C and D read this to know whether a study exists for a
given run and what is in it, so its schema is depended on exactly as written
here."""

NODE_CEILING = 250_000
"""Refuse to attempt a mesh larger than this without being asked explicitly.

A convergence study is easy to start and expensive to finish. Estimating the
finest mesh before solving anything, and stopping if it looks unreasonable, is
better than discovering the problem two solves in."""


def _format_size(size: float) -> str:
    """Render a mesh size for a folder name: e.g. 2.5 -> "2.5", 5 -> "5"."""
    return f"{size:g}"


def _study_manifest_path(project_dir: Path, run_name: str) -> Path:
    return project_dir / "runs" / run_name / STUDY_MANIFEST_NAME


def _persisted_run(project_dir: Path, run_name: str, element_size: float) -> tuple[str, Path]:
    """Create a permanently-named run directory with one element size changed."""
    source = project_dir / "runs" / run_name / "run_config.py"
    if not source.is_file():
        raise PipelineError(f"No run configuration at {source}")

    persisted_name = f"{run_name}_converge_{_format_size(element_size)}mm"
    target_dir = project_dir / "runs" / persisted_name
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True)

    text = source.read_text(encoding="utf-8")
    lines = []
    replaced = False
    for line in text.splitlines():
        if line.strip().startswith("ELEMENT_SIZE"):
            lines.append(f"ELEMENT_SIZE = {element_size:g}")
            replaced = True
        else:
            lines.append(line)
    if not replaced:
        lines.append(f"ELEMENT_SIZE = {element_size:g}")

    (target_dir / "run_config.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return persisted_name, target_dir


def delete_convergence_study(project_dir: Path, run_name: str) -> None:
    """
    Delete an existing convergence study's persisted run folders and its
    manifest.

    Reads which folders to delete from the manifest itself, not by guessing
    the naming convention, so a study built under a future naming change is
    still deleted correctly by whichever version of this function wrote it.

    Raises:
        PipelineError: If no study exists for this run_name.
    """
    project_dir = Path(project_dir).resolve()
    manifest_path = _study_manifest_path(project_dir, run_name)
    if not manifest_path.is_file():
        raise PipelineError(
            f"No convergence study exists for '{run_name}' - nothing to delete."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for size_entry in manifest.get("sizes", []):
        folder_name = size_entry.get("run_name")
        if not folder_name:
            continue
        folder = project_dir / "runs" / folder_name
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    manifest_path.unlink()


def _node_sets_from_input(inp_path: Path) -> dict[str, set[int]]:
    """
    Read the named node sets out of a CalculiX input file.

    The sets are written by the pipeline from the tagged faces and edges, so
    they are exactly the boundary conditions. Reading them back is cheaper and
    more reliable than threading them through the run.
    """
    sets: dict[str, set[int]] = {}
    current: str | None = None

    for line in Path(inp_path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("**"):
            continue
        if stripped.startswith("*"):
            upper = stripped.upper()
            current = None
            if upper.startswith("*NSET"):
                for part in stripped.split(","):
                    if part.strip().upper().startswith("NSET="):
                        current = part.split("=", 1)[1].strip().upper()
                        sets.setdefault(current, set())
            continue
        if current is None:
            continue
        for piece in stripped.split(","):
            piece = piece.strip()
            if piece.isdigit():
                sets[current].add(int(piece))

    return sets


def locate_peak_stress(results_dir: Path) -> tuple[int, list[str]]:
    """
    Find the peak stress node and which named boundary conditions it belongs to.

    Returns:
        Tuple of (node id, names of the sets containing it). An empty list means
        the peak is in open material, away from any boundary condition - which
        changes the verdict completely, since that peak should converge and a
        peak on a constraint never will.
    """
    archive = results_dir / "parsed_results.npz"
    inp_files = sorted(results_dir.glob("*.inp"))
    if not archive.is_file() or not inp_files:
        return -1, []

    try:
        data = np.load(archive)
        peak_node = int(data["node_ids"][int(np.argmax(data["mises"]))])
    except (KeyError, OSError, ValueError):
        return -1, []

    sets = _node_sets_from_input(inp_files[0])
    return peak_node, sorted(
        name for name, ids in sets.items()
        if name != "BODY" and peak_node in ids
    )


def run_convergence_study(
    project_dir: Path,
    run_name: str,
    sizes: list[float],
    overwrite: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """
    Solve the same problem at a set of user-supplied mesh sizes and compare.

    Args:
        project_dir: Project root.
        run_name: The run to base the study on. Its own current ELEMENT_SIZE is
            a REFERENCE POINT the report can mention, not a value the sizes
            list is required to include - sizes may all be finer, all be
            coarser, or straddle it.
        sizes: Element sizes to solve at, mm. At least two, any values. Sorted
            descending (coarsest first) internally regardless of input order.
        overwrite: If a study already exists for this run_name, delete it and
            its persisted run folders first. If False (default) and a study
            already exists, raises PipelineError instead of proceeding.
        force: Attempt the study even if the finest mesh looks unreasonably large.

    Returns:
        A dictionary of the results gathered.
    """
    import run as run_module

    project_dir = Path(project_dir).resolve()
    base_config = project_dir / "runs" / run_name / "run_config.py"
    if not base_config.is_file():
        raise PipelineError(f"No run configuration at {base_config}")

    if len(sizes) < 2:
        raise PipelineError("A convergence study needs at least two mesh densities.")

    namespace: dict[str, Any] = {}
    exec(compile(base_config.read_text(encoding="utf-8"), str(base_config), "exec"),
         namespace)
    base_size = float(namespace.get("ELEMENT_SIZE", 0) or 0)
    if base_size <= 0:
        raise PipelineError(
            f"{base_config} does not set a positive ELEMENT_SIZE, so there is "
            f"no reference point to report against."
        )

    sizes_sorted = sorted(sizes, reverse=True)
    reordered = sizes_sorted != list(sizes)

    manifest_path = _study_manifest_path(project_dir, run_name)
    if manifest_path.is_file():
        if not overwrite:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_sizes = ", ".join(
                f"{entry['size']:g}" for entry in existing_manifest.get("sizes", [])
            )
            raise PipelineError(
                f"A convergence study already exists for '{run_name}', created "
                f"{existing_manifest.get('created_at', 'at an unknown time')}, "
                f"with sizes: {existing_sizes} mm.\n"
                f"\n"
                f"Pass overwrite=True to replace it, or delete it first with "
                f"delete_convergence_study()."
            )
        # overwrite=True: read the old manifest before deleting anything, so
        # the old persisted folders are found by name, not guessed.
        delete_convergence_study(project_dir, run_name)

    print()
    print("=" * 70)
    print(f"  MESH CONVERGENCE  -  {project_dir.name} / {run_name}")
    print("=" * 70)
    print("  Solving the same problem at progressively finer meshes. If the")
    print("  answer keeps moving, the coarse mesh was not good enough to trust.")
    print()
    print(f"  Reference: this run's own current ELEMENT_SIZE is {base_size:g} mm.")
    if reordered:
        print(f"  Sizes were reordered to coarsest-first for reporting: "
              f"{', '.join(f'{s:g}' for s in sizes_sorted)} mm")
    else:
        print(f"  Element sizes: {', '.join(f'{s:g}' for s in sizes_sorted)} mm")
    # Element count grows with the cube of refinement, so the finest mesh is
    # estimated from the coarsest before anything is solved. Anchored to the
    # base run's own current ELEMENT_SIZE, not the coarsest requested size,
    # since that is where an actual solved node count already exists to scale
    # from.
    finest_size = min(sizes_sorted)
    growth = (base_size / finest_size) ** 3
    print(f"  The finest requested mesh ({finest_size:g} mm) will have roughly "
          f"{growth:.1f}x the elements of the current run's own mesh.")
    print()

    existing_results = project_dir / "runs" / run_name / "results" / "parsed_results.npz"
    if existing_results.is_file() and not force:
        try:
            current_nodes = int(len(np.load(existing_results)["node_ids"]))
            projected = current_nodes * growth
            if projected > NODE_CEILING:
                raise PipelineError(
                    f"The finest mesh in this study ({finest_size:g} mm) would have "
                    f"roughly {projected:,.0f} nodes, above the "
                    f"{NODE_CEILING:,} ceiling.\n"
                    f"\n"
                    f"That is likely to be very slow, and may exhaust memory and "
                    f"have the solver killed.\n"
                    f"\n"
                    f"Request coarser sizes, or pass --force to attempt it anyway."
                )
        except (KeyError, OSError):
            pass

    records: list[dict[str, Any]] = []
    persisted: list[tuple[float, str]] = []

    for index, size in enumerate(sizes_sorted):
        persisted_name, target_dir = _persisted_run(project_dir, run_name, size)
        persisted.append((size, persisted_name))

        print(f"  [{index + 1}/{len(sizes_sorted)}]  {size:g} mm ...", end="", flush=True)

        run_module.run(
            project_dir=project_dir,
            run_name=persisted_name,
            export_vtu=False,
            quiet=True,
        )

        archive = target_dir / "results" / "parsed_results.npz"
        data = np.load(archive)
        record = {
            "element_size": size,
            "run_name": persisted_name,
            "nodes": int(len(data["node_ids"])),
            "max_displacement": float(np.max(data["disp_magnitude"])),
            "peak_mises": float(np.max(data["mises"])) if "mises" in data else None,
        }
        if index == len(sizes_sorted) - 1:
            node, on_sets = locate_peak_stress(target_dir / "results")
            record["peak_node"] = node
            record["peak_on_boundaries"] = on_sets
        records.append(record)
        print(f"  {record['nodes']:>7} nodes   "
              f"{record['max_displacement']:.6g} mm", end="")
        if record["peak_mises"] is not None:
            print(f"   {record['peak_mises']:.6g} MPa", end="")
        print()

    manifest = {
        "run_name": run_name,
        "base_element_size": base_size,
        "sizes": [
            {"size": size, "run_name": persisted_name}
            for size, persisted_name in persisted
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {"records": records, "report": build_report(records)}


def build_report(records: list[dict[str, Any]]) -> str:
    """Render the comparison and a verdict."""
    lines = [
        "",
        "=" * 70,
        "  RESULT",
        "=" * 70,
        "",
        f"  {'element size':>14}  {'nodes':>9}  {'max disp':>14}  {'change':>9}",
        "  " + "-" * 54,
    ]

    for index, record in enumerate(records):
        if index == 0:
            change = "     -"
        else:
            previous = records[index - 1]["max_displacement"]
            current = record["max_displacement"]
            change = f"{(current - previous) / previous:+8.2%}" if previous else "     -"
        lines.append(
            f"  {record['element_size']:>11g} mm  {record['nodes']:>9}  "
            f"{record['max_displacement']:>11.6g} mm  {change:>9}"
        )

    if records[-1].get("peak_mises") is not None:
        lines += [
            "",
            f"  {'element size':>14}  {'peak stress':>14}  {'change':>9}",
            "  " + "-" * 44,
        ]
        for index, record in enumerate(records):
            if index == 0:
                change = "     -"
            else:
                previous = records[index - 1]["peak_mises"]
                current = record["peak_mises"]
                change = f"{(current - previous) / previous:+8.2%}" if previous else "     -"
            lines.append(
                f"  {record['element_size']:>11g} mm  {record['peak_mises']:>11.6g} MPa"
                f"  {change:>9}"
            )

    lines.append("")
    lines.append("  " + "-" * 66)

    # ------------------------------------------------------------ verdict
    final_change = abs(
        (records[-1]["max_displacement"] - records[-2]["max_displacement"])
        / records[-2]["max_displacement"]
    ) if records[-2]["max_displacement"] else 0.0

    if final_change <= DISPLACEMENT_TOLERANCE:
        lines += [
            f"  DISPLACEMENT HAS CONVERGED. The last refinement moved it by "
            f"{final_change:.2%},",
            f"  within the {DISPLACEMENT_TOLERANCE:.0%} threshold. The coarsest mesh in "
            f"this study is",
            "  adequate for displacement.",
        ]
    else:
        lines += [
            f"  DISPLACEMENT HAS NOT SETTLED. The last refinement moved it by "
            f"{final_change:.2%},",
            f"  above the {DISPLACEMENT_TOLERANCE:.0%} threshold. The mesh is still too "
            f"coarse - refine",
            "  further and repeat before relying on this result.",
        ]

    if records[-1].get("peak_mises") is not None:
        stress_change = abs(
            (records[-1]["peak_mises"] - records[-2]["peak_mises"])
            / records[-2]["peak_mises"]
        ) if records[-2]["peak_mises"] else 0.0

        lines.append("")
        if stress_change <= STRESS_TOLERANCE:
            lines.append(
                f"  PEAK STRESS HAS CONVERGED, moving {stress_change:.2%} on the last "
                f"refinement."
            )
        else:
            lines.append(
                f"  PEAK STRESS HAS NOT SETTLED, moving {stress_change:.2%} on the last "
                f"refinement."
            )
            on_boundaries = records[-1].get("peak_on_boundaries")
            lines.append("")
            if on_boundaries:
                names = ", ".join(on_boundaries)
                lines += [
                    f"  The peak sits on {names}, which carries a boundary condition.",
                    "",
                    "  IT WILL NEVER SETTLE, and that is not a fault of the mesh. Where a",
                    "  load or a constraint meets a sharp corner the elastic solution is",
                    "  singular - the true stress there is infinite - so the computed peak",
                    "  climbs with every refinement without limit. Refining further is",
                    "  chasing a number that does not exist.",
                    "",
                    "  Quote a stress from away from the boundary conditions instead, or",
                    "  model the fillet that the real part has and the idealisation does",
                    "  not. The displacement result above is unaffected by this.",
                ]
            elif on_boundaries == []:
                lines += [
                    "  The peak is in open material, away from every boundary condition,",
                    "  so it should converge and has not. The mesh genuinely is too coarse",
                    "  there. Refine further and repeat.",
                ]
            else:
                lines += [
                    "  Check where the peak is before refining further. On a boundary",
                    "  condition it will never settle, because the elastic solution there",
                    "  is singular. In open material it should, and has not.",
                ]

    lines += [
        "",
        "  " + "-" * 66,
        "  Convergence means the answer has stopped depending on the mesh. It",
        "  does not mean the answer is right: the material, the loads and the",
        "  idealisation all still have to be correct.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from core.logging_setup import setup_logging

    parser = argparse.ArgumentParser(
        description="Solve at a set of mesh sizes and report convergence."
    )
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name", type=str)
    parser.add_argument("--sizes", type=str, required=True,
                        help="Comma-separated element sizes to solve at, mm "
                             "(e.g. \"5,4,3,2.5\"). At least two required.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing study for this run, deleting "
                             "its persisted run folders first.")
    parser.add_argument("--force", action="store_true",
                        help="Attempt the study even if the finest mesh looks "
                             "unreasonably large.")
    args = parser.parse_args(argv)

    try:
        sizes = [float(part.strip()) for part in args.sizes.split(",") if part.strip()]
    except ValueError:
        raise PipelineError(
            f"--sizes must be a comma-separated list of numbers, got: {args.sizes!r}"
        )

    setup_logging()
    outcome = run_convergence_study(
        project_dir=args.project_dir,
        run_name=args.run_name,
        sizes=sizes,
        overwrite=args.overwrite,
        force=args.force,
    )
    print(outcome["report"])
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n{'=' * 70}\nPIPELINE ERROR\n{'=' * 70}\n{exc}\n", file=sys.stderr)
        sys.exit(1)
