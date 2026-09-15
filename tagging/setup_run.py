"""
Guided run configuration builder.

Tagging names the faces and edges of a part. It says nothing about what they
are FOR - which is clamped, which carries load, how much. That meaning lives in
a run configuration, and until now writing one meant editing Python by hand.

This asks instead. It reads the tags already recorded, asks what each one does,
asks for the material and mesh density, shows a summary, and writes the file.

The output is still an ordinary run_config.py, readable and editable and under
version control. Answering questions is an easier way to produce one than
typing it, but it is not a different kind of thing - which matters, because a
run has to stay reproducible from its configuration alone.
"""

from pathlib import Path
from typing import Any

from core import pipeline_config as cfg
from core.logging_setup import PipelineError, get_logger
from core.materials import material_loader
from tagging import fingerprint

log = get_logger(__name__)

AXES = {1: ("x", 0), 2: ("y", 1), 3: ("z", 2)}


# --------------------------------------------------------------------------- #
# Prompting helpers
# --------------------------------------------------------------------------- #

def ask_choice(question: str, options: list[tuple[str, str]], default: int = 1) -> str:
    """
    Ask a numbered multiple-choice question and return the chosen key.

    The label is accepted as well as the number. Asked which axis a force acts
    along, typing "x" is the obvious thing to do, and being told to use a number
    instead is a small insult from a tool that clearly understood.
    """
    print()
    print(f"  {question}")
    for index, (_, label) in enumerate(options, start=1):
        marker = " (default)" if index == default else ""
        print(f"      {index}. {label}{marker}")

    while True:
        answer = _input(f"  > [{default}] ").strip()
        if not answer:
            return options[default - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]

        lowered = answer.lower()
        matches = [
            key for key, label in options
            if label.lower() == lowered or label.lower().startswith(lowered)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"      '{answer}' matches more than one option - use its number.")
            continue

        print(f"      Enter 1 to {len(options)}, or the name of an option.")


def ask_axis(question: str, options: list[tuple[str, str]], default: int = 1) -> str:
    """
    Ask which axis a direction is along, accepting an optional leading sign.

    Identical to ask_choice(), except a leading "-" or "+" on a typed axis
    letter ("-x", "+y") is accepted and discarded before matching. Typing the
    signed form a person naturally reaches for - the same one used elsewhere
    in engineering notation - should not be rejected just because the axis
    itself has no sign.

    The sign carries no meaning here deliberately: which way the axis points
    is decided by the magnitude entered afterwards (for a force) or has no
    meaning at all (for a symmetry direction, which has no magnitude to
    flip). Acting on the sign in two different places risks them disagreeing
    about which way "the other way" points, so it is accepted only to avoid
    a needless rejection, then dropped.

    This wrapper is deliberately separate from ask_choice() rather than a
    change to it: ask_choice() also serves role selection, material choice
    and yes/no confirms, none of which should treat a leading "-" as
    anything but wrong input.
    """
    print()
    print(f"  {question}")
    for index, (_, label) in enumerate(options, start=1):
        marker = " (default)" if index == default else ""
        print(f"      {index}. {label}{marker}")

    while True:
        answer = _input(f"  > [{default}] ").strip()
        if not answer:
            return options[default - 1][0]
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]

        body = answer[1:] if answer[0] in "+-" else answer
        lowered = body.lower()
        matches = [
            key for key, label in options
            if lowered and (label.lower() == lowered or label.lower().startswith(lowered))
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"      '{answer}' matches more than one option - use its number.")
            continue

        print(f"      Enter 1 to {len(options)}, the name of an option, or a signed "
              f"axis such as -x.")


def ask_number(question: str, default: float | None = None,
               allow_negative: bool = True) -> float:
    """Ask for a number, with an optional default."""
    suffix = f" [{default:g}]" if default is not None else ""
    while True:
        answer = _input(f"  {question}{suffix} > ").strip()
        if not answer and default is not None:
            return float(default)
        try:
            value = float(answer)
        except ValueError:
            print("      That is not a number.")
            continue
        if not allow_negative and value <= 0:
            print("      Must be greater than zero.")
            continue
        return value


def ask_text(question: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    answer = _input(f"  {question}{suffix} > ").strip()
    return answer or default


def _input(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        raise PipelineError("Cancelled. Nothing was written.") from None


# --------------------------------------------------------------------------- #
# Per-entity questions
# --------------------------------------------------------------------------- #

def ask_entity_role(name: str, entry: dict[str, Any]) -> dict[str, Any] | None:
    """
    Ask what one tagged entity is for.

    Returns:
        A dictionary describing the role, or None if it has none.
    """
    members = fingerprint.as_members(entry)
    kind = "face" if entry["dim"] == fingerprint.DIM_FACE else "edge"
    if len(members) > 1:
        kind = f"{len(members)} {kind}s"
    centroid = ", ".join(f"{v:.1f}" for v in fingerprint.entry_centroid(entry))
    size_label = "area" if entry["dim"] == fingerprint.DIM_FACE else "length"

    print()
    print("  " + "-" * 62)
    print(f"  {name}   ({kind} at {centroid}, {size_label} "
          f"{fingerprint.entry_size(entry):.1f})")
    print("  " + "-" * 62)

    options = [
        ("fixed", "Fully fixed - clamped, cannot move at all"),
        ("symmetry", "Held in one direction only - a symmetry plane or a support"),
        ("force", "Carries a force"),
    ]
    if entry["dim"] == fingerprint.DIM_FACE:
        options.append(("pressure", "Carries a pressure"))
    options.append(("none", "Nothing - only used for measuring results"))

    role = ask_choice(f"What is {name} for?", options, default=len(options))

    if role == "none":
        return None

    if role == "fixed":
        return {"kind": "constraint", "dof": [1, 2, 3]}

    if role == "symmetry":
        axis = ask_axis(
            "Held in which direction?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=1,
        )
        return {"kind": "constraint", "dof": [int(axis)]}

    if role == "force":
        axis = ask_axis(
            "Which direction does the force act along?",
            [("1", "x"), ("2", "y"), ("3", "z")],
            default=2,
        )
        magnitude = ask_number(
            "Total force in newtons (negative acts the other way)", default=-500.0
        )
        vector = [0.0, 0.0, 0.0]
        vector[AXES[int(axis)][1]] = magnitude
        return {"kind": "load", "type": "force", "vector": vector}

    if role == "pressure":
        print()
        print("      Pressure is positive INTO the face, so a positive value")
        print("      pushes on the surface rather than pulling.")
        magnitude = ask_number("Pressure in MPa", default=0.1)
        return {"kind": "load", "type": "pressure", "magnitude": magnitude}

    return None


# --------------------------------------------------------------------------- #
# Suggested element size
# --------------------------------------------------------------------------- #

def suggest_element_size(step_path: Path) -> float | None:
    """
    Propose an element size from the part's smallest overall dimension.

    Roughly five elements across the thinnest direction, which is a reasonable
    starting point for a bending problem with quadratic tetrahedra. It is a
    starting point, not an answer - mesh density has to be checked by refining
    and seeing whether the result moves.
    """
    try:
        from meshing import gmsh_import
        gmsh = gmsh_import.import_step(step_path)
        try:
            bbox = gmsh.model.getBoundingBox(-1, -1)
        finally:
            gmsh_import.finalize_gmsh()
    except Exception as exc:  # noqa: BLE001 - a suggestion is never load-bearing
        log.warning("Could not measure the geometry to suggest a size: %s", exc)
        return None

    spans = [bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]]
    smallest = min(s for s in spans if s > 0)
    suggestion = smallest / 5.0

    # Round to something a person would actually type.
    for step in (0.1, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 500):
        if suggestion <= step:
            return float(step)
    return float(round(suggestion))


# --------------------------------------------------------------------------- #
# File generation
# --------------------------------------------------------------------------- #

def render_config(material: str, element_size: float,
                  constraints: list[dict], loads: list[dict],
                  project: str, run_name: str) -> str:
    """Render a run_config.py from the answers given."""
    lines = [
        '"""',
        f"{project} - {run_name}",
        "",
        "Written by the guided setup. This is an ordinary configuration file:",
        "edit it directly whenever that is quicker than answering questions again.",
        "",
        f"Units are {cfg.UNIT_SYSTEM} throughout - lengths in mm, forces in N,",
        "stresses and pressures in MPa.",
        '"""',
        "",
        f'MATERIAL = "{material}"',
        "",
        f"ELEMENT_SIZE = {element_size:g}",
        '"""Target element edge length in mm. Smaller means a finer mesh and a',
        "longer solve. If a result changes when this is reduced, the mesh was too",
        'coarse to trust."""',
        "",
        "CONSTRAINTS = [",
    ]

    for entry in constraints:
        dof = entry["dof"]
        labels = "".join(AXES[d][0] for d in dof)
        comment = "fully fixed" if len(dof) == 3 else f"held in {labels} only"
        lines.append(
            f'    {{"target": "{entry["target"]}", "dof": {dof}}},'
            f"  # {comment}"
        )

    lines += [
        "]",
        '"""Degrees of freedom 1, 2 and 3 are movement along x, y and z. Solid',
        'elements have no rotation, so a full clamp is all three."""',
        "",
        "LOADS = [",
    ]

    for entry in loads:
        if entry["type"] == "force":
            vector = entry["vector"]
            axis = next((AXES[i + 1][0] for i, v in enumerate(vector) if v), "?")
            magnitude = next((v for v in vector if v), 0.0)
            lines.append(
                f'    {{"target": "{entry["target"]}", "type": "force", '
                f'"vector": [{vector[0]:g}, {vector[1]:g}, {vector[2]:g}]}},'
                f"  # {abs(magnitude):g} N along {'-' if magnitude < 0 else '+'}{axis}"
            )
        else:
            lines.append(
                f'    {{"target": "{entry["target"]}", "type": "pressure", '
                f'"magnitude": {entry["magnitude"]:g}}},'
                f"  # MPa, positive into the face"
            )

    lines += [
        "]",
        "",
        "# VALIDATION is optional. It compares the result against a known answer and",
        "# fails the run if they disagree. There is no known answer for a real part,",
        "# so it is absent here - see the bundled example projects for how it is used.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def setup_run(project_dir: Path, run_name: str | None = None) -> Path:
    """
    Ask what each tagged entity does and write a run configuration.

    Returns:
        Path to the written run_config.py.
    """
    project_dir = Path(project_dir)
    project = project_dir.name

    manifest = fingerprint.load_manifest(project_dir / "tagging" / "tag_manifest.json")
    entries = manifest["tags"]

    print()
    print("=" * 66)
    print(f"  SET UP A RUN  -  {project}")
    print("=" * 66)
    print(f"  {len(entries)} tagged entities. For each one, say what it does.")
    print("  Press Enter to take the default shown in brackets.")

    # A visual reference alongside the text questions below, showing every
    # tagged face and edge already named and coloured - the same view
    # `fea view <project> --tags` shows on its own. This is read-only: it is
    # never clicked or driven from here, only rotated and looked at while
    # answering. If it cannot be opened for any reason, setup carries on
    # with text only - a missing visual aid should never block writing a
    # run configuration, which is the part that actually matters.
    step_files = sorted(
        p for p in (project_dir / "geometry").glob("*")
        if p.suffix.lower() in (".step", ".stp")
    )
    if step_files:
        try:
            from viewing import gmsh_viewer
            gmsh_viewer.view_geometry(
                step_path=step_files[0],
                project_dir=project_dir,
                show_tags=True,
                show_labels=False,
                background=True,
            )
        except Exception as exc:  # noqa: BLE001 - a visual aid is never load-bearing
            log.warning("Could not open the tagged-geometry view: %s", exc)
            print(f"\n  (Continuing with text only - could not open the geometry "
                  f"view: {exc})\n")

    constraints: list[dict] = []
    loads: list[dict] = []

    for name, entry in sorted(entries.items()):
        role = ask_entity_role(name, entry)
        if role is None:
            continue
        if role["kind"] == "constraint":
            constraints.append({"target": name, "dof": role["dof"]})
        else:
            loads.append({"target": name, **{k: v for k, v in role.items() if k != "kind"}})

    if not constraints:
        raise PipelineError(
            "No constraints were set. An unconstrained part can drift freely and the "
            "solver will report a singular stiffness matrix. At least one entity must "
            "be held."
        )
    if not loads:
        raise PipelineError(
            "No loads were set. With nothing pushing on it, every displacement would "
            "be zero."
        )

    # --------------------------------------------------------------- material
    available = material_loader.available_materials()
    material = ask_choice(
        "Which material?",
        [(m, m) for m in available],
        default=1,
    )

    # ----------------------------------------------------------- element size
    step_files = sorted(
        p for p in (project_dir / "geometry").glob("*")
        if p.suffix.lower() in (".step", ".stp")
    )
    suggestion = suggest_element_size(step_files[0]) if step_files else None
    print()
    if suggestion:
        print(f"  Suggested element size: {suggestion:g} mm")
        print("  (about five elements across the thinnest part of the geometry)")
    element_size = ask_number("Element size in mm", default=suggestion or 5.0,
                              allow_negative=False)

    # --------------------------------------------------------------- run name
    runs_dir = project_dir / "runs"
    if run_name is None:
        existing = {p.name for p in runs_dir.glob("*")} if runs_dir.is_dir() else set()
        index = 1
        while f"run_{index:02d}" in existing:
            index += 1
        run_name = ask_text("Name for this run", default=f"run_{index:02d}")

    run_dir = runs_dir / run_name
    config_path = run_dir / "run_config.py"

    # ---------------------------------------------------------------- summary
    print()
    print("=" * 66)
    print("  SUMMARY")
    print("=" * 66)
    for entry in constraints:
        labels = "".join(AXES[d][0] for d in entry["dof"])
        held = "fully fixed" if len(entry["dof"]) == 3 else f"held in {labels}"
        print(f"  {entry['target']:<20} {held}")
    for entry in loads:
        if entry["type"] == "force":
            magnitude = next((v for v in entry["vector"] if v), 0.0)
            axis = next((AXES[i + 1][0] for i, v in enumerate(entry["vector"]) if v), "?")
            print(f"  {entry['target']:<20} {abs(magnitude):g} N along "
                  f"{'-' if magnitude < 0 else '+'}{axis}")
        else:
            print(f"  {entry['target']:<20} {entry['magnitude']:g} MPa pressure")
    print(f"  {'material':<20} {material}")
    print(f"  {'element size':<20} {element_size:g} mm")
    print(f"  {'writing to':<20} {config_path}")
    print("=" * 66)

    if config_path.is_file():
        print()
        print(f"  {config_path} already exists.")
        confirm = ask_choice(
            "Overwrite it?",
            [("no", "No, cancel"), ("yes", "Yes, overwrite")],
            default=1,
        )
        if confirm == "no":
            raise PipelineError("Cancelled. Nothing was written.")

    confirm = ask_choice("Write this configuration?",
                         [("yes", "Yes"), ("no", "No, cancel")], default=1)
    if confirm == "no":
        raise PipelineError("Cancelled. Nothing was written.")

    run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        render_config(material, element_size, constraints, loads, project, run_name),
        encoding="utf-8",
    )

    print()
    print(f"  Written: {config_path}")
    print()
    print("  Check the boundary conditions are on the right faces, then run it:")
    print(f"      fea view {project} --tags")
    print(f"      fea run {project} {run_name}")
    print()
    return config_path


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from core.logging_setup import setup_logging

    parser = argparse.ArgumentParser(description="Build a run configuration by answering questions.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name", nargs="?", default=None)
    args = parser.parse_args(argv)

    setup_logging()
    import logging
    logging.disable(logging.INFO)

    setup_run(args.project_dir, args.run_name)
    return 0


if __name__ == "__main__":
    import sys
    try:
        sys.exit(main())
    except PipelineError as exc:
        print(f"\n  {exc}\n")
        sys.exit(1)
