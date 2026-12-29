"""
Per-tag reaction probe (O2.1): the force and moment a tag's supports exert on the body.

    fea reaction <project> <run> <TAG> [--about x,y,z] [--json]
    python -m tools.reaction_probe projects/<project> <run> <TAG> [--about x,y,z] [--json]

For a SOLVED run and a tag that carries a boundary condition, prints the resultant force
(sum of the printed nodal force RF over the tag's node rows at the DOFs the tag's OWN
constraint entries hold) and the moment of those forces about a reference point. RF is the
force the support exerts on the body. Undeformed coordinates, linear static runs only.
A valued entry (a prescribed displacement) is fine: the driven tag's reaction is the force
the displacement causes.

The result is ONE dict (status "ok" or "refused", with a machine-readable reason code on a
refusal); the text is printed from that same dict, --json prints the dict itself.

Exit codes: 0 = status ok. 1 = status refused (see REASON CODES). 2 = bad command line.

REASON CODES of a refusal (the "reason" field):
  run_not_found     the run folder does not exist
  not_static        the run's run_config.py asks for an analysis type other than static (modal, or
                    a word no door knows): the probe shows the reaction of a static analysis only.
                    Refused before any result file or the rest of run_config.py is read; the
                    message is the one line of solving.analysis_options.refuse_unless_static
                    (G5.1.2.d1). A type that cannot be read is no_config with the reader's text.
  load_history      the run's run_config.py holds a load history (HISTORY or CURVES): the probe sums
                    the reaction of one final state and does not read a load history in this version.
                    Refused at the same place as not_static, before the marker, parsed_results.npz
                    and the rest of run_config.py are read; the message is the one line of
                    solving.analysis_options.history_line (G8.2.2.c)
  no_results        the run has no parsed results yet (solve it first)
  results_incomplete  the results file lacks node ids, coordinates or nodal forces
  no_config         run_config.py is missing or cannot be read
  no_input          the solver input (.inp) of the run is missing or not exactly one
  gravity_run       the run has GRAVITY: build_metadata (the per-node gravity loads) is not
                    persisted, so the gravity correction cannot be applied after the fact
  centrifugal_run   the run has CENTRIFUGAL (a centrifugal load, G7.1.2.f): the share of the spinning
                    body load that acts on the held nodes, and so the correction of their printed
                    reaction, is not established in this version (asked after gravity_run)
  nonlinear_run     nlgeom or plasticity: undeformed coordinates are not the lever arm
  unknown_tag       the tag is not a node set of this run
  loaded_tag        the tag carries a load: its RF is the load passing through the coupling,
                    not a support reaction
  no_held_dof       the tag carries no boundary condition: its RF is an internal-force sum
  local_axes_run    the tag's own constraint entries name a system of local axes (G7.2.2.e): the
                    probe reads the DOFs a tag holds in global axes only in this version (G7.2.2.f
                    reads local axes), so it is refused, asked in tag_refusal right after
                    no_held_dof (config_refusal gives it too); the probe's arithmetic refuses such a
                    tag too (postprocessing.equilibrium.LocalAxesRefused), answered with this word,
                    never with no_nodes_in_result. A tag held in global axes on a run with local
                    axes is answered as before.
  dof_held_twice    a node-DOF of the tag's own mask is also held by another constraint entry:
                    CalculiX prints RF = 0 at such a node-DOF, so the sum would be an undercount
  no_nodes_in_result  none of the tag's nodes is in the result
  bad_reference_point --about is not three finite numbers

Coupling (R7): the config is read with core.config_loader.load_config_module, the node sets
with this module's own small reader from the run's .inp, the arrays from parsed_results.npz;
nothing is imported from run.py or tools/convergence.py. The arithmetic is
postprocessing.equilibrium.tag_resultant, which reuses constrained_reaction's mask.

The refusals that need ONLY run_config.py (gravity_run, centrifugal_run, nonlinear_run, loaded_tag,
no_held_dof, local_axes_run) are made by run_refusal and tag_refusal, from the one reading
read_config_terms; probe() calls them where those checks have always stood (run_refusal after no_results and the
reading, tag_refusal after no_input and unknown_tag), so its answers and their order are as
before. config_refusal gives the same ones from run_config.py alone, in the same order, for a
caller that must refuse before anything is solved: the convergence study's `--watch reaction:TAG`
(G6.5.2.b), which then calls probe() on each size run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import run_layout  # noqa: E402
from core.config_loader import load_config_module  # noqa: E402
from core.logging_setup import PipelineError  # noqa: E402
from postprocessing import equilibrium  # noqa: E402
from solving import analysis_options  # noqa: E402
from solving.analysis_options import parse_analysis  # noqa: E402

EXIT_OK = 0
EXIT_REFUSED = 1
EXIT_USAGE = 2

DOOR_REACTION = "the reaction probe (Reaction at a tagged face, fea reaction)"
"""The door's words in the one line of the guard (solving.analysis_options.refuse_unless_static)."""

SIGN_CONVENTION = ("RF is the force the support exerts on the body; the moment is sum of "
                   "(r - reference_point) x F over the held node-DOFs, r in undeformed coordinates (mm).")
REFERENCE_NOTES = {
    equilibrium.BBOX_CENTRE_METHOD: (
        "middle of the axis-aligned bounding box of the tag's nodes: exact for a face that is a rectangle "
        "aligned with the axes or symmetric about its box centre; NOT the area centroid of an unsymmetric "
        "outline. It is not pulled by mid-side nodes the way the node mean is."),
    equilibrium.USER_REFERENCE_METHOD: "the point given with --about, used as given.",
}


# ---------------------------------------------------------------------------------- node sets
def read_node_sets(inp_path: Path) -> dict[str, list[int]]:
    """The *NSET node sets of a CalculiX input file: name (upper case) -> node ids, in file order.
    Handles several ids per line and the GENERATE form (start, end, step)."""
    sets: dict[str, list[int]] = {}
    current: str | None = None
    generate = False
    for raw in Path(inp_path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("**"):
            continue
        if line.startswith("*"):
            parts = [p.strip() for p in line.split(",")]
            keyword = parts[0].upper()
            current, generate = None, False
            if keyword == "*NSET":
                for part in parts[1:]:
                    if part.upper().startswith("NSET="):
                        current = part.split("=", 1)[1].strip().upper()
                        sets.setdefault(current, [])
                    elif part.upper() == "GENERATE":
                        generate = True
            continue
        if current is None:
            continue
        numbers = [int(p) for p in (x.strip() for x in line.split(",")) if p.isdigit()]
        if generate and len(numbers) >= 2:
            step = numbers[2] if len(numbers) > 2 else 1
            sets[current].extend(range(numbers[0], numbers[1] + 1, step))
        else:
            sets[current].extend(numbers)
    return sets


# ---------------------------------------------------------------------------------- the result
def _doubly_held(tag: str, node_sets: dict[str, list[int]],
                 constraints: list[dict]) -> dict[tuple[str, int], set[int]]:
    """Node-DOFs of the tag's own mask that ANOTHER constraint entry also holds (valued or plain).
    Returns {(other tag, dof): the node ids}. CalculiX prints RF = 0 at such a node-DOF.
    G7.2.2.e: reached only for a tag in global axes (a tag held in local axes is refused before,
    local_axes_run). Its dof numbers meet those of a local entry of another tag on a SHARED node
    only, where the solver reads every dof of every entry in the local axes of that node (the node
    rules of solving.local_axes allow there only a global entry of all three dofs), so the numbers
    compare in one frame."""
    found: dict[tuple[str, int], set[int]] = {}
    own = [e for e in constraints if str(e.get("target", "")).upper() == tag]
    for mine in own:
        mine_nodes = {int(n) for n in node_sets.get(tag, [])}
        for other_entry in constraints:
            if other_entry is mine:
                continue
            other = str(other_entry.get("target", "")).upper()
            common = mine_nodes & {int(n) for n in node_sets.get(other, [])}
            if not common:
                continue
            for dof in {int(d) for d in mine["dof"]} & {int(d) for d in other_entry["dof"]}:
                found.setdefault((other, dof), set()).update(common)
    return found


def _refused(reason: str, message: str, **fields: Any) -> dict[str, Any]:
    return {"status": "refused", "reason": reason, "message": message, **fields}


# ---------------------------------------------------------------------------------- the config rules
def read_config_terms(config_path: Path) -> dict[str, Any]:
    """THE reading of a run's run_config.py for the probe: {"constraints", "loads", "gravity",
    "centrifugal", "analysis"} (CONSTRAINTS and LOADS as lists, GRAVITY or None, CENTRIFUGAL or None
    (G7.1.2.f), ANALYSIS through solving.analysis_options.parse_analysis). Raises whatever the
    reading raises; each caller answers that as no_config (a config that cannot be read is never
    read as "no condition")."""
    config = load_config_module(config_path, "run_config")
    return {"constraints": list(getattr(config, "CONSTRAINTS", []) or []),
            "loads": list(getattr(config, "LOADS", []) or []),
            "gravity": getattr(config, "GRAVITY", None),
            "centrifugal": getattr(config, "CENTRIFUGAL", None),
            "analysis": parse_analysis(getattr(config, "ANALYSIS", None))}


CENTRIFUGAL_RUN_TEXT = (
    "This run has a centrifugal load (CENTRIFUGAL). Part of the spinning body load acts on the held "
    "nodes themselves, and how CalculiX counts that part in the reaction it prints is not established "
    "in this version, so the probe would print a number that looks right and may be wrong. Refused.")
"""G7.1.2.f (PLAN R7): the text of the reason centrifugal_run (terminal, menu, MCP tool reaction and the
study's --watch reaction:TAG, one rule site: run_refusal)."""


def run_refusal(terms: dict[str, Any]) -> tuple[str, str] | None:
    """(reason, message) of the refusals of the whole run, in this order: gravity_run (GRAVITY is
    not None), centrifugal_run (CENTRIFUGAL is not None, G7.1.2.f; a run with both gets gravity_run),
    nonlinear_run (nlgeom or plasticity); None when none holds. `terms`: read_config_terms (a dict
    without the key "centrifugal" is read as a run without the load)."""
    if terms["gravity"] is not None:
        return ("gravity_run",
                "This run has GRAVITY. The per-node gravity loads (build_metadata) are not saved with a "
                "run, so the gravity correction of the reaction cannot be applied after the solve; the "
                "probe would print a number that looks right and is wrong. Refused.")
    if terms.get("centrifugal") is not None:
        return ("centrifugal_run", CENTRIFUGAL_RUN_TEXT)
    if terms["analysis"].nlgeom or terms["analysis"].plasticity:
        return ("nonlinear_run", "The probe is for linear static runs: with large deflection or "
                "plasticity the undeformed coordinates are not the lever arm. Refused.")
    return None


def tag_refusal(tag_name: str, terms: dict[str, Any]) -> tuple[str, str] | None:
    """(reason, message) of the refusals of the tag, in this order: loaded_tag (the tag, in upper
    case, is the target of a load), no_held_dof (no constraint entry targets it), local_axes_run
    (G7.2.2.e: one of its own constraint entries names a system of local axes, the key "system");
    None when none holds. `tag_name` in upper case; `terms`: read_config_terms."""
    loaded = {str(e.get("target", "")).upper() for e in terms["loads"]}
    if tag_name in loaded:
        return ("loaded_tag", f"Tag {tag_name} carries a load. The nodal force at a loaded face is the "
                "load passing through its coupling, not a support reaction (it sums to the applied "
                "force although the face holds nothing). Probe a tag that holds DOFs instead.")
    own = [e for e in terms["constraints"] if str(e.get("target", "")).upper() == tag_name]
    if not own:
        return ("no_held_dof", f"Tag {tag_name} holds no DOF (it carries no boundary condition). Its "
                "nodal force is an internal-force sum, not a reaction. Probe a tag that has a "
                "constraint.")
    if equilibrium.names_local_axes(own):
        return ("local_axes_run", local_axes_text(tag_name, own))
    return None


def local_axes_text(tag_name: str, own: list[dict]) -> str:
    """The message of local_axes_run (G7.2.2.e): equilibrium.TAG_LOCAL_TEXT with the tag and the
    system names its own entries give (as written; upper case)."""
    from solving.local_axes_options import SYSTEM_KEY, name_of

    names = sorted({name_of(e.get(SYSTEM_KEY)) or repr(e.get(SYSTEM_KEY)) for e in own if SYSTEM_KEY in e})
    return equilibrium.TAG_LOCAL_TEXT.format(tag=tag_name, systems=", ".join(names))


def config_refusal(config_path: Path, tag: str) -> tuple[str, str] | None:
    """(reason, message) of the first refusal of the probe that needs ONLY run_config.py, in the
    probe's own order: gravity_run, centrifugal_run, nonlinear_run, loaded_tag, no_held_dof,
    local_axes_run; None when none holds.
    ("no_config", the reader's text) when the file cannot be read. Nothing else is read: no result
    file, no solver input, so a tag that is no node set of the run is not told apart here from a
    tag that carries no condition (both give no_held_dof): the caller checks the tag first
    (tools.convergence.watch_plan against the base run's tag list; probe() against the node sets of
    the deck, unknown_tag). Called by watch_plan on the BASE run of a study before anything is
    built (G6.5.2.b)."""
    try:
        terms = read_config_terms(config_path)
    except Exception as exc:  # noqa: BLE001  (a config that cannot be read is a loud refusal, not a guess)
        return ("no_config", f"run_config.py cannot be read: {exc}")
    return run_refusal(terms) or tag_refusal(str(tag).upper(), terms)


def _vec(v: Any) -> list[float]:
    return [float(x) for x in v]


def _shared_nodes(tag: str, node_sets: dict[str, list[int]], rows_ids: set[int],
                  constraints: list[dict], loads: list[dict]) -> dict[str, Any]:
    """Nodes of this tag that another node set of the run (another tag) also contains. G7.2.2.e:
    reached for a tag in global axes only, after dof_held_twice: a tag in local axes that shares a
    node with it holds a dof there that this tag's three global dofs hold too (the node rules), so
    that answer is dof_held_twice and no local tag is listed here."""
    own_dofs = {int(d) for e in constraints if str(e["target"]).upper() == tag for d in e["dof"]}
    others: dict[str, dict[str, Any]] = {}
    loaded = {str(e.get("target", "")).upper() for e in loads}
    names = set(node_sets) - {tag}
    for other in sorted(names):
        common = rows_ids & {int(n) for n in node_sets.get(other, [])}
        if not common:
            continue
        other_dofs = {int(d) for e in constraints if str(e["target"]).upper() == other for d in e["dof"]}
        others[other] = {"nodes": len(common),
                         "role": ("holds dofs" if other_dofs else "loaded" if other in loaded
                                  else "no boundary condition"),
                         "dofs_held_by_that_tag": sorted(other_dofs),
                         "dofs_held_by_both": sorted(own_dofs & other_dofs)}
    count = len(set().union(*[rows_ids & {int(n) for n in node_sets.get(o, [])} for o in others])) if others else 0
    note = ("none of this tag's nodes belongs to another tag." if not others else
            "these nodes are also in the tags listed; a node-DOF held by both tags is counted in BOTH "
            "tags' sums, so per-tag sums may overlap (the sum over all tags is not the sum of these).")
    return {"count": count, "tags": others, "note": note}


def held_tags(project_dir: Path, run: str) -> tuple[list[str], str | None]:
    """The tags of a run that the probe can be asked about by its rules: tags with a constraint
    entry in run_config.py and no load (a loaded tag is refused, no_held_dof tags carry nothing).
    Returns (tags, None), or ([], reason sentence) when the config cannot be read. Used by the
    menu to offer a choice; probe() still makes every refusal itself."""
    config_path = run_layout.config_file(run_layout.run_root(Path(project_dir), run))
    try:
        config = load_config_module(config_path, "run_config")
        constraints = list(getattr(config, "CONSTRAINTS", []) or [])
        loads = list(getattr(config, "LOADS", []) or [])
        loaded = {str(e.get("target", "")).upper() for e in loads}
        return sorted({str(e["target"]).upper() for e in constraints} - loaded), None
    except Exception as exc:  # noqa: BLE001
        return [], f"run_config.py of {Path(project_dir).name}/{run} cannot be read: {exc}"


def parse_about(text: str) -> list[float]:
    """'x,y,z' -> three finite floats (mm); ValueError otherwise."""
    try:
        values = [float(p) for p in text.split(",")]
    except ValueError:
        values = []
    if len(values) != 3 or not all(np.isfinite(values)):
        raise ValueError("a reference point needs three numbers: x,y,z (mm)")
    return values


def probe(project_dir: Path, run: str, tag: str, about: list[float] | None = None) -> dict[str, Any]:
    """Build the result dict for one tag of one run. Never raises for a refusal: the dict says so."""
    tag_name = str(tag).upper()
    project_dir = Path(project_dir)
    run_dir = run_layout.run_root(project_dir, run)
    run_id = f"{project_dir.name}/{run}"
    base = {"tag": tag_name, "run": run_id}
    if not run_dir.is_dir():
        return _refused("run_not_found", f"Run folder not found: {run_dir}", **base)

    # G5.1.2.d1: a run whose ANALYSIS is not static is refused HERE, before the marker, the .npz
    # and the rest of run_config.py are read (the one reader and guard of G5.1.2.d).
    try:
        analysis_options.refuse_unless_static(run_dir, DOOR_REACTION, run_id)
    except analysis_options.NotStaticRun as refusal:
        return _refused("not_static", str(refusal), **base)
    except analysis_options.HistoryRun as refusal:      # G8.2.2.c
        return _refused("load_history", str(refusal), **base)
    except PipelineError as fault:
        return _refused("no_config", str(fault), **base)

    results = run_layout.results_dir(run_dir)
    npz_path = run_layout.parsed_results_file(results)
    # The marker of a run not completed (G-H.14.2.b1): files of an EARLIER solve may still stand
    # beside it (a deletion that failed, a kill during it). They are never read as this run's.
    from tagging import run_record   # the one reader of the marker text
    not_completed = run_record.not_completed_first_line(results)
    if not_completed is not None:
        return _refused("no_results", f"Run {run_id} has no results: {not_completed} "
                        "Solve the run first.", **base)
    if not npz_path.is_file():
        return _refused("no_results", f"Run {run_id} has no results yet ({npz_path} is missing). "
                        "Solve the run first.", **base)
    config_path = run_layout.config_file(run_dir)
    sources = {"parsed_results": str(npz_path), "run_config": str(config_path)}
    try:
        terms = read_config_terms(config_path)
    except Exception as exc:  # noqa: BLE001  (a config that cannot be read is a loud refusal, not a guess)
        return _refused("no_config", f"run_config.py of {run_id} cannot be read: {exc}", **base,
                        source_files=sources)
    constraints, loads = terms["constraints"], terms["loads"]

    refusal = run_refusal(terms)               # gravity_run, nonlinear_run: where they always stood
    if refusal is not None:
        return _refused(*refusal, **base, source_files=sources)

    inp_files = run_layout.inp_files(results)
    if len(inp_files) != 1:
        return _refused("no_input", f"Expected exactly one solver input in {run_layout.raw_dir(run_dir)}, "
                        f"found {len(inp_files)}.", **base, source_files=sources)
    sources["solver_input"] = str(inp_files[0])
    node_sets = read_node_sets(inp_files[0])

    if tag_name not in node_sets:
        return _refused("unknown_tag", f"Tag {tag_name} is not in run {run_id}. Tags of this run: "
                        f"{', '.join(sorted(node_sets)) or 'none'}.", **base, source_files=sources)
    refusal = tag_refusal(tag_name, terms)     # loaded_tag, no_held_dof: after unknown_tag, as always
    if refusal is not None:
        return _refused(*refusal, **base, source_files=sources)

    twice = _doubly_held(tag_name, node_sets, constraints)
    if twice:
        parts = [f"{other} (dof {dof}, {len(nodes)} nodes)" for (other, dof), nodes in sorted(twice.items())]
        return _refused(
            "dof_held_twice",
            f"Tag {tag_name} shares node-DOFs with another constraint entry: {'; '.join(parts)}. "
            "CalculiX reports zero reaction at a node-DOF that is held by two entries, so the sum "
            "over this tag would be wrong (an undercount that looks fine). Refused. Hold each "
            "node-DOF in one entry only.", **base, source_files=sources,
            held_twice=[{"other_tag": other, "dof": dof, "nodes": len(nodes)}
                        for (other, dof), nodes in sorted(twice.items())])

    with np.load(npz_path) as data:
        missing = [k for k in ("node_ids", "nodal_force", "coordinates") if k not in data.files]
        if missing:
            return _refused("results_incomplete", f"{npz_path} lacks: {', '.join(missing)}.", **base,
                            source_files=sources)
        parsed = {k: np.array(data[k]) for k in ("node_ids", "nodal_force", "coordinates")}
    try:
        res = equilibrium.tag_resultant(parsed, node_sets, constraints, tag_name, about)
    except equilibrium.LocalAxesRefused as exc:      # G7.2.2.e: never swallowed as no_nodes_in_result
        return _refused("local_axes_run", str(exc), **base, source_files=sources)
    except PipelineError as exc:
        reason = "bad_reference_point" if "reference point" in str(exc) else "no_nodes_in_result"
        return _refused(reason, str(exc), **base, source_files=sources)

    index_of = {int(n) for n in parsed["node_ids"]}
    in_result = {int(n) for n in node_sets[tag_name] if int(n) in index_of}
    driven = [e for e in res.entries if "value" in e]
    disclaimer = ["Linear static run; nodal forces as printed by CalculiX (about 7 significant digits); "
                  "undeformed coordinates. A coarse-mesh result is DIRECTION ONLY, not a validation."]
    if driven:
        disclaimer.append("This tag has a prescribed displacement: its force is what the displacement "
                          "causes (REPORTED), not a load that was applied.")
    return {
        "status": "ok", "reason": None, "tag": tag_name, "run": run_id,
        "force": _vec(res.force), "force_magnitude": float(np.linalg.norm(res.force)),
        "moment": _vec(res.moment), "moment_magnitude": float(np.linalg.norm(res.moment)),
        "reference_point": _vec(res.reference_point), "reference_method": res.reference_method,
        "reference_note": REFERENCE_NOTES[res.reference_method],
        "dofs_held": res.dofs_held, "node_count": res.node_count, "nodes_in_set": res.nodes_in_set,
        "entries": [{"dof": [int(d) for d in e["dof"]], "value_mm": e.get("value")} for e in res.entries],
        "shared_nodes": _shared_nodes(tag_name, node_sets, in_result, constraints, loads),
        "sign_convention": SIGN_CONVENTION, "disclaimer": disclaimer, "source_files": sources,
    }


# ---------------------------------------------------------------------------------- text
def format_text(result: dict[str, Any]) -> str:
    """The human-readable text, made only from the result dict."""
    lines = [""]
    if result["status"] != "ok":
        lines += [f"  REACTION PROBE REFUSED  [{result['reason']}]",
                  f"  Run {result['run']}, tag {result['tag']}", "", f"  {result['message']}", ""]
        return "\n".join(lines)
    f, m, ref = result["force"], result["moment"], result["reference_point"]
    shared = result["shared_nodes"]
    lines += [
        f"  REACTION PROBE - run {result['run']}, tag {result['tag']}   status: ok",
        f"  DOFs held by this tag: {result['dofs_held']}   nodes: {result['node_count']} "
        f"(of {result['nodes_in_set']} in its node set)",
        f"  Force  (N):    ({f[0]:.6g}, {f[1]:.6g}, {f[2]:.6g})   magnitude {result['force_magnitude']:.6g}",
        f"  Moment (N*mm): ({m[0]:.6g}, {m[1]:.6g}, {m[2]:.6g})   magnitude {result['moment_magnitude']:.6g}",
        f"  About: ({ref[0]:.6g}, {ref[1]:.6g}, {ref[2]:.6g}) mm   method: {result['reference_method']}",
        f"         {result['reference_note']}",
        f"  Sign: {result['sign_convention']}",
    ]
    for entry in result["entries"]:
        if entry["value_mm"] is not None:
            lines.append(f"  Entry dof {entry['dof']}: prescribed displacement {entry['value_mm']} mm")
    if shared["count"]:
        for other, info in shared["tags"].items():
            lines.append(f"  Shared nodes with {other}: {info['nodes']} ({info['role']}; "
                         f"DOFs held by both: {info['dofs_held_by_both'] or 'none'})")
    lines.append(f"  Shared nodes: {shared['count']} - {shared['note']}")
    lines += [f"  NOTE: {d}" for d in result["disclaimer"]]
    lines += ["  Sources: " + ", ".join(f"{k}={v}" for k, v in result["source_files"].items()), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------- command line
def _about(text: str) -> list[float]:
    try:
        return parse_about(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--about needs three numbers: x,y,z (mm)") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fea reaction", description="Force and moment of a tag's reaction in a solved run.")
    parser.add_argument("project_dir", type=Path)
    parser.add_argument("run_name")
    parser.add_argument("tag")
    parser.add_argument("--about", type=_about, default=None, metavar="x,y,z",
                        help="Reference point of the moment (mm). Default: the tag's bounding-box centre.")
    parser.add_argument("--json", action="store_true", help="Print the result dict as JSON only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)  # exit code 2 on bad usage (argparse)
    result = probe(args.project_dir, args.run_name, args.tag, args.about)
    print(json.dumps(result, indent=2) if args.json else format_text(result))
    return EXIT_OK if result["status"] == "ok" else EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
