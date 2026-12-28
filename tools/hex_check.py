"""
Hex check (G6.3.2.a): can this part get a hex mesh, along which directions, and if not why.

    fea hex-check <project | STEP file> [--json]
    python -m tools.hex_check <project folder | STEP file> [--json]

READ-ONLY: the STEP file is read with Gmsh's geometry calls only (import, entities, boundaries,
types, normals, values, lengths). No mesh is built, no file is written, no project is changed.

A word that ends in .step or .stp is read as that file. Any other word is the path of a project
folder; its one STEP file is found by run.find_step_file (no STEP file or several: refused with
that function's words). `fea hex-check` resolves a project word itself, as every `fea` command
does (cli.resolve_project, in the workspace's projects folder), and hands on that folder's full
path; a word it cannot resolve is refused there (refusal() below), before this module's process.
Every refusal is ONE line: a file Gmsh cannot read, or any other failure while the real geometry
is read, is refused (exit 1), never a traceback.

For each DIRECTION d (an axis whose two extreme planes of the part each hold at least one planar
face normal to d: the two ENDS) the report gives a verdict:
  not_hexable  the part is not a sweep along d: an end of several faces, a face normal to d
               between the ends (a step), a wall not parallel to d (taper or another wall), a
               wall face that touches neither end (an imprinted patch), or faces of one wall that
               join along a curve that is neither parallel to d nor at a level (a plane normal
               to d): neither face spans end to end. Faces joined along a curve PARALLEL to d (a
               cylinder split in two, the tangent fillets of a rounded end) are two walls that
               each span end to end: no split.
  swept        a sweep along d, but not a block today: an end that is not a rectangle
               (meshing/rectangular_cross_section.detect_rectangle, imported), a wall of several
               faces, or today's length rule (meshing/hex_mesher._classify_curves_by_direction,
               called unchanged)
  block        a sweep along d with rectangular ends, every wall one face, and the length rule met
Walls are judged parallel as tools/sweep_classifier.py judges them (its own functions, 1.0 deg).

TODAY: tools/sweep_classifier.classify_sweepability is run unchanged on the same file, after this
command's own Gmsh session has ended (as run.py starts it as a child): its axis is the direction
today's `fea mesh --hex` takes. The PART verdict is block only when that direction is block; else
swept when any direction is block or swept; else not_hexable. One solid: a tet mesh stays
available; several solids: today's tet sizing calls the same classifier, which refuses them.

Exit codes: 0 the report was made (whatever the verdicts); 1 the input was refused; 2 usage.
With the exact word --json stdout holds ONE JSON object (schema: core/hex_check_json.build_body).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.logging_setup import PipelineError  # noqa: E402

STEP_SUFFIXES = (".step", ".stp")
WALL_TOLERANCE_DEG = 1.0          # tools/sweep_classifier.classify_sweepability's default, unchanged
LEVEL_REL_TOL = 1e-6              # PROVISIONAL: x the bounding-box diagonal, for "lies in a plane normal to d"
CURVE_SAMPLES = 33                # PROVISIONAL: points per curve for the extreme planes and the levels
TET_AVAILABLE = "A tet mesh stays available for this part."
STEP_MAGIC = b"ISO-10303-21"      # the first token of every STEP file (ISO 10303-21 exchange structure)
STEP_HEAD_BYTES = 65536           # PROVISIONAL: bytes read to find it (comments before it included)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fea hex-check",
        description="Report whether a part can get a hex mesh, along which directions, and if not why. "
                    "Read-only.")
    parser.add_argument("target", help="A project (its folder or its exact name) or a .step/.stp file.")
    return parser


# --------------------------------------------------------------------------- the input
def resolve_step(word: str) -> tuple[Path, str | None]:
    """(STEP file, project name or None) for the word; PipelineError when it is refused.

    A relative word is read from the current folder (the module door's own; `fea hex-check`
    hands on full paths only)."""
    path = Path(word).expanduser()
    if word.lower().endswith(STEP_SUFFIXES):
        if not path.is_file():
            raise PipelineError(f"STEP file not found: {word}")
        return path.resolve(), None
    if not path.is_dir():
        raise PipelineError(f"{word} is not a STEP file (.step or .stp) and not a project folder.")
    from run import find_step_file
    project_dir = path.resolve()
    return find_step_file(project_dir), project_dir.name


def one_line(text) -> str:
    """A message as ONE line: its non-empty lines, stripped, joined by a space."""
    return " ".join(part.strip() for part in str(text).splitlines() if part.strip())


def refusal(argv: list[str], message: str) -> tuple[int, bytes]:
    """A refusal made by `fea hex-check` before this module's process starts (cli.py could not
    resolve the project word). Writes ONE line on stderr that begins "fea hex-check:" and returns
    (exit code 1, the bytes for stdout): with the exact word --json among argv ONE body of
    core.hex_check_json (status error), else nothing."""
    from core import hex_check_json, json_stdout

    text = one_line(message)
    print(f"fea hex-check: {text}", file=sys.stderr)
    sys.stderr.flush()
    if not json_stdout.requested(argv):
        return hex_check_json.EXIT_CODES[hex_check_json.ERROR], b""
    body = hex_check_json.build_body(hex_check_json.ERROR, 1, text)
    return body["exit_code"], hex_check_json.dumps(body).encode("ascii")


# --------------------------------------------------------------------------- geometry helpers
def _unit(vector) -> list[float]:
    values = [float(c) for c in vector]
    norm = math.sqrt(sum(c * c for c in values))
    return [c / norm for c in values]


def _dot(a, b) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _canonical(axis) -> list[float]:
    """The axis with its first clearly non-zero component positive."""
    for c in axis:
        if abs(c) > 1e-9:
            return [-x + 0.0 for x in axis] if c < 0 else [x + 0.0 for x in axis]
    return [x + 0.0 for x in axis]


def _axis_name(axis) -> str | None:
    for name, unit in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
        if abs(abs(_dot(axis, unit)) - 1.0) <= 1e-9:
            return name
    return None


def _shown_axis(axis) -> str:
    name = _axis_name(axis)
    return name if name else "(" + ", ".join(f"{_clean(c):g}" for c in axis) + ")"


def _clean(value: float) -> float:
    return round(float(value), 6) + 0.0


def _same_direction(a, b, tolerance_deg: float = WALL_TOLERANCE_DEG) -> bool:
    return abs(_dot(a, b)) >= math.cos(math.radians(tolerance_deg))


def _parallel_line(points, axis, eps) -> bool:
    """The curve is a straight segment (every sample within eps of its chord) whose chord is
    parallel to axis within the wall tolerance (the 1.0 deg walls are judged by)."""
    chord = [b - a for a, b in zip(points[0], points[-1])]
    length = math.sqrt(_dot(chord, chord))
    if length <= eps or not _same_direction([c / length for c in chord], axis):
        return False
    unit = [c / length for c in chord]
    for p in points:
        rel = [c - a for c, a in zip(p, points[0])]
        along = _dot(rel, unit)
        if math.dist(rel, [along * u for u in unit]) > eps:
            return False
    return True


def _curve_points(gmsh, tag: int) -> list[list[float]]:
    (low,), (high,) = gmsh.model.getParametrizationBounds(1, tag)
    params = [low + (high - low) * i / (CURVE_SAMPLES - 1) for i in range(CURVE_SAMPLES)]
    values = gmsh.model.getValue(1, tag, params)
    return [[float(values[3 * i + k]) for k in range(3)] for i in range(len(params))]


def _face_curves(gmsh, face: int) -> set[int]:
    return {abs(tag) for _dim, tag in gmsh.model.getBoundary([(2, face)], oriented=False, combined=False)}


def _normal_at(gmsh, face: int, point) -> list[float] | None:
    try:
        params = gmsh.model.getParametrization(2, face, list(point))
        return _unit(gmsh.model.getNormal(face, list(params)))
    except Exception:  # noqa: BLE001 - a degenerate point gives no normal; the caller says so
        return None


# --------------------------------------------------------------------------- one direction
def _verdict(verdict: str, reason: str | None, text: str) -> dict:
    return {"verdict": verdict, "reason": reason, "reason_text": text}


def judge_direction(gmsh, axis, ends, faces, curves_of, curve_points, planar, eps) -> dict:
    """The verdict along `axis` (helpers of this module only read the current Gmsh model)."""
    from meshing import rectangular_cross_section
    from meshing.hex_mesher import _classify_curves_by_direction
    from tools import sweep_classifier as classifier

    name = _shown_axis(axis)
    (low, low_faces), (high, high_faces) = ends
    for side, position, held in (("min", low, low_faces), ("max", high, high_faces)):
        if len(held) != 1:
            return _verdict("not_hexable", "end_of_several_faces",
                            f"the {side} end ({name} = {_clean(position):g} mm) is {len(held)} faces, "
                            f"not one")
    end_faces = (low_faces[0], high_faces[0])
    for face, (normal, position) in planar.items():
        if face not in end_faces and _same_direction(normal, axis) and low + eps < position < high - eps:
            return _verdict("not_hexable", "step_at_level",
                            f"face {face} is normal to {name} at {_clean(position):g} mm, between the "
                            f"ends (a step)")
    walls = [face for face in faces if face not in end_faces]
    cap = classifier.FaceInfo(tag=end_faces[0], gmsh_type="Plane", normal=list(axis))
    for info in classifier._classify_faces([(2, face) for face in walls]):
        ok, _text = classifier._try_axis_candidate(cap, cap, [info], WALL_TOLERANCE_DEG)
        if ok:
            continue
        angles = [classifier._angle_deg_between(n, axis) for n in info.sample_normals]
        if angles and max(angles) - min(angles) <= WALL_TOLERANCE_DEG:
            return _verdict("not_hexable", "taper",
                            f"face {info.tag} meets {name} at {90.0 - sum(angles) / len(angles):.2f} deg "
                            f"off parallel everywhere (a taper or draft)")
        return _verdict("not_hexable", "wall_not_parallel",
                        f"face {info.tag} ({info.gmsh_type}) is not parallel to {name}")
    low_curves, high_curves = curves_of[end_faces[0]], curves_of[end_faces[1]]
    touches = {face: (bool(curves_of[face] & low_curves), bool(curves_of[face] & high_curves))
               for face in walls}
    for face in walls:
        if touches[face] == (False, False):
            return _verdict("not_hexable", "imprinted_patch",
                            f"face {face} is an imprinted patch: it touches neither end")
    split = False
    for i, first in enumerate(walls):
        for second in walls[i + 1:]:
            shared = curves_of[first] & curves_of[second]
            for curve in sorted(shared):
                points = curve_points[curve]
                middle = points[len(points) // 2]
                n1, n2 = _normal_at(gmsh, first, middle), _normal_at(gmsh, second, middle)
                if n1 is None or n2 is None or not _same_direction(n1, n2):
                    continue                    # a corner between two walls
                if _parallel_line(points, axis, eps):
                    continue                    # two walls joined along d: each spans end to end
                levels = [_dot(p, axis) for p in points]
                if max(levels) - min(levels) > eps:
                    return _verdict("not_hexable", "wall_not_spanning",
                                    f"faces {first} and {second} of one wall join along curve {curve}, "
                                    f"which is neither parallel to {name} nor at a level of it: "
                                    f"neither spans end to end")
                split = True
    if any(touches[face] != (True, True) for face in walls):
        split = True
    try:
        rect_low = rectangular_cross_section.detect_rectangle(end_faces[0])
        rect_high = rectangular_cross_section.detect_rectangle(end_faces[1])
    except PipelineError as exc:
        return _verdict("swept", "end_not_rectangular", f"an end is not a rectangle: {exc}")
    if split:
        return _verdict("swept", "wall_of_several_faces",
                        f"a wall is split at a level of {name} into several faces")
    try:
        _classify_curves_by_direction(list(end_faces), rect_low.side_a_tags + rect_high.side_a_tags,
                                      rect_low.side_b_tags + rect_high.side_b_tags)
    except PipelineError as exc:
        return _verdict("swept", "length_rule", f"today's length rule refuses it: {exc}")
    return _verdict("block", None, "")


# --------------------------------------------------------------------------- the report
def read_part(step_path: Path) -> dict:
    """Solids and directions of the part, from this command's own Gmsh session (ended here)."""
    from meshing import gmsh_import
    _refuse_unless_step_text(step_path)
    try:
        gmsh = gmsh_import.import_step(step_path)
    except PipelineError:
        _end_session()
        raise
    except Exception as exc:  # noqa: BLE001 - Gmsh raises a bare Exception for a file it cannot read
        _end_session()
        raise PipelineError(f"Gmsh cannot read {step_path.name} as a STEP file: {one_line(exc)}") from exc
    try:
        volumes = gmsh.model.getEntities(3)
        if len(volumes) != 1:
            return {"solids": len(volumes), "directions": []}
        faces = [tag for _dim, tag in gmsh.model.getBoundary(volumes, oriented=False)]
        faces = sorted({abs(tag) for tag in faces})
        curves_of = {face: _face_curves(gmsh, face) for face in faces}
        curve_points = {curve: _curve_points(gmsh, curve)
                        for curve in sorted(set().union(*curves_of.values()))}
        box = gmsh.model.getBoundingBox(-1, -1)
        eps = LEVEL_REL_TOL * math.dist(box[:3], box[3:])
        planar = {}
        for face in faces:
            if gmsh.model.getType(2, face) != "Plane":
                continue
            (umin, vmin), (umax, vmax) = gmsh.model.getParametrizationBounds(2, face)
            normal = _unit(gmsh.model.getNormal(face, [(umin + umax) / 2.0, (vmin + vmax) / 2.0]))
            centre = gmsh.model.occ.getCenterOfMass(2, face)
            planar[face] = (normal, None, centre)
        axes = []
        for normal, _none, _centre in planar.values():
            axis = _canonical(normal)
            if not any(_same_direction(axis, known) for known in axes):
                axes.append(axis)
        points = [p for pts in curve_points.values() for p in pts]
        directions = []
        for axis in axes:
            levels = [_dot(p, axis) for p in points]
            low, high = min(levels), max(levels)
            positioned = {face: (normal, _dot(centre, axis))
                          for face, (normal, _none, centre) in planar.items()}
            low_faces = [f for f, (n, pos) in positioned.items() if _same_direction(n, axis) and abs(pos - low) <= eps]
            high_faces = [f for f, (n, pos) in positioned.items() if _same_direction(n, axis) and abs(pos - high) <= eps]
            if not low_faces or not high_faces:
                continue
            judged = judge_direction(gmsh, axis, ((low, low_faces), (high, high_faces)), faces,
                                     curves_of, curve_points, positioned, eps)
            directions.append({
                "axis": axis, "axis_name": _axis_name(axis),
                "ends": [{"side": "min", "normal": [-c + 0.0 for c in axis], "position": low,
                          "faces": low_faces, "face_count": len(low_faces)},
                         {"side": "max", "normal": list(axis), "position": high,
                          "faces": high_faces, "face_count": len(high_faces)}],
                **judged})
        return {"solids": 1, "directions": directions}
    finally:
        gmsh.finalize()


def _end_session() -> None:
    """End the Gmsh session an import that failed has left open."""
    import gmsh
    if gmsh.isInitialized():
        gmsh.finalize()


def _refuse_unless_step_text(step_path: Path) -> None:
    """PipelineError unless the file opens as an ISO 10303-21 exchange structure: its first token,
    after a byte-order mark, white space and /* comments */, is ISO-10303-21. Asked before Gmsh
    reads the file, because OpenCASCADE's STEP reader prints its own parse error (past Gmsh's
    General.Terminal) before Gmsh raises: a second line the refusal could not keep out."""
    with open(step_path, "rb") as handle:
        head = handle.read(STEP_HEAD_BYTES)
    text = head[3:] if head.startswith(b"\xef\xbb\xbf") else head
    while True:
        text = text.lstrip()
        if not text.startswith(b"/*") or b"*/" not in text:
            break
        text = text[text.index(b"*/") + 2:]
    if not text.startswith(STEP_MAGIC):
        raise PipelineError(f"{step_path.name} is not a STEP file: it does not begin with "
                            f"{STEP_MAGIC.decode('ascii')}; as every STEP file (ISO 10303-21) does, "
                            f"so Gmsh cannot import it.")


def todays_build(step_path: Path) -> dict:
    """tools/sweep_classifier.classify_sweepability, unchanged, on the same file."""
    from tools.sweep_classifier import classify_sweepability
    try:
        verdict = classify_sweepability(str(step_path))
    except PipelineError as exc:
        return {"status": "refuses", "axis": None, "axis_name": None, "cap_faces": None, "reason": str(exc)}
    if verdict.status != "SWEEPABLE":
        return {"status": "refuses", "axis": None, "axis_name": None, "cap_faces": None,
                "reason": verdict.reason}
    axis = _canonical(_unit(verdict.axis))
    return {"status": "builds", "axis": axis, "axis_name": _axis_name(axis),
            "cap_faces": [int(tag) for tag in verdict.cap_faces], "reason": verdict.reason}


def make_report(step_path: Path) -> dict:
    part = read_part(step_path)
    today = todays_build(step_path)
    directions, solids = part["directions"], part["solids"]
    if solids != 1:
        verdict = _verdict("not_hexable", "several_solids", f"the file holds {solids} solids, not one")
        tet = {"available": False, "line": f"A tet mesh is refused too: the file holds {solids} solids."}
    else:
        tet = {"available": True, "line": TET_AVAILABLE}
        taken = None
        if today["axis"] is not None:
            taken = next((d for d in directions if _same_direction(d["axis"], today["axis"])), None)
        if taken is not None and taken["verdict"] == "block":
            verdict = _verdict("block", None, "")
        elif any(d["verdict"] in ("block", "swept") for d in directions):
            if taken is None:
                text = (f"today's `fea mesh --hex` refuses: {today['reason']}" if today["axis"] is None
                        else f"today's `fea mesh --hex` takes {_shown_axis(today['axis'])}, which is no "
                             f"direction of this report")
                verdict = _verdict("swept", "not_todays_direction", text)
            else:
                verdict = _verdict("swept", taken["reason"],
                                   f"along {_shown_axis(taken['axis'])}, the direction today's `fea mesh "
                                   f"--hex` takes, the part is {taken['verdict'].replace('_', ' ')}: "
                                   f"{taken['reason_text']}")
        elif directions:
            verdict = _verdict("not_hexable", directions[0]["reason"],
                               "no direction is a sweep: " + "; ".join(
                                   f"{_shown_axis(d['axis'])}: {d['reason_text']}" for d in directions))
        else:
            verdict = _verdict("not_hexable", "no_direction",
                               "no axis has a planar face at both extreme planes of the part")
    return {"step_file": str(step_path), "solids": solids, "directions": directions, "today": today,
            "part": verdict, "tet": tet}


def report_of(target: str) -> tuple[dict, str | None]:
    """(report, project name or None) for the word. Any failure while the real geometry is read
    becomes ONE PipelineError line (both doors refuse it with exit 1, never a traceback)."""
    step_path, project = resolve_step(target)
    try:
        return make_report(step_path), project
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001 - real geometry may fail anywhere in Gmsh or OCC
        _end_session()
        raise PipelineError(f"the report on {step_path.name} could not be made: "
                            f"{type(exc).__name__}: {one_line(exc)}") from exc


def report_lines(report: dict, project: str | None = None) -> list[str]:
    """The human report: one line per direction, today's build, the part, the tet line."""
    lines = []
    for d in report["directions"]:
        ends = " and ".join(
            f"{'-' if e['side'] == 'min' else '+'}{_shown_axis(d['axis'])}@{_clean(e['position']):g} mm "
            f"({'face' if e['face_count'] == 1 else 'faces'} {', '.join(str(f) for f in e['faces'])})"
            for e in d["ends"])
        word = d["verdict"].replace("_", " ")
        tail = f" ({d['reason']}: {d['reason_text']})" if d["reason"] else ""
        lines.append(f"  {_shown_axis(d['axis'])}: ends {ends}: {word}{tail}")
    today = report["today"]
    if today["status"] == "builds":
        lines.append(f"  Today's `fea mesh --hex` builds along {_shown_axis(today['axis'])} "
                     f"(faces {today['cap_faces'][0]} and {today['cap_faces'][1]}).")
    else:
        lines.append(f"  Today's `fea mesh --hex` refuses: {today['reason']}")
    part = report["part"]
    named = f"{project} ({Path(report['step_file']).name})" if project else Path(report["step_file"]).name
    tail = f" ({part['reason']}: {part['reason_text']})" if part["reason"] else ""
    lines.append(f"Part {named}: {part['verdict'].replace('_', ' ')}{tail}")
    lines.append(report["tet"]["line"])
    return lines


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report, project = report_of(args.target)
    print("\n".join(report_lines(report, project)))
    return 0


def main(argv: list[str] | None = None) -> int:
    """The human door: exit 0 with the report, or exit 1 with ONE stderr line for any refusal or
    failure (argparse's usage exit 2 and Ctrl-C pass through)."""
    try:
        return run(argv)
    except PipelineError as exc:
        print(f"fea hex-check: {one_line(exc)}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - never a traceback from the human door
        _end_session()
        print(f"fea hex-check: the report could not be made: {type(exc).__name__}: {one_line(exc)}",
              file=sys.stderr)
        return 1


def json_body(argv: list[str]) -> dict:
    """The body of one JSON request (argv without the word --json); stdout was moved away."""
    from core import hex_check_json, json_stdout

    build = hex_check_json.build_body
    args, said = json_stdout.parse(build_parser(), argv)
    if args is None:
        return build(hex_check_json.USAGE_ERROR, 2, said)
    try:
        report, project = report_of(args.target)
    except PipelineError as exc:
        print(f"fea hex-check: {one_line(exc)}", file=sys.stderr)
        return build(hex_check_json.ERROR, 1, one_line(exc))
    print("\n".join(report_lines(report, project)), file=sys.stderr)
    return build(hex_check_json.OK, 0, "", project=project, report=report)


def json_process(argv: list[str]) -> int:
    from core import hex_check_json, json_stdout

    return json_stdout.run_process(
        lambda: json_body(json_stdout.without_flag(argv)),
        lambda message: hex_check_json.build_body(hex_check_json.ERROR, 1, message),
        hex_check_json.dumps)


if __name__ == "__main__":
    from core import json_stdout as _json_stdout

    if _json_stdout.requested(sys.argv[1:]):
        sys.exit(json_process(sys.argv[1:]))
    sys.exit(main())
