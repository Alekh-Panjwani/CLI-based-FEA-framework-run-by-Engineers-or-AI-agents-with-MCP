"""
Reader of a modal (frequency step) result: the mode table of the .dat file and every mode shape of
the .frd file, paired by mode number.

Three functions:
  read_dat_modes(dat_path)              the .dat tables of a *FREQUENCY step (ModalTable)
  read_frd_modes(frd_path)              one displacement field per mode (list of ModeShape)
  read_modal_result(dat_path, frd_path) both, checked against each other (ModalResult)

The formats read are the ones written down for leaf G5.1.2.c from a reading of the CalculiX source;
that CalculiX 2.23 writes exactly these is NOT claimed here (leaf G5.1.2.h measures it).

Reading rules of the .dat file:
  D1 A block starts at a line whose text without spaces is EIGENVALUEOUTPUT, PARTICIPATIONFACTORS,
     EFFECTIVEMODALMASS, TOTALEFFECTIVEMASS or FRACTIONOFTOTALS. The first four are required, exactly
     once; FRACTION OF TOTALS at most once (absent gives None, no error).
  D2 Lines after the title up to the first line whose first token is a number are headers (their text
     is not relied on). From there every non-blank line up to the next blank line, title or end of
     file is a row and must parse: eigenvalue row = integer + 4 finite numbers; participation and
     effective-mass rows = integer + 6; the effective-mass block ends with `TOTAL` + 6; TOTAL
     EFFECTIVE MASS and FRACTION OF TOTALS = exactly one row of 6. Tokens are split on blanks; NaN,
     Inf and `*` fields are unreadable. A non-blank line outside every block whose first token is a
     number is refused. A .dat whose text is not empty and does not end with a line end is refused as
     cut, before any block is read (a number cut inside the last row would still parse, e.g.
     `0.1000000E+01` cut to `0.1000000`).
  D3 Mode numbers rise by exactly 1, no gap, no repeat; the first is kept as printed (never
     renumbered); the participation and effective-mass blocks list exactly the modes of the
     eigenvalue table, in the same order.

Reading rules of the .frd file (columns are 1-based, both ends included):
  F1 Fixed columns, never split on blanks: 100C VALUE cols 13-24, NUMNOD 25-36, ICTYPE 57-58,
     FORMAT 74-75; -4 name cols 6-13; -1 long: id cols 4-13, values cols 14-25, 26-37, 38-49 (short:
     id 4-8, values from col 9). FORMAT 2/3 (binary) is refused.
  F2 A mode = a DISP block with ICTYPE 2; its mode number = the 1PMODE line between the previous
     block end (-3) and its 100C line; its frequency = VALUE. Pairing with the .dat by 1PMODE only,
     never by position, set name or step number.
  F3 Rows of a mode = exactly NUMNOD `-1` lines, unique ids, 3 values each; every mode carries the
     same id set (never zero-filled).
  F4 Mode set of the .frd = mode set of the .dat; each VALUE equals the .dat cycles/time of its mode
     within relative FREQUENCY_REL_TOL (zero equals only zero).
  F5 A DISP block with ICTYPE other than 2 is refused; other block names are passed over. The file
     ends with a ` 9999` line.

Every failure is a ModalResultError (a PipelineError) whose message names the file, the block and the
mode or line. Nothing is guessed: a table is never returned shorter than the file claims.

Units are those of the model (the pipeline: t, mm, s). Frequencies in cycles/time are Hz when time is
in seconds. The amplitude of a mode shape has no physical size: it is given as written.

This module is not wired into `fea run` (leaf G5.1.2.e does that), and the static reader
postprocessing/frd_parser.parse_frd is not changed by it.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core.logging_setup import PipelineError

# F4: the .frd VALUE (E12.5, 6 significant digits, worst rounding 5e-6 relative) against the .dat
# cycles/time (e14.7, worst rounding 5e-8 relative). 1e-4 is kept as 20 times that rounding, chosen
# before any code (plan G5.1.2.c, amendment A3). Nothing fitted.
FREQUENCY_REL_TOL = 1e-4

EIGEN = "EIGENVALUE OUTPUT"
PARTICIPATION = "PARTICIPATION FACTORS"
EFFECTIVE_MASS = "EFFECTIVE MODAL MASS"
TOTAL_MASS = "TOTAL EFFECTIVE MASS"
FRACTION = "FRACTION OF TOTALS"

# title text without spaces -> block name as printed in messages
_DAT_TITLES = {name.replace(" ", ""): name for name in (EIGEN, PARTICIPATION, EFFECTIVE_MASS, TOTAL_MASS, FRACTION)}
_REQUIRED_DAT_BLOCKS = (EIGEN, PARTICIPATION, EFFECTIVE_MASS, TOTAL_MASS)

_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_INTEGER = re.compile(r"^[+-]?\d+$")

FREQUENCY_ICTYPE = 2  # analysis code of a frequency (eigenmode) result on the 100C line


class ModalResultError(PipelineError):
    """A modal result file that cannot be read as written, or two files that do not match."""


@dataclass
class ModalTable:
    """The tables of the .dat file, one entry per mode in the order of the file.

    modes                 mode numbers as printed
    eigenvalue            (n,) eigenvalue, (rad/time)^2
    omega                 (n,) real part of the frequency, rad/time
    frequency             (n,) real part of the frequency, cycles/time (Hz with time in s)
    imaginary             (n,) imaginary part of the frequency, rad/time
    participation         (n, 6) participation factors X, Y, Z, RX, RY, RZ
    effective_mass        (n, 6) effective modal masses X, Y, Z, RX, RY, RZ
    effective_mass_total  (6,) the TOTAL row of the effective modal mass block
    total_mass            (6,) the TOTAL EFFECTIVE MASS block
    fraction              (6,) the FRACTION OF TOTALS block, or None when the file has none
    """
    modes: list
    eigenvalue: np.ndarray
    omega: np.ndarray
    frequency: np.ndarray
    imaginary: np.ndarray
    participation: np.ndarray
    effective_mass: np.ndarray
    effective_mass_total: np.ndarray
    total_mass: np.ndarray
    fraction: Optional[np.ndarray]


@dataclass
class ModeShape:
    """One mode of the .frd file: its mode number, the VALUE of its 100C line (cycles/time), the node
    ids in file order, the (n, 3) displacement as written, and the line of its 100C record."""
    mode: int
    frequency: float
    node_ids: np.ndarray
    displacement: np.ndarray
    line: int


@dataclass
class ModalResult:
    """The .dat table and the .frd mode shapes of one modal run, paired by mode number.

    shapes follow the order of table.modes. The frequency of a mode is the .dat cycles/time value
    (table.frequency, 7 digits), as FreeCAD takes it; the .frd VALUE agrees with it within
    FREQUENCY_REL_TOL."""
    table: ModalTable
    shapes: list

    @property
    def modes(self) -> list:
        return list(self.table.modes)

    @property
    def frequency(self) -> np.ndarray:
        return self.table.frequency


# ----------------------------------------------------------------------------- shared helpers
def _read_text(path: Path, kind: str) -> str:
    # WINDOWS-UNTESTED [W-085]: a CRLF-ended solver file reads the same after splitlines() (fixed
    # columns are counted after the line end is removed) | RISK: LOW | VERIFY: a .dat and .frd of a
    # Windows ccx modal run read with the same modes, frequencies and node rows as on macOS
    path = Path(path)
    if not path.is_file():
        raise ModalResultError(f"{path}: the {kind} file of the modal result does not exist")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ModalResultError(f"{path}: the {kind} file cannot be read as text ({exc})") from None


def _read_lines(path: Path, kind: str) -> list:
    return _read_text(path, kind).splitlines()


def _is_number(token: str) -> bool:
    return bool(_NUMBER.match(token))


def _finite(token: str) -> Optional[float]:
    if not _NUMBER.match(token):
        return None
    value = float(token)
    return value if math.isfinite(value) else None


def _modes_text(modes) -> str:
    return ", ".join(str(m) for m in modes)


# ----------------------------------------------------------------------------- .dat
@dataclass
class _DatRow:
    line: int
    label: object      # int mode number, "TOTAL", or None for a row of numbers only
    values: list


@dataclass
class _DatBlock:
    name: str
    line: int          # line of the title
    rows: list


def _dat_title(line: str) -> Optional[str]:
    return _DAT_TITLES.get("".join(line.split()))


def _parse_dat_row(path: Path, block: _DatBlock, number: int, text: str) -> _DatRow:
    tokens = text.split()
    where = f"{path}: {block.name} block, line {number}"

    def values(parts):
        out = []
        for position, token in enumerate(parts, start=1):
            value = _finite(token)
            if value is None:
                raise ModalResultError(f"{where}: field {position} {token!r} is not a finite number")
            out.append(value)
        return out

    if block.name == EIGEN:
        if len(tokens) != 5 or not _INTEGER.match(tokens[0]):
            raise ModalResultError(f"{where}: an eigenvalue row is a mode number and 4 numbers, "
                                   f"found {len(tokens)} fields: {text.strip()!r}")
        return _DatRow(number, int(tokens[0]), values(tokens[1:]))
    if block.name in (PARTICIPATION, EFFECTIVE_MASS):
        if block.name == EFFECTIVE_MASS and tokens and tokens[0] == "TOTAL":
            if len(tokens) != 7:
                raise ModalResultError(f"{where}: the TOTAL row is TOTAL and 6 numbers, found "
                                       f"{len(tokens)} fields: {text.strip()!r}")
            return _DatRow(number, "TOTAL", values(tokens[1:]))
        if len(tokens) != 7 or not _INTEGER.match(tokens[0]):
            raise ModalResultError(f"{where}: a row is a mode number and 6 numbers, found "
                                   f"{len(tokens)} fields: {text.strip()!r}")
        return _DatRow(number, int(tokens[0]), values(tokens[1:]))
    # TOTAL EFFECTIVE MASS, FRACTION OF TOTALS: one row of 6 numbers
    if len(tokens) != 6:
        raise ModalResultError(f"{where}: the row is 6 numbers, found {len(tokens)} fields: {text.strip()!r}")
    return _DatRow(number, None, values(tokens))


def _dat_blocks(path: Path, lines: list) -> dict:
    """Split the .dat text into its blocks (D1, D2); every row parsed, none dropped."""
    blocks: dict = {}
    current: Optional[_DatBlock] = None
    in_rows = False      # past the headers of the current block
    for number, text in enumerate(lines, start=1):
        title = _dat_title(text)
        if title is not None:
            if title in blocks:
                raise ModalResultError(f"{path}: the {title} block stands twice (lines "
                                       f"{blocks[title].line} and {number})")
            current = _DatBlock(title, number, [])
            blocks[title] = current
            in_rows = False
            continue
        tokens = text.split()
        if not tokens:
            if current is not None and in_rows:
                current, in_rows = None, False     # a blank line closes the rows of a block
            continue
        if current is None:
            if _is_number(tokens[0]):
                raise ModalResultError(f"{path}, line {number}: a row of numbers outside every block "
                                       f"of the modal tables: {text.strip()!r}")
            continue
        if not in_rows:
            if not _is_number(tokens[0]):
                continue                           # a header line
            in_rows = True
        current.rows.append(_parse_dat_row(path, current, number, text))
    return blocks


def _check_rising(path: Path, block: _DatBlock, rows: list) -> None:
    """D3 on the eigenvalue table: rise by exactly 1 from the first number as printed."""
    for previous, row in zip(rows, rows[1:]):
        if row.label == previous.label:
            raise ModalResultError(f"{path}: {block.name} block, line {row.line}: mode {row.label} "
                                   f"stands twice (lines {previous.line} and {row.line})")
        if row.label != previous.label + 1:
            raise ModalResultError(f"{path}: {block.name} block, line {row.line}: mode {row.label} "
                                   f"follows mode {previous.label} (mode numbers rise by exactly 1)")


def _check_same_modes(path: Path, block: _DatBlock, rows: list, modes: list) -> None:
    """D3: a participation or mass block lists exactly the modes of the eigenvalue table, in order."""
    got = [row.label for row in rows]
    if got == modes:
        return
    missing = [m for m in modes if m not in got]
    if missing:
        raise ModalResultError(f"{path}: {block.name} block (title line {block.line}): mode "
                               f"{_modes_text(missing)} of the {EIGEN} table has no row")
    for row in rows:
        if row.label not in modes:
            raise ModalResultError(f"{path}: {block.name} block, line {row.line}: mode {row.label} "
                                   f"is not in the {EIGEN} table")
    raise ModalResultError(f"{path}: {block.name} block (title line {block.line}): modes "
                           f"[{_modes_text(got)}] are not the modes [{_modes_text(modes)}] of the "
                           f"{EIGEN} table in the same order")


def read_dat_modes(dat_path) -> ModalTable:
    """Read the mode table of a frequency step from a CalculiX .dat file (rules D1 to D3 above).

    Returns a ModalTable; raises ModalResultError for a missing, doubled or cut block, a row that
    cannot be read, a gap or repeat of mode numbers, a mode missing from or added to a block, and
    for a file with no mode."""
    path = Path(dat_path)
    text = _read_text(path, ".dat")
    if text and not text.endswith(("\n", "\r")):
        raise ModalResultError(f"{path}: cut .dat: its last line has no line end")
    blocks = _dat_blocks(path, text.splitlines())

    eigen = blocks.get(EIGEN)
    if eigen is None:
        raise ModalResultError(f"{path}: no mode: the file has no {EIGEN} block")
    if not eigen.rows:
        raise ModalResultError(f"{path}: no mode: the {EIGEN} block (line {eigen.line}) has no row")
    for name in _REQUIRED_DAT_BLOCKS:
        if name not in blocks:
            raise ModalResultError(f"{path}: the {name} block is missing")

    _check_rising(path, eigen, eigen.rows)
    modes = [row.label for row in eigen.rows]

    participation = blocks[PARTICIPATION]
    _check_same_modes(path, participation, participation.rows, modes)

    mass = blocks[EFFECTIVE_MASS]
    totals = [row for row in mass.rows if row.label == "TOTAL"]
    if not totals:
        raise ModalResultError(f"{path}: {EFFECTIVE_MASS} block (title line {mass.line}): the TOTAL row is missing")
    if len(totals) > 1 or mass.rows[-1].label != "TOTAL":
        extra = totals[1] if len(totals) > 1 else mass.rows[mass.rows.index(totals[0]) + 1]
        raise ModalResultError(f"{path}: {EFFECTIVE_MASS} block, line {extra.line}: a row after the "
                               f"TOTAL row (the TOTAL row ends the block)")
    _check_same_modes(path, mass, mass.rows[:-1], modes)

    single = {}
    for name in (TOTAL_MASS, FRACTION):
        block = blocks.get(name)
        if block is None:
            single[name] = None
            continue
        if len(block.rows) != 1:
            where = f"line {block.rows[1].line}" if block.rows else f"title line {block.line}"
            raise ModalResultError(f"{path}: {name} block, {where}: the block holds exactly one row, "
                                   f"found {len(block.rows)}")
        single[name] = np.array(block.rows[0].values, dtype=float)

    eigen_values = np.array([row.values for row in eigen.rows], dtype=float)
    return ModalTable(
        modes=modes,
        eigenvalue=eigen_values[:, 0],
        omega=eigen_values[:, 1],
        frequency=eigen_values[:, 2],
        imaginary=eigen_values[:, 3],
        participation=np.array([row.values for row in participation.rows], dtype=float),
        effective_mass=np.array([row.values for row in mass.rows[:-1]], dtype=float),
        effective_mass_total=np.array(mass.rows[-1].values, dtype=float),
        total_mass=single[TOTAL_MASS],
        fraction=single[FRACTION],
    )


# ----------------------------------------------------------------------------- .frd
def _col(text: str, first: int, last: int) -> str:
    """Columns first..last (1-based, both included) of a fixed-column line."""
    return text[first - 1:last]


def _key(text: str) -> str:
    """The record key of an .frd line: ' -1', ' -3', '    1P', '  100C', ' 9999' ..."""
    return text[:6] if text[:5].strip().isdigit() else text[:3]


def _frd_int(path: Path, number: int, field: str, text: str, what: str) -> int:
    token = text.strip()
    if not _INTEGER.match(token):
        raise ModalResultError(f"{path}, line {number}: {what}: {field} {token!r} is not an integer")
    return int(token)


class _FrdLines:
    def __init__(self, path: Path, lines: list):
        self.path, self.lines, self.index = path, lines, 0

    def next(self, what: str):
        if self.index >= len(self.lines):
            raise ModalResultError(f"{self.path}: truncated .frd: the file ends inside {what} "
                                   f"(no -3 end and no 9999 end line)")
        self.index += 1
        return self.index, self.lines[self.index - 1]

    def skip_to_end(self, what: str) -> None:
        while True:
            _, text = self.next(what)
            if text[:3] == " -3":
                return


def _read_disp_rows(path: Path, reader: _FrdLines, mode: int, numnod: int, fmt: int, where: str):
    if fmt == 1:
        id_cols, value_cols, rest = (4, 13), ((14, 25), (26, 37), (38, 49)), 50
    else:
        id_cols, value_cols, rest = (4, 8), ((9, 20), (21, 32), (33, 44)), 45
    ids, rows, seen = [], [], {}
    while True:
        number, text = reader.next(f"the {where} (mode {mode})")
        key = text[:3]
        if key == " -5":
            continue
        if key == " -3":
            break
        if key != " -1":
            raise ModalResultError(f"{path}: {where}, mode {mode}, line {number}: a line that is no "
                                   f"-1 row and no -3 end: {text.rstrip()!r}")
        padded = text.ljust(rest - 1)
        node = _frd_int(path, number, "node id", _col(padded, *id_cols), f"{where}, mode {mode}")
        values = []
        for first, last in value_cols:
            value = _finite(_col(padded, first, last).strip())
            if value is None:
                raise ModalResultError(f"{path}: {where}, mode {mode}, line {number}: columns "
                                       f"{first}-{last} {_col(padded, first, last)!r} are not a number "
                                       f"(a row holds a node id and 3 values)")
            values.append(value)
        if padded[rest - 1:].strip():
            raise ModalResultError(f"{path}: {where}, mode {mode}, line {number}: text after the 3 "
                                   f"values of the row: {padded[rest - 1:].strip()!r}")
        if node in seen:
            raise ModalResultError(f"{path}: {where}, mode {mode}, line {number}: node {node} stands "
                                   f"twice (lines {seen[node]} and {number})")
        seen[node] = number
        ids.append(node)
        rows.append(values)
    if len(ids) != numnod:
        raise ModalResultError(f"{path}: {where}, mode {mode}: {len(ids)} rows for NUMNOD {numnod} "
                               f"(a missing node is never filled in)")
    return np.array(ids, dtype=np.int64), np.array(rows, dtype=float).reshape(len(ids), 3)


def read_frd_modes(frd_path) -> list:
    """Read every mode shape of a CalculiX .frd file (rules F1 to F3 and F5 above).

    Returns one ModeShape per DISP block with analysis code 2, in file order, each with the mode
    number of its own 1PMODE line; never `the last set`. Raises ModalResultError for a binary
    file, a DISP block of another analysis type, a block without or with two mode numbers, a mode
    that stands twice, a row that cannot be read, a row count other than NUMNOD, modes with
    different node sets, a cut file and a file with no mode."""
    path = Path(frd_path)
    reader = _FrdLines(path, _read_lines(path, ".frd"))
    shapes: list = []
    by_mode: dict = {}
    pending_mode = None          # (mode, line) of the 1PMODE line since the last block end
    ended = False
    while reader.index < len(reader.lines):
        number, text = reader.next("the file")
        key = _key(text)
        if key.strip() == "9999":
            ended = True
            break
        if key in ("    2C", "    3C"):
            reader.skip_to_end("the node block" if key == "    2C" else "the element block")
            pending_mode = None
            continue
        if key == "    1P":
            if text[6:10] == "MODE":
                mode = _frd_int(path, number, "mode number", text[10:], "1PMODE line")
                if pending_mode is not None:
                    raise ModalResultError(f"{path}, line {number}: a second 1PMODE line before the "
                                           f"next block (the first at line {pending_mode[1]})")
                pending_mode = (mode, number)
            continue
        if key[:5] == "    1":
            continue                                # 1C, 1U and other heading lines
        if key == "  100C":
            cline = number
            padded = text.ljust(80)
            fmt = _frd_int(path, cline, "FORMAT (columns 74-75)", _col(padded, 74, 75), "100C line")
            if fmt in (2, 3):
                raise ModalResultError(f"{path}: the result block at line {cline} is binary (FORMAT "
                                       f"{fmt}): a binary .frd is refused, only text is read")
            if fmt not in (0, 1):
                raise ModalResultError(f"{path}: the result block at line {cline}: FORMAT {fmt} is "
                                       f"not 0 (short) or 1 (long)")
            dline, dtext = reader.next(f"the result block at line {cline}")
            if dtext[:3] != " -4":
                raise ModalResultError(f"{path}: the result block at line {cline}: line {dline} is "
                                       f"not its -4 name line: {dtext.rstrip()!r}")
            name = _col(dtext.ljust(13), 6, 13).strip()
            if name != "DISP":
                reader.skip_to_end(f"the {name} block at line {dline}")
                pending_mode = None
                continue
            where = f"DISP block at line {dline} (100C line {cline})"
            ictype = _frd_int(path, cline, "ICTYPE (columns 57-58)", _col(padded, 57, 58), where)
            if ictype != FREQUENCY_ICTYPE:
                raise ModalResultError(f"{path}: {where}: analysis code {ictype}, not a frequency "
                                       f"result (code {FREQUENCY_ICTYPE})")
            if pending_mode is None:
                raise ModalResultError(f"{path}: {where} has no mode number (no 1PMODE line since the "
                                       f"previous block end)")
            mode = pending_mode[0]
            if mode in by_mode:
                raise ModalResultError(f"{path}: {where}: mode {mode} twice (its first block at "
                                       f"line {by_mode[mode].line})")
            value = _finite(_col(padded, 13, 24).strip())
            if value is None:
                raise ModalResultError(f"{path}: {where}, mode {mode}: VALUE (columns 13-24) "
                                       f"{_col(padded, 13, 24)!r} is not a number")
            numnod = _frd_int(path, cline, "NUMNOD (columns 25-36)", _col(padded, 25, 36), where)
            node_ids, displacement = _read_disp_rows(path, reader, mode, numnod, fmt, where)
            shape = ModeShape(mode, value, node_ids, displacement, cline)
            shapes.append(shape)
            by_mode[mode] = shape
            pending_mode = None
            continue
        if key == " -3":
            pending_mode = None
            continue
        if not text.strip():
            continue
        raise ModalResultError(f"{path}, line {number}: a line outside every block that is no "
                               f"heading, no 1P line and no 100C line: {text.rstrip()!r}")
    if not ended:
        raise ModalResultError(f"{path}: truncated .frd: no 9999 end line")
    if not shapes:
        raise ModalResultError(f"{path}: no mode: the file has no DISP block with analysis code "
                               f"{FREQUENCY_ICTYPE}")
    first = shapes[0]
    first_ids = set(first.node_ids.tolist())
    for shape in shapes[1:]:
        ids = set(shape.node_ids.tolist())
        if ids != first_ids:
            only_here = sorted(ids - first_ids)[:5]
            only_first = sorted(first_ids - ids)[:5]
            raise ModalResultError(f"{path}: DISP block at 100C line {shape.line}, mode {shape.mode}: "
                                   f"its node ids differ from those of mode {first.mode} (only here: "
                                   f"{only_here}; only in mode {first.mode}: {only_first})")
    return shapes


# ----------------------------------------------------------------------------- both
def _same_frequency(a: float, b: float) -> bool:
    if a == 0.0 or b == 0.0:
        return a == b
    return abs(a - b) <= FREQUENCY_REL_TOL * max(abs(a), abs(b))


def read_modal_result(dat_path, frd_path) -> ModalResult:
    """Read the .dat mode table and the .frd mode shapes of one modal run and pair them by mode
    number (rule F4): the mode sets must be equal and each .frd VALUE must equal the .dat
    cycles/time of its mode within FREQUENCY_REL_TOL. The paths are given by the caller (the run's
    files come from core/run_layout.py: dat_file, frd_file)."""
    dat_path, frd_path = Path(dat_path), Path(frd_path)
    table = read_dat_modes(dat_path)
    shapes = read_frd_modes(frd_path)
    by_mode = {shape.mode: shape for shape in shapes}
    for mode in table.modes:
        if mode not in by_mode:
            raise ModalResultError(f"{dat_path}: mode {mode} of the {EIGEN} table has no mode shape "
                                   f"(no DISP block) in {frd_path}")
    for shape in shapes:
        if shape.mode not in table.modes:
            raise ModalResultError(f"{frd_path}: DISP block at 100C line {shape.line}: the mode shape "
                                   f"of mode {shape.mode} has no row in the {EIGEN} table of {dat_path}")
    ordered = []
    for position, mode in enumerate(table.modes):
        shape = by_mode[mode]
        dat_frequency = float(table.frequency[position])
        if not _same_frequency(float(shape.frequency), dat_frequency):
            raise ModalResultError(f"{frd_path}: DISP block at 100C line {shape.line}, mode {mode}: "
                                   f"frequency {float(shape.frequency)} differs from {dat_frequency} "
                                   f"(cycles/time) of the {EIGEN} table of {dat_path} by more than "
                                   f"relative {FREQUENCY_REL_TOL}")
        ordered.append(shape)
    return ModalResult(table=table, shapes=ordered)
