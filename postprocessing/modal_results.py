"""
Reader of a modal (frequency step) result and of a linear buckling (*BUCKLE step) result: the .dat
table and every displacement field of the .frd file, checked against each other.

Six functions:
  read_dat_modes(dat_path)                  the .dat tables of a *FREQUENCY step (ModalTable)
  read_frd_modes(frd_path)                  one displacement field per mode (list of ModeShape)
  read_modal_result(dat_path, frd_path)     both, checked against each other (ModalResult)
  read_dat_buckling(dat_path)               the buckling factor table of a *BUCKLE step (BucklingTable)
  read_frd_buckling(frd_path)               the static field apart, one field per factor (BucklingFields)
  read_buckling_result(dat_path, frd_path)  both, checked against each other (BucklingResult)

ONE .frd parser serves both kinds (_walk_frd): the walk over the blocks of the file (fixed columns,
FORMAT, the -4 name line, exactly NUMNOD rows, the ` 9999` end) is shared; only the block selector
differs. A modal result takes DISP blocks of analysis code 2, numbered by their 1PMODE line; a
buckling result takes DISP blocks of analysis code 4 and tells the static block from the factor
blocks by the block's own VALUE. The .dat side shares the title table, the block splitter, the
rising-number check and the cut-file check.

The formats read are the ones written down for leaves G5.1.2.c (modal) and G5.2.2.d (buckling) from
a reading of the CalculiX source; that CalculiX 2.23 writes exactly these is NOT claimed here (leaves
G5.1.2.h, G5.2.2.b and G5.2.2.k measure it).

Reading rules of the modal .dat file:
  D1 A block starts at a line whose text without spaces is EIGENVALUEOUTPUT, PARTICIPATIONFACTORS,
     EFFECTIVEMODALMASS, TOTALEFFECTIVEMASS or FRACTIONOFTOTALS. The first four are required, exactly
     once; FRACTION OF TOTALS at most once (absent gives None, no error). A BUCKLING FACTOR OUTPUT
     block is refused as a buckling result.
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

Reading rules of the modal .frd file (columns are 1-based, both ends included):
  F1 Fixed columns, never split on blanks: 100C VALUE cols 13-24, NUMNOD 25-36, ICTYPE 57-58,
     FORMAT 74-75; -4 name cols 6-13; -1 long: id cols 4-13, values cols 14-25, 26-37, 38-49 (short:
     id 4-8, values from col 9). FORMAT 2/3 (binary) is refused. A -1 row shorter than its last value
     column (long 49, short 44) is refused, never padded with blanks and read (G5.9.1.a).
  F2 A mode = a DISP block with ICTYPE 2; its mode number = the 1PMODE line between the previous
     block end (-3) and its 100C line; its frequency = VALUE. Pairing with the .dat by 1PMODE only,
     never by position, set name or step number.
  F3 Rows of a mode = exactly NUMNOD `-1` lines, unique ids, 3 values each; every mode carries the
     same id set (never zero-filled).
  F4 Mode set of the .frd = mode set of the .dat; each VALUE equals the .dat cycles/time of its mode
     within relative FREQUENCY_REL_TOL (zero equals only zero).
  F5 A DISP block with ICTYPE other than 2 is refused (ICTYPE 4 as a buckling result); other block
     names are passed over. The file ends with a ` 9999` line.

Every failure of the modal readers is a ModalResultError (a PipelineError) whose message names the
file, the block and the mode or line. Nothing is guessed: a table is never returned shorter than the
file claims.

Reading rules of a buckling result (leaf G5.2.2.d; B1 to B3 and F1 to F4 as its annex writes them,
not the modal F1 to F5 above):
  .dat B1 The factor block starts at a line whose text without spaces is BUCKLINGFACTOROUTPUT;
     exactly one such block. Header lines up to the first line whose first token is an integer are
     not relied on. B2 Each following non-blank line up to a blank line, another title or the end is a
     row: integer + exactly one finite number (sign kept); `*`, NaN, Inf or a missing field =
     unreadable. B3 Numbers start at 1 and rise by exactly 1; rows kept in FILE order, never sorted,
     equal factors never merged. Also, as for the modal .dat: the cut-file check (no final line end),
     a number row outside every block refused, and a frequency block (EIGENVALUE OUTPUT and the
     other modal titles) refused as a frequency result.
  .frd F1 The walk of the modal reader (fixed columns, FORMAT 1 long, ` 9999` end, NUMNOD rows per
     block, one id set for all blocks, the static block included). F2 A buckling result = every
     DISP block has ICTYPE 4. The static field = the one ICTYPE-4 DISP block whose VALUE is exactly
     0; exactly one is required, wherever it stands. Mode fields = the other ICTYPE-4 DISP blocks, in
     file order; never found by a 1PMODE/1PGM/1PGK line (such lines are passed over), NUMSTP, setname
     counter, 10A1 text, `first` or `last` set. F3 Mode field j pairs with .dat row j; its VALUE must
     equal that factor within relative FACTOR_REL_TOL (zero only equals zero); the field's factor and
     number are those of the .dat row. F4 Count of mode fields = count of .dat rows.
  Two VALUE-0 blocks are refused naming both lines; when the .dat holds a factor printed 0, the
  refusal says that a factor 0 cannot be told from the static answer. Nothing is chosen.

Every failure of the buckling readers is a BucklingResultError (a PipelineError, not a
ModalResultError) whose message names the file and the factor, block or line.

PROVISIONAL (format details of a buckling result that no real CalculiX 2.23 file has shown; leaf
G5.2.2.b's MEASURE.md checks them): the .dat header text and its blank lines; the analysis code of
the STATIC block (4, inferred: same step); the step number (NUMSTP) and the text fields of the .frd
blocks; the print rule of the factor on the 100C line; that the .frd factor blocks follow the .dat
order (the pairing is by order, checked by value); and, read in the development source and not in
2.23: the static block's VALUE exactly 0, the .dat title text, the row shape i7,2x,e14.7 and the
absence of 1PMODE lines.

Units are those of the model (the pipeline: t, mm, s). Frequencies in cycles/time are Hz when time is
in seconds. The static field of a buckling result is the displacement under the applied load, in mm.
The amplitude of a mode shape or a buckled shape has no physical size: it is given as written.

The modal readers are wired into `fea run` (leaf G5.1.2.e); the buckling readers are not (leaf
G5.2.2.f does that). The static reader postprocessing/frd_parser.parse_frd is not changed by this
module.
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

# Buckling F3: the .frd VALUE (worst rounding of E12.5, 5e-6 relative) against the .dat factor (e14.7,
# 5e-7 relative): relative 1e-4 is a margin of about 18 times, the same bound as the modal F4, fixed in
# the annex of leaf G5.2.2.d before any code. Nothing fitted.
FACTOR_REL_TOL = 1e-4

EIGEN = "EIGENVALUE OUTPUT"
PARTICIPATION = "PARTICIPATION FACTORS"
EFFECTIVE_MASS = "EFFECTIVE MODAL MASS"
TOTAL_MASS = "TOTAL EFFECTIVE MASS"
FRACTION = "FRACTION OF TOTALS"
BUCKLING = "BUCKLING FACTOR OUTPUT"

_FREQUENCY_TITLES = (EIGEN, PARTICIPATION, EFFECTIVE_MASS, TOTAL_MASS, FRACTION)
# title text without spaces -> block name as printed in messages (one table for both kinds)
_DAT_TITLES = {name.replace(" ", ""): name for name in _FREQUENCY_TITLES + (BUCKLING,)}
_REQUIRED_DAT_BLOCKS = (EIGEN, PARTICIPATION, EFFECTIVE_MASS, TOTAL_MASS)

_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_INTEGER = re.compile(r"^[+-]?\d+$")

FREQUENCY_ICTYPE = 2  # analysis code of a frequency (eigenmode) result on the 100C line
BUCKLING_ICTYPE = 4   # analysis code of a buckling result on the 100C line (PROVISIONAL for the static block)


class ModalResultError(PipelineError):
    """A modal result file that cannot be read as written, or two files that do not match."""


class BucklingResultError(PipelineError):
    """A buckling result file that cannot be read as written, or two files that do not match."""


@dataclass(frozen=True)
class _Kind:
    """The words and the error class of one kind of result, for the shared helpers."""
    error: type        # the class of every refusal of this kind
    result: str        # "modal result" / "buckling result"
    item: str          # what a numbered row is: "mode" / "factor"
    tables: str        # the .dat tables of this kind, in messages
    name_gap: bool     # a gap in the numbers names the missing ones


_MODAL = _Kind(ModalResultError, "modal result", "mode", "modal tables", False)
_BUCKLING = _Kind(BucklingResultError, "buckling result", "factor", "buckling factor table", True)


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


@dataclass
class BucklingTable:
    """The BUCKLING FACTOR OUTPUT table of the .dat file, one entry per row in the order of the file
    (never sorted; two equal factors stay two rows).

    numbers   factor numbers as printed (1, 2, ...)
    factors   (n,) the buckling factors as printed, sign kept (a negative factor is a buckling load
              under the REVERSED load)
    printed   the factor tokens as they stand in the file
    lines     the .dat line of each row
    """
    numbers: list
    factors: np.ndarray
    printed: list
    lines: list


@dataclass
class StaticField:
    """The static answer of a *BUCKLE step to the applied load: the one code-4 DISP block whose VALUE
    is 0. Never a mode. value and code as on its 100C line, the node ids in file order, the (n, 3)
    displacement in mm, and the line of its 100C record."""
    value: float
    code: int
    node_ids: np.ndarray
    displacement: np.ndarray
    line: int


@dataclass
class BucklingShape:
    """One buckled shape: a code-4 DISP block that is not the static block.

    number        its number: from read_frd_buckling the place among the factor blocks in file order
                  (1, 2, ...); from read_buckling_result the number of the .dat row it pairs with
    factor        from read_frd_buckling the block's VALUE; from read_buckling_result the .dat factor
    node_ids      node ids in file order
    displacement  (n, 3) as written; the amplitude has no physical size
    line          the line of its 100C record
    value         the VALUE of its 100C line as written
    """
    number: int
    factor: float
    node_ids: np.ndarray
    displacement: np.ndarray
    line: int
    value: float


@dataclass
class BucklingFields:
    """What read_frd_buckling gives: the static field apart, and the buckled shapes in file order."""
    static: StaticField
    shapes: list


@dataclass
class BucklingResult:
    """The .dat factor table and the .frd fields of one buckling run, paired in file order and checked
    by value (rules F3, F4). shapes follow the order of table.numbers; the static field is apart."""
    table: BucklingTable
    static: StaticField
    shapes: list

    @property
    def numbers(self) -> list:
        return list(self.table.numbers)

    @property
    def factors(self) -> np.ndarray:
        return self.table.factors


# ----------------------------------------------------------------------------- shared helpers
def _read_text(path: Path, suffix: str, kind: _Kind = _MODAL) -> str:
    # WINDOWS-UNTESTED [W-085]: a CRLF-ended solver file reads the same after splitlines() (fixed
    # columns are counted after the line end is removed) | RISK: LOW | VERIFY: a .dat and .frd of a
    # Windows ccx modal run read with the same modes, frequencies and node rows as on macOS
    path = Path(path)
    if not path.is_file():
        raise kind.error(f"{path}: the {suffix} file of the {kind.result} does not exist")
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise kind.error(f"{path}: the {suffix} file cannot be read as text ({exc})") from None


def _read_lines(path: Path, suffix: str, kind: _Kind = _MODAL) -> list:
    return _read_text(path, suffix, kind).splitlines()


def _read_dat_text(path: Path, kind: _Kind) -> str:
    """The .dat text; a non-empty text that does not end with a line end is refused as cut (D2, B2):
    a number cut inside the last row would still parse."""
    text = _read_text(path, ".dat", kind)
    if text and not text.endswith(("\n", "\r")):
        raise kind.error(f"{path}: cut .dat: its last line has no line end")
    return text


def _is_number(token: str) -> bool:
    return bool(_NUMBER.match(token))


def _finite(token: str) -> Optional[float]:
    if not _NUMBER.match(token):
        return None
    value = float(token)
    return value if math.isfinite(value) else None


def _modes_text(modes) -> str:
    return ", ".join(str(m) for m in modes)


def _same_value(a: float, b: float, tolerance: float) -> bool:
    if a == 0.0 or b == 0.0:
        return a == b
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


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


def _parse_dat_row(path: Path, block: _DatBlock, number: int, text: str, kind: _Kind = _MODAL) -> _DatRow:
    tokens = text.split()
    where = f"{path}: {block.name} block, line {number}"
    error = kind.error

    def values(parts):
        out = []
        for position, token in enumerate(parts, start=1):
            value = _finite(token)
            if value is None:
                raise error(f"{where}: field {position} {token!r} is not a finite number")
            out.append(value)
        return out

    if block.name == BUCKLING:
        if len(tokens) != 2 or not _INTEGER.match(tokens[0]):
            raise error(f"{where}: a factor row is a factor number and 1 number, found "
                        f"{len(tokens)} fields: {text.strip()!r}")
        return _DatRow(number, int(tokens[0]), values(tokens[1:]))
    if block.name == EIGEN:
        if len(tokens) != 5 or not _INTEGER.match(tokens[0]):
            raise error(f"{where}: an eigenvalue row is a mode number and 4 numbers, "
                        f"found {len(tokens)} fields: {text.strip()!r}")
        return _DatRow(number, int(tokens[0]), values(tokens[1:]))
    if block.name in (PARTICIPATION, EFFECTIVE_MASS):
        if block.name == EFFECTIVE_MASS and tokens and tokens[0] == "TOTAL":
            if len(tokens) != 7:
                raise error(f"{where}: the TOTAL row is TOTAL and 6 numbers, found "
                            f"{len(tokens)} fields: {text.strip()!r}")
            return _DatRow(number, "TOTAL", values(tokens[1:]))
        if len(tokens) != 7 or not _INTEGER.match(tokens[0]):
            raise error(f"{where}: a row is a mode number and 6 numbers, found "
                        f"{len(tokens)} fields: {text.strip()!r}")
        return _DatRow(number, int(tokens[0]), values(tokens[1:]))
    # TOTAL EFFECTIVE MASS, FRACTION OF TOTALS: one row of 6 numbers
    if len(tokens) != 6:
        raise error(f"{where}: the row is 6 numbers, found {len(tokens)} fields: {text.strip()!r}")
    return _DatRow(number, None, values(tokens))


def _dat_blocks(path: Path, lines: list, kind: _Kind = _MODAL) -> dict:
    """Split the .dat text into its blocks (D1, D2; B1, B2); every row parsed, none dropped."""
    blocks: dict = {}
    current: Optional[_DatBlock] = None
    in_rows = False      # past the headers of the current block
    for number, text in enumerate(lines, start=1):
        title = _dat_title(text)
        if title is not None:
            if title in blocks:
                raise kind.error(f"{path}: the {title} block stands twice (lines "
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
                raise kind.error(f"{path}, line {number}: a row of numbers outside every block "
                                 f"of the {kind.tables}: {text.strip()!r}")
            continue
        if not in_rows:
            if not _is_number(tokens[0]):
                continue                           # a header line
            in_rows = True
        current.rows.append(_parse_dat_row(path, current, number, text, kind))
    return blocks


def _check_rising(path: Path, block: _DatBlock, rows: list, kind: _Kind = _MODAL) -> None:
    """D3, B3: rise by exactly 1 from the first number as printed."""
    item = kind.item
    for previous, row in zip(rows, rows[1:]):
        if row.label == previous.label:
            raise kind.error(f"{path}: {block.name} block, line {row.line}: {item} {row.label} "
                             f"stands twice (lines {previous.line} and {row.line})")
        if row.label != previous.label + 1:
            gap = ""
            if kind.name_gap and row.label > previous.label + 1:
                gap = f": a gap at {item} {_modes_text(range(previous.label + 1, row.label))}"
            raise kind.error(f"{path}: {block.name} block, line {row.line}: {item} {row.label} "
                             f"follows {item} {previous.label}{gap} ({item} numbers rise by exactly 1)")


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
    cannot be read, a gap or repeat of mode numbers, a mode missing from or added to a block, for a
    file with no mode, and for a buckling result (a BUCKLING FACTOR OUTPUT block)."""
    path = Path(dat_path)
    text = _read_dat_text(path, _MODAL)
    blocks = _dat_blocks(path, text.splitlines(), _MODAL)

    buckling = blocks.get(BUCKLING)
    if buckling is not None:
        raise ModalResultError(f"{path}: the {BUCKLING} block (title line {buckling.line}): buckling "
                               f"result, not frequency (a frequency result has the {EIGEN} block)")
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


def read_dat_buckling(dat_path) -> BucklingTable:
    """Read the buckling factor table of a *BUCKLE step from a CalculiX .dat file (rules B1 to B3).

    Returns a BucklingTable in file order, each factor as printed with its sign. Raises
    BucklingResultError for a cut file, no factor block, a factor block with no row or standing twice,
    a row that cannot be read, numbers that do not start at 1 or do not rise by exactly 1, a number row
    outside every block, and a frequency result (a block of the modal tables)."""
    path = Path(dat_path)
    text = _read_dat_text(path, _BUCKLING)
    lines = text.splitlines()
    blocks = _dat_blocks(path, lines, _BUCKLING)

    for name in _FREQUENCY_TITLES:
        if name in blocks:
            raise BucklingResultError(f"{path}: the {name} block (title line {blocks[name].line}): "
                                      f"frequency result, not buckling (a buckling result has the "
                                      f"{BUCKLING} block only)")
    block = blocks.get(BUCKLING)
    if block is None:
        raise BucklingResultError(f"{path}: no buckling factor block: the file has no {BUCKLING} block")
    if not block.rows:
        raise BucklingResultError(f"{path}: no factor rows: the {BUCKLING} block (title line "
                                  f"{block.line}) has no row")
    first = block.rows[0]
    if first.label != 1:
        raise BucklingResultError(f"{path}: {BUCKLING} block, line {first.line}: the first factor is "
                                  f"numbered {first.label} (factor numbers start at 1)")
    _check_rising(path, block, block.rows, _BUCKLING)
    return BucklingTable(
        numbers=[row.label for row in block.rows],
        factors=np.array([row.values[0] for row in block.rows], dtype=float),
        printed=[lines[row.line - 1].split()[1] for row in block.rows],
        lines=[row.line for row in block.rows],
    )


# ----------------------------------------------------------------------------- .frd
def _col(text: str, first: int, last: int) -> str:
    """Columns first..last (1-based, both included) of a fixed-column line."""
    return text[first - 1:last]


def _key(text: str) -> str:
    """The record key of an .frd line: ' -1', ' -3', '    1P', '  100C', ' 9999' ..."""
    return text[:6] if text[:5].strip().isdigit() else text[:3]


def _frd_int(path: Path, number: int, field: str, text: str, what: str, error: type = ModalResultError) -> int:
    token = text.strip()
    if not _INTEGER.match(token):
        raise error(f"{path}, line {number}: {what}: {field} {token!r} is not an integer")
    return int(token)


class _FrdLines:
    def __init__(self, path: Path, lines: list, error: type = ModalResultError):
        self.path, self.lines, self.index, self.error = path, lines, 0, error

    def next(self, what: str):
        if self.index >= len(self.lines):
            raise self.error(f"{self.path}: truncated .frd: the file ends inside {what} "
                             f"(no -3 end and no 9999 end line)")
        self.index += 1
        return self.index, self.lines[self.index - 1]

    def skip_to_end(self, what: str) -> None:
        while True:
            _, text = self.next(what)
            if text[:3] == " -3":
                return


def _read_disp_rows(path: Path, reader: _FrdLines, label: str, numnod: int, fmt: int, where: str):
    """The rows of one DISP block: exactly NUMNOD `-1` lines, unique ids, 3 values each. label names
    the block in messages ("mode 2", "factor field 1", ...). A row is never padded: a `-1` line
    shorter than the last column of its third value (FORMAT 1: 49 characters, FORMAT 0: 44; the line
    end is not counted) is refused, because a row cut inside its last value would still read as a
    (wrong) number, e.g. ` 1.50000E+01` cut to ` 1.50000` (G5.9.1.a)."""
    error = reader.error
    if fmt == 1:
        id_cols, value_cols, form = (4, 13), ((14, 25), (26, 37), (38, 49)), "long"
    else:
        id_cols, value_cols, form = (4, 8), ((9, 20), (21, 32), (33, 44)), "short"
    width = value_cols[-1][1]              # the characters of a whole row: the id and the 3 values
    ids, rows, seen = [], [], {}
    while True:
        number, text = reader.next(f"the {where} ({label})")
        key = text[:3]
        if key == " -5":
            continue
        if key == " -3":
            break
        if key != " -1":
            raise error(f"{path}: {where}, {label}, line {number}: a line that is no "
                        f"-1 row and no -3 end: {text.rstrip()!r}")
        if len(text) < width:
            raise error(f"{path}: {where}, {label}, line {number}: the row is cut short: "
                        f"{len(text)} characters where a FORMAT {fmt} ({form}) row has {width} (a node "
                        f"id and 3 values in fixed columns); a short row is never padded and read: "
                        f"{text!r}")
        node = _frd_int(path, number, "node id", _col(text, *id_cols), f"{where}, {label}", error)
        values = []
        for first, last in value_cols:
            value = _finite(_col(text, first, last).strip())
            if value is None:
                raise error(f"{path}: {where}, {label}, line {number}: columns "
                            f"{first}-{last} {_col(text, first, last)!r} are not a number "
                            f"(a row holds a node id and 3 values)")
            values.append(value)
        if text[width:].strip():
            raise error(f"{path}: {where}, {label}, line {number}: text after the 3 "
                        f"values of the row: {text[width:].strip()!r}")
        if node in seen:
            raise error(f"{path}: {where}, {label}, line {number}: node {node} stands "
                        f"twice (lines {seen[node]} and {number})")
        seen[node] = number
        ids.append(node)
        rows.append(values)
    if len(ids) != numnod:
        raise error(f"{path}: {where}, {label}: {len(ids)} rows for NUMNOD {numnod} "
                    f"(a missing node is never filled in)")
    return np.array(ids, dtype=np.int64), np.array(rows, dtype=float).reshape(len(ids), 3)


def _walk_frd(path: Path, kind: _Kind, selector) -> None:
    """The one .frd parser of this module. Walks every block of the file (modal F1 and F5, buckling F1)
    and hands each DISP block to the selector of the kind asked: selector.disp(reader, cline, padded,
    fmt, where, ictype) reads it; selector.p_line(number, text) sees each 1P line; selector.reset() is
    called at every block end. Raises kind.error for a binary or unknown FORMAT, a result block without
    its -4 name line, a line outside every block and a file without its ` 9999` end."""
    error = kind.error
    reader = _FrdLines(path, _read_lines(path, ".frd", kind), error)
    ended = False
    while reader.index < len(reader.lines):
        number, text = reader.next("the file")
        key = _key(text)
        if key.strip() == "9999":
            ended = True
            break
        if key in ("    2C", "    3C"):
            reader.skip_to_end("the node block" if key == "    2C" else "the element block")
            selector.reset()
            continue
        if key == "    1P":
            selector.p_line(number, text)
            continue
        if key[:5] == "    1":
            continue                                # 1C, 1U and other heading lines
        if key == "  100C":
            cline = number
            padded = text.ljust(80)
            fmt = _frd_int(path, cline, "FORMAT (columns 74-75)", _col(padded, 74, 75), "100C line", error)
            if fmt in (2, 3):
                raise error(f"{path}: the result block at line {cline} is binary (FORMAT "
                            f"{fmt}): a binary .frd is refused, only text is read")
            if fmt not in (0, 1):
                raise error(f"{path}: the result block at line {cline}: FORMAT {fmt} is "
                            f"not 0 (short) or 1 (long)")
            dline, dtext = reader.next(f"the result block at line {cline}")
            if dtext[:3] != " -4":
                raise error(f"{path}: the result block at line {cline}: line {dline} is "
                            f"not its -4 name line: {dtext.rstrip()!r}")
            name = _col(dtext.ljust(13), 6, 13).strip()
            if name != "DISP":
                reader.skip_to_end(f"the {name} block at line {dline}")
                selector.reset()
                continue
            where = f"DISP block at line {dline} (100C line {cline})"
            ictype = _frd_int(path, cline, "ICTYPE (columns 57-58)", _col(padded, 57, 58), where, error)
            selector.disp(reader, cline, padded, fmt, where, ictype)
            selector.reset()
            continue
        if key == " -3":
            selector.reset()
            continue
        if not text.strip():
            continue
        raise error(f"{path}, line {number}: a line outside every block that is no "
                    f"heading, no 1P line and no 100C line: {text.rstrip()!r}")
    if not ended:
        raise error(f"{path}: truncated .frd: no 9999 end line")


class _ModalSelector:
    """Modal F2, F3: a DISP block of analysis code 2, numbered by the 1PMODE line before it."""

    def __init__(self, path: Path):
        self.path = path
        self.shapes: list = []
        self.by_mode: dict = {}
        self.pending_mode = None     # (mode, line) of the 1PMODE line since the last block end

    def reset(self) -> None:
        self.pending_mode = None

    def p_line(self, number: int, text: str) -> None:
        if text[6:10] == "MODE":
            mode = _frd_int(self.path, number, "mode number", text[10:], "1PMODE line")
            if self.pending_mode is not None:
                raise ModalResultError(f"{self.path}, line {number}: a second 1PMODE line before the "
                                       f"next block (the first at line {self.pending_mode[1]})")
            self.pending_mode = (mode, number)

    def disp(self, reader: _FrdLines, cline: int, padded: str, fmt: int, where: str, ictype: int) -> None:
        path = self.path
        if ictype != FREQUENCY_ICTYPE:
            if ictype == BUCKLING_ICTYPE:
                raise ModalResultError(f"{path}: {where}: analysis code {ictype}: buckling result, not "
                                       f"frequency (a frequency result has code {FREQUENCY_ICTYPE})")
            raise ModalResultError(f"{path}: {where}: analysis code {ictype}, not a frequency "
                                   f"result (code {FREQUENCY_ICTYPE})")
        if self.pending_mode is None:
            raise ModalResultError(f"{path}: {where} has no mode number (no 1PMODE line since the "
                                   f"previous block end)")
        mode = self.pending_mode[0]
        if mode in self.by_mode:
            raise ModalResultError(f"{path}: {where}: mode {mode} twice (its first block at "
                                   f"line {self.by_mode[mode].line})")
        value = _finite(_col(padded, 13, 24).strip())
        if value is None:
            raise ModalResultError(f"{path}: {where}, mode {mode}: VALUE (columns 13-24) "
                                   f"{_col(padded, 13, 24)!r} is not a number")
        numnod = _frd_int(path, cline, "NUMNOD (columns 25-36)", _col(padded, 25, 36), where)
        node_ids, displacement = _read_disp_rows(path, reader, f"mode {mode}", numnod, fmt, where)
        shape = ModeShape(mode, value, node_ids, displacement, cline)
        self.shapes.append(shape)
        self.by_mode[mode] = shape


def read_frd_modes(frd_path) -> list:
    """Read every mode shape of a CalculiX .frd file (rules F1 to F3 and F5 above).

    Returns one ModeShape per DISP block with analysis code 2, in file order, each with the mode
    number of its own 1PMODE line; never `the last set`. Raises ModalResultError for a binary
    file, a DISP block of another analysis type (code 4: a buckling result), a block without or with
    two mode numbers, a mode that stands twice, a row that cannot be read, a row count other than
    NUMNOD, modes with different node sets, a cut file and a file with no mode."""
    path = Path(frd_path)
    selector = _ModalSelector(path)
    _walk_frd(path, _MODAL, selector)
    shapes = selector.shapes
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


@dataclass
class _DispBlock:
    code: int
    value: float
    node_ids: np.ndarray
    displacement: np.ndarray
    line: int
    label: str


class _BucklingSelector:
    """Buckling F1, F2: every DISP block is kept with its analysis code and VALUE; which is the static
    block and which are factor blocks is decided after the walk, by code and value only. 1P lines
    (1PSTEP, 1PMODE, 1PGM, 1PGK ...) are passed over: they never number a field."""

    def __init__(self, path: Path):
        self.path = path
        self.blocks: list = []
        self.factor_count = 0

    def reset(self) -> None:
        pass

    def p_line(self, number: int, text: str) -> None:
        pass

    def disp(self, reader: _FrdLines, cline: int, padded: str, fmt: int, where: str, ictype: int) -> None:
        path = self.path
        value = _finite(_col(padded, 13, 24).strip())
        if value is None:
            raise BucklingResultError(f"{path}: {where}: VALUE (columns 13-24) "
                                      f"{_col(padded, 13, 24)!r} is not a number")
        if ictype != BUCKLING_ICTYPE:
            label = f"analysis code {ictype} block"
        elif value == 0.0:
            label = "static field (VALUE 0)"
        else:
            self.factor_count += 1
            label = f"factor field {self.factor_count}"
        numnod = _frd_int(path, cline, "NUMNOD (columns 25-36)", _col(padded, 25, 36), where,
                          BucklingResultError)
        node_ids, displacement = _read_disp_rows(path, reader, label, numnod, fmt, where)
        self.blocks.append(_DispBlock(ictype, value, node_ids, displacement, cline, label))


def _read_frd_buckling(path: Path, zero_note: str = "") -> BucklingFields:
    selector = _BucklingSelector(path)
    _walk_frd(path, _BUCKLING, selector)
    blocks = selector.blocks
    if not blocks:
        raise BucklingResultError(f"{path}: not a buckling result: the file has no DISP block")
    codes = sorted({block.code for block in blocks})
    if BUCKLING_ICTYPE not in codes:
        if codes == [FREQUENCY_ICTYPE]:
            raise BucklingResultError(f"{path}: frequency result, not buckling: every DISP block has "
                                      f"analysis code {FREQUENCY_ICTYPE} (the first at 100C line "
                                      f"{blocks[0].line}); a buckling result has code {BUCKLING_ICTYPE}")
        raise BucklingResultError(f"{path}: not a buckling result: its DISP blocks have analysis code "
                                  f"{_modes_text(codes)} (the first at 100C line {blocks[0].line}); a "
                                  f"buckling result has code {BUCKLING_ICTYPE} in every DISP block")
    other = [block for block in blocks if block.code != BUCKLING_ICTYPE]
    if other:
        odd = other[0]
        raise BucklingResultError(f"{path}: DISP block at 100C line {odd.line}: analysis code {odd.code} "
                                  f"among DISP blocks of code {BUCKLING_ICTYPE}: mixed analysis codes, "
                                  f"refused (a buckling result has code {BUCKLING_ICTYPE} in every DISP "
                                  f"block; no block is chosen)")
    first = blocks[0]
    first_ids = set(first.node_ids.tolist())
    for block in blocks[1:]:
        ids = set(block.node_ids.tolist())
        if ids != first_ids:
            only_here = sorted(ids - first_ids)[:5]
            only_first = sorted(first_ids - ids)[:5]
            raise BucklingResultError(f"{path}: DISP block at 100C line {block.line} ({block.label}): its "
                                      f"node ids differ from those of the DISP block at 100C line "
                                      f"{first.line} ({first.label}) (only here: {only_here}; only "
                                      f"there: {only_first})")
    statics = [block for block in blocks if block.value == 0.0]
    if not statics:
        raise BucklingResultError(f"{path}: no static block: no DISP block of analysis code "
                                  f"{BUCKLING_ICTYPE} has VALUE 0 (the static answer to the applied "
                                  f"load); no factor field is taken in its place")
    if len(statics) > 1:
        raise BucklingResultError(f"{path}: {len(statics)} static blocks: the DISP blocks at 100C lines "
                                  f"{_modes_text(block.line for block in statics)} all have VALUE 0; "
                                  f"exactly one is required and none is chosen{zero_note}")
    factors = [block for block in blocks if block.value != 0.0]
    if not factors:
        raise BucklingResultError(f"{path}: no factor field: the file holds the static block (100C line "
                                  f"{statics[0].line}) and no DISP block with a buckling factor")
    static = statics[0]
    return BucklingFields(
        static=StaticField(static.value, static.code, static.node_ids, static.displacement, static.line),
        shapes=[BucklingShape(number, block.value, block.node_ids, block.displacement, block.line,
                              block.value)
                for number, block in enumerate(factors, start=1)],
    )


def read_frd_buckling(frd_path) -> BucklingFields:
    """Read the displacement fields of a *BUCKLE step from a CalculiX .frd file (buckling rules F1, F2).

    Returns the static field (the one code-4 DISP block with VALUE 0, wherever it stands, never a
    mode) apart, and one BucklingShape per other code-4 DISP block in file order, numbered 1, 2, ...
    with its VALUE as factor; never `the first set`, never `the last set`, never by a 1PMODE line.
    Raises BucklingResultError for a frequency result (code 2), another analysis code, mixed codes, no
    static block or more than one, no factor field, node sets that differ between blocks, a row that
    cannot be read, a row count other than NUMNOD, a binary or cut file."""
    return _read_frd_buckling(Path(frd_path))


def read_buckling_result(dat_path, frd_path) -> BucklingResult:
    """Read the .dat factor table and the .frd fields of one buckling run and pair them (rules F3, F4):
    factor field j pairs with .dat row j (file order); the counts must be equal and each VALUE must
    equal its .dat factor within FACTOR_REL_TOL. Each shape then carries the number and the factor of
    its .dat row. When the counts differ, the message names the first factor (or field) past the
    shorter side as the one without a partner, and names apart the first earlier pair whose values
    differ, if there is one. The paths are given by the caller (the run's files come from
    core/run_layout.py: dat_file, frd_file)."""
    dat_path, frd_path = Path(dat_path), Path(frd_path)
    table = read_dat_buckling(dat_path)
    zero = [number for number, factor in zip(table.numbers, table.factors.tolist()) if factor == 0.0]
    note = ""
    if zero:
        note = (f"; factor {_modes_text(zero)} of the {BUCKLING} table of {dat_path} is printed 0, and a "
                f"factor 0 cannot be told from the static answer (VALUE 0)")
    fields = _read_frd_buckling(frd_path, note)
    shapes = fields.shapes
    n_dat, n_frd = len(table.numbers), len(shapes)
    pairs = min(n_dat, n_frd)
    first_bad = next((j for j in range(pairs)
                      if not _same_value(shapes[j].value, float(table.factors[j]), FACTOR_REL_TOL)), pairs)
    # Counts that differ (G5.9.1.a): by the file-order pairing the factor (or field) without a partner
    # is the first one past the shorter side, index `pairs`. An earlier pair whose values differ is
    # named apart and is never called the one without a partner.
    besides = ""
    if n_frd != n_dat and first_bad < pairs:
        bad = shapes[first_bad]
        besides = (f"; besides, factor field {bad.number} at 100C line {bad.line} (VALUE {bad.value}) "
                   f"differs from factor {table.numbers[first_bad]} = {float(table.factors[first_bad])}")
    if n_frd < n_dat:
        j = pairs
        raise BucklingResultError(f"{dat_path}: factor {table.numbers[j]} = {float(table.factors[j])} "
                                  f"(printed {table.printed[j]}) of the {BUCKLING} table has no field in "
                                  f"{frd_path}: {n_frd} factor fields for {n_dat} factors (fields pair "
                                  f"with the factors in file order){besides}{note}")
    if n_frd > n_dat:
        shape = shapes[pairs]
        raise BucklingResultError(f"{frd_path}: DISP block at 100C line {shape.line} (VALUE {shape.value}) "
                                  f"has no factor in the {BUCKLING} table of {dat_path}: {n_frd} factor "
                                  f"fields for {n_dat} factors (fields pair with the factors in file "
                                  f"order){besides}{note}")
    if first_bad < pairs:
        j = first_bad
        shape = shapes[j]
        raise BucklingResultError(f"{frd_path}: DISP block at 100C line {shape.line}, factor field "
                                  f"{shape.number}: VALUE {shape.value} differs from factor "
                                  f"{table.numbers[j]} = {float(table.factors[j])} of the {BUCKLING} "
                                  f"table of {dat_path} by more than relative {FACTOR_REL_TOL} (fields "
                                  f"pair with the factors in file order)")
    paired = [BucklingShape(table.numbers[j], float(table.factors[j]), shape.node_ids, shape.displacement,
                            shape.line, shape.value)
              for j, shape in enumerate(shapes)]
    return BucklingResult(table=table, static=fields.static, shapes=paired)


# ----------------------------------------------------------------------------- modal pairing
def _same_frequency(a: float, b: float) -> bool:
    return _same_value(a, b, FREQUENCY_REL_TOL)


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
