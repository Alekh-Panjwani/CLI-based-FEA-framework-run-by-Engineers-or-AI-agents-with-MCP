"""postprocessing/modal_results.py (G5.1.2.c): the .dat mode table and every .frd mode shape of a
modal result, paired by mode number; a cut or mismatched file is a named error.

Fixtures (hand-written for the leaf, copied byte-identical from its run folder):
tests/fixtures/tet_modal.dat, tet_modal.frd (tet node numbering 1..10, 3 modes) and
hex_modal.dat, hex_modal.frd (hex node numbering 100001..100020, 2 modes). The expected values are
E1 to E8 of the leaf's annex PLAN_CASES.md; the must-fail rows X1, X2, M1 to M16 each assert the
words after their arrow there. That CalculiX 2.23 writes these formats is not claimed (G5.1.2.h).

No solver, no mesh. Run with:
    python -m unittest tests.test_modal_results -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.logging_setup import PipelineError
from postprocessing import modal_results as M
from postprocessing.modal_results import ModalResultError

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TET_DAT = FIXTURES / "tet_modal.dat"
TET_FRD = FIXTURES / "tet_modal.frd"
HEX_DAT = FIXTURES / "hex_modal.dat"
HEX_FRD = FIXTURES / "hex_modal.frd"


def _lines(path: Path) -> list:
    return path.read_text(encoding="utf-8").splitlines()


def _printed(value: float) -> float:
    """The token a mode-shape value is printed as (E12.5), read back (amendment A5)."""
    return float(format(value, ".5E"))


def _set_cols(text: str, first: int, last: int, new: str) -> str:
    assert len(new) == last - first + 1
    padded = text.ljust(last)
    return padded[:first - 1] + new + padded[last:]


class _Edits(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name: str, lines: list) -> Path:
        path = self.tmp / name
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        return path

    @staticmethod
    def without(lines: list, *numbers) -> list:
        """The lines with the given 1-based line numbers removed."""
        drop = set(numbers)
        return [line for number, line in enumerate(lines, start=1) if number not in drop]

    def refused(self, call, path_named: Path, *words):
        with self.assertRaises(ModalResultError) as caught:
            call()
        message = str(caught.exception)
        self.assertIn(path_named.name, message)
        for word in words:
            self.assertIn(word, message)
        return message


# ----------------------------------------------------------------------------- values (E1 to E8)
class DatValues(unittest.TestCase):
    def test_e1_tet_eigenvalue_table(self):
        table = M.read_dat_modes(TET_DAT)
        self.assertEqual(table.modes, [1, 2, 3])
        self.assertEqual(table.eigenvalue.tolist(), [1.0e4, 6.25e4, 3.6e5])
        self.assertEqual(table.omega.tolist(), [100.0, 250.0, 600.0])
        self.assertEqual(table.frequency.tolist(), [15.91549, 39.78874, 95.49297])
        self.assertEqual(table.imaginary.tolist(), [0.0, 0.0, 0.0])

    def test_e2_tet_participation_factors(self):
        table = M.read_dat_modes(TET_DAT)
        self.assertEqual(table.participation.tolist(), [
            [1e-3, -2e-2, 0.0, 0.0, 0.0, -4.0],
            [0.0, 0.0, 1.5e-2, 0.3, -2.5, 0.0],
            [-3e-2, 0.0, 0.0, 0.0, 0.0, 1.2]])

    def test_e3_tet_effective_mass_and_total_row(self):
        table = M.read_dat_modes(TET_DAT)
        self.assertEqual(table.effective_mass.tolist(), [
            [1e-6, 4e-4, 0.0, 0.0, 0.0, 16.0],
            [0.0, 0.0, 2.25e-4, 0.09, 6.25, 0.0],
            [9e-4, 0.0, 0.0, 0.0, 0.0, 1.44]])
        self.assertEqual(table.effective_mass_total.tolist(), [9.01e-4, 4e-4, 2.25e-4, 0.09, 6.25, 17.44])

    def test_e4_tet_totals_and_fractions(self):
        table = M.read_dat_modes(TET_DAT)
        self.assertEqual(table.total_mass.tolist(), [1e-3, 1e-3, 1e-3, 0.2, 12.5, 20.0])
        self.assertEqual(table.fraction.tolist(), [0.901, 0.4, 0.225, 0.45, 0.5, 0.872])

    def test_e5_hex_table_fraction_absent(self):
        table = M.read_dat_modes(HEX_DAT)
        self.assertEqual(table.modes, [1, 2])
        self.assertEqual(table.eigenvalue.tolist(), [-1e-6, 1.6e5])
        self.assertEqual(table.omega.tolist(), [0.0, 400.0])
        self.assertEqual(table.frequency.tolist(), [0.0, 63.66198])
        self.assertEqual(table.imaginary.tolist(), [1e-3, 0.0])
        self.assertEqual(table.participation.tolist(), [[2e-2, 0.0, 0.0, 0.0, 0.0, 0.0],
                                                        [0.0, -1e-2, 2e-3, -0.7, 0.0, 0.5]])
        self.assertEqual(table.effective_mass.tolist(), [[4e-4, 0.0, 0.0, 0.0, 0.0, 0.0],
                                                         [0.0, 1e-4, 4e-6, 0.49, 0.0, 0.25]])
        self.assertEqual(table.effective_mass_total.tolist(), [4e-4, 1e-4, 4e-6, 0.49, 0.0, 0.25])
        self.assertEqual(table.total_mass.tolist(), [5e-4, 5e-4, 5e-4, 1.0, 2.0, 1.0])
        self.assertIsNone(table.fraction)


class FrdValues(unittest.TestCase):
    def test_e6_tet_mode_shapes(self):
        shapes = M.read_frd_modes(TET_FRD)
        self.assertEqual([s.mode for s in shapes], [1, 2, 3])
        self.assertEqual([s.frequency for s in shapes], [15.9155, 39.7887, 95.4930])
        for shape in shapes:
            self.assertEqual(shape.node_ids.tolist(), list(range(1, 11)))
        by_mode = {s.mode: s for s in shapes}
        self.assertEqual(by_mode[1].displacement[0].tolist(), [1e-3, -1.1, 9.0])
        self.assertEqual(by_mode[2].displacement[9].tolist(), [2e-2, -3.0, 10.0])
        self.assertEqual(by_mode[3].displacement[6].tolist(), [2.1e-2, -3.7, 23.0])
        # every node: D = (m i 1e-3, -(m + i/10), 10 m - i), compared with its printed token (A5);
        # the formula is the Builder's reading of the spot values and the fixture, not BENCHMARK.md's
        for shape in shapes:
            m = shape.mode
            for row, i in enumerate(shape.node_ids.tolist()):
                expected = [_printed(m * i * 1e-3), _printed(-(m + i / 10)), _printed(10 * m - i)]
                self.assertEqual(shape.displacement[row].tolist(), expected, (m, i))

    def test_e7_hex_mode_shapes(self):
        shapes = M.read_frd_modes(HEX_FRD)
        self.assertEqual([s.mode for s in shapes], [1, 2])
        self.assertEqual([s.frequency for s in shapes], [0.0, 63.662])
        for shape in shapes:
            self.assertEqual(shape.node_ids.tolist(), list(range(100001, 100021)))
        by_mode = {s.mode: s for s in shapes}
        self.assertEqual(by_mode[1].displacement[0].tolist(), [-1e-2, -1.75, 1e-4])
        self.assertEqual(by_mode[1].displacement[7].tolist(), [-8e-2, 0.0, 8e-4])
        self.assertEqual(by_mode[2].displacement[19].tolist(), [-0.4, 1.0, 2e-3])
        # every node j = id - 100000: D = (-m j 1e-2, -2 m + j/4, j 1e-4) (the Builder's reading, as above)
        for shape in shapes:
            m = shape.mode
            for row, node in enumerate(shape.node_ids.tolist()):
                j = node - 100000
                expected = [_printed(-m * j * 1e-2), _printed(-2 * m + j / 4), _printed(j * 1e-4)]
                self.assertEqual(shape.displacement[row].tolist(), expected, (m, j))

    def test_each_mode_keeps_its_own_field_never_the_last_set(self):
        shapes = M.read_frd_modes(TET_FRD)
        self.assertFalse(np.array_equal(shapes[0].displacement, shapes[-1].displacement))


class JoinedValues(_Edits):
    def test_tet_and_hex_pair_by_mode_number(self):
        for dat, frd, modes in ((TET_DAT, TET_FRD, [1, 2, 3]), (HEX_DAT, HEX_FRD, [1, 2])):
            with self.subTest(dat.name):
                result = M.read_modal_result(dat, frd)
                self.assertEqual(result.modes, modes)
                self.assertEqual([s.mode for s in result.shapes], modes)
                # the joined frequency is the .dat cycles/time value (amendment A6 b)
                self.assertEqual(result.frequency.tolist(), M.read_dat_modes(dat).frequency.tolist())

    def test_e8_mode_1_removed_from_both_reads_modes_2_and_3_as_numbered(self):
        dat = self.write("e8.dat", self.without(_lines(TET_DAT), 8, 16, 24))
        frd = self.write("e8.frd", self.without(_lines(TET_FRD), *range(22, 45)))
        result = M.read_modal_result(dat, frd)
        self.assertEqual(result.modes, [2, 3])
        self.assertEqual([s.mode for s in result.shapes], [2, 3])
        self.assertEqual(result.frequency.tolist(), [39.78874, 95.49297])

    def test_the_error_is_a_pipeline_error(self):
        self.assertTrue(issubclass(ModalResultError, PipelineError))


# ----------------------------------------------------------------------------- must fail (X1, X2, M1 to M16)
class DatRefusals(_Edits):
    def test_m1_truncated_after_line_16(self):
        path = self.write("m1.dat", _lines(TET_DAT)[:16])
        self.refused(lambda: M.read_dat_modes(path), path, "EFFECTIVE MODAL MASS", "missing")

    def test_m2_x1_participation_row_of_mode_2_removed(self):
        path = self.write("x1.dat", self.without(_lines(TET_DAT), 17))
        self.refused(lambda: M.read_dat_modes(path), path, "PARTICIPATION FACTORS", "mode 2")
        self.refused(lambda: M.read_modal_result(path, TET_FRD), path, "PARTICIPATION FACTORS", "mode 2")

    def test_m3_eigen_row_of_mode_3_removed(self):
        path = self.write("m3.dat", self.without(_lines(TET_DAT), 10))
        self.refused(lambda: M.read_dat_modes(path), path, "EIGENVALUE OUTPUT", "mode 3")

    def test_m4_unreadable_field_on_line_25(self):
        for bad in ("**************", "NaN"):
            with self.subTest(bad):
                lines = _lines(TET_DAT)
                tokens = lines[24].split()
                tokens[4] = bad
                lines[24] = "      " + "   ".join(tokens)
                path = self.write("m4.dat", lines)
                self.refused(lambda: M.read_dat_modes(path), path, "EFFECTIVE MODAL MASS", "line 25")

    def test_m5_a_block_missing(self):
        cases = (("em_block", range(20, 28), "EFFECTIVE MODAL MASS"),
                 ("total_row", [27], "TOTAL row"),
                 ("total_mass_block", range(29, 34), "TOTAL EFFECTIVE MASS"))
        for name, numbers, words in cases:
            with self.subTest(name):
                path = self.write(f"m5_{name}.dat", self.without(_lines(TET_DAT), *numbers))
                self.refused(lambda: M.read_dat_modes(path), path, words, "missing")

    def test_m6_no_mode(self):
        blank = self.write("m6_blank.dat", [""])
        self.refused(lambda: M.read_dat_modes(blank), blank, "no mode")
        title_only = self.write("m6_title.dat", _lines(TET_DAT)[:7])
        self.refused(lambda: M.read_dat_modes(title_only), title_only, "no mode", "EIGENVALUE OUTPUT")
        no_rows = self.write("m6_norows.dat", self.without(_lines(TET_DAT), 8, 9, 10))
        self.refused(lambda: M.read_dat_modes(no_rows), no_rows, "no mode")

    def test_cut_inside_the_last_number_of_the_last_row(self):
        # round 2, CRITIC_WORK C-1: the cut token still parses (0.8, 0.1000000), so only the missing
        # line end shows the cut. The base fixtures (ending with a line end) read as E1 to E5 above.
        for name, source, number, keep in (("tet_cut.dat", TET_DAT, 39, "0.8"),
                                           ("hex_cut.dat", HEX_DAT, 30, "0.1000000")):
            with self.subTest(name):
                lines = _lines(source)[:number]
                last = lines[-1]
                lines[-1] = last[:last.rindex(last.split()[-1]) + len(keep)]
                self.assertTrue(lines[-1].endswith(keep))
                path = self.tmp / name
                path.write_text("\n".join(lines), encoding="utf-8")
                self.refused(lambda: M.read_dat_modes(path), path, "cut")
                frd = TET_FRD if source == TET_DAT else HEX_FRD
                self.refused(lambda: M.read_modal_result(path, frd), path, "cut")


class FrdRefusals(_Edits):
    def test_m7_x2_block_of_mode_2_removed(self):
        frd = self.write("x2.frd", self.without(_lines(TET_FRD), *range(45, 68)))
        message = self.refused(lambda: M.read_modal_result(TET_DAT, frd), TET_DAT, "mode 2", "no mode shape")
        self.assertIn(frd.name, message)

    def test_m8_mode_3_in_the_frd_only(self):
        dat = self.write("m8.dat", self.without(_lines(TET_DAT), 10, 18, 26))
        message = self.refused(lambda: M.read_modal_result(dat, TET_FRD), TET_FRD, "mode 3",
                               "has no row in the EIGENVALUE OUTPUT table")
        self.assertIn(dat.name, message)

    def test_m9_row_cut_to_30_characters(self):
        lines = _lines(TET_FRD)
        lines[37] = lines[37][:30]
        path = self.write("m9.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "mode 1", "line 38", "DISP block")

    def test_m10_row_of_mode_2_node_7_removed(self):
        path = self.write("m10.frd", self.without(_lines(TET_FRD), 63))
        self.refused(lambda: M.read_frd_modes(path), path, "mode 2", "9 rows", "NUMNOD 10", "DISP block")

    def test_m11_block_without_mode_number(self):
        path = self.write("m11.frd", self.without(_lines(TET_FRD), 73))
        self.refused(lambda: M.read_frd_modes(path), path, "at line 74", "no mode number")

    def test_m12_mode_2_twice(self):
        lines = _lines(TET_FRD)
        lines[72] = lines[72].replace("3", "2")
        path = self.write("m12.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "mode 2 twice", "DISP block")

    def test_m13_frequency_differs(self):
        lines = _lines(TET_FRD)
        lines[50] = _set_cols(lines[50], 13, 24, " 3.98887E+01")
        path = self.write("m13.frd", lines)
        self.refused(lambda: M.read_modal_result(TET_DAT, path), path, "mode 2", "39.8887", "39.78874")

    def test_m14_no_9999_end_line(self):
        path = self.write("m14.frd", self.without(_lines(TET_FRD), 91))
        self.refused(lambda: M.read_frd_modes(path), path, "truncated", "9999")

    def test_m15_not_a_frequency_result(self):
        lines = _lines(TET_FRD)
        for index in (27, 50, 73):
            lines[index] = _set_cols(lines[index], 57, 58, " 0")
        path = self.write("m15.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "not a frequency result", "DISP block")

    def test_m16_binary_refused(self):
        lines = _lines(TET_FRD)
        lines[27] = _set_cols(lines[27], 74, 75, " 2")
        path = self.write("m16.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "binary", "line 28")

    def test_no_mode_and_missing_file(self):
        path = self.write("static.frd", _lines(TET_FRD)[:21] + [" 9999"])
        self.refused(lambda: M.read_frd_modes(path), path, "no mode")
        missing = self.tmp / "absent.frd"
        self.refused(lambda: M.read_frd_modes(missing), missing, "does not exist")


# ----------------------------------------------------------------------------- rules no benchmark row reaches
class ClaimedRules(_Edits):
    """The Builder's own tests of reading rules that no row of the annex reaches (BUILD.md lists
    them as claimed, not measured by the benchmark)."""

    def test_d3_gap_in_the_dat_mode_numbers(self):
        lines = _lines(TET_DAT)
        for index in (9, 17, 25):
            lines[index] = lines[index].replace("      3 ", "      4 ", 1)
        path = self.write("gap.dat", lines)
        self.refused(lambda: M.read_dat_modes(path), path, "EIGENVALUE OUTPUT", "mode 4 follows mode 2")

    def test_d3_repeat_in_the_dat_mode_numbers(self):
        lines = _lines(TET_DAT)
        lines[9] = lines[9].replace("      3 ", "      2 ", 1)
        path = self.write("repeat.dat", lines)
        self.refused(lambda: M.read_dat_modes(path), path, "EIGENVALUE OUTPUT", "mode 2 stands twice")

    def test_d2_a_number_row_outside_every_block(self):
        lines = _lines(TET_DAT)
        lines.insert(40, "      9   0.1000000E+05")
        path = self.write("outside.dat", lines)
        self.refused(lambda: M.read_dat_modes(path), path, "line 41", "outside every block")

    def test_d2_a_row_after_the_total_row(self):
        lines = _lines(TET_DAT)
        lines.insert(27, lines[25])
        path = self.write("after_total.dat", lines)
        self.refused(lambda: M.read_dat_modes(path), path, "EFFECTIVE MODAL MASS", "line 28")

    def test_d1_a_block_twice(self):
        lines = _lines(TET_DAT)
        path = self.write("twice.dat", lines + lines[28:34])
        self.refused(lambda: M.read_dat_modes(path), path, "TOTAL EFFECTIVE MASS", "twice")

    def test_f1_short_format_reads_the_same(self):
        out = []
        in_disp = False
        for line in _lines(TET_FRD):
            if line.startswith("  100C"):
                line = _set_cols(line, 74, 75, " 0")
                in_disp = True
            elif line.startswith(" -3"):
                in_disp = False
            elif in_disp and line.startswith(" -1"):
                line = " -1" + f"{int(line[3:13]):5d}" + line[13:49]
            out.append(line)
        path = self.write("short.frd", out)
        short = M.read_frd_modes(path)
        long = M.read_frd_modes(TET_FRD)
        self.assertEqual([s.mode for s in short], [1, 2, 3])
        for a, b in zip(short, long):
            self.assertEqual(a.node_ids.tolist(), b.node_ids.tolist())
            self.assertEqual(a.displacement.tolist(), b.displacement.tolist())

    def test_f5_another_block_name_is_passed_over(self):
        lines = _lines(TET_FRD)
        stress = ["    1PSTEP                         1           1           1",
                  "    1PMODE                         1",
                  "  100CL  101 1.59155E+01          10                     2    1MODAL      1",
                  " -4  STRESS      6    1",
                  " -5  SXX         1    4    1    1"]
        stress += [f" -1{i:10d} 1.00000E+00 2.00000E+00 3.00000E+00 4.00000E+00 5.00000E+00 6.00000E+00"
                   for i in range(1, 11)]
        stress += [" -3"]
        path = self.write("stress.frd", lines[:44] + stress + lines[44:])
        shapes = M.read_frd_modes(path)
        self.assertEqual([s.mode for s in shapes], [1, 2, 3])
        self.assertEqual(shapes[0].displacement.tolist(), M.read_frd_modes(TET_FRD)[0].displacement.tolist())

    def test_f3_modes_with_different_node_sets(self):
        lines = _lines(TET_FRD)
        lines[88] = " -1        11" + lines[88][13:]
        path = self.write("ids.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "mode 3", "node ids differ")

    def test_f3_a_node_twice_in_a_mode(self):
        lines = _lines(TET_FRD)
        lines[42] = " -1         9" + lines[42][13:]
        path = self.write("dup.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "mode 1", "node 9 stands twice")


# ----------------------------------------------------------------------------- G5.9.1.a: a row cut short
def _short_format(lines: list) -> list:
    """The lines of a long-format (FORMAT 1) .frd written in the short format (FORMAT 0): every DISP
    row becomes ` -1`, the id in 5 columns and the same 3 values (44 characters)."""
    out, in_disp = [], False
    for line in lines:
        if line.startswith("  100C"):
            line = _set_cols(line, 74, 75, " 0")
            in_disp = True
        elif line.startswith(" -3"):
            in_disp = False
        elif in_disp and line.startswith(" -1"):
            line = " -1" + f"{int(line[3:13]):5d}" + line[13:49]
        out.append(line)
    return out


class RowCutShort(_Edits):
    """G5.9.1.a (1): a -1 row of a DISP block shorter than its FORMAT allows (long: 49 characters,
    short: 44) is refused with the file and the line named. Before the leaf such a row was padded with
    blanks and read: each cut below leaves a last value that still reads as a number (asserted), in the
    middle of the file, where the end check (no 9999 line) does not see it."""

    # (name, .frd, .dat, line of a row in the middle of the file, the block it stands in)
    CASES = (("tet", TET_FRD, TET_DAT, 61, "mode 2"), ("hex", HEX_FRD, HEX_DAT, 54, "mode 1"))

    def check_cut(self, name: str, lines: list, dat: Path, number: int, label: str, width: int,
                  keeps: tuple) -> None:
        row = lines[number - 1]
        self.assertTrue(row.startswith(" -1"), row)
        self.assertEqual(len(row), width)
        last_value = width - 12                       # 0-based start of the last value's 12 columns
        for keep in keeps:
            with self.subTest(name=name, keep=keep):
                self.assertIsNotNone(M._finite(row[last_value:keep].strip()), row[:keep])
                cut = list(lines)
                cut[number - 1] = row[:keep]
                path = self.write(f"{name}_cut{keep}.frd", cut)
                message = self.refused(lambda: M.read_frd_modes(path), path, f"line {number}", label,
                                       "DISP block", "cut short", f"{keep} characters", f"has {width}")
                self.assertIn(repr(row[:keep]), message)
                self.refused(lambda: M.read_modal_result(dat, path), path, f"line {number}", "cut short")

    def test_long_row_cut_inside_its_last_value_is_refused_tet_and_hex(self):
        for name, frd, dat, number, label in self.CASES:
            self.check_cut(name, _lines(frd), dat, number, label, 49, (45, 48))

    def test_short_row_cut_inside_its_last_value_is_refused_tet(self):
        # tet only: a hex id (100001 ...) has 6 digits and does not fit the 5 id columns of FORMAT 0
        for name, frd, dat, number, label in self.CASES[:1]:
            lines = _short_format(_lines(frd))
            whole = M.read_frd_modes(self.write(f"{name}_short.frd", lines))      # 44 characters read
            self.assertEqual([s.displacement.tolist() for s in whole],
                             [s.displacement.tolist() for s in M.read_frd_modes(frd)])
            self.check_cut(f"{name}_short", lines, dat, number, label, 44, (40, 43))

    def test_a_longer_row_is_still_refused(self):
        lines = _lines(TET_FRD)
        lines[60] = lines[60] + "7"
        path = self.write("long.frd", lines)
        self.refused(lambda: M.read_frd_modes(path), path, "line 61", "text after the 3 values")


if __name__ == "__main__":
    unittest.main()
