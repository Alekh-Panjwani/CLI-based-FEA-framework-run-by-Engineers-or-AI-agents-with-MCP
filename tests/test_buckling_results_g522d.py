"""postprocessing/modal_results.py, the buckling readers (G5.2.2.d): the buckling factor table of the
.dat file, the static field of the .frd file kept apart, and one buckled shape per factor; every
broken or wrong file is a named error.

Fixtures (hand-written for the leaf, copied byte-identical from its annex PLAN_CASES.md):
tests/fixtures/tet_buckle.dat, tet_buckle.frd (tet node numbering 1..4, factors -2.5, 0.8, 12.5) and
hex_buckle.dat, hex_buckle.frd (hex node numbering 100001..100008, factors 24, 24, 0.6 in file order).
The expected values are B1 to B7 of the annex; the must-fail rows X1, X2, M1 to M14 each assert the
words after their arrow there. That CalculiX 2.23 writes these formats is not claimed (G5.2.2.b,
G5.2.2.k).

No solver, no mesh. Run with:
    python -m unittest tests.test_buckling_results_g522d -v
"""

import tempfile
import unittest
from pathlib import Path

from core.logging_setup import PipelineError
from postprocessing import modal_results as M
from postprocessing.modal_results import BucklingResultError, ModalResultError

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TET_DAT = FIXTURES / "tet_buckle.dat"
TET_FRD = FIXTURES / "tet_buckle.frd"
HEX_DAT = FIXTURES / "hex_buckle.dat"
HEX_FRD = FIXTURES / "hex_buckle.frd"
SIZE_LIMIT = 20_000      # bytes per fixture file (plan G5.2.2.d, D-d: 20 kB)


def _lines(path: Path) -> list:
    return path.read_text(encoding="utf-8").splitlines()


def _printed(value: float) -> float:
    """The token a field value is printed as (E12.5), read back."""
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

    def write(self, name: str, lines: list, line_end: bool = True) -> Path:
        path = self.tmp / name
        text = "".join(line + "\n" for line in lines) if line_end else "\n".join(lines)
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def without(lines: list, *numbers) -> list:
        """The lines with the given 1-based line numbers removed."""
        drop = set(numbers)
        return [line for number, line in enumerate(lines, start=1) if number not in drop]

    def refused(self, call, path_named: Path, *words, error=BucklingResultError):
        with self.assertRaises(error) as caught:
            call()
        message = str(caught.exception)
        self.assertIn(path_named.name, message)
        for word in words:
            self.assertIn(word, message)
        return message


# ----------------------------------------------------------------------------- fixtures (D-d)
class Fixtures(unittest.TestCase):
    def test_each_fixture_stays_under_the_size_limit_with_lf_and_no_trailing_blanks(self):
        for path in (TET_DAT, TET_FRD, HEX_DAT, HEX_FRD):
            with self.subTest(path.name):
                data = path.read_bytes()
                self.assertLess(len(data), SIZE_LIMIT)
                self.assertNotIn(b"\r", data)
                self.assertTrue(data.endswith(b"\n"))
                for line in data.decode("utf-8").split("\n"):
                    self.assertEqual(line, line.rstrip())


# ----------------------------------------------------------------------------- values (B1 to B7)
class DatValues(unittest.TestCase):
    def test_b1_tet_factors_in_file_order_with_the_sign(self):
        table = M.read_dat_buckling(TET_DAT)
        self.assertEqual(table.numbers, [1, 2, 3])
        self.assertEqual(table.factors.tolist(), [-2.5, 0.8, 12.5])
        self.assertEqual(table.printed, ["-0.2500000E+01", "0.8000000E+00", "0.1250000E+02"])
        self.assertEqual(table.lines, [6, 7, 8])

    def test_b2_hex_factors_not_sorted_and_the_equal_pair_kept_as_two_rows(self):
        table = M.read_dat_buckling(HEX_DAT)
        self.assertEqual(table.numbers, [1, 2, 3])
        self.assertEqual(table.factors.tolist(), [24.0, 24.0, 0.6])


class FrdValues(_Edits):
    def check_tet(self, fields):
        static = fields.static
        self.assertEqual((static.code, static.value), (4, 0.0))
        self.assertEqual(static.node_ids.tolist(), [1, 2, 3, 4])
        self.assertEqual(static.displacement[0].tolist(), [1e-5, -2e-5, -1e-3])
        self.assertEqual(static.displacement[3].tolist(), [4e-5, -8e-5, -4e-3])
        self.assertEqual(len(fields.shapes), 3)                       # the static field is no mode
        self.assertEqual([s.number for s in fields.shapes], [1, 2, 3])
        self.assertEqual([s.value for s in fields.shapes], [-2.5, 0.8, 12.5])
        self.assertEqual([s.factor for s in fields.shapes], [-2.5, 0.8, 12.5])
        first, second, third = fields.shapes
        self.assertEqual(first.displacement[0].tolist(), [0.1, -0.01, 1e-4])
        self.assertEqual(first.displacement[3].tolist(), [0.4, -0.04, 1e-4])
        self.assertEqual(second.displacement[2].tolist(), [0.6, -0.06, 2e-4])
        self.assertEqual(third.displacement[3].tolist(), [1.2, -0.12, 3e-4])
        # every node, by the annex formulas: static (1e-5 k, -2e-5 k, -1e-3 k); mode m (0.1 m k, -0.01 m k, 1e-4 m)
        for row, k in enumerate(static.node_ids.tolist()):
            self.assertEqual(static.displacement[row].tolist(),
                             [_printed(1e-5 * k), _printed(-2e-5 * k), _printed(-1e-3 * k)])
        for shape in fields.shapes:
            m = shape.number
            self.assertEqual(shape.node_ids.tolist(), [1, 2, 3, 4])
            for row, k in enumerate(shape.node_ids.tolist()):
                self.assertEqual(shape.displacement[row].tolist(),
                                 [_printed(0.1 * m * k), _printed(-0.01 * m * k), _printed(1e-4 * m)], (m, k))

    def test_b3_b4_tet_static_field_apart_and_three_factor_fields(self):
        self.check_tet(M.read_frd_buckling(TET_FRD))

    def test_b5_b6_hex_static_field_apart_and_three_factor_fields(self):
        fields = M.read_frd_buckling(HEX_FRD)
        static = fields.static
        ids = list(range(100001, 100009))
        self.assertEqual((static.code, static.value), (4, 0.0))
        self.assertEqual(static.node_ids.tolist(), ids)
        self.assertEqual(static.displacement[0].tolist(), [-1e-5, 5e-6, -2e-3])
        self.assertEqual(static.displacement[7].tolist(), [-8e-5, 4e-5, -1.6e-2])
        self.assertEqual(len(fields.shapes), 3)
        self.assertEqual([(s.number, s.value) for s in fields.shapes], [(1, 24.0), (2, 24.0), (3, 0.6)])
        self.assertEqual(fields.shapes[0].displacement[0].tolist(), [-0.1, 0.01, -1e-3])
        self.assertEqual(fields.shapes[1].displacement[4].tolist(), [-1.0, 0.1, -2e-3])
        self.assertEqual(fields.shapes[2].displacement[7].tolist(), [-2.4, 0.24, -3e-3])
        # the equal pair: two distinct fields
        self.assertNotEqual(fields.shapes[0].displacement.tolist(), fields.shapes[1].displacement.tolist())
        for row, node in enumerate(static.node_ids.tolist()):
            k = node - 100000
            self.assertEqual(static.displacement[row].tolist(),
                             [_printed(-1e-5 * k), _printed(5e-6 * k), _printed(-2e-3 * k)])
        for shape in fields.shapes:
            m = shape.number
            self.assertEqual(shape.node_ids.tolist(), ids)
            for row, node in enumerate(shape.node_ids.tolist()):
                k = node - 100000
                self.assertEqual(shape.displacement[row].tolist(),
                                 [_printed(-0.1 * m * k), _printed(0.01 * m * k), _printed(-1e-3 * m)], (m, k))

    def test_b7_static_block_moved_after_the_last_factor_is_found_by_its_value(self):
        lines = _lines(TET_FRD)
        moved = lines[:15] + lines[27:63] + lines[15:27] + lines[63:]
        self.assertEqual(len(moved), len(lines))
        path = self.write("b7.frd", moved)
        self.check_tet(M.read_frd_buckling(path))
        result = M.read_buckling_result(TET_DAT, path)
        self.assertEqual(result.static.line, 53)
        self.assertEqual(result.numbers, [1, 2, 3])


class JoinedValues(unittest.TestCase):
    def test_tet_and_hex_pair_in_file_order(self):
        for dat, frd, factors, values, static_line in (
                (TET_DAT, TET_FRD, [-2.5, 0.8, 12.5], [-2.5, 0.8, 12.5], 17),
                (HEX_DAT, HEX_FRD, [24.0, 24.0, 0.6], [24.0, 24.0, 0.6], 21)):
            with self.subTest(dat.name):
                result = M.read_buckling_result(dat, frd)
                self.assertEqual(result.numbers, [1, 2, 3])
                self.assertEqual(result.factors.tolist(), factors)
                self.assertEqual([s.number for s in result.shapes], [1, 2, 3])
                self.assertEqual([s.factor for s in result.shapes], factors)
                self.assertEqual([s.value for s in result.shapes], values)
                self.assertEqual(result.static.line, static_line)
                self.assertNotIn(static_line, [s.line for s in result.shapes])

    def test_the_error_is_a_pipeline_error_and_not_a_modal_one(self):
        self.assertTrue(issubclass(BucklingResultError, PipelineError))
        self.assertFalse(issubclass(BucklingResultError, ModalResultError))
        self.assertFalse(issubclass(ModalResultError, BucklingResultError))


# ----------------------------------------------------------------------------- must fail (X1, X2, M1 to M14)
class DeliberateFailures(_Edits):
    def test_x1_m3_hex_factor_row_3_removed_the_field_at_line_69_has_no_factor(self):
        dat = self.write("x1.dat", self.without(_lines(HEX_DAT), 8))
        self.assertEqual(M.read_dat_buckling(dat).numbers, [1, 2])     # the .dat alone looks whole
        message = self.refused(lambda: M.read_buckling_result(dat, HEX_FRD), HEX_FRD, "line 69", "0.6",
                               "has no factor")
        self.assertIn(dat.name, message)

    def test_x2_static_block_removed(self):
        for name, source, numbers in (("x2_tet.frd", TET_FRD, range(16, 28)),
                                      ("x2_hex.frd", HEX_FRD, range(20, 36))):
            with self.subTest(name):
                path = self.write(name, self.without(_lines(source), *numbers))
                self.refused(lambda: M.read_frd_buckling(path), path, "no static block")
                dat = TET_DAT if source == TET_FRD else HEX_DAT
                self.refused(lambda: M.read_buckling_result(dat, path), path, "no static block")


class DatRefusals(_Edits):
    def test_m1_no_factor_block(self):
        blank = self.write("m1_blank.dat", [""])
        self.refused(lambda: M.read_dat_buckling(blank), blank, "no buckling factor block")
        no_title = self.write("m1_notitle.dat", self.without(_lines(TET_DAT), *range(2, 9)))
        self.refused(lambda: M.read_dat_buckling(no_title), no_title, "no buckling factor block")
        no_rows = self.write("m1_norows.dat", self.without(_lines(TET_DAT), 6, 7, 8))
        self.refused(lambda: M.read_dat_buckling(no_rows), no_rows, "no factor rows")

    def test_m4_unreadable_factor_row_on_line_7(self):
        for name, row in (("stars", "      2  **************"), ("nan", "      2   NaN"),
                          ("cut", "      2")):
            with self.subTest(name):
                lines = _lines(TET_DAT)
                lines[6] = row
                path = self.write(f"m4_{name}.dat", lines)
                self.refused(lambda: M.read_dat_buckling(path), path, "line 7")
                self.refused(lambda: M.read_buckling_result(path, TET_FRD), path, "line 7")

    def test_m11_two_factor_blocks(self):
        lines = _lines(TET_DAT)
        path = self.write("m11.dat", lines + lines)
        self.refused(lambda: M.read_dat_buckling(path), path, "BUCKLING FACTOR OUTPUT", "stands twice")

    def test_m12_gap_at_factor_2(self):
        path = self.write("m12.dat", self.without(_lines(TET_DAT), 7))
        self.refused(lambda: M.read_dat_buckling(path), path, "gap at factor 2", "line 7")

    def test_m14_dat_cut_inside_its_last_factor_row(self):
        for name, source, cut in (("tet_e0.dat", TET_DAT, "      3   0.1250000E+0"),
                                  ("tet_0125.dat", TET_DAT, "      3   0.125"),
                                  ("hex_cut.dat", HEX_DAT, "      3   0.6000000")):
            with self.subTest(name):
                lines = _lines(source)[:8]
                lines[7] = cut
                path = self.write(name, lines, line_end=False)
                self.assertFalse(path.read_text(encoding="utf-8").endswith("\n"))
                self.refused(lambda: M.read_dat_buckling(path), path, "cut")
                frd = TET_FRD if source == TET_DAT else HEX_FRD
                self.refused(lambda: M.read_buckling_result(path, frd), path, "cut")


class FrdRefusals(_Edits):
    def test_m2_factor_3_without_a_field(self):
        frd = self.write("m2.frd", self.without(_lines(TET_FRD), *range(52, 64)))
        message = self.refused(lambda: M.read_buckling_result(TET_DAT, frd), TET_DAT, "factor 3", "12.5",
                               "has no field")
        self.assertIn(frd.name, message)

    def test_m4_frd_row_cut_to_30_characters(self):
        lines = _lines(TET_FRD)
        lines[35] = lines[35][:30]
        path = self.write("m4.frd", lines)
        self.refused(lambda: M.read_frd_buckling(path), path, "line 36", "DISP block")

    def test_m8_two_static_blocks_none_chosen(self):
        lines = _lines(TET_FRD)
        lines[28] = _set_cols(lines[28], 13, 24, " 0.00000E+00")
        path = self.write("m8.frd", lines)
        self.refused(lambda: M.read_frd_buckling(path), path, "2 static blocks", "17, 29", "none is chosen")
        self.refused(lambda: M.read_buckling_result(TET_DAT, path), path, "2 static blocks")

    def test_m9_value_differs_from_the_dat_factor(self):
        lines = _lines(HEX_FRD)
        lines[36] = _set_cols(lines[36], 13, 24, " 25.00000000")
        path = self.write("m9.frd", lines)
        message = self.refused(lambda: M.read_buckling_result(HEX_DAT, path), path, "factor 1", "25.0",
                               "24.0")
        self.assertIn(HEX_DAT.name, message)

    def test_m9_variant_two_blocks_exchanged(self):
        lines = _lines(HEX_FRD)
        swapped = lines[:35] + lines[67:83] + lines[51:67] + lines[35:51] + lines[83:]
        self.assertEqual(len(swapped), len(lines))
        path = self.write("m9_swap.frd", swapped)
        self.refused(lambda: M.read_buckling_result(HEX_DAT, path), path, "factor 1", "differs")

    def test_m10_mixed_analysis_codes(self):
        lines = _lines(TET_FRD)
        lines[40] = _set_cols(lines[40], 57, 58, " 2")
        path = self.write("m10.frd", lines)
        self.refused(lambda: M.read_frd_buckling(path), path, "mixed analysis codes", "line 41")

    def test_m13_no_9999_end_line(self):
        for name, source, number in (("m13_tet.frd", TET_FRD, 64), ("m13_hex.frd", HEX_FRD, 84)):
            with self.subTest(name):
                path = self.write(name, self.without(_lines(source), number))
                self.refused(lambda: M.read_frd_buckling(path), path, "truncated")


class WrongKind(_Edits):
    def test_m5_frequency_result_asked_as_buckling(self):
        tet_modal_dat, tet_modal_frd = FIXTURES / "tet_modal.dat", FIXTURES / "tet_modal.frd"
        for call, named in ((lambda: M.read_dat_buckling(tet_modal_dat), tet_modal_dat),
                            (lambda: M.read_frd_buckling(tet_modal_frd), tet_modal_frd),
                            (lambda: M.read_buckling_result(tet_modal_dat, tet_modal_frd), tet_modal_dat)):
            message = self.refused(call, named, "frequency result, not buckling")
            self.assertNotIn("no buckling factor block", message)

    def test_m6_buckling_result_asked_as_frequency(self):
        for call, named in ((lambda: M.read_dat_modes(TET_DAT), TET_DAT),
                            (lambda: M.read_frd_modes(TET_FRD), TET_FRD),
                            (lambda: M.read_modal_result(TET_DAT, TET_FRD), TET_DAT)):
            message = self.refused(call, named, "buckling result, not frequency", error=ModalResultError)
            self.assertNotIn("no mode", message)

    def test_m7_static_frd_asked_as_buckling(self):
        from tests.test_strain_output import _frd_text
        path = self.tmp / "static.frd"
        path.write_text(_frd_text(False), encoding="utf-8")
        self.refused(lambda: M.read_frd_buckling(path), path, "not a buckling result")


# ----------------------------------------------------------------------------- rules no benchmark row reaches
class ClaimedRules(_Edits):
    """The Builder's own tests of reading rules and refusals that no row of the annex reaches (BUILD.md
    lists them as claimed, not measured by the benchmark)."""

    def test_b2_an_inf_token(self):
        lines = _lines(TET_DAT)
        lines[6] = "      2   Inf"
        path = self.write("inf.dat", lines)
        self.refused(lambda: M.read_dat_buckling(path), path, "line 7", "not a finite number")

    def test_b2_a_row_block_ended_by_another_title(self):
        lines = _lines(TET_DAT)[:8] + ["    E I G E N V A L U E   O U T P U T", ""]
        path = self.write("title.dat", lines)
        # line 9 is read as a title (a frequency block), not as an unreadable factor row
        self.refused(lambda: M.read_dat_buckling(path), path, "EIGENVALUE OUTPUT block (title line 9)",
                     "frequency result, not buckling")

    def test_b3_a_first_number_other_than_1(self):
        lines = _lines(TET_DAT)
        for index, new in ((5, "      2"), (6, "      3"), (7, "      4")):
            lines[index] = new + lines[index][7:]
        path = self.write("first2.dat", lines)
        self.refused(lambda: M.read_dat_buckling(path), path, "numbered 2", "start at 1")

    def test_b3_a_repeated_number(self):
        lines = _lines(TET_DAT)
        lines[7] = "      2" + lines[7][7:]
        path = self.write("repeat.dat", lines)
        self.refused(lambda: M.read_dat_buckling(path), path, "factor 2 stands twice")

    def test_f1_node_ids_differ_between_blocks_static_block_included(self):
        lines = _lines(TET_FRD)
        lines[22] = " -1         9" + lines[22][13:]          # a node of the static block only
        path = self.write("ids.frd", lines)
        self.refused(lambda: M.read_frd_buckling(path), path, "node ids differ", "static field")

    def test_f1_row_count_other_than_numnod_in_a_factor_block(self):
        path = self.write("rows.frd", self.without(_lines(TET_FRD), 47))
        self.refused(lambda: M.read_frd_buckling(path), path, "factor field 2", "3 rows for NUMNOD 4")

    def test_f2_a_1pmode_line_is_passed_over(self):
        out = []
        for line in _lines(TET_FRD):
            out.append(line)
            if line.startswith("    1PSTEP"):
                out.append("    1PMODE                         7")
        path = self.write("pmode.frd", out)
        fields, base = M.read_frd_buckling(path), M.read_frd_buckling(TET_FRD)
        self.assertEqual([s.number for s in fields.shapes], [1, 2, 3])
        for a, b in zip(fields.shapes, base.shapes):
            self.assertEqual(a.displacement.tolist(), b.displacement.tolist())

    def test_f3_zero_equals_only_zero(self):
        self.assertTrue(M._same_value(0.0, 0.0, M.FACTOR_REL_TOL))
        self.assertFalse(M._same_value(0.0, 1e-30, M.FACTOR_REL_TOL))
        self.assertFalse(M._same_value(-1e-30, 0.0, M.FACTOR_REL_TOL))

    def test_a_factor_printed_0_cannot_be_told_from_the_static_answer(self):
        dat_lines = _lines(TET_DAT)
        dat_lines[6] = "      2   0.0000000E+00"
        dat = self.write("zero.dat", dat_lines)
        frd_lines = _lines(TET_FRD)
        frd_lines[40] = _set_cols(frd_lines[40], 13, 24, " 0.00000E+00")
        frd = self.write("zero.frd", frd_lines)
        self.refused(lambda: M.read_buckling_result(dat, frd), frd, "17, 41", "factor 2",
                     "cannot be told from the static answer")

    def test_no_factor_field(self):
        path = self.write("static_only.frd", _lines(TET_FRD)[:27] + [" 9999"])
        self.refused(lambda: M.read_frd_buckling(path), path, "no factor field")

    def test_no_disp_block(self):
        path = self.write("mesh_only.frd", _lines(TET_FRD)[:15] + [" 9999"])
        self.refused(lambda: M.read_frd_buckling(path), path, "no DISP block")

    def test_a_factor_row_with_three_fields(self):
        lines = _lines(TET_DAT)
        lines[6] = lines[6] + "   0.1000000E+01"
        path = self.write("three.dat", lines)
        self.refused(lambda: M.read_dat_buckling(path), path, "line 7", "found 3 fields")

    def test_a_number_row_outside_every_block(self):
        path = self.write("outside.dat", ["      1   0.1000000E+01"] + _lines(TET_DAT))
        self.refused(lambda: M.read_dat_buckling(path), path, "line 1", "outside every block")

    def test_value_that_is_not_a_number(self):
        lines = _lines(TET_FRD)
        lines[40] = _set_cols(lines[40], 13, 24, " ***********")
        path = self.write("value.frd", lines)
        self.refused(lambda: M.read_frd_buckling(path), path, "VALUE", "line 41")

    def test_missing_file(self):
        missing = self.tmp / "absent.dat"
        self.refused(lambda: M.read_dat_buckling(missing), missing, "buckling result", "does not exist")


# ----------------------------------------------------------------------------- G5.9.1.a
class RowCutShort(_Edits):
    """G5.9.1.a (1): a -1 row of a DISP block shorter than its FORMAT allows (long: 49 characters,
    short: 44) is refused with the file and the line named. Before the leaf such a row was padded with
    blanks and read: each cut below leaves a last value that still reads as a number (asserted), in the
    middle of the file, where the end check (no 9999 line) does not see it."""

    # (name, .frd, .dat, line of a row in the middle of the file, the block it stands in)
    CASES = (("tet", TET_FRD, TET_DAT, 48, "factor field 2"),
             ("tet_static", TET_FRD, TET_DAT, 24, "static field (VALUE 0)"),
             ("hex", HEX_FRD, HEX_DAT, 47, "factor field 1"))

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
                message = self.refused(lambda: M.read_frd_buckling(path), path, f"line {number}", label,
                                       "DISP block", "cut short", f"{keep} characters", f"has {width}")
                self.assertIn(repr(row[:keep]), message)
                self.refused(lambda: M.read_buckling_result(dat, path), path, f"line {number}", "cut short")

    def test_long_row_cut_inside_its_last_value_is_refused_tet_and_hex(self):
        for name, frd, dat, number, label in self.CASES:
            self.check_cut(name, _lines(frd), dat, number, label, 49, (45, 48))

    def test_short_row_cut_inside_its_last_value_is_refused_tet(self):
        # tet only: a hex id (100001 ...) has 6 digits and does not fit the 5 id columns of FORMAT 0
        from tests.test_modal_results import _short_format
        for name, frd, dat, number, label in self.CASES[:2]:
            lines = _short_format(_lines(frd))
            whole = M.read_frd_buckling(self.write(f"{name}_short.frd", lines))     # 44 characters read
            self.assertEqual([s.displacement.tolist() for s in whole.shapes],
                             [s.displacement.tolist() for s in M.read_frd_buckling(frd).shapes])
            self.check_cut(f"{name}_short", lines, dat, number, label, 44, (40, 43))


class CountMismatchNames(_Edits):
    """G5.9.1.a (3): when the counts differ, the message names the factor that has no field (or the
    field that has no factor) by the file-order pairing: the first one past the shorter side. An earlier
    pair whose values differ is named apart and is never called the one without a partner."""

    def test_fewer_fields_names_the_factor_past_the_last_field(self):
        frd = self.write("no_field_2.frd", self.without(_lines(TET_FRD), *range(40, 52)))   # field 0.8 gone
        self.assertEqual([s.value for s in M.read_frd_buckling(frd).shapes], [-2.5, 12.5])
        message = self.refused(lambda: M.read_buckling_result(TET_DAT, frd), TET_DAT, "has no field",
                               "2 factor fields for 3 factors")
        self.assertTrue(message.startswith(f"{TET_DAT}: factor 3 = 12.5 (printed 0.1250000E+02) "), message)
        self.assertNotIn("factor 2 = 0.8 (printed", message)
        self.assertIn("factor field 2 at 100C line 41 (VALUE 12.5) differs from factor 2 = 0.8", message)

    def test_more_fields_names_the_field_past_the_last_factor(self):
        lines = self.without(_lines(HEX_DAT), 7)          # factor 2 (24) gone, factor 3 (0.6) now 2
        lines[6] = "      2" + lines[6][7:]
        dat = self.write("factor_2_gone.dat", lines)
        self.assertEqual(M.read_dat_buckling(dat).factors.tolist(), [24.0, 0.6])
        message = self.refused(lambda: M.read_buckling_result(dat, HEX_FRD), HEX_FRD, "has no factor",
                               "3 factor fields for 2 factors")
        self.assertTrue(message.startswith(f"{HEX_FRD}: DISP block at 100C line 69 (VALUE 0.6) "), message)
        self.assertNotIn("line 53 (VALUE 24.0) has no factor", message)
        self.assertIn("factor field 2 at 100C line 53 (VALUE 24.0) differs from factor 2 = 0.6", message)

    def test_no_earlier_difference_names_none(self):
        frd = self.write("no_field_3.frd", self.without(_lines(TET_FRD), *range(52, 64)))
        message = self.refused(lambda: M.read_buckling_result(TET_DAT, frd), TET_DAT, "factor 3", "has no field")
        self.assertNotIn("differs", message)


if __name__ == "__main__":
    unittest.main()
