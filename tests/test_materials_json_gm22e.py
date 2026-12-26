"""GM.2.2.e: `fea materials --json` (cli.materials_json) and the MCP tool list_materials.

One test per row id of the leaf's case table. Door D is the command as a REAL child process
(`python cli.py materials ...`, working directory = the pipeline folder, FEA_NO_GUI=1, stdin closed)
on the workspace of tests/_gm22b_fixture.build(tmp, solve=False). The expected values are written
HERE (Table M and the six names), and compared as numbers, exactly; the test computes nothing.

How the rows are written:
- Every row reads the command's stdout through ONE helper (one_object), which FAILS BY ASSERTION when
  the text is not exactly one JSON object under a STRICT reader (a NaN or Infinity word and a key
  given twice fail it); the exit code is asserted BEFORE the body is read. "exit N" in a row means:
  the process code is N AND the body's exit_code is N.
- No assertion of a row stands in setUpModule or setUpClass: the set-up only builds the workspace
  and the copy. The D0 call, its manifests and every check are made inside a test method (the body
  is kept after the first test that asserted it: d0_body).
- A material is taken out of a body by ONE helper (material), which asserts first that exactly one
  entry carries the name; no row indexes by a name or a position whose presence it has not asserted.
- Manifests (the walk of tests/_gm22b_fixture.py: path, size, sha256, mtime_ns): the WHOLE workspace
  and the SHIPPED library folder are taken around every call, and the library folder a row patches
  in or copies is taken around its call too. The shipped library is never edited: the library
  faults stand in a temporary folder (unit rows) or in the test's own copy of the pipeline folder
  (class OnACopy).
- Tool door (i) = the tool list_materials in process through the server object's own call_tool, the
  runner's launch calls counted by the spy of tests/test_mcp_tools_gm22b.py. Tool door (ii) = a
  real `python -m mcp_server` stdio session (StdioSession of tests/_gm22b_fixture.py). The envelope's
  own status is asserted BEFORE its data is read.
"""

import asyncio
import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mcp_server import coverage, tools
from mcp_server.server import build_server
from tests import _gm12d_cases as cases
from tests import _gm22b_fixture as fixture
from tests import test_mcp_tools_gm22b as gm22b    # its launch spy, used not copied

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = ROOT / "core" / "materials" / "library"
KEYS = ["command", "status", "exit_code", "read_only", "message", "unit_system", "library_dir",
        "materials", "refused"]
REFUSED_KEYS = ["name", "file", "error"]
STATUS_WORDS = {"ok": 0, "library_error": 1, "usage_error": 2, "error": 1}
UNIT_SYSTEM = "mm-N-MPa-t"
D0_WORDS = ["materials", "--json"]
# The six names of the shipped library, sorted (written here, read from no listing).
NAMES = ["benchmark_perfect_plastic", "benchmark_plastic", "benchmark_plastic_finite_strain",
         "benchmark_soft", "le10_steel", "ss304"]
# Table M, written here and read from no file: name -> (youngs_modulus in MPa, poissons_ratio,
# density in t/mm3).
TABLE_M = {
    "ss304": (193000, 0.29, 7.9e-9),
    "le10_steel": (210000, 0.3, 7.8e-9),
    "benchmark_soft": (1000, 0.0, 1.0e-9),
    "benchmark_plastic": (21000, 0.3, 7.8e-9),
    "benchmark_perfect_plastic": (21000, 0.3, 7.8e-9),
    "benchmark_plastic_finite_strain": (21000, 0.3, 7.8e-9),
}
VALUE_KEYS = ("youngs_modulus", "poissons_ratio", "density")
# The library faults of rows L1 to L4: file name -> its bytes.
BROKEN_TEXT = {"broken_text.json": b"not json\n"}
SEVEN = {"seven.json": b"7\n"}
NOT_UTF8 = {"not_utf8.json": b"\xff\xfe\xfd\n"}
NOISE = "NOISEWORD_GM22E"
# What the test's copy of the pipeline folder leaves out (class OnACopy).
COPY_IGNORE = (".venv", ".git", "__pycache__", "tests")
TOOL = "list_materials"
ENVELOPE_KEYS = ["ok", "exit_code", "status", "summary", "data", "paths", "stdout_tail", "next"]
# The tools of the server at the parent commit, in the order of a listing.
TOOLS_BEFORE = ["server_info", "list_projects", "list_geometry", "find_entity", "presolve_check",
                "run_summary", "reaction", "project_status"]
NO_INPUT_SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
# The ONE schema line of the docstring of cli.materials_json that lists the keys of a refused entry.
REFUSED_LINE = "{name, file, error}"


def _not_strict(word):
    raise ValueError(f"not strict JSON: the word {word}")


def _no_key_twice(pairs):
    keys = [key for key, _ in pairs]
    twice = sorted({key for key in keys if keys.count(key) > 1})
    if twice:
        raise ValueError(f"not strict JSON: a key stands twice in one object: {twice}")
    return dict(pairs)


STRICT = json.JSONDecoder(parse_constant=_not_strict, object_pairs_hook=_no_key_twice)


def own_listing() -> list:
    """The test's own listing of the shipped library: the sorted stems of its *.json files."""
    return sorted(path.stem for path in LIBRARY.iterdir() if path.is_file() and path.suffix == ".json")


def own_read(name: str) -> dict:
    """The test's own read of one shipped library file (a strict JSON reader)."""
    return STRICT.decode((LIBRARY / f"{name}.json").read_text(encoding="utf-8"))


def ss304_copy() -> dict:
    """Row L2: a file that is a byte copy of the shipped ss304.json under another name."""
    return {"ss304_copy.json": (LIBRARY / "ss304.json").read_bytes()}


class FX:
    """The module's fixture (setUpModule): the workspace W, the EMPTY workspace and a scratch
    folder. No row is asserted in the set-up."""
    body = None       # the D0 body, kept after the first test that asserted it
    count = 0


def setUpModule():
    FX.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(FX.tmp.cleanup)
    built = fixture.build(FX.tmp.name, solve=False)
    FX.workspace, FX.empty = built["workspace"], built["empty"]
    FX.scratch = Path(FX.tmp.name).resolve() / "scratch"
    FX.scratch.mkdir()
    FX.body = None
    FX.count = 0


class _Rows(unittest.TestCase):
    maxDiff = None

    # ---- the readers ----
    def one_object(self, text: str) -> dict:
        """The ONE reader of a stdout: the text is exactly one JSON object under a strict reader,
        with nothing before it and only the line end after it, or the row FAILS (an assertion,
        never an error raised out of the test)."""
        try:
            body, end = STRICT.raw_decode(text)
        except (ValueError, RecursionError) as error:
            self.fail(f"stdout is not one strict JSON object ({error}):\n{text[:1500]!r}")
        self.assertIn(text[end:], ("\n", "\r\n"), "stdout holds more than the one JSON object and its line end")
        self.assertIsInstance(body, dict, "stdout is JSON but no object")
        return body

    def check_body(self, body: dict, code: int, word: str) -> None:
        """What holds in EVERY body: the nine keys and no other, the status word with its code,
        and the four data keys as the status word asks."""
        self.assertEqual(list(body), KEYS)
        self.assertEqual(body["command"], "materials")
        self.assertEqual(body["status"], word)
        self.assertEqual(body["exit_code"], code)
        self.assertEqual(STATUS_WORDS[word], code)
        self.assertIs(body["read_only"], True)
        self.assertIsInstance(body["message"], str)
        self.assertTrue(body["message"].strip(), "the message is empty")
        self.assertIsInstance(body["refused"], list)
        if word == "ok":
            self.assertIsInstance(body["materials"], list)
            self.assertIsInstance(body["library_dir"], str)
            self.assertEqual(body["unit_system"], UNIT_SYSTEM)
            self.assertEqual(body["refused"], [])
        elif word == "library_error":
            self.assertIsNone(body["materials"], "library_error gives no list, never a shorter one")
            self.assertIsNone(body["unit_system"])
            self.assertIsInstance(body["library_dir"], str)
        else:
            self.assertEqual((body["materials"], body["unit_system"], body["library_dir"], body["refused"]),
                             (None, None, None, []))

    def walks(self, workspace, library=None) -> dict:
        """The manifests a call must leave equal: the WHOLE workspace, the SHIPPED library folder,
        and the library folder of the row (a copy's, or a patched one) when it has one."""
        found = {"workspace": fixture.manifest(workspace), "shipped library": fixture.manifest(LIBRARY)}
        if library is not None:
            found["library of the row"] = fixture.manifest(library)
        return found

    # ---- door D ----
    def door(self, workspace, words, code: int, word: str, root: Path = ROOT, library=None) -> dict:
        """The body of the real child process `python cli.py materials <words>` of the tree at root:
        the manifests are equal around the call, the exit code is asserted first, then the one
        object, then what holds in every body. stdout and stderr are kept in self.out, self.err."""
        before = self.walks(workspace, library)
        done = cases.start(workspace, cases.FEA, ["materials", *words], root=root)
        after = self.walks(workspace, library)
        self.out = done.stdout.decode("utf-8", "replace")
        self.err = done.stderr.decode("utf-8", "replace")
        self.assertEqual(done.returncode, code, f"exit code of fea materials {' '.join(words)}\n"
                                                f"stdout: {self.out[:800]}\nstderr: {self.err[-800:]}")
        self.assertEqual(after, before, f"fea materials {' '.join(words)} changed a file")
        self.assertNotIn("Traceback", self.err)
        self.assertNotIn("Traceback", self.out)
        body = self.one_object(self.out)
        self.check_body(body, code, word)
        return body

    def d0_body(self) -> dict:
        """The ok body of `fea materials --json` on workspace W: asserted by the test that reads it
        first, then kept."""
        if FX.body is None:
            FX.body = self.door(FX.workspace, ["--json"], 0, "ok")
        return FX.body

    # ---- the content rows, on any ok body (door D, or `data` of a tool door) ----
    def material(self, body: dict, name: str) -> dict:
        self.assertIsInstance(body.get("materials"), list, "the body has no list of materials")
        found = [entry for entry in body["materials"] if isinstance(entry, dict) and entry.get("name") == name]
        self.assertEqual(len(found), 1, f"the material {name} stands {len(found)} times in the body")
        return found[0]

    def check_s8n(self, body: dict) -> None:
        self.assertIsInstance(body.get("materials"), list, "the body has no list of materials")
        names = [entry.get("name") if isinstance(entry, dict) else None for entry in body["materials"]]
        self.assertEqual(names, own_listing())
        self.assertEqual(own_listing(), NAMES)
        self.assertEqual(len(names), 6)
        self.assertEqual(len(set(names)), 6)

    def check_s8v(self, body: dict) -> None:
        for name in NAMES:
            entry, own = self.material(body, name), own_read(name)
            for key, expected in zip(VALUE_KEYS, TABLE_M[name]):
                self.assertIn(key, entry, name)
                self.assertIn(type(entry[key]), (int, float), f"{name}.{key} is no JSON number: {entry[key]!r}")
                self.assertEqual(entry[key], own[key], f"{name}.{key} against the file")
                self.assertEqual(entry[key], expected, f"{name}.{key} against Table M")
        soft = self.material(body, "benchmark_soft")["poissons_ratio"]
        self.assertIn(type(soft), (int, float))
        self.assertEqual(soft, 0.0)

    def check_s8s(self, body: dict) -> None:
        ss304 = self.material(body, "ss304")
        for key in VALUE_KEYS:
            self.assertIn(key, ss304)
        self.assertEqual(ss304["youngs_modulus"], 193000)
        self.assertEqual(ss304["poissons_ratio"], 0.29)
        self.assertEqual(ss304["density"], 7.9e-9)

    def check_s8u(self, body: dict) -> None:
        self.assertEqual(body["unit_system"], "mm-N-MPa-t")
        for name in NAMES:
            self.assertEqual(own_read(name)["unit_system"], body["unit_system"], name)

    def check_s8w(self, body: dict) -> None:
        for name in NAMES:
            self.assertEqual(self.material(body, name), own_read(name), name)
        self.assertEqual(body["library_dir"], str(LIBRARY))
        self.assertTrue(Path(body["library_dir"]).is_absolute())
        self.assertEqual(body["refused"], [])
        self.assertEqual(body["message"], "6 material(s) in the library")

    # ---- the library-fault rows ----
    def check_fault(self, body: dict, entries: list, total: int) -> list:
        """What rows L1 to L4 ask of a library_error body (check_body has asserted materials null
        and unit_system null). entries = [(stem, file name)] in listing order. Returns the error
        texts. self.out and self.err are the stdout and stderr of the call."""
        refused = body["refused"]
        self.assertEqual(len(refused), len(entries), refused)
        for entry, (stem, file_name) in zip(refused, entries):
            self.assertIsInstance(entry, dict)
            self.assertEqual(list(entry), REFUSED_KEYS)
            self.assertEqual((entry["name"], entry["file"]), (stem, file_name))
            self.assertIsInstance(entry["error"], str)
            self.assertTrue(entry["error"].strip())
            self.assertIn(stem, body["message"])
        self.assertIn(f"{len(entries)} of {total}", body["message"])
        self.assertNotIn("youngs_modulus", self.out)
        self.assertNotIn("Traceback", self.out)
        self.assertNotIn("Traceback", self.err)
        return [entry["error"] for entry in refused]

    def check_l1(self, body: dict) -> None:
        (error,) = self.check_fault(body, [("broken_text", "broken_text.json")], 7)
        self.assertTrue(error.startswith("PipelineError: "), error)
        self.assertIn("is not valid JSON", error)

    def check_l2(self, body: dict) -> None:
        (error,) = self.check_fault(body, [("ss304_copy", "ss304_copy.json")], 7)
        self.assertTrue(error.startswith("PipelineError: "), error)
        self.assertIn("does not match its filename", error)


class DoorD(_Rows):
    """Rows D0, S8n, S8v, S8s, S8u, S8w, E1 (door D) and X1 to X6: the command as a real child
    process on the shipped tree; nothing is changed."""

    def test_d0(self):
        body = self.door(FX.workspace, ["--json"], 0, "ok")
        FX.body = body
        self.assertEqual(body["status"], "ok")
        self.assertEqual(list(body), KEYS)

    def test_s8n(self):
        self.check_s8n(self.d0_body())

    def test_s8v(self):
        self.check_s8v(self.d0_body())

    def test_s8s(self):
        self.check_s8s(self.d0_body())

    def test_s8u(self):
        self.check_s8u(self.d0_body())

    def test_s8w(self):
        self.check_s8w(self.d0_body())

    def test_e1_door(self):
        """The EMPTY workspace: the answer needs no project (no geometry, mesh or run exists)."""
        body = self.door(FX.empty, ["--json"], 0, "ok")
        self.check_s8n(body)
        self.check_s8v(body)
        self.assertEqual(body, self.d0_body())

    def test_x1(self):
        for words in (["extra", "--json"], ["--json", "extra"], ["extra"]):
            with self.subTest(words=words):
                body = self.door(FX.workspace, words, 2, "usage_error")
                for part in ("no word is taken", "'extra'", "Usage: fea materials --json"):
                    self.assertIn(part, body["message"])
                self.assertIsNone(body["materials"])
                self.assertNotIn("youngs_modulus", self.out)

    def test_x2(self):
        body = self.door(FX.workspace, [], 2, "usage_error")
        self.assertIn("--json is required", body["message"])
        self.assertNotIn("youngs_modulus", self.out)

    def test_x3(self):
        body = self.door(FX.workspace, ["--jsn"], 2, "usage_error")
        self.assertIn("unknown option '--jsn'", body["message"])

    def test_x4(self):
        """A plain word AND an unknown option: the option rule answers before the plain-word rule."""
        body = self.door(FX.workspace, ["extra", "--jsn"], 2, "usage_error")
        self.assertIn("unknown option '--jsn'", body["message"])

    def test_x5(self):
        """`--json` given twice."""
        body = self.door(FX.workspace, ["--json", "--json"], 0, "ok")
        self.assertIsInstance(body["materials"], list)
        self.assertEqual(len(body["materials"]), 6)

    def test_x6(self):
        """Two plain words: the count and the words "were given"."""
        body = self.door(FX.workspace, ["a", "b", "--json"], 2, "usage_error")
        self.assertIn("no word is taken, 2 were given ('a', 'b')", body["message"])


class Unit(_Rows):
    """Rows L1 to L4 and Z1 as unit rows (material_loader.LIBRARY_DIR patched to a temporary
    folder), EN and G1: cli.main called in process with the words of D0, stdout and stderr captured."""

    def main_call(self, words) -> int:
        """The code cli.main(words) returns; stdout and stderr are kept in self.out, self.err. A
        raise out of cli.main is a FAILED ASSERTION, not an error of the test."""
        import cli
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(list(words))
        except (Exception, SystemExit) as error:
            self.fail(f"cli.main raised {type(error).__name__}: {error}")
        self.out, self.err = out.getvalue(), err.getvalue()
        return code

    def faulty_library(self, added: dict) -> Path:
        """A temporary folder that holds byte copies of the six shipped files plus the added file(s)."""
        FX.count += 1
        folder = FX.scratch / f"library_{FX.count}"
        folder.mkdir()
        for name in NAMES:
            shutil.copyfile(LIBRARY / f"{name}.json", folder / f"{name}.json")
        for file_name, data in added.items():
            (folder / file_name).write_bytes(data)
        return folder

    def library_call(self, library_dir: Path, walked: Path, code: int, word: str) -> dict:
        """The body of cli.main(D0 words) with material_loader.LIBRARY_DIR patched to library_dir:
        the SHIPPED library and the folder `walked` are equal around the call, the code is
        asserted first, then the one object."""
        from core.materials import material_loader
        before = (fixture.manifest(LIBRARY), fixture.manifest(walked))
        with mock.patch.object(material_loader, "LIBRARY_DIR", library_dir):
            got = self.main_call(D0_WORDS)
        self.assertEqual((fixture.manifest(LIBRARY), fixture.manifest(walked)), before, "the call changed a library folder")
        self.assertEqual(got, code, f"stdout: {self.out[:800]}\nstderr: {self.err[-800:]}")
        body = self.one_object(self.out)
        self.check_body(body, code, word)
        return body

    def fault_body(self, added: dict) -> dict:
        folder = self.faulty_library(added)
        body = self.library_call(folder, folder, 1, "library_error")
        self.assertEqual(body["library_dir"], str(folder))
        return body

    def test_l1u(self):
        self.check_l1(self.fault_body(BROKEN_TEXT))

    def test_l2u(self):
        self.check_l2(self.fault_body(ss304_copy()))

    def test_l3au(self):
        (error,) = self.check_fault(self.fault_body(SEVEN), [("seven", "seven.json")], 7)
        self.assertTrue(error.startswith("TypeError: "), error)

    def test_l3bu(self):
        """The class word of `error` is reported by the build, not gated here: any exception class
        of the loader gives library_error."""
        self.check_fault(self.fault_body(NOT_UTF8), [("not_utf8", "not_utf8.json")], 7)

    def test_l4u(self):
        errors = self.check_fault(self.fault_body({**BROKEN_TEXT, **ss304_copy()}),
                                  [("broken_text", "broken_text.json"), ("ss304_copy", "ss304_copy.json")], 8)
        self.assertEqual(len(errors), 2)

    def zero_names(self, library_dir: Path, walked: Path) -> None:
        """Row Z1: the loader lists no name. Never ok with an empty list."""
        body = self.library_call(library_dir, walked, 1, "library_error")
        self.assertIsNone(body["materials"])
        self.assertEqual(body["refused"], [])
        self.assertIn("holds no material file", body["message"])
        self.assertEqual(body["library_dir"], str(library_dir))

    def z1_folder(self) -> Path:
        FX.count += 1
        folder = FX.scratch / f"z1_{FX.count}"
        folder.mkdir()
        return folder

    def test_z1a(self):
        """An EMPTY folder."""
        folder = self.z1_folder()
        self.zero_names(folder, folder)

    def test_z1b(self):
        """A path that does not exist."""
        folder = self.z1_folder()
        self.zero_names(folder / "no_such_folder", folder)

    def test_z1c(self):
        """A path that is a FILE (what the listing gives for it was measured on Python 3.12 only)."""
        folder = self.z1_folder()
        (folder / "a_file").write_text("no folder\n", encoding="utf-8")
        self.zero_names(folder / "a_file", folder)

    def test_z1d(self):
        """A folder that HOLDS a material file (a byte copy of ss304.json) and cannot be listed
        (mode 000). The skip is decided by a probe BEFORE cli.main is called, never by the
        command's answer: the row is skipped only when os.listdir of the mode-000 folder does not
        raise. The folder's manifest is taken before the mode is set to 000 and after the mode is
        restored (the walk of a folder that cannot be listed finds nothing); the shipped library's
        manifest is taken around the call. The mode is restored by the clean-up too, so also when
        the test fails."""
        from core.materials import material_loader
        folder = self.z1_folder()
        source = LIBRARY / "ss304.json"
        shutil.copyfile(source, folder / "ss304.json")
        self.assertEqual((folder / "ss304.json").read_bytes(), source.read_bytes())
        mode = folder.stat().st_mode & 0o7777
        folder_before = fixture.manifest(folder)
        self.assertEqual(list(folder_before), ["ss304.json"], "the row's folder before the mode is 000")
        self.addCleanup(os.chmod, folder, mode)
        # WINDOWS-UNTESTED [W-053]: on Windows os.chmod(folder, 0) does not make a folder unlistable, so os.listdir does not raise and the probe below skips the row there | RISK: LOW | VERIFY: a Windows run of this test reports it as skipped with the probe's reason, not failed, and no test of this file is skipped on macOS or Linux as a user that is not root
        os.chmod(folder, 0)
        try:
            os.listdir(folder)
        except OSError:
            pass
        else:
            self.skipTest("this process can still list a folder of mode 000 (root, or a system without "
                          "these modes): the state of row Z1d cannot be made here")
        shipped_before = fixture.manifest(LIBRARY)
        with mock.patch.object(material_loader, "LIBRARY_DIR", folder):
            got = self.main_call(D0_WORDS)
        shipped_after = fixture.manifest(LIBRARY)
        os.chmod(folder, mode)
        folder_after = fixture.manifest(folder)
        self.assertEqual(shipped_after, shipped_before, "the call changed the shipped library")
        self.assertEqual(folder_after, folder_before, "the call changed the row's folder")
        self.assertEqual(got, 1, f"stdout: {self.out[:800]}\nstderr: {self.err[-800:]}")
        body = self.one_object(self.out)
        self.check_body(body, 1, "library_error")
        self.assertIsNone(body["materials"])
        self.assertEqual(body["refused"], [])
        self.assertIn("holds no material file", body["message"])
        self.assertIn("cannot be listed", body["message"])
        self.assertEqual(body["library_dir"], str(folder))

    def test_en(self):
        """The outer net: the loader's listing raises."""
        from core.materials import material_loader
        before = fixture.manifest(LIBRARY)
        with mock.patch.object(material_loader, "available_materials", side_effect=RuntimeError("boom")):
            code = self.main_call(D0_WORDS)
        self.assertEqual(fixture.manifest(LIBRARY), before)
        self.assertEqual(code, 1, self.out[:800])
        body = self.one_object(self.out)
        self.check_body(body, 1, "error")
        self.assertEqual(body["message"], "RuntimeError: boom")
        self.assertIsNone(body["materials"])

    def test_g1(self):
        """The stdout guard: a print of the loader does not reach stdout."""
        from core.materials import material_loader
        real = material_loader.load_material

        def noisy(name):
            print(NOISE)
            return real(name)

        before = fixture.manifest(LIBRARY)
        with mock.patch.object(material_loader, "load_material", noisy):
            code = self.main_call(D0_WORDS)
        self.assertEqual(fixture.manifest(LIBRARY), before)
        self.assertNotIn(NOISE, self.out)
        self.assertEqual(code, 0, self.out[:800])
        body = self.one_object(self.out)
        self.check_body(body, 0, "ok")
        # the patched loader WAS called (the row can fail): its print went to stderr
        self.assertIn(NOISE, self.err)


class _ToolRows(_Rows):
    """What the rows of the two tool doors share."""

    def envelope_of(self, result) -> dict:
        answer = getattr(result, "structuredContent", None)
        self.assertIsInstance(answer, dict, f"the tool answered no envelope: {str(result)[:800]}")
        self.assertEqual(list(answer), ENVELOPE_KEYS)
        self.assertNotIn("Traceback", json.dumps(answer))
        return answer

    def inproc(self, workspace, arguments: dict) -> tuple:
        """(the protocol result, the launch calls the spy saw) of door (i) bound to `workspace`. The
        manifests of the whole workspace and of the shipped library are equal around the call; a
        raise out of the call is a FAILED ASSERTION."""
        server = build_server()
        before = self.walks(workspace)
        try:
            with mock.patch.dict(os.environ, {"FEA_WORKSPACE": str(workspace)}), gm22b.launch_spy() as launches:
                result = asyncio.run(asyncio.wait_for(server.call_tool(TOOL, arguments), fixture.CALL_LIMIT))
        except Exception as error:
            self.fail(f"call_tool({TOOL!r}) raised {type(error).__name__}: {error}")
        self.assertEqual(self.walks(workspace), before, "the tool call changed a file")
        return result, launches

    def stdio(self, session, workspace, arguments: dict, library=None):
        """The protocol result of door (ii) through the open session; the manifests are equal
        around the call."""
        before = self.walks(workspace, library)
        try:
            result = session.call(TOOL, arguments)
        except Exception as error:
            self.fail(f"the stdio call of {TOOL!r} raised {type(error).__name__}: {error}")
        self.assertEqual(self.walks(workspace, library), before, "the tool call changed a file")
        return result

    def ok_data(self, result) -> dict:
        """`data` of an envelope that must say ok / exit 0 (row T1): the envelope's own words are
        asserted BEFORE its data is read; paths holds the library folder and nothing else."""
        answer = self.envelope_of(result)
        self.assertEqual((answer["ok"], answer["status"], answer["exit_code"]), (True, "ok", 0),
                         answer["summary"] + "\n" + answer["stdout_tail"][-1500:])
        self.assertIs(result.isError, False)
        data = answer["data"]
        self.assertIsInstance(data, dict)
        self.check_body(data, 0, "ok")
        self.assertEqual(answer["paths"], {"library_dir": data["library_dir"]})
        return data

    def refused_row(self, result, name: str) -> None:
        """Rows F8a and F8b: refused before any process, data {} exactly, the runner's own
        unknown-parameter sentence with the COMMAND id, and no value of the library in the answer."""
        answer = self.envelope_of(result)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("refused", False, None), answer)
        self.assertEqual(answer["data"], {})
        self.assertIs(result.isError, True)
        for words in (f"unknown parameter '{name}'", "materials takes: no parameter"):
            self.assertIn(words, answer["summary"])
        self.assertNotIn("youngs_modulus", json.dumps(answer))


class ToolDoor(_ToolRows):
    """Rows T1, T2, E1 (door (i)), F8a and F8b: the MCP tool list_materials on the shipped tree."""

    session = None

    def shared_session(self):
        """ONE real `python -m mcp_server` stdio session on workspace W, opened by the first row
        that needs it (not in the class set-up) and closed with the class."""
        cls = type(self)
        if cls.session is None:
            cls.session = fixture.StdioSession(FX.workspace, FX.scratch / "gm22e_stdio_stderr.txt")
            cls.addClassCleanup(cls.session.close)
        return cls.session

    def at_stdio(self, arguments: dict):
        session = self.shared_session()
        result = self.stdio(session, FX.workspace, arguments)
        self.assertNotIn("Traceback", session.stderr())
        return result

    def test_t1(self):
        result, launches = self.inproc(FX.workspace, {})
        self.assertEqual(len(launches), 1)
        data = self.ok_data(result)
        self.assertEqual(data, self.d0_body())
        for check in (self.check_s8n, self.check_s8v, self.check_s8s, self.check_s8u, self.check_s8w):
            check(data)

    def test_t2(self):
        data = self.ok_data(self.at_stdio({}))
        self.assertEqual(data, self.d0_body())
        for check in (self.check_s8n, self.check_s8v, self.check_s8s, self.check_s8u, self.check_s8w):
            check(data)

    def test_e1_tool(self):
        """The EMPTY workspace through door (i): the answer needs no project."""
        result, launches = self.inproc(FX.empty, {})
        self.assertEqual(len(launches), 1)
        data = self.ok_data(result)
        self.check_s8n(data)
        self.check_s8v(data)
        self.assertEqual(data, self.d0_body())

    def test_f8a_inproc(self):
        result, launches = self.inproc(FX.workspace, {"name": "ss304"})
        self.assertEqual(len(launches), 0, "a process was started for an unknown argument")
        self.refused_row(result, "name")

    def test_f8a_stdio(self):
        self.refused_row(self.at_stdio({"name": "ss304"}), "name")

    def test_f8b_inproc(self):
        result, launches = self.inproc(FX.workspace, {"workspace": str(FX.workspace)})
        self.assertEqual(len(launches), 0, "a process was started for an unknown argument")
        self.refused_row(result, "workspace")

    def test_f8b_stdio(self):
        self.refused_row(self.at_stdio({"workspace": str(FX.workspace)}), "workspace")


class Surface(_ToolRows):
    """Rows U2, U4, U7 and U7d: the coverage entry, the tool list at both doors, the schema
    docstring of cli.materials_json and the tool's description."""

    def test_u2(self):
        import cli
        table = coverage.load()
        self.assertIn("materials", table)
        entry = table["materials"]
        self.assertEqual(entry["tool"], TOOL)
        self.assertIs(entry["writes"], False)
        self.assertEqual(entry["parameters"], {})
        self.assertEqual(entry["argv"], ["materials", "--json"])
        self.assertEqual((entry["entry"], entry["module"], entry["exclusive"]), ("cli", None, []))
        self.assertEqual(entry["body"], {"command": "materials", "status_key": "status", "exit_code_key": "exit_code"})
        self.assertEqual(entry["path_keys"], ["library_dir"])
        self.assertEqual(entry["statuses"], {
            "ok": {"exit_code": 0, "envelope": "ok"},
            "library_error": {"exit_code": 1, "envelope": "error"},
            "usage_error": {"exit_code": 2, "envelope": "error"},
            "error": {"exit_code": 1, "envelope": "error"}})
        codes = getattr(cli, "MATERIALS_EXIT_CODES", None)
        self.assertIsInstance(codes, dict, "cli has no table MATERIALS_EXIT_CODES")
        self.assertEqual({word: spec["exit_code"] for word, spec in entry["statuses"].items()}, dict(codes))
        self.assertEqual(dict(codes), STATUS_WORDS)

    def own_schema(self, listed) -> dict:
        own = [tool for tool in listed if tool.name == TOOL]
        self.assertEqual(len(own), 1, f"{TOOL} is listed {len(own)} times")
        return own[0].inputSchema

    def test_u4(self):
        expected = [*TOOLS_BEFORE, TOOL, "new_project", "setup_run", "mesh_run", "render_report",
                    "start_run", "run_status", "stop_run",
                    "copy_run", "rename_run", "rename_project", "edit_run", "untag", "start_convergence_study",
                    "render_picture",     # GM.20.2.c1
                    "start_determinism_check"]     # GM.20.2.c
        listed = asyncio.run(build_server().list_tools())
        self.assertEqual([tool.name for tool in listed], expected)
        self.assertEqual(self.own_schema(listed), NO_INPUT_SCHEMA)
        session = fixture.StdioSession(FX.workspace, FX.scratch / "gm22e_u4_stderr.txt")
        try:
            at_stdio = session.list_tools()
        finally:
            stderr = session.close()
        self.assertEqual([tool.name for tool in at_stdio], expected)
        self.assertEqual(self.own_schema(at_stdio), NO_INPUT_SCHEMA)
        self.assertNotIn("Traceback", stderr)

    def test_u7(self):
        import cli
        from core.materials import material_loader
        function = getattr(cli, "materials_json", None)
        self.assertIsNotNone(function, "cli has no function materials_json")
        doc = function.__doc__
        self.assertIsInstance(doc, str)
        lines = [line.strip() for line in doc.splitlines()]
        flat = " ".join(doc.split())
        # The nine keys of every body: each stands at the START of exactly one schema line (the
        # key, then at least two blanks, then its meaning).
        for key in KEYS:
            own = [line for line in lines if line.startswith(key + "  ")]
            self.assertEqual(len(own), 1, f"{len(own)} schema lines of the docstring define the key {key!r}: {own}")
        for word in STATUS_WORDS:
            self.assertIn(f'"{word}"', doc)
        # The three keys of a refused entry: the ONE literal line.
        self.assertEqual(lines.count(REFUSED_LINE), 1, "the schema line of a refused entry's keys")
        # The keys of ONE material object: the loader's required fields (each named, and the one
        # line that lists them), density and plasticity.
        for name in material_loader.REQUIRED_FIELDS:
            self.assertIn(name, doc)
        self.assertEqual(lines.count(", ".join(material_loader.REQUIRED_FIELDS)), 1,
                         "the schema line of the keys every material object has")
        for word in ("density", "plasticity", "in MPa", "t/mm3", "density can be absent"):
            self.assertIn(word, flat)
        # The meanings (a) to (e), each by words of its own.
        for words in ("creates, changes or deletes no file",                       # (a)
                      "does NOT say that the numbers are right",                   # (b)
                      "The stdout guard covers what Python code prints through sys.stdout",   # (c)
                      "Other cases: not listed",
                      "So youngs_modulus is in MPa and density is in t/mm3",       # (d)
                      "NAMED LIMIT, not mended"):                                  # (e)
            self.assertIn(words, flat)

    def test_u7d(self):
        self.assertIn(TOOL, tools.DESCRIPTIONS)
        flat = " ".join(tools.DESCRIPTIONS[TOOL].split())
        for words in ("in MPa", "t/mm3", "density can be absent"):
            self.assertIn(words, flat)


class OnACopy(_ToolRows):
    """Rows L1, L2 and K8 as real child processes: ONE copy of the pipeline folder, made by the test
    in its temporary folder (without .venv, .git, __pycache__ and tests); the child is the running
    interpreter with `cli.py materials --json` of the COPY, working directory = the copy. In a copy
    the loader takes the library beside its own file. Each test puts the copy's library into its
    OWN state at its start; none relies on the order of the tests."""

    @classmethod
    def setUpClass(cls):
        cls.copy = FX.scratch / "pipeline_copy"
        shutil.copytree(ROOT, cls.copy, ignore=shutil.ignore_patterns(*COPY_IGNORE))
        cls.library = cls.copy / "core" / "materials" / "library"

    def set_library(self, added: dict) -> None:
        """The copy's library = the six shipped files, byte for byte, plus exactly the added file(s)."""
        for path in sorted(self.library.iterdir()):
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        for name in NAMES:
            shutil.copyfile(LIBRARY / f"{name}.json", self.library / f"{name}.json")
        for file_name, data in added.items():
            (self.library / file_name).write_bytes(data)

    def child(self, added: dict) -> dict:
        self.set_library(added)
        body = self.door(FX.workspace, ["--json"], 1, "library_error", root=self.copy, library=self.library)
        self.assertTrue(Path(body["library_dir"]).samefile(self.library), body["library_dir"])
        return body

    def test_l1(self):
        self.check_l1(self.child(BROKEN_TEXT))

    def test_l2(self):
        self.check_l2(self.child(ss304_copy()))

    def test_k8(self):
        """The agent's door on the copy: a `python -m mcp_server` stdio session started IN the copy
        (working directory = the copy) serves the copy's tree, whose library holds broken_text.json."""
        self.set_library(BROKEN_TEXT)
        session = fixture.StdioSession(FX.workspace, FX.scratch / "gm22e_k8_stderr.txt", cwd=self.copy)
        try:
            result = self.stdio(session, FX.workspace, {}, library=self.library)
        finally:
            stderr = session.close()
        self.assertNotIn("Traceback", stderr)
        answer = self.envelope_of(result)
        self.assertEqual((answer["status"], answer["ok"], answer["exit_code"]), ("error", False, 1), answer)
        self.assertIs(result.isError, True)
        data = answer["data"]
        self.assertIsInstance(data, dict)
        self.assertEqual(data.get("status"), "library_error", data)
        self.assertIn("materials", data)
        self.assertIsNone(data["materials"])
        self.assertIsInstance(data.get("refused"), list)
        self.assertEqual(len(data["refused"]), 1, data["refused"])
        self.assertIsInstance(data["refused"][0], dict)
        self.assertEqual(data["refused"][0].get("name"), "broken_text")


if __name__ == "__main__":
    unittest.main()
