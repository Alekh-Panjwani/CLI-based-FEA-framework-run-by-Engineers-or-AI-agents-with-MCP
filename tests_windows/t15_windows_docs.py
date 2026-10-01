"""T15 - W-020: the Windows setup documents say only what the code and the downloads confirm.

The documents docs/SETUP_HUMAN_WINDOWS.md, docs/SETUP_AGENT_WINDOWS.md and docs/WINDOWS_DESKTOP_CHECKLIST.md are plain
text, so nothing stops them from drifting away from the code. This test ties every checkable statement to its source:
  * every repository file named in them exists; every `fea <command>` they type is a command of cli.py --help;
    every CCX_ or GMSH_ environment variable they name is read by the code;
  * every error message they quote is present in the source code;
  * the pygccx wheel hash equals the one the workflow verifies; the CalculiX URL, zip hash and executable size are
    the ones the CI downloads (on Windows the downloaded zip and executable are checked directly);
  * the closed-form number and its 0.5 percent band are computed from the material file;
  * the section and file cross-references resolve; the list of what is NOT verified and the legend are present;
  * the documents are ASCII, and the pointers in README.md, USING.md, SETUP_HUMAN.md and SETUP_AGENT.md exist.
Every scanner is shown able to fail (CONTROL rows). A red row means a document is wrong or the download changed.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import IS_WINDOWS, ROOT, Recorder  # noqa: E402

rec = Recorder("t15_windows_docs", ["W-020"])

DOC_NAMES = ["SETUP_HUMAN_WINDOWS.md", "SETUP_AGENT_WINDOWS.md", "WINDOWS_DESKTOP_CHECKLIST.md"]
DOCS = {n: ROOT / "docs" / n for n in DOC_NAMES}
TEXT = {n: (p.read_text(encoding="utf-8") if p.is_file() else "") for n, p in DOCS.items()}
HUMAN, AGENT, CHECKLIST = TEXT[DOC_NAMES[0]], TEXT[DOC_NAMES[1]], TEXT[DOC_NAMES[2]]

CALCULIX_URL = "https://www.dhondt.de/calculix_2.23_4win.zip"
CALCULIX_ZIP_SHA = "87FC4E1721DF37370EC67D0A244BB14F9BF804B0A95DF49E2AE7369D30EC72E8"
CALCULIX_EXE_BYTES = 41861637
GMSH_DOC_VERSION = "4.15.2"


# ------------------------------------------------------------------ scanners (each has a CONTROL below)
PATH_TOKEN = re.compile(r"(?<![\w/\\:.$~<])((?:[A-Za-z_][\w\-]*[\\/])+[\w\-.]+\.(?:py|md|txt|bat|json|step|yml))")


def missing_paths(text: str) -> list:
    """Repository-relative file paths named in the text that do not exist."""
    bad = []
    for token in PATH_TOKEN.findall(text):
        rel = token.replace("\\", "/")
        if not (ROOT / rel).exists():
            bad.append(token)
    return sorted(set(bad))


def code_spans(text: str) -> list:
    spans = re.findall(r"`([^`\n]+)`", text)
    fenced = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
    for block in fenced:
        spans.extend(block.split("\n"))
    return spans


def typed_fea_words(text: str) -> set:
    words = set()
    for span in code_spans(text):
        for m in re.finditer(r"(?:^|[\s(])(?:\.\\)?fea(?:\.bat)?\s+([a-z]+)\b", span):
            words.add(m.group(1))
    return words


def env_names(text: str) -> set:
    return set(re.findall(r"\b(CCX_[A-Z_]+|GMSH_[A-Z_]+)\b", text))


def md_names(text: str) -> set:
    return set(re.findall(r"\b([A-Z][A-Z_]+\.md)\b", text))


def has_hash(text: str, digest: str) -> bool:
    return digest.lower() in text.lower()


def source_text() -> str:
    parts = []
    for p in ROOT.rglob("*"):
        if p.suffix in (".py", ".bat") and ".venv" not in p.parts and "tests_windows" not in p.parts and "out" not in p.parts and p.is_file():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    parts.append((ROOT / "fea").read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


# ------------------------------------------------------------------ CONTROLS
rec.control("missing_paths flags a file that does not exist", missing_paths("see `docs/no_such_file_here.txt` for more") == ["docs/no_such_file_here.txt"])
rec.control("missing_paths accepts a file that exists", missing_paths("see `docs/requirements.txt`") == [])
rec.control("missing_paths ignores a download path under $HOME", missing_paths("Get-FileHash $HOME\\Downloads\\something\\x.txt") == [])
rec.control("typed_fea_words finds a command typed in a code span", typed_fea_words("run `.\\fea.bat runn x` now") == {"runn"})
rec.control("typed_fea_words ignores prose that only mentions fea", typed_fea_words("the fea command opens a menu") == set())
rec.control("env_names finds a made-up variable", env_names("set CCX_NOPE=1") == {"CCX_NOPE"})
rec.control("has_hash rejects a changed hash", has_hash("abc123", "ABC124") is False)
rec.control("md_names finds a document name", md_names("see SETUP_HUMAN.md and USING.md") == {"SETUP_HUMAN.md", "USING.md"})

# ------------------------------------------------------------------ the files
for name in DOC_NAMES:
    p = DOCS[name]
    rec.check("%s exists and is ASCII-only" % name, p.is_file() and not any(ord(c) > 127 for c in TEXT[name]), "exists=%s" % p.is_file())

# ------------------------------------------------------------------ paths, commands, variables, documents
for name in DOC_NAMES:
    miss = missing_paths(TEXT[name])
    rec.check("%s: every repository file it names exists" % name, not miss, "missing: %s" % miss)

cmd_out = subprocess.run([sys.executable, str(ROOT / "cli.py"), "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT))
commands = set(re.findall(r"^\s+fea\s+([a-z]+)\b", cmd_out.stdout, re.M))
rec.check("cli.py --help prints the commands the documents rely on", cmd_out.returncode == 0 and {"list", "new", "run", "view", "tag", "setup", "converge"} <= commands, "rc=%s commands=%s" % (cmd_out.returncode, sorted(commands)))
for name in DOC_NAMES:
    words = typed_fea_words(TEXT[name])
    bad = sorted(w for w in words if w not in commands)
    rec.check("%s: every `fea <command>` it types is a command of cli.py" % name, not bad, "unknown: %s ; typed: %s" % (bad, sorted(words)))

SOURCE = source_text()
for name in DOC_NAMES:
    names = env_names(TEXT[name])
    bad = sorted(v for v in names if v not in SOURCE)
    rec.check("%s: every CCX_ and GMSH_ variable it names is read by the code" % name, not bad, "unknown: %s ; named: %s" % (bad, sorted(names)))

for name in DOC_NAMES:
    bad = sorted(m for m in md_names(TEXT[name]) if not ((ROOT / "docs" / m).is_file() or (ROOT / m).is_file()))
    rec.check("%s: every document it names exists" % name, not bad, "missing: %s" % bad)

# ------------------------------------------------------------------ quoted messages
MESSAGES = [
    "No CalculiX executable was found on PATH",
    "More than one different CalculiX executable was found on PATH",
    "This path was given explicitly",
    "is set to",
    "No virtual environment at",
    "Could not delete",
    "matched no ",
    "CalculiX exited with status",
]
absent_doc = [m for m in MESSAGES if m not in HUMAN]
absent_src = [m for m in MESSAGES if m not in SOURCE]
rec.control("a message that is not in the source is detected", ("This sentence is in no source file at all 9f3a" in SOURCE) is False)
rec.check("SETUP_HUMAN_WINDOWS.md quotes each error message that the troubleshooting table relies on", not absent_doc, "not in the document: %s" % absent_doc)
rec.check("each of those messages is present in the source code (so the document quotes real text)", not absent_src, "not in the source: %s" % absent_src)

# ------------------------------------------------------------------ hashes, URL, sizes
workflow = (ROOT / ".github" / "workflows" / "windows-ci.yml").read_text(encoding="utf-8")
m = re.search(r"EXPECTED_SHA256:\s*([0-9a-f]{64})", workflow)
pygccx_sha = m.group(1) if m else ""
rec.check("the workflow names the pygccx wheel hash", bool(pygccx_sha), "no EXPECTED_SHA256 line")
rec.check("both setup documents give the pygccx wheel hash that the workflow verifies", bool(pygccx_sha) and has_hash(HUMAN, pygccx_sha) and has_hash(AGENT, pygccx_sha), pygccx_sha)
rec.check("both setup documents give the CalculiX download URL, zip hash and (human document) executable size", CALCULIX_URL in HUMAN and CALCULIX_URL in AGENT and has_hash(HUMAN, CALCULIX_ZIP_SHA) and has_hash(AGENT, CALCULIX_ZIP_SHA) and str(CALCULIX_EXE_BYTES) in HUMAN, "")
rec.check("the workflow downloads that same URL pattern from dhondt.de (version 2.23 first)", "calculix_${v}_4win.zip" in workflow and 'foreach ($v in @("2.23"' in workflow, "")

zip_path = ROOT / "ccx_official" / "calculix.zip"
exe = os.environ.get("REAL_CCX_EXE", "").strip()
if IS_WINDOWS and zip_path.is_file():
    actual = hashlib.sha256(zip_path.read_bytes()).hexdigest().upper()
    rec.check("the CalculiX zip the CI just downloaded has the hash the documents give", actual == CALCULIX_ZIP_SHA, "downloaded %s ; documents %s (a mismatch means Dhondt published a new file: update the documents)" % (actual, CALCULIX_ZIP_SHA))
else:
    rec.info("downloaded CalculiX zip [skipped: not Windows or not downloaded]", "windows=%s zip present=%s" % (IS_WINDOWS, zip_path.is_file()))
if IS_WINDOWS and exe and Path(exe).is_file():
    rec.check("ccx_static.exe has the size the human document gives", Path(exe).stat().st_size == CALCULIX_EXE_BYTES, "size %d ; document %d" % (Path(exe).stat().st_size, CALCULIX_EXE_BYTES))
    rec.check("the executable is named ccx_static.exe (the name the documents tell people to use)", Path(exe).name.lower() == "ccx_static.exe", Path(exe).name)
else:
    rec.info("downloaded ccx_static.exe [skipped: not Windows or not downloaded]", "REAL_CCX_EXE=%r" % exe)

# ------------------------------------------------------------------ numbers
mat = json.loads((ROOT / "core" / "materials" / "library" / "ss304.json").read_text(encoding="utf-8"))
closed = 500.0 * 400.0 ** 3 / (3.0 * mat["youngs_modulus"] * (20.0 * 20.0 ** 3 / 12.0))
rec.check("the documents' closed-form tip deflection 4.14508 mm equals P*L^3/(3*E*I) from the material file", "4.14508" in HUMAN and "4.14508" in AGENT and "%.5f" % closed == "4.14508", "computed %.8f" % closed)
rec.check("the 0.5 percent band in the human document (4.124 to 4.166 mm) is computed from it", "%.3f" % (closed * 0.995) == "4.124" and "%.3f" % (closed * 1.005) == "4.166" and "4.124" in HUMAN and "4.166" in HUMAN, "%.4f %.4f" % (closed * 0.995, closed * 1.005))
rec.check("the project the documents solve exists with its STEP file, its run and the mesh fixture", (ROOT / "projects" / "beam_cantilever" / "geometry" / "beam_400x20x20.step").is_file() and (ROOT / "projects" / "beam_cantilever" / "runs" / "my_first_run" / "run_config.py").is_file() and (ROOT / "fixtures" / "mac_reference" / "mesh.msh").is_file(), "")
pip_gmsh = ""
try:
    import gmsh  # noqa: E402

    pip_gmsh = gmsh.__version__
except Exception as exc:  # noqa: BLE001
    pip_gmsh = "import failed: %r" % (exc,)
rec.info("Gmsh version of the Python package against the version the documents say was checked", "package %s ; documents %s" % (pip_gmsh, GMSH_DOC_VERSION))

# ------------------------------------------------------------------ structure
sections = set(re.findall(r"^## (\d+)\. ", HUMAN, re.M))
refs = set(re.findall(r"\bsection (\d+)\b", HUMAN))
rec.check("SETUP_HUMAN_WINDOWS.md: every 'section N' it mentions exists", refs <= sections and len(sections) >= 12, "sections=%s refs=%s" % (sorted(sections, key=int), sorted(refs, key=int)))
rec.check("SETUP_HUMAN_WINDOWS.md has the legend and the list of what is NOT verified", "[CI]" in HUMAN and "[not checked]" in HUMAN and "## 12. What has NOT been verified on Windows" in HUMAN, "")
rec.check("SETUP_AGENT_WINDOWS.md keeps the no-synthetic-input rule and the acceptance table", "synthetic input events" in AGENT and "Acceptance criteria" in AGENT, "")
items = set(re.findall(r"^\*\*D(\d+)\.", CHECKLIST, re.M))
rec.check("WINDOWS_DESKTOP_CHECKLIST.md has items D1 to D17 and names a register entry for each part", items == {str(i) for i in range(1, 18)} and "[W-020]" in CHECKLIST, "items=%s" % sorted(items, key=int))
register_ids = set(re.findall(r"\[(W-\d{3})", CHECKLIST))
rec.check("the checklist only cites register entries of the form W-nnn that exist in the series (W-001 to W-029)", all(1 <= int(i[2:]) <= 29 for i in register_ids), sorted(register_ids))

# ------------------------------------------------------------------ pointers
readme = (ROOT / "README.md").read_text(encoding="utf-8")
using = (ROOT / "docs" / "USING.md").read_text(encoding="utf-8")
sh = (ROOT / "docs" / "SETUP_HUMAN.md").read_text(encoding="utf-8")
sa = (ROOT / "docs" / "SETUP_AGENT.md").read_text(encoding="utf-8")
rec.check("README.md points to the Windows documents and the desktop checklist", "SETUP_HUMAN_WINDOWS.md" in readme and "SETUP_AGENT_WINDOWS.md" in readme and "WINDOWS_DESKTOP_CHECKLIST.md" in readme, "")
rec.check("USING.md has a Windows box for creating a project", ".\\fea.bat new my_part" in using and "SETUP_HUMAN_WINDOWS.md" in using, "")
rec.check("SETUP_HUMAN.md and SETUP_AGENT.md each point Windows users to their Windows version", "SETUP_HUMAN_WINDOWS.md" in sh and "SETUP_AGENT_WINDOWS.md" in sa, "")

sys.exit(rec.finish())
