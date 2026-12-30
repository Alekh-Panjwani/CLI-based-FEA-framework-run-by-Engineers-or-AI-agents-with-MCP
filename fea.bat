@echo off
REM fea.bat - Windows entry point for the FEA pipeline.
REM
REM WRITTEN TO SPEC, NOT TESTED - no Windows machine has been available to
REM verify this script. See 05_ENVIRONMENT_AND_QUIRKS.txt.
REM
REM Mirrors the macOS `fea` launcher: calls the project's own venv Python
REM interpreter directly (no "activate" step), so there is no way to
REM accidentally run against the wrong Python.
REM
REM Usage, from the project root:
REM     fea.bat [args...]
REM     .\fea.bat [args...]
REM WINDOWS-VERIFIED [W-001] 2026-10-01

setlocal

set "ROOT=%~dp0"
set "VENV_PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo No virtual environment at %ROOT%.venv 1>&2
    echo Create it with:  python -m venv .venv ^&^& .venv\Scripts\pip install -r Docs_README\How_to_setup\requirements.txt 1>&2
    exit /b 1
)

"%VENV_PYTHON%" "%ROOT%cli.py" %*
