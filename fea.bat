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
REM WINDOWS-UNTESTED [W-001]: launcher uses %~dp0 root and .venv\Scripts\python.exe, has no errorlevel handling, and is LF-ended; never run in cmd.exe | RISK: HIGH | VERIFY: run fea.bat from cmd.exe and PowerShell in a folder path containing a space; menu starts, arguments pass through, missing-venv message shows, exit code propagates

setlocal

set "ROOT=%~dp0"
set "VENV_PYTHON=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo No virtual environment at %ROOT%.venv 1>&2
    echo Create it with:  python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt 1>&2
    exit /b 1
)

"%VENV_PYTHON%" "%ROOT%cli.py" %*
