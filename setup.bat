@echo off
REM  HistoryLator on Windows. Double-click this file.
REM
REM  It sets everything up the first time and starts the website. Safe to run
REM  again any time: it only does the work that is still missing, so this is
REM  also how you start it every day.
setlocal enabledelayedexpansion
cd /d "%~dp0"
title HistoryLator

set "PORT=8765"
if not "%~1"=="" set "PORT=%~1"
set "VENV=.venv"

echo.
echo   HistoryLator
echo   ============
echo.

REM --- 1. Find Python -------------------------------------------------------
REM  The py launcher ships with the official installer and is the reliable way
REM  to ask for a version. Plain python.exe is the fallback, and on Windows
REM  that name is often a stub from the Microsoft Store that opens the Store
REM  instead of running anything, which is why both are version-checked rather
REM  than just looked for.
set "PY="
py -3 -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys; raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo   Python 3.10 or newer is needed and was not found.
  echo.
  echo   The quickest way, if you have winget:
  echo       winget install Python.Python.3.12
  echo.
  echo   Otherwise get it from https://www.python.org/downloads/
  echo   and TICK "Add python.exe to PATH" on the first screen.
  echo.
  echo   Then run this file again.
  goto :fail
)
REM  Written to a file and read back, rather than captured with a for loop.
REM  A for loop ends its command at the first single quote or bracket inside
REM  it, and a Python one-liner is full of both; two of them silently produced
REM  nothing here before this was changed.
%PY% -c "import sys;print(sys.version.split()[0])" > "%TEMP%\hl-version.txt" 2>nul
set "PYVER="
if exist "%TEMP%\hl-version.txt" set /p PYVER=<"%TEMP%\hl-version.txt"
del "%TEMP%\hl-version.txt" >nul 2>&1
echo   Python !PYVER! found.

REM --- 2. Its own private folder of parts -----------------------------------
set "VPY=%VENV%\Scripts\python.exe"
if not exist "%VPY%" (
  echo   Setting up for the first time. This takes a minute and happens once.
  %PY% -m venv "%VENV%"
  if errorlevel 1 (
    echo.
    echo   Could not create the %VENV% folder. If this project sits in OneDrive
    echo   or in Program Files, move it somewhere like C:\HistoryLator and
    echo   run this again.
    goto :fail
  )
)
if not exist "%VPY%" (
  echo   Python made no %VPY%. Reinstall Python and run this again.
  goto :fail
)

REM --- 3. Install, but only when the list of parts has changed --------------
REM  Compared by the contents of pyproject.toml, which is where that list
REM  lives, and not by its timestamp. Windows reports timestamps only to the
REM  minute, so a pull and a run inside the same minute looked unchanged and
REM  the install was skipped exactly when it was needed. A hash also does not
REM  fire when a file has merely been touched.
set "STAMP=%VENV%\installed.txt"
set "NOW="
%PY% -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('pyproject.toml').read_bytes()).hexdigest())" > "%VENV%\hash.txt" 2>nul
if exist "%VENV%\hash.txt" set /p NOW=<"%VENV%\hash.txt"
del "%VENV%\hash.txt" >nul 2>&1
set "THEN="
if exist "%STAMP%" set /p THEN=<"%STAMP%"
REM  No hash means the check itself failed. Install anyway: installing when it
REM  was not needed costs a minute, and skipping when it was needed leaves a
REM  half-built folder that fails later with nothing pointing back to here.
if not defined NOW set "NOW=unknown-%RANDOM%"
if not "!NOW!"=="!THEN!" (
  echo   Installing what it needs...
  "%VPY%" -m pip install --quiet --upgrade pip
  "%VPY%" -m pip install --quiet -e .
  if errorlevel 1 (
    echo.
    echo   The install did not finish. The usual reason is no internet.
    goto :fail
  )
  > "%STAMP%" echo !NOW!
)

REM --- 4. The model weights, once -------------------------------------------
REM  16 MB from Zenodo, skipped when already here. Without it the recogniser
REM  has no model and every line comes back empty.
"%VPY%" -m historylator.cli fetch-models
if errorlevel 1 (
  echo.
  echo   Could not download the models. The website still works for
  echo   photographing and reading pages; transcription will not.
  echo.
)

REM --- 5. Say what is still missing, before a book is photographed ----------
REM  Never fatal. Capture and review are useful on a machine that will never
REM  run a model, and nothing is lost by photographing first.
"%VPY%" -m historylator.cli doctor > "%VENV%\doctor.txt" 2>&1
if errorlevel 1 (
  echo.
  echo   Some things transcription needs are missing:
  echo.
  type "%VENV%\doctor.txt"
  echo.
  echo   The website still works. Photograph pages now and transcribe
  echo   later; nothing is lost by scanning first.
  echo.
)

REM --- 6. Off we go ---------------------------------------------------------
echo.
echo   Starting. Your browser will open in a moment.
echo.
echo   Windows may ask whether to allow this through the firewall.
echo   Say yes for PRIVATE networks, so your phone can reach it.
echo   Leave public networks unticked.
echo.
start "" "http://localhost:%PORT%"
"%VPY%" -m historylator.cli serve --port %PORT%
if errorlevel 1 goto :fail

echo.
echo   Stopped. Everything typed was already saved.
pause
exit /b 0

:fail
echo.
echo   Stopped because of the problem above.
echo.
pause
exit /b 1
