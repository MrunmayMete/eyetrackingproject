@echo off
title AOI Analyzer
cd /d "%~dp0"

rem Find a working Python. The launcher 'py' is tried first because it is
rem installed with Python on Windows and works even when PATH is not set up.
set PY=
where py >nul 2>&1 && set PY=py
if not defined PY (
    where python >nul 2>&1 && set PY=python
)

if not defined PY (
    echo.
    echo   Python is not installed, or Windows cannot find it.
    echo.
    echo   1. Go to  https://www.python.org/downloads
    echo   2. Download and run the installer
    echo   3. On the FIRST installer screen, tick "Add python.exe to PATH"
    echo   4. Finish the install, then double-click this file again
    echo.
    pause
    exit /b 1
)

echo.
echo   Starting AOI Analyzer...
echo   Keep this window open while you work. Close it to stop.
echo.

%PY% web_server.py
if errorlevel 1 pause
