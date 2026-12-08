@echo off
rem One-time setup on Windows: creates a private Python environment and installs findme.
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Install Python 3.10 or newer from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^), then run this file again.
  pause
  exit /b 1
)
if not exist .venv (
  echo Creating the Python environment...
  py -3 -m venv .venv || goto :fail
)
echo Installing findme and its dependencies ^(a few minutes the first time^)...
.venv\Scripts\python -m pip install --upgrade pip >nul
.venv\Scripts\python -m pip install . || goto :fail
echo.
echo Done. Double-click findme.bat to start.
pause
exit /b 0
:fail
echo.
echo Installation failed. Scroll up for the error.
pause
exit /b 1
