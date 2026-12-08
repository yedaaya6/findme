@echo off
rem Starts the findme web page and opens it in your browser. Close this window to stop.
cd /d "%~dp0"
if not exist .venv\Scripts\findme.exe (
  echo findme is not installed yet: run install-windows.bat first.
  pause
  exit /b 1
)
.venv\Scripts\findme serve %*
pause
