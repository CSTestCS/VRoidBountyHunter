@echo off
rem One-click setup for Windows: makes a private Python environment and installs vroidbh.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -c "import sys; sys.exit(sys.version_info < (3,9))" 2>nul || (
  echo Python 3.9 or newer is required. Get it from https://www.python.org/downloads/ and tick "Add to PATH".
  pause & exit /b 1)
if not exist .venv %PY% -m venv .venv || (pause & exit /b 1)
.venv\Scripts\python -m pip install --quiet --upgrade pip
.venv\Scripts\python -m pip install --quiet . || (pause & exit /b 1)
echo.
echo Installed. Drag a .vrm file onto "VRoid Bounty Hunter.bat" to use it.
pause
