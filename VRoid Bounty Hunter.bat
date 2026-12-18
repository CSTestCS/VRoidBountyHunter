@echo off
rem Drag your .vrm onto this file.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\vroidbh.exe (echo Run install.bat first. & pause & exit /b 1)
if "%~1"=="" (echo Drag a .vrm file onto this file. & pause & exit /b 1)
.venv\Scripts\vroidbh prepare "%~1" -o build\avatar.vrm || (pause & exit /b 1)
.venv\Scripts\vroidbh install "%~1"
pause
