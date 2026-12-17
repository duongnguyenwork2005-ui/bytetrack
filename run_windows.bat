@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" scripts\choose_video.py
if errorlevel 1 echo See docs\CAI_DAT.md for help.
pause
exit /b
:missing
echo Run setup_windows.bat first.
pause
exit /b 1
