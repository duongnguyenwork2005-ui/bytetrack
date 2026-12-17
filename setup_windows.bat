@echo off
setlocal
cd /d "%~dp0"
echo Setting up ByteTrack with Python 3.11 and CPU PyTorch...
py -3.11 -c "import sys; assert sys.version_info[:2] == (3, 11)" >nul 2>&1
if errorlevel 1 goto no_python
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" scripts\download_assets.py --model
if errorlevel 1 goto failed
echo SETUP COMPLETE. Double-click run_windows.bat to choose a video.
pause
exit /b 0
:no_python
echo Install Python 3.11 64-bit first. See docs\CAI_DAT.md.
pause
exit /b 1
:failed
echo SETUP FAILED. Read the error above, check Internet, and run this file again.
pause
exit /b 1
