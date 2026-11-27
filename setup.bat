@echo off
REM ===== Skin AI : ONE-TIME SETUP (double-click) =====
cd /d "%~dp0"
echo.
echo ===== Skin AI setup =====

set PY=
py -3.11 --version >nul 2>&1
if not errorlevel 1 set PY=py -3.11
if defined PY goto havepy
py -3.12 --version >nul 2>&1
if not errorlevel 1 set PY=py -3.12
if defined PY goto havepy
py -3.10 --version >nul 2>&1
if not errorlevel 1 set PY=py -3.10
if defined PY goto havepy
python --version >nul 2>&1
if not errorlevel 1 set PY=python
if defined PY goto havepy
echo.
echo Python was not found. Install Python 3.11 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" in the installer. Then run setup.bat again.
pause
exit /b 1

:havepy
echo Using: %PY%
if exist venv\Scripts\activate.bat goto havevenv
echo Creating virtual environment...
%PY% -m venv venv
if errorlevel 1 goto fail
:havevenv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto fail

nvidia-smi >nul 2>&1
if errorlevel 1 goto cpu
echo NVIDIA GPU found - installing GPU PyTorch (this is a big download)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if not errorlevel 1 goto libs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
if not errorlevel 1 goto libs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if not errorlevel 1 goto libs
echo GPU build not available, installing the standard build...
:cpu
pip install torch torchvision
if errorlevel 1 goto fail

:libs
pip install -r requirements.txt
if errorlevel 1 goto fail
echo.
echo ----- Hardware check -----
python check_gpu.py
echo.
echo SETUP FINISHED. Now double-click start.bat
pause
exit /b 0

:fail
echo.
echo Setup FAILED. Copy the red error text above and send it for help.
pause
exit /b 1
