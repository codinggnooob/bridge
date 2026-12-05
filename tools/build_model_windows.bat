@echo off
setlocal
cd /d "%~dp0.."

echo Bridge - build the on-device INCLUDE model
echo This downloads the official INCLUDE-small checkpoint and exports models\include.onnx.
echo The export runs on this computer once. The website later runs ONNX inference in the phone browser.
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.11 and try again.
  pause
  exit /b 1
)

if not exist ".venv-include-export\Scripts\python.exe" (
  py -3.11 -m venv .venv-include-export
  if errorlevel 1 goto :fail
)

call ".venv-include-export\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto :fail
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :fail
python -m pip install -r tools\requirements-export.txt
if errorlevel 1 goto :fail
python tools\export_include_onnx.py
if errorlevel 1 goto :fail

echo.
echo Model created successfully at models\include.onnx
echo Upload that file to your GitHub repository in the models folder.
pause
exit /b 0

:fail
echo.
echo The model export did not finish. Read the error above and share it for troubleshooting.
pause
exit /b 1
