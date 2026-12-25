@echo off
title Car Check
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python not found. Run Car Lab.bat once first.
  pause
  exit /b 1
)
%PY% -c "import cv2, numpy" >nul 2>&1 || %PY% -m pip install --quiet opencv-python numpy
%PY% car_check.py
pause
