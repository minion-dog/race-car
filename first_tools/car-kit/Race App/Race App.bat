@echo off
title Race App
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python not found. Run "Car Lab.bat" once first (it installs Python), then this.
  pause
  exit /b 1
)
%PY% -c "import cv2, numpy" >nul 2>&1 || %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy
echo.
echo  Race App - the laptop must be on the car's WiFi, car switched ON.
echo  Keys in the video window: T test, M manual, G go (auto), I idle, X stop, R record, Q quit
echo  Results (telemetry.csv, videos) go to a Race_... folder on the Desktop.
echo.
%PY% race_app.py
pause
