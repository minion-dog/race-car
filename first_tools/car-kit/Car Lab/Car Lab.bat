@echo off
title Car Lab
cd /d "%~dp0"
echo ============================================================
echo  CAR LAB - step 1: setup (needs normal internet WiFi)
echo ============================================================
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY (
  echo Python not found. Installing Python 3.12 - this takes a few minutes...
  winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
)
if not defined PY (
  echo.
  echo Could not install Python automatically. Tell Claude, it will give another way.
  pause
  exit /b 1
)
echo Using: %PY%
echo Installing the 2 libraries it needs (opencv, numpy)...
%PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy
%PY% -c "import cv2, numpy; print('Libraries OK, OpenCV', cv2.__version__)"
if errorlevel 1 (
  echo Library install failed. Check the internet connection and run again.
  pause
  exit /b 1
)
echo.
echo ============================================================
echo  step 2: switch WiFi to the CAR
echo   1. Disconnect your phone from the car.
echo   2. Car switch ON, wait for the green light on the camera.
echo   3. Connect this laptop's WiFi to the car's network
echo      (password = last 8 digits of the network name).
echo ============================================================
pause
%PY% car_lab.py
pause
