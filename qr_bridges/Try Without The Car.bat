@echo off
rem Double click: QR Bridges without the car. The room is drawn and the car is computed, nothing is sent to a real car.
title QR Bridges SIMULATION
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo Installing OpenCV, this needs normal internet... & %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy)
%PY% demo.py
echo.
pause
