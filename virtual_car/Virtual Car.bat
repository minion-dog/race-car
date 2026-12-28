@echo off
rem A simulated car on this PC that speaks exactly like the real one. Nothing here talks to a real car, and an open window for the real car stays open.
title Virtual Car, SIMULATION
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo OpenCV is missing. Start the race program once, it installs it. & pause & exit /b 1)
%PY% virtual_car.py %*
if errorlevel 1 pause
