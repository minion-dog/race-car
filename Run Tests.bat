@echo off
rem Runs all tests and writes a report into docs\test-reports. Double click. No car is needed, nothing is sent to a car.
title Tests
cd /d "%~dp0"
set "PY="
py -3 -c "import cv2, numpy" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import cv2, numpy" >nul 2>&1 && set "PY=python"
if not defined PY echo Python with OpenCV was not found. Start the .bat file in the folder race_car once, it installs what is missing. & pause & exit /b 1
%PY% tools\test_report.py
echo.
pause
