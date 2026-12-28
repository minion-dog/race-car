@echo off
rem Two car programs at once fight over the car: the idle one keeps sending "straight, stop". So close all others first.
rem An older Line Car (1, 2, 3) or Race Car (1 to 21) is closed by race_car.py itself, so its film is finished properly.
rem The Race App and the small test programs cannot be asked, they are stopped here: only a python that runs exactly one of these files.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match '^(\x22[^\x22]+\x22|[^\x22]*?\.exe|\S+)\s+(-\S+\s+)*(\x22([^\x22]*[\\/])?|(\S*[\\/])?)(race_app|car_lab|car_check|car_poke|car_test|beginner_car)\.py\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
title Race Car Extras
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo Installing OpenCV, this needs normal internet... & %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy)
rem A window with switches: choose the extras that run together in one race, and who drives. For most laps in 60 s use the usual race file.

%PY% menu\settings.py %*
echo.
pause
