@echo off
rem Double click: the car drives from QR card to QR card. Another car window (Race Car, Manual Car) is closed first by the program itself, so its film is finished properly.
rem The Race App and the small test programs cannot be asked, they are stopped here: only a python that runs exactly one of these files.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match '^(\x22[^\x22]+\x22|[^\x22]*?\.exe|\S+)\s+(-\S+\s+)*(\x22([^\x22]*[\\/])?|(\S*[\\/])?)(race_app|car_lab|car_check|car_poke|car_test|beginner_car)\.py\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
title QR Bridges
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo Installing OpenCV, this needs normal internet... & %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy)
%PY% bridges.py %*
echo.
pause
