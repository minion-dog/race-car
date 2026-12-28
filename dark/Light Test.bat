@echo off
rem Light Test: which command switches the lights of the car? Double click. The car must NOT stand on its wheels: hold it in your hand or lay it on its back.
rem Two car programs at once fight over the car. Race Car, Line Car and Manual Car are closed by light_test.py itself, so their films are finished properly.
rem The Race App and the small test programs cannot be asked, they are stopped here: only a python that runs exactly one of these files.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match '^(\x22[^\x22]+\x22|[^\x22]*?\.exe|\S+)\s+(-\S+\s+)*(\x22([^\x22]*[\\/])?|(\S*[\\/])?)(race_app|car_lab|car_check|car_poke|car_test|beginner_car)\.py\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
title Light Test
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo Installing OpenCV, this needs normal internet... & %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy)
%PY% light_test.py %*
echo.
echo The results are in the folder Results.
pause
