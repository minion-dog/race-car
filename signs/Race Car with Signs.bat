@echo off
rem The race program with the driver that obeys traffic signs. A real race is driven with the start file in the folder race_car, that one knows nothing about signs.
rem Two car programs at once fight over the car: the idle one keeps sending "straight, stop". An open race window is closed by the program itself, the Race App and the small test programs are stopped here.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match '^(\x22[^\x22]+\x22|[^\x22]*?\.exe|\S+)\s+(-\S+\s+)*(\x22([^\x22]*[\\/])?|(\S*[\\/])?)(race_app|car_lab|car_check|car_poke|car_test|beginner_car)\.py\b' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
title Race Car with Signs
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% -c "import cv2, numpy" >nul 2>&1 || (echo OpenCV is missing. Start the race program once, it installs it. & pause & exit /b 1)
rem It also looks for other cars, small things and people on the road, and for somebody who waits beside the sign PEOPLE CROSS HERE
set RACE_OTHERS=1
set RACE_SMALL=1
%PY% race_with_signs.py %*
echo.
pause