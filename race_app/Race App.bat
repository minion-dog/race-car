@echo off
title Race App
cd /d "%~dp0"
echo Race App is starting...
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY goto nopython
%PY% -c "import cv2, numpy" >nul 2>&1 || %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy
echo.
echo  The laptop must be on the car's WiFi and the car switched ON.
echo  A window called Race opens. Car on the floor with 1.5 m clear ahead,
echo  click the window, press A: AUTOMATIC CAR TEST. Hands off until it says done.
echo  Every race (G) is filmed. Files go to the Races folder NEXT TO THIS APP,
echo  zipped as Race_DATE_TIME.zip - a folder window opens on it. Send that zip to Claude.
echo  Keys: G race, + / - speed, X stop, A test, C circles, M manual, Q quit
echo.
%PY% race_app.py
echo.
echo  Race App closed. If something went wrong, send race_app_log.txt from this folder.
pause
exit /b 0
:nopython
echo Python was not found. Double-click Car Lab.bat once first - it installs Python - then run this again.
pause
exit /b 1
