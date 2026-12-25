@echo off
title Race App v8
cd /d "%~dp0"
echo Race App v8 is starting...
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY goto nopython
%PY% -c "import cv2, numpy" >nul 2>&1 || %PY% -m pip install --quiet --disable-pip-version-check opencv-python numpy
echo.
echo  The laptop must be on the car's WiFi and the car switched ON (battery charged!).
echo  A window called Race opens. Click it.
echo    B = press it right after you CHARGED the car. The battery box then counts the minutes the car is ON.
echo    Hold W A S D (or the arrows) = drive by hand. Let go = the car stops.   SPACE = stop, always.
echo    G = race. The car moves ONLY while it sees the dashed middle line. No line = it stands still.
echo        Put it on the road with the dashed line under it. Everything is filmed.
echo    + / - = more / less throttle.   P = you put the car back by hand.   L = lap.   Q = quit.
echo  Files go to the Races folder NEXT TO THIS APP as Race_DATE_TIME.zip
echo  (a folder window opens on it). Send that zip to Claude.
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
