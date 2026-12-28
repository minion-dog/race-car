@echo off
rem Starts the Race Simulator. It needs no internet, never talks to the car and closes no other program.
title Race Simulator
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% studio.py %*
if not errorlevel 1 exit /b 0
%PY% -c "import numpy, cv2; cv2.FontFace" >nul 2>&1 || echo This program needs Python 3.12 with numpy and OpenCV 5.
echo.
pause