@echo off
title Car Poke
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python not found. Run Car Lab.bat once first.
  pause
  exit /b 1
)
%PY% car_poke.py
