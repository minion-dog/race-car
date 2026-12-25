@echo off
rem Two car programs at once fight over the car: the idle one keeps sending "straight, stop". So close all others first.
rem They run as python3.12.exe, not python.exe, so this looks for the name of the script.
powershell -NoProfile -Command "$u = New-Object Net.Sockets.UdpClient; [void]$u.Send([Text.Encoding]::ASCII.GetBytes('close'), 5, '127.0.0.1', 47123); Start-Sleep 2; Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match 'race_app|car_lab|car_check|car_poke|car_test|beginner_car|line_car' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" <nul >nul 2>&1
title Car Test
cd /d "%~dp0"
set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PY echo Python was not found. & pause & exit /b 1
%PY% car_test.py %*
echo.
pause
