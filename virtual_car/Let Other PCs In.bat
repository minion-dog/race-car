@echo off
rem Other PCs on the hotspot of this PC find the virtual car at the address of the real one, as long as the window that opens now stays open.
rem Windows asks once, because the network of this PC is changed. Everything is taken back at the end. See other_pcs.ps1.
title Let other PCs in
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','\"%~dp0other_pcs.ps1\"'"
if errorlevel 1 echo Windows was not allowed to do it. Nothing was changed. & pause
