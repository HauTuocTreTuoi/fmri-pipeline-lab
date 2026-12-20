@echo off
setlocal
cd /d "%~dp0"
title fMRI Pipeline Lab
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
if exist "%~dp0runtime\python\python.exe" (
  "%~dp0runtime\python\python.exe" -s "%~dp0app.py"
) else (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
)
if errorlevel 1 (
  echo Setup stopped. See the error above and README.md.
  if not defined FMRI_LAB_CHECK pause
  exit /b 1
)
