@echo off
cd /d "%~dp0"
python ttrt_spectrum.py
if errorlevel 1 pause
