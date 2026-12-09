@echo off
REM Launch QibVision from source (Python with PySide6 installed). Put this file in the repository root.
cd /d "%~dp0"
python -m qibvision %*
if errorlevel 1 pause
