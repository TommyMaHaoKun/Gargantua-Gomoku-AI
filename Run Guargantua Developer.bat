@echo off
cd /d "%~dp0"
"%~dp0.release-venv\Scripts\python.exe" "%~dp0Guargantua Developer.py"
if errorlevel 1 pause
