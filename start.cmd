@echo off
cd /d "%~dp0"
python serve.py --open --port 0
if errorlevel 1 pause
