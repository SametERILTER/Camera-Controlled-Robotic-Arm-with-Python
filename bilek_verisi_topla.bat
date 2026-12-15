@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   1/2: Kameradan Bilek Bukulme Verisi Topla (Yukari / Duz / Asagi)
echo ==================================================================
".\.venv\Scripts\python.exe" scripts\collect_wrist_data.py
if errorlevel 1 pause
