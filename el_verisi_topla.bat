@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   1/2: El Verisi Toplama Araci (Acik El vs Yumruk) Baslatiliyor
echo ==================================================================
".\.venv\Scripts\python.exe" scripts\collect_hand_data.py
if errorlevel 1 pause
