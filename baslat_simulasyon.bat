@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==========================================================
echo   3D Robot Kol Simulasyonu Baslatiliyor (MuJoCo + OpenCV)
echo ==========================================================
".\.venv\Scripts\python.exe" sim_test.py
if errorlevel 1 pause
