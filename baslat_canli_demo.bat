@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   Canli Kamera + Kinematik + 3D Robot Kol Demosu Baslatiliyor...
echo ==================================================================
".\.venv\Scripts\python.exe" canli_demo.py
if errorlevel 1 pause
