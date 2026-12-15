@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   2/2: Bilek Bukulme Acisi CNN (Yukari / Duz / Asagi) GPU Egitimi
echo ==================================================================
".\.venv\Scripts\python.exe" scripts\train_wrist_cnn.py --epochs 15 --batch-size 32
if errorlevel 1 pause
