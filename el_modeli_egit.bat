@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   2/2: El Durumu CNN (Acik El / Yumruk) RTX 4050 Egitimi
echo ==================================================================
".\.venv\Scripts\python.exe" scripts\train_hand_cnn.py --epochs 12 --batch-size 32
if errorlevel 1 pause
