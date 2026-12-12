@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==================================================================
echo   1/2: MPII Veri Seti Ust Vucut Kirpma (256x256) Kontrol Ediliyor
echo ==================================================================
if not exist "data\processed\mpii\annotations_train.json" (
    ".\.venv\Scripts\python.exe" scripts\preprocess_mpii.py
    if errorlevel 1 pause & exit /b 1
)

echo ==================================================================
echo   2/2: Model 1 (Baseline) ve Model 2 (Heatmap CNN) RTX 4050 Egitimi
echo   (Sifir Sanal Bellek Sismesi: --workers 0 | GPU Sicaklik Limiti: 78 C)
echo ==================================================================
".\.venv\Scripts\python.exe" train.py --model both --epochs 20 --batch-size 48 --workers 0 --max-temp 78 --pause-ms 15
if errorlevel 1 pause
