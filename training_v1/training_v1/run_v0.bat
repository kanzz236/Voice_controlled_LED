@echo off
REM Chay toan bo pipeline v0 + ghi lich su. Cach dung (tu thu muc training_v0):
REM     run_v0.bat "ghi chu cho lan chay nay"
REM Khong can bat quyen chay script PowerShell. Dung ngay khi co loi o mot buoc.
setlocal
cd /d "%~dp0"

echo ===== 0. Kiem tra moi truong va du lieu =====
python tools\check_env.py || goto :fail

echo ===== 1. Tien xu ly: WAV -> MFCC =====
python src\preprocessing.py --data_dir dataset_1s --output_dir training\processed || goto :fail

echo ===== 2. Chia du lieu train/val/test (ngau nhien theo clip, dung split_dataset.py v0) =====
python src\split_dataset.py || goto :fail

echo ===== 3. Huan luyen (train.py v0) =====
python src\train.py || goto :fail

echo ===== 4. Danh gia tren tap test (evaluate.py v0) =====
if not exist training\src mkdir training\src
copy /Y src\evaluate.py training\src\evaluate.py >nul
python training\src\evaluate.py || goto :fail

echo ===== 5. Ghi lich su lan chay nay =====
python tools\log_history.py --note "%~1" || goto :fail

echo ===== 6. Danh gia KHONG ro ri (chia theo nhom, 5 fold) =====
python tools\group_eval.py --note "%~1" || goto :fail

echo.
echo XONG. Lich su: history\training_history.csv   Ban sao ket qua: history\runs\
exit /b 0

:fail
echo.
echo *** DUNG: co loi o buoc ngay phia tren. Gui cho minh dong loi do neu can giup. ***
exit /b 1
