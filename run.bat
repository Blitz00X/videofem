@echo off
cd /d "%~dp0"
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if not exist .venv\Scripts\python.exe (
  echo Once kurulum yapin: py -3 -m venv .venv
  echo Sonra: .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe app.py %*
pause
