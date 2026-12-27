@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto :error
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import streamlit, tensorflow, cv2, sqlcipher3, argon2, qrcode, uharfbuzz, cryptography, reportlab, plotly, sklearn,requests,pyarrow,xgboost,lightgbm; assert streamlit.__version__ == '1.68.0'" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install -r requirements-desktop.txt
  if errorlevel 1 goto :error
)
"%PY%" tools\verify_pack.py
if errorlevel 1 goto :error
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 goto :error
exit /b 0
:error
echo Setup failed. Check Python 3.12, available disk space and the dependency log above.
pause
exit /b 1
