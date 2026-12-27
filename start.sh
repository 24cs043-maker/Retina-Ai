#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3.12 -m venv .venv; fi
if ! .venv/bin/python -c 'import streamlit,tensorflow,cv2,sqlcipher3,argon2,qrcode,uharfbuzz,cryptography,reportlab,plotly,sklearn,requests,pyarrow,xgboost,lightgbm; assert streamlit.__version__ == "1.68.0"' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements-desktop.txt
fi
.venv/bin/python tools/verify_pack.py
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
