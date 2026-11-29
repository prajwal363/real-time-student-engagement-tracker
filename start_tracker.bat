@echo off
cd /d "%~dp0"
start /min "" python flask_server.py
timeout /t 3 /nobreak >nul
start /min "" python -m streamlit run dashboard.py --server.headless true