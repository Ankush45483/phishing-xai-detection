@echo off
REM Double-click to start the phishing detection prototype in your web browser.
cd /d "%~dp0"
python -m streamlit run app\app.py
pause
