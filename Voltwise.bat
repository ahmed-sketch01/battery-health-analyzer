@echo off
setlocal
title Voltwise - Battery Health Analyzer
cd /d "%~dp0"

rem First run: create the virtual environment and install the app
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.14 -m venv .venv || python -m venv .venv
    if errorlevel 1 (
        echo Could not create the virtual environment. Install Python 3.14 from python.org first.
        pause
        exit /b 1
    )
    echo Installing dependencies, this takes a minute...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -e .
    if errorlevel 1 (
        echo Installation failed.
        pause
        exit /b 1
    )
)

echo Starting Battery Health Analyzer at http://localhost:8501 ...
echo Close this window to stop the app.
".venv\Scripts\python.exe" -m streamlit run src\batterysim\ui\app.py --server.port 8501 --browser.gatherUsageStats false
if errorlevel 1 pause
endlocal