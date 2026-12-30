@echo off
title ECG Multi-label Classification

cd /d "%~dp0"

echo ==========================================
echo      ECG MULTI-LABEL CLASSIFICATION
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Python virtual environment not found.
    echo.
    echo Please create the virtual environment and
    echo install the dependencies from requirements.txt.
    echo.
    pause
    exit /b 1
)

echo Starting ECG Research Application...
echo.
echo The application will open in your browser.
echo Press Ctrl+C in this window to stop it.
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501

echo.
echo ECG application has stopped.
pause