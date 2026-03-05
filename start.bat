@echo off
:: Ask Markets — Quick Start
:: Double-click this file to start the server.
:: The app will open at http://localhost:8001

cd /d "%~dp0"
echo.
echo  =========================================
echo   Ask Markets — Starting server on :8001
echo  =========================================
echo.
echo  Open your browser and go to:
echo  http://localhost:8001
echo.
echo  Press Ctrl+C in this window to stop.
echo.
python -m uvicorn main:app --reload --host 0.0.0.0 --port 8001
pause
