@echo off
cd /d "%~dp0"
echo Starting Bakery Demand Forecasting on http://127.0.0.1:5000
echo Keep this window open while using the app.
echo.
".venv\Scripts\python.exe" app.py
pause
