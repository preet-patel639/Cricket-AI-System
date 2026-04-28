@echo off
echo ============================================
echo   Cricket AI System - Full Stack Launcher
echo ============================================
echo.

REM Check Python
python --version > NUL 2>&1
IF ERRORLEVEL 1 (
    echo ERROR: Python not found. Please install Python 3.9+
    pause
    exit /b 1
)

REM Install dependencies
echo [1/3] Installing dependencies...
pip install -r requirements.txt --quiet

REM Check if model exists, train if not
echo [2/3] Preparing ML model...
python -c "import sys; sys.path.insert(0,'.');from models.predictor import MatchPredictor; p=MatchPredictor(); p.train()"

echo [3/3] Starting Flask Backend API...
start cmd /k "cd /d %~dp0 && python backend/app.py"

timeout /t 3 > NUL

echo Starting Streamlit Dashboard...
start cmd /k "cd /d %~dp0frontend && streamlit run app.py"

echo.
echo ============================================
echo   Backend API:  http://127.0.0.1:5000
echo   Dashboard:    http://localhost:8501
echo ============================================
echo.
echo Both services are now running in separate windows.
pause
