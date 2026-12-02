@echo off
echo ============================================================
echo  NeuroPredict AI - Alzheimer's Disease Analysis System
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    py -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo Installing dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

if not exist "models\best_model.pkl" (
    echo Training models and generating visualizations...
    ".venv\Scripts\python.exe" -m src.preprocessing
    ".venv\Scripts\python.exe" -m src.feature_engineering
    ".venv\Scripts\python.exe" -m src.train
    ".venv\Scripts\python.exe" -m src.evaluate
)

echo Launching NeuroPredict AI Streamlit Dashboard...
".venv\Scripts\streamlit.exe" run app/streamlit_app.py
pause
