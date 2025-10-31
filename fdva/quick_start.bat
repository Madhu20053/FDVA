@echo off
echo ========================================
echo Customer Purchase Prediction System
echo Quick Start Script
echo ========================================
echo.

echo Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)
echo.

echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo.

echo ========================================
echo Installation complete!
echo ========================================
echo.
echo Choose an option:
echo 1. Launch Streamlit Web Interface
echo 2. Run Complete Pipeline
echo 3. Generate Data Only
echo 4. Exit
echo.

set /p choice="Enter your choice (1-4): "

if "%choice%"=="1" (
    echo.
    echo Launching Streamlit Web Interface...
    echo Open your browser to: http://localhost:8501
    echo.
    python -m streamlit run streamlit_app.py
) else if "%choice%"=="2" (
    echo.
    echo Running complete pipeline...
    python run_analysis.py --customers 1000 --quick
) else if "%choice%"=="3" (
    echo.
    echo Generating customer data...
    python advanced_data_generator.py
) else if "%choice%"=="4" (
    echo.
    echo Exiting...
    exit /b 0
) else (
    echo.
    echo Invalid choice. Exiting...
    pause
    exit /b 1
)

pause