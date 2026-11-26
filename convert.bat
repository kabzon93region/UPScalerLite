@echo off
chcp 65001 >nul 2>&1
setlocal

echo ============================================
echo   Model Converter (PyTorch -> ONNX)
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found!
    echo.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

:: Check if venv exists and activate
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)

:: Run converter
python convert_models.py %*
if errorlevel 1 (
    echo.
    echo Conversion failed!
) else (
    echo.
    echo Models converted to: models\onnx_models\
)

echo.
pause
