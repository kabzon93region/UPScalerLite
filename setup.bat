@echo off
chcp 65001 >nul 2>&1
setlocal

echo ============================================
echo   Upscale WebUI - Setup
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

echo [1/3] Creating virtual environment...
if exist venv (
    echo   venv already exists, skipping...
) else (
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create venv
        pause
        exit /b 1
    )
    echo   Created: venv\
)

echo.
echo [2/3] Activating venv and installing dependencies...
call venv\Scripts\activate.bat

echo   Installing PyTorch (this may take a few minutes)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 >nul 2>&1
if errorlevel 1 (
    echo   PyTorch CUDA install failed, trying CPU version...
    pip install torch torchvision >nul 2>&1
)

echo   Installing other dependencies...
pip install numpy Pillow fastapi "uvicorn[standard]" python-multipart pystray >nul 2>&1

echo   Installing ONNX support (required for model conversion)...
pip install onnx onnxscript >nul 2>&1
if errorlevel 1 (
    echo   Warning: ONNX install failed (model conversion may not work)
)

echo   Installing GPU backends...
:: torch-directml: Python 3.8-3.12 only, pre-release only
python -c "import sys; exit(0 if sys.version_info < (3,13) else 1)" >nul 2>&1
if errorlevel 1 (
    echo   Skipping DirectML: requires Python 3.8-3.12
) else (
    pip install --pre torch-directml >nul 2>&1
    if errorlevel 1 (
        echo   Warning: DirectML install failed
    )
)

:: onnxruntime-directml: Python 3.11+, Windows only (for Intel GPU inference)
python -c "import sys,platform; exit(0 if sys.version_info >= (3,11) and platform.system()=='Windows' else 1)" >nul 2>&1
if not errorlevel 1 (
    pip install onnxruntime-directml >nul 2>&1
    if errorlevel 1 (
        echo   Warning: ONNX Runtime DirectML install failed
    )
)

:: openvino: Python 3.13+ (best Intel optimization)
python -c "import sys; exit(0 if sys.version_info >= (3,13) else 1)" >nul 2>&1
if not errorlevel 1 (
    pip install openvino >nul 2>&1
    if errorlevel 1 (
        echo   Warning: OpenVINO install failed
    )
)

echo.
echo [3/3] Creating directories...
if not exist models\upscale_models mkdir models\upscale_models
if not exist outputs mkdir outputs

echo.
echo ============================================
echo   Setup complete!
echo ============================================
echo.
echo   Place your .pth model files in:
echo     models\upscale_models\
echo.
echo   Then run: run.bat
echo.
pause
