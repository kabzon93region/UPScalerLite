#!/bin/bash
set -e

echo "============================================"
echo "  Upscale WebUI - Setup"
echo "============================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found!"
    echo "Install Python 3.10+ from your package manager."
    exit 1
fi

echo "[1/3] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "  venv already exists, skipping..."
else
    python3 -m venv venv
    echo "  Created: venv/"
fi

echo ""
echo "[2/3] Activating venv and installing dependencies..."
source venv/bin/activate

echo "  Installing PyTorch..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
    pip install torch torchvision

echo "  Installing other dependencies..."
pip install numpy Pillow fastapi "uvicorn[standard]" python-multipart pystray

echo "  Installing ONNX support (required for model conversion)..."
pip install onnx onnxscript 2>/dev/null || \
    echo "  Warning: ONNX install failed (model conversion may not work)"

echo "  Installing GPU backends..."
# torch-directml: Python 3.8-3.12 only, pre-release only
PYTHON_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")
PYTHON_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")
if [ "$PYTHON_MAJOR" -gt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 13 ]); then
    echo "  Skipping DirectML: requires Python 3.8-3.12"
else
    pip install --pre torch-directml 2>/dev/null || \
        echo "  Warning: DirectML install failed"
fi

# onnxruntime-directml: Python 3.11+, Windows only (for Intel GPU inference)
if [ "$PYTHON_MAJOR" -gt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 11 ]); then
    if [ "$(uname)" = "MINGW"* ] || [ "$(uname)" = "MSYS"* ]; then
        pip install onnxruntime-directml 2>/dev/null || \
            echo "  Warning: ONNX Runtime DirectML install failed"
    fi
fi

# openvino: Python 3.13+ (best Intel optimization)
if [ "$PYTHON_MAJOR" -gt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 13 ]); then
    pip install openvino 2>/dev/null || \
        echo "  Warning: OpenVINO install failed"
fi

echo ""
echo "[3/3] Creating directories..."
mkdir -p models/upscale_models outputs

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "  Place your .pth model files in:"
echo "    models/upscale_models/"
echo ""
echo "  Then run: ./run.sh"
