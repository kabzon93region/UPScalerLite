#!/bin/bash
set -e

echo "============================================"
echo "  Model Converter (PyTorch -> ONNX)"
echo "============================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not found!"
    echo "Install Python 3.10+ from your package manager."
    exit 1
fi

# Activate venv if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run converter
python3 convert_models.py "$@"

echo ""
echo "============================================"
echo "  Done!"
echo "============================================"
