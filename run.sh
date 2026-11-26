#!/bin/bash
if [ ! -f "venv/bin/activate" ]; then
    echo "ERROR: Virtual environment not found!"
    echo "Run setup.sh first."
    exit 1
fi

source venv/bin/activate
python tray_manager.py
