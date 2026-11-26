@echo off
chcp 65001 >nul 2>&1

if not exist venv\Scripts\activate.bat (
    echo ERROR: Virtual environment not found!
    echo Run setup.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
python tray_manager.py
pause
