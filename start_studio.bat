@echo off
REM D.I.V.E. Memory Studio launcher (pure ASCII to avoid encoding issues)
cd /d "%~dp0"
py studio.py %*
if errorlevel 1 (
    python studio.py %*
)
if errorlevel 1 (
    echo.
    echo Failed to start. Please install dependencies first:
    echo   pip install -r requirements.txt
    pause
)
