@echo off
REM =============================================================================
REM  UniVA — First-time Setup (首次安装)
REM =============================================================================
REM  Installs the univa package and all dependencies.
REM  Run this once before using run_agent.bat or run_server.bat.
REM
REM  Prerequisites:
REM    - Python 3.12+ installed
REM    - Git LFS installed (for model weights)
REM =============================================================================

set PYTHONUTF8=1
cd /d "%~dp0"

echo.
echo ==========================================
echo   UniVA Setup
echo ==========================================
echo.

echo [1/3] Installing Python dependencies...
pip install -e . > nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install univa package.
    echo Try running: pip install -e .
    pause
    exit /b 1
)
echo   Done.

echo [2/3] Installing Volcano Engine Ark SDK...
pip install "volcengine-python-sdk[ark]" > nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo WARNING: Failed to install volcengine-python-sdk.
    echo You can still use the agent, but ARK API calls will fail.
)
echo   Done.

echo [3/3] Verifying installation...
python -c "from univa.config.config import config; print('  univa package: OK')" 2>nul
python -c "from volcenginesdkarkruntime import Ark; print('  Ark SDK:       OK')" 2>nul

echo.
echo ==========================================
echo   Setup Complete!
echo ==========================================
echo.
echo   Next steps:
echo   1. Edit .env and fill in ARK_API_KEY
echo   2. Run run_agent.bat  (interactive mode)
echo      or run_server.bat (HTTP server mode)
echo.
pause
