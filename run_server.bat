@echo off
REM =============================================================================
REM  UniVA Server — HTTP API Mode (全自动/服务器模式)
REM =============================================================================
REM  Launches a FastAPI HTTP server on port 8000.
REM  You send prompts via HTTP POST requests and receive streaming SSE responses.
REM
REM  Usage:
REM    1. Double-click run_server.bat
REM    2. Server starts at http://localhost:8000
REM    3. Send requests:
REM       curl -X POST http://localhost:8000/chat/stream \
REM         -H "Content-Type: application/json" \
REM         -d '{"prompt": "Generate a short video of a cat walking"}'
REM
REM    Or from Python:
REM       import requests
REM       response = requests.post(
REM           "http://localhost:8000/chat/stream",
REM           json={"prompt": "your request here"},
REM           stream=True
REM       )
REM       for line in response.iter_lines():
REM           print(line)
REM
REM  Prerequisites:
REM    - Fill ARK_API_KEY in .env
REM    - Run setup.bat first if you haven't installed dependencies
REM =============================================================================

set PYTHONUTF8=1
cd /d "%~dp0"
python -m univa.univa_server
pause
