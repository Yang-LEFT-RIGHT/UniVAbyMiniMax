@echo off
REM =============================================================================
REM  UniVA Agent — Interactive Mode (交互式模式)
REM =============================================================================
REM  Launches the Plan-Act agent in an interactive terminal loop.
REM  You type prompts one by one, and the agent plans + executes each task.
REM
REM  Usage:
REM    1. Double-click run_agent.bat
REM    2. Type your video creation request at the "User:" prompt
REM    3. Type "exit" or "quit" to stop
REM
REM  Prerequisites:
REM    - Fill ARK_API_KEY in .env
REM    - Run setup.bat first if you haven't installed dependencies
REM =============================================================================

set PYTHONUTF8=1
cd /d "%~dp0"
python -m univa.univa_agent
pause
