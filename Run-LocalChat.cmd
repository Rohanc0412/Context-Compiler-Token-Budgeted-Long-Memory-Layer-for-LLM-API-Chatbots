@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".local\qwen2.5-1.5b-instruct-q4_k_m.gguf" goto setup
echo Open http://127.0.0.1:8765 once the server starts. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m scripts.chat --open
if errorlevel 1 pause
exit /b
:setup
echo Complete the local chat setup in README.md first.
pause
