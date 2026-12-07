@echo off
setlocal
cd /d "%~dp0"
set OLLAMA_MAX_LOADED_MODELS=1
set OLLAMA_BASE_URL=http://127.0.0.1:11434
set PYTHONIOENCODING=utf-8

if not exist ".venv\Scripts\autoagent.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\autoagent.exe
    exit /b 1
)

echo Starting autoagent dashboard at http://127.0.0.1:8765 ...
".venv\Scripts\autoagent.exe" dashboard --config "%~dp0config.yaml" %*
endlocal
