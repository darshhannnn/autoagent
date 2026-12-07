@echo off
setlocal

REM Ensure we run from the project root directory
cd /d "%~dp0"

REM Hardware safety: RTX 2070 Super 8GB VRAM -> only one local model loaded at a time
set OLLAMA_MAX_LOADED_MODELS=1
set OLLAMA_BASE_URL=http://127.0.0.1:11434
set PYTHONIOENCODING=utf-8

if not exist ".venv\Scripts\autoagent.exe" (
    echo [ERROR] Virtual environment not found at .venv\Scripts\autoagent.exe
    echo Run: uv venv --python 3.12 .venv ^&^& uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
    exit /b 1
)

echo Starting autoagent scheduler daemon (OLLAMA_MAX_LOADED_MODELS=%OLLAMA_MAX_LOADED_MODELS%)...
".venv\Scripts\autoagent.exe" daemon --config "%~dp0config.yaml" %*
endlocal
