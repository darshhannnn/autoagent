# autoagent

A fully autonomous local AI agent framework in Python powered by Ollama models, native tool calling, persistent SQLite scheduling, crash recovery, safety/approval controls, context compression, lesson memory, MCP client integration, and a FastAPI + htmx local web dashboard.

## Architecture

- **Agent Loop (`Plan -> Act -> Observe -> Verify -> Replan`)**:
  - **Planner** (`autoagent/planner.py`): Produces Pydantic-validated JSON plans (`Plan`) with explicit `success_criteria`.
  - **Executor** (`autoagent/executor.py`): Executes steps via native Ollama tool calling with JSON repair, loop detection (3 identical tool calls trigger a replan), and per-task step/time/token budgets.
  - **Verifier** (`autoagent/verifier.py`): Independently evaluates execution outputs and actual workspace files against `success_criteria` before marking a task `done`.
  - **Replanning**: Failed steps, loops, or failed verifications trigger replanning (up to `budgets.max_replans = 3`).
- **Model Router (`autoagent/models.py`)**:
  - Role-based ordered fallback chains configured in `config.yaml`:
    - `planner` / `critic`: `gpt-oss:120b-cloud` -> `nemotron-3-super:cloud` -> `qwen3:8b`
    - `executor`: `qwen3:8b` -> `gpt-oss:20b-cloud`
    - `coder`: `qwen2.5-coder:7b` -> `gpt-oss:120b-cloud`
    - `summarizer` / `router`: `gemma3:1b-it-qat`
  - Automatically retries with backoff when Ollama is down, falls back immediately on cloud auth errors (401/403) or missing models (404), and repairs/retries malformed JSON or tool-call arguments once before falling back.
  - Enforces `OLLAMA_MAX_LOADED_MODELS=1` (8GB VRAM friendly) and blocks disallowed models (`gpt-oss:20b`).
- **Persistent Queue & Crash Recovery (`autoagent/queue.py`, `autoagent/scheduler.py`)**:
  - SQLite (WAL mode) stores tasks, steps, checkpoints, approvals, and structured logs.
  - On daemon startup, tasks interrupted mid-run (`running` or `blocked`) are automatically recovered to `pending` and resume from their last persisted step checkpoint.
- **Safety & Approvals (`autoagent/safety.py`, `autoagent/approvals.py`)**:
  - Strictly sandboxed `workspace/` directory with path traversal blocking.
  - Shell allowlist + denylist: destructive commands (`rm -rf`, `del`, `Remove-Item`, `git push`, package installs, network writes, outside-workspace paths) require explicit approval.
  - Pluggable approval channels: interactive CLI prompt, SQLite queue/CLI (`autoagent approve <id>`), Web Dashboard buttons, and optional Telegram bot (`TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`).
  - Pending approvals time out and **fail safe** (never execute without approval).
  - Full per-task JSONL audit log (`data/tasks/<id>/audit.jsonl`) and Markdown report (`data/tasks/<id>/report.md`).
- **Tools (`autoagent/tools/`, `autoagent/mcp_client.py`)**:
  - `@tool` decorator with automatic JSON schema generation from Python type hints and docstrings.
  - Core: `run_shell`, `read_file`, `write_file`, `edit_file` (exact replace or unified diff), `list_dir`, `search_files` (ripgrep with Python regex fallback), `python_exec` (subprocess with timeout).
  - Extended: `web_search` (DuckDuckGo via `ddgs`), `fetch_url` (`httpx` + `trafilatura`), Playwright browser tools (`browser_navigate`, `browser_click`, `browser_type`, `browser_extract_text`, `browser_screenshot`), `delegate_to_coder`.
  - Dynamic tools: Drop `.py` files with `@tool`-decorated functions into `./tools/`.
  - MCP Client: Configure `mcp_servers` (stdio or sse) in `config.yaml` to expose remote MCP tools to the executor.
- **Context & Memory (`autoagent/context.py`, `autoagent/memory.py`)**:
  - Offloads long tool outputs to files and passes truncated previews with file references.
  - Summarizes older history via `summarizer` (`gemma3:1b-it-qat`) when exceeding token threshold while preserving the plan, success criteria, and recent steps verbatim.
  - Persists task lessons in SQLite with optional Ollama embeddings (`nomic-embed-text`) and keyword fallback.

## Setup (Windows 11, Python 3.11+)

1. Ensure Ollama is running at `http://127.0.0.1:11434` with `OLLAMA_MAX_LOADED_MODELS=1`.
2. Create the virtual environment and install `autoagent`:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

3. (Optional) Install Playwright Chromium browser binaries if using browser automation tools:

```powershell
.venv\Scripts\playwright.exe install chromium
```

## Usage

Activate `.venv` (or call `.venv\Scripts\autoagent.exe` directly):

```powershell
# Run a task immediately
.venv\Scripts\autoagent.exe run "Create a Python script that fetches the top 5 Hacker News stories and saves them to stories.md, then run it and confirm the file exists"

# Enqueue a task for the background daemon
.venv\Scripts\autoagent.exe add "Summarize all markdown files in workspace into index.md"

# Start the unattended scheduler daemon (or double-click start_daemon.bat)
.venv\Scripts\autoagent.exe daemon

# Inspect queue status and pending approvals
.venv\Scripts\autoagent.exe status

# View logs for a task (use -f to follow live)
.venv\Scripts\autoagent.exe logs <task_id>

# Approve or deny a pending approval request (by approval ID or task ID)
.venv\Scripts\autoagent.exe approve <id>
.venv\Scripts\autoagent.exe approve <id> --deny

# Cancel a task
.venv\Scripts\autoagent.exe cancel <task_id>

# Start the local FastAPI + htmx web dashboard (http://127.0.0.1:8765)
.venv\Scripts\autoagent.exe dashboard
```

### Telegram Approvals (Optional)

Set environment variables before starting the daemon:

```powershell
$env:TELEGRAM_BOT_TOKEN = "123456:ABC-..."
$env:TELEGRAM_CHAT_ID = "987654321"
.\start_daemon.bat
```

When a sensitive action is requested, the bot sends the approval details and accepts `/approve <id>` or `/deny <id>`.

### Configuring MCP Servers

Add servers to `config.yaml`:

```yaml
mcp_servers:
  filesystem:
    transport: "stdio"
    command: "python"
    args: ["path/to/mcp_server.py"]
    enabled: true
```

## Safety Model & Known Limitations

> **Important:** `autoagent`'s safety layer is **pattern-based and cooperative**, not an OS-level sandbox.
>
> - **What is enforced today:**
>   - File tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`, `browser_screenshot`) resolve paths strictly inside `workspace/` and reject path traversal.
>   - `run_shell` checks an allowlist + destructive denylist (`rm`, `del`, `rmdir`, `Remove-Item`, `git push`, package installs, network writes, outside-workspace paths), blocks inline `python -c` / `python3 -c`, and requires Python scripts executed via `run_shell` to be files inside `workspace/`.
>   - `python_exec` routes inline code through static destructive/outside-workspace pattern checks (`check_python_code`).
>   - Both `run_shell` and `python_exec` execute with `cwd=workspace/` and a **scrubbed allowlisted environment** (only `PATH`, `SYSTEMROOT`, `TEMP`, and core Python runtime variables — no API keys, tokens, or Telegram credentials are passed through).
> - **What is NOT guaranteed:**
>   - Static pattern checks catch accidental mistakes from local models, **not** adversarial or obfuscated code (e.g., `exec(...)`, dynamic imports, `getattr(...)`, or Python scripts opening files outside `workspace/`).
>   - On an abrupt single-PID daemon crash (without process-tree termination), child subprocesses launched by `run_shell`/`python_exec` are not currently cleaned up automatically via a Windows Job Object.
>   - **Guidance:** Keep tasks scoped to `workspace/`, do not point `autoagent` at directories you cannot afford to lose, and for true OS-level containment run the daemon under a dedicated low-privilege Windows user or inside WSL/Docker with only `workspace/` mounted.

## Running Tests

```powershell
# Run all unit tests (mocked Ollama)
.venv\Scripts\pytest.exe -m "not integration" -v

# Run live Ollama integration tests (requires Ollama running at 127.0.0.1:11434 with qwen3:8b)
.venv\Scripts\pytest.exe -m integration -v
```
