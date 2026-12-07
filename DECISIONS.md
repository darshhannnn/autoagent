# Architectural & Implementation Decisions

This document records design decisions made autonomously while building **autoagent**.

## Environment & Runtime
1. **Python 3.12 via `uv` virtual environment**: Python 3.11+ is required and `uv` is available on the host with CPython 3.12.13 installed. The project uses `.venv` managed by `uv` so dependencies and the `autoagent` CLI entry point are isolated and reproducible.
2. **Ollama Endpoint**: All Ollama API calls use `http://127.0.0.1:11434` (never `localhost`) to avoid Windows IPv6 (`::1`) resolution delays and connection failures.
3. **Single Local Model Constraint (8GB VRAM)**: `OLLAMA_MAX_LOADED_MODELS=1` is enforced in configuration and startup scripts. `gpt-oss:20b` (13GB local) is explicitly listed in `models.avoid_models` and rejected by the router if accidentally configured.
4. **Native HTTP Client (`httpx`) for Ollama**: Instead of depending on a thin wrapper library, `OllamaClient` talks directly to Ollama's REST API (`/api/chat`, `/api/embeddings`, `/api/tags`) via `httpx`. This gives full control over timeouts, HTTP status codes (401/403 cloud auth errors vs 5xx vs connection errors), tool-call parsing, and deterministic mocking with `respx`/monkeypatching in tests.

## Model Routing & Reliability
5. **Role-based Fallback Chains**: Each role (`planner`, `critic`, `executor`, `coder`, `summarizer`, `router`) maps to an ordered list of models in `config.yaml`.
6. **Failure Handling**:
   - **Ollama unreachable / connection error**: Retry with exponential backoff up to `max_retries` before raising or falling back.
   - **Cloud auth / billing failures (HTTP 401/402/403 or auth/credits error messages)**: Immediately skip remaining retries for that cloud model and fall back to the next model in the chain (ultimately a local model).
   - **Qwen3 thinking mode**: Local `qwen3` models pass `think: false` to Ollama `/api/chat` (and `<think>...</think>` stripping is kept as defense-in-depth) so structured JSON and tool-calling steps complete in seconds rather than stalling in long reasoning loops.
   - **Malformed JSON / tool calls**: First apply deterministic JSON repair (strip `<think>...</think>` blocks, strip markdown fences, extract balanced `{...}`, fix trailing commas). If still invalid, retry once on the same model with a corrective hint, then fall back to the next model in the chain.

## Workspace, Persistence & Safety
7. **Workspace vs. Runtime Data Separation**:
   - `workspace/` is the sandboxed working directory for user tasks (gitignored). All file tools resolve paths relative to `workspace/` and strictly block path traversal (`..` or absolute paths escaping `workspace/`).
   - `data/` holds the SQLite database (`autoagent.db`), per-task artifacts (`data/tasks/<task_id>/report.md`, `audit.jsonl`, truncated tool outputs in `data/tasks/<task_id>/outputs/`), keeping the user's `workspace/` clean.
8. **Shell Safety Policy**:
   - Shell commands matching `shell_denylist_patterns` (e.g., `rm`, `rm -rf`, `del`, `Remove-Item`, `git push`, package installs, network writes) or referencing paths outside the workspace require explicit approval via the configured `ApprovalChannel`.
   - When an approval request times out or is denied, the command does not execute and fails safe.
   - Safe read/dev commands in the workspace run autonomously without interruption.
9. **Python Execution**: `python_exec` runs in an isolated subprocess inside `workspace/` using the active interpreter (`sys.executable`) with a strict timeout.

## Agent Loop, Queue & Recovery
10. **Structured Loop**: `Plan -> Act -> Observe -> Verify -> Replan` with Pydantic-validated `Plan` and `VerificationResult` models, max 3 replans, step/time/token budgets, and 3-repeat identical tool-call loop detection.
11. **Crash Recovery**: Every task persists its plan, completed step ledger, current step index, budget counters, and conversation checkpoint in SQLite after each step. On daemon startup, any task left in `running` state is recovered to `pending` and resumes from its last persisted checkpoint rather than restarting from zero.
12. **Memory**: Lessons learned from completed tasks are stored in SQLite (`memories` table). If Ollama's `nomic-embed-text` model is available, cosine similarity over embeddings is used; otherwise the system gracefully skips embeddings and falls back to keyword/recency matching.
13. **Approvals & Dashboard**:
    - Approvals are persisted in SQLite (`approvals` table) so CLI (`autoagent approve <id>`), interactive prompts, Telegram bot, and the FastAPI + htmx web dashboard all operate on the same source of truth.
    - When running via `autoagent run` in an interactive terminal, CLI approval prompts work directly (and Telegram can also race/resolve the same approval if configured). When running via `autoagent daemon`, approvals pause the task in `blocked` state and wait for `autoagent approve <id>`, the web dashboard, or Telegram until the timeout expires.
