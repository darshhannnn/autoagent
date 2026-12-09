"""FastAPI + HTML/htmx local web dashboard for monitoring queue, live logs, approvals, and submitting tasks."""

from __future__ import annotations

import html
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from autoagent.config import AppConfig
from autoagent.queue import TaskQueue
from autoagent.schemas import ApprovalStatus

_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>autoagent Dashboard</title>
  <script src="https://unpkg.com/htmx.org@2.0.3"></script>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; --border:#334155; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); }
    header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
    header h1 { margin:0; font-size:1.25rem; color:var(--accent); }
    main { max-width:1280px; margin:20px auto; padding:0 20px; display:grid; grid-template-columns: 1.3fr 1fr; gap:20px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:20px; }
    h2 { margin:0 0 12px 0; font-size:1rem; color:#f8fafc; }
    textarea { width:100%; min-height:72px; background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px; font-family:inherit; }
    button { background:var(--accent); color:#0f172a; border:none; border-radius:6px; padding:8px 14px; font-weight:600; cursor:pointer; }
    button.approve { background:var(--ok); color:#052e16; }
    button.deny, button.cancel { background:var(--err); color:#fff; }
    button.secondary { background:#334155; color:var(--text); }
    table { width:100%; border-collapse:collapse; font-size:0.88rem; }
    th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); vertical-align:top; }
    .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:600; text-transform:uppercase; }
    .st-pending { background:#422006; color:#fbbf24; }
    .st-running { background:#082f49; color:#38bdf8; }
    .st-blocked { background:#4a044e; color:#f0abfc; }
    .st-done { background:#052e16; color:#4ade80; }
    .st-done_unverified { background:#422006; color:#fde047; }
    .st-failed { background:#450a0a; color:#f87171; }
    .st-cancelled { background:#1e293b; color:#94a3b8; }
    .log-box { background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:10px; max-height:520px; overflow:auto; font-family: ui-monospace, Consolas, monospace; font-size:0.8rem; white-space:pre-wrap; }
    .appr-item { border:1px solid var(--warn); border-radius:8px; padding:10px; margin-bottom:10px; background:#1c1917; }
    .muted { color:var(--muted); font-size:0.82rem; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>autoagent Local Dashboard</h1>
    <span class="muted">Ollama: __OLLAMA_URL__ | Workspace: __WORKSPACE__</span>
  </header>
  <main>
    <section>
      <div class="card">
        <h2>Submit New Task</h2>
        <form hx-post="/tasks" hx-target="#queue-container" hx-swap="innerHTML" hx-on::after-request="this.reset()">
          <textarea name="prompt" placeholder="Describe the task to run autonomously..." required></textarea>
          <div style="margin-top:10px;">
            <button type="submit">Enqueue Task</button>
          </div>
        </form>
      </div>

      <div class="card">
        <h2>Pending Approvals</h2>
        <div id="approvals-container" hx-get="/partials/approvals" hx-trigger="load, every 2s" hx-swap="innerHTML">
          Loading approvals...
        </div>
      </div>

      <div class="card">
        <h2>Task Queue</h2>
        <div id="queue-container" hx-get="/partials/queue" hx-trigger="load, every 2s" hx-swap="innerHTML">
          Loading queue...
        </div>
      </div>
    </section>

    <section>
      <div class="card">
        <h2>Live Logs & Report</h2>
        <div id="logs-container">
          <p class="muted">Select a task from the queue to inspect live logs and its report.md.</p>
        </div>
      </div>
    </section>
  </main>
</body>
</html>
"""


def _render_queue_html(queue: TaskQueue) -> str:
    tasks = queue.list_tasks(limit=30)
    if not tasks:
        return '<p class="muted">No tasks in queue yet.</p>'

    rows: list[str] = []
    for t in tasks:
        st = html.escape(t.status.value)
        tid = html.escape(t.id)
        prompt = html.escape(t.prompt[:120] + ("..." if len(t.prompt) > 120 else ""))
        cancel_btn = ""
        if t.status.value in ("pending", "running", "blocked"):
            cancel_btn = (
                f'<button class="cancel" style="padding:4px 8px;font-size:0.75rem;" '
                f'hx-post="/tasks/{tid}/cancel" hx-target="#queue-container" hx-swap="innerHTML">Cancel</button>'
            )
        rows.append(
            f"<tr>"
            f'<td><code>{tid}</code></td>'
            f'<td><span class="badge st-{st}">{st}</span></td>'
            f"<td>{t.steps_taken} / r:{t.replan_count}</td>"
            f"<td>{prompt}</td>"
            f'<td style="white-space:nowrap;">'
            f'<button class="secondary" style="padding:4px 8px;font-size:0.75rem;margin-right:4px;" '
            f'hx-get="/partials/logs/{tid}" hx-target="#logs-container" hx-swap="innerHTML">Logs</button>'
            f"{cancel_btn}"
            f"</td></tr>"
        )
    return (
        "<table><thead><tr><th>ID</th><th>Status</th><th>Steps</th><th>Prompt</th><th>Actions</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _render_approvals_html(queue: TaskQueue) -> str:
    approvals = queue.list_approvals(status=ApprovalStatus.PENDING)
    if not approvals:
        return '<p class="muted">No pending approval requests.</p>'

    blocks: list[str] = []
    for a in approvals:
        aid = html.escape(a.id)
        tid = html.escape(a.task_id)
        atype = html.escape(a.action_type)
        detail = html.escape(a.action_detail)
        reason = html.escape(a.reason)
        blocks.append(
            f'<div class="appr-item">'
            f"<div><strong>{aid}</strong> (task <code>{tid}</code>) — <em>{atype}</em></div>"
            f'<div style="margin:6px 0;"><code>{detail}</code></div>'
            f'<div class="muted" style="margin-bottom:8px;">Reason: {reason}</div>'
            f'<button class="approve" style="margin-right:6px;" '
            f'hx-post="/approvals/{aid}/approve" hx-target="#approvals-container" hx-swap="innerHTML">Approve</button>'
            f'<button class="deny" '
            f'hx-post="/approvals/{aid}/deny" hx-target="#approvals-container" hx-swap="innerHTML">Deny</button>'
            f"</div>"
        )
    return "".join(blocks)


def _render_logs_html(queue: TaskQueue, task_id: str) -> str:
    task = queue.get_task(task_id)
    if task is None:
        return f'<p class="muted">Task <code>{html.escape(task_id)}</code> not found.</p>'

    logs = queue.get_logs(task_id, limit=200)
    log_lines = [
        f"[{entry['ts']}] [{entry['event_type']}] {entry['message']}"
        for entry in logs
    ]
    log_body = html.escape("\n".join(log_lines) if log_lines else "(no log entries yet)")

    report_section = ""
    if task.report_path and Path(task.report_path).exists():
        try:
            rep = Path(task.report_path).read_text(encoding="utf-8", errors="replace")
            report_section = f"<h3>Report ({html.escape(task.report_path)})</h3><div class='log-box'>{html.escape(rep)}</div>"
        except OSError:
            pass

    poll_attr = (
        f'hx-get="/partials/logs/{html.escape(task_id)}" hx-trigger="every 2s" hx-swap="outerHTML"'
        if task.status.value in ("pending", "running", "blocked")
        else ""
    )
    return (
        f"<div {poll_attr}>"
        f"<p><strong>{html.escape(task.id)}</strong> — "
        f'<span class="badge st-{html.escape(task.status.value)}">{html.escape(task.status.value)}</span></p>'
        f"<p class='muted'>{html.escape(task.prompt)}</p>"
        f"<div class='log-box'>{log_body}</div>"
        f"{report_section}"
        f"</div>"
    )


def create_app(config: AppConfig, queue: TaskQueue | None = None) -> FastAPI:
    config.ensure_dirs()
    task_queue = queue or TaskQueue(config.db_path)

    app = FastAPI(title="autoagent Dashboard", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (
            _INDEX_HTML.replace("__OLLAMA_URL__", html.escape(config.ollama.base_url)).replace(
                "__WORKSPACE__", html.escape(str(config.workspace_path))
            )
        )

    @app.get("/partials/queue", response_class=HTMLResponse)
    def partial_queue() -> str:
        return _render_queue_html(task_queue)

    @app.get("/partials/approvals", response_class=HTMLResponse)
    def partial_approvals() -> str:
        return _render_approvals_html(task_queue)

    @app.get("/partials/logs/{task_id}", response_class=HTMLResponse)
    def partial_logs(task_id: str) -> str:
        return _render_logs_html(task_queue, task_id)

    @app.post("/tasks", response_class=HTMLResponse)
    def submit_task(prompt: str = Form(...)) -> str:
        text = prompt.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Task prompt cannot be empty")
        task_queue.add_task(text)
        return _render_queue_html(task_queue)

    @app.post("/tasks/{task_id}/cancel", response_class=HTMLResponse)
    def cancel_task(task_id: str) -> str:
        task_queue.cancel_task(task_id)
        return _render_queue_html(task_queue)

    @app.post("/approvals/{approval_id}/approve", response_class=HTMLResponse)
    def approve_action(approval_id: str) -> str:
        task_queue.resolve_approval(approval_id, ApprovalStatus.APPROVED, decided_by="dashboard")
        return _render_approvals_html(task_queue)

    @app.post("/approvals/{approval_id}/deny", response_class=HTMLResponse)
    def deny_action(approval_id: str) -> str:
        task_queue.resolve_approval(approval_id, ApprovalStatus.DENIED, decided_by="dashboard")
        return _render_approvals_html(task_queue)

    # --- JSON API endpoints ---

    @app.get("/api/health")
    def api_health() -> dict[str, object]:
        return {"status": "ok", "workspace": str(config.workspace_path), "ollama": config.ollama.base_url}

    @app.get("/api/tasks")
    def api_list_tasks(limit: int = 50) -> list[dict]:
        return [t.model_dump() for t in task_queue.list_tasks(limit=limit)]

    @app.post("/api/tasks")
    async def api_create_task(request: Request) -> dict:
        body = await request.json()
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Missing prompt")
        return task_queue.add_task(prompt).model_dump()

    @app.get("/api/tasks/{task_id}/logs")
    def api_task_logs(task_id: str, limit: int = 200) -> list[dict]:
        return task_queue.get_logs(task_id, limit=limit)

    @app.get("/api/approvals")
    def api_approvals() -> list[dict]:
        return [a.model_dump() for a in task_queue.list_approvals()]

    return app
