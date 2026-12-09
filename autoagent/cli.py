"""Rich CLI interface for autoagent."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from autoagent.agent import AutonomousAgent
from autoagent.config import AppConfig, load_config
from autoagent.queue import TaskQueue
from autoagent.scheduler import Scheduler, _format_event_message
from autoagent.schemas import ApprovalStatus, TaskStatus

app = typer.Typer(name="autoagent", help="Autonomous local AI agent powered by Ollama.", no_args_is_help=True)
console = Console()


def _status_style(status: str) -> str:
    return {
        "pending": "yellow",
        "running": "cyan",
        "blocked": "magenta",
        "done": "green",
        "done_unverified": "yellow",
        "failed": "red",
        "cancelled": "dim",
        "approved": "green",
        "denied": "red",
        "timeout": "red",
    }.get(status, "white")


def _load_cfg(config_path: Optional[Path]) -> AppConfig:
    cfg = load_config(config_path)
    cfg.ensure_dirs()
    return cfg


def _interactive_cli_approval(queue: TaskQueue, task_id: str, cfg: AppConfig):
    """Build an approval callback that prompts in CLI (or uses pluggable approvals module)."""
    try:
        from autoagent.approvals import build_approval_handler

        return build_approval_handler(cfg, queue, task_id=task_id, interactive=True)
    except ImportError:
        pass

    def ask(action_type: str, action_detail: str, reason: str) -> bool:
        appr = queue.create_approval(task_id, action_type, action_detail, reason)
        queue.set_status(task_id, TaskStatus.BLOCKED)
        console.print(
            Panel(
                f"[bold yellow]Action Type:[/] {action_type}\n"
                f"[bold yellow]Detail:[/] {action_detail}\n"
                f"[bold yellow]Reason:[/] {reason}\n"
                f"[dim]Approval ID: {appr.id}[/]",
                title="Approval Required",
                border_style="yellow",
            )
        )
        if not sys.stdin.isatty():
            queue.resolve_approval(appr.id, ApprovalStatus.DENIED, decided_by="non_interactive")
            queue.set_status(task_id, TaskStatus.RUNNING)
            return False
        ans = typer.confirm("Approve this action?", default=False)
        status = ApprovalStatus.APPROVED if ans else ApprovalStatus.DENIED
        queue.resolve_approval(appr.id, status, decided_by="cli_prompt")
        queue.set_status(task_id, TaskStatus.RUNNING)
        return ans

    return ask


@app.command("run")
def cmd_run(
    task: str = typer.Argument(..., help="Task description for the agent to complete."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    max_steps: Optional[int] = typer.Option(None, "--max-steps", help="Override step budget for this task"),
    max_time: Optional[float] = typer.Option(None, "--max-time", help="Override active time budget (seconds) for this task"),
    no_interactive: bool = typer.Option(False, "--no-interactive", help="Do not prompt interactively for approvals"),
    no_coder: bool = typer.Option(False, "--no-coder", help="Disable delegate_to_coder tool for this run"),
    shared_workspace: bool = typer.Option(False, "--shared-workspace", help="Run directly in root workspace/ instead of workspace/<task_id>/"),
) -> None:
    """Run a single task end-to-end immediately with live Rich output."""
    cfg = _load_cfg(config)
    if max_steps is not None:
        cfg.budgets.max_steps = max_steps
    if max_time is not None:
        cfg.budgets.max_time_seconds = max_time
        cfg.budgets.research_max_time_seconds = max_time
    if no_coder:
        cfg.tools.enable_delegate_to_coder = False
    if shared_workspace:
        cfg.workspace.isolate_per_task = False

    queue = TaskQueue(cfg.db_path)
    record = queue.add_task(task)
    queue.set_status(record.id, TaskStatus.RUNNING)
    task_ws = cfg.task_workspace_path(record.id)
    console.print(Panel(f"[bold]{task}[/]\n[dim]Task ID: {record.id} | Workspace: {task_ws}[/]", title="autoagent run"))

    def on_event(event_type: str, data: dict[str, Any]) -> None:
        msg = _format_event_message(event_type, data)
        queue.append_log(record.id, event_type, msg, payload=data)
        color = {
            "planning": "cyan",
            "plan_ready": "blue",
            "step_started": "bold white",
            "tool_start": "dim cyan",
            "tool_end": "dim",
            "verifying": "magenta",
            "verified": "green",
            "replanning": "yellow",
            "task_finished": "bold",
        }.get(event_type, "white")
        console.print(f"[{color}][{event_type}][/] {msg}")

    if no_interactive:
        def deny_cb(action_type: str, action_detail: str, reason: str) -> bool:
            appr = queue.create_approval(record.id, action_type, action_detail, reason)
            queue.resolve_approval(appr.id, ApprovalStatus.DENIED, decided_by="no_interactive")
            console.print(f"[red]Approval required ({reason}) — denied in --no-interactive mode.[/]")
            return False
        approval_cb = deny_cb
    else:
        approval_cb = _interactive_cli_approval(queue, record.id, cfg)

    # Wire MCP tools & memory store if available
    from autoagent.models import OllamaClient
    from autoagent.tools import build_default_registry

    client = OllamaClient(cfg)
    registry = build_default_registry(cfg)
    mcp_manager = None
    try:
        from autoagent.mcp_client import MCPClientManager

        if cfg.mcp_servers:
            mcp_manager = MCPClientManager(cfg)
            mcp_manager.register_tools(registry)
    except Exception:
        mcp_manager = None

    memory_store = None
    try:
        from autoagent.memory import MemoryStore

        memory_store = MemoryStore(cfg.db_path, client=client)
    except Exception:
        memory_store = None

    agent = AutonomousAgent(
        cfg,
        client=client,
        registry=registry,
        approval_callback=approval_cb,
        memory_store=memory_store,
        on_event=on_event,
        non_interactive=no_interactive,
    )
    try:
        res = agent.run(
            task,
            task_id=record.id,
            checkpoint_callback=lambda cp: queue.update_checkpoint(record.id, cp),
            cancel_check=lambda: queue.is_cancelled(record.id),
        )
        queue.complete_task(
            record.id,
            res.status,
            result=res.result,
            error=res.error,
            report_path=str(res.report_path or ""),
            steps_taken=res.steps_taken,
            tokens_used=res.tokens_used,
            elapsed_seconds=res.elapsed_seconds,
            replan_count=res.replan_count,
        )
    finally:
        agent.close()
        client.close()
        if mcp_manager is not None:
            mcp_manager.close()

    style = _status_style(res.status.value)
    summary_body = (
        f"[bold {style}]Status:[/] {res.status.value}\n"
        f"[bold]Steps:[/] {res.steps_taken} | [bold]Tokens:[/] {res.tokens_used} | "
        f"[bold]Time:[/] {res.elapsed_seconds:.1f}s | [bold]Replans:[/] {res.replan_count}\n"
        f"[bold]Files changed:[/] {', '.join(res.files_changed) if res.files_changed else 'None'}\n"
        f"[bold]Workspace:[/] {res.workspace_path or task_ws}\n"
        f"[bold]Report:[/] {res.report_path}\n"
    )
    if res.result:
        summary_body += f"\n[bold]Result:[/] {res.result}"
    if res.error:
        summary_body += f"\n[bold red]Error:[/] {res.error}"
    console.print(Panel(summary_body, title=f"Task {record.id} Summary", border_style=style))

    if res.status not in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED):
        raise typer.Exit(code=1)


@app.command("add")
def cmd_add(
    task: str = typer.Argument(..., help="Task description to enqueue."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Add a task to the persistent SQLite queue for the daemon to execute."""
    cfg = _load_cfg(config)
    queue = TaskQueue(cfg.db_path)
    record = queue.add_task(task)
    console.print(f"[green]Enqueued task[/] [bold]{record.id}[/]: {record.prompt}")


@app.command("daemon")
def cmd_daemon(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    poll_interval: Optional[float] = typer.Option(None, "--poll-interval", help="Override poll interval seconds"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable verbose logging"),
) -> None:
    """Run the unattended scheduler daemon polling the task queue."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = _load_cfg(config)
    console.print(
        Panel(
            f"Polling queue at [bold]{cfg.db_path}[/]\n"
            f"Workspace: [bold]{cfg.workspace_path}[/]\n"
            f"Concurrency: {cfg.scheduler.concurrency} | Ollama: {cfg.ollama.base_url}",
            title="autoagent daemon",
            border_style="cyan",
        )
    )

    def on_event(event_type: str, data: dict[str, Any]) -> None:
        tid = data.get("task_id", "")
        console.print(f"[dim]{tid}[/] [{event_type}] {_format_event_message(event_type, data)}")

    scheduler = Scheduler(cfg, on_event=on_event)
    scheduler.run_forever(poll_interval=poll_interval)


@app.command("status")
def cmd_status(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    limit: int = typer.Option(25, "--limit", "-n", help="Max tasks to show"),
) -> None:
    """Show task queue status and pending approvals."""
    cfg = _load_cfg(config)
    queue = TaskQueue(cfg.db_path)
    tasks = queue.list_tasks(limit=limit)

    table = Table(title="autoagent Task Queue")
    table.add_column("ID", style="bold")
    table.add_column("Status")
    table.add_column("Steps", justify="right")
    table.add_column("Replans", justify="right")
    table.add_column("Retries", justify="right")
    table.add_column("Prompt")

    for t in tasks:
        st = f"[{_status_style(t.status.value)}]{t.status.value}[/]"
        prompt_preview = (t.prompt[:65] + "...") if len(t.prompt) > 68 else t.prompt
        table.add_row(t.id, st, str(t.steps_taken), str(t.replan_count), str(t.retries), prompt_preview)

    console.print(table)

    pending_approvals = queue.list_approvals(status=ApprovalStatus.PENDING)
    if pending_approvals:
        atable = Table(title="Pending Approvals", border_style="yellow")
        atable.add_column("Approval ID", style="bold yellow")
        atable.add_column("Task ID")
        atable.add_column("Type")
        atable.add_column("Detail")
        atable.add_column("Reason")
        for a in pending_approvals:
            atable.add_row(a.id, a.task_id, a.action_type, a.action_detail[:50], a.reason[:60])
        console.print(atable)


@app.command("logs")
def cmd_logs(
    task_id: str = typer.Argument(..., help="Task ID to inspect."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    limit: int = typer.Option(100, "--limit", "-n", help="Max log lines"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow live logs until task completes"),
) -> None:
    """Display structured logs and report location for a task."""
    cfg = _load_cfg(config)
    queue = TaskQueue(cfg.db_path)
    task = queue.get_task(task_id)
    if task is None:
        console.print(f"[red]Task not found:[/] {task_id}")
        raise typer.Exit(code=1)

    console.print(f"[bold]Task {task.id}[/] ([{_status_style(task.status.value)}]{task.status.value}[/]): {task.prompt}")
    if task.report_path:
        console.print(f"[dim]Report: {task.report_path}[/]")

    last_id = 0
    while True:
        logs = queue.get_logs(task_id, limit=limit)
        for entry in logs:
            if entry["id"] <= last_id:
                continue
            last_id = entry["id"]
            console.print(f"[dim]{entry['ts']}[/] [cyan]{entry['event_type']}[/] {entry['message']}")
        if not follow:
            break
        refreshed = queue.get_task(task_id)
        if refreshed and refreshed.status in (TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.CANCELLED):
            break
        time.sleep(1.0)


@app.command("approve")
def cmd_approve(
    id_or_task: str = typer.Argument(..., help="Approval ID or Task ID with a pending approval."),
    deny: bool = typer.Option(False, "--deny", help="Deny instead of approving"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Approve (or deny with --deny) a pending approval request."""
    cfg = _load_cfg(config)
    queue = TaskQueue(cfg.db_path)
    decision = ApprovalStatus.DENIED if deny else ApprovalStatus.APPROVED
    rec = queue.resolve_approval(id_or_task, decision, decided_by="cli")
    if rec is None:
        console.print(f"[red]No pending approval found for:[/] {id_or_task}")
        raise typer.Exit(code=1)
    color = "green" if decision == ApprovalStatus.APPROVED else "red"
    console.print(f"[{color}]Approval {rec.id} (task {rec.task_id}) marked {decision.value}.[/]")


@app.command("cancel")
def cmd_cancel(
    task_id: str = typer.Argument(..., help="Task ID to cancel."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
) -> None:
    """Cancel a pending, running, or blocked task."""
    cfg = _load_cfg(config)
    queue = TaskQueue(cfg.db_path)
    ok = queue.cancel_task(task_id)
    if not ok:
        console.print(f"[red]Could not cancel task (not found or already finished):[/] {task_id}")
        raise typer.Exit(code=1)
    console.print(f"[yellow]Cancelled task[/] [bold]{task_id}[/]")


@app.command("dashboard")
def cmd_dashboard(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml"),
    host: Optional[str] = typer.Option(None, "--host", help="Bind host"),
    port: Optional[int] = typer.Option(None, "--port", help="Bind port"),
) -> None:
    """Start the local FastAPI + htmx web dashboard."""
    import uvicorn

    from autoagent.web.app import create_app

    cfg = _load_cfg(config)
    bind_host = host or cfg.dashboard.host
    bind_port = port or cfg.dashboard.port
    console.print(f"[cyan]Starting autoagent dashboard at http://{bind_host}:{bind_port}[/]")
    uvicorn.run(create_app(cfg), host=bind_host, port=bind_port)


if __name__ == "__main__":
    app()
