"""Phase 7 tests: CLI/Telegram/Queue approval channels with fail-safe timeout, and FastAPI + htmx dashboard."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import httpx
import respx
from fastapi.testclient import TestClient

from autoagent.approvals import (
    CLIApprovalChannel,
    QueueApprovalChannel,
    TelegramApprovalChannel,
    build_approval_handler,
)
from autoagent.config import AppConfig
from autoagent.queue import TaskQueue
from autoagent.schemas import ApprovalStatus, TaskStatus
from autoagent.web.app import create_app


def test_cli_approval_approve_deny_and_timeout(tmp_path: Path):
    q = TaskQueue(tmp_path / "q.db")
    t = q.add_task("delete file")
    a1 = q.create_approval(t.id, "shell", "rm -rf x", "destructive")

    ch_yes = CLIApprovalChannel(input_fn=lambda _: "y", is_tty=True)
    status, by = ch_yes.wait_for_decision(a1, timeout_seconds=5.0)
    assert status == ApprovalStatus.APPROVED and by == "cli_prompt"

    ch_no = CLIApprovalChannel(input_fn=lambda _: "n", is_tty=True)
    status, _ = ch_no.wait_for_decision(a1, timeout_seconds=5.0)
    assert status == ApprovalStatus.DENIED

    def slow_input(_: str) -> str:
        time.sleep(5)
        return "y"

    ch_timeout = CLIApprovalChannel(input_fn=slow_input, is_tty=True)
    status, _ = ch_timeout.wait_for_decision(a1, timeout_seconds=0.2)
    assert status == ApprovalStatus.TIMEOUT


def test_queue_approval_blocks_and_fails_safe_on_timeout(tmp_path: Path):
    cfg = AppConfig()
    cfg.safety.approval_timeout_seconds = 0.25
    cfg.approvals.mode = "queue"
    q = TaskQueue(tmp_path / "q.db")
    t = q.add_task("rm -rf test")
    q.set_status(t.id, TaskStatus.RUNNING)

    handler = build_approval_handler(cfg, q, task_id=t.id, interactive=False)
    approved = handler("shell", "rm -rf test", "destructive")
    assert approved is False
    approvals = q.list_approvals(task_id=t.id)
    assert len(approvals) == 1
    assert approvals[0].status == ApprovalStatus.TIMEOUT


def test_queue_approval_approved_externally(tmp_path: Path):
    cfg = AppConfig()
    cfg.safety.approval_timeout_seconds = 5.0
    cfg.approvals.mode = "queue"
    q = TaskQueue(tmp_path / "q.db")
    t = q.add_task("git push")
    q.set_status(t.id, TaskStatus.RUNNING)

    def approve_later():
        for _ in range(30):
            pending = q.list_approvals(status=ApprovalStatus.PENDING, task_id=t.id)
            if pending:
                q.resolve_approval(pending[0].id, ApprovalStatus.APPROVED, decided_by="dashboard")
                return
            time.sleep(0.05)

    bg = threading.Thread(target=approve_later, daemon=True)
    bg.start()

    handler = build_approval_handler(cfg, q, task_id=t.id, interactive=False)
    assert handler("shell", "git push origin main", "restricted") is True
    bg.join(timeout=2)


@respx.mock
def test_telegram_approval_channel(tmp_path: Path):
    q = TaskQueue(tmp_path / "q.db")
    t = q.add_task("rm -rf tmp")
    appr = q.create_approval(t.id, "shell", "rm -rf tmp", "destructive")

    respx.post("https://api.telegram.org/botTEST_TOKEN/sendMessage").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    respx.get("https://api.telegram.org/botTEST_TOKEN/getUpdates").mock(
        return_value=httpx.Response(
            200,
            json={
                "ok": True,
                "result": [
                    {
                        "update_id": 1001,
                        "message": {
                            "chat": {"id": 99999},
                            "text": f"/approve {appr.id}",
                        },
                    }
                ],
            },
        )
    )

    ch = TelegramApprovalChannel("TEST_TOKEN", "99999", task_queue=q, poll_interval=0.05)
    status, by = ch.wait_for_decision(appr, timeout_seconds=3.0)
    assert status == ApprovalStatus.APPROVED
    assert by == "telegram"


def test_dashboard_fastapi_endpoints_and_htmx_flows(tmp_path: Path):
    cfg = AppConfig()
    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.ensure_dirs()
    q = TaskQueue(cfg.db_path)

    app = create_app(cfg, q)
    client = TestClient(app)

    # Index renders
    r = client.get("/")
    assert r.status_code == 200
    assert "autoagent Local Dashboard" in r.text

    # Submit task via HTML form
    r = client.post("/tasks", data={"prompt": "Write hello.py"})
    assert r.status_code == 200
    assert "Write hello.py" in r.text

    tasks = client.get("/api/tasks").json()
    assert len(tasks) == 1
    tid = tasks[0]["id"]

    # Create pending approval and approve via dashboard
    appr = q.create_approval(tid, "shell", "rm -rf bad", "destructive")
    r = client.get("/partials/approvals")
    assert appr.id in r.text

    r = client.post(f"/approvals/{appr.id}/approve")
    assert r.status_code == 200
    assert q.get_approval(appr.id).status == ApprovalStatus.APPROVED  # type: ignore[union-attr]

    # Logs partial
    r = client.get(f"/partials/logs/{tid}")
    assert r.status_code == 200
    assert "task_queued" in r.text

    # Cancel task via dashboard
    r = client.post(f"/tasks/{tid}/cancel")
    assert r.status_code == 200
    assert q.get_task(tid).status == TaskStatus.CANCELLED  # type: ignore[union-attr]
