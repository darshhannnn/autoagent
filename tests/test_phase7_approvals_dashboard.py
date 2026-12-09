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


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_live_dashboard_smoke_submit_approve_view_logs(tmp_path: Path):
    """Live TCP smoke test: real uvicorn dashboard + real Scheduler daemon (submit -> approve -> view logs & report)."""
    import uvicorn

    from autoagent.agent import AutonomousAgent
    from autoagent.scheduler import Scheduler
    from autoagent.schemas import ModelResponse, Plan, PlanStep, ToolCall, VerificationResult
    from autoagent.tools import build_default_registry

    cfg = AppConfig()
    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.approvals.mode = "queue"
    cfg.safety.approval_timeout_seconds = 15.0
    cfg.ensure_dirs()
    queue = TaskQueue(cfg.db_path)

    class ApprovalDemoRouter:
        audit_callback = None
        client = None

        def _emit_audit(self, ev):
            if self.audit_callback:
                self.audit_callback(ev)

        def chat_structured(self, role, messages, schema, **kwargs):
            if schema is Plan:
                return (
                    Plan(
                        goal="Create marker file via restricted command after approval",
                        success_criteria=["approved.txt exists"],
                        steps=[PlanStep(id=1, description="Run approval-gated command")],
                    ),
                    ModelResponse(model="mock", content="{}", total_tokens=10),
                )
            return (
                VerificationResult(passed=True, summary="Approved action executed and verified."),
                ModelResponse(model="mock", content="{}", total_tokens=10),
            )

        def chat(self, role, messages, tools=None, **kwargs):
            has_tool = any(m.get("role") == "tool" for m in messages)
            if not has_tool:
                # Non-allowlisted shell command ('set') requires approval in workspace
                return ModelResponse(
                    model="mock",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="sh1",
                            name="run_shell",
                            arguments={"command": "cmd /c echo dashboard_approved> approved.txt"},
                        )
                    ],
                    total_tokens=10,
                )
            return ModelResponse(model="mock", content="Created approved.txt after dashboard approval.", total_tokens=10)

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app = create_app(cfg, queue)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    sched = Scheduler(
        cfg,
        queue,
        agent_factory=lambda _t, approval_cb, on_ev: AutonomousAgent(
            cfg,
            router=ApprovalDemoRouter(),
            registry=build_default_registry(cfg, include_extended=False),
            approval_callback=approval_cb,
            on_event=on_ev,
        ),
    )
    sched_thread = threading.Thread(
        target=lambda: sched.run_forever(install_signals=False, poll_interval=0.1),
        daemon=True,
    )
    sched_thread.start()

    try:
        with httpx.Client(base_url=base_url, timeout=5.0) as http:
            # Wait for live uvicorn server to accept connections
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                try:
                    if http.get("/api/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.1)
            assert http.get("/").status_code == 200

            # 1. Submit task via real HTTP POST /tasks
            r_sub = http.post("/tasks", data={"prompt": "Live dashboard smoke task"})
            assert r_sub.status_code == 200
            tasks = http.get("/api/tasks").json()
            assert len(tasks) == 1
            tid = tasks[0]["id"]

            # 2. Wait for task to block on approval and appear in /partials/approvals
            aid = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                apprs = http.get("/api/approvals").json()
                pending = [a for a in apprs if a["task_id"] == tid and a["status"] == "pending"]
                if pending:
                    aid = pending[0]["id"]
                    break
                time.sleep(0.1)
            assert aid is not None, "Expected pending approval to appear in dashboard"

            r_part = http.get("/partials/approvals")
            assert r_part.status_code == 200
            assert aid in r_part.text

            # 3. Approve over live HTTP POST /approvals/{aid}/approve
            r_app = http.post(f"/approvals/{aid}/approve")
            assert r_app.status_code == 200

            # 4. Wait for task to complete DONE
            final_task = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                all_t = http.get("/api/tasks").json()
                cur = next((t for t in all_t if t["id"] == tid), None)
                if cur and cur["status"] in ("done", "done_unverified", "failed"):
                    final_task = cur
                    break
                time.sleep(0.1)
            assert final_task is not None and final_task["status"] in ("done", "done_unverified"), f"Unexpected task state: {final_task}"
            assert (cfg.task_workspace_path(tid) / "approved.txt").exists()

            # 5. View live logs and rendered report.md over HTTP
            r_logs_html = http.get(f"/partials/logs/{tid}")
            assert r_logs_html.status_code == 200
            assert "task_finished" in r_logs_html.text
            assert "Task Report:" in r_logs_html.text

            r_logs_json = http.get(f"/api/tasks/{tid}/logs").json()
            assert any(entry["event_type"] == "task_finished" for entry in r_logs_json)
    finally:
        sched.stop()
        server.should_exit = True
        sched_thread.join(timeout=5)
        srv_thread.join(timeout=5)


def test_live_telegram_approval_smoke_over_real_http(tmp_path: Path):
    """Live TCP smoke test for TelegramApprovalChannel wired into Scheduler (approve + deny flows over real HTTP)."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from autoagent.agent import AutonomousAgent
    from autoagent.scheduler import Scheduler
    from autoagent.schemas import ModelResponse, Plan, PlanStep, ToolCall, VerificationResult
    from autoagent.tools import build_default_registry

    sent_messages: list[dict] = []
    queued_updates: list[dict] = []
    lock = threading.Lock()
    next_uid = [100]

    class LocalTelegramBotAPI(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/botSMOKE_TOKEN/sendMessage":
                with lock:
                    sent_messages.append(body)
                payload = json.dumps({"ok": True, "result": {"message_id": len(sent_messages)}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.startswith("/botSMOKE_TOKEN/getUpdates"):
                with lock:
                    batch = list(queued_updates)
                    queued_updates.clear()
                payload = json.dumps({"ok": True, "result": batch}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

    tg_server = ThreadingHTTPServer(("127.0.0.1", 0), LocalTelegramBotAPI)
    tg_port = tg_server.server_address[1]
    tg_thread = threading.Thread(target=tg_server.serve_forever, daemon=True)
    tg_thread.start()

    cfg = AppConfig()
    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.safety.approval_timeout_seconds = 10.0
    cfg.ensure_dirs()
    queue = TaskQueue(cfg.db_path)

    def make_tg_approval_cb(task):
        def handle(action_type: str, action_detail: str, reason: str) -> bool:
            appr = queue.create_approval(task.id, action_type, action_detail, reason)
            queue.set_status(task.id, TaskStatus.BLOCKED)
            ch = TelegramApprovalChannel(
                "SMOKE_TOKEN",
                "424242",
                task_queue=queue,
                poll_interval=0.05,
                api_base_url=f"http://127.0.0.1:{tg_port}",
            )
            decision, by = ch.wait_for_decision(appr, timeout_seconds=10.0)
            queue.resolve_approval(appr.id, decision, decided_by=by)
            queue.set_status(task.id, TaskStatus.RUNNING)
            setattr(handle, "last_status", decision.value)
            setattr(handle, "last_decided_by", by)
            return decision == ApprovalStatus.APPROVED

        return handle

    class SimpleShellRouter:
        audit_callback = None
        client = None

        def _emit_audit(self, ev):
            if self.audit_callback:
                self.audit_callback(ev)

        def chat_structured(self, role, messages, schema, **kwargs):
            if schema is Plan:
                return (
                    Plan(
                        goal="Run gated command",
                        success_criteria=["command completed"],
                        steps=[PlanStep(id=1, description="Run gated command")],
                    ),
                    ModelResponse(model="mock", content="{}", total_tokens=10),
                )
            return (
                VerificationResult(passed=True, summary="Verified"),
                ModelResponse(model="mock", content="{}", total_tokens=10),
            )

        def chat(self, role, messages, tools=None, **kwargs):
            if not any(m.get("role") == "tool" for m in messages):
                return ModelResponse(
                    model="mock",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="sh1",
                            name="run_shell",
                            arguments={"command": "cmd /c echo tg_ok> tg_approved.txt"},
                        )
                    ],
                    total_tokens=10,
                )
            return ModelResponse(model="mock", content="Done.", total_tokens=10)

    sched = Scheduler(
        cfg,
        queue,
        agent_factory=lambda _t, approval_cb, on_ev: AutonomousAgent(
            cfg,
            router=SimpleShellRouter(),
            registry=build_default_registry(cfg, include_extended=False),
            approval_callback=approval_cb,
            on_event=on_ev,
        ),
        approval_channel_factory=make_tg_approval_cb,
    )

    try:
        # 1. Approve flow over live HTTP
        t_ok = queue.add_task("Telegram approve smoke task")

        def responder_approve():
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                pending = queue.list_approvals(status=ApprovalStatus.PENDING, task_id=t_ok.id)
                if pending and sent_messages:
                    aid = pending[0].id
                    with lock:
                        next_uid[0] += 1
                        queued_updates.append(
                            {"update_id": next_uid[0], "message": {"chat": {"id": 424242}, "text": f"/approve {aid}"}}
                        )
                    return
                time.sleep(0.05)

        th = threading.Thread(target=responder_approve, daemon=True)
        th.start()
        res_ok = sched.run_once()
        th.join(timeout=5)

        assert res_ok is not None and res_ok.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED)
        assert (cfg.task_workspace_path(t_ok.id) / "tg_approved.txt").exists()
        assert any("autoagent Approval Required" in m["text"] for m in sent_messages)
        assert any(m["text"].startswith("Approved ") for m in sent_messages)
        assert queue.list_approvals(task_id=t_ok.id)[0].decided_by == "telegram"

        # 2. Deny flow over live HTTP
        sent_before = len(sent_messages)
        t_deny = queue.add_task("Telegram deny smoke task")

        def responder_deny():
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                pending = queue.list_approvals(status=ApprovalStatus.PENDING, task_id=t_deny.id)
                if pending and len(sent_messages) > sent_before:
                    aid = pending[0].id
                    with lock:
                        next_uid[0] += 1
                        queued_updates.append(
                            {"update_id": next_uid[0], "message": {"chat": {"id": 424242}, "text": f"/deny {aid}"}}
                        )
                    return
                time.sleep(0.05)

        th2 = threading.Thread(target=responder_deny, daemon=True)
        th2.start()
        res_deny = sched.run_once()
        th2.join(timeout=5)

        assert res_deny is not None and res_deny.status == TaskStatus.FAILED
        assert any(m["text"].startswith("Denied ") for m in sent_messages[sent_before:])
        assert queue.list_approvals(task_id=t_deny.id)[0].status == ApprovalStatus.DENIED
    finally:
        tg_server.shutdown()


def test_live_telegram_real_bot_api_if_configured():
    """Optional real Telegram Bot API smoke test (runs when TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID are set)."""
    import os
    import pytest

    token = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("AUTOAGENT_TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("AUTOAGENT_TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        pytest.skip("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not configured; loopback HTTP Telegram smoke test covers protocol")

    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"https://api.telegram.org/bot{token}/getMe")
        assert r.status_code == 200 and r.json().get("ok") is True
        r_send = client.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": "autoagent live smoke test ping"},
        )
        assert r_send.status_code == 200 and r_send.json().get("ok") is True
