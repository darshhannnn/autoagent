"""Phase 4 tests: SQLite task queue, scheduler daemon, crash recovery (real kill/restart), and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from autoagent.agent import AutonomousAgent
from autoagent.cli import app as cli_app
from autoagent.config import AppConfig
from autoagent.models import ModelRouter
from autoagent.queue import TaskQueue
from autoagent.scheduler import Scheduler
from autoagent.schemas import (
    ApprovalStatus,
    ModelResponse,
    Plan,
    PlanStep,
    TaskStatus,
    ToolCall,
    VerificationResult,
)
from autoagent.tools import build_default_registry


class ScriptedRouter(ModelRouter):
    def __init__(self, config: AppConfig, handlers: dict[str, list[Any]]):
        self.config = config
        self.client = None  # type: ignore[assignment]
        self.audit_callback = None
        self._handlers = {k: list(v) for k, v in handlers.items()}

    def chat(self, role: str, messages: list[dict[str, Any]], **kwargs: Any) -> ModelResponse:
        q = self._handlers.get(role, [])
        item = q.pop(0) if q else ModelResponse(model="mock", content="done", total_tokens=5)
        return item(messages) if callable(item) else item

    def chat_structured(self, role: str, messages: list[dict[str, Any]], schema: Any, **kwargs: Any):
        q = self._handlers.get(role, [])
        item = q.pop(0)
        obj = item(messages) if callable(item) else item
        return obj, ModelResponse(model="mock", content=obj.model_dump_json(), total_tokens=10)


def test_sqlite_queue_lifecycle_and_recovery(tmp_path: Path):
    q = TaskQueue(tmp_path / "test.db")
    t1 = q.add_task("Task one", task_id="t1")
    t2 = q.add_task("Task two", task_id="t2")
    assert t1.status == TaskStatus.PENDING

    claimed = q.claim_next_task()
    assert claimed is not None and claimed.id == "t1"
    assert claimed.status == TaskStatus.RUNNING

    # Save checkpoint mid-task
    q.update_checkpoint(
        "t1",
        {
            "plan_json": Plan(
                goal="g",
                success_criteria=["c"],
                steps=[PlanStep(id=1, description="s1"), PlanStep(id=2, description="s2")],
            ).model_dump_json(),
            "current_step_index": 1,
            "step_results": [{"step_index": 0, "step_id": 1, "description": "s1", "status": "done", "summary": "ok"}],
            "steps_taken": 1,
            "tokens_used": 40,
            "elapsed_seconds": 1.5,
            "replan_count": 0,
        },
    )

    # Simulate crash & recovery
    recovered = q.recover_interrupted_tasks()
    assert recovered == ["t1"]
    t1_after = q.get_task("t1")
    assert t1_after is not None
    assert t1_after.status == TaskStatus.PENDING
    assert t1_after.retries == 1
    assert t1_after.current_step_index == 1
    assert len(q.get_steps("t1")) == 1

    # Cancel t2
    assert q.cancel_task("t2")
    assert q.is_cancelled("t2")


def test_scheduler_runs_and_recovers_checkpoint(tmp_path: Path):
    cfg = AppConfig()
    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.ensure_dirs()
    queue = TaskQueue(cfg.db_path)

    plan = Plan(
        goal="Write step2.txt",
        success_criteria=["step2.txt exists"],
        steps=[PlanStep(id=1, description="Step 1"), PlanStep(id=2, description="Step 2")],
    )
    t = queue.add_task("Multi-step", task_id="t_rec")
    queue.claim_next_task()
    queue.update_checkpoint(
        t.id,
        {
            "plan_json": plan.model_dump_json(),
            "current_step_index": 1,
            "step_results": [{"step_index": 0, "step_id": 1, "description": "Step 1", "status": "done", "summary": "ok"}],
            "steps_taken": 1,
            "tokens_used": 10,
            "elapsed_seconds": 0.5,
            "replan_count": 0,
        },
    )

    router = ScriptedRouter(
        cfg,
        {
            "executor": [
                ModelResponse(
                    model="mock",
                    tool_calls=[
                        ToolCall(id="w2", name="write_file", arguments={"path": "step2.txt", "content": "resumed!"})
                    ],
                    total_tokens=5,
                ),
                ModelResponse(model="mock", content="Step 2 done", total_tokens=5),
            ],
            "critic": [VerificationResult(passed=True, summary="Verified")],
        },
    )

    def make_agent(task, approval_cb, event_cb):
        return AutonomousAgent(
            cfg,
            router=router,
            registry=build_default_registry(cfg, include_extended=False),
            approval_callback=approval_cb,
            on_event=event_cb,
        )

    sched = Scheduler(cfg, queue, agent_factory=make_agent)
    recovered = sched.recover_on_startup()
    assert recovered == ["t_rec"]

    res = sched.run_once()
    assert res is not None and res.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED)
    assert (cfg.task_workspace_path("t_rec") / "step2.txt").read_text(encoding="utf-8") == "resumed!"


def test_real_daemon_subprocess_kill_and_restart_resumes_task(tmp_path: Path):
    """Acceptance-style test: kill the daemon process mid-task, restart it, verify task resumes and completes."""
    state = {"plan_calls": 0, "step1_started": threading.Event(), "step1_done": threading.Event()}

    class MockOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path != "/api/chat":
                self.send_response(404)
                self.end_headers()
                return
            messages = body.get("messages", [])
            user_text = "\n".join(str(m.get("content", "")) for m in messages)
            has_tools = bool(body.get("tools"))

            if not has_tools and "VerificationResult" in user_text:
                resp_obj = {
                    "message": {
                        "role": "assistant",
                        "content": VerificationResult(passed=True, summary="Both steps verified").model_dump_json(),
                    },
                    "prompt_eval_count": 10,
                    "eval_count": 10,
                }
            elif not has_tools:
                state["plan_calls"] += 1
                plan = Plan(
                    goal="Write part1 and part2",
                    success_criteria=["part1.txt and part2.txt exist"],
                    steps=[
                        PlanStep(id=1, description="Write part1.txt"),
                        PlanStep(id=2, description="Write part2.txt"),
                    ],
                )
                resp_obj = {
                    "message": {"role": "assistant", "content": plan.model_dump_json()},
                    "prompt_eval_count": 10,
                    "eval_count": 10,
                }
            else:
                # Executor role
                has_tool_result = any(m.get("role") == "tool" for m in messages)
                if "CURRENT STEP (1)" in user_text:
                    state["step1_started"].set()
                    if not has_tool_result:
                        resp_obj = {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": {"path": "part1.txt", "content": "one"},
                                        },
                                    }
                                ],
                            },
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                    else:
                        state["step1_done"].set()
                        resp_obj = {
                            "message": {"role": "assistant", "content": "Part 1 done"},
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                else:
                    # Step 2: delay on first run so test can kill the first daemon mid-step-2!
                    if not has_tool_result:
                        if not (tmp_path / "allow_step2.flag").exists():
                            time.sleep(10)
                        resp_obj = {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "c2",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": {"path": "part2.txt", "content": "two"},
                                        },
                                    }
                                ],
                            },
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                    else:
                        resp_obj = {
                            "message": {"role": "assistant", "content": "Part 2 done"},
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }

            data = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), MockOllamaHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            f"""
ollama:
  base_url: "http://127.0.0.1:{port}"
  request_timeout_seconds: 30
  max_retries: 1
models:
  roles:
    planner: ["qwen3:8b"]
    critic: ["qwen3:8b"]
    executor: ["qwen3:8b"]
    coder: ["qwen2.5-coder:7b"]
    summarizer: ["gemma3:1b-it-qat"]
workspace:
  root: "{(tmp_path / 'ws').as_posix()}"
  data_dir: "{(tmp_path / 'data').as_posix()}"
scheduler:
  poll_interval_seconds: 0.2
  concurrency: 1
""",
            encoding="utf-8",
        )

        queue = TaskQueue(tmp_path / "data" / "autoagent.db")
        task = queue.add_task("Create part1.txt and part2.txt", task_id="crash_test_1")

        # Start Daemon #1
        proc1 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert state["step1_done"].wait(timeout=15), "Daemon 1 did not finish step 1 in time"
            # Wait briefly for checkpoint commit after step 1
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                t_now = queue.get_task(task.id)
                if t_now and t_now.current_step_index >= 1:
                    break
                time.sleep(0.1)
            assert queue.get_task(task.id).current_step_index == 1  # type: ignore[union-attr]
            # Kill Daemon #1 abruptly mid-task (while blocked in Step 2)
            proc1.kill()
            proc1.wait(timeout=5)
        finally:
            if proc1.poll() is None:
                proc1.kill()

        # Verify task is stuck in RUNNING in SQLite
        stuck = queue.get_task(task.id)
        assert stuck is not None and stuck.status == TaskStatus.RUNNING
        task_ws = tmp_path / "ws" / task.id
        assert (task_ws / "part1.txt").exists()
        assert not (task_ws / "part2.txt").exists()

        # Allow Step 2 to finish on Daemon #2
        (tmp_path / "allow_step2.flag").write_text("go", encoding="utf-8")
        proc2 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                t_now = queue.get_task(task.id)
                if t_now and t_now.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED, TaskStatus.FAILED):
                    break
                time.sleep(0.2)
        finally:
            proc2.terminate()
            try:
                proc2.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc2.kill()

        final = queue.get_task(task.id)
        assert final is not None
        assert final.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED), f"Expected DONE/DONE_UNVERIFIED, got {final.status} (error={final.error})"
        assert final.retries == 1
        assert state["plan_calls"] == 1  # Resumed without replanning from scratch!
        assert (task_ws / "part1.txt").read_text(encoding="utf-8") == "one"
        assert (task_ws / "part2.txt").read_text(encoding="utf-8") == "two"
    finally:
        server.shutdown()


def test_taskkill_during_inflight_run_shell(tmp_path: Path):
    """Hardening test: kill daemon with taskkill /F /T while a slow run_shell (`ping -n 30 127.0.0.1`) is actively running."""
    state = {"plan_calls": 0, "step1_calls": 0, "step2_calls": 0}

    class SlowShellMockOllama(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path != "/api/chat":
                self.send_response(404)
                self.end_headers()
                return
            messages = body.get("messages", [])
            user_text = "\n".join(str(m.get("content", "")) for m in messages)
            has_tools = bool(body.get("tools"))

            if not has_tools and "VerificationResult" in user_text:
                resp_obj = {
                    "message": {
                        "role": "assistant",
                        "content": VerificationResult(passed=True, summary="Step 1 and recovered Step 2 verified").model_dump_json(),
                    },
                    "prompt_eval_count": 10,
                    "eval_count": 10,
                }
            elif not has_tools:
                state["plan_calls"] += 1
                plan = Plan(
                    goal="Append step1 marker once, then run slow ping step",
                    success_criteria=["step1.log has exactly one line", "ping step succeeded"],
                    steps=[
                        PlanStep(id=1, description="Run step1_marker.py once"),
                        PlanStep(id=2, description="Run ping check via run_shell"),
                    ],
                )
                resp_obj = {
                    "message": {"role": "assistant", "content": plan.model_dump_json()},
                    "prompt_eval_count": 10,
                    "eval_count": 10,
                }
            else:
                has_tool_result = any(m.get("role") == "tool" for m in messages)
                if "CURRENT STEP (1)" in user_text:
                    if not has_tool_result:
                        state["step1_calls"] += 1
                        resp_obj = {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "s1",
                                        "function": {
                                            "name": "run_shell",
                                            "arguments": {"command": "python step1_marker.py"},
                                        },
                                    }
                                ],
                            },
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                    else:
                        resp_obj = {
                            "message": {"role": "assistant", "content": "Step 1 marker appended once."},
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                else:
                    if not has_tool_result:
                        state["step2_calls"] += 1
                        # On run 1 (before kill): slow 30-second ping so taskkill hits mid-subprocess!
                        # On run 2 (after recovery): quick 2-packet ping so recovered step completes cleanly.
                        ping_cmd = "ping -n 30 127.0.0.1" if state["step2_calls"] == 1 else "ping -n 2 127.0.0.1"
                        resp_obj = {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"s2_{state['step2_calls']}",
                                        "function": {
                                            "name": "run_shell",
                                            "arguments": {"command": ping_cmd},
                                        },
                                    }
                                ],
                            },
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }
                    else:
                        resp_obj = {
                            "message": {"role": "assistant", "content": "Ping completed cleanly after recovery."},
                            "prompt_eval_count": 5,
                            "eval_count": 5,
                        }

            data = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    ws = tmp_path / "ws"
    ws.mkdir()
    # Non-idempotent script: appends a line every time Step 1 runs -> proves Step 1 is NOT duplicated on resume!
    (ws / "step1_marker.py").write_text(
        "with open('step1.log', 'a', encoding='utf-8') as f:\n    f.write('STEP1_EXECUTED\\n')\nprint('OK')\n",
        encoding="utf-8",
    )

    server = HTTPServer(("127.0.0.1", 0), SlowShellMockOllama)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(
            f"""
ollama:
  base_url: "http://127.0.0.1:{port}"
  request_timeout_seconds: 30
  max_retries: 1
models:
  roles:
    planner: ["qwen3:8b"]
    critic: ["qwen3:8b"]
    executor: ["qwen3:8b"]
    coder: ["qwen2.5-coder:7b"]
    summarizer: ["gemma3:1b-it-qat"]
workspace:
  root: "{ws.as_posix()}"
  data_dir: "{(tmp_path / 'data').as_posix()}"
  isolate_per_task: false
safety:
  shell_allowlist:
    - "python"
    - "ping"
scheduler:
  poll_interval_seconds: 0.2
  concurrency: 1
""",
            encoding="utf-8",
        )

        queue = TaskQueue(tmp_path / "data" / "autoagent.db")
        task = queue.add_task("Run step1_marker.py then ping", task_id="kill_inflight_shell")

        proc1 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # Wait until `tool_start` for `ping -n 30 127.0.0.1` is logged in SQLite (meaning ping subprocess is IN FLIGHT!)
            deadline = time.monotonic() + 20
            in_flight = False
            while time.monotonic() < deadline:
                logs = queue.get_logs(task.id, limit=50)
                if any(
                    e["event_type"] == "tool_start" and "ping -n 30 127.0.0.1" in e["message"]
                    for e in logs
                ):
                    in_flight = True
                    break
                time.sleep(0.1)
            assert in_flight, "Daemon 1 never entered in-flight ping run_shell"
            time.sleep(1.0)  # Let ping.exe actively run before forceful kill

            # Forceful Windows kill (/F /T terminates daemon AND in-flight ping.exe)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc1.pid)], check=True, capture_output=True)
            proc1.wait(timeout=10)
        finally:
            if proc1.poll() is None:
                proc1.kill()

        # Confirm task is stale RUNNING in SQLite and Step 2 never emitted tool_end before kill
        stuck = queue.get_task(task.id)
        assert stuck is not None and stuck.status == TaskStatus.RUNNING
        assert stuck.current_step_index == 1
        pre_kill_logs = queue.get_logs(task.id, limit=50)
        assert not any(e["event_type"] == "tool_end" and "run_shell" in e["message"] and e["id"] > max(x["id"] for x in pre_kill_logs if "ping -n 30" in x["message"]) for e in pre_kill_logs)

        # Restart Daemon #2 -> should recover stale RUNNING task and resume at Step 2
        proc2 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                t_now = queue.get_task(task.id)
                if t_now and t_now.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED, TaskStatus.FAILED):
                    break
                time.sleep(0.2)
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc2.pid)], capture_output=True)
            proc2.wait(timeout=10)

        final = queue.get_task(task.id)
        assert final is not None
        assert final.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED), f"Expected DONE/DONE_UNVERIFIED, got {final.status} ({final.error})"
        assert final.retries == 1
        assert state["plan_calls"] == 1
        assert state["step1_calls"] == 1  # Step 1 did NOT re-run!
        assert state["step2_calls"] == 2  # Step 2 ran before kill and re-ran cleanly after recovery!

        # Verify zero duplicated side effects from Step 1
        marker_lines = (ws / "step1.log").read_text(encoding="utf-8").splitlines()
        assert marker_lines == ["STEP1_EXECUTED"]

        # Verify report.md explicitly records the recovery and continuous Step 1 + Step 2 history
        report_text = Path(final.report_path).read_text(encoding="utf-8")
        assert "Recovery:" in report_text
        assert "Resumed from checkpoint at step index 1" in report_text
        assert "Step 1" in report_text and "Step 2" in report_text
    finally:
        server.shutdown()


def test_cli_add_status_logs_approve_cancel(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        f"""
workspace:
  root: "{(tmp_path / 'ws').as_posix()}"
  data_dir: "{(tmp_path / 'data').as_posix()}"
""",
        encoding="utf-8",
    )
    runner = CliRunner()

    r = runner.invoke(cli_app, ["add", "Build a hello script", "--config", str(cfg_file)])
    assert r.exit_code == 0
    assert "Enqueued task" in r.output

    q = TaskQueue(tmp_path / "data" / "autoagent.db")
    tasks = q.list_tasks()
    assert len(tasks) == 1
    tid = tasks[0].id

    # Create a pending approval and approve it via CLI
    appr = q.create_approval(tid, "shell", "rm -rf foo", "destructive")
    r = runner.invoke(cli_app, ["status", "--config", str(cfg_file)])
    assert r.exit_code == 0
    assert tid in r.output
    assert appr.id in r.output

    r = runner.invoke(cli_app, ["approve", appr.id, "--config", str(cfg_file)])
    assert r.exit_code == 0
    assert q.get_approval(appr.id).status == ApprovalStatus.APPROVED  # type: ignore[union-attr]

    r = runner.invoke(cli_app, ["logs", tid, "--config", str(cfg_file)])
    assert r.exit_code == 0
    assert "task_queued" in r.output

    r = runner.invoke(cli_app, ["cancel", tid, "--config", str(cfg_file)])
    assert r.exit_code == 0
    assert q.get_task(tid).status == TaskStatus.CANCELLED  # type: ignore[union-attr]


def test_daemon_orphan_cleanup_kills_surviving_child_when_killed_without_tree_flag(tmp_path: Path):
    """Live test: kill daemon WITHOUT /T during a slow script so child survives as orphan; recovery kills orphan before re-running."""
    import os
    import subprocess
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from autoagent.safety import is_pid_alive, kill_process_tree, task_pids_path

    if sys.platform != "win32":
        pytest.skip("Windows taskkill live orphan test")

    state = {"calls": 0}

    class OrphanMockOllama(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = body.get("messages", [])
            sys_txt = str(messages[0].get("content", "")) if messages else ""
            has_tool_reply = any(m.get("role") == "tool" for m in messages)

            if "Planner" in sys_txt:
                content = json.dumps(
                    {
                        "goal": "Run slow_worker.py cleanly",
                        "success_criteria": ["slow_worker finished"],
                        "steps": [{"id": 1, "description": "Run slow_worker.py", "expected_output": "done"}],
                        "runnable_checks": [],
                    }
                )
                resp_obj: dict[str, Any] = {"message": {"role": "assistant", "content": content}, "prompt_eval_count": 5, "eval_count": 5}
            elif "Critic/Verifier" in sys_txt:
                content = json.dumps({"passed": True, "summary": "slow_worker finished after orphan cleanup"})
                resp_obj = {"message": {"role": "assistant", "content": content}, "prompt_eval_count": 5, "eval_count": 5}
            else:
                if not has_tool_reply:
                    state["calls"] += 1
                    resp_obj = {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"sw_{state['calls']}",
                                    "function": {"name": "run_shell", "arguments": {"command": "python slow_worker.py"}},
                                }
                            ],
                        },
                        "prompt_eval_count": 5,
                        "eval_count": 5,
                    }
                else:
                    resp_obj = {
                        "message": {"role": "assistant", "content": "slow_worker.py completed."},
                        "prompt_eval_count": 5,
                        "eval_count": 5,
                    }

            data = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    ws = tmp_path / "ws"
    ws.mkdir()
    # First run writes its own PID to orphan.pid and sleeps 60s; second run (after recovery) exits immediately!
    (ws / "slow_worker.py").write_text(
        "import os, pathlib, time\n"
        "p = pathlib.Path('orphan.pid')\n"
        "if not p.exists():\n"
        "    p.write_text(str(os.getpid()), encoding='utf-8')\n"
        "    time.sleep(60)\n"
        "else:\n"
        "    pathlib.Path('recovered.ok').write_text('OK', encoding='utf-8')\n"
        "    print('RECOVERED_OK')\n",
        encoding="utf-8",
    )

    server = HTTPServer(("127.0.0.1", 0), OrphanMockOllama)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    orphan_pid = 0

    try:
        cfg_file = tmp_path / "config.yaml"
        data_dir = tmp_path / "data"
        cfg_file.write_text(
            f"""
ollama:
  base_url: "http://127.0.0.1:{port}"
  request_timeout_seconds: 30
  max_retries: 1
models:
  roles:
    planner: ["qwen3:8b"]
    critic: ["qwen3:8b"]
    executor: ["qwen3:8b"]
    coder: ["qwen2.5-coder:7b"]
    summarizer: ["gemma3:1b-it-qat"]
workspace:
  root: "{ws.as_posix()}"
  data_dir: "{data_dir.as_posix()}"
safety:
  shell_allowlist:
    - "python"
scheduler:
  poll_interval_seconds: 0.2
  concurrency: 1
""",
            encoding="utf-8",
        )

        queue = TaskQueue(data_dir / "autoagent.db")
        task = queue.add_task("Run slow_worker.py", task_id="orphan_live_test")

        proc1 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            # Wait until slow_worker.py has written orphan.pid (meaning child process is actively running!)
            deadline = time.monotonic() + 20
            pid_file = ws / "orphan.pid"
            while time.monotonic() < deadline and not pid_file.exists():
                time.sleep(0.1)
            assert pid_file.exists(), "slow_worker.py never started"
            orphan_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert is_pid_alive(orphan_pid), f"Expected slow_worker PID {orphan_pid} to be alive"
            assert task_pids_path(data_dir, task.id).exists()

            # Kill daemon WITHOUT /T so the child slow_worker.py survives as a true orphan!
            subprocess.run(["taskkill", "/F", "/PID", str(proc1.pid)], check=True, capture_output=True)
            proc1.wait(timeout=10)
        finally:
            if proc1.poll() is None:
                kill_process_tree(proc1.pid)

        time.sleep(0.5)
        assert is_pid_alive(orphan_pid), f"Child PID {orphan_pid} should still be alive as an orphan after non-/T kill"

        # Start Daemon 2 -> must clean up stored orphan PIDs via taskkill /F /T before re-running the step!
        proc2 = subprocess.Popen(
            [sys.executable, "-m", "autoagent.cli", "daemon", "--config", str(cfg_file), "--poll-interval", "0.2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 25
            final = None
            while time.monotonic() < deadline:
                cur = queue.get_task(task.id)
                if cur and cur.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED, TaskStatus.FAILED):
                    final = cur
                    break
                time.sleep(0.2)
            assert final is not None and final.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED), f"Unexpected recovered status: {final}"
        finally:
            kill_process_tree(proc2.pid)
            try:
                proc2.wait(timeout=5)
            except Exception:
                pass

        # Orphan child MUST now be dead, orphans_cleaned logged, and step re-run succeeded!
        assert not is_pid_alive(orphan_pid), f"Orphan PID {orphan_pid} was NOT terminated by daemon recovery!"
        assert (ws / "recovered.ok").exists()
        logs = queue.get_logs(task.id, limit=50)
        assert any(e["event_type"] == "orphans_cleaned" for e in logs)
    finally:
        if orphan_pid > 0 and is_pid_alive(orphan_pid):
            kill_process_tree(orphan_pid)
        server.shutdown()


def test_daemon_approval_timeout_fails_pip_task_safely_without_blocking_queue(tmp_path: Path):
    """In daemon mode, an unanswered pip install approval times out once, fails that task safely, and the queue moves on."""
    from autoagent.agent import AutonomousAgent
    from autoagent.schemas import ModelResponse, Plan, PlanStep, ToolCall, VerificationResult
    from autoagent.tools import build_default_registry

    cfg = AppConfig()
    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.safety.approval_timeout_seconds = 0.4
    cfg.approvals.mode = "queue"
    cfg.budgets.max_replans = 2
    cfg.ensure_dirs()

    queue = TaskQueue(cfg.db_path)
    t_pip = queue.add_task("Install rich via pip install rich and run rich_demo.py")
    t_next = queue.add_task("Write hello.txt containing hello")

    class QueueTestRouter:
        audit_callback = None
        client = None

        def _emit_audit(self, ev):
            if self.audit_callback:
                self.audit_callback(ev)

        def chat_structured(self, role, messages, schema, **kwargs):
            text = "\n".join(str(m.get("content", "")) for m in messages)
            if schema is Plan:
                if "rich" in text.lower():
                    return (
                        Plan(
                            goal="Install rich and run demo",
                            success_criteria=["rich installed and demo ran"],
                            steps=[PlanStep(id=1, description="Install rich")],
                        ),
                        ModelResponse(model="mock", content="{}", total_tokens=10),
                    )
                return (
                    Plan(
                        goal="Write hello.txt",
                        success_criteria=["hello.txt exists"],
                        steps=[PlanStep(id=1, description="Write hello.txt")],
                    ),
                    ModelResponse(model="mock", content="{}", total_tokens=10),
                )
            return (
                VerificationResult(passed=True, summary="Verified"),
                ModelResponse(model="mock", content="{}", total_tokens=10),
            )

        def chat(self, role, messages, tools=None, **kwargs):
            text = "\n".join(str(m.get("content", "")) for m in messages)
            has_tool = any(m.get("role") == "tool" for m in messages)
            if "rich" in text.lower():
                return ModelResponse(
                    model="mock",
                    content="",
                    tool_calls=[ToolCall(id="p1", name="run_shell", arguments={"command": "pip install rich"})],
                    total_tokens=10,
                )
            if not has_tool:
                return ModelResponse(
                    model="mock",
                    content="",
                    tool_calls=[
                        ToolCall(id="w1", name="write_file", arguments={"path": "hello.txt", "content": "hello\n"})
                    ],
                    total_tokens=10,
                )
            return ModelResponse(model="mock", content="Wrote hello.txt.", total_tokens=10)

    sched = Scheduler(
        cfg,
        queue,
        agent_factory=lambda _task, approval_cb, on_ev: AutonomousAgent(
            cfg,
            router=QueueTestRouter(),
            registry=build_default_registry(cfg, include_extended=False),
            approval_callback=approval_cb,
            on_event=on_ev,
        ),
    )

    # Run both tasks sequentially via scheduler (simulating unattended daemon queue)
    t0 = time.monotonic()
    r1 = sched.run_once()
    r2 = sched.run_once()
    elapsed = time.monotonic() - t0

    assert r1 is not None and r1.status == TaskStatus.FAILED
    assert "timed out" in r1.error.lower()
    assert elapsed < 5.0  # Timed out ONCE (~0.4s), never looped or stalled!
    apprs = queue.list_approvals(task_id=t_pip.id)
    assert len(apprs) == 1
    assert apprs[0].status == ApprovalStatus.TIMEOUT

    assert r2 is not None and r2.status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED)
    assert (cfg.task_workspace_path(t_next.id) / "hello.txt").read_text(encoding="utf-8").strip() == "hello"
    assert queue.get_task(t_pip.id).status == TaskStatus.FAILED  # type: ignore[union-attr]
    assert queue.get_task(t_next.id).status in (TaskStatus.DONE, TaskStatus.DONE_UNVERIFIED)  # type: ignore[union-attr]
