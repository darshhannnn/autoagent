"""Unattended scheduler daemon polling the SQLite task queue with crash recovery."""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from autoagent.agent import AgentRunResult, AutonomousAgent
from autoagent.config import AppConfig
from autoagent.queue import TaskQueue
from autoagent.safety import cleanup_task_orphans
from autoagent.schemas import ApprovalStatus, TaskRecord, TaskStatus

logger = logging.getLogger(__name__)


def _format_event_message(event_type: str, data: dict[str, Any]) -> str:
    if event_type == "task_started":
        prefix = "Resuming" if data.get("resumed") else "Starting"
        return f"{prefix} task: {str(data.get('prompt', ''))[:160]}"
    if event_type == "plan_ready":
        plan = data.get("plan") or {}
        steps = plan.get("steps") or []
        return f"Plan ready ({len(steps)} steps): {plan.get('goal', '')}"
    if event_type == "step_started":
        return f"Step {data.get('step_id')}: {data.get('description', '')}"
    if event_type == "tool_start":
        return f"Tool call: {data.get('tool')}({json.dumps(data.get('arguments', {}), default=str)[:180]})"
    if event_type == "tool_end":
        status = "ok" if data.get("success") else f"ERR: {data.get('error', '')[:120]}"
        return f"Tool {data.get('tool')} -> {status}"
    if event_type == "step_finished":
        return f"Step {data.get('step_id')} {data.get('status')}: {str(data.get('summary') or data.get('error', ''))[:160]}"
    if event_type == "verified":
        res = data.get("result") or {}
        return f"Verification passed={res.get('passed')}: {res.get('summary', '')}"
    if event_type == "replanning":
        return f"Replan #{data.get('replan_count')}: {str(data.get('reason', ''))[:180]}"
    if event_type == "task_finished":
        return f"Task finished ({data.get('status')}): {str(data.get('result') or data.get('error', ''))[:180]}"
    return f"{event_type}: {json.dumps(data, default=str)[:180]}"


class Scheduler:
    """Polls SQLite TaskQueue and runs tasks with configurable concurrency (default 1)."""

    def __init__(
        self,
        config: AppConfig,
        queue: TaskQueue | None = None,
        *,
        agent_factory: Callable[[TaskRecord, Callable[[str, str, str], bool], Callable[[str, dict[str, Any]], None]], AutonomousAgent] | None = None,
        approval_channel_factory: Callable[[TaskRecord], Callable[[str, str, str], bool]] | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        self.config = config
        self.config.ensure_dirs()
        self.queue = queue or TaskQueue(config.db_path)
        self.agent_factory = agent_factory
        self.approval_channel_factory = approval_channel_factory
        self.on_event = on_event
        self._stop_event = threading.Event()
        self._active_futures: set[Future[AgentRunResult]] = set()
        self._futures_lock = threading.Lock()

    def stop(self) -> None:
        self._stop_event.set()

    def _default_queue_approval_callback(self, task: TaskRecord) -> Callable[[str, str, str], bool]:
        """Default non-interactive approval handler backed by SQLite (and optional Telegram channel)."""
        try:
            from autoagent.approvals import build_approval_handler

            return build_approval_handler(
                self.config,
                self.queue,
                task_id=task.id,
                interactive=False,
                stop_event=self._stop_event,
            )
        except ImportError:
            pass

        def wait_for_db_approval(action_type: str, action_detail: str, reason: str) -> bool:
            appr = self.queue.create_approval(task.id, action_type, action_detail, reason)
            self.queue.set_status(task.id, TaskStatus.BLOCKED)
            deadline = time.monotonic() + self.config.safety.approval_timeout_seconds
            try:
                while time.monotonic() < deadline and not self._stop_event.is_set():
                    if self.queue.is_cancelled(task.id):
                        self.queue.resolve_approval(appr.id, ApprovalStatus.DENIED, decided_by="cancel")
                        return False
                    current = self.queue.get_approval(appr.id)
                    if current and current.status != ApprovalStatus.PENDING:
                        return current.status == ApprovalStatus.APPROVED
                    time.sleep(0.5)
                self.queue.resolve_approval(appr.id, ApprovalStatus.TIMEOUT, decided_by="timeout")
                return False
            finally:
                if not self.queue.is_cancelled(task.id):
                    self.queue.set_status(task.id, TaskStatus.RUNNING)

        return wait_for_db_approval

    def run_task(self, task: TaskRecord) -> AgentRunResult:
        """Execute (or resume from checkpoint) a single claimed TaskRecord."""
        checkpoint: dict[str, Any] | None = None
        if task.checkpoint_json:
            try:
                parsed = json.loads(task.checkpoint_json)
                if isinstance(parsed, dict) and parsed:
                    checkpoint = parsed
            except json.JSONDecodeError:
                checkpoint = None

        approval_cb = (
            self.approval_channel_factory(task)
            if self.approval_channel_factory is not None
            else self._default_queue_approval_callback(task)
        )

        def handle_event(event_type: str, data: dict[str, Any]) -> None:
            msg = _format_event_message(event_type, data)
            level = "ERROR" if event_type in ("agent_error", "budget_exceeded") else "INFO"
            self.queue.append_log(task.id, event_type, msg, payload=data, level=level)
            if self.on_event:
                self.on_event(event_type, {"task_id": task.id, **data})

        mcp_manager = None
        if self.agent_factory is not None:
            agent = self.agent_factory(task, approval_cb, handle_event)
        else:
            from autoagent.models import OllamaClient
            from autoagent.tools import build_default_registry

            client = OllamaClient(self.config)
            registry = build_default_registry(self.config)
            if self.config.mcp_servers:
                try:
                    from autoagent.mcp_client import MCPClientManager

                    mcp_manager = MCPClientManager(self.config)
                    mcp_manager.register_tools(registry)
                except Exception as exc:
                    logger.warning("Failed to initialize MCP servers for task %s: %s", task.id, exc)
                    mcp_manager = None
            try:
                from autoagent.memory import MemoryStore

                memory_store = MemoryStore(self.config.db_path, client=client)
            except Exception:
                memory_store = None
            agent = AutonomousAgent(
                self.config,
                client=client,
                registry=registry,
                approval_callback=approval_cb,
                memory_store=memory_store,
                on_event=handle_event,
            )

        if checkpoint is not None:
            cleaned_pids = cleanup_task_orphans(self.config.data_path, task.id)
            if cleaned_pids:
                self.queue.append_log(
                    task.id,
                    "orphans_cleaned",
                    f"Terminated orphaned subprocess PID(s) before resuming task: {cleaned_pids}",
                    payload={"pids": cleaned_pids},
                )

        try:
            result = agent.run(
                task.prompt,
                task_id=task.id,
                checkpoint=checkpoint,
                checkpoint_callback=lambda cp: self.queue.update_checkpoint(task.id, cp),
                cancel_check=lambda: self.queue.is_cancelled(task.id) or self._stop_event.is_set(),
            )
            # If stopped due to daemon shutdown (not user cancellation), keep status RUNNING so next startup recovers it!
            if self._stop_event.is_set() and not self.queue.is_cancelled(task.id) and result.status == TaskStatus.CANCELLED:
                self.queue.set_status(task.id, TaskStatus.RUNNING)
                return result

            self.queue.complete_task(
                task.id,
                result.status,
                result=result.result,
                error=result.error,
                report_path=str(result.report_path or ""),
                steps_taken=result.steps_taken,
                tokens_used=result.tokens_used,
                elapsed_seconds=result.elapsed_seconds,
                replan_count=result.replan_count,
            )
            return result
        except Exception as exc:
            logger.exception("Scheduler failed executing task %s", task.id)
            self.queue.complete_task(task.id, TaskStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
            return AgentRunResult(task_id=task.id, status=TaskStatus.FAILED, error=str(exc))
        finally:
            agent.close()
            if mcp_manager is not None:
                mcp_manager.close()

    def recover_on_startup(self) -> list[str]:
        recovered = self.queue.recover_interrupted_tasks()
        if recovered:
            for tid in recovered:
                cleaned = cleanup_task_orphans(self.config.data_path, tid)
                if cleaned:
                    logger.warning("Cleaned up orphaned PID(s) %s for recovered task %s", cleaned, tid)
                    self.queue.append_log(
                        tid,
                        "orphans_cleaned",
                        f"Terminated orphaned subprocess PID(s) before re-running step: {cleaned}",
                        payload={"pids": cleaned},
                    )
            logger.warning("Recovered %d interrupted task(s): %s", len(recovered), ", ".join(recovered))
        return recovered

    def run_once(self) -> AgentRunResult | None:
        """Claim and execute at most one pending task synchronously."""
        task = self.queue.claim_next_task()
        if task is None:
            return None
        return self.run_task(task)

    def run_forever(self, *, install_signals: bool = True, poll_interval: float | None = None) -> None:
        """Start the unattended daemon loop until stopped."""
        self.recover_on_startup()
        interval = poll_interval if poll_interval is not None else self.config.scheduler.poll_interval_seconds
        concurrency = max(1, self.config.scheduler.concurrency)

        if install_signals and threading.current_thread() is threading.main_thread():
            def _sig_handler(signum: int, _frame: Any) -> None:
                logger.info("Received signal %s; shutting down scheduler...", signum)
                self.stop()

            signal.signal(signal.SIGINT, _sig_handler)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _sig_handler)

        logger.info("autoagent scheduler started (concurrency=%d, poll=%.1fs)", concurrency, interval)
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="autoagent-worker") as pool:
            while not self._stop_event.is_set():
                with self._futures_lock:
                    done = {f for f in self._active_futures if f.done()}
                    self._active_futures -= done
                    slots = concurrency - len(self._active_futures)

                claimed_any = False
                for _ in range(slots):
                    if self._stop_event.is_set():
                        break
                    task = self.queue.claim_next_task()
                    if task is None:
                        break
                    claimed_any = True
                    fut = pool.submit(self.run_task, task)
                    with self._futures_lock:
                        self._active_futures.add(fut)

                if not claimed_any:
                    self._stop_event.wait(timeout=interval)
                else:
                    self._stop_event.wait(timeout=0.1)

        logger.info("autoagent scheduler stopped.")
