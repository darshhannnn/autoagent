"""Pluggable approval channels (CLI prompt, SQLite queue/dashboard, and optional Telegram bot) with fail-safe timeout."""

from __future__ import annotations

import logging
import queue as std_queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Callable

import httpx
from rich.console import Console
from rich.panel import Panel

from autoagent.config import AppConfig
from autoagent.queue import TaskQueue
from autoagent.schemas import ApprovalRecord, ApprovalStatus, TaskStatus

logger = logging.getLogger(__name__)
_console = Console()


class ApprovalChannel(ABC):
    """Base interface for pluggable approval channels."""

    @abstractmethod
    def wait_for_decision(
        self,
        approval: ApprovalRecord,
        *,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[ApprovalStatus, str]:
        """Block until approved, denied, or timed out. Returns (status, decided_by)."""


class CLIApprovalChannel(ApprovalChannel):
    """Interactive terminal prompt with strict timeout (fails safe on timeout or non-TTY)."""

    def __init__(self, input_fn: Callable[[str], str] = input, is_tty: bool | None = None):
        self._input_fn = input_fn
        self._is_tty = is_tty

    def wait_for_decision(
        self,
        approval: ApprovalRecord,
        *,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[ApprovalStatus, str]:
        _console.print(
            Panel(
                f"[bold yellow]Approval ID:[/] {approval.id}\n"
                f"[bold yellow]Task ID:[/] {approval.task_id}\n"
                f"[bold yellow]Action Type:[/] {approval.action_type}\n"
                f"[bold yellow]Detail:[/] {approval.action_detail}\n"
                f"[bold yellow]Reason:[/] {approval.reason}\n"
                f"[dim]Timeout: {timeout_seconds:.0f}s (fails safe to DENIED/TIMEOUT)[/]",
                title="Approval Required",
                border_style="yellow",
            )
        )
        tty = self._is_tty if self._is_tty is not None else sys.stdin.isatty()
        if not tty:
            return ApprovalStatus.DENIED, "cli_non_tty"

        ans_q: std_queue.Queue[str] = std_queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                val = self._input_fn("Approve this action? [y/N]: ")
                ans_q.put(val)
            except EOFError:
                ans_q.put("n")
            except Exception:
                ans_q.put("n")

        t = threading.Thread(target=_reader, daemon=True)
        t.start()

        deadline = time.monotonic() + max(0.1, timeout_seconds)
        while time.monotonic() < deadline:
            if stop_event and stop_event.is_set():
                return ApprovalStatus.DENIED, "stopped"
            try:
                raw = ans_q.get(timeout=min(0.25, max(0.05, deadline - time.monotonic())))
                norm = raw.strip().lower()
                if norm in ("y", "yes", "approve"):
                    return ApprovalStatus.APPROVED, "cli_prompt"
                return ApprovalStatus.DENIED, "cli_prompt"
            except std_queue.Empty:
                continue

        return ApprovalStatus.TIMEOUT, "timeout"


class QueueApprovalChannel(ApprovalChannel):
    """Waits on SQLite approval status (resolved via `autoagent approve <id>` or web dashboard)."""

    def __init__(self, task_queue: TaskQueue, poll_interval: float = 0.5):
        self.task_queue = task_queue
        self.poll_interval = poll_interval

    def wait_for_decision(
        self,
        approval: ApprovalRecord,
        *,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[ApprovalStatus, str]:
        deadline = time.monotonic() + max(0.1, timeout_seconds)
        while time.monotonic() < deadline:
            if stop_event and stop_event.is_set():
                return ApprovalStatus.DENIED, "stopped"
            if self.task_queue.is_cancelled(approval.task_id):
                return ApprovalStatus.DENIED, "cancel"
            rec = self.task_queue.get_approval(approval.id)
            if rec and rec.status != ApprovalStatus.PENDING:
                return rec.status, rec.decided_by or "queue"
            time.sleep(min(self.poll_interval, max(0.05, deadline - time.monotonic())))
        return ApprovalStatus.TIMEOUT, "timeout"


class TelegramApprovalChannel(ApprovalChannel):
    """Sends an approval request to a Telegram chat and polls for `/approve <id>` or `/deny <id>`."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        task_queue: TaskQueue | None = None,
        poll_interval: float = 2.0,
        http_client: httpx.Client | None = None,
        api_base_url: str | None = None,
    ):
        self.bot_token = bot_token
        self.chat_id = str(chat_id)
        self.task_queue = task_queue
        self.poll_interval = poll_interval
        base = (api_base_url or "https://api.telegram.org").rstrip("/")
        self._api_base = f"{base}/bot{bot_token}"
        self._client = http_client or httpx.Client(timeout=15.0)
        self._owns_client = http_client is None

    def _send_message(self, text: str) -> bool:
        try:
            resp = self._client.post(
                f"{self._api_base}/sendMessage",
                json={"chat_id": self.chat_id, "text": text},
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.warning("Telegram sendMessage failed: %s", exc)
            return False

    def _get_updates(self, offset: int | None) -> list[dict]:
        params: dict[str, object] = {"timeout": 1}
        if offset is not None:
            params["offset"] = offset
        try:
            resp = self._client.get(f"{self._api_base}/getUpdates", params=params)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return data.get("result") or []
        except Exception as exc:
            logger.debug("Telegram getUpdates error: %s", exc)
            return []

    def wait_for_decision(
        self,
        approval: ApprovalRecord,
        *,
        timeout_seconds: float,
        stop_event: threading.Event | None = None,
    ) -> tuple[ApprovalStatus, str]:
        msg = (
            f"autoagent Approval Required\n"
            f"Approval ID: {approval.id}\n"
            f"Task ID: {approval.task_id}\n"
            f"Action: {approval.action_type}\n"
            f"Detail: {approval.action_detail[:400]}\n"
            f"Reason: {approval.reason}\n\n"
            f"Reply with:\n/approve {approval.id}\nor\n/deny {approval.id}"
        )
        self._send_message(msg)

        offset: int | None = None
        deadline = time.monotonic() + max(0.1, timeout_seconds)
        target_ids = {approval.id.lower(), approval.task_id.lower()}

        try:
            while time.monotonic() < deadline:
                if stop_event and stop_event.is_set():
                    return ApprovalStatus.DENIED, "stopped"

                # Also allow resolution from CLI or Dashboard while waiting on Telegram!
                if self.task_queue is not None:
                    if self.task_queue.is_cancelled(approval.task_id):
                        return ApprovalStatus.DENIED, "cancel"
                    rec = self.task_queue.get_approval(approval.id)
                    if rec and rec.status != ApprovalStatus.PENDING:
                        return rec.status, rec.decided_by or "external"

                updates = self._get_updates(offset)
                for upd in updates:
                    uid = upd.get("update_id")
                    if isinstance(uid, int):
                        offset = uid + 1
                    m = upd.get("message") or {}
                    chat = str((m.get("chat") or {}).get("id", ""))
                    if chat != self.chat_id:
                        continue
                    text = str(m.get("text") or "").strip().lower()
                    parts = text.split()
                    if not parts:
                        continue
                    cmd = parts[0].lstrip("/")
                    arg = parts[1] if len(parts) > 1 else ""
                    if cmd in ("approve", "yes") and (not arg or arg in target_ids):
                        self._send_message(f"Approved {approval.id}.")
                        return ApprovalStatus.APPROVED, "telegram"
                    if cmd in ("deny", "no", "reject") and (not arg or arg in target_ids):
                        self._send_message(f"Denied {approval.id}.")
                        return ApprovalStatus.DENIED, "telegram"

                time.sleep(min(self.poll_interval, max(0.05, deadline - time.monotonic())))
        finally:
            if self._owns_client:
                self._client.close()

        return ApprovalStatus.TIMEOUT, "telegram_timeout"


def build_approval_handler(
    config: AppConfig,
    task_queue: TaskQueue,
    *,
    task_id: str,
    interactive: bool = False,
    stop_event: threading.Event | None = None,
) -> Callable[[str, str, str], bool]:
    """Create a task-scoped approval callback using CLI, Telegram, or SQLite queue channel."""
    mode = config.approvals.mode.lower()
    has_telegram = bool(config.approvals.telegram_bot_token and config.approvals.telegram_chat_id)

    def handle_approval(action_type: str, action_detail: str, reason: str) -> bool:
        appr = task_queue.create_approval(task_id, action_type, action_detail, reason)
        task_queue.set_status(task_id, TaskStatus.BLOCKED)
        timeout = config.safety.approval_timeout_seconds

        channel: ApprovalChannel
        if mode == "telegram" or (mode == "auto" and not interactive and has_telegram):
            assert config.approvals.telegram_bot_token and config.approvals.telegram_chat_id
            channel = TelegramApprovalChannel(
                config.approvals.telegram_bot_token,
                config.approvals.telegram_chat_id,
                task_queue=task_queue,
                poll_interval=config.approvals.telegram_poll_interval_seconds,
            )
        elif mode == "cli" or (mode == "auto" and interactive):
            channel = CLIApprovalChannel()
        else:
            channel = QueueApprovalChannel(task_queue)

        try:
            decision, decided_by = channel.wait_for_decision(
                appr,
                timeout_seconds=timeout,
                stop_event=stop_event,
            )
        except Exception as exc:
            logger.error("Approval channel error (failing safe): %s", exc)
            decision, decided_by = ApprovalStatus.DENIED, "error_fail_safe"

        # Persist decision if still pending in DB
        current = task_queue.get_approval(appr.id)
        if current and current.status == ApprovalStatus.PENDING:
            task_queue.resolve_approval(appr.id, decision, decided_by=decided_by)

        if not task_queue.is_cancelled(task_id):
            task_queue.set_status(task_id, TaskStatus.RUNNING)

        setattr(handle_approval, "last_status", decision.value)
        setattr(handle_approval, "last_decided_by", decided_by)
        return decision == ApprovalStatus.APPROVED

    setattr(handle_approval, "last_status", "")
    setattr(handle_approval, "last_decided_by", "")
    return handle_approval
