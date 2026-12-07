"""Persistent SQLite task queue, step ledger, approvals store, and structured event logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from autoagent.schemas import (
    ApprovalRecord,
    ApprovalStatus,
    StepRecord,
    StepStatus,
    TaskRecord,
    TaskStatus,
    utc_now_iso,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    retries INTEGER NOT NULL DEFAULT 0,
    replan_count INTEGER NOT NULL DEFAULT 0,
    steps_taken INTEGER NOT NULL DEFAULT 0,
    tokens_used INTEGER NOT NULL DEFAULT 0,
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,
    plan_json TEXT NOT NULL DEFAULT '',
    current_step_index INTEGER NOT NULL DEFAULT 0,
    checkpoint_json TEXT NOT NULL DEFAULT '',
    report_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(task_id) REFERENCES tasks(id)
);

CREATE INDEX IF NOT EXISTS idx_steps_task_id ON steps(task_id);

CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    action_detail TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL,
    decided_by TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT,
    FOREIGN KEY(task_id) REFERENCES tasks(id)
);

CREATE INDEX IF NOT EXISTS idx_approvals_task_id ON approvals(task_id);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'INFO',
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_logs_task_id ON logs(task_id);
"""


class TaskQueue:
    """Thread-safe, WAL-backed SQLite queue supporting crash recovery, approvals, and live logs."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            prompt=row["prompt"],
            status=TaskStatus(row["status"]),
            result=row["result"],
            error=row["error"],
            retries=row["retries"],
            replan_count=row["replan_count"],
            steps_taken=row["steps_taken"],
            tokens_used=row["tokens_used"],
            elapsed_seconds=row["elapsed_seconds"],
            plan_json=row["plan_json"],
            current_step_index=row["current_step_index"],
            checkpoint_json=row["checkpoint_json"],
            report_path=row["report_path"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    @staticmethod
    def _row_to_step(row: sqlite3.Row) -> StepRecord:
        return StepRecord(
            id=row["id"],
            task_id=row["task_id"],
            step_index=row["step_index"],
            description=row["description"],
            status=StepStatus(row["status"]),
            result=row["result"],
            error=row["error"],
            tool_calls_json=row["tool_calls_json"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_approval(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            id=row["id"],
            task_id=row["task_id"],
            action_type=row["action_type"],
            action_detail=row["action_detail"],
            reason=row["reason"],
            status=ApprovalStatus(row["status"]),
            decided_by=row["decided_by"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )

    def add_task(self, prompt: str, task_id: str | None = None) -> TaskRecord:
        tid = task_id or f"task_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, prompt, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (tid, prompt, TaskStatus.PENDING.value, now, now),
            )
            conn.execute(
                """
                INSERT INTO logs (task_id, ts, level, event_type, message, payload_json)
                VALUES (?, ?, 'INFO', 'task_queued', ?, '{}')
                """,
                (tid, now, f"Task queued: {prompt[:200]}"),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
        return self._row_to_task(row)

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list_tasks(self, status: TaskStatus | None = None, limit: int = 50) -> list[TaskRecord]:
        with self._lock, self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def claim_next_task(self) -> TaskRecord | None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY created_at ASC LIMIT 1",
                (TaskStatus.PENDING.value,),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, started_at = COALESCE(started_at, ?), updated_at = ?
                WHERE id = ?
                """,
                (TaskStatus.RUNNING.value, now, now, row["id"]),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (row["id"],)).fetchone()
            conn.commit()
        return self._row_to_task(updated)

    def recover_interrupted_tasks(self) -> list[str]:
        """Recover tasks left in 'running' or 'blocked' state after a crash/restart."""
        now = utc_now_iso()
        recovered: list[str] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, status FROM tasks WHERE status IN (?, ?)",
                (TaskStatus.RUNNING.value, TaskStatus.BLOCKED.value),
            ).fetchall()
            for row in rows:
                tid = row["id"]
                prev_status = row["status"]
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, retries = retries + 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (TaskStatus.PENDING.value, now, tid),
                )
                # Mark orphaned pending approvals from previous process as timed out so step can re-request cleanly
                if prev_status == TaskStatus.BLOCKED.value:
                    conn.execute(
                        """
                        UPDATE approvals
                        SET status = ?, decided_by = 'recovery', decided_at = ?
                        WHERE task_id = ? AND status = ?
                        """,
                        (ApprovalStatus.TIMEOUT.value, now, tid, ApprovalStatus.PENDING.value),
                    )
                conn.execute(
                    """
                    INSERT INTO logs (task_id, ts, level, event_type, message, payload_json)
                    VALUES (?, ?, 'WARNING', 'task_recovered', ?, '{}')
                    """,
                    (tid, now, f"Recovered interrupted task (was {prev_status}); queued to resume from checkpoint."),
                )
                recovered.append(tid)
        return recovered

    def set_status(self, task_id: str, status: TaskStatus, error: str = "") -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            if error:
                conn.execute(
                    "UPDATE tasks SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                    (status.value, error, now, task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                    (status.value, now, task_id),
                )

    def update_checkpoint(self, task_id: str, checkpoint: dict[str, Any]) -> None:
        now = utc_now_iso()
        cp_json = json.dumps(checkpoint, ensure_ascii=False, default=str)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET plan_json = ?,
                    current_step_index = ?,
                    steps_taken = ?,
                    tokens_used = ?,
                    elapsed_seconds = ?,
                    replan_count = ?,
                    checkpoint_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    str(checkpoint.get("plan_json", "")),
                    int(checkpoint.get("current_step_index", 0)),
                    int(checkpoint.get("steps_taken", 0)),
                    int(checkpoint.get("tokens_used", 0)),
                    float(checkpoint.get("elapsed_seconds", 0.0)),
                    int(checkpoint.get("replan_count", 0)),
                    cp_json,
                    now,
                    task_id,
                ),
            )
            # Refresh recorded steps for this task
            step_results = checkpoint.get("step_results") or []
            if step_results:
                conn.execute("DELETE FROM steps WHERE task_id = ?", (task_id,))
                for sr in step_results:
                    st_val = sr.get("status", "done")
                    if st_val not in {s.value for s in StepStatus}:
                        st_val = StepStatus.DONE.value
                    conn.execute(
                        """
                        INSERT INTO steps (task_id, step_index, description, status, result, error, tool_calls_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            task_id,
                            int(sr.get("step_index", 0)),
                            str(sr.get("description", "")),
                            st_val,
                            str(sr.get("summary", "")),
                            str(sr.get("error", "")),
                            json.dumps(sr.get("tool_calls", []), ensure_ascii=False, default=str),
                            now,
                            now,
                        ),
                    )

    def complete_task(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: str = "",
        error: str = "",
        report_path: str = "",
        steps_taken: int = 0,
        tokens_used: int = 0,
        elapsed_seconds: float = 0.0,
        replan_count: int = 0,
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    result = ?,
                    error = ?,
                    report_path = ?,
                    steps_taken = ?,
                    tokens_used = ?,
                    elapsed_seconds = ?,
                    replan_count = ?,
                    updated_at = ?,
                    finished_at = ?
                WHERE id = ?
                """,
                (
                    status.value,
                    result,
                    error,
                    report_path,
                    steps_taken,
                    tokens_used,
                    elapsed_seconds,
                    replan_count,
                    now,
                    now,
                    task_id,
                ),
            )

    def cancel_task(self, task_id: str) -> bool:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return False
            if row["status"] in (TaskStatus.DONE.value, TaskStatus.CANCELLED.value):
                return False
            conn.execute(
                "UPDATE tasks SET status = ?, error = 'Cancelled by user', updated_at = ?, finished_at = ? WHERE id = ?",
                (TaskStatus.CANCELLED.value, now, now, task_id),
            )
            conn.execute(
                "UPDATE approvals SET status = ?, decided_by = 'cancel', decided_at = ? WHERE task_id = ? AND status = ?",
                (ApprovalStatus.DENIED.value, now, task_id, ApprovalStatus.PENDING.value),
            )
            conn.execute(
                "INSERT INTO logs (task_id, ts, level, event_type, message, payload_json) VALUES (?, ?, 'WARNING', 'task_cancelled', 'Task cancelled by user', '{}')",
                (task_id, now),
            )
            return True

    def is_cancelled(self, task_id: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return bool(row and row["status"] == TaskStatus.CANCELLED.value)

    def get_steps(self, task_id: str) -> list[StepRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return [self._row_to_step(r) for r in rows]

    def append_log(
        self,
        task_id: str,
        event_type: str,
        message: str,
        payload: dict[str, Any] | None = None,
        level: str = "INFO",
    ) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO logs (task_id, ts, level, event_type, message, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    now,
                    level,
                    event_type,
                    message,
                    json.dumps(payload or {}, ensure_ascii=False, default=str),
                ),
            )

    def get_logs(self, task_id: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM logs WHERE task_id = ? ORDER BY id DESC LIMIT ?",
                (task_id, limit),
            ).fetchall()
        result = []
        for r in reversed(rows):
            try:
                payload = json.loads(r["payload_json"])
            except json.JSONDecodeError:
                payload = {}
            result.append(
                {
                    "id": r["id"],
                    "task_id": r["task_id"],
                    "ts": r["ts"],
                    "level": r["level"],
                    "event_type": r["event_type"],
                    "message": r["message"],
                    "payload": payload,
                }
            )
        return result

    # --- Approval CRUD ---

    def create_approval(
        self,
        task_id: str,
        action_type: str,
        action_detail: str,
        reason: str,
    ) -> ApprovalRecord:
        aid = f"appr_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (id, task_id, action_type, action_detail, reason, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, task_id, action_type, action_detail, reason, ApprovalStatus.PENDING.value, now),
            )
            conn.execute(
                "INSERT INTO logs (task_id, ts, level, event_type, message, payload_json) VALUES (?, ?, 'WARNING', 'approval_requested', ?, ?)",
                (
                    task_id,
                    now,
                    f"Approval {aid} requested for {action_type}: {action_detail[:200]} ({reason})",
                    json.dumps({"approval_id": aid, "action_type": action_type, "action_detail": action_detail}),
                ),
            )
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (aid,)).fetchone()
        return self._row_to_approval(row)

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
        return self._row_to_approval(row) if row else None

    def list_approvals(
        self,
        status: ApprovalStatus | None = None,
        task_id: str | None = None,
    ) -> list[ApprovalRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if task_id is not None:
            clauses.append("task_id = ?")
            params.append(task_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM approvals {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [self._row_to_approval(r) for r in rows]

    def resolve_approval(
        self,
        id_or_task_id: str,
        status: ApprovalStatus,
        *,
        decided_by: str = "cli",
    ) -> ApprovalRecord | None:
        """Resolve a pending approval by either approval_id or task_id."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE id = ? AND status = ?",
                (id_or_task_id, ApprovalStatus.PENDING.value),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM approvals WHERE task_id = ? AND status = ? ORDER BY created_at ASC LIMIT 1",
                    (id_or_task_id, ApprovalStatus.PENDING.value),
                ).fetchone()
            if row is None:
                return None

            aid = row["id"]
            tid = row["task_id"]
            conn.execute(
                "UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
                (status.value, decided_by, now, aid),
            )
            conn.execute(
                "INSERT INTO logs (task_id, ts, level, event_type, message, payload_json) VALUES (?, ?, 'INFO', 'approval_resolved', ?, ?)",
                (
                    tid,
                    now,
                    f"Approval {aid} marked {status.value} by {decided_by}",
                    json.dumps({"approval_id": aid, "status": status.value, "decided_by": decided_by}),
                ),
            )
            updated = conn.execute("SELECT * FROM approvals WHERE id = ?", (aid,)).fetchone()
        return self._row_to_approval(updated)
