"""SQLite lesson memory store with optional Ollama embeddings (nomic-embed-text)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from autoagent.models import OllamaClient
from autoagent.schemas import utc_now_iso

_MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    task_prompt TEXT NOT NULL,
    lesson TEXT NOT NULL,
    embedding_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
"""

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _keyword_score(query: str, text: str) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    t_tokens = set(_TOKEN_RE.findall(text.lower()))
    if not q_tokens or not t_tokens:
        return 0.0
    overlap = len(q_tokens & t_tokens)
    return overlap / math.sqrt(len(q_tokens) * len(t_tokens))


class MemoryStore:
    """Persists task lessons in SQLite and retrieves relevant lessons using embeddings or keyword fallback."""

    def __init__(
        self,
        db_path: Path,
        *,
        client: OllamaClient | None = None,
        embedding_model: str = "nomic-embed-text",
    ):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = client
        self.embedding_model = embedding_model
        self._embeddings_available: bool | None = None
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_MEMORY_SCHEMA)

    def _try_embed(self, text: str) -> list[float] | None:
        if self.client is None or self._embeddings_available is False:
            return None
        vec = self.client.embed(text, model=self.embedding_model)
        if vec is None:
            self._embeddings_available = False
            return None
        self._embeddings_available = True
        return vec

    def add_memory(self, task_id: str, task_prompt: str, lesson: str) -> int:
        vec = self._try_embed(f"{task_prompt}\n{lesson}")
        emb_json = json.dumps(vec) if vec else ""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (task_id, task_prompt, lesson, embedding_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, task_prompt, lesson, emb_json, now),
            )
            return int(cur.lastrowid or 0)

    def list_memories(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, task_id, task_prompt, lesson, created_at FROM memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def retrieve(self, query: str, limit: int = 3, min_score: float = 0.15) -> list[str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT task_prompt, lesson, embedding_json FROM memories ORDER BY id DESC LIMIT 200"
            ).fetchall()
        if not rows:
            return []

        q_vec = self._try_embed(query)
        scored: list[tuple[float, str]] = []

        for row in rows:
            lesson = str(row["lesson"])
            score = 0.0
            if q_vec is not None and row["embedding_json"]:
                try:
                    r_vec = json.loads(row["embedding_json"])
                    score = _cosine_similarity(q_vec, r_vec)
                except json.JSONDecodeError:
                    score = 0.0
            else:
                score = _keyword_score(query, f"{row['task_prompt']} {lesson}")

            if score >= min_score:
                scored.append((score, lesson))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [lesson for _, lesson in scored[:limit]]
