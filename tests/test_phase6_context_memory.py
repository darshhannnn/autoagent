"""Phase 6 tests: context compression, long tool output offloading, and SQLite/embedding memory store."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoagent.config import AppConfig
from autoagent.context import ContextManager, estimate_tokens
from autoagent.memory import MemoryStore
from autoagent.safety import BudgetTracker
from autoagent.schemas import ModelResponse


def test_long_tool_output_offloaded_to_file(tmp_path: Path):
    cfg = AppConfig()
    cfg.context.max_tool_output_chars = 500
    out_dir = tmp_path / "outputs"
    cm = ContextManager(cfg, output_dir=out_dir)

    short = cm.process_tool_output("read_file", "short content", step_id=1)
    assert short == "short content"
    assert list(out_dir.iterdir()) == []

    big_text = "START_MARKER\n" + ("A" * 2000) + "\nEND_MARKER"
    preview = cm.process_tool_output("read_file", big_text, step_id=1)
    assert len(preview) < len(big_text)
    assert "START_MARKER" in preview
    assert "END_MARKER" in preview
    assert "saved to:" in preview

    saved_files = list(out_dir.glob("step1_read_file_*.txt"))
    assert len(saved_files) == 1
    assert saved_files[0].read_text(encoding="utf-8") == big_text


def test_context_compression_preserves_plan_and_recent_messages(tmp_path: Path):
    cfg = AppConfig()
    cfg.context.max_history_tokens = 150
    cfg.context.keep_recent_messages = 3

    summarizer_called = {"count": 0}

    class FakeRouter:
        def chat(self, role: str, messages: list[dict[str, Any]], **kwargs: Any) -> ModelResponse:
            assert role == "summarizer"
            summarizer_called["count"] += 1
            return ModelResponse(model="gemma3:1b-it-qat", content="- Earlier steps read config and tested script.", total_tokens=25)

    cm = ContextManager(cfg, router=FakeRouter(), output_dir=tmp_path / "out")  # type: ignore[arg-type]
    budget = BudgetTracker(max_steps=10, max_time_seconds=60, max_tokens=10000)

    messages = [
        {"role": "system", "content": "SYSTEM_PROMPT"},
        {"role": "user", "content": "PINNED_PLAN_AND_CRITERIA"},
        {"role": "assistant", "content": "Older turn 1 " + ("x" * 300)},
        {"role": "user", "content": "Older turn 2 " + ("y" * 300)},
        {"role": "assistant", "content": "Older turn 3 " + ("z" * 300)},
        {"role": "user", "content": "RECENT_1"},
        {"role": "assistant", "content": "RECENT_2"},
        {"role": "user", "content": "RECENT_3"},
    ]

    assert estimate_tokens(messages) > cfg.context.max_history_tokens
    compressed = cm.maybe_compress(messages, budget=budget)

    assert summarizer_called["count"] == 1
    assert budget.tokens_used == 25
    assert compressed[0]["content"] == "SYSTEM_PROMPT"
    assert compressed[1]["content"] == "PINNED_PLAN_AND_CRITERIA"
    assert "[Compressed History Summary]" in compressed[2]["content"]
    assert "Earlier steps read config" in compressed[2]["content"]
    assert [m["content"] for m in compressed[3:]] == ["RECENT_1", "RECENT_2", "RECENT_3"]


def test_memory_store_with_embeddings_and_without_embeddings(tmp_path: Path):
    # 1. With embeddings
    class FakeEmbedClient:
        def embed(self, text: str, model: str | None = None) -> list[float] | None:
            t = text.lower()
            if "hacker news" in t or "hn" in t:
                return [1.0, 0.0, 0.0]
            if "sqlite" in t or "database" in t:
                return [0.0, 1.0, 0.0]
            return [0.0, 0.0, 1.0]

    store = MemoryStore(tmp_path / "mem1.db", client=FakeEmbedClient())  # type: ignore[arg-type]
    store.add_memory("t1", "Fetch Hacker News top stories", "Use the Firebase HN JSON API for reliable fetching.")
    store.add_memory("t2", "Build SQLite migration", "Enable WAL mode for concurrent reads and writes.")

    results = store.retrieve("Scrape HN top 5 stories", limit=1)
    assert len(results) == 1
    assert "Firebase HN JSON API" in results[0]

    # 2. Without embeddings (nomic-embed-text unavailable -> skips embeddings gracefully)
    class NoEmbedClient:
        def embed(self, text: str, model: str | None = None) -> list[float] | None:
            return None

    store2 = MemoryStore(tmp_path / "mem2.db", client=NoEmbedClient())  # type: ignore[arg-type]
    store2.add_memory("t3", "Fetch Hacker News stories", "Always write UTF-8 files on Windows.")
    store2.add_memory("t4", "Configure FastAPI dashboard", "Use htmx polling for live queue status.")

    results2 = store2.retrieve("Hacker News stories script", limit=1)
    assert len(results2) == 1
    assert "UTF-8" in results2[0]
