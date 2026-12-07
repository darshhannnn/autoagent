"""Context compression and long tool output offloading."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from autoagent.config import AppConfig
from autoagent.models import ModelRouter, strip_thinking
from autoagent.safety import BudgetTracker

logger = logging.getLogger(__name__)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Fast character-based token estimate (~4 chars per token)."""
    total_chars = 0
    for msg in messages:
        total_chars += len(str(msg.get("content") or ""))
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg["tool_calls"], default=str))
    return max(1, total_chars // 4)


class ContextManager:
    """Manages conversation history token budget and offloads long tool outputs to files."""

    def __init__(
        self,
        config: AppConfig,
        router: ModelRouter | None = None,
        *,
        output_dir: Path | None = None,
    ):
        self.config = config
        self.router = router
        self.output_dir = output_dir or (config.data_path / "outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._output_counter = 0

    def process_tool_output(self, tool_name: str, text: str, *, step_id: int = 0) -> str:
        """Store long tool outputs on disk and return a truncated preview with file reference."""
        max_chars = self.config.context.max_tool_output_chars
        if len(text) <= max_chars:
            return text

        self._output_counter += 1
        safe_tool = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_name)
        file_path = self.output_dir / f"step{step_id}_{safe_tool}_{self._output_counter:03d}.txt"
        file_path.write_text(text, encoding="utf-8")

        head_len = int(max_chars * 0.7)
        tail_len = max(200, max_chars - head_len - 200)
        head = text[:head_len]
        tail = text[-tail_len:] if len(text) > head_len + tail_len else ""

        preview = (
            f"{head}\n\n"
            f"... [truncated {len(text) - len(head) - len(tail)} chars; "
            f"full output ({len(text)} chars) saved to: {file_path}] ...\n\n"
            f"{tail}"
        )
        return preview.strip()

    def _summarize_messages(self, old_messages: list[dict[str, Any]], budget: BudgetTracker | None) -> str:
        rendered: list[str] = []
        for msg in old_messages:
            role = msg.get("role", "unknown")
            name = f"({msg['name']})" if msg.get("name") else ""
            content = str(msg.get("content") or "")[:1200]
            if msg.get("tool_calls"):
                tc_names = ", ".join(
                    tc.get("function", {}).get("name", "tool") for tc in msg["tool_calls"] if isinstance(tc, dict)
                )
                content = f"[called tools: {tc_names}] {content}".strip()
            rendered.append(f"{role}{name}: {content}")
        transcript = "\n".join(rendered)

        if self.router is not None:
            try:
                resp = self.router.chat(
                    "summarizer",
                    [
                        {
                            "role": "system",
                            "content": (
                                "Summarize the following agent execution history concisely into bullet points. "
                                "Preserve key file paths, command results, errors encountered, and verified facts."
                            ),
                        },
                        {"role": "user", "content": transcript[:12000]},
                    ],
                    temperature=0.0,
                )
                if budget is not None:
                    budget.record_tokens(resp.total_tokens)
                summary = strip_thinking(resp.content).strip()
                if summary:
                    return summary
            except Exception as exc:
                logger.warning("Summarizer model failed (%s); falling back to extractive summary.", exc)

        # Deterministic fallback if summarizer is unavailable
        lines = [line[:200] for line in rendered[-10:]]
        return "Earlier turns (extractive summary):\n" + "\n".join(f"- {l}" for l in lines)

    def maybe_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        plan_summary: str = "",
        budget: BudgetTracker | None = None,
    ) -> list[dict[str, Any]]:
        """Compress older history when token estimate exceeds max_history_tokens.

        Preserves system prompt (index 0), pinned plan/criteria message (index 1),
        and the most recent `keep_recent_messages` turns verbatim.
        """
        threshold = self.config.context.max_history_tokens
        keep_recent = max(2, self.config.context.keep_recent_messages)

        if estimate_tokens(messages) <= threshold:
            return messages

        # Need at least system + pinned plan + older slice + recent slice
        if len(messages) <= 2 + keep_recent:
            return messages

        pinned = messages[:2]
        split_idx = len(messages) - keep_recent
        # Avoid splitting right before an orphan 'tool' message
        while split_idx > 2 and messages[split_idx].get("role") == "tool":
            split_idx -= 1

        older = messages[2:split_idx]
        recent = messages[split_idx:]
        if not older:
            return messages

        summary_text = self._summarize_messages(older, budget=budget)
        summary_msg = {
            "role": "user",
            "content": f"[Compressed History Summary]\n{summary_text}",
        }
        return pinned + [summary_msg] + recent
