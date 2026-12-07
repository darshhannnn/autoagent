"""Independent verification step checking results against explicit success criteria."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autoagent.models import ModelRouter
from autoagent.schemas import Plan, VerificationResult

_VERIFIER_SYSTEM = """You are the Critic/Verifier for autoagent.
Your job is to rigorously verify whether the executed steps and actual files on disk satisfy ALL of the plan's success_criteria and the original user task.

Rules:
- Base your judgment on concrete evidence (tool outputs, exit codes, actual workspace files and snippets).
- Mark `passed: true` ONLY if every success criterion is genuinely met.
- If any criterion is not met, set `passed: false`, list what is missing in `missing_or_failed`, and provide a clear `suggested_fix`.
- Return ONLY JSON matching the VerificationResult schema.
"""


def collect_workspace_snapshot(workspace_root: Path, files_changed: list[str], max_preview_chars: int = 1500) -> str:
    """Gather a factual snapshot of workspace files and previews of changed files for the verifier."""
    lines: list[str] = []
    if workspace_root.exists():
        all_files = sorted(p for p in workspace_root.rglob("*") if p.is_file())
        lines.append("Workspace files:")
        for fp in all_files[:50]:
            rel = fp.relative_to(workspace_root)
            lines.append(f"- {rel} ({fp.stat().st_size} bytes)")
        if not all_files:
            lines.append("- (no files)")

    if files_changed:
        lines.append("\nPreviews of created/modified files:")
        for rel_str in files_changed[:10]:
            fp = (workspace_root / rel_str).resolve()
            if fp.exists() and fp.is_file():
                try:
                    content = fp.read_text(encoding="utf-8", errors="replace")
                    if len(content) > max_preview_chars:
                        content = content[:max_preview_chars] + "\n... [truncated]"
                    lines.append(f"\n--- {rel_str} ---\n{content}")
                except OSError:
                    lines.append(f"\n--- {rel_str} --- (unreadable)")
    return "\n".join(lines)


class Verifier:
    """Verifies task completion via the 'critic' model role."""

    def __init__(self, router: ModelRouter):
        self.router = router

    def verify(
        self,
        task_prompt: str,
        plan: Plan,
        step_results: list[dict[str, Any]],
        workspace_root: Path,
        files_changed: list[str],
    ) -> tuple[VerificationResult, int]:
        snapshot = collect_workspace_snapshot(workspace_root, files_changed)
        criteria_block = "\n".join(f"- {c}" for c in plan.success_criteria)
        user_content = (
            f"Original Task:\n{task_prompt}\n\n"
            f"Plan Goal: {plan.goal}\n"
            f"Success Criteria:\n{criteria_block}\n\n"
            f"Execution Results:\n{json.dumps(step_results, indent=2, default=str)}\n\n"
            f"Actual Workspace Evidence:\n{snapshot}\n\n"
            "Evaluate every criterion and return the VerificationResult JSON."
        )
        messages = [
            {"role": "system", "content": _VERIFIER_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        result, resp = self.router.chat_structured("critic", messages, VerificationResult, temperature=0.0)
        return result, resp.total_tokens
