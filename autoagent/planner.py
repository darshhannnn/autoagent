"""Structured task planning and replanning using Pydantic-validated JSON plans."""

from __future__ import annotations

import json
from typing import Any

from autoagent.models import ModelRouter
from autoagent.schemas import Plan

_PLANNER_SYSTEM = """You are the Planner for autoagent, an autonomous local AI agent operating inside a sandboxed workspace directory on Windows.

Your job is to break the user's task into a clear, concise, actionable JSON plan (2 to 6 steps) with explicit `success_criteria` AND executable `runnable_checks`.

Guidelines:
- All paths are ALREADY relative to the workspace root (e.g. `wordstats/cli.py`, NOT `workspace/wordstats/cli.py`).
- Keep steps concrete and minimal. Combine closely related actions when sensible.
- For Python projects with a CLI entry point, include `__init__.py` and `__main__.py` inside the package directory so `python -m <package> ...` works directly from the workspace root.
- MANDATORY END-TO-END STEP: Whenever the task creates a script, CLI, or user-facing deliverable, include a final step that creates a concrete sample input (if needed) and runs the REAL entry point on that real sample input (e.g., `python -m wordstats sample.txt`), plus runs `pytest` if tests exist. Unit tests on helper functions alone are NEVER sufficient.
- MANDATORY RUNNABLE CHECKS: Populate `runnable_checks` with at least one concrete shell command (`command`, `expected_exit_code`, `expected_output_contains`) for every user-facing deliverable so the Verifier can execute them independently in the sandbox.
  - Use allowlisted workspace commands such as `pytest ...`, `python <script>.py`, or `python -m <pkg> <args>` (NEVER `python -c`).
  - Each `runnable_check.criterion` should match one of `success_criteria`.
- Only reference tools from the available tools list.
- Every step must have an integer `id` starting at 1, a clear `description`, an `expected_output`, and optional `tools_hint`.
- `success_criteria` must be a non-empty list of concrete, objectively verifiable statements.
"""


def compact_step_results(step_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip bulky tool arguments and file bodies from step results before replanning."""
    compact: list[dict[str, Any]] = []
    for sr in step_results:
        tools_summary: list[dict[str, Any]] = []
        for tc in sr.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            entry: dict[str, Any] = {
                "tool": tc.get("tool", ""),
                "success": bool(tc.get("success", False)),
            }
            if tc.get("error"):
                entry["error"] = str(tc["error"])[:140]
            tools_summary.append(entry)
        item: dict[str, Any] = {
            "step_id": sr.get("step_id"),
            "description": str(sr.get("description", ""))[:140],
            "status": sr.get("status", "unknown"),
        }
        if sr.get("summary"):
            item["summary"] = str(sr["summary"])[:200]
        if sr.get("error"):
            item["error"] = str(sr["error"])[:200]
        if tools_summary:
            item["tools"] = tools_summary
        compact.append(item)
    return compact


class Planner:
    """Generates and revises structured Plans via the 'planner' model role."""

    def __init__(self, router: ModelRouter, tool_names: list[str] | None = None):
        self.router = router
        self.tool_names = tool_names or []

    def _log_planner_latency(self, mode: str, model: str, latency_ms: float, tokens: int, plan: Plan) -> None:
        self.router._emit_audit(
            {
                "event": "planner_latency",
                "mode": mode,
                "model": model,
                "latency_ms": latency_ms,
                "tokens": tokens,
                "steps": len(plan.steps),
                "runnable_checks": len(plan.runnable_checks),
            }
        )

    def create_plan(
        self,
        task_prompt: str,
        *,
        memories: list[str] | None = None,
        workspace_listing: str = "",
    ) -> tuple[Plan, int]:
        tools_str = ", ".join(self.tool_names) if self.tool_names else "standard file, shell, python, and web tools"
        parts = [
            f"Task:\n{task_prompt}",
            f"\nAvailable tools: {tools_str}",
        ]
        if workspace_listing:
            parts.append(f"\nCurrent workspace contents:\n{workspace_listing}")
        if memories:
            mem_block = "\n".join(f"- {m}" for m in memories)
            parts.append(f"\nRelevant lessons from past tasks:\n{mem_block}")
        parts.append("\nCreate the execution plan now as JSON.")

        messages = [
            {"role": "system", "content": _PLANNER_SYSTEM},
            {"role": "user", "content": "\n".join(parts)},
        ]
        plan, resp = self.router.chat_structured("planner", messages, Plan, temperature=0.1)
        self._log_planner_latency("create_plan", resp.model, resp.latency_ms, resp.total_tokens, plan)
        return plan, resp.total_tokens

    def replan(
        self,
        task_prompt: str,
        previous_plan: Plan,
        step_results: list[dict[str, Any]],
        failure_reason: str,
        *,
        memories: list[str] | None = None,
        workspace_listing: str = "",
    ) -> tuple[Plan, int]:
        tools_str = ", ".join(self.tool_names) if self.tool_names else "standard file, shell, python, and web tools"
        compact_results = compact_step_results(step_results)
        prev_steps_compact = [{"id": s.id, "description": s.description[:120]} for s in previous_plan.steps]
        parts = [
            f"Original Task:\n{task_prompt}",
            f"\nAvailable tools: {tools_str}",
            f"\nPrevious Steps:\n{json.dumps(prev_steps_compact, separators=(',', ':'))}",
            f"\nStep Results (compact):\n{json.dumps(compact_results, separators=(',', ':'))}",
            f"\nReason Replanning Was Triggered:\n{failure_reason[:400]}",
        ]
        if workspace_listing:
            parts.append(f"\nCurrent workspace contents:\n{workspace_listing}")
        if memories:
            mem_block = "\n".join(f"- {m}" for m in memories)
            parts.append(f"\nRelevant lessons from past tasks:\n{mem_block}")
        parts.append(
            "\nProduce a REVISED plan that avoids repeating the failure/loop and finishes the remaining work cleanly. "
            "Do not redo steps whose outputs already exist and are valid unless they need fixing."
        )

        messages = [
            {"role": "system", "content": _PLANNER_SYSTEM},
            {"role": "user", "content": "\n".join(parts)},
        ]
        plan, resp = self.router.chat_structured("planner", messages, Plan, temperature=0.2)
        self._log_planner_latency("replan", resp.model, resp.latency_ms, resp.total_tokens, plan)
        return plan, resp.total_tokens
