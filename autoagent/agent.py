"""Core autonomous agent orchestrating Plan -> Act -> Observe -> Verify -> Replan."""

from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from autoagent.config import AppConfig
from autoagent.executor import Executor
from autoagent.models import ModelExhaustedError, ModelRouter, OllamaClient
from autoagent.planner import Planner
from autoagent.safety import (
    AuditLogger,
    BudgetExceededError,
    BudgetTracker,
    LoopDetector,
    SafetyPolicy,
    classify_task_type,
)
from autoagent.schemas import Plan, TaskStatus, VerificationResult, utc_now_iso
from autoagent.tools import ToolContext, ToolRegistry, build_default_registry
from autoagent.verifier import (
    Verifier,
    WorkspaceRegressionGuard,
    execute_runnable_checks,
    snapshot_workspace_checksums,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentRunResult:
    task_id: str
    status: TaskStatus
    result: str = ""
    error: str = ""
    plan: Plan | None = None
    verification: VerificationResult | None = None
    steps_taken: int = 0
    tokens_used: int = 0
    elapsed_seconds: float = 0.0
    replan_count: int = 0
    files_changed: list[str] = field(default_factory=list)
    report_path: Path | None = None
    workspace_path: Path | None = None


def write_task_report(
    report_path: Path,
    *,
    task_id: str,
    task_prompt: str,
    status: TaskStatus,
    plan: Plan | None,
    step_results: list[dict[str, Any]],
    verification: VerificationResult | None,
    files_changed: list[str],
    steps_taken: int,
    tokens_used: int,
    elapsed_seconds: float,
    replan_count: int,
    error: str = "",
    resumed_from_step: int | None = None,
    workspace_path: Path | None = None,
) -> Path:
    """Write a structured Markdown report (report.md) for a completed or failed task."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        f"# Task Report: {task_id}",
        "",
        f"- **Status:** `{status.value}`",
        f"- **Generated:** {utc_now_iso()}",
        f"- **Steps Taken:** {steps_taken}",
        f"- **Tokens Used:** {tokens_used}",
        f"- **Elapsed Time:** {elapsed_seconds:.2f}s",
        f"- **Replans:** {replan_count}",
    ]
    if workspace_path is not None:
        lines.append(f"- **Workspace:** `{workspace_path}`")
    if resumed_from_step is not None:
        lines.append(f"- **Recovery:** Resumed from checkpoint at step index {resumed_from_step} after prior interruption")
    lines.extend([
        "",
        "## Task Prompt",
        "",
        task_prompt,
        "",
    ])

    if error:
        lines.extend(["## Error / Failure Reason", "", f"```\n{error}\n```", ""])

    if plan is not None:
        lines.extend(["## Plan", "", f"**Goal:** {plan.goal}", "", "### Success Criteria", ""])
        for c in plan.success_criteria:
            lines.append(f"- {c}")
        lines.extend(["", "### Planned Steps", ""])
        for s in plan.steps:
            lines.append(f"{s.id}. {s.description}")
        lines.append("")

    lines.extend(["## Execution Log", ""])
    if step_results:
        for sr in step_results:
            st = sr.get("status", "unknown")
            desc = sr.get("description", "")
            summary = sr.get("summary") or sr.get("error") or ""
            lines.append(f"- **Step {sr.get('step_id')}** (`{st}`): {desc}")
            if summary:
                lines.append(f"  - {summary}")
    else:
        lines.append("- No steps were executed.")
    lines.append("")

    lines.extend(["## Files Changed", ""])
    if files_changed:
        for f in files_changed:
            lines.append(f"- `{f}`")
    else:
        lines.append("- None")
    lines.append("")

    if verification is not None:
        lines.extend(
            [
                "## Verification",
                "",
                f"- **Passed:** `{verification.passed}`",
                f"- **Summary:** {verification.summary}",
                "",
            ]
        )
        for cr in verification.criteria_results:
            st = cr.effective_status
            mark = {"passed": "PASS", "failed": "FAIL", "unverified": "UNVERIFIED"}.get(st, "FAIL")
            lines.append(f"- [{mark}] {cr.criterion} — {cr.evidence}")
        if verification.check_results:
            lines.extend(["", "### Executable Checks", ""])
            for chk in verification.check_results:
                mark = "UNVERIFIED" if chk.unverified else ("PASS" if chk.passed else "FAIL")
                detail = chk.failure_reason if (not chk.passed or chk.unverified) else f"exit={chk.exit_code}"
                lines.append(f"- [{mark}] `{chk.command}` ({detail})")
        if verification.flagged_claims:
            lines.extend(["", "### Flagged Claims", ""])
            for fc in verification.flagged_claims:
                lines.append(f"- {fc}")
        if verification.missing_or_failed:
            lines.append("")
            lines.append("**Missing / Failed:** " + "; ".join(verification.missing_or_failed))

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


_STAGE_EXCLUDE_NAMES = frozenset(
    {
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".git",
        "notes.md",
        "report.md",
        "summary.md",
        "readme.md",
    }
)


def _stage_referenced_inputs(shared_root: Path, task_ws: Path, task_prompt: str) -> list[str]:
    """Copy top-level input fixtures from shared workspace/ into workspace/<task_id>/ ONLY when named in task_prompt."""
    staged: list[str] = []
    if not task_prompt or not shared_root.exists() or shared_root.resolve() == task_ws.resolve():
        return staged
    prompt_lower = task_prompt.lower()
    for entry in sorted(shared_root.iterdir()):
        name = entry.name
        name_l = name.lower()
        if name_l.startswith("task_") or name_l in _STAGE_EXCLUDE_NAMES:
            continue
        # Only stage entries explicitly referenced by name in the user prompt
        if not re.search(rf"(?<![a-z0-9_.-]){re.escape(name_l)}(?:[/\\]|(?![a-z0-9_.-]))", prompt_lower):
            continue
        dest = task_ws / name
        if dest.exists():
            continue
        try:
            if entry.is_dir():
                shutil.copytree(entry, dest)
            elif entry.is_file():
                shutil.copy2(entry, dest)
            staged.append(name)
        except OSError as exc:
            logger.warning("Failed to stage input '%s' into %s: %s", name, task_ws, exc)
    return staged


class AutonomousAgent:
    """Runs a task end-to-end with planning, execution, verification, replanning, and checkpointing."""

    def __init__(
        self,
        config: AppConfig,
        *,
        router: ModelRouter | None = None,
        client: OllamaClient | None = None,
        registry: ToolRegistry | None = None,
        approval_callback: Callable[[str, str, str], bool] | None = None,
        context_manager_factory: Callable[[Path, ModelRouter], Any] | None = None,
        memory_store: Any | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        non_interactive: bool = False,
    ):
        self.config = config
        self.config.ensure_dirs()
        self._owns_client = client is None and router is None
        self.client = client or (router.client if router else OllamaClient(config))
        self.router = router or ModelRouter(config, self.client)
        self.registry = registry or build_default_registry(config)
        self.approval_callback = approval_callback
        self.context_manager_factory = context_manager_factory
        self.memory_store = memory_store
        self.on_event = on_event
        self.non_interactive = non_interactive

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(event_type, data)
            except Exception:
                pass

    def _workspace_listing(self, workspace_root: Path | None = None) -> str:
        ws = (workspace_root or self.config.workspace_path).resolve()
        if not ws.exists():
            return "(empty)"
        skip = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}
        items = sorted(
            p.relative_to(ws)
            for p in ws.rglob("*")
            if p.is_file() and not any(part in skip for part in p.relative_to(ws).parts)
        )[:40]
        return "\n".join(str(p) for p in items) if items else "(empty)"

    def run(
        self,
        task_prompt: str,
        *,
        task_id: str | None = None,
        checkpoint: dict[str, Any] | None = None,
        checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AgentRunResult:
        tid = task_id or f"task_{uuid.uuid4().hex[:10]}"
        task_dir = self.config.data_path / "tasks" / tid
        task_dir.mkdir(parents=True, exist_ok=True)
        audit_logger = AuditLogger(task_dir / "audit.jsonl", task_id=tid)
        report_path = task_dir / "report.md"

        # Wire audit logger onto router for this task run
        prev_audit_cb = self.router.audit_callback
        self.router.audit_callback = audit_logger.log

        # Resolve per-task isolated sandbox (workspace/<task_id>/) when isolate_per_task is enabled
        task_workspace = self.config.task_workspace_path(tid)
        task_workspace.mkdir(parents=True, exist_ok=True)
        staged_inputs: list[str] = []
        if self.config.workspace.isolate_per_task and not checkpoint:
            staged_inputs = _stage_referenced_inputs(self.config.workspace_path, task_workspace, task_prompt)

        safety = SafetyPolicy(self.config, workspace_root=task_workspace)
        ctx = ToolContext(
            config=self.config,
            safety=safety,
            workspace_root=task_workspace,
            task_id=tid,
            audit_logger=audit_logger,
            approval_callback=self.approval_callback,
            router=self.router,
            non_interactive=self.non_interactive,
            task_prompt=task_prompt,
        )

        # Optional context manager (Phase 6)
        context_mgr = None
        if self.context_manager_factory is not None:
            context_mgr = self.context_manager_factory(task_dir / "outputs", self.router)
        else:
            try:
                from autoagent.context import ContextManager

                context_mgr = ContextManager(self.config, self.router, output_dir=task_dir / "outputs")
            except ImportError:
                context_mgr = None

        # Restore checkpoint if resuming after crash
        cp = checkpoint or {}
        task_type = classify_task_type(task_prompt)
        effective_max_tokens = (
            max(self.config.budgets.max_tokens, self.config.budgets.research_max_tokens)
            if task_type == "research"
            else self.config.budgets.max_tokens
        )
        effective_max_time = (
            max(self.config.budgets.max_time_seconds, self.config.budgets.research_max_time_seconds)
            if task_type == "research"
            else self.config.budgets.max_time_seconds
        )
        budget = BudgetTracker(
            max_steps=self.config.budgets.max_steps,
            max_time_seconds=effective_max_time,
            max_tokens=effective_max_tokens,
            max_replans=self.config.budgets.max_replans,
            initial_steps=int(cp.get("steps_taken", 0)),
            initial_tokens=int(cp.get("tokens_used", 0)),
            initial_elapsed_seconds=float(cp.get("elapsed_seconds", 0.0)),
            initial_replans=int(cp.get("replan_count", 0)),
            on_clock_gap=lambda gap_s: audit_logger.log(
                {
                    "event": "clock_gap_ignored",
                    "source": "budget",
                    "gap_seconds": round(gap_s, 2),
                }
            ),
        )
        audit_logger.on_log = budget.tick
        loop_detector = LoopDetector(threshold=self.config.budgets.loop_detection_threshold)

        plan: Plan | None = None
        if cp.get("plan_json"):
            try:
                plan = Plan.model_validate_json(cp["plan_json"])
            except Exception:
                plan = None
        original_goal: str = str(cp.get("original_goal") or (plan.goal if plan else ""))

        step_results: list[dict[str, Any]] = list(cp.get("step_results", []))
        current_step_index: int = int(cp.get("current_step_index", 0))
        resumed_from_step: int | None = current_step_index if checkpoint else None
        ctx.files_changed = list(cp.get("files_changed", []))

        # Capture pre-task workspace checksum manifest for the generic no-data-loss invariant
        if isinstance(cp.get("initial_checksum_manifest"), dict):
            initial_manifest: dict[str, str] = dict(cp["initial_checksum_manifest"])
        else:
            initial_manifest = snapshot_workspace_checksums(task_workspace)
            if initial_manifest:
                (task_dir / "initial_manifest.json").write_text(
                    json.dumps(initial_manifest, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
        ctx.initial_checksum_manifest = initial_manifest

        planner = Planner(self.router, tool_names=self.registry.names(), safety=safety)
        executor = Executor(self.router, self.registry, context_manager=context_mgr)
        verifier = Verifier(self.router)
        regression_guard = WorkspaceRegressionGuard(task_workspace, task_dir / "_best_snapshot")

        # Retrieve relevant lessons from memory if configured
        memories: list[str] = []
        if self.memory_store is not None:
            try:
                memories = self.memory_store.retrieve(task_prompt, limit=3)
            except Exception as exc:
                logger.debug("Memory retrieval failed: %s", exc)

        verification: VerificationResult | None = None
        final_status = TaskStatus.FAILED
        final_error = ""
        final_summary = ""

        def persist_checkpoint() -> None:
            if checkpoint_callback is None:
                return
            state = {
                "task_id": tid,
                "original_goal": original_goal,
                "plan_json": plan.model_dump_json() if plan else "",
                "current_step_index": current_step_index,
                "step_results": step_results,
                "steps_taken": budget.steps_taken,
                "tokens_used": budget.tokens_used,
                "elapsed_seconds": round(budget.elapsed_seconds, 2),
                "replan_count": budget.replan_count,
                "files_changed": list(ctx.files_changed),
                "initial_checksum_manifest": dict(ctx.initial_checksum_manifest),
            }
            checkpoint_callback(state)

        def _log_ollama_ps(phase: str) -> None:
            if self.client is None or not hasattr(self.client, "get_ps"):
                return
            try:
                models_ps = self.client.get_ps()
                audit_logger.log({"event": "ollama_ps", "phase": phase, "models": models_ps})
            except Exception:
                pass

        try:
            audit_logger.log(
                {
                    "event": "task_started",
                    "prompt": task_prompt,
                    "resumed": bool(checkpoint),
                    "workspace_path": str(task_workspace),
                    **({"staged_inputs": staged_inputs} if staged_inputs else {}),
                }
            )
            _log_ollama_ps("task_start")
            if initial_manifest:
                audit_logger.log(
                    {
                        "event": "initial_manifest_captured",
                        "file_count": len(initial_manifest),
                    }
                )
            self._emit("task_started", {"task_id": tid, "prompt": task_prompt, "resumed": bool(checkpoint)})

            # Initial planning if not already restored from checkpoint
            if plan is None:
                budget.check()
                self._emit("planning", {"task_id": tid, "replan": 0})
                plan, tok = planner.create_plan(
                    task_prompt,
                    memories=memories,
                    workspace_listing=self._workspace_listing(task_workspace),
                )
                original_goal = original_goal or plan.goal
                budget.record_tokens(tok)
                current_step_index = 0
                persist_checkpoint()
                audit_logger.log({"event": "plan_created", "plan": plan.model_dump()})
                _log_ollama_ps("after_plan")
                self._emit("plan_ready", {"task_id": tid, "plan": plan.model_dump()})

            # Outer Plan -> Act -> Observe -> Verify -> Replan loop
            prev_failed_check_sig: tuple[tuple[str, str], ...] | None = None
            while True:
                if cancel_check and cancel_check():
                    final_status = TaskStatus.CANCELLED
                    final_error = "Task cancelled by user"
                    break

                replan_needed = False
                replan_reason = ""
                hard_abort = False
                completed_checks_from_step = None

                assert plan is not None
                while current_step_index < len(plan.steps):
                    if cancel_check and cancel_check():
                        final_status = TaskStatus.CANCELLED
                        final_error = "Task cancelled by user"
                        hard_abort = True
                        break

                    budget.check()
                    step = plan.steps[current_step_index]
                    self._emit(
                        "step_started",
                        {
                            "task_id": tid,
                            "step_index": current_step_index,
                            "step_id": step.id,
                            "description": step.description,
                        },
                    )
                    audit_logger.log(
                        {
                            "event": "step_started",
                            "step_index": current_step_index,
                            "step_id": step.id,
                            "description": step.description,
                        }
                    )

                    outcome = executor.execute_step(
                        task_prompt=task_prompt,
                        plan=plan,
                        step=step,
                        prior_results=step_results,
                        ctx=ctx,
                        budget=budget,
                        loop_detector=loop_detector,
                        on_event=self._emit,
                        regression_guard=regression_guard,
                    )

                    entry = {
                        "step_index": current_step_index,
                        "step_id": step.id,
                        "description": step.description,
                        "status": "done" if outcome.success else "failed",
                        "summary": outcome.summary,
                        "error": outcome.error,
                        "tool_calls": outcome.tool_calls,
                    }
                    step_results.append(entry)
                    audit_logger.log({"event": "step_finished", **entry})
                    self._emit("step_finished", {"task_id": tid, **entry})

                    if outcome.budget_exceeded:
                        final_status = TaskStatus.FAILED
                        final_error = outcome.error
                        hard_abort = True
                        persist_checkpoint()
                        break

                    if outcome.approval_denied:
                        final_status = TaskStatus.FAILED
                        final_error = outcome.error
                        hard_abort = True
                        persist_checkpoint()
                        break

                    if outcome.loop_detected:
                        replan_needed = True
                        replan_reason = outcome.error
                        persist_checkpoint()
                        break

                    if outcome.checks_completed and outcome.precomputed_checks:
                        completed_checks_from_step = outcome.precomputed_checks
                        current_step_index = len(plan.steps)
                        persist_checkpoint()
                        break

                    if not outcome.success:
                        replan_needed = True
                        replan_reason = f"Step {step.id} ('{step.description}') failed: {outcome.error}"
                        persist_checkpoint()
                        break

                    current_step_index += 1
                    loop_detector.reset()
                    persist_checkpoint()

                if hard_abort:
                    break

                # If all steps succeeded, run executable runnable_checks IMMEDIATELY before calling critic LLM
                if not replan_needed:
                    budget.check()
                    precomputed_checks = completed_checks_from_step
                    if precomputed_checks is None:
                        computed = execute_runnable_checks(
                            plan.runnable_checks,
                            self.registry,
                            ctx,
                            task_prompt=task_prompt,
                        )
                        if computed:
                            precomputed_checks = computed
                            self._emit("running_checks", {"task_id": tid, "count": len(precomputed_checks)})
                            audit_logger.log(
                                {
                                    "event": "runnable_checks_executed",
                                    "results": [c.model_dump() for c in precomputed_checks],
                                }
                            )
                            self._emit(
                                "checks_finished",
                                {
                                    "task_id": tid,
                                    "passed": sum(1 for c in precomputed_checks if c.passed),
                                    "total": len(precomputed_checks),
                                    "failed": [c.command for c in precomputed_checks if not c.passed],
                                },
                            )

                            # Build actual-vs-expected diff and fail/replan immediately ONLY for actual FAILED checks
                            # (checks that are strictly `unverified` because the planner invented expected substrings
                            # while the command exited 0 proceed to critic verification -> `done_unverified` if valid).
                            hard_failed = [c for c in precomputed_checks if not c.passed and not c.unverified]
                            if hard_failed:
                                diff_lines: list[str] = []
                                for idx, chk_res in enumerate(precomputed_checks):
                                    if chk_res.passed or chk_res.unverified:
                                        continue
                                    status_tag = "FAILED"
                                    if idx < len(plan.runnable_checks):
                                        chk_cfg = plan.runnable_checks[idx]
                                        diff_lines.append(
                                            f"[{status_tag}] Command: `{chk_res.command}` (exit={chk_res.exit_code}, "
                                            f"expected_exit={chk_cfg.expected_exit_code})\n"
                                            f"  Expected output contains: {chk_cfg.expected_output_contains}\n"
                                            f"  Actual output: {chk_res.output_preview[:300]!r}\n"
                                            f"  Reason: {chk_res.failure_reason}"
                                        )
                                    else:
                                        diff_lines.append(
                                            f"[{status_tag}] Check: `{chk_res.command}` ({chk_res.criterion})\n"
                                            f"  Details: {chk_res.output_preview[:300]}\n"
                                            f"  Reason: {chk_res.failure_reason}"
                                        )
                                draft_verif = VerificationResult(
                                    passed=False,
                                    summary=f"Early executable checks failed ({len(hard_failed)}/{len(precomputed_checks)}).",
                                    missing_or_failed=[f"`{c.command}`: {c.failure_reason}" for c in hard_failed],
                                    suggested_fix="Fix the implementation so actual output matches expected output:\n"
                                    + "\n".join(diff_lines),
                                )
                                verification = verifier._reconcile_verdict(plan, draft_verif, precomputed_checks)
                                audit_logger.log({"event": "verification", "result": verification.model_dump()})
                                self._emit("verified", {"task_id": tid, "result": verification.model_dump()})

                                # No-progress detector: stop early if two consecutive attempts fail identically
                                cur_sig = tuple(
                                    sorted((c.command.strip().lower(), c.failure_reason.strip()) for c in hard_failed)
                                )
                                if prev_failed_check_sig is not None and cur_sig == prev_failed_check_sig:
                                    detail = "; ".join(f"`{cmd}`: {err}" for cmd, err in cur_sig)
                                    final_status = TaskStatus.FAILED
                                    final_error = (
                                        f"no progress: identical failing checks repeated across 2 consecutive attempts "
                                        f"({detail})"
                                    )
                                    audit_logger.log(
                                        {
                                            "event": "no_progress_detected",
                                            "failing_checks": [list(pair) for pair in cur_sig],
                                            "replan_count": budget.replan_count,
                                        }
                                    )
                                    self._emit("no_progress", {"task_id": tid, "error": final_error})
                                    break
                                prev_failed_check_sig = cur_sig

                                replan_needed = True
                                replan_reason = "Early runnable checks failed (actual vs expected):\n" + "\n".join(
                                    diff_lines
                                )

                    if not replan_needed:
                        self._emit("verifying", {"task_id": tid})
                        verification, tok = verifier.verify(
                            task_prompt=task_prompt,
                            plan=plan,
                            step_results=step_results,
                            workspace_root=task_workspace,
                            files_changed=ctx.files_changed,
                            registry=self.registry,
                            ctx=ctx,
                            precomputed_checks=precomputed_checks,
                        )
                        budget.record_tokens(tok)
                        audit_logger.log({"event": "verification", "result": verification.model_dump()})
                        self._emit("verified", {"task_id": tid, "result": verification.model_dump()})

                        if verification.passed:
                            final_status = (
                                TaskStatus.DONE_UNVERIFIED if verification.unverified else TaskStatus.DONE
                            )
                            final_summary = verification.summary
                            break

                        replan_needed = True
                        missing = "; ".join(verification.missing_or_failed)
                        replan_reason = (
                            f"Verification failed: {verification.summary}. "
                            f"Missing/failed: {missing}. Suggested fix: {verification.suggested_fix}"
                        )

                # Handle replanning
                if replan_needed:
                    if not budget.can_replan():
                        final_status = TaskStatus.FAILED
                        final_error = f"Max replans ({budget.max_replans}) exhausted. Last reason: {replan_reason}"
                        break

                    budget.check()
                    budget.record_replan()
                    loop_detector.reset()
                    self._emit(
                        "replanning",
                        {"task_id": tid, "replan_count": budget.replan_count, "reason": replan_reason},
                    )
                    audit_logger.log(
                        {
                            "event": "replan_triggered",
                            "replan_count": budget.replan_count,
                            "reason": replan_reason,
                        }
                    )

                    plan, tok = planner.replan(
                        task_prompt=task_prompt,
                        previous_plan=plan,
                        step_results=step_results,
                        failure_reason=replan_reason,
                        memories=memories,
                        workspace_listing=self._workspace_listing(task_workspace),
                        original_goal=original_goal,
                    )
                    budget.record_tokens(tok)
                    current_step_index = 0
                    persist_checkpoint()
                    audit_logger.log({"event": "plan_revised", "plan": plan.model_dump()})
                    self._emit("plan_ready", {"task_id": tid, "plan": plan.model_dump(), "replan": budget.replan_count})

        except BudgetExceededError as exc:
            final_status = TaskStatus.FAILED
            final_error = str(exc)
            audit_logger.log({"event": "budget_exceeded", "error": final_error})
        except ModelExhaustedError as exc:
            final_status = TaskStatus.FAILED
            final_error = str(exc)
            audit_logger.log({"event": "model_exhausted", "error": final_error})
        except Exception as exc:
            final_status = TaskStatus.FAILED
            final_error = f"Unhandled agent error: {type(exc).__name__}: {exc}"
            logger.exception("Unhandled error during task %s", tid)
            audit_logger.log({"event": "agent_error", "error": final_error})
        finally:
            self.router.audit_callback = prev_audit_cb
            persist_checkpoint()
            write_task_report(
                report_path,
                task_id=tid,
                task_prompt=task_prompt,
                status=final_status,
                plan=plan,
                step_results=step_results,
                verification=verification,
                files_changed=ctx.files_changed,
                steps_taken=budget.steps_taken,
                tokens_used=budget.tokens_used,
                elapsed_seconds=budget.elapsed_seconds,
                replan_count=budget.replan_count,
                error=final_error,
                resumed_from_step=resumed_from_step,
                workspace_path=task_workspace,
            )
            audit_logger.log(
                {
                    "event": "task_finished",
                    "status": final_status.value,
                    "task_type": task_type,
                    "workspace_path": str(task_workspace),
                    "steps_taken": budget.steps_taken,
                    "tokens_used": budget.tokens_used,
                    "cumulative_tokens_used": budget.cumulative_tokens_used,
                    "max_tokens": budget.max_tokens,
                    "max_time_seconds": budget.max_time_seconds,
                    "elapsed_seconds": round(budget.elapsed_seconds, 2),
                    "wall_elapsed_seconds": round(budget.wall_elapsed_seconds, 2),
                    "ignored_gap_seconds": round(budget.ignored_gap_seconds, 2),
                    "replan_count": budget.replan_count,
                    "error": final_error,
                    "report_path": str(report_path),
                }
            )
            self._emit(
                "task_finished",
                {
                    "task_id": tid,
                    "status": final_status.value,
                    "result": final_summary,
                    "error": final_error,
                    "report_path": str(report_path),
                    "workspace_path": str(task_workspace),
                },
            )

        # Store lesson in memory if completed (or notable failure)
        if self.memory_store is not None and final_status == TaskStatus.DONE:
            try:
                lesson = (
                    f"Task: {task_prompt[:200]} | Outcome: {final_summary[:300]} | "
                    f"Files: {', '.join(ctx.files_changed[:5])}"
                )
                self.memory_store.add_memory(tid, task_prompt, lesson)
            except Exception as exc:
                logger.debug("Failed to store memory: %s", exc)

        return AgentRunResult(
            task_id=tid,
            status=final_status,
            result=final_summary,
            error=final_error,
            plan=plan,
            verification=verification,
            steps_taken=budget.steps_taken,
            tokens_used=budget.tokens_used,
            elapsed_seconds=round(budget.elapsed_seconds, 2),
            replan_count=budget.replan_count,
            files_changed=list(ctx.files_changed),
            report_path=report_path,
            workspace_path=task_workspace,
        )
