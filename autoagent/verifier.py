"""Independent executable verification checking results via sandboxed runnable checks and critic review."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from autoagent.models import ModelRouter
from autoagent.planner import criterion_matches, is_expected_value_grounded, is_structural_file_check
from autoagent.schemas import (
    CriterionCheck,
    Plan,
    RunnableCheck,
    RunnableCheckResult,
    VerificationResult,
)
from autoagent.tools import ToolContext, ToolRegistry

_VERIFIER_SYSTEM = """You are the Critic/Verifier for autoagent.
Evaluate ONLY the listed success criteria using the executed runnable check results and workspace file list.
Rules:
- Base your judgment primarily on EXECUTED RUNNABLE CHECK OUTPUTS.
- File listing alone NEVER overrides a failed runnable check.
- Set `passed: true` ONLY if every check passed and every listed criterion is met.
- If anything failed or is missing, set `passed: false`, list failures in `missing_or_failed`, and give a concrete `suggested_fix`.
- Return ONLY JSON matching the VerificationResult schema.
"""


def collect_workspace_file_list(workspace_root: Path, files_changed: list[str]) -> str:
    """Gather a compact workspace file listing (paths + byte sizes only; no file contents)."""
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv"}
    lines: list[str] = ["Workspace files:"]
    if workspace_root.exists():
        all_files = sorted(
            p for p in workspace_root.rglob("*") if p.is_file() and not any(part in skip_dirs for part in p.parts)
        )
        for fp in all_files[:50]:
            rel = fp.relative_to(workspace_root).as_posix()
            lines.append(f"- {rel} ({fp.stat().st_size} bytes)")
        if not all_files:
            lines.append("- (no files)")
    else:
        lines.append("- (workspace does not exist)")
    if files_changed:
        lines.append("Files changed: " + ", ".join(files_changed[:20]))
    return "\n".join(lines)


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


def _criterion_matches(criterion: str, check_criterion: str, *, check_command: str = "") -> bool:
    return criterion_matches(criterion, check_criterion, check_command=check_command)


def execute_runnable_checks(
    checks: list[RunnableCheck],
    registry: ToolRegistry | None,
    ctx: ToolContext | None,
    *,
    task_prompt: str = "",
) -> list[RunnableCheckResult]:
    """Execute planned runnable checks through the sandboxed run_shell tool."""
    if not checks or registry is None or ctx is None:
        return []

    results: list[RunnableCheckResult] = []
    for chk in checks:
        structural_file = is_structural_file_check(chk.command)
        # For structural README/file checks, never require the filename itself as content; verify exists & non-empty (+ optional '#')
        effective_expected = (
            [s for s in chk.expected_output_contains if s.strip() and not re.match(r"(?i)^readme(?:\.md)?$", s.strip())]
            if structural_file
            else [s for s in chk.expected_output_contains if s.strip()]
        )
        ungrounded = (
            [s for s in effective_expected if not is_expected_value_grounded(s, task_prompt)]
            if (task_prompt and not structural_file)
            else []
        )
        tool_res = registry.execute("run_shell", {"command": chk.command}, ctx)
        raw_exit = tool_res.metadata.get("exit_code")
        exit_code = int(raw_exit) if raw_exit is not None else (0 if tool_res.success else 1)
        output = tool_res.output or ""
        combined = f"{output}\n{tool_res.error}".strip()

        failures: list[str] = []
        if not tool_res.success and chk.expected_exit_code == 0:
            failures.append(tool_res.error or f"Command exited with code {exit_code}")
        elif exit_code != chk.expected_exit_code:
            failures.append(f"Expected exit code {chk.expected_exit_code}, got {exit_code}")

        if structural_file:
            # Must be non-empty (run_shell reports '(exit code 0, no output)' when file is empty)
            stripped = output.strip()
            if not stripped or stripped.startswith("(exit code 0, no output)"):
                failures.append("File exists but is empty")
            else:
                fence_count = sum(1 for line in output.splitlines() if line.lstrip().startswith("```"))
                if fence_count % 2 != 0:
                    failures.append(
                        f"Unbalanced markdown code fence lines (``` count={fence_count}, expected even number)"
                    )

        # Only enforce grounded expected_output_contains; invented guesses mark the check unverified
        grounded_expected = [s for s in effective_expected if s not in ungrounded]
        lower_out = output.lower()
        for expected_sub in grounded_expected:
            m_req = re.fullmatch(r"\s*(\d+)\s+passed\s*", expected_sub.lower())
            if m_req and "pytest" in chk.command.lower():
                req_n = int(m_req.group(1))
                m_act = re.search(r"(\d+)\s+passed", lower_out)
                if not m_act or int(m_act.group(1)) < req_n:
                    actual_str = m_act.group(1) if m_act else "0"
                    failures.append(f"Expected at least {req_n} passed tests, got {actual_str}")
            elif expected_sub.lower() not in lower_out:
                failures.append(f"Expected output substring {expected_sub!r} not found in output")

        is_unverified = bool(ungrounded) and len(failures) == 0
        passed = len(failures) == 0 and not is_unverified
        failure_reason = "; ".join(failures)
        if is_unverified:
            failure_reason = f"Invented expected_output_contains not in user prompt: {ungrounded!r}"

        results.append(
            RunnableCheckResult(
                criterion=chk.criterion,
                command=chk.command,
                passed=passed,
                exit_code=exit_code,
                output_preview=combined[:800],
                failure_reason=failure_reason,
                unverified=is_unverified,
                ungrounded_values=ungrounded,
            )
        )
    return results


_SNAPSHOT_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".git", ".venv", "venv"})
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)


def score_check_results(results: list[RunnableCheckResult]) -> tuple[int, int]:
    """Return comparable check score (passing_checks_count, pytest_tests_passed_count)."""
    passed_checks = sum(1 for r in results if r.passed and not r.unverified)
    pytest_passed = 0
    for r in results:
        if "pytest" in r.command.lower():
            m = _PYTEST_PASSED_RE.search(r.output_preview or "")
            if m:
                pytest_passed += int(m.group(1))
    return (passed_checks, pytest_passed)


class WorkspaceRegressionGuard:
    """Tracks the best runnable-check score + workspace snapshot and reverts edits that regress checks."""

    def __init__(self, workspace_root: Path, snapshot_dir: Path):
        self.workspace_root = workspace_root.resolve()
        self.snapshot_dir = snapshot_dir.resolve()
        self.best_score: tuple[int, int] = (0, 0)
        self.best_results: list[RunnableCheckResult] = []
        self.has_snapshot: bool = False
        self.regressions_detected: int = 0
        self._check_signature: tuple[str, ...] | None = None

    def _save_snapshot(self) -> None:
        if self.snapshot_dir.exists():
            shutil.rmtree(self.snapshot_dir, ignore_errors=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if not self.workspace_root.exists():
            return
        for fp in self.workspace_root.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(self.workspace_root)
            if any(part in _SNAPSHOT_SKIP_DIRS for part in rel.parts):
                continue
            dest = self.snapshot_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dest)
        self.has_snapshot = True

    def _restore_snapshot(self) -> None:
        if not self.has_snapshot or not self.snapshot_dir.exists():
            return
        # Remove current non-cache workspace files
        if self.workspace_root.exists():
            for fp in sorted(self.workspace_root.rglob("*"), reverse=True):
                rel = fp.relative_to(self.workspace_root)
                if any(part in _SNAPSHOT_SKIP_DIRS for part in rel.parts):
                    continue
                try:
                    if fp.is_file():
                        fp.unlink()
                    elif fp.is_dir() and not any(fp.iterdir()):
                        fp.rmdir()
                except OSError:
                    continue
        # Copy snapshot files back into workspace
        for fp in self.snapshot_dir.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(self.snapshot_dir)
            dest = self.workspace_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dest)

    def evaluate(self, check_results: list[RunnableCheckResult], *, allow_revert: bool = True) -> tuple[bool, str]:
        """Record new best score/snapshot or revert workspace if an edit regressed check score."""
        if not check_results:
            return False, ""
        cur_score = score_check_results(check_results)
        sig = tuple(sorted(r.command.strip().lower() for r in check_results))

        # If the plan's check set changed (e.g. after a replan), re-baseline instead of comparing apples to oranges
        if self._check_signature is not None and sig != self._check_signature:
            self._check_signature = sig
            self.best_score = cur_score
            self.best_results = list(check_results)
            if cur_score > (0, 0):
                self._save_snapshot()
            else:
                self.has_snapshot = False
            return False, ""

        self._check_signature = sig

        if cur_score > self.best_score:
            self.best_score = cur_score
            self.best_results = list(check_results)
            self._save_snapshot()
            return False, ""

        if allow_revert and self.has_snapshot and cur_score < self.best_score:
            self.regressions_detected += 1
            prev_by_cmd = {r.command: r for r in self.best_results}
            regressed_lines: list[str] = []
            for r in check_results:
                prev = prev_by_cmd.get(r.command)
                if prev and prev.passed and not r.passed:
                    regressed_lines.append(
                        f"- `{r.command}` regressed from PASS to FAIL: {r.failure_reason or r.output_preview[:200]}"
                    )
                elif "pytest" in r.command.lower() and prev is not None:
                    prev_m = _PYTEST_PASSED_RE.search(prev.output_preview or "")
                    cur_m = _PYTEST_PASSED_RE.search(r.output_preview or "")
                    prev_n = int(prev_m.group(1)) if prev_m else 0
                    cur_n = int(cur_m.group(1)) if cur_m else 0
                    if cur_n < prev_n:
                        regressed_lines.append(
                            f"- `{r.command}` pytest passed tests dropped from {prev_n} to {cur_n}"
                        )
            if not regressed_lines:
                regressed_lines.append(
                    f"- Check score dropped from {self.best_score[0]}/{len(check_results)} "
                    f"to {cur_score[0]}/{len(check_results)}"
                )
            self._restore_snapshot()
            diff_msg = (
                f"that edit made things worse (checks regressed from {self.best_score[0]}/{len(check_results)} "
                f"to {cur_score[0]}/{len(check_results)}; workspace restored to best snapshot):\n"
                + "\n".join(regressed_lines)
            )
            return True, diff_msg

        return False, ""


class Verifier:
    """Verifies task completion by running planned sandboxed checks plus critic evaluation."""

    def __init__(self, router: ModelRouter):
        self.router = router

    def _reconcile_verdict(
        self,
        plan: Plan,
        critic_result: VerificationResult,
        check_results: list[RunnableCheckResult],
    ) -> VerificationResult:
        """Deterministically enforce runnable check outcomes and flag unchecked criteria as unverified."""
        critic_result.check_results = list(check_results)

        # Build reconciled per-criterion results covering all plan.success_criteria
        existing_by_crit = {c.criterion.strip().lower(): c for c in critic_result.criteria_results}
        reconciled: list[CriterionCheck] = []

        for crit in plan.success_criteria:
            matching_checks = [
                cr for cr in check_results if _criterion_matches(crit, cr.criterion, check_command=cr.command)
            ]
            prior = existing_by_crit.get(crit.strip().lower())

            if matching_checks:
                if any(not mc.passed and not mc.unverified for mc in matching_checks):
                    reasons = "; ".join(
                        f"`{mc.command}` failed: {mc.failure_reason}"
                        for mc in matching_checks
                        if not mc.passed and not mc.unverified
                    )
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=False, status="failed", evidence=reasons)
                    )
                elif any(mc.unverified for mc in matching_checks):
                    reasons = "; ".join(
                        f"`{mc.command}` unverified ({mc.failure_reason})"
                        for mc in matching_checks
                        if mc.unverified
                    )
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=False, status="unverified", evidence=reasons)
                    )
                else:
                    cmds = ", ".join(f"`{mc.command}` (exit={mc.exit_code})" for mc in matching_checks)
                    evidence = f"Verified by runnable check(s): {cmds}"
                    reconciled.append(
                        CriterionCheck(criterion=crit, passed=True, status="passed", evidence=evidence)
                    )
            else:
                # No runnable check covered this criterion -> explicitly flag as 'unverified'
                base_ev = prior.evidence if prior and prior.evidence else "Inspected via logs/files only"
                passed_flag = prior.passed if prior is not None else critic_result.passed
                reconciled.append(
                    CriterionCheck(
                        criterion=crit,
                        passed=passed_flag,
                        status="unverified",
                        evidence=f"{base_ev} (unverified: no runnable check executed)",
                    )
                )

        critic_result.criteria_results = reconciled

        # HARD GATE: Any failed OR unverified-invented runnable check cannot count toward done!
        failed_checks = [cr for cr in check_results if not cr.passed and not cr.unverified]
        unverified_checks = [cr for cr in check_results if cr.unverified]
        if failed_checks or unverified_checks:
            critic_result.passed = False
            fail_summaries = [
                f"Check `{fc.command}` failed ({fc.failure_reason}). Output: {fc.output_preview[:250]}"
                for fc in failed_checks
            ] + [
                f"Check `{uc.command}` unverified ({uc.failure_reason}). Output: {uc.output_preview[:250]}"
                for uc in unverified_checks
            ]
            for fs in fail_summaries:
                if fs not in critic_result.missing_or_failed:
                    critic_result.missing_or_failed.append(fs)
            if not critic_result.summary or "all success criteria" in critic_result.summary.lower():
                critic_result.summary = (
                    f"{len(failed_checks)} failed and {len(unverified_checks)} unverified executable check(s) "
                    f"out of {len(check_results)}."
                )
            if not critic_result.suggested_fix:
                critic_result.suggested_fix = "Fix the code or checks so all grounded runnable checks pass: " + "; ".join(
                    fail_summaries
                )

        return critic_result

    def verify(
        self,
        task_prompt: str,
        plan: Plan,
        step_results: list[dict[str, Any]],
        workspace_root: Path,
        files_changed: list[str],
        *,
        registry: ToolRegistry | None = None,
        ctx: ToolContext | None = None,
        precomputed_checks: list[RunnableCheckResult] | None = None,
    ) -> tuple[VerificationResult, int]:
        check_results = (
            precomputed_checks
            if precomputed_checks is not None
            else execute_runnable_checks(plan.runnable_checks, registry, ctx, task_prompt=task_prompt)
        )

        # Partition criteria: those covered by >= 1 runnable check vs those with no runnable check
        unlinked_criteria = [
            crit
            for crit in plan.success_criteria
            if not any(_criterion_matches(crit, cr.criterion, check_command=cr.command) for cr in check_results)
        ]

        # Deterministic fast path: if every success criterion links to >= 1 runnable check and all checks pass,
        # mark done immediately WITHOUT calling the LLM critic.
        if (
            plan.success_criteria
            and check_results
            and not unlinked_criteria
            and all(cr.passed and not cr.unverified for cr in check_results)
        ):
            draft = VerificationResult(
                passed=True,
                summary=(
                    f"All {len(check_results)} executable check(s) passed across all "
                    f"{len(plan.success_criteria)} linked success criteria (LLM critic skipped)."
                ),
            )
            reconciled = self._reconcile_verdict(plan, draft, check_results)
            self.router._emit_audit(
                {
                    "event": "critic_skipped",
                    "reason": "all_linked_checks_passed",
                    "checks_passed": len(check_results),
                    "criteria_count": len(plan.success_criteria),
                }
            )
            return reconciled, 0

        # Call the LLM critic ONLY for criteria that have no runnable check (or when checks are absent)
        criteria_to_judge = unlinked_criteria if unlinked_criteria else plan.success_criteria
        file_list = collect_workspace_file_list(workspace_root, files_changed)
        criteria_block = "\n".join(f"- {c}" for c in criteria_to_judge)
        compact_checks = [
            {
                "criterion": cr.criterion,
                "command": cr.command,
                "passed": cr.passed,
                "exit_code": cr.exit_code,
                **({"failure_reason": cr.failure_reason} if cr.failure_reason else {}),
                **({"output": cr.output_preview[:300]} if cr.output_preview else {}),
            }
            for cr in check_results
        ]
        checks_block = (
            json.dumps(compact_checks, separators=(",", ":"))
            if compact_checks
            else "(none executed)"
        )
        user_content = (
            f"Criteria Requiring Review:\n{criteria_block}\n\n"
            f"Executed Runnable Checks:\n{checks_block}\n\n"
            f"{file_list}\n\n"
            "Return VerificationResult JSON."
        )
        messages = [
            {"role": "system", "content": _VERIFIER_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        result, resp = self.router.chat_structured("critic", messages, VerificationResult, temperature=0.0)
        self.router._emit_audit(
            {
                "event": "critic_call",
                "model": resp.model,
                "prompt_chars": prompt_chars,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "latency_ms": resp.latency_ms,
                "load_duration_ms": resp.load_duration_ms,
                "unlinked_criteria_count": len(unlinked_criteria),
            }
        )
        reconciled = self._reconcile_verdict(plan, result, check_results)
        return reconciled, resp.total_tokens
