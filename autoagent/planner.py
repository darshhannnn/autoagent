"""Structured task planning and replanning using Pydantic-validated JSON plans."""

from __future__ import annotations

import json
import re
from typing import Any

from autoagent.models import ModelRouter
from autoagent.schemas import Plan

_PLANNER_SYSTEM_BASE = """You are the Planner for autoagent on Windows 11 (cmd/PowerShell).
Output a concise JSON plan (2 to 6 steps) with explicit `success_criteria` and executable `runnable_checks`.

Rules:
- IMMUTABLE GOAL RULE: Always preserve the user's original task goal verbatim. NEVER substitute, dilute, or invent a fallback goal (e.g., if a required URL is unreachable or a required resource does not exist, NEVER pivot to a generic web search or a different topic).
- Platform is Windows (cmd/PowerShell). NEVER use Unix-only commands (`test -f`, `[ -f`, `grep`, `awk`, `sed`, `bash`, `sh`, `cat`).
- Working directory (cwd) is ALREADY `workspace/`. NEVER prefix file paths or commands with `workspace/` (use `wordstats/cli.py`, `pytest`, `python -m wordstats sample.txt`).
- FILE & FOLDER OPERATIONS: For creating directories, moving, copying, or listing files, plan steps using the native file tools (`make_dir`, `move_files`, `move_file`, `copy_file`, `list_dir`) rather than shell `mkdir`/`move`/`copy`/`ls`. Prefer batch `move_files` whenever organizing more than 3 files.
- For Python CLI projects, include `__init__.py` and `__main__.py` inside the package so `python -m <pkg> <args>` works from cwd.
- RESEARCH TASKS: For web research reports (`report.md`), keep the plan to 2 steps: (1) use `web_search` and `fetch_url` to gather the required distinct sources (each `fetch_url` automatically saves a per-source note to `notes.md`), and (2) `read_file("notes.md")` and write `report.md` directly via `write_file` from `notes.md` only.
{coder_rule}- MANDATORY END-TO-END STEP: Always include a step that creates a real sample input file (if applicable) and runs the real CLI / script entry point on it, plus runs `pytest` when tests exist.
- MANDATORY RUNNABLE CHECKS: Populate `runnable_checks` with concrete Windows commands (`pytest`, `python -m <pkg> <args>`, `python <script>.py`, `type <path>\\README.md` — NEVER `python -c` or `test -f`):
  - EVERY item in `success_criteria` MUST be linked to at least one entry in `runnable_checks` by copying that criterion's exact text into `runnable_checks[i].criterion`. Do not add redundant prose criteria that have no runnable check.
  - `expected_output_contains` MUST ONLY copy exact expected strings from the user's prompt OR use structural tokens (`"passed"`, `"5 passed"`, `"README"`, `"usage"`). NEVER invent expected output strings that are not in the user's prompt!
  - NEVER hard-code filenames in `runnable_checks` that are not explicitly fixed in the prompt or in `plan.steps`. For tests, prefer `pytest` run from the project/workspace root unless the exact test path is fixed in `plan.steps`.
  - If the prompt mentions a CLI / entry point: include a check running it on real sample input (e.g., `python -m wordstats sample.txt`) with expected output strings copied verbatim from the prompt (or structural tokens if none were specified).
  - If the prompt mentions pytest / tests with at least N cases: include a `pytest` check with `expected_output_contains` including `"<N> passed"` (e.g., `["5 passed"]`).
  - If the prompt mentions a README: include a structural Windows check `type README.md` (or `type <pkg>\\README.md`) with `expected_output_contains: ["#"]` or `[]` (checks file exists and is non-empty — NEVER require the literal filename `"README.md"` or `"README"` inside the README's text!).
- Only reference tools from the available tools list.
"""


def build_planner_system_prompt(has_coder: bool) -> str:
    if has_coder:
        coder_rule = (
            "- BATCH CODE WRITING: Combine ALL initial code files (package modules, `__init__.py`, `__main__.py`, pytest tests — code extensions `.py`/`.js`/`.ts`/`.json` ONLY) "
            'into ONE single code-writing step with `tools_hint: ["delegate_to_coder"]` listing all code files. '
            'NEVER use `delegate_to_coder` for prose, research reports (`report.md`), `README.md`, `notes.md`, or `.txt` files — write non-code files directly with `write_file`.\n'
        )
    else:
        coder_rule = '- For code-writing steps, set `tools_hint` to `["write_file"]` (creates parent directories automatically).\n'
    return _PLANNER_SYSTEM_BASE.format(coder_rule=coder_rule)


_PLANNER_SYSTEM = build_planner_system_prompt(has_coder=True)

_UNIX_ONLY_CMD_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*)(?:test\s+-[a-z]|\[+\s+-[a-z]|bash\b|sh\s+-c|grep\b|awk\b|sed\b|cat\b|touch\b|chmod\b)"
)
_ALLOWED_CHECK_FIRST_TOKENS = frozenset(
    {
        "python",
        "python3",
        "pytest",
        "dir",
        "type",
        "findstr",
        "echo",
        "git",
        "where",
        "tree",
        "sort",
        "rg",
        "uv",
        "node",
        "npm",
    }
)
_PYTHON_INLINE_CHECK_RE = re.compile(r"(?i)\bpython3?(?:\.exe)?\s+(?:[^\s]+\s+)*-c(?:\s|$|['\"])")
_WORKSPACE_PREFIX_RE = re.compile(r"(?i)(?:^|\s|['\"])workspace[/\\]")
_CLI_TASK_RE = re.compile(r"(?i)\b(cli|entry\s*point|command[- ]line)\b")
_README_TASK_RE = re.compile(r"(?i)\breadme(?:\.md)?\b")
_MIN_TESTS_TASK_RE = re.compile(r"(?i)(?:pytest|tests?).*?at\s+least\s+(\d+)|at\s+least\s+(\d+)\s+(?:test|case)")
_PYTEST_FILE_ARG_RE = re.compile(r"(?i)\bpytest\b[^\n]*?\b([a-zA-Z0-9_./\\-]+\.py)\b")
_README_FILE_CHECK_RE = re.compile(r"(?i)^(?:type|dir)\s+.*(?:readme|report|notes|summary)(?:\.md)?\b")
_FILENAME_AS_CONTENT_RE = re.compile(r"(?i)^(?:readme(?:\.md)?|[a-z0-9_.-]+\.(?:md|txt|py|json|yaml))$")
_STRUCTURAL_EXPECTED_RE = re.compile(
    r"(?i)^(\d+\s+passed|passed|collected|ok|usage:|#|wordstats)$"
)
_CRITERION_WORD_RE = re.compile(r"[a-z0-9_]{3,}")


def criterion_matches(criterion: str, check_criterion: str, *, check_command: str = "") -> bool:
    """Return True if a success criterion links to a runnable check's criterion (or command)."""
    c1 = criterion.strip().lower()
    c2 = check_criterion.strip().lower()
    if not c1:
        return False
    if c2:
        if c1 == c2 or c1 in c2 or c2 in c1:
            return True
        t1 = set(_CRITERION_WORD_RE.findall(c1))
        t2 = set(_CRITERION_WORD_RE.findall(c2))
        if t1 and t2:
            overlap = len(t1 & t2)
            if overlap >= max(2, min(len(t1), len(t2)) // 2):
                return True
    if check_command:
        cmd_l = check_command.strip().lower()
        if is_structural_file_check(check_command) and ("readme" in c1 or "report.md" in c1 or "report" in c1):
            return True
        if cmd_l.startswith("report-check:"):
            if "headings" in cmd_l and ("heading" in c1 or "section" in c1 or "## " in c1):
                return True
            if "word-count" in cmd_l and ("word" in c1 or "length" in c1 or "400" in c1 or "900" in c1):
                return True
            if "sources" in cmd_l and ("source" in c1 or "url" in c1 or "citation" in c1 or "5 " in c1):
                return True
            if "provenance" in cmd_l and ("source" in c1 or "url" in c1 or "fetch" in c1 or "citation" in c1):
                return True
            if "verbatim" in cmd_l and ("paraphras" in c1 or "copi" in c1 or "verbatim" in c1 or "own words" in c1):
                return True
            if "claim-grounding" in cmd_l and ("claim" in c1 or "ground" in c1 or "factual" in c1 or "hallucinat" in c1):
                return True
            if "source-diversity" in cmd_l and ("source" in c1 or "distinct" in c1 or "divers" in c1):
                return True
            if "exists" in cmd_l and ("report.md" in c1 or "report" in c1 or "exist" in c1):
                return True
        if "pytest" in cmd_l and ("pytest" in c1 or "test" in c1):
            return True
        if ("python -m" in cmd_l or cmd_l.startswith("python ")) and "pytest" not in cmd_l:
            if "cli" in c1 or "python -m" in c1 or "prints" in c1 or "sample" in c1:
                return True
    return False


def is_structural_file_check(command: str) -> bool:
    """Return True if a check is a structural README/file-existence check (e.g. `type README.md`)."""
    return bool(_README_FILE_CHECK_RE.match(command.strip()))


def is_expected_value_grounded(expected_sub: str, task_prompt: str) -> bool:
    """Return True if an expected_output_contains value is structural or explicitly present in task_prompt."""
    val = expected_sub.strip()
    if not val:
        return False
    if _STRUCTURAL_EXPECTED_RE.match(val):
        return True
    if not task_prompt:
        return True
    prompt_lower = task_prompt.lower()
    if val.lower() in prompt_lower:
        return True
    # Also accept if all significant words (len>=3) in val appear in task_prompt
    words = [w for w in re.findall(r"[a-z0-9_]+", val.lower()) if len(w) >= 3]
    if words and all(w in prompt_lower for w in words):
        # Guard against invented numbers (e.g. "hello: 2" when prompt says "hello: 3" or no "2")
        nums = re.findall(r"\b\d+\b", val)
        if all(re.search(rf"\b{re.escape(n)}\b", prompt_lower) for n in nums):
            return True
    return False


def validate_runnable_checks(plan: Plan, task_prompt: str = "", *, safety: Any | None = None) -> list[str]:
    """Validate planned runnable_checks for Windows compatibility, SafetyPolicy compliance, grounded expectations, and fixed filenames."""
    issues: list[str] = []
    has_deliverable_run_check = False
    has_readme_check = False
    has_pytest_check = False
    has_pytest_count_assert = False

    min_tests_match = _MIN_TESTS_TASK_RE.search(task_prompt)
    min_tests_required = int(min_tests_match.group(1) or min_tests_match.group(2)) if min_tests_match else None
    fixed_text = (task_prompt + "\n" + "\n".join(s.description + " " + s.expected_output for s in plan.steps)).lower()

    for idx, chk in enumerate(plan.runnable_checks, start=1):
        cmd = chk.command.strip()
        if not cmd:
            issues.append(f"Check #{idx} has an empty command.")
            continue
        if _UNIX_ONLY_CMD_RE.search(cmd):
            issues.append(
                f"Check #{idx} uses a Unix-only command (`{cmd}`), which fails on Windows. "
                "Use Windows-compatible commands like `python ...`, `pytest ...`, or `type ...`."
            )
            continue
        if safety is not None:
            safety_res = safety.check_shell_command(cmd)
            if safety_res.decision != "allow":
                issues.append(
                    f"Check #{idx} (`{cmd}`) is rejected by SafetyPolicy (decision={safety_res.decision}: {safety_res.reason}). "
                    "Every runnable_check must be a safe, allowlisted Windows command that runs without approval "
                    "(never `python -c`, `pip`, `move`, `rm`, or outside-workspace paths)."
                )
                continue
        first_tok = cmd.split()[0].strip("\"'").lower()
        if first_tok.endswith(".exe"):
            first_tok = first_tok[:-4]
        if first_tok not in _ALLOWED_CHECK_FIRST_TOKENS:
            issues.append(
                f"Check #{idx} (`{cmd}`) starts with '{first_tok}', which is not a valid Windows shell command "
                "(never put agent tool names like `list_dir`, `read_file`, or `fetch_url` in runnable_checks). "
                "Use real shell commands such as `python`, `pytest`, `type`, `dir`, or `findstr`."
            )
            continue
        if _PYTHON_INLINE_CHECK_RE.search(cmd):
            issues.append(
                f"Check #{idx} uses blocked inline `python -c` (`{cmd}`). Run a script file or `python -m <pkg>` instead."
            )
        if _WORKSPACE_PREFIX_RE.search(cmd):
            issues.append(
                f"Check #{idx} prefixes a path with `workspace/` (`{cmd}`). cwd is already workspace/; omit `workspace/`."
            )
        # Disallow hard-coding a pytest .py filename unless explicitly fixed in prompt or plan steps
        if m_py := _PYTEST_FILE_ARG_RE.search(cmd):
            test_file = m_py.group(1).replace("\\", "/").lower()
            basename = test_file.rsplit("/", 1)[-1]
            if test_file not in fixed_text and basename not in fixed_text:
                issues.append(
                    f"Check #{idx} hard-codes unfixed test file `{m_py.group(1)}`. "
                    "Run `pytest` from the project directory or fix the exact filename in a plan step."
                )

        non_empty_expected = [s.strip() for s in chk.expected_output_contains if s.strip()]
        structural_file = is_structural_file_check(cmd)

        if structural_file:
            # Structural README/report file checks: NEVER require filename as content, AND still validate grounded values!
            bad_filename_expect = [s for s in non_empty_expected if _FILENAME_AS_CONTENT_RE.match(s)]
            if bad_filename_expect:
                issues.append(
                    f"Check #{idx} (`{cmd}`) requires filename {bad_filename_expect!r} as file content. "
                    "README/file checks must be structural only (use `[]` or `['#']` for a heading)."
                )
            elif non_empty_expected and task_prompt:
                invented = [s for s in non_empty_expected if not is_expected_value_grounded(s, task_prompt)]
                if invented:
                    issues.append(
                        f"Check #{idx} (`{cmd}`) contains invented expected_output_contains {invented!r} not in the user prompt. "
                        "Only copy expected values from the user prompt or use structural assertions (`[]` or `['#']`)."
                    )
            if "readme" in cmd.lower():
                has_readme_check = True
        else:
            if not non_empty_expected:
                issues.append(
                    f"Check #{idx} (`{cmd}`) has empty `expected_output_contains`. "
                    "Provide expected output substrings copied from the prompt or structural tokens (e.g. '5 passed')."
                )
            else:
                invented = [s for s in non_empty_expected if not is_expected_value_grounded(s, task_prompt)]
                if invented and task_prompt:
                    issues.append(
                        f"Check #{idx} (`{cmd}`) contains invented expected_output_contains {invented!r} not in the user prompt. "
                        "Only copy expected values from the user prompt or use structural assertions."
                    )

        lower_cmd = cmd.lower()
        if ("python " in lower_cmd or lower_cmd.startswith("python")) and "pytest" not in lower_cmd:
            has_deliverable_run_check = True
        if "readme" in lower_cmd and not structural_file and non_empty_expected:
            has_readme_check = True
        if "pytest" in lower_cmd and non_empty_expected:
            has_pytest_check = True
            if min_tests_required is not None:
                for sub in non_empty_expected:
                    m = re.search(r"(\d+)\s+passed", sub.lower())
                    if m and int(m.group(1)) >= min_tests_required:
                        has_pytest_count_assert = True

    if _CLI_TASK_RE.search(task_prompt) and not has_deliverable_run_check:
        issues.append(
            "Task requires a CLI / entry point, but `runnable_checks` has no end-to-end command running the CLI "
            "(e.g., `python -m <package> sample.txt`) with expected_output_contains."
        )
    if _README_TASK_RE.search(task_prompt) and not has_readme_check:
        issues.append(
            "Task requires a README, but `runnable_checks` has no structural Windows check confirming README exists and is non-empty "
            "(e.g., `type README.md` with `expected_output_contains: ['#']` or `[]`)."
        )
    if min_tests_required is not None:
        if not has_pytest_check:
            issues.append(
                f"Task requires at least {min_tests_required} tests, but `runnable_checks` has no `pytest` check."
            )
        elif not has_pytest_count_assert:
            issues.append(
                f"Task requires at least {min_tests_required} tests; include `\"{min_tests_required} passed\"` "
                "in the `pytest` check's `expected_output_contains`."
            )

    # Enforce linking: when runnable_checks are present, every success_criterion must link to >= 1 check
    # (for Markdown report tasks, automatic report-check:* checks also satisfy structural/provenance criteria)
    is_report_task = bool(re.search(r"(?i)\b[a-zA-Z0-9_/-]*report\.md\b", task_prompt or ""))
    auto_report_cmds = (
        [
            "report-check:exists:report.md",
            "report-check:headings:report.md",
            "report-check:word-count:report.md",
            "report-check:sources-count:report.md",
            "report-check:citation-provenance:report.md",
            "report-check:no-verbatim-copy:report.md",
            "report-check:claim-grounding:report.md",
            "report-check:source-diversity:report.md",
        ]
        if is_report_task
        else []
    )
    if plan.runnable_checks:
        for crit in plan.success_criteria:
            linked_planned = any(criterion_matches(crit, chk.criterion) for chk in plan.runnable_checks)
            linked_auto = any(criterion_matches(crit, "", check_command=rcmd) for rcmd in auto_report_cmds)
            if not linked_planned and not linked_auto:
                issues.append(
                    f"Success criterion {crit!r} is not linked to any runnable_check. "
                    "Add a runnable_check whose `criterion` matches it (or consolidate redundant criteria)."
                )
    return issues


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


_CODE_STEP_RE = re.compile(r"(?i)\b(create|write|implement|fix|update|build)\b.*\b(\.py|module|cli|entry\s*point|package|pytest\s+test|test\s+suite|script)\b")
_NON_CODE_ONLY_RE = re.compile(r"(?i)^\s*(run|execute|verify)\b|\b(readme\.md|sample\.txt)\b")


_REPORT_DUP_CHECK_RE = re.compile(r"(?i)^(?:type|dir|findstr)\s+.*(?:report|notes)\.md\b")


def drop_duplicate_report_checks(plan: Plan, task_prompt: str) -> Plan:
    """For report.md tasks, drop planner shell checks on report.md or notes.md (covered by deterministic report-check:*)."""
    if not re.search(r"(?i)\b[a-zA-Z0-9_/-]*report\.md\b", task_prompt or ""):
        return plan
    plan.runnable_checks = [chk for chk in plan.runnable_checks if not _REPORT_DUP_CHECK_RE.match(chk.command.strip())]
    return plan


def apply_coder_tool_hints(plan: Plan, available_tools: list[str]) -> Plan:
    """Ensure code-writing steps hint `delegate_to_coder` when available, or strip it when disabled."""
    if "delegate_to_coder" not in available_tools:
        for step in plan.steps:
            step.tools_hint = [t for t in step.tools_hint if t != "delegate_to_coder"]
        return plan
    for step in plan.steps:
        desc = step.description.strip()
        if _CODE_STEP_RE.search(desc) and not _NON_CODE_ONLY_RE.search(desc):
            step.tools_hint = ["delegate_to_coder"]
    return plan


def drop_unsafe_runnable_checks(plan: Plan, safety: Any | None) -> tuple[Plan, list[str]]:
    """Deterministically drop any runnable_check that still fails SafetyPolicy (decision != 'allow') after retry."""
    if safety is None or not plan.runnable_checks:
        return plan, []
    kept = []
    dropped: list[str] = []
    for chk in plan.runnable_checks:
        cmd = chk.command.strip()
        res = safety.check_shell_command(cmd)
        if res.decision == "allow":
            kept.append(chk)
        else:
            dropped.append(f"{cmd} ({res.decision}: {res.reason})")
    plan.runnable_checks = kept
    return plan, dropped


class Planner:
    """Generates and revises structured Plans via the 'planner' model role."""

    def __init__(self, router: ModelRouter, tool_names: list[str] | None = None, safety: Any | None = None):
        self.router = router
        self.tool_names = tool_names or []
        self.safety = safety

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

    def _plan_with_check_validation(
        self,
        messages: list[dict[str, Any]],
        task_prompt: str,
        *,
        mode: str,
        temperature: float,
    ) -> tuple[Plan, int]:
        plan, resp = self.router.chat_structured("planner", messages, Plan, temperature=temperature)
        total_tokens = resp.total_tokens
        self._log_planner_latency(mode, resp.model, resp.latency_ms, resp.total_tokens, plan)

        issues = validate_runnable_checks(plan, task_prompt, safety=self.safety)
        if issues:
            self.router._emit_audit(
                {
                    "event": "planner_checks_rejected",
                    "mode": mode,
                    "issues": issues,
                }
            )
            retry_messages = messages + [
                {"role": "assistant", "content": plan.model_dump_json()},
                {
                    "role": "user",
                    "content": (
                        "Your plan's `runnable_checks` failed validation:\n- "
                        + "\n- ".join(issues)
                        + "\n\nReturn a corrected JSON Plan fixing all issues above."
                    ),
                },
            ]
            plan, resp2 = self.router.chat_structured("planner", retry_messages, Plan, temperature=temperature)
            total_tokens += resp2.total_tokens
            self._log_planner_latency(f"{mode}_retry", resp2.model, resp2.latency_ms, resp2.total_tokens, plan)
        plan, dropped_unsafe = drop_unsafe_runnable_checks(plan, self.safety)
        if dropped_unsafe:
            self.router._emit_audit(
                {
                    "event": "planner_unsafe_checks_dropped",
                    "mode": mode,
                    "dropped": dropped_unsafe,
                }
            )
        plan = apply_coder_tool_hints(plan, self.tool_names)
        plan = drop_duplicate_report_checks(plan, task_prompt)
        return plan, total_tokens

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

        has_coder = (not self.tool_names) or ("delegate_to_coder" in self.tool_names)
        messages = [
            {"role": "system", "content": build_planner_system_prompt(has_coder=has_coder)},
            {"role": "user", "content": "\n".join(parts)},
        ]
        return self._plan_with_check_validation(messages, task_prompt, mode="create_plan", temperature=0.1)

    def replan(
        self,
        task_prompt: str,
        previous_plan: Plan,
        step_results: list[dict[str, Any]],
        failure_reason: str,
        *,
        memories: list[str] | None = None,
        workspace_listing: str = "",
        original_goal: str | None = None,
    ) -> tuple[Plan, int]:
        locked_goal = (original_goal or previous_plan.goal or task_prompt).strip()
        tools_str = ", ".join(self.tool_names) if self.tool_names else "standard file, shell, python, and web tools"
        compact_results = compact_step_results(step_results)
        prev_steps_compact = [{"id": s.id, "description": s.description[:120]} for s in previous_plan.steps]
        parts = [
            f"Original Task (IMMUTABLE):\n{task_prompt}",
            f"\nImmutable Goal (MUST NOT BE CHANGED OR SUBSTITUTED):\n{locked_goal}",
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
            "\nProduce a REVISED plan that avoids repeating the failure/loop and finishes the ORIGINAL task cleanly. "
            "Do NOT rewrite or substitute the goal with a different topic or fallback task if a required URL or resource is unreachable. "
            "Do not redo steps whose outputs already exist and are valid unless they need fixing."
        )

        has_coder = (not self.tool_names) or ("delegate_to_coder" in self.tool_names)
        messages = [
            {"role": "system", "content": build_planner_system_prompt(has_coder=has_coder)},
            {"role": "user", "content": "\n".join(parts)},
        ]
        revised, total_tokens = self._plan_with_check_validation(messages, task_prompt, mode="replan", temperature=0.2)
        if revised.goal.strip() != locked_goal:
            self.router._emit_audit(
                {
                    "event": "planner_goal_drift_clamped",
                    "attempted_goal": revised.goal[:240],
                    "locked_goal": locked_goal[:240],
                }
            )
            revised.goal = locked_goal
        return revised, total_tokens
