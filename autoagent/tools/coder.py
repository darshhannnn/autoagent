"""Delegate code-writing subtasks to the specialized 'coder' model role."""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

from autoagent.models import strip_thinking
from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool


_CODE_FILE_EXTENSIONS = frozenset(
    {
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".sh",
        ".ps1",
        ".bat",
        ".cmd",
        ".sql",
        ".html",
        ".css",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".rs",
        ".go",
        ".java",
        ".rb",
        ".php",
    }
)


def is_code_file(path_str: str) -> bool:
    """Return True if path_str has a recognized code/config file extension allowed for delegate_to_coder."""
    return Path(path_str.strip()).suffix.lower() in _CODE_FILE_EXTENSIONS


def _collect_workspace_py_context(
    workspace_root: Path,
    exclude_rel_paths: set[str],
    *,
    max_total_chars: int = 6000,
    max_file_chars: int = 2000,
) -> str:
    """Gather existing workspace .py files as compact read-only context for sibling imports."""
    if not workspace_root.exists():
        return ""
    skip_dirs = {"__pycache__", ".venv", "venv", ".git", ".pytest_cache"}
    blocks: list[str] = []
    used = 0
    for fp in sorted(workspace_root.rglob("*.py")):
        if any(part in skip_dirs for part in fp.parts):
            continue
        rel = fp.relative_to(workspace_root).as_posix()
        if rel in exclude_rel_paths:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        snippet = text[:max_file_chars]
        if len(text) > max_file_chars:
            snippet += "\n# ... [truncated]"
        block = f"--- Read-only workspace file: {rel} ---\n{snippet}"
        if used + len(block) > max_total_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def _installed_packages_summary() -> str:
    """Dynamically inspect installed third-party packages in the active Python environment."""
    try:
        names = sorted({(d.metadata.get("Name") or "").lower() for d in importlib.metadata.distributions() if d.metadata.get("Name")})
        return ", ".join(names[:40])
    except Exception:
        return "(standard library)"

_CODER_SYSTEM = """You are the specialized Coder model for autoagent.
Given a coding subtask and optional existing file contents, produce complete, clean, bug-free source files.

Output format (FOLLOW EXACTLY):
For each file to create or update, wrap its FULL content between sentinel lines `=== FILE: <relative_path> ===` and `=== END FILE ===`.
Do NOT wrap files in outer markdown ``` code fences (this ensures Markdown files like README.md containing ``` blocks are never truncated):

=== FILE: example.py ===
# complete file content here
=== END FILE ===

=== FILE: README.md ===
# Example
```bash
python example.py
```
=== END FILE ===

Rules:
- All file paths MUST be relative paths inside the workspace (no '..' or absolute paths).
- Output the complete, runnable file content (never truncate or use placeholders like `...`).
- Match existing workspace module paths (e.g., `from wordstats.word_freq import ...`) and function/class names EXACTLY as shown in the Read-only Workspace Context below.
- Ensure Python code handles UTF-8 encoding safely on Windows (`encoding="utf-8"`).
- Use Python standard library modules or packages installed in the active environment.
"""

_SENTINEL_BLOCK_RE = re.compile(
    r"(?:^|\n)[ \t]*===\s*FILE:\s*([^\n=]+?)\s*===[ \t]*\r?\n(.*?)(?:\r?\n)?[ \t]*===\s*END\s+FILE\s*===",
    re.DOTALL,
)
_OUTER_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\r?\n(.*?)(?:\r?\n)?```\s*$", re.DOTALL)
_LEGACY_FILE_BLOCK_RE = re.compile(
    r"(?:^|\n)\s*(?:###\s*)?(?:\*\*)?FILE:\s*`?([^\n`]+?)`?(?:\*\*)?\s*\n+```[a-zA-Z0-9_+-]*\n(.*?)```",
    re.DOTALL,
)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)


def count_markdown_fence_lines(text: str) -> int:
    """Count lines starting with ``` (markdown code fence delimiters)."""
    return sum(1 for line in text.splitlines() if line.lstrip().startswith("```"))


def parse_coder_files(text: str, default_target: str | None = None) -> list[tuple[str, str]]:
    """Extract (relative_path, content) pairs from sentinel `=== FILE: path ===` blocks (with legacy fence fallback)."""
    cleaned = strip_thinking(text)
    results: list[tuple[str, str]] = []

    # 1. Preferred sentinel format (safe for Markdown files with nested ``` code blocks)
    for raw_path, body in _SENTINEL_BLOCK_RE.findall(cleaned):
        p = raw_path.strip().strip("`'\"")
        if p:
            # If the coder accidentally wrapped a non-Markdown file inside ```lang ... ``` inside sentinels, unwrap it
            if not p.lower().endswith(".md"):
                m_outer = _OUTER_FENCE_RE.match(body)
                if m_outer:
                    body = m_outer.group(1)
            results.append((p, body))

    # 2. Legacy fallback if model ignored sentinel format
    if not results:
        for raw_path, body in _LEGACY_FILE_BLOCK_RE.findall(cleaned):
            p = raw_path.strip().strip("'\"")
            if p:
                results.append((p, body))

    if not results and default_target:
        fence = _ANY_FENCE_RE.search(cleaned)
        if fence:
            results.append((default_target, fence.group(1)))

    return results


@tool
def delegate_to_coder(
    task_description: str,
    target_files: list[str] | None = None,
    apply_changes: bool = True,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Delegate code-writing or code-editing to the specialized coder model (code files ONLY: .py, .js, .ts, .json, etc.).

    Do NOT use this tool for prose, Markdown reports, README.md, notes.md, or plain text files — write non-code files directly with `write_file`.
    Batch ALL related code files into ONE single call by passing every path in `target_files` to minimize model swaps.

    Args:
        task_description: Detailed specification of all code files to write or modify in one batch.
        target_files: List of all relative code file paths in the workspace to create or update together.
        apply_changes: If true (default), write the returned files directly into the workspace.
    """
    assert ctx is not None
    if ctx.router is None:
        return ToolResult(
            tool_name="delegate_to_coder",
            success=False,
            error="No ModelRouter available in ToolContext for delegate_to_coder",
        )

    non_code_targets = [rel for rel in (target_files or []) if not is_code_file(rel)]
    if non_code_targets:
        return ToolResult(
            tool_name="delegate_to_coder",
            success=False,
            error=(
                f"delegate_to_coder only supports code files (e.g. .py, .js, .ts, .json); "
                f"refused non-code file(s): {non_code_targets}. Write non-code files directly using write_file."
            ),
        )

    existing_context_parts: list[str] = []
    target_rel_set: set[str] = set()
    for rel in target_files or []:
        target = ctx.safety.resolve_workspace_path(rel)
        norm_rel = target.relative_to(ctx.workspace_root).as_posix()
        target_rel_set.add(norm_rel)
        if target.exists() and target.is_file():
            text = target.read_text(encoding="utf-8", errors="replace")
            existing_context_parts.append(f"--- Existing target file: {norm_rel} ---\n{text[:8000]}")
        else:
            existing_context_parts.append(f"--- Target file (create this file): {norm_rel} ---")

    sibling_py_context = _collect_workspace_py_context(ctx.workspace_root, target_rel_set)

    user_prompt = (
        f"Coding Subtask:\n{task_description}\n"
        f"\nEnvironment: Python standard library + installed packages: {_installed_packages_summary()}\n"
        "(Only import modules from the Python standard library or the installed packages listed above.)\n"
    )
    if existing_context_parts:
        user_prompt += "\nTarget File Context:\n" + "\n\n".join(existing_context_parts)
    if sibling_py_context:
        user_prompt += (
            "\n\nExisting Workspace Python Files (read-only context — match exact module paths and function names):\n"
            + sibling_py_context
        )

    messages = [
        {"role": "system", "content": _CODER_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    default_target = target_files[0] if target_files and len(target_files) == 1 else None
    parsed_files: list[tuple[str, str]] = []
    last_resp = None

    for attempt in range(2):
        try:
            resp = ctx.router.chat("coder", messages, temperature=0.1)
            last_resp = resp
        except Exception as exc:
            return ToolResult(tool_name="delegate_to_coder", success=False, error=f"Coder model failed: {exc}")

        parsed_files = parse_coder_files(resp.content, default_target=default_target)
        if not parsed_files:
            if attempt == 0:
                messages = messages + [
                    {"role": "assistant", "content": resp.content},
                    {
                        "role": "user",
                        "content": (
                            "No `=== FILE: <path> ===` ... `=== END FILE ===` block was found in your output. "
                            "Respond with each file wrapped between `=== FILE: <relative_path> ===` and `=== END FILE ===`."
                        ),
                    },
                ]
                continue
            return ToolResult(
                tool_name="delegate_to_coder",
                success=False,
                error="Coder model did not return any === FILE: ... === blocks.",
            )

        # Validate Python syntax and balanced markdown fences before writing; retry once on error
        validation_errors: list[str] = []
        for rel_path, content in parsed_files:
            lower_p = rel_path.lower()
            if lower_p.endswith(".py"):
                try:
                    compile(content, rel_path, "exec")
                except SyntaxError as exc:
                    validation_errors.append(f"{rel_path} line {exc.lineno}: {exc.msg}")
            elif lower_p.endswith(".md"):
                fences = count_markdown_fence_lines(content)
                if fences % 2 != 0:
                    validation_errors.append(
                        f"{rel_path}: unbalanced markdown code fence lines (``` count={fences}, expected even)"
                    )

        if validation_errors and attempt == 0:
            messages = messages + [
                {"role": "assistant", "content": resp.content},
                {
                    "role": "user",
                    "content": (
                        "Your generated files have errors:\n"
                        + "\n".join(validation_errors)
                        + "\nPlease return the complete, corrected `=== FILE: <path> ===` ... `=== END FILE ===` block(s)."
                    ),
                },
            ]
            continue
        break

    applied: list[str] = []
    previews: list[str] = []
    rejected_non_code: list[str] = []

    for rel_path, content in parsed_files:
        if not is_code_file(rel_path):
            rejected_non_code.append(rel_path)
            continue
        target = ctx.safety.resolve_workspace_path(rel_path)
        if apply_changes:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            ctx.record_file_changed(target)
            applied.append(str(target.relative_to(ctx.workspace_root)))
            previews.append(f"WRITE {rel_path} ({len(content)} chars)")
        else:
            previews.append(f"PROPOSED WRITE {rel_path}:\n{content[:800]}")

    if not previews and rejected_non_code:
        return ToolResult(
            tool_name="delegate_to_coder",
            success=False,
            error=(
                f"delegate_to_coder only supports code files; refused non-code output file(s): {rejected_non_code}. "
                "Write non-code files directly using write_file."
            ),
        )

    model_name = last_resp.model if last_resp else "coder"
    tokens = last_resp.total_tokens if last_resp else 0
    return ToolResult(
        tool_name="delegate_to_coder",
        success=True,
        output=f"Coder ({model_name}) generated {len(parsed_files)} file(s):\n" + "\n".join(previews),
        files_changed=applied,
        metadata={"model": model_name, "tokens": tokens},
    )
