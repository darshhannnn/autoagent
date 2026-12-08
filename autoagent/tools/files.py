"""File manipulation tools strictly sandboxed to the workspace directory."""

from __future__ import annotations

import difflib
import fnmatch
import re
import shutil
import subprocess
from pathlib import Path

from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool


@tool
def read_file(
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Read a text file inside the workspace, optionally slicing by 1-based line numbers.

    Args:
        path: Relative path inside the workspace.
        start_line: Optional 1-based start line (inclusive).
        end_line: Optional 1-based end line (inclusive).
    """
    assert ctx is not None
    target = ctx.safety.resolve_workspace_path(path)
    if not target.exists():
        return ToolResult(tool_name="read_file", success=False, error=f"File not found: {path}")
    if target.is_dir():
        return ToolResult(tool_name="read_file", success=False, error=f"Path is a directory: {path}")

    content = target.read_text(encoding="utf-8", errors="replace")
    if start_line is not None or end_line is not None:
        lines = content.splitlines()
        s = max(1, start_line or 1) - 1
        e = end_line if end_line is not None else len(lines)
        sliced = lines[s:e]
        numbered = [f"{idx + 1}: {line}" for idx, line in enumerate(sliced, start=s)]
        content = "\n".join(numbered)

    return ToolResult(tool_name="read_file", success=True, output=content)


def _check_python_syntax_warning(path: Path, content: str) -> str:
    """Return a non-blocking syntax warning string ONLY for .py files."""
    if path.suffix.lower() != ".py":
        return ""
    try:
        compile(content, str(path), "exec")
        return ""
    except SyntaxError as exc:
        return f" [WARNING: Python SyntaxError at line {exc.lineno}: {exc.msg}. Fix and rewrite before running.]"


def _format_normalized_path_note(raw_path: str, norm_rel: str) -> str:
    raw_clean = raw_path.strip().replace("\\", "/")
    if raw_clean.startswith("./"):
        raw_clean = raw_clean[2:]
    if raw_clean != norm_rel:
        return f" (normalized from '{raw_path}'; cwd is already workspace/, so use '{norm_rel}' in shell commands)"
    return ""


@tool
def write_file(path: str, content: str, ctx: ToolContext | None = None) -> ToolResult:
    """Create or overwrite a text file inside the workspace. Parent directories are created automatically.

    Args:
        path: Relative path inside the workspace.
        content: Full text content to write to the file.
    """
    assert ctx is not None
    target = ctx.safety.resolve_workspace_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Guard against local LLMs double-escaping newlines as literal '\n' in tool-call JSON.
    # Strictly restricted to content with ZERO real newlines and literal '\n' sequences.
    if "\n" not in content and "\\n" in content:
        candidate = content.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
        if target.suffix.lower() == ".py":
            try:
                compile(content, str(target), "exec")
            except SyntaxError:
                try:
                    compile(candidate, str(target), "exec")
                    content = candidate
                except SyntaxError:
                    if content.count("\\n") >= 2:
                        content = candidate
        elif content.count("\\n") >= 2:
            content = candidate

    target.write_text(content, encoding="utf-8")
    ctx.record_file_changed(target)

    norm_rel = target.relative_to(ctx.workspace_root).as_posix()
    note = _format_normalized_path_note(path, norm_rel)
    msg = f"Wrote {len(content)} characters to {norm_rel}{note}" + _check_python_syntax_warning(target, content)
    return ToolResult(
        tool_name="write_file",
        success=True,
        output=msg,
        files_changed=[str(target.relative_to(ctx.workspace_root))],
    )


def _find_nearby_lines_hint(original: str, old_str: str, context_radius: int = 5) -> str:
    """Return a numbered snippet of the lines in `original` closest to `old_str`."""
    lines = original.splitlines()
    if not lines:
        return "(file is empty)"

    probe_lines = [ln.strip() for ln in old_str.splitlines() if ln.strip()]
    probe = probe_lines[0] if probe_lines else old_str.strip()

    best_idx = 0
    best_ratio = -1.0
    if probe:
        for idx, line in enumerate(lines):
            ratio = difflib.SequenceMatcher(None, probe, line.strip()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx

    start = max(0, best_idx - context_radius)
    end = min(len(lines), best_idx + context_radius + 1)
    snippet = [f"L{i + 1}: {lines[i]}" for i in range(start, end)]
    return "\n".join(snippet)


@tool
def edit_file(
    path: str,
    old_str: str,
    new_str: str,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Replace an exact substring (`old_str`) with `new_str` in an existing workspace file.

    Args:
        path: Relative path inside the workspace.
        old_str: Exact text currently in the file to replace.
        new_str: Replacement text.
    """
    assert ctx is not None
    file_path = ctx.safety.resolve_workspace_path(path)
    if not file_path.exists():
        return ToolResult(tool_name="edit_file", success=False, error=f"File not found: {path}")
    if file_path.is_dir():
        return ToolResult(tool_name="edit_file", success=False, error=f"Path is a directory: {path}")
    if not old_str:
        return ToolResult(
            tool_name="edit_file",
            success=False,
            error="'old_str' must be a non-empty string matching existing text in the file",
        )

    original = file_path.read_text(encoding="utf-8", errors="replace")
    if old_str not in original:
        nearby = _find_nearby_lines_hint(original, old_str)
        return ToolResult(
            tool_name="edit_file",
            success=False,
            error=(
                f"old_str not found in {path}.\n"
                f"Nearby lines in {path}:\n{nearby}\n"
                "Copy the exact lines for old_str, or use write_file to rewrite the file."
            ),
        )

    updated = original.replace(old_str, new_str, 1)
    file_path.write_text(updated, encoding="utf-8")
    ctx.record_file_changed(file_path)

    norm_rel = file_path.relative_to(ctx.workspace_root).as_posix()
    note = _format_normalized_path_note(path, norm_rel)
    msg = f"Successfully edited {norm_rel}{note}" + _check_python_syntax_warning(file_path, updated)
    return ToolResult(
        tool_name="edit_file",
        success=True,
        output=msg,
        files_changed=[str(file_path.relative_to(ctx.workspace_root))],
    )


@tool
def list_dir(path: str = ".", recursive: bool = False, ctx: ToolContext | None = None) -> ToolResult:
    """List files and directories inside the workspace.

    Args:
        path: Relative directory path inside the workspace (default ".").
        recursive: Whether to list recursively.
    """
    assert ctx is not None
    target = ctx.safety.resolve_workspace_path(path)
    if not target.exists():
        return ToolResult(tool_name="list_dir", success=False, error=f"Directory not found: {path}")
    if not target.is_dir():
        return ToolResult(tool_name="list_dir", success=False, error=f"Not a directory: {path}")

    entries: list[str] = []
    iterator = sorted(target.rglob("*")) if recursive else sorted(target.iterdir())
    for item in iterator:
        rel = item.relative_to(ctx.workspace_root)
        suffix = "/" if item.is_dir() else f" ({item.stat().st_size} bytes)"
        entries.append(f"{rel}{suffix}")

    output = "\n".join(entries) if entries else "(empty directory)"
    return ToolResult(tool_name="list_dir", success=True, output=output)


@tool
def search_files(
    pattern: str,
    path: str = ".",
    glob: str = "*",
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Search files in the workspace using ripgrep (if installed) or a Python regex fallback.

    Args:
        pattern: Regular expression pattern to search for.
        path: Relative directory or file path inside the workspace.
        glob: Filename glob filter (default "*").
    """
    assert ctx is not None
    target = ctx.safety.resolve_workspace_path(path)
    if not target.exists():
        return ToolResult(tool_name="search_files", success=False, error=f"Path not found: {path}")

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color", "never"]
        if glob and glob != "*":
            cmd.extend(["--glob", glob])
        cmd.extend([pattern, str(target)])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if proc.returncode in (0, 1):
                out = proc.stdout.strip()
                return ToolResult(
                    tool_name="search_files",
                    success=True,
                    output=out if out else "No matches found.",
                    metadata={"engine": "ripgrep"},
                )
        except Exception:
            pass  # Fall back to Python search

    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return ToolResult(tool_name="search_files", success=False, error=f"Invalid regex pattern: {exc}")

    matches: list[str] = []
    files_to_scan = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    for fp in files_to_scan:
        if glob and glob != "*" and not fnmatch.fnmatch(fp.name, glob):
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = fp.relative_to(ctx.workspace_root)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel}:{line_no}:{line}")
                if len(matches) >= 200:
                    matches.append("... (truncated at 200 matches)")
                    return ToolResult(
                        tool_name="search_files",
                        success=True,
                        output="\n".join(matches),
                        metadata={"engine": "python"},
                    )

    return ToolResult(
        tool_name="search_files",
        success=True,
        output="\n".join(matches) if matches else "No matches found.",
        metadata={"engine": "python"},
    )
