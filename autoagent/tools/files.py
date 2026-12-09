"""File manipulation tools strictly sandboxed to the workspace directory."""

from __future__ import annotations

import ast
import difflib
import fnmatch
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from autoagent.safety import build_scrubbed_env, workspace_venv_python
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


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__":
        return True
    return False


def _has_top_level_side_effects(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
            continue
        if _is_main_guard(stmt):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue  # Module docstring
        # Simple constant/container assignments are safe; top-level calls may have side effects
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                return True
    return False


def _dotted_module_name(workspace_root: Path, file_path: Path) -> str:
    rel = file_path.resolve().relative_to(workspace_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _check_python_syntax_and_imports(workspace_root: Path, path: Path, content: str) -> str:
    """Run AST syntax + circular-import check and sandboxed import verification ONLY for .py files."""
    if path.suffix.lower() != ".py":
        return ""
    try:
        tree = ast.parse(content, filename=str(path))
    except SyntaxError as exc:
        return f" [WARNING: Python SyntaxError at line {exc.lineno}: {exc.msg}. Fix and rewrite before running.]"

    dotted = _dotted_module_name(workspace_root, path)
    # 1. AST circular self-import check
    if dotted:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == dotted:
                        return (
                            f" [WARNING: Circular self-import detected: '{dotted}' imports itself. "
                            "Remove the self-import immediately.]"
                        )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == dotted:
                return (
                    f" [WARNING: Circular self-import detected: '{dotted}' imports from itself "
                    f"(`from {node.module} import ...`). Remove the self-import immediately.]"
                )

    # 2. Sandboxed subprocess import check (scrubbed env + cwd=workspace_root + PYTHONPATH=workspace_root)
    env = build_scrubbed_env(Path(sys.executable).resolve().parent, workspace_root=workspace_root)
    ws_venv_py = workspace_venv_python(workspace_root)
    py_exe = str(ws_venv_py) if ws_venv_py.exists() else sys.executable
    has_side_effects = _has_top_level_side_effects(tree)

    if dotted and not has_side_effects and path.stem != "__main__":
        check_cmd = [py_exe, "-c", "import importlib, sys; importlib.import_module(sys.argv[1])", dotted]
    else:
        # Execute only top-level import statements so side-effectful scripts aren't run on write
        import_lines: list[str] = []
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                import_lines.append(ast.unparse(stmt))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level > 0 and "." in dotted:
                    pkg = dotted.rsplit(".", 1)[0]
                    mod = f"{pkg}.{stmt.module}" if stmt.module else pkg
                    names = ", ".join(a.name for a in stmt.names)
                    import_lines.append(f"from {mod} import {names}")
                elif stmt.level == 0:
                    import_lines.append(ast.unparse(stmt))
        if not import_lines:
            return ""
        check_cmd = [py_exe, "-c", "\n".join(import_lines)]

    try:
        proc = subprocess.run(
            check_cmd,
            cwd=str(workspace_root.resolve()),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
        )
    except Exception:
        return ""

    if proc.returncode != 0:
        err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout or "").splitlines() if ln.strip()]
        summary = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
        return f" [WARNING: Python import check failed for '{dotted or path.name}': {summary}. Fix imports before proceeding.]"
    return ""


def _format_normalized_path_note(raw_path: str, norm_rel: str) -> str:
    raw_clean = raw_path.strip().replace("\\", "/")
    if raw_clean.startswith("./"):
        raw_clean = raw_clean[2:]
    if raw_clean != norm_rel:
        return f" (normalized from '{raw_path}'; cwd is already workspace/, so use '{norm_rel}' in shell commands)"
    return ""


def _load_fetched_sources_from_audit(audit_log_path: Path | None) -> list[tuple[str, str]]:
    """Return ordered, deduplicated (url, one_line_description) pairs for URLs actually fetched via fetch_url."""
    if audit_log_path is None or not audit_log_path.exists():
        return []
    sources: list[tuple[str, str]] = []
    seen_norm: set[str] = set()
    for line in audit_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event") != "tool_call" or ev.get("tool") != "fetch_url" or not ev.get("success"):
            continue
        url = str(
            ev.get("final_url")
            or ev.get("requested_url")
            or ((ev.get("arguments") or {}).get("url") if isinstance(ev.get("arguments"), dict) else "")
            or ""
        ).strip()
        if not url:
            continue
        norm = url.split("#", 1)[0].rstrip("/").lower()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        desc = str(ev.get("source_summary") or "").strip()
        if not desc:
            preview = str(ev.get("output_preview") or "").splitlines()
            desc = next((ln.strip().lstrip("-# ") for ln in preview if len(ln.strip()) >= 20), "Fetched web source.")
        desc = re.sub(r"\s+", " ", desc).strip()[:140]
        sources.append((url, desc))
    return sources


def inject_framework_sources(content: str, audit_log_path: Path | None) -> tuple[str, int]:
    """Strip any model-authored '## Sources' section and append framework-generated '## Sources' from fetched URLs."""
    fetched = _load_fetched_sources_from_audit(audit_log_path)
    if not fetched:
        return content, 0

    # Remove any model-written ## Sources section (preserving any unrelated sections before/after)
    m = re.search(r"(?im)^##\s+sources\s*$", content)
    if m:
        before = content[: m.start()].rstrip()
        after_start = m.end()
        next_h = re.search(r"(?m)^##\s+", content[after_start:])
        after = content[after_start + next_h.start() :].strip() if next_h else ""
        body = f"{before}\n\n{after}".strip() if after else before
    else:
        body = content.rstrip()

    lines = ["## Sources", ""]
    for idx, (url, desc) in enumerate(fetched, start=1):
        lines.append(f"- [S{idx}] {url} — {desc}")
    sources_block = "\n".join(lines) + "\n"
    return (body + "\n\n" + sources_block) if body else sources_block, len(fetched)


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

    sources_note = ""
    if target.name.lower() == "report.md" and ctx.audit_logger is not None:
        content, n_fetched = inject_framework_sources(content, ctx.audit_logger.log_path)
        if n_fetched > 0:
            sources_note = (
                f" [Framework auto-generated '## Sources' from {n_fetched} actually fetched URL(s); "
                "do not type URLs manually.]"
            )

    target.write_text(content, encoding="utf-8")
    ctx.record_file_changed(target)

    norm_rel = target.relative_to(ctx.workspace_root).as_posix()
    note = _format_normalized_path_note(path, norm_rel)
    msg = (
        f"Wrote {len(content)} characters to {norm_rel}{note}{sources_note}"
        + _check_python_syntax_and_imports(ctx.workspace_root, target, content)
    )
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
    sources_note = ""
    if file_path.name.lower() == "report.md" and ctx.audit_logger is not None:
        updated, n_fetched = inject_framework_sources(updated, ctx.audit_logger.log_path)
        if n_fetched > 0:
            sources_note = f" [Framework refreshed '## Sources' from {n_fetched} actually fetched URL(s).]"
    file_path.write_text(updated, encoding="utf-8")
    ctx.record_file_changed(file_path)

    norm_rel = file_path.relative_to(ctx.workspace_root).as_posix()
    note = _format_normalized_path_note(path, norm_rel)
    msg = (
        f"Successfully edited {norm_rel}{note}{sources_note}"
        + _check_python_syntax_and_imports(ctx.workspace_root, file_path, updated)
    )
    return ToolResult(
        tool_name="edit_file",
        success=True,
        output=msg,
        files_changed=[str(file_path.relative_to(ctx.workspace_root))],
    )


@tool
def make_dir(path: str, ctx: ToolContext | None = None) -> ToolResult:
    """Create a directory (and any missing parent directories) inside the workspace.

    Args:
        path: Relative directory path inside the workspace.
    """
    assert ctx is not None
    target = ctx.safety.resolve_workspace_path(path)
    if target.exists() and not target.is_dir():
        return ToolResult(tool_name="make_dir", success=False, error=f"Path exists and is a file: {path}")
    target.mkdir(parents=True, exist_ok=True)
    norm_rel = target.relative_to(ctx.workspace_root).as_posix()
    return ToolResult(tool_name="make_dir", success=True, output=f"Directory ready: {norm_rel}")


@tool
def move_file(
    src: str,
    dst: str,
    overwrite: bool = False,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Move or rename a file or directory strictly inside the workspace (creates parent directories automatically).

    Args:
        src: Relative source path inside the workspace.
        dst: Relative destination file path or destination directory inside the workspace.
        overwrite: If False (default), refuse to overwrite an existing file at the destination.
    """
    assert ctx is not None
    src_path = ctx.safety.resolve_workspace_path(src)
    if not src_path.exists():
        return ToolResult(tool_name="move_file", success=False, error=f"Source not found: {src}")

    dst_raw = dst.strip()
    dst_path = ctx.safety.resolve_workspace_path(dst_raw)
    if dst_path.is_dir() or dst_raw.endswith("/") or dst_raw.endswith("\\"):
        dst_path.mkdir(parents=True, exist_ok=True)
        final_dst = ctx.safety.resolve_workspace_path(str((dst_path / src_path.name).relative_to(ctx.workspace_root)))
    else:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        final_dst = dst_path

    if src_path.resolve() == final_dst.resolve():
        norm_rel = final_dst.relative_to(ctx.workspace_root).as_posix()
        return ToolResult(tool_name="move_file", success=True, output=f"Already at destination: {norm_rel}")

    if final_dst.exists() and not overwrite:
        norm_dst = final_dst.relative_to(ctx.workspace_root).as_posix()
        return ToolResult(
            tool_name="move_file",
            success=False,
            error=f"Destination already exists: '{norm_dst}' (pass overwrite=true to replace, or choose a distinct name).",
        )

    shutil.move(str(src_path), str(final_dst))
    ctx.record_file_changed(final_dst)
    src_rel = src_path.relative_to(ctx.workspace_root).as_posix()
    dst_rel = final_dst.relative_to(ctx.workspace_root).as_posix()
    return ToolResult(
        tool_name="move_file",
        success=True,
        output=f"Moved '{src_rel}' -> '{dst_rel}'",
        files_changed=[dst_rel],
    )


@tool
def move_files(
    moves: list[dict[str, str]] | None = None,
    glob_pattern: str | None = None,
    dest_dir: str | None = None,
    overwrite: bool = False,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Batch-move multiple files inside the workspace in one call (use instead of repeated move_file when >3 files).

    Provide EITHER `moves` (a list of `{"src": "...", "dst": "..."}` objects) OR `glob_pattern` + `dest_dir`.
    All paths are strictly checked inside the workspace and existing files are never silently overwritten.

    Args:
        moves: Optional list of `{"src": "<relative path>", "dst": "<relative file or dir>"}` move specs.
        glob_pattern: Optional workspace-relative glob (e.g. `downloads_test/*.jpg`) to match files to move.
        dest_dir: Destination directory inside workspace when using `glob_pattern`.
        overwrite: If False (default), refuse to overwrite any existing destination file.
    """
    assert ctx is not None
    ws_root = ctx.workspace_root.resolve()
    raw_pairs: list[tuple[str, str]] = []

    if moves:
        for idx, item in enumerate(moves, start=1):
            if isinstance(item, dict):
                s = str(item.get("src") or item.get("source") or "").strip()
                d = str(item.get("dst") or item.get("dest") or item.get("destination") or "").strip()
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                s, d = str(item[0]).strip(), str(item[1]).strip()
            else:
                return ToolResult(
                    tool_name="move_files",
                    success=False,
                    error=f"Invalid move entry #{idx}: expected {{\"src\": ..., \"dst\": ...}}, got {item!r}",
                )
            if not s or not d:
                return ToolResult(
                    tool_name="move_files",
                    success=False,
                    error=f"Move entry #{idx} is missing 'src' or 'dst': {item!r}",
                )
            raw_pairs.append((s, d))

    if glob_pattern:
        if not dest_dir or not dest_dir.strip():
            return ToolResult(
                tool_name="move_files",
                success=False,
                error="'dest_dir' is required when using 'glob_pattern'.",
            )
        pat_clean = glob_pattern.strip().replace("\\", "/")
        if pat_clean.startswith("/") or ".." in Path(pat_clean).parts or re.match(r"^[A-Za-z]:", pat_clean):
            return ToolResult(
                tool_name="move_files",
                success=False,
                error=f"Path traversal blocked in glob_pattern: {glob_pattern!r}",
            )
        if pat_clean.lower().startswith("workspace/"):
            pat_clean = pat_clean[len("workspace/") :]
        # Validate dest_dir inside workspace
        ctx.safety.resolve_workspace_path(dest_dir.strip())
        # Case-insensitive matching on filename so '*.jpg' matches both 'photo1.jpg' and 'PHOTO2.JPG'
        pat_parent = str(Path(pat_clean).parent).replace("\\", "/")
        pat_name = Path(pat_clean).name
        base_dir = ctx.safety.resolve_workspace_path("." if pat_parent in ("", ".") else pat_parent)
        matched: list[Path] = []
        if base_dir.exists() and base_dir.is_dir():
            if "**" in pat_clean:
                candidates = sorted(p for p in ws_root.glob(pat_clean) if p.is_file())
            else:
                candidates = sorted(
                    p
                    for p in base_dir.iterdir()
                    if p.is_file() and fnmatch.fnmatch(p.name.lower(), pat_name.lower())
                )
            for cand in candidates:
                ctx.safety.resolve_workspace_path(str(cand.resolve()))
                matched.append(cand)
        if not matched:
            return ToolResult(
                tool_name="move_files",
                success=False,
                error=f"No files matched glob_pattern {glob_pattern!r} inside workspace.",
            )
        dst_dir_norm = dest_dir.strip().rstrip("/\\") + "/"
        for fp in matched:
            raw_pairs.append((fp.relative_to(ws_root).as_posix(), dst_dir_norm))

    if not raw_pairs:
        return ToolResult(
            tool_name="move_files",
            success=False,
            error="Provide either `moves` (list of {src, dst}) or `glob_pattern` + `dest_dir`.",
        )

    # Phase 1: Validate every source and destination inside workspace BEFORE mutating any file
    planned: list[tuple[Path, Path]] = []
    seen_targets: set[Path] = set()
    for src_s, dst_s in raw_pairs:
        src_path = ctx.safety.resolve_workspace_path(src_s)
        if not src_path.exists():
            return ToolResult(tool_name="move_files", success=False, error=f"Source not found: {src_s}")
        dst_path = ctx.safety.resolve_workspace_path(dst_s)
        if dst_path.is_dir() or dst_s.endswith("/") or dst_s.endswith("\\"):
            final_dst = ctx.safety.resolve_workspace_path(
                str((dst_path / src_path.name).relative_to(ws_root))
            )
        else:
            final_dst = dst_path

        if src_path.resolve() == final_dst.resolve():
            continue
        if (final_dst.exists() or final_dst.resolve() in seen_targets) and not overwrite:
            norm_dst = final_dst.relative_to(ws_root).as_posix()
            return ToolResult(
                tool_name="move_files",
                success=False,
                error=(
                    f"Destination already exists or collides in batch: '{norm_dst}' "
                    "(pass overwrite=true to replace, or choose distinct names). No files were moved."
                ),
            )
        seen_targets.add(final_dst.resolve())
        planned.append((src_path, final_dst))

    # Phase 2: Execute validated moves
    moved_lines: list[str] = []
    changed_files: list[str] = []
    for src_path, final_dst in planned:
        final_dst.parent.mkdir(parents=True, exist_ok=True)
        src_rel = src_path.relative_to(ws_root).as_posix()
        dst_rel = final_dst.relative_to(ws_root).as_posix()
        shutil.move(str(src_path), str(final_dst))
        ctx.record_file_changed(final_dst)
        changed_files.append(dst_rel)
        moved_lines.append(f"- '{src_rel}' -> '{dst_rel}'")

    return ToolResult(
        tool_name="move_files",
        success=True,
        output=f"Moved {len(moved_lines)} file(s):\n" + "\n".join(moved_lines) if moved_lines else "All files already at destination.",
        files_changed=changed_files,
    )


@tool
def copy_file(
    src: str,
    dst: str,
    overwrite: bool = False,
    ctx: ToolContext | None = None,
) -> ToolResult:
    """Copy a file strictly inside the workspace (creates parent directories automatically).

    Args:
        src: Relative source file path inside the workspace.
        dst: Relative destination file path or destination directory inside the workspace.
        overwrite: If False (default), refuse to overwrite an existing file at the destination.
    """
    assert ctx is not None
    src_path = ctx.safety.resolve_workspace_path(src)
    if not src_path.exists():
        return ToolResult(tool_name="copy_file", success=False, error=f"Source not found: {src}")
    if src_path.is_dir():
        return ToolResult(tool_name="copy_file", success=False, error=f"Source is a directory, not a file: {src}")

    dst_raw = dst.strip()
    dst_path = ctx.safety.resolve_workspace_path(dst_raw)
    if dst_path.is_dir() or dst_raw.endswith("/") or dst_raw.endswith("\\"):
        dst_path.mkdir(parents=True, exist_ok=True)
        final_dst = ctx.safety.resolve_workspace_path(str((dst_path / src_path.name).relative_to(ctx.workspace_root)))
    else:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        final_dst = dst_path

    if final_dst.exists() and not overwrite:
        norm_dst = final_dst.relative_to(ctx.workspace_root).as_posix()
        return ToolResult(
            tool_name="copy_file",
            success=False,
            error=f"Destination already exists: '{norm_dst}' (pass overwrite=true to replace, or choose a distinct name).",
        )

    shutil.copy2(src_path, final_dst)
    ctx.record_file_changed(final_dst)
    src_rel = src_path.relative_to(ctx.workspace_root).as_posix()
    dst_rel = final_dst.relative_to(ctx.workspace_root).as_posix()
    return ToolResult(
        tool_name="copy_file",
        success=True,
        output=f"Copied '{src_rel}' -> '{dst_rel}'",
        files_changed=[dst_rel],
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
