"""Python execution tool running in an isolated subprocess with timeout."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from autoagent.safety import (
    build_scrubbed_env,
    kill_process_tree,
    register_task_pid,
    unregister_task_pid,
    workspace_venv_python,
)
from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool


@tool
def python_exec(code: str, timeout: int | None = None, ctx: ToolContext | None = None) -> ToolResult:
    """Execute an inline Python snippet in a subprocess inside the workspace (to run an existing .py file, use run_shell with `python <file>.py`).

    Args:
        code: Inline Python source code to execute.
        timeout: Optional timeout in seconds (defaults to safety.python_timeout_seconds).
    """
    assert ctx is not None
    check = ctx.safety.check_python_code(code)
    if check.decision == "require_approval":
        approved = ctx.request_approval("python_exec", code[:300], check.reason)
        if not approved:
            status = ctx.last_approval_status or "denied"
            timed_out = status == "timeout"
            return ToolResult(
                tool_name="python_exec",
                success=False,
                error=(
                    f"Approval timed out ({check.reason}). Code was NOT executed."
                    if timed_out
                    else f"Approval required and not granted ({check.reason}). Code was NOT executed."
                ),
                metadata={
                    "approval_required": True,
                    "approved": False,
                    "approval_status": status,
                    "approval_timed_out": timed_out,
                },
            )

    effective_timeout = float(timeout) if timeout is not None else ctx.config.safety.python_timeout_seconds
    env = build_scrubbed_env(Path(sys.executable).resolve().parent, workspace_root=ctx.workspace_root)
    ws_venv_py = workspace_venv_python(ctx.workspace_root)
    py_exe = str(ws_venv_py) if ws_venv_py.exists() else sys.executable

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        ) as tf:
            tf.write(code)
            tmp_path = Path(tf.name)

        popen = subprocess.Popen(
            [py_exe, str(tmp_path)],
            cwd=str(ctx.workspace_root.resolve()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        register_task_pid(ctx.config.data_path, ctx.task_id, popen.pid)
        try:
            stdout, stderr = popen.communicate(timeout=effective_timeout)
            proc = subprocess.CompletedProcess(
                args=[sys.executable, str(tmp_path)],
                returncode=popen.returncode,
                stdout=stdout or "",
                stderr=stderr or "",
            )
        except subprocess.TimeoutExpired:
            kill_process_tree(popen.pid)
            try:
                popen.wait(timeout=3)
            except Exception:
                pass
            raise
        finally:
            unregister_task_pid(ctx.config.data_path, ctx.task_id, popen.pid)
    except subprocess.TimeoutExpired:
        return ToolResult(
            tool_name="python_exec",
            success=False,
            error=f"Python execution timed out after {effective_timeout:.1f}s",
            metadata={"timed_out": True},
        )
    except Exception as exc:
        return ToolResult(tool_name="python_exec", success=False, error=f"Python execution error: {exc}")
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    parts: list[str] = []
    if proc.stdout:
        parts.append(proc.stdout.rstrip())
    if proc.stderr:
        parts.append(f"[stderr]\n{proc.stderr.rstrip()}")
    combined = "\n".join(parts) if parts else f"(exit code {proc.returncode}, no output)"

    return ToolResult(
        tool_name="python_exec",
        success=proc.returncode == 0,
        output=combined,
        error="" if proc.returncode == 0 else f"Python exited with status {proc.returncode}",
        metadata={"exit_code": proc.returncode},
    )
