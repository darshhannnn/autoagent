"""Shell execution tool with allowlist/denylist safety checks and approval gating."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool


@tool
def run_shell(command: str, timeout: int | None = None, ctx: ToolContext | None = None) -> ToolResult:
    """Run a shell command inside the sandboxed workspace directory.

    Args:
        command: The shell command to execute.
        timeout: Optional timeout in seconds (defaults to safety.shell_timeout_seconds).
    """
    assert ctx is not None, "ToolContext is required"
    check = ctx.safety.check_shell_command(command)

    if check.decision == "deny":
        return ToolResult(tool_name="run_shell", success=False, error=f"Blocked: {check.reason}")

    if check.decision == "require_approval":
        approved = ctx.request_approval("shell", command, check.reason)
        if not approved:
            return ToolResult(
                tool_name="run_shell",
                success=False,
                error=f"Approval required and not granted ({check.reason}). Command was NOT executed.",
                metadata={"approval_required": True, "approved": False},
            )

    effective_timeout = float(timeout) if timeout is not None else ctx.config.safety.shell_timeout_seconds
    env = os.environ.copy()
    venv_bin = str(Path(sys.executable).resolve().parent)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(ctx.workspace_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=effective_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return ToolResult(
            tool_name="run_shell",
            success=False,
            output=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            error=f"Command timed out after {effective_timeout:.1f}s",
            metadata={"timed_out": True},
        )
    except Exception as exc:
        return ToolResult(tool_name="run_shell", success=False, error=f"Shell execution failed: {exc}")

    parts: list[str] = []
    if proc.stdout:
        parts.append(proc.stdout.rstrip())
    if proc.stderr:
        parts.append(f"[stderr]\n{proc.stderr.rstrip()}")
    combined = "\n".join(parts) if parts else f"(exit code {proc.returncode}, no output)"

    return ToolResult(
        tool_name="run_shell",
        success=proc.returncode == 0,
        output=combined,
        error="" if proc.returncode == 0 else f"Command exited with status {proc.returncode}",
        metadata={"exit_code": proc.returncode},
    )
