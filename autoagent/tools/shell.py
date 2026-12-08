"""Shell execution tool with allowlist/denylist safety checks and approval gating."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from autoagent.safety import build_scrubbed_env, kill_process_tree, register_task_pid, unregister_task_pid
from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool

_WALL_CLOCK = time.time
_SLEEP_GAP_THRESHOLD_SECONDS = 120.0


def _exec_subprocess(
    exec_command: str,
    *,
    cwd: str,
    env: dict[str, str],
    timeout: float,
    data_dir: Path,
    task_id: str,
) -> subprocess.CompletedProcess[str]:
    """Run shell command via Popen while persisting its PID for crash-recovery orphan cleanup."""
    proc = subprocess.Popen(
        exec_command,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    register_task_pid(data_dir, task_id, proc.pid)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(
            args=exec_command,
            returncode=proc.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
        )
    except subprocess.TimeoutExpired as exc:
        kill_process_tree(proc.pid)
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        raise exc
    finally:
        unregister_task_pid(data_dir, task_id, proc.pid)

_LEADING_PYTEST_RE = re.compile(r"(?i)^\s*pytest(?:\.exe)?(?=\s|$)(.*)$")
_PYTHON_M_PYTEST_RE = re.compile(r"(?i)^\s*(python3?(?:\.exe)?\s+-m\s+pytest)(?=\s|$)(.*)$")
_UNIX_MKDIR_P_RE = re.compile(r"(?i)^\s*mkdir\s+-p\s+(.+)$")


def normalize_shell_command(command: str) -> str:
    """Normalize common cross-platform commands for Windows (pytest + mkdir -p)."""
    cmd = normalize_pytest_command(command)
    if m_mk := _UNIX_MKDIR_P_RE.match(cmd):
        target = m_mk.group(1).strip().replace("/", "\\")
        return f'if not exist {target} mkdir {target}'
    return cmd


def normalize_pytest_command(command: str) -> str:
    """Rewrite a leading `pytest` to `python -m pytest` and add `--rootdir=.` if missing."""
    cmd = command.strip()
    m_bare = _LEADING_PYTEST_RE.match(cmd)
    if m_bare:
        rest = m_bare.group(1)
        if "--rootdir" not in rest.lower():
            return f"python -m pytest --rootdir=.{rest}"
        return f"python -m pytest{rest}"

    m_mod = _PYTHON_M_PYTEST_RE.match(cmd)
    if m_mod:
        prefix, rest = m_mod.group(1), m_mod.group(2)
        if "--rootdir" not in rest.lower():
            return f"{prefix} --rootdir=.{rest}"
    return cmd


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
    env = build_scrubbed_env(Path(sys.executable).resolve().parent, workspace_root=ctx.workspace_root)
    exec_command = normalize_shell_command(command)

    proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(2):
        t_start = _WALL_CLOCK()
        try:
            proc = _exec_subprocess(
                exec_command,
                cwd=str(ctx.workspace_root.resolve()),
                env=env,
                timeout=effective_timeout,
                data_dir=ctx.config.data_path,
                task_id=ctx.task_id,
            )
            break
        except subprocess.TimeoutExpired as exc:
            wall_delta = _WALL_CLOCK() - t_start
            gap_threshold = max(_SLEEP_GAP_THRESHOLD_SECONDS, effective_timeout + 60.0)
            if attempt == 0 and wall_delta > gap_threshold:
                if ctx.audit_logger is not None:
                    ctx.audit_logger.log(
                        {
                            "event": "clock_gap_ignored",
                            "source": "run_shell",
                            "command": command[:200],
                            "gap_seconds": round(wall_delta, 2),
                            "retrying": True,
                        }
                    )
                continue
            return ToolResult(
                tool_name="run_shell",
                success=False,
                output=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                error=f"Command timed out after {effective_timeout:.1f}s",
                metadata={"timed_out": True},
            )
        except Exception as exc:
            return ToolResult(tool_name="run_shell", success=False, error=f"Shell execution failed: {exc}")

    assert proc is not None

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
