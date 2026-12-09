"""Safety controls: workspace sandboxing, shell allowlist/denylist, budgets, loop detection, and audit logging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from autoagent.config import AppConfig
from autoagent.schemas import utc_now_iso


class SecurityError(Exception):
    """Raised when an operation violates workspace sandboxing or safety rules."""


class ApprovalRequiredError(Exception):
    """Raised when an action requires approval and was denied or timed out."""


class BudgetExceededError(Exception):
    """Raised when step, time, or token budget is exceeded."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind} budget exceeded: {detail}")
        self.kind = kind
        self.detail = detail


class LoopDetectedError(Exception):
    """Raised when identical tool calls repeat beyond the threshold."""

    def __init__(self, tool_name: str, arguments: dict[str, Any], count: int):
        super().__init__(f"Loop detected: tool '{tool_name}' called {count} times with identical arguments")
        self.tool_name = tool_name
        self.arguments = arguments
        self.count = count


class AuditLogger:
    """Thread-safe JSONL audit logger for model calls, tool calls, and safety events."""

    def __init__(self, log_path: Path, task_id: str | None = None, on_log: Any = None):
        self.log_path = log_path
        self.task_id = task_id
        self.on_log = on_log
        self._lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: dict[str, Any]) -> None:
        if self.on_log is not None and event.get("event") != "clock_gap_ignored":
            try:
                self.on_log()
            except Exception:
                pass
        record = {
            "ts": utc_now_iso(),
            **({"task_id": self.task_id} if self.task_id else {}),
            **event,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def read_events(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        if limit is not None:
            lines = lines[-limit:]
        events: list[dict[str, Any]] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events


_RESEARCH_TASK_RE = re.compile(r"(?i)\b(?:web_search|fetch_url|research\b|report\.md)\b")


def classify_task_type(task_prompt: str) -> str:
    """Classify task prompt to select per-task-type budgets ('research' vs 'default')."""
    if _RESEARCH_TASK_RE.search(task_prompt or ""):
        return "research"
    return "default"


class BudgetTracker:
    """Tracks per-task step, active time (ignoring sleep/suspend gaps >120s), token, and replan budgets."""

    def __init__(
        self,
        max_steps: int,
        max_time_seconds: float,
        max_tokens: int,
        max_replans: int = 3,
        *,
        initial_steps: int = 0,
        initial_tokens: int = 0,
        initial_elapsed_seconds: float = 0.0,
        initial_replans: int = 0,
        gap_threshold_seconds: float = 120.0,
        on_clock_gap: Any = None,
        clock: Any = time.monotonic,
    ):
        self.max_steps = max_steps
        self.max_time_seconds = max_time_seconds
        self.max_tokens = max_tokens
        self.max_replans = max_replans
        self.gap_threshold_seconds = gap_threshold_seconds
        self._on_clock_gap = on_clock_gap

        self.steps_taken = initial_steps
        self.tokens_used = initial_tokens
        self.cumulative_tokens_used = initial_tokens
        self.replan_count = initial_replans
        self._prior_elapsed = initial_elapsed_seconds
        self._active_elapsed = initial_elapsed_seconds
        self.ignored_gap_seconds = 0.0
        self._clock = clock
        self._started = self._clock()
        self._last_tick = self._started

    def tick(self) -> float:
        """Advance active-time clock, ignoring any single gap exceeding gap_threshold_seconds (e.g. OS sleep)."""
        now = self._clock()
        delta = now - self._last_tick
        self._last_tick = now
        if delta < 0:
            return self._active_elapsed
        if self.gap_threshold_seconds > 0 and delta > self.gap_threshold_seconds:
            self.ignored_gap_seconds += delta
            if self._on_clock_gap is not None:
                try:
                    self._on_clock_gap(delta)
                except Exception:
                    pass
        else:
            self._active_elapsed += delta
        return self._active_elapsed

    @property
    def elapsed_seconds(self) -> float:
        return self.tick()

    @property
    def wall_elapsed_seconds(self) -> float:
        return self._prior_elapsed + max(0.0, self._clock() - self._started)

    def check(self) -> None:
        if self.steps_taken >= self.max_steps:
            raise BudgetExceededError("step", f"{self.steps_taken}/{self.max_steps} steps used")
        if self.elapsed_seconds >= self.max_time_seconds:
            raise BudgetExceededError(
                "time", f"{self.elapsed_seconds:.1f}s/{self.max_time_seconds:.1f}s elapsed"
            )
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceededError("token", f"{self.tokens_used}/{self.max_tokens} tokens used")

    def record_step(self) -> None:
        self.steps_taken += 1

    def record_tokens(self, tokens: int) -> None:
        if tokens > 0:
            self.tokens_used += tokens
            self.cumulative_tokens_used += tokens

    def record_turn_tokens(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int = 0,
        *,
        prev_prompt_tokens: int = 0,
    ) -> int:
        """Record only NEW tokens (new context delta + fresh model output), not cumulative prompt resends."""
        if prompt_tokens > 0 or completion_tokens > 0:
            new_prompt = max(0, prompt_tokens - max(0, prev_prompt_tokens))
            new_tokens = new_prompt + max(0, completion_tokens)
            self.tokens_used += new_tokens
            self.cumulative_tokens_used += max(total_tokens, prompt_tokens + completion_tokens)
            return new_tokens
        if total_tokens > 0:
            self.record_tokens(total_tokens)
            return total_tokens
        return 0

    def can_replan(self) -> bool:
        return self.replan_count < self.max_replans

    def record_replan(self) -> None:
        self.replan_count += 1


_FINGERPRINT_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache", ".git", ".venv", "venv"})


def compute_workspace_fingerprint(workspace_root: Path) -> str:
    """Compute a fast SHA-256 fingerprint of workspace file paths, sizes, and mtimes (ignoring cache dirs)."""
    h = hashlib.sha256()
    if workspace_root.exists():
        entries: list[str] = []
        for fp in sorted(workspace_root.rglob("*")):
            if not fp.is_file():
                continue
            rel_parts = fp.relative_to(workspace_root).parts
            if any(part in _FINGERPRINT_SKIP_DIRS for part in rel_parts):
                continue
            try:
                st = fp.stat()
            except OSError:
                continue
            entries.append(f"{'/'.join(rel_parts)}|{st.st_size}|{st.st_mtime_ns}")
        for line in entries:
            h.update(line.encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


class LoopDetector:
    """Detects repeated identical tool calls when the workspace state is unchanged."""

    def __init__(self, threshold: int = 3):
        self.threshold = max(2, threshold)
        self._counts: dict[str, int] = {}
        self._last_ws_fp: dict[str, str | None] = {}

    @staticmethod
    def _fingerprint(tool_name: str, arguments: dict[str, Any]) -> str:
        canon = json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
        return f"{tool_name}::{canon}"

    def record(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        workspace_fingerprint: str | None = None,
    ) -> int:
        fp = self._fingerprint(tool_name, arguments)
        if workspace_fingerprint is not None:
            prev_ws = self._last_ws_fp.get(fp)
            if prev_ws is not None and prev_ws != workspace_fingerprint:
                count = 1
            else:
                count = self._counts.get(fp, 0) + 1
            self._last_ws_fp[fp] = workspace_fingerprint
        else:
            count = self._counts.get(fp, 0) + 1
        self._counts[fp] = count
        if count >= self.threshold:
            raise LoopDetectedError(tool_name, arguments, count)
        return count

    def reset(self) -> None:
        self._counts.clear()
        self._last_ws_fp.clear()


_PID_LOCK = threading.Lock()


def task_pids_path(data_dir: Path, task_id: str) -> Path:
    return data_dir / "tasks" / task_id / "pids.json"


def register_task_pid(data_dir: Path, task_id: str, pid: int) -> None:
    """Record an active subprocess PID for a task on disk so crash recovery can clean up orphans."""
    path = task_pids_path(data_dir, task_id)
    with _PID_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        pids: list[int] = []
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    pids = [int(p) for p in raw if isinstance(p, int) or str(p).isdigit()]
            except Exception:
                pids = []
        if int(pid) not in pids:
            pids.append(int(pid))
        path.write_text(json.dumps(pids), encoding="utf-8")


def unregister_task_pid(data_dir: Path, task_id: str, pid: int) -> None:
    """Remove a completed subprocess PID from the task's pids.json."""
    path = task_pids_path(data_dir, task_id)
    with _PID_LOCK:
        if not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            pids = [int(p) for p in raw if int(p) != int(pid)] if isinstance(raw, list) else []
        except Exception:
            pids = []
        path.write_text(json.dumps(pids), encoding="utf-8")


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID is currently running."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return str(int(pid)) in (proc.stdout or "")
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def kill_process_tree(pid: int) -> bool:
    """Forcefully terminate a process and all its descendants (taskkill /F /T on Windows)."""
    if pid <= 0 or int(pid) == os.getpid():
        return False
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(int(pid))],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return proc.returncode == 0
        except Exception:
            return False
    try:
        os.kill(int(pid), signal.SIGKILL)
        return True
    except OSError:
        return False


def cleanup_task_orphans(data_dir: Path, task_id: str) -> list[int]:
    """Terminate all stored subprocess PIDs for a recovered task before re-running its step."""
    path = task_pids_path(data_dir, task_id)
    with _PID_LOCK:
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            pids = [int(p) for p in raw if isinstance(p, int) or str(p).isdigit()] if isinstance(raw, list) else []
        except Exception:
            pids = []
        path.write_text("[]", encoding="utf-8")

    cleaned: list[int] = []
    for pid in pids:
        if pid == os.getpid():
            continue
        kill_process_tree(pid)
        cleaned.append(pid)
    return cleaned


_SCRUBBED_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "PATHEXT",
    "SYSTEMDRIVE",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "VIRTUAL_ENV",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "COMMONPROGRAMFILES",
)


def workspace_venv_dir(workspace_root: Path) -> Path:
    """Return the path to the isolated virtual environment inside workspace/."""
    return workspace_root.resolve() / ".venv"


def workspace_venv_python(workspace_root: Path) -> Path:
    """Return the path to the Python interpreter inside workspace/.venv."""
    venv_dir = workspace_venv_dir(workspace_root)
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def ensure_workspace_venv(workspace_root: Path) -> Path:
    """Create an isolated venv inside workspace/.venv on first need and return its python executable."""
    venv_dir = workspace_venv_dir(workspace_root)
    venv_py = workspace_venv_python(workspace_root)
    if venv_py.exists():
        return venv_py

    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "venv", str(venv_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if proc.returncode != 0 or not venv_py.exists():
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Failed to create workspace venv at {venv_dir}: {err}")
    return venv_py


def build_scrubbed_env(
    python_bin_dir: Path | None = None,
    workspace_root: Path | None = None,
) -> dict[str, str]:
    """Build a minimal allowlisted environment for subprocesses, stripping tokens/API keys/secrets."""
    clean: dict[str, str] = {}
    # Match case-insensitively on Windows while preserving canonical uppercase keys
    current_ci = {k.upper(): v for k, v in os.environ.items()}
    for key in _SCRUBBED_ENV_ALLOWLIST:
        if key in current_ci and current_ci[key]:
            clean[key] = current_ci[key]

    path_entries: list[str] = []
    if workspace_root is not None:
        ws_venv_py = workspace_venv_python(workspace_root)
        if ws_venv_py.exists():
            path_entries.append(str(ws_venv_py.parent.resolve()))
            clean["VIRTUAL_ENV"] = str(workspace_venv_dir(workspace_root))

    if python_bin_dir is not None:
        bin_str = str(python_bin_dir.resolve())
        if bin_str not in path_entries:
            path_entries.append(bin_str)

    if path_entries:
        existing_path = clean.get("PATH", "")
        prefix = os.pathsep.join(path_entries)
        clean["PATH"] = f"{prefix}{os.pathsep}{existing_path}" if existing_path else prefix

    if workspace_root is not None:
        clean["PYTHONPATH"] = str(workspace_root.resolve())

    clean["PYTHONIOENCODING"] = "utf-8"
    clean["PYTHONUTF8"] = "1"
    clean["PIP_REQUIRE_VIRTUALENV"] = "1"
    clean["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return clean


@dataclass
class ShellCheckResult:
    decision: Literal["allow", "require_approval", "deny"]
    reason: str


_CHAIN_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_PYTHON_INLINE_RE = re.compile(r"(?i)^(?:python3?(?:\.exe)?)\s+(?:[^\s]+\s+)*-c(?:\s|$|['\"])")
_PYTHON_CMD_RE = re.compile(r"(?i)^(?:python3?(?:\.exe)?)\s+(.+)$")
_WINDOWS_ABS_PATH_RE = re.compile(r"(?:^|[\s\"'=])([A-Za-z]:[\\/][^\s\"']*)")
_UNIX_ABS_PATH_RE = re.compile(r"(?:^|[\s\"'=])(/(?:etc|usr|bin|sbin|var|root|home|tmp|dev|proc|sys)\b[^\s\"']*)")
_TRAVERSAL_RE = re.compile(r"(?:^|[\s\"'=/\\])\.\.(?:[/\\]|$|\s|\"|')")

_DEFAULT_ALLOWLIST = [
    "python",
    "python3",
    "pytest",
    "dir",
    "ls",
    "cat",
    "type",
    "echo",
    "pwd",
    "cd",
    "mkdir",
    "md",
    "head",
    "tail",
    "wc",
    "findstr",
    "rg",
    "grep",
    "sort",
    "tree",
    "where",
    "whoami",
    "git status",
    "git diff",
    "git log",
    "git branch",
    "git show",
]

_DEFAULT_DENYLIST = [
    r"(?i)\brm\s+-[a-z]*[rf]",
    r"(?i)\brm\b",
    r"(?i)\bdel\b",
    r"(?i)\berase\b",
    r"(?i)\brmdir\b",
    r"(?i)\brd\s+/",
    r"(?i)remove-item",
    r"(?i)\bformat\b",
    r"(?i)\bshutdown\b",
    r"(?i)\brestart-computer\b",
    r"(?i)\bgit\s+push\b",
    r"(?i)\bgit\s+reset\s+--hard\b",
    r"(?i)\bpip3?\s+install\b",
    r"(?i)\buv\s+(pip\s+)?install\b",
    r"(?i)\bnpm\s+install\b",
    r"(?i)\bwinget\s+install\b",
    r"(?i)\bchoco\s+install\b",
    r"(?i)\bcurl\b.*(-X\s*(POST|PUT|DELETE|PATCH)|-d\s|--data)",
    r"(?i)invoke-webrequest.*-method\s+(post|put|delete|patch)",
    r"(?i)invoke-restmethod.*-method\s+(post|put|delete|patch)",
]


class SafetyPolicy:
    """Enforces workspace path sandboxing and shell command allowlist/denylist rules."""

    def __init__(self, config: AppConfig, workspace_root: Path | None = None):
        self.config = config
        self.workspace_root = (workspace_root or config.workspace_path).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)

        allowlist = config.safety.shell_allowlist or _DEFAULT_ALLOWLIST
        self.allowlist = [a.strip().lower() for a in allowlist if a.strip()]

        denylist = config.safety.shell_denylist_patterns or _DEFAULT_DENYLIST
        self.denylist_res = [re.compile(p) for p in denylist]

    def resolve_workspace_path(self, path_str: str) -> Path:
        """Resolve a path inside the sandboxed workspace; strip redundant leading 'workspace/' and block traversal."""
        if not path_str or not path_str.strip():
            return self.workspace_root
        cleaned = path_str.strip()
        raw = Path(cleaned)

        # Strip a redundant leading "./workspace/" or "workspace/" prefix on relative paths
        if not raw.is_absolute():
            norm_slashes = cleaned.replace("\\", "/")
            if norm_slashes.startswith("./"):
                norm_slashes = norm_slashes[2:]
            ws_name = self.workspace_root.name.lower()
            lower_norm = norm_slashes.lower()
            if lower_norm in ("workspace", ws_name):
                raw = Path(".")
            elif lower_norm.startswith("workspace/"):
                raw = Path(norm_slashes[len("workspace/") :])
            elif lower_norm.startswith(ws_name + "/"):
                raw = Path(norm_slashes[len(ws_name) + 1 :])

        candidate = (raw if raw.is_absolute() else (self.workspace_root / raw)).resolve()

        ws_norm = os.path.normcase(str(self.workspace_root))
        cand_norm = os.path.normcase(str(candidate))
        if cand_norm != ws_norm and not cand_norm.startswith(ws_norm + os.sep):
            raise SecurityError(
                f"Path traversal blocked: '{path_str}' resolves to '{candidate}' outside workspace '{self.workspace_root}'"
            )
        return candidate

    def _references_outside_workspace(self, command: str) -> str | None:
        if _TRAVERSAL_RE.search(command):
            return "Command contains parent-directory traversal ('..')"
        if m := _UNIX_ABS_PATH_RE.search(command):
            return f"Command references system path outside workspace: {m.group(1)}"
        ws_norm = os.path.normcase(str(self.workspace_root))
        for m in _WINDOWS_ABS_PATH_RE.finditer(command):
            path_token = m.group(1)
            resolved = os.path.normcase(str(Path(path_token).resolve()))
            if resolved != ws_norm and not resolved.startswith(ws_norm + os.sep):
                return f"Command references path outside workspace: {path_token}"
        return None

    def _is_segment_allowlisted(self, segment: str) -> bool:
        seg = segment.strip().lower()
        if not seg:
            return True
        # Strip leading env var assignments like FOO=bar
        while re.match(r"^[a-z_][a-z0-9_]*=\S+\s+", seg):
            seg = re.sub(r"^[a-z_][a-z0-9_]*=\S+\s+", "", seg, count=1)
        for prefix in self.allowlist:
            if seg == prefix or seg.startswith(prefix + " ") or seg.startswith(prefix + ".exe "):
                return True
        return False

    def _check_python_shell_segment(self, segment: str) -> ShellCheckResult | None:
        """Block inline `python -c`/`python3 -c` and enforce workspace-local script paths."""
        seg = segment.strip()
        if _PYTHON_INLINE_RE.match(seg):
            return ShellCheckResult(
                decision="deny",
                reason="Inline 'python -c' / 'python3 -c' is blocked in run_shell; write a script inside workspace/ or use python_exec",
            )
        m = _PYTHON_CMD_RE.match(seg)
        if not m:
            return None
        rest = m.group(1).strip()
        # Extract first non-flag token (skipping flags like -u, -B, -m <mod>, -W <arg>)
        import shlex

        try:
            tokens = shlex.split(rest, posix=False)
        except ValueError:
            tokens = rest.split()
        i = 0
        while i < len(tokens):
            tok = tokens[i].strip("\"'")
            if tok in ("-m", "-W", "-X"):
                # -m module execution (e.g. python -m pytest) is not a script file path
                if tok == "-m":
                    return None
                i += 2
                continue
            if tok.startswith("-"):
                if tok.startswith("-c"):
                    return ShellCheckResult(
                        decision="deny",
                        reason="Inline 'python -c' / 'python3 -c' is blocked in run_shell; write a script inside workspace/ or use python_exec",
                    )
                i += 1
                continue
            # First positional argument is the script file path -> must resolve inside workspace/
            try:
                resolved = self.resolve_workspace_path(tok)
            except SecurityError as exc:
                return ShellCheckResult(
                    decision="deny",
                    reason=f"Python scripts executed via run_shell must be files inside workspace/: {exc}",
                )
            if not resolved.exists() or not resolved.is_file():
                # Still enforce workspace boundary; let python report FileNotFoundError if relative inside workspace,
                # unless it's a directory or invalid target
                if resolved.exists() and resolved.is_dir():
                    return ShellCheckResult(
                        decision="deny",
                        reason=f"Python script target '{tok}' is a directory, not a file inside workspace/",
                    )
            return None
        return None

    def check_shell_command(self, command: str) -> ShellCheckResult:
        cmd = command.strip()
        if not cmd:
            return ShellCheckResult(decision="deny", reason="Empty shell command")

        # 0. Block inline `python -c`/`python3 -c` and scripts outside workspace/ across all segments
        segments = _CHAIN_SPLIT_RE.split(cmd)
        for seg in segments:
            py_check = self._check_python_shell_segment(seg)
            if py_check is not None:
                return py_check

        # 1. Explicit denylist patterns always require approval
        for rx in self.denylist_res:
            if rx.search(cmd):
                return ShellCheckResult(
                    decision="require_approval",
                    reason=f"Destructive or restricted shell pattern matched ({rx.pattern})",
                )

        # 2. Outside-workspace references require approval
        if outside_reason := self._references_outside_workspace(cmd):
            return ShellCheckResult(decision="require_approval", reason=outside_reason)

        # 3. Every chained segment must match the allowlist to run without approval
        for seg in segments:
            if not self._is_segment_allowlisted(seg):
                return ShellCheckResult(
                    decision="require_approval",
                    reason=f"Command segment not in shell allowlist: '{seg.strip()}'",
                )

        return ShellCheckResult(decision="allow", reason="Command matches shell allowlist within workspace")

    def check_python_code(self, code: str) -> ShellCheckResult:
        """Check inline Python code for destructive operations or paths outside workspace."""
        destructive_patterns = [
            (r"shutil\.rmtree\s*\(", "Python code invokes shutil.rmtree"),
            (r"\bos\.(remove|unlink|rmdir|removedirs)\s*\(", "Python code invokes destructive os file deletion"),
            (r"\.unlink\s*\(", "Python code invokes Path.unlink file deletion"),
            (r"os\.system\s*\([^)]*(rm\s|del\s|rmdir|format|shutdown|remove-item)", "Python code invokes destructive os.system"),
            (r"subprocess\.(run|Popen|call|check_output)\s*\([^)]*(rm\s|del\s|rmdir|git\s+push|remove-item)", "Python code spawns destructive subprocess"),
        ]
        for pattern, reason in destructive_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                return ShellCheckResult(decision="require_approval", reason=reason)
        if outside_reason := self._references_outside_workspace(code):
            return ShellCheckResult(decision="require_approval", reason=f"Python code: {outside_reason}")
        return ShellCheckResult(decision="allow", reason="Python code passed static safety checks")
