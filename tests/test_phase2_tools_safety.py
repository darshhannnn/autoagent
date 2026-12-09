"""Phase 2 tests: tool framework, JSON schema generation, dynamic loading, core tools, and safety layer."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoagent.config import AppConfig
from autoagent.safety import (
    AuditLogger,
    BudgetExceededError,
    BudgetTracker,
    LoopDetectedError,
    LoopDetector,
    SafetyPolicy,
    SecurityError,
)
from autoagent.tools import ToolContext, ToolRegistry, build_default_registry, tool


@pytest.fixture
def env(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    cfg = AppConfig()
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp_path / "data")
    safety = SafetyPolicy(cfg, workspace_root=ws)
    audit = AuditLogger(tmp_path / "data" / "audit.jsonl", task_id="t1")
    registry = build_default_registry(cfg, include_extended=False)
    approvals_seen: list[tuple[str, str, str]] = []

    def deny_all(action_type: str, action_detail: str, reason: str) -> bool:
        approvals_seen.append((action_type, action_detail, reason))
        return False

    ctx = ToolContext(
        config=cfg,
        safety=safety,
        workspace_root=ws,
        task_id="t1",
        audit_logger=audit,
        approval_callback=deny_all,
    )
    return cfg, ws, safety, audit, registry, ctx, approvals_seen


def test_tool_decorator_generates_json_schema():
    @tool
    def greet(name: str, count: int = 1, excited: bool = False, ctx: ToolContext | None = None) -> str:
        """Greet someone.

        Args:
            name: Person to greet.
            count: Number of greetings.
            excited: Add exclamation mark.
        """
        return (f"Hi {name}" + ("!" if excited else "")) * count

    reg = ToolRegistry()
    spec = reg.register(greet)
    schema = spec.to_ollama_schema()
    fn = schema["function"]
    assert fn["name"] == "greet"
    assert fn["description"] == "Greet someone."
    props = fn["parameters"]["properties"]
    assert "ctx" not in props
    assert props["name"]["type"] == "string"
    assert props["name"]["description"] == "Person to greet."
    assert props["count"]["type"] == "integer"
    assert props["excited"]["type"] == "boolean"
    assert fn["parameters"]["required"] == ["name"]


def test_dynamic_tool_loading_from_directory(tmp_path: Path, env):
    _, _, _, _, _, ctx, _ = env
    tools_dir = tmp_path / "custom_tools"
    tools_dir.mkdir()
    (tools_dir / "adder.py").write_text(
        """
from autoagent.tools import tool

@tool
def add_numbers(a: int, b: int) -> str:
    \"\"\"Add two integers.\"\"\"
    return str(a + b)
""",
        encoding="utf-8",
    )
    reg = ToolRegistry()
    loaded = reg.load_from_directory(tools_dir)
    assert loaded == ["add_numbers"]
    res = reg.execute("add_numbers", {"a": 19, "b": 23}, ctx)
    assert res.success
    assert res.output == "42"


def test_file_tools_and_path_traversal_blocked(env):
    _, ws, _, audit, reg, ctx, _ = env

    # Write
    r = reg.execute("write_file", {"path": "sub/demo.txt", "content": "line1\nline2\nline3\n"}, ctx)
    assert r.success
    assert (ws / "sub" / "demo.txt").exists()

    # Read slice
    r = reg.execute("read_file", {"path": "sub/demo.txt", "start_line": 2, "end_line": 3}, ctx)
    assert r.success
    assert "2: line2" in r.output
    assert "3: line3" in r.output

    # Edit via old_str/new_str
    r = reg.execute("edit_file", {"path": "sub/demo.txt", "old_str": "line2", "new_str": "LINE_TWO"}, ctx)
    assert r.success
    assert "LINE_TWO" in (ws / "sub" / "demo.txt").read_text(encoding="utf-8")

    # Edit mismatch returns nearby-lines hint
    r_miss = reg.execute("edit_file", {"path": "sub/demo.txt", "old_str": "LINE_TWO_TYPO", "new_str": "X"}, ctx)
    assert not r_miss.success
    assert "Nearby lines" in r_miss.error
    assert "L2: LINE_TWO" in r_miss.error

    # Second valid edit
    r = reg.execute("edit_file", {"path": "sub/demo.txt", "old_str": "LINE_TWO", "new_str": "line_2_patched"}, ctx)
    assert r.success
    assert "line_2_patched" in (ws / "sub" / "demo.txt").read_text(encoding="utf-8")

    # List dir & search files
    r = reg.execute("list_dir", {"path": ".", "recursive": True}, ctx)
    assert r.success
    assert "demo.txt" in r.output

    r = reg.execute("search_files", {"pattern": "line_2_patched", "path": "."}, ctx)
    assert r.success
    assert "line_2_patched" in r.output

    # Path traversal must be blocked
    r = reg.execute("read_file", {"path": "../secret.txt"}, ctx)
    assert not r.success
    assert "SecurityError" in r.error or "Path traversal blocked" in r.error

    r = reg.execute("write_file", {"path": "../../escape.txt", "content": "nope"}, ctx)
    assert not r.success
    assert not (ws.parent.parent / "escape.txt").exists()

    # Redundant leading workspace/ or workspace\ prefix is normalized to workspace root (no workspace/workspace/)
    r_norm = reg.execute("write_file", {"path": "workspace/pkg/mod.py", "content": "x = 1\n"}, ctx)
    assert r_norm.success
    assert (ws / "pkg" / "mod.py").exists()
    assert not (ws / "workspace" / "pkg" / "mod.py").exists()
    assert "to pkg/mod.py" in r_norm.output
    assert "normalized from 'workspace/pkg/mod.py'" in r_norm.output

    r_edit_norm = reg.execute("edit_file", {"path": "workspace/pkg/mod.py", "old_str": "x = 1", "new_str": "x = 2"}, ctx)
    assert r_edit_norm.success
    assert "edited pkg/mod.py" in r_edit_norm.output
    assert "normalized from 'workspace/pkg/mod.py'" in r_edit_norm.output

    r_norm_win = reg.execute("read_file", {"path": "workspace\\pkg\\mod.py"}, ctx)
    assert r_norm_win.success
    assert "x = 2" in r_norm_win.output

    # Traversal hidden behind leading workspace/ prefix is STILL blocked!
    r_Sneaky = reg.execute("read_file", {"path": "workspace/../secret.txt"}, ctx)
    assert not r_Sneaky.success
    assert "SecurityError" in r_Sneaky.error or "Path traversal blocked" in r_Sneaky.error

    # Audit log captured events
    events = audit.read_events()
    assert any(e.get("event") == "tool_call" and e.get("tool") == "write_file" for e in events)


def test_shell_safety_allowlist_and_rm_rf_requires_approval(env):
    _, ws, _, _, reg, ctx, approvals_seen = env
    keep_file = ws / "important.txt"
    keep_file.write_text("do not delete", encoding="utf-8")

    # Safe allowlisted command runs without approval
    r = reg.execute("run_shell", {"command": "echo hello_world"}, ctx)
    assert r.success
    assert "hello_world" in r.output
    assert len(approvals_seen) == 0

    # Windows-native mkdir inside workspace is allowed without approval (Unix `mkdir -p` rewriting removed)
    r_mk = reg.execute("run_shell", {"command": r"mkdir nested_dir\sub"}, ctx)
    assert r_mk.success, r_mk.error
    assert (ws / "nested_dir" / "sub").is_dir()
    assert len(approvals_seen) == 0

    # mkdir outside workspace still triggers approval
    r_mk_out = reg.execute("run_shell", {"command": "mkdir ../outside_dir"}, ctx)
    assert not r_mk_out.success
    assert "Approval required" in r_mk_out.error
    assert len(approvals_seen) == 1
    approvals_seen.clear()

    # rm -rf and Windows destructive equivalents all trigger approval and do NOT execute when denied
    for destructive_cmd in (
        "rm -rf important.txt",
        "rmdir /s /q sub",
        "del /f /q important.txt",
        "powershell -Command Remove-Item -Recurse -Force important.txt",
    ):
        before = len(approvals_seen)
        r = reg.execute("run_shell", {"command": destructive_cmd}, ctx)
        assert not r.success, f"Command should not execute without approval: {destructive_cmd}"
        assert "Approval required" in r.error
        assert len(approvals_seen) == before + 1
        assert approvals_seen[-1][0] == "shell"
        assert keep_file.exists()

    # git push also triggers approval
    before = len(approvals_seen)
    r = reg.execute("run_shell", {"command": "git push origin main"}, ctx)
    assert not r.success
    assert len(approvals_seen) == before + 1

    # Outside workspace path triggers approval
    before = len(approvals_seen)
    r = reg.execute("run_shell", {"command": "type ..\\config.yaml"}, ctx)
    assert not r.success
    assert len(approvals_seen) == before + 1


def test_python_exec_success_and_timeout(env):
    _, ws, _, _, reg, ctx, approvals_seen = env
    r = reg.execute("python_exec", {"code": "print(6 * 7)"}, ctx)
    assert r.success
    assert "42" in r.output

    r = reg.execute("python_exec", {"code": "import time; time.sleep(5)", "timeout": 1}, ctx)
    assert not r.success
    assert "timed out" in r.error.lower()

    # Destructive inline python in python_exec triggers approval and does not run when denied
    before = len(approvals_seen)
    r_rm = reg.execute("python_exec", {"code": "import shutil; shutil.rmtree('sub')"}, ctx)
    assert not r_rm.success
    assert "Approval required" in r_rm.error
    assert len(approvals_seen) == before + 1

    # Outside-workspace path in python_exec also triggers approval
    before = len(approvals_seen)
    r_out = reg.execute("python_exec", {"code": "open('../outside.txt').read()"}, ctx)
    assert not r_out.success
    assert "Approval required" in r_out.error
    assert len(approvals_seen) == before + 1


def test_run_shell_blocks_python_inline_and_outside_scripts(env):
    _, ws, _, _, reg, ctx, _ = env
    (ws / "ok.py").write_text("print('WORKSPACE_OK')\n", encoding="utf-8")

    # Running a valid script inside workspace/ succeeds
    r_ok = reg.execute("run_shell", {"command": "python ok.py"}, ctx)
    assert r_ok.success
    assert "WORKSPACE_OK" in r_ok.output

    # Inline python -c / python3 -c are hard-blocked in run_shell
    for cmd in (
        'python -c "import shutil; shutil.rmtree(\'x\')"',
        'python3 -c "print(123)"',
        'python -u -c "print(123)"',
        'echo hi && python -c "print(1)"',
    ):
        r = reg.execute("run_shell", {"command": cmd}, ctx)
        assert not r.success
        assert "Blocked" in r.error and "-c" in r.error

    # Running a Python script outside workspace/ is blocked
    for bad_script in ("python ../escape.py", "python C:\\Windows\\Temp\\outside.py"):
        r = reg.execute("run_shell", {"command": bad_script}, ctx)
        assert not r.success
        assert "Blocked" in r.error


def test_subprocesses_run_with_scrubbed_env_and_workspace_cwd(env, monkeypatch: pytest.MonkeyPatch):
    _, ws, _, _, reg, ctx, _ = env
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-tg-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456789")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-key")
    monkeypatch.setenv("CUSTOM_SECRET_TOKEN", "should-not-leak")

    # 1. python_exec sees workspace cwd and NO secret env vars
    code = (
        "import os, pathlib\n"
        "print('CWD=' + str(pathlib.Path.cwd().resolve()))\n"
        "for k in ('TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID', 'OPENAI_API_KEY', 'CUSTOM_SECRET_TOKEN'):\n"
        "    print(f'{k}={os.environ.get(k, \"MISSING\")}')\n"
    )
    r_py = reg.execute("python_exec", {"code": code}, ctx)
    assert r_py.success, r_py.error
    assert str(ws.resolve()).lower() in r_py.output.lower()
    assert "TELEGRAM_BOT_TOKEN=MISSING" in r_py.output
    assert "TELEGRAM_CHAT_ID=MISSING" in r_py.output
    assert "OPENAI_API_KEY=MISSING" in r_py.output
    assert "CUSTOM_SECRET_TOKEN=MISSING" in r_py.output
    assert "secret-tg-token" not in r_py.output
    assert "sk-secret-key" not in r_py.output

    # 2. run_shell running a workspace script also sees workspace cwd and NO secret env vars
    (ws / "check_env.py").write_text(code, encoding="utf-8")
    r_sh = reg.execute("run_shell", {"command": "python check_env.py"}, ctx)
    assert r_sh.success, r_sh.error
    assert str(ws.resolve()).lower() in r_sh.output.lower()
    assert "TELEGRAM_BOT_TOKEN=MISSING" in r_sh.output
    assert "OPENAI_API_KEY=MISSING" in r_sh.output
    assert "CUSTOM_SECRET_TOKEN=MISSING" in r_sh.output


def test_pytest_rewrite_rootdir_and_pythonpath(tmp_path: Path):
    from autoagent.tools.shell import normalize_pytest_command

    assert normalize_pytest_command("pytest") == "python -m pytest --rootdir=."
    assert normalize_pytest_command("pytest tests/test_a.py -v") == "python -m pytest --rootdir=. tests/test_a.py -v"
    assert normalize_pytest_command("python -m pytest -q") == "python -m pytest --rootdir=. -q"
    assert normalize_pytest_command("pytest --rootdir=sub") == "python -m pytest --rootdir=sub"

    # Put a parent pyproject.toml above workspace/ to verify pytest still uses workspace rootdir + PYTHONPATH!
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths = ['nonexistent_parent']\n", encoding="utf-8")
    ws = tmp_path / "workspace"
    (ws / "mypkg").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    (ws / "mypkg" / "__init__.py").write_text("", encoding="utf-8")
    (ws / "mypkg" / "core.py").write_text("def double(n: int) -> int:\n    return n * 2\n", encoding="utf-8")
    (ws / "tests" / "test_core.py").write_text(
        "from mypkg.core import double\n\ndef test_double():\n    assert double(21) == 42\n",
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp_path / "data")
    reg = build_default_registry(cfg, include_extended=False)
    ctx = ToolContext(config=cfg, safety=SafetyPolicy(cfg, workspace_root=ws), workspace_root=ws)

    res = reg.execute("run_shell", {"command": "pytest"}, ctx)
    assert res.success, f"pytest failed: {res.error}\n{res.output}"
    assert "1 passed" in res.output
    assert str(ws.resolve()).lower() in res.output.lower()


def test_budget_tracker_and_loop_detector():
    fake_time = [0.0]
    bt = BudgetTracker(max_steps=2, max_time_seconds=10.0, max_tokens=100, clock=lambda: fake_time[0])
    bt.check()
    bt.record_step()
    bt.record_tokens(50)
    bt.check()
    bt.record_step()
    with pytest.raises(BudgetExceededError) as exc_info:
        bt.check()
    assert exc_info.value.kind == "step"

    ld = LoopDetector(threshold=3)
    assert ld.record("read_file", {"path": "a.txt"}) == 1
    assert ld.record("read_file", {"path": "a.txt"}) == 2
    with pytest.raises(LoopDetectedError):
        ld.record("read_file", {"path": "a.txt"})
    ld.reset()
    assert ld.record("read_file", {"path": "a.txt"}) == 1


def test_loop_detector_workspace_fingerprint_edit_retest_vs_unchanged_loop(tmp_path: Path):
    """Edit-then-retest must NOT trip; identical call x3 on unchanged workspace MUST trip."""
    from autoagent.safety import compute_workspace_fingerprint

    ws = tmp_path / "ws"
    ws.mkdir()
    code_file = ws / "app.py"
    code_file.write_text("x = 1\n", encoding="utf-8")

    ld = LoopDetector(threshold=3)

    # 1. Edit -> retest x4 must NOT trip because workspace fingerprint changes between calls
    for i in range(4):
        code_file.write_text(f"x = {i}\n" + (" " * i), encoding="utf-8")
        fp = compute_workspace_fingerprint(ws)
        assert ld.record("run_shell", {"command": "pytest"}, workspace_fingerprint=fp) == 1

    # 2. Cache-only writes (.pytest_cache / __pycache__) do NOT change fingerprint -> 3x MUST trip!
    ld.reset()
    cache_dir = ws / ".pytest_cache"
    cache_dir.mkdir()
    fp1 = compute_workspace_fingerprint(ws)
    assert ld.record("run_shell", {"command": "pytest"}, workspace_fingerprint=fp1) == 1

    (cache_dir / "lastfailed").write_text("{}", encoding="utf-8")
    fp2 = compute_workspace_fingerprint(ws)
    assert fp2 == fp1
    assert ld.record("run_shell", {"command": "pytest"}, workspace_fingerprint=fp2) == 2

    (cache_dir / "lastfailed").write_text('{"test": true}', encoding="utf-8")
    fp3 = compute_workspace_fingerprint(ws)
    assert fp3 == fp1
    with pytest.raises(LoopDetectedError):
        ld.record("run_shell", {"command": "pytest"}, workspace_fingerprint=fp3)


def test_active_time_budget_ignores_clock_gaps_and_retries_post_gap_shell_timeout(
    tmp_path: Path, env, monkeypatch: pytest.MonkeyPatch
):
    """Time budget ignores sleep gaps >120s (logging clock_gap_ignored), and run_shell retries once on post-gap timeout."""
    import subprocess
    from autoagent.tools import shell as shell_mod

    # 1. BudgetTracker active-time tracking with gap > 120s
    fake_clock = [0.0]
    gaps_logged: list[float] = []
    bt = BudgetTracker(
        max_steps=10,
        max_time_seconds=100.0,
        max_tokens=1000,
        gap_threshold_seconds=120.0,
        on_clock_gap=gaps_logged.append,
        clock=lambda: fake_clock[0],
    )
    fake_clock[0] = 50.0
    bt.check()
    assert bt.elapsed_seconds == pytest.approx(50.0)

    # Simulate 1000s OS sleep gap -> ignored, NOT counted toward 100s budget!
    fake_clock[0] = 1050.0
    bt.check()
    assert len(gaps_logged) == 1 and gaps_logged[0] == pytest.approx(1000.0)
    assert bt.elapsed_seconds == pytest.approx(50.0)
    assert bt.wall_elapsed_seconds == pytest.approx(1050.0)
    assert bt.ignored_gap_seconds == pytest.approx(1000.0)

    # Another 60s of active time -> 110s > 100s -> budget exceeded
    fake_clock[0] = 1110.0
    with pytest.raises(BudgetExceededError) as exc_info:
        bt.check()
    assert exc_info.value.kind == "time"

    # 2. run_shell post-gap TimeoutExpired retries once and logs clock_gap_ignored
    _, _, _, audit, reg, ctx, _ = env
    wall_times = iter([1000.0, 1600.0, 1600.1, 1600.2])  # 600s jump on attempt 1
    monkeypatch.setattr(shell_mod, "_WALL_CLOCK", lambda: next(wall_times))

    calls = {"n": 0}

    def fake_run(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise subprocess.TimeoutExpired(cmd="echo ok", timeout=60.0)
        return subprocess.CompletedProcess(args="echo ok", returncode=0, stdout="RECOVERED_AFTER_SLEEP\n", stderr="")

    monkeypatch.setattr(shell_mod, "_exec_subprocess", fake_run)
    res = reg.execute("run_shell", {"command": "echo ok"}, ctx)
    assert res.success, res.error
    assert "RECOVERED_AFTER_SLEEP" in res.output
    assert calls["n"] == 2
    assert any(e.get("event") == "clock_gap_ignored" and e.get("retrying") is True for e in audit.read_events())


def test_per_task_type_budget_and_new_token_counting():
    """Token budget counts only new context delta + completion tokens (not cumulative resends), and research gets a higher cap."""
    from autoagent.safety import classify_task_type

    assert classify_task_type("Research LLMs on 8GB VRAM and write report.md using web_search") == "research"
    assert classify_task_type("Create a Python CLI wordstats package with pytest") == "default"

    cfg = AppConfig()
    assert cfg.budgets.research_max_tokens > cfg.budgets.max_tokens

    bt = BudgetTracker(max_steps=20, max_time_seconds=600.0, max_tokens=6000)
    # Turn 1: prompt=2000, completion=300 -> new=2300, cumulative=2300
    assert bt.record_turn_tokens(2000, 300, 2300, prev_prompt_tokens=0) == 2300
    # Turn 2: prompt=3200 (1200 new), completion=250 -> new=1450, cumulative=5750
    assert bt.record_turn_tokens(3200, 250, 3450, prev_prompt_tokens=2000) == 1450
    # Turn 3: prompt=4100 (900 new), completion=200 -> new=1100, cumulative=10050
    assert bt.record_turn_tokens(4100, 200, 4300, prev_prompt_tokens=3200) == 1100

    assert bt.tokens_used == 4850  # Well below 6000!
    assert bt.cumulative_tokens_used == 10050  # Would have exceeded 6000 if counting resends!
    bt.check()  # Must NOT raise BudgetExceededError!


def test_write_file_unescape_only_when_zero_real_newlines(env):
    _, ws, _, _, reg, ctx, _ = env

    # Case 1: Zero real newlines + literal \n sequences -> unescaped into valid multi-line script
    escaped_py = "x = 1\\ny = 2\\nprint(x + y)"
    r1 = reg.execute("write_file", {"path": "escaped.py", "content": escaped_py}, ctx)
    assert r1.success
    written1 = (ws / "escaped.py").read_text(encoding="utf-8")
    assert written1 == "x = 1\ny = 2\nprint(x + y)"

    # Case 2: Already contains real newlines + literal \n inside string literals -> untouched!
    multiline_py = 'a = "hello\\nworld"\nb = "foo\\nbar"\nprint(a, b)\n'
    r2 = reg.execute("write_file", {"path": "multiline.py", "content": multiline_py}, ctx)
    assert r2.success
    written2 = (ws / "multiline.py").read_text(encoding="utf-8")
    assert written2 == multiline_py
    assert '\\n' in written2

    # Case 3: Syntax check applies ONLY to .py files, never to .md/.json/.yaml
    r_md = reg.execute("write_file", {"path": "notes.md", "content": "# Heading\n\nnot valid python: def (((\n"}, ctx)
    assert r_md.success
    assert "SyntaxError" not in r_md.output

    r_bad_py = reg.execute("write_file", {"path": "broken.py", "content": "def broken(:\n    pass\n"}, ctx)
    assert r_bad_py.success
    assert "Python SyntaxError" in r_bad_py.output

    # Case 4: Missing-module import check and circular self-import check on .py files
    r_missing = reg.execute("write_file", {"path": "bad_imp.py", "content": "from definitely_missing_pkg_xyz import foo\n"}, ctx)
    assert r_missing.success
    assert "Python import check failed" in r_missing.output
    assert "definitely_missing_pkg_xyz" in r_missing.output

    (ws / "pkg2").mkdir()
    (ws / "pkg2" / "__init__.py").write_text("", encoding="utf-8")
    r_circ = reg.execute(
        "write_file",
        {"path": "pkg2/mod.py", "content": "from pkg2.mod import helper\ndef helper():\n    return 1\n"},
        ctx,
    )
    assert r_circ.success
    assert "Circular self-import detected" in r_circ.output

    # Valid edit fixing circular import clears warning
    r_fix = reg.execute(
        "edit_file",
        {"path": "pkg2/mod.py", "old_str": "from pkg2.mod import helper\n", "new_str": ""},
        ctx,
    )
    assert r_fix.success
    assert "WARNING:" not in r_fix.output


def test_pip_install_requires_approval_and_routes_to_workspace_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """pip install must require approval, create workspace/.venv on first need, and never install globally."""
    import subprocess
    from autoagent.safety import build_scrubbed_env, workspace_venv_python
    from autoagent.tools import shell as shell_mod

    ws = tmp_path / "workspace"
    ws.mkdir()
    cfg = AppConfig()
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp_path / "data")
    reg = build_default_registry(cfg, include_extended=False)

    # 1. Denied approval -> must NOT create workspace/.venv and must NOT invoke pip
    approval_calls: list[tuple[str, str, str]] = []

    def deny_cb(atype: str, detail: str, reason: str) -> bool:
        approval_calls.append((atype, detail, reason))
        return False

    ctx_deny = ToolContext(
        config=cfg,
        safety=SafetyPolicy(cfg, workspace_root=ws),
        workspace_root=ws,
        approval_callback=deny_cb,
    )
    r_denied = reg.execute("run_shell", {"command": "pip install rich"}, ctx_deny)
    assert not r_denied.success
    assert r_denied.metadata.get("approval_required") is True
    assert r_denied.metadata.get("approved") is False
    assert len(approval_calls) == 1
    assert not (ws / ".venv").exists()

    # 2. Approved -> creates workspace/.venv, rewrites command to workspace/.venv python -m pip install,
    #    sets VIRTUAL_ENV=workspace/.venv and PIP_REQUIRE_VIRTUALENV=1, preserves APPDATA/USERPROFILE
    captured: list[tuple[str, dict[str, str]]] = []
    fake_venv_py = workspace_venv_python(ws)

    def fake_ensure_venv(workspace_root: Path) -> Path:
        fake_venv_py.parent.mkdir(parents=True, exist_ok=True)
        fake_venv_py.write_text("", encoding="utf-8")
        return fake_venv_py

    def fake_exec(exec_command: str, *, cwd: str, env: dict[str, str], timeout: float, data_dir: Path, task_id: str):
        captured.append((exec_command, env))
        return subprocess.CompletedProcess(args=exec_command, returncode=0, stdout="Successfully installed rich", stderr="")

    monkeypatch.setattr(shell_mod, "ensure_workspace_venv", fake_ensure_venv)
    monkeypatch.setattr(shell_mod, "_exec_subprocess", fake_exec)
    monkeypatch.setenv("USERPROFILE", "C:\\Users\\TestUser")
    monkeypatch.setenv("APPDATA", "C:\\Users\\TestUser\\AppData\\Roaming")

    ctx_ok = ToolContext(
        config=cfg,
        safety=SafetyPolicy(cfg, workspace_root=ws),
        workspace_root=ws,
        approval_callback=lambda *_: True,
    )
    r_ok = reg.execute("run_shell", {"command": "pip install --user rich"}, ctx_ok)
    assert r_ok.success
    assert len(captured) == 1
    cmd_ran, env_used = captured[0]
    assert str(fake_venv_py.resolve()) in cmd_ran
    assert "-m pip install rich" in cmd_ran
    assert "--user" not in cmd_ran
    assert env_used.get("VIRTUAL_ENV") == str((ws / ".venv").resolve())
    assert env_used.get("PIP_REQUIRE_VIRTUALENV") == "1"
    assert env_used.get("USERPROFILE") == "C:\\Users\\TestUser"
    assert env_used.get("APPDATA") == "C:\\Users\\TestUser\\AppData\\Roaming"
    assert env_used["PATH"].startswith(str(fake_venv_py.parent.resolve()))
    assert build_scrubbed_env(workspace_root=ws)["VIRTUAL_ENV"] == str((ws / ".venv").resolve())


def test_native_make_dir_move_file_copy_file_and_no_unix_rewrite(env):
    """Native make_dir/move_file/copy_file work cleanly inside workspace, block traversal/overwrite, and shell drops mkdir -p rewrite."""
    from autoagent.tools.shell import normalize_shell_command

    _, ws, _, _, reg, ctx, _ = env

    # Unix mkdir -p is no longer rewritten by shell.py
    assert normalize_shell_command("mkdir -p a/b c/d") == "mkdir -p a/b c/d"

    # 1. make_dir creates nested directories
    r_dir = reg.execute("make_dir", {"path": "downloads_test/images"}, ctx)
    assert r_dir.success
    assert (ws / "downloads_test" / "images").is_dir()

    # 2. move_file into directory target preserves bytes and blocks silent overwrite
    (ws / "downloads_test" / "photo1.jpg").write_text("xphoto1.jpg", encoding="utf-8")
    (ws / "downloads_test" / "PHOTO2.JPG").write_text("xPHOTO2.JPG", encoding="utf-8")
    r_mv1 = reg.execute("move_file", {"src": "downloads_test/photo1.jpg", "dst": "downloads_test/images/"}, ctx)
    assert r_mv1.success
    assert not (ws / "downloads_test" / "photo1.jpg").exists()
    assert (ws / "downloads_test" / "images" / "photo1.jpg").read_text(encoding="utf-8") == "xphoto1.jpg"

    # Moving onto an existing file without overwrite=True fails safely
    (ws / "downloads_test" / "dup.jpg").write_text("other", encoding="utf-8")
    r_mv_clash = reg.execute(
        "move_file",
        {"src": "downloads_test/dup.jpg", "dst": "downloads_test/images/photo1.jpg"},
        ctx,
    )
    assert not r_mv_clash.success
    assert "already exists" in r_mv_clash.error
    assert (ws / "downloads_test" / "images" / "photo1.jpg").read_text(encoding="utf-8") == "xphoto1.jpg"

    # 3. copy_file copies preserving bytes and blocks traversal outside workspace
    r_cp = reg.execute("copy_file", {"src": "downloads_test/PHOTO2.JPG", "dst": "downloads_test/images/"}, ctx)
    assert r_cp.success
    assert (ws / "downloads_test" / "PHOTO2.JPG").exists()
    assert (ws / "downloads_test" / "images" / "PHOTO2.JPG").read_text(encoding="utf-8") == "xPHOTO2.JPG"

    r_escape = reg.execute("move_file", {"src": "downloads_test/PHOTO2.JPG", "dst": "../escaped.jpg"}, ctx)
    assert not r_escape.success
    assert "Path traversal blocked" in r_escape.error


def test_batch_move_files_pairs_glob_no_overwrite_and_sandbox_check(env):
    """Batch move_files supports pair list and case-insensitive glob+dest, blocks traversal, and prevents silent overwrite."""
    _, ws, _, _, reg, ctx, _ = env
    dl = ws / "downloads_test"
    dl.mkdir()
    for name in ("a.txt", "b.txt", "photo1.jpg", "PHOTO2.JPG", "README", "script.py"):
        (dl / name).write_text("x" + name, encoding="utf-8")

    # 1. Glob mode matches both lowercase and uppercase .jpg/.JPG
    r_glob = reg.execute(
        "move_files",
        {"glob_pattern": "downloads_test/*.jpg", "dest_dir": "downloads_test/images"},
        ctx,
    )
    assert r_glob.success, r_glob.error
    assert (dl / "images" / "photo1.jpg").read_text(encoding="utf-8") == "xphoto1.jpg"
    assert (dl / "images" / "PHOTO2.JPG").read_text(encoding="utf-8") == "xPHOTO2.JPG"
    assert not (dl / "photo1.jpg").exists() and not (dl / "PHOTO2.JPG").exists()

    # 2. Pair-list mode moves remaining 4 files in ONE call
    r_pairs = reg.execute(
        "move_files",
        {
            "moves": [
                {"src": "downloads_test/a.txt", "dst": "downloads_test/text/"},
                {"src": "downloads_test/b.txt", "dst": "downloads_test/text/"},
                {"src": "downloads_test/script.py", "dst": "downloads_test/code/"},
                {"src": "downloads_test/README", "dst": "downloads_test/other/"},
            ]
        },
        ctx,
    )
    assert r_pairs.success, r_pairs.error
    assert (dl / "text" / "a.txt").read_text(encoding="utf-8") == "xa.txt"
    assert (dl / "text" / "b.txt").read_text(encoding="utf-8") == "xb.txt"
    assert (dl / "code" / "script.py").read_text(encoding="utf-8") == "xscript.py"
    assert (dl / "other" / "README").read_text(encoding="utf-8") == "xREADME"

    # 3. Atomic no-overwrite & traversal protection: if one pair collides or escapes, NO files in batch move
    (dl / "keep1.txt").write_text("k1", encoding="utf-8")
    (dl / "keep2.txt").write_text("k2", encoding="utf-8")
    r_clash = reg.execute(
        "move_files",
        {
            "moves": [
                {"src": "downloads_test/keep1.txt", "dst": "downloads_test/safe/"},
                {"src": "downloads_test/keep2.txt", "dst": "downloads_test/text/a.txt"},
            ]
        },
        ctx,
    )
    assert not r_clash.success
    assert "already exists" in r_clash.error
    assert (dl / "keep1.txt").exists()  # Atomic: first file was NOT moved either!

    r_esc = reg.execute(
        "move_files",
        {"moves": [{"src": "downloads_test/keep1.txt", "dst": "../outside.txt"}]},
        ctx,
    )
    assert not r_esc.success
    assert "Path traversal blocked" in r_esc.error
