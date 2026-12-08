"""Benchmark local Ollama models as Executor on a fixed multi-step tool-calling task.

Task (identical fixed 3-step plan for every model):
  1. Create `math_helper.py` with `multiply(a, b) -> a * b`.
  2. Run `python buggy.py` (pre-seeded with a deliberate NameError `mult` instead of `multiply`) and fix it.
  3. Re-run `python buggy.py` and confirm stdout contains `RESULT=42`.

Usage:
    .venv\\Scripts\\python.exe scripts/bench_executors.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.table import Table

from autoagent.config import load_config
from autoagent.executor import Executor
from autoagent.models import ModelRouter, OllamaClient
from autoagent.safety import BudgetTracker, LoopDetector, SafetyPolicy
from autoagent.schemas import Plan, PlanStep, RunnableCheck
from autoagent.tools import ToolContext, build_default_registry

MODELS = ["qwen3:8b", "gemma4:latest", "qwen2.5-coder:7b"]

BUGGY_PY = """from math_helper import multiply

def main():
    # Deliberate NameError bug: calls `mult` instead of `multiply`
    print(f"RESULT={mult(6, 7)}")

if __name__ == "__main__":
    main()
"""

FIXED_PLAN = Plan(
    goal="Create math_helper.py, run buggy.py, fix the deliberate error, and confirm RESULT=42.",
    success_criteria=[
        "math_helper.py exists and defines multiply(a, b)",
        "python buggy.py exits 0 and prints RESULT=42",
    ],
    steps=[
        PlanStep(
            id=1,
            description="Create math_helper.py with a function multiply(a, b) that returns a * b.",
            expected_output="math_helper.py written.",
            tools_hint=["write_file"],
        ),
        PlanStep(
            id=2,
            description="Run `python buggy.py`, observe the error, and fix buggy.py so it prints RESULT=42.",
            expected_output="buggy.py fixed and outputs RESULT=42.",
            tools_hint=["run_shell", "edit_file", "write_file"],
        ),
        PlanStep(
            id=3,
            description="Run `python buggy.py` to confirm it exits 0 and prints RESULT=42.",
            expected_output="RESULT=42",
            tools_hint=["run_shell"],
        ),
    ],
    runnable_checks=[
        RunnableCheck(
            criterion="python buggy.py exits 0 and prints RESULT=42",
            command="python buggy.py",
            expected_exit_code=0,
            expected_output_contains=["RESULT=42"],
        )
    ],
)


def verify_workspace(ws: Path) -> tuple[bool, str]:
    if not (ws / "math_helper.py").exists():
        return False, "math_helper.py missing"
    proc = subprocess.run(
        [sys.executable, "buggy.py"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    ok = proc.returncode == 0 and "RESULT=42" in proc.stdout
    return ok, f"exit={proc.returncode} out={out[:120]!r}"


def benchmark_executor(model_name: str, *, config_path: Path) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_exec_{model_name.replace(':', '_')}_"))
    ws = tmp / "ws"
    ws.mkdir()
    (ws / "buggy.py").write_text(BUGGY_PY, encoding="utf-8")

    cfg = load_config(config_path)
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp / "data")
    cfg.ollama.max_retries = 1
    cfg.ollama.request_timeout_seconds = 180.0
    cfg.models.roles["executor"] = [model_name]

    events: list[dict[str, Any]] = []
    client = OllamaClient(cfg)
    router = ModelRouter(cfg, client, audit_callback=events.append)
    # Use core tools only (no delegate_to_coder) so we benchmark the executor model itself
    registry = build_default_registry(cfg, include_extended=False)
    safety = SafetyPolicy(cfg, workspace_root=ws)
    ctx = ToolContext(config=cfg, safety=safety, workspace_root=ws, router=router)
    budget = BudgetTracker(max_steps=15, max_time_seconds=240.0, max_tokens=60000)
    loop_detector = LoopDetector(threshold=3)
    executor = Executor(router, registry, max_turns_per_step=8)

    t0 = time.perf_counter()
    prior_results: list[dict[str, Any]] = []
    step_errors: list[str] = []
    total_tool_calls = 0

    try:
        for step in FIXED_PLAN.steps:
            outcome = executor.execute_step(
                task_prompt=FIXED_PLAN.goal,
                plan=FIXED_PLAN,
                step=step,
                prior_results=prior_results,
                ctx=ctx,
                budget=budget,
                loop_detector=loop_detector,
            )
            total_tool_calls += len(outcome.tool_calls)
            prior_results.append(
                {
                    "step_id": step.id,
                    "description": step.description,
                    "status": "done" if outcome.success else "failed",
                    "summary": outcome.summary,
                    "error": outcome.error,
                }
            )
            if not outcome.success:
                step_errors.append(f"step{step.id}: {outcome.error[:80]}")
                break
        elapsed = time.perf_counter() - t0
        ok, detail = verify_workspace(ws)
        load_ms = sum(float(e.get("load_duration_ms", 0.0)) for e in events if e.get("event") == "model_call")
        return {
            "model": model_name,
            "success": ok,
            "steps": budget.steps_taken,
            "tool_calls": total_tool_calls,
            "time_s": round(elapsed, 2),
            "load_s": round(load_ms / 1000.0, 2),
            "tokens": budget.tokens_used,
            "detail": detail if ok else ("; ".join(step_errors) or detail),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "model": model_name,
            "success": False,
            "steps": budget.steps_taken,
            "tool_calls": total_tool_calls,
            "time_s": round(elapsed, 2),
            "load_s": 0.0,
            "tokens": budget.tokens_used,
            "detail": f"{type(exc).__name__}: {str(exc)[:100]}",
        }
    finally:
        client.close()


def main() -> int:
    os.environ["OLLAMA_MAX_LOADED_MODELS"] = "1"
    cfg_path = ROOT / "config.yaml"
    console = Console()
    rows: list[dict[str, Any]] = []

    for m in MODELS:
        console.print(f"[cyan]Benchmarking executor model:[/] [bold]{m}[/] ...")
        row = benchmark_executor(m, config_path=cfg_path)
        rows.append(row)
        console.print(
            f"  -> success={row['success']} | steps={row['steps']} | calls={row['tool_calls']} | "
            f"time={row['time_s']}s (load={row['load_s']}s) | {row['detail']}"
        )

    table = Table(title="Local Executor Benchmark (Create File + Run + Fix Deliberate Bug)")
    table.add_column("Model", style="bold")
    table.add_column("Success")
    table.add_column("Steps", justify="right")
    table.add_column("Tool Calls", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Load (s)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Outcome")

    for r in rows:
        table.add_row(
            r["model"],
            "PASS" if r["success"] else "FAIL",
            str(r["steps"]),
            str(r["tool_calls"]),
            f"{r['time_s']:.2f}",
            f"{r['load_s']:.2f}",
            str(r["tokens"]),
            r["detail"][:60],
        )
    console.print()
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
