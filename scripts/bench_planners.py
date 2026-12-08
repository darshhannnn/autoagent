"""Benchmark local Ollama models as Planner on a fixed multi-file CLI project prompt.

Usage:
    .venv\\Scripts\\python.exe scripts/bench_planners.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/bench_planners.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rich.console import Console
from rich.table import Table

from autoagent.config import load_config
from autoagent.models import ModelRouter, OllamaClient
from autoagent.planner import Planner, validate_runnable_checks
from autoagent.schemas import Plan

BENCH_PROMPT = (
    "Create a Python project in workspace/wordstats with a module that counts word frequencies "
    "in a text file, a CLI entry point, and pytest tests with at least 5 cases. "
    "Run the tests and make sure they all pass. Write a short README.md."
)
MODELS = ["qwen3:8b", "qwen3.5:latest", "gemma4:latest"]
TOOLS = [
    "write_file",
    "edit_file",
    "read_file",
    "list_dir",
    "run_shell",
    "python_exec",
    "delegate_to_coder",
]


def has_e2e_cli_check(plan: Plan) -> bool:
    """Return True if the plan includes an executable non-pytest Python CLI check with expected output."""
    for chk in plan.runnable_checks:
        cmd = chk.command.strip().lower()
        is_python_cli = ("python " in cmd or cmd.startswith("python")) and "pytest" not in cmd and "-c" not in cmd
        has_output_assert = bool(chk.expected_output_contains and any(s.strip() for s in chk.expected_output_contains))
        if is_python_cli and has_output_assert:
            return True
    return False


def benchmark_model(model_name: str, *, config_path: Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg.ollama.max_retries = 1
    cfg.ollama.request_timeout_seconds = 240.0
    cfg.models.roles["planner"] = [model_name]

    events: list[dict[str, Any]] = []
    client = OllamaClient(cfg)
    router = ModelRouter(cfg, client, audit_callback=events.append)
    planner = Planner(router, tool_names=TOOLS)

    t0 = time.perf_counter()
    try:
        plan, tokens = planner.create_plan(BENCH_PROMPT)
        elapsed = time.perf_counter() - t0
        issues = validate_runnable_checks(plan, BENCH_PROMPT)
        retried = any(e.get("event") == "planner_checks_rejected" for e in events)
        return {
            "model": model_name,
            "status": "ok",
            "latency_s": round(elapsed, 2),
            "tokens": tokens,
            "steps": len(plan.steps),
            "checks": len(plan.runnable_checks),
            "has_cli_check": has_e2e_cli_check(plan),
            "validation_ok": len(issues) == 0,
            "retried": retried,
            "check_cmds": [c.command for c in plan.runnable_checks],
            "plan": plan.model_dump(),
            "issues": issues,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return {
            "model": model_name,
            "status": f"ERR: {type(exc).__name__}: {str(exc)[:80]}",
            "latency_s": round(elapsed, 2),
            "tokens": 0,
            "steps": 0,
            "checks": 0,
            "has_cli_check": False,
            "validation_ok": False,
            "retried": False,
            "check_cmds": [],
            "issues": [str(exc)],
        }
    finally:
        client.close()


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Benchmark local Ollama models as Planner.")
    parser.add_argument("--models", nargs="+", default=MODELS, help="Models to benchmark")
    parser.add_argument("--show-plan", action="store_true", help="Print the full JSON plan for each model")
    args = parser.parse_args()

    os.environ["OLLAMA_MAX_LOADED_MODELS"] = "1"
    cfg_path = ROOT / "config.yaml"
    console = Console()
    rows: list[dict[str, Any]] = []

    for m in args.models:
        console.print(f"[cyan]Benchmarking planner model:[/] [bold]{m}[/] ...")
        row = benchmark_model(m, config_path=cfg_path)
        rows.append(row)
        console.print(
            f"  -> {row['status']} | {row['latency_s']}s | tokens={row['tokens']} | "
            f"steps={row['steps']} | checks={row['checks']} | cli_check={row['has_cli_check']} | "
            f"valid={row['validation_ok']} | retried={row['retried']}"
        )
        if args.show_plan and row.get("plan"):
            console.print(json.dumps(row["plan"], indent=2))

    table = Table(title="Local Planner Benchmark (Fixed wordstats Prompt)")
    table.add_column("Model", style="bold")
    table.add_column("Status")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Checks", justify="right")
    table.add_column("E2E CLI Check")
    table.add_column("Checks Valid")
    table.add_column("Retried")

    for r in rows:
        table.add_row(
            r["model"],
            r["status"],
            f"{r['latency_s']:.2f}",
            str(r["tokens"]),
            str(r["steps"]),
            str(r["checks"]),
            "YES" if r["has_cli_check"] else "NO",
            "YES" if r["validation_ok"] else "NO",
            "YES" if r["retried"] else "NO",
        )
    console.print()
    console.print(table)

    console.print("\n[bold]Generated runnable_checks per model:[/]")
    for r in rows:
        console.print(f"- [bold]{r['model']}[/]: {r['check_cmds']}")
        if r["issues"]:
            console.print(f"  [yellow]Issues:[/] {r['issues']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
