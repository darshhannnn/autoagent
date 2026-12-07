"""Live integration tests exercising real Ollama models (qwen3:8b) on http://127.0.0.1:11434."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoagent.agent import AutonomousAgent
from autoagent.config import AppConfig, load_config
from autoagent.models import ModelRouter, OllamaClient
from autoagent.planner import Planner
from autoagent.schemas import Plan, TaskStatus
from autoagent.tools import build_default_registry


def _ollama_ready(cfg: AppConfig) -> bool:
    client = OllamaClient(cfg)
    try:
        return client.is_healthy()
    finally:
        client.close()


@pytest.mark.integration
def test_live_fallback_when_planner_model_unavailable():
    """Acceptance test: when primary planner model is unavailable, fallback chain uses qwen3:8b."""
    cfg = load_config(Path("config.yaml"))
    if not _ollama_ready(cfg):
        pytest.skip("Ollama not reachable at 127.0.0.1:11434")

    cfg.ollama.max_retries = 1
    cfg.models.roles["planner"] = ["nonexistent-unavailable-planner:cloud", "qwen3:8b"]

    audit_events: list[dict] = []
    client = OllamaClient(cfg)
    router = ModelRouter(cfg, client, audit_callback=audit_events.append)
    try:
        planner = Planner(router, tool_names=["write_file", "python_exec", "read_file"])
        plan, tokens = planner.create_plan("Write hello.txt containing 'Hello from autoagent' and verify it exists.")
        assert isinstance(plan, Plan)
        assert len(plan.steps) >= 1
        assert len(plan.success_criteria) >= 1
        assert tokens > 0
        # Verify primary failed and fallback qwen3:8b succeeded
        assert any(e.get("model") == "nonexistent-unavailable-planner:cloud" and not e.get("success") for e in audit_events)
        assert any(e.get("model") == "qwen3:8b" and e.get("success") for e in audit_events)
    finally:
        client.close()


@pytest.mark.integration
def test_live_qwen3_end_to_end_tool_execution(tmp_path: Path):
    """Live integration test using qwen3:8b to create and run a Python script in an isolated workspace."""
    cfg = load_config(Path("config.yaml"))
    if not _ollama_ready(cfg):
        pytest.skip("Ollama not reachable at 127.0.0.1:11434")

    cfg.workspace.root = str(tmp_path / "ws")
    cfg.workspace.data_dir = str(tmp_path / "data")
    cfg.ensure_dirs()
    cfg.models.roles["planner"] = ["qwen3:8b"]
    cfg.models.roles["critic"] = ["qwen3:8b"]
    cfg.models.roles["executor"] = ["qwen3:8b"]
    cfg.budgets.max_steps = 12

    agent = AutonomousAgent(cfg, registry=build_default_registry(cfg, include_extended=False))
    try:
        res = agent.run(
            "Create a Python script named sum_demo.py that writes the sum of numbers 1 to 10 (55) to result.txt, "
            "run sum_demo.py, and read result.txt to confirm it contains 55.",
            task_id="live_qwen3_test",
        )
        assert res.status == TaskStatus.DONE, f"Live agent failed: {res.error}"
        assert (cfg.workspace_path / "result.txt").exists()
        assert "55" in (cfg.workspace_path / "result.txt").read_text(encoding="utf-8")
        assert res.report_path and res.report_path.exists()
    finally:
        agent.close()
