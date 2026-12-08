"""Phase 1 tests: config loading, Ollama client wrapper, JSON repair, and ModelRouter fallback chains."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from autoagent.config import AppConfig, load_config
from autoagent.models import (
    DisallowedModelError,
    MalformedOutputError,
    ModelAuthError,
    ModelExhaustedError,
    ModelRouter,
    OllamaClient,
    OllamaConnectionError,
    parse_tool_calls,
    repair_json,
    strip_thinking,
)
from autoagent.schemas import Plan


def test_load_default_config():
    cfg = load_config(Path("config.yaml"))
    assert cfg.ollama.base_url == "http://127.0.0.1:11434"
    assert cfg.ollama.max_loaded_models == 1
    assert cfg.models.roles["planner"][:2] == ["gemma4:latest", "qwen3:8b"]
    assert cfg.models.roles["critic"][:2] == ["qwen3:8b", "qwen3.5:latest"]
    assert cfg.models.roles["executor"][:2] == ["gemma4:latest", "qwen3:8b"]
    assert cfg.models.roles["planner"][-1].endswith("-cloud") or cfg.models.roles["planner"][-1].endswith(":cloud")
    assert cfg.models.roles["coder"][0] == "qwen2.5-coder:7b"
    assert cfg.models.roles["summarizer"] == ["gemma3:1b-it-qat"]
    assert "gpt-oss:20b" in cfg.models.avoid_models
    assert cfg.budgets.max_time_seconds == 1200.0
    assert cfg.budgets.max_steps == 25
    assert cfg.tools.enable_delegate_to_coder is True


def test_config_normalizes_localhost(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("ollama:\n  base_url: 'http://localhost:11434/'\n", encoding="utf-8")
    cfg = load_config(cfg_file)
    assert cfg.ollama.base_url == "http://127.0.0.1:11434"


def test_strip_thinking_and_repair_json():
    raw = '<think>let me plan...</think>\n```json\n{"goal": "test", "items": [1, 2,],}\n```'
    assert strip_thinking(raw).startswith("```json")
    parsed = repair_json(raw)
    assert parsed == {"goal": "test", "items": [1, 2]}

    wrapped = 'Sure! Here is the JSON: {"a": 1, "b": {"c": true}} hope that helps.'
    assert repair_json(wrapped) == {"a": 1, "b": {"c": True}}

    with pytest.raises(MalformedOutputError):
        repair_json("not json at all")


def test_parse_tool_calls_repairs_json_string_args():
    msg = {
        "tool_calls": [
            {
                "id": "tc1",
                "function": {
                    "name": "write_file",
                    "arguments": '{"path": "a.txt", "content": "hi",}',
                },
            }
        ]
    }
    calls = parse_tool_calls(msg)
    assert len(calls) == 1
    assert calls[0].name == "write_file"
    assert calls[0].arguments == {"path": "a.txt", "content": "hi"}


def test_disallowed_model_rejected():
    cfg = AppConfig()
    client = OllamaClient(cfg)
    with pytest.raises(DisallowedModelError):
        client.chat("gpt-oss:20b", [{"role": "user", "content": "hi"}])
    client.close()


@respx.mock
def test_router_fallback_on_cloud_auth_error():
    cfg = AppConfig()
    cfg.ollama.max_retries = 2
    cfg.ollama.retry_backoff_seconds = 0.01

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if model == "gpt-oss:120b-cloud":
            return httpx.Response(401, json={"error": "unauthorized: sign in required"})
        if model == "nemotron-3-super:cloud":
            return httpx.Response(404, json={"error": "model not found"})
        if model == "qwen3:8b":
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "ok from local"},
                    "prompt_eval_count": 10,
                    "eval_count": 5,
                },
            )
        return httpx.Response(500)

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    audit_events: list[dict] = []
    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client, audit_callback=audit_events.append)

    resp = router.chat("planner", [{"role": "user", "content": "plan this"}])
    assert resp.model == "qwen3:8b"
    assert resp.content == "ok from local"
    assert resp.total_tokens == 15
    assert len(audit_events) == 4  # circuit_breaker_opened + 3 model_calls
    assert any(e.get("event") == "circuit_breaker_opened" and e.get("model") == "gpt-oss:120b-cloud" for e in audit_events)
    assert any(e.get("error_type") == "ModelAuthError" for e in audit_events)
    client.close()


@respx.mock
def test_circuit_breaker_skips_402_cloud_model_for_30_minutes_and_logs_load_duration():
    cfg = AppConfig()
    cfg.models.roles["planner"] = ["gpt-oss:120b-cloud", "gemma4:latest"]
    cfg.models.roles["executor"] = ["qwen3:8b"]
    hits: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        hits[model] = hits.get(model, 0) + 1
        if model == "gpt-oss:120b-cloud":
            return httpx.Response(402, json={"error": "Add usage credits"})
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": f"ok:{model}"},
                "load_duration": 12_500_000_000,  # 12.5s in ns
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    now = [100.0]
    audit_events: list[dict] = []
    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client, audit_callback=audit_events.append, circuit_breaker_seconds=1800.0, clock=lambda: now[0])

    # Call 1: hits cloud (402 -> trips breaker once), falls back to gemma4:latest
    r1 = router.chat("planner", [{"role": "user", "content": "p1"}])
    assert r1.model == "gemma4:latest"
    assert r1.load_duration_ms == 12500.0
    assert hits["gpt-oss:120b-cloud"] == 1

    # Call 2 (5 minutes later): cloud model is skipped with ZERO HTTP requests!
    now[0] += 300.0
    r2 = router.chat("planner", [{"role": "user", "content": "p2"}])
    assert r2.model == "gemma4:latest"
    assert hits["gpt-oss:120b-cloud"] == 1  # Still 1!

    # Call 3 on different model logs model_swapped=True & swapped_from="gemma4:latest"
    r3 = router.chat("executor", [{"role": "user", "content": "e1"}])
    assert r3.model == "qwen3:8b"
    swap_events = [e for e in audit_events if e.get("event") == "model_call" and e.get("model") == "qwen3:8b"]
    assert swap_events[0]["model_swapped"] is True
    assert swap_events[0]["swapped_from"] == "gemma4:latest"
    assert swap_events[0]["load_duration_ms"] == 12500.0

    # Breaker opened event was logged ONCE, not per call
    breaker_events = [e for e in audit_events if e.get("event") == "circuit_breaker_opened"]
    assert len(breaker_events) == 1

    # After 30+ minutes, circuit resets and tries cloud again
    now[0] += 1600.0
    router.chat("planner", [{"role": "user", "content": "p3"}])
    assert hits["gpt-oss:120b-cloud"] == 2
    client.close()


@respx.mock
def test_router_retries_on_connection_error_then_succeeds():
    cfg = AppConfig()
    cfg.ollama.max_retries = 3
    cfg.ollama.retry_backoff_seconds = 0.01
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] < 3:
            raise httpx.ConnectError("Connection refused")
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "recovered"}, "prompt_eval_count": 5, "eval_count": 3},
        )

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    sleeps: list[float] = []
    client = OllamaClient(cfg, sleep_fn=sleeps.append)
    resp = client.chat("qwen3:8b", [{"role": "user", "content": "ping"}])
    assert resp.content == "recovered"
    assert calls["count"] == 3
    assert len(sleeps) == 2
    client.close()


@respx.mock
def test_router_structured_output_repair_and_fallback():
    cfg = AppConfig()
    cfg.ollama.max_retries = 1
    cfg.ollama.retry_backoff_seconds = 0.01
    attempts: list[str] = []

    valid_plan = {
        "goal": "Create file",
        "success_criteria": ["File hello.txt exists"],
        "steps": [{"id": 1, "description": "Write hello.txt", "expected_output": "hello.txt created"}],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        attempts.append(model)
        if model == "gpt-oss:120b-cloud":
            # Always returns malformed JSON -> should retry once then fall back
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "broken {json"}})
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": json.dumps(valid_plan)}},
        )

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client)
    plan, resp = router.chat_structured("planner", [{"role": "user", "content": "make plan"}], Plan)
    assert isinstance(plan, Plan)
    assert resp.model == "nemotron-3-super:cloud"
    assert attempts == ["gpt-oss:120b-cloud", "gpt-oss:120b-cloud", "nemotron-3-super:cloud"]
    client.close()


@respx.mock
def test_router_malformed_tool_call_retry_and_fallback():
    cfg = AppConfig()
    cfg.ollama.max_retries = 1
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        attempts.append(model)
        if model == "qwen3:8b":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "read_file", "arguments": "{bad json"}}],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "x.txt"}}}],
                }
            },
        )

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client)
    resp = router.chat("executor", [{"role": "user", "content": "read x.txt"}])
    assert resp.model == "gpt-oss:20b-cloud"
    assert resp.tool_calls[0].arguments == {"path": "x.txt"}
    assert attempts == ["qwen3:8b", "qwen3:8b", "gpt-oss:20b-cloud"]
    client.close()


@respx.mock
def test_router_exhausted_raises():
    cfg = AppConfig()
    cfg.ollama.max_retries = 1
    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=httpx.ConnectError("down"))

    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client)
    with pytest.raises(ModelExhaustedError):
        router.chat("summarizer", [{"role": "user", "content": "hi"}])
    client.close()


@respx.mock
def test_think_false_applies_to_planner_and_critic_and_schema_is_slim():
    from autoagent.models import format_compact_schema
    from autoagent.schemas import VerificationResult

    cfg = AppConfig()
    cfg.models.roles["planner"] = ["qwen3:8b"]
    cfg.models.roles["critic"] = ["qwen3:8b"]
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            content = json.dumps(
                {"goal": "g", "success_criteria": ["c"], "steps": [{"id": 1, "description": "s"}]}
            )
        else:
            content = json.dumps({"passed": True, "summary": "ok"})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    respx.post("http://127.0.0.1:11434/api/chat").mock(side_effect=handler)

    client = OllamaClient(cfg, sleep_fn=lambda _: None)
    router = ModelRouter(cfg, client)
    router.chat_structured("planner", [{"role": "user", "content": "plan"}], Plan)
    router.chat_structured("critic", [{"role": "user", "content": "verify"}], VerificationResult)
    client.close()

    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("think") is False
    assert seen_payloads[1].get("think") is False
    # Verify slim schema strips noisy "title" metadata and is smaller than raw indented schema
    raw_len = len(json.dumps(Plan.model_json_schema(), indent=2))
    slim_str = format_compact_schema(Plan)
    assert '"title"' not in slim_str
    assert len(slim_str) < raw_len * 0.7
