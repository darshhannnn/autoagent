"""Phase 5 tests: web_search, fetch_url, browser tools, delegate_to_coder, and real stdio MCP client."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx

from autoagent.config import AppConfig, MCPServerConfig
from autoagent.mcp_client import MCPClientManager
from autoagent.safety import SafetyPolicy
from autoagent.schemas import ModelResponse
from autoagent.tools import ToolContext, ToolRegistry, build_default_registry
from autoagent.tools import browser as browser_mod
from autoagent.tools import web as web_mod


def make_ctx(tmp_path: Path, router: Any = None) -> ToolContext:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    cfg = AppConfig()
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp_path / "data")
    return ToolContext(
        config=cfg,
        safety=SafetyPolicy(cfg, workspace_root=ws),
        workspace_root=ws,
        router=router,
    )


def test_default_registry_includes_all_tools():
    reg = build_default_registry()
    names = set(reg.names())
    expected = {
        "run_shell",
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "search_files",
        "python_exec",
        "web_search",
        "fetch_url",
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_extract_text",
        "browser_screenshot",
        "delegate_to_coder",
    }
    assert expected.issubset(names)

    # Disabling delegate_to_coder via config omits it from the registry
    cfg_no_coder = AppConfig()
    cfg_no_coder.tools.enable_delegate_to_coder = False
    reg_no_coder = build_default_registry(cfg_no_coder)
    assert "delegate_to_coder" not in reg_no_coder.names()
    assert "write_file" in reg_no_coder.names()


def test_web_search_and_fetch_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    ctx = make_ctx(tmp_path)
    reg = build_default_registry()

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query: str, max_results: int = 5):
            return [
                {"title": "Python Docs", "href": "https://docs.python.org", "body": "Official Python docs"},
            ]

    monkeypatch.setattr(web_mod, "DDGS", FakeDDGS)
    r = reg.execute("web_search", {"query": "python", "max_results": 3}, ctx)
    assert r.success
    assert "Python Docs" in r.output
    assert "https://docs.python.org" in r.output

    with respx.mock:
        respx.get("https://example.com/article").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><body><article><h1>Hello World</h1><p>This is a meaningful article body for extraction.</p></article></body></html>",
            )
        )
        r2 = reg.execute("fetch_url", {"url": "https://example.com/article"}, ctx)
        assert r2.success
        assert "Hello World" in r2.output or "meaningful article" in r2.output
        assert "notes.md" in r2.output
        notes_file = ctx.workspace_root / "notes.md"
        assert notes_file.exists()
        notes_text = notes_file.read_text(encoding="utf-8")
        assert "### [S1] Source: https://example.com/article" in notes_text
        assert "- [S1] " in notes_text

        # Binary PDF URLs are rejected cleanly instead of polluting notes.md with raw bytes
        respx.get("https://example.com/doc.pdf").mock(
            return_value=httpx.Response(200, headers={"content-type": "application/pdf"}, text="%PDF-1.7 binary")
        )
        r_pdf = reg.execute("fetch_url", {"url": "https://example.com/doc.pdf"}, ctx)
        assert not r_pdf.success
        assert "pdf" in r_pdf.error.lower()

        # JS-redirect / parked HTML shells with no readable article text are rejected cleanly
        respx.get("https://parked.example.com/lander").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text='<!DOCTYPE html><html><head><script>window.onload=function(){window.location.href="/lander"}</script></head></html>',
            )
        )
        r_js = reg.execute("fetch_url", {"url": "https://parked.example.com/lander"}, ctx)
        assert not r_js.success
        assert "no readable article text" in r_js.error.lower()


def test_fetch_url_allowlist_and_repeated_search_query_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """fetch_url rejects guessed URLs not from web_search/prompt; repeated identical web_search queries are rejected."""
    from autoagent.safety import AuditLogger

    ctx = make_ctx(tmp_path)
    ctx.audit_logger = AuditLogger(tmp_path / "data" / "audit.jsonl", task_id="t_web_guard")
    ctx.task_prompt = "Summarize https://prompt-allowed.example.com/spec and search for more."
    reg = build_default_registry()

    class FakeDDGS:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query: str, max_results: int = 5):
            return [
                {"title": "Guide", "href": "https://search-result.example.com/guide", "body": "Helpful guide."},
            ]

    monkeypatch.setattr(web_mod, "DDGS", FakeDDGS)

    # 1. Guessed URL before searching is rejected
    r_guess = reg.execute("fetch_url", {"url": "https://guessed.example.com/fake"}, ctx)
    assert not r_guess.success
    assert "not returned by web_search" in r_guess.error

    # 2. First search succeeds; repeated identical search query (case/whitespace insensitive) is rejected!
    r_s1 = reg.execute("web_search", {"query": "8GB VRAM LLM guide"}, ctx)
    assert r_s1.success
    r_s2 = reg.execute("web_search", {"query": "  8gb   vram llm guide "}, ctx)
    assert not r_s2.success
    assert "already executed" in r_s2.error and "vary" in r_s2.error.lower()

    # 3. Fetching the search result URL AND the prompt URL both succeed
    with respx.mock:
        html_ok = "<html><body><article><h1>Local LLM Guide</h1><p>" + ("Detailed quantization guidance. " * 20) + "</p></article></body></html>"
        respx.get("https://search-result.example.com/guide").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/html"}, text=html_ok)
        )
        respx.get("https://prompt-allowed.example.com/spec").mock(
            return_value=httpx.Response(200, headers={"content-type": "text/html"}, text=html_ok)
        )
        assert reg.execute("fetch_url", {"url": "https://search-result.example.com/guide"}, ctx).success
        assert reg.execute("fetch_url", {"url": "https://prompt-allowed.example.com/spec"}, ctx).success


def test_browser_tools_mocked_and_sandboxed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    ctx = make_ctx(tmp_path)
    reg = build_default_registry()

    fake_page = MagicMock()
    fake_page.url = "https://example.com"
    fake_page.title.return_value = "Example Domain"
    fake_page.goto.return_value = MagicMock(status=200)
    fake_page.locator.return_value.first.inner_text.return_value = "Example visible text"

    def fake_screenshot(path: str, full_page: bool = False):
        Path(path).write_bytes(b"PNGDATA")

    fake_page.screenshot.side_effect = fake_screenshot

    fake_mgr = MagicMock()
    fake_mgr.get_page.return_value = fake_page
    monkeypatch.setattr(browser_mod, "_BROWSER", fake_mgr)

    assert reg.execute("browser_navigate", {"url": "https://example.com"}, ctx).success
    assert reg.execute("browser_click", {"selector": "a"}, ctx).success
    assert reg.execute("browser_type", {"selector": "input", "text": "hello", "press_enter": True}, ctx).success
    txt = reg.execute("browser_extract_text", {"selector": "body"}, ctx)
    assert txt.success and "Example visible text" in txt.output

    shot = reg.execute("browser_screenshot", {"path": "shots/home.png"}, ctx)
    assert shot.success
    assert (ctx.workspace_root / "shots" / "home.png").exists()

    # Path traversal blocked for screenshot
    bad_shot = reg.execute("browser_screenshot", {"path": "../escape.png"}, ctx)
    assert not bad_shot.success


def test_delegate_to_coder_write_syntax_retry_and_traversal_block(tmp_path: Path):
    seen_prompts: list[str] = []

    class FakeRouter:
        def __init__(self, responses: list[str]):
            self.responses = list(responses)
            self.calls = 0

        def chat(self, role: str, messages: Any, **kwargs: Any):
            assert role == "coder"
            self.calls += 1
            seen_prompts.append(str(messages[-1].get("content", "")))
            return ModelResponse(model="qwen2.5-coder:7b", content=self.responses.pop(0), total_tokens=30)

    # Pre-seed a sibling workspace .py file to verify delegate_to_coder injects it as read-only context
    ctx = make_ctx(tmp_path)
    (ctx.workspace_root / "pkg").mkdir()
    (ctx.workspace_root / "pkg" / "core.py").write_text("def real_count_fn(path: str):\n    return {}\n", encoding="utf-8")

    # 1. Write new file with syntax-error retry on first response
    router = FakeRouter(
        [
            "FILE: calc.py\n```python\ndef add(a, b:\n    return a + b\n```",
            "FILE: calc.py\n```python\ndef add(a, b):\n    return a + b\n```",
        ]
    )
    ctx.router = router
    reg = build_default_registry()
    res = reg.execute("delegate_to_coder", {"task_description": "Create calc.py", "target_files": ["calc.py"]}, ctx)
    assert res.success
    assert router.calls == 2
    assert "def add(a, b):" in (ctx.workspace_root / "calc.py").read_text(encoding="utf-8")
    # Sibling .py context was passed read-only so coder sees exact module/function names!
    assert "pkg/core.py" in seen_prompts[0]
    assert "real_count_fn" in seen_prompts[0]

    # 2. Traversal blocked
    ctx.router = FakeRouter(["=== FILE: ../evil.py ===\nprint('nope')\n=== END FILE ==="])
    res3 = reg.execute("delegate_to_coder", {"task_description": "Bad"}, ctx)
    assert not res3.success
    assert not (ctx.workspace_root.parent / "evil.py").exists()

    # 3. Sentinel multi-file parsing preserves nested ``` fences (tested on parse_coder_files directly)
    from autoagent.tools.coder import parse_coder_files

    sentinel_multi = (
        "=== FILE: pkg/helper.py ===\n"
        "def helper():\n"
        "    return 42\n"
        "=== END FILE ===\n\n"
        "=== FILE: README.md ===\n"
        "# WordStats\n\n"
        "## Usage\n\n"
        "```bash\n"
        "python -m wordstats sample.txt\n"
        "```\n\n"
        "## Tests\n\n"
        "```bash\n"
        "pytest\n"
        "```\n"
        "=== END FILE ===\n"
    )
    parsed_multi = dict(parse_coder_files(sentinel_multi))
    assert "## Usage" in parsed_multi["README.md"]
    assert "## Tests" in parsed_multi["README.md"]
    assert "python -m wordstats sample.txt" in parsed_multi["README.md"]
    assert parsed_multi["pkg/helper.py"].strip() == "def helper():\n    return 42"

    # 3b. delegate_to_coder rejects non-code files (like report.md, README.md, notes.txt)
    ctx.router = FakeRouter(["=== FILE: report.md ===\n# Report\n=== END FILE ==="])
    res_noncode = reg.execute(
        "delegate_to_coder",
        {"task_description": "Write report", "target_files": ["report.md"]},
        ctx,
    )
    assert not res_noncode.success
    assert "only supports code files" in res_noncode.error
    assert "write_file" in res_noncode.error
    assert not (ctx.workspace_root / "report.md").exists()

    # Even without target_files, non-code output from coder is refused
    ctx.router = FakeRouter(["=== FILE: notes.txt ===\nsome prose\n=== END FILE ==="])
    res_noncode2 = reg.execute("delegate_to_coder", {"task_description": "Write notes"}, ctx)
    assert not res_noncode2.success
    assert not (ctx.workspace_root / "notes.txt").exists()

    # 4. Accidental ```python fence inside sentinel block for .py file is stripped (while .md keeps fences)
    wrapped_py = (
        "=== FILE: pkg/wrapped.py ===\n"
        "```python\n"
        "def ok():\n"
        "    return 1\n"
        "```\n"
        "=== END FILE ===\n"
    )
    ctx.router = FakeRouter([wrapped_py])
    res5 = reg.execute("delegate_to_coder", {"task_description": "Write wrapped.py", "target_files": ["pkg/wrapped.py"]}, ctx)
    assert res5.success
    assert "```" not in (ctx.workspace_root / "pkg" / "wrapped.py").read_text(encoding="utf-8")
    assert "def ok():" in (ctx.workspace_root / "pkg" / "wrapped.py").read_text(encoding="utf-8")


def test_mcp_client_real_stdio_server(tmp_path: Path):
    """Spawn a real minimal MCP stdio server using FastMCP and verify tool discovery and execution."""
    server_script = tmp_path / "echo_mcp_server.py"
    server_script.write_text(
        """
try:
    from mcp.server.mcpserver import MCPServer
    mcp = MCPServer("demo-echo")
except ImportError:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("demo-echo")

@mcp.tool()
def reverse_text(text: str) -> str:
    \"\"\"Reverse a string.\"\"\"
    return text[::-1]

if __name__ == "__main__":
    mcp.run(transport="stdio")
""",
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.mcp_servers = {
        "echo": MCPServerConfig(
            transport="stdio",
            command=sys.executable,
            args=[str(server_script)],
        )
    }

    reg = ToolRegistry()
    ctx = make_ctx(tmp_path)
    mgr = MCPClientManager(cfg)
    try:
        tools = mgr.register_tools(reg)
        assert "mcp_echo_reverse_text" in tools
        res = reg.execute("mcp_echo_reverse_text", {"text": "autoagent"}, ctx)
        assert res.success, f"MCP call failed: {res.error}"
        assert res.output == "tnegaotua"
    finally:
        mgr.close()


def test_web_search_handles_relative_urls_uddg_redirects_fallback_and_hard_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fixture test: decode uddg=, fall back past >50% /go/v1/ relative URLs, and error clearly if all backends return relative links."""
    from autoagent.tools import web as web_mod

    # 1. URL resolver decodes uddg= redirects and rejects bare /go/v1/... relative paths
    assert (
        web_mod.resolve_search_result_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fllm-8gb&rut=abc")
        == "https://example.com/llm-8gb"
    )
    assert (
        web_mod.resolve_search_result_url("/l/?uddg=https%3A%2F%2Fsite.org%2Fguide")
        == "https://site.org/guide"
    )
    assert web_mod.resolve_search_result_url("/go/v1/AUF96ZYMnbuBaxmS6AFSSmrQ2vTQPmf") == ""
    assert web_mod.resolve_search_result_url("https://valid.example.com/page") == "https://valid.example.com/page"

    # 2. Primary backend returns >50% /go/v1/ relative URLs -> automatically skips it and uses next backend!
    calls: list[str] = []

    def fake_ddgs_fallback(query: str, limit: int, backend: str):
        calls.append(backend)
        if backend == "bing":
            return [
                {"title": "Bad 1", "href": "/go/v1/AAA111", "body": "x"},
                {"title": "Bad 2", "href": "/go/v1/BBB222", "body": "x"},
                {"title": "Bad 3", "href": "/go/v1/CCC333", "body": "x"},
                {"title": "Ok 1", "href": "https://only-one.example.com", "body": "x"},
            ]
        return [
            {"title": "Redirected", "href": "/l/?uddg=https%3A%2F%2Fdecoded.example.com%2Fa", "body": "snippet a"},
            {"title": "Direct", "href": "https://direct.example.com/b", "body": "snippet b"},
        ]

    monkeypatch.setattr(web_mod, "_query_ddgs_backend", fake_ddgs_fallback)
    monkeypatch.setattr(web_mod, "_fallback_html_search", lambda q, l: [])

    ctx = make_ctx(tmp_path)
    reg = build_default_registry()
    res = reg.execute("web_search", {"query": "local llm 8gb"}, ctx)
    assert res.success, res.error
    assert calls[:2] == ["bing", "yahoo"]
    assert res.metadata["urls"] == ["https://decoded.example.com/a", "https://direct.example.com/b"]
    assert "/go/v1/" not in res.output

    # 3. ALL backends (including HTML fallback) return >50% relative /go/v1/ URLs -> hard error (not silent starvation!)
    monkeypatch.setattr(
        web_mod,
        "_query_ddgs_backend",
        lambda q, l, b: [
            {"title": "Rel 1", "href": "/go/v1/XXX1", "body": "x"},
            {"title": "Rel 2", "href": "/go/v1/XXX2", "body": "x"},
            {"title": "Rel 3", "href": "/go/v1/XXX3", "body": "x"},
        ],
    )
    monkeypatch.setattr(
        web_mod,
        "_fallback_html_search",
        lambda q, l: [{"title": "Rel FB", "href": "/go/v1/YYY", "body": "x"}],
    )
    res_err = reg.execute("web_search", {"query": "another query"}, ctx)
    assert not res_err.success
    assert ">50%" in res_err.error
    assert "not absolute" in res_err.error.lower()
