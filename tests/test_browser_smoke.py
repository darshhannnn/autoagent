"""Live Playwright Chromium smoke test exercising navigate, click, type, extract_text, and screenshot."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from autoagent.config import AppConfig
from autoagent.safety import SafetyPolicy
from autoagent.tools import ToolContext, build_default_registry


_HTML_PAGE = """<!doctype html>
<html>
<head><title>autoagent Browser Smoke</title></head>
<body>
  <h1 id="heading">Hello from Playwright</h1>
  <input id="box" type="text" value="" />
  <button id="btn" onclick="document.getElementById('out').innerText = 'Typed: ' + document.getElementById('box').value">Go</button>
  <p id="out">initial</p>
</body>
</html>
"""


def test_live_playwright_browser_smoke(tmp_path: Path):
    """End-to-end smoke test against real headless Chromium via Playwright."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            data = _HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = AppConfig()
    cfg.workspace.root = str(ws)
    cfg.workspace.data_dir = str(tmp_path / "data")
    ctx = ToolContext(
        config=cfg,
        safety=SafetyPolicy(cfg, workspace_root=ws),
        workspace_root=ws,
    )
    reg = build_default_registry(cfg)

    try:
        nav = reg.execute("browser_navigate", {"url": f"http://127.0.0.1:{port}/"}, ctx)
        assert nav.success, f"Navigate failed: {nav.error}"
        assert "autoagent Browser Smoke" in nav.output

        typed = reg.execute("browser_type", {"selector": "#box", "text": "live-ok"}, ctx)
        assert typed.success, typed.error

        clicked = reg.execute("browser_click", {"selector": "#btn"}, ctx)
        assert clicked.success, clicked.error

        extracted = reg.execute("browser_extract_text", {"selector": "#out"}, ctx)
        assert extracted.success, extracted.error
        assert "Typed: live-ok" in extracted.output

        shot = reg.execute("browser_screenshot", {"path": "smoke.png", "full_page": True}, ctx)
        assert shot.success, shot.error
        shot_file = ws / "smoke.png"
        assert shot_file.exists()
        # Verify valid PNG magic header
        assert shot_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        reg.execute("browser_close", {}, ctx)
        server.shutdown()
