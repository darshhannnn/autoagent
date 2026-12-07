"""Playwright browser automation tools (navigate, click, type, extract_text, screenshot)."""

from __future__ import annotations

import threading
from typing import Any

from autoagent.schemas import ToolResult
from autoagent.tools import ToolContext, tool


class BrowserManager:
    """Lazy-initialized Playwright Chromium controller."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None

    def get_page(self) -> Any:
        with self._lock:
            if self._page is not None and not self._page.is_closed():
                return self._page
            from playwright.sync_api import sync_playwright

            if self._pw is None:
                self._pw = sync_playwright().start()
            if self._browser is None:
                self._browser = self._pw.chromium.launch(headless=True)
            context = self._browser.new_context(viewport={"width": 1280, "height": 800})
            self._page = context.new_page()
            self._page.set_default_timeout(20_000)
            return self._page

    def close(self) -> None:
        with self._lock:
            for obj in (self._page, self._browser, self._pw):
                if obj is None:
                    continue
                try:
                    if hasattr(obj, "close"):
                        obj.close()
                    elif hasattr(obj, "stop"):
                        obj.stop()
                except Exception:
                    pass
            self._page = None
            self._browser = None
            self._pw = None


_BROWSER = BrowserManager()


def get_browser_manager() -> BrowserManager:
    return _BROWSER


@tool
def browser_navigate(url: str, wait_until: str = "domcontentloaded") -> ToolResult:
    """Open a URL in a headless Chromium browser via Playwright.

    Args:
        url: The URL to navigate to.
        wait_until: Playwright load state ('load', 'domcontentloaded', or 'networkidle').
    """
    try:
        page = _BROWSER.get_page()
        resp = page.goto(url, wait_until=wait_until)
        title = page.title()
        status = resp.status if resp else None
        return ToolResult(
            tool_name="browser_navigate",
            success=True,
            output=f"Navigated to {page.url} (title: {title!r}, status: {status})",
            metadata={"url": page.url, "title": title, "status": status},
        )
    except Exception as exc:
        return ToolResult(tool_name="browser_navigate", success=False, error=f"Browser navigate failed: {exc}")


@tool
def browser_click(selector: str) -> ToolResult:
    """Click an element matching a CSS or Playwright selector on the current browser page.

    Args:
        selector: CSS or text selector for the element to click.
    """
    try:
        page = _BROWSER.get_page()
        page.click(selector)
        return ToolResult(tool_name="browser_click", success=True, output=f"Clicked '{selector}' (url: {page.url})")
    except Exception as exc:
        return ToolResult(tool_name="browser_click", success=False, error=f"Browser click failed: {exc}")


@tool
def browser_type(selector: str, text: str, press_enter: bool = False) -> ToolResult:
    """Fill/type text into an input element on the current browser page.

    Args:
        selector: CSS selector for the input field.
        text: Text to enter.
        press_enter: Whether to press Enter after typing.
    """
    try:
        page = _BROWSER.get_page()
        page.fill(selector, text)
        if press_enter:
            page.press(selector, "Enter")
        return ToolResult(tool_name="browser_type", success=True, output=f"Typed into '{selector}'")
    except Exception as exc:
        return ToolResult(tool_name="browser_type", success=False, error=f"Browser type failed: {exc}")


@tool
def browser_extract_text(selector: str = "body", max_chars: int = 8000) -> ToolResult:
    """Extract visible text from an element (default 'body') on the current browser page.

    Args:
        selector: CSS selector to extract text from.
        max_chars: Maximum characters to return.
    """
    try:
        page = _BROWSER.get_page()
        text = page.locator(selector).first.inner_text()
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
        return ToolResult(tool_name="browser_extract_text", success=True, output=text)
    except Exception as exc:
        return ToolResult(tool_name="browser_extract_text", success=False, error=f"Browser extract failed: {exc}")


@tool
def browser_screenshot(path: str = "screenshot.png", full_page: bool = False, ctx: ToolContext | None = None) -> ToolResult:
    """Take a screenshot of the current browser page and save it inside the workspace.

    Args:
        path: Relative output file path inside the workspace (e.g. 'page.png').
        full_page: Capture the full scrollable page if true.
    """
    assert ctx is not None
    try:
        target = ctx.safety.resolve_workspace_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        page = _BROWSER.get_page()
        page.screenshot(path=str(target), full_page=full_page)
        ctx.record_file_changed(target)
        return ToolResult(
            tool_name="browser_screenshot",
            success=True,
            output=f"Saved screenshot to {path}",
            files_changed=[str(target.relative_to(ctx.workspace_root))],
        )
    except Exception as exc:
        return ToolResult(tool_name="browser_screenshot", success=False, error=f"Browser screenshot failed: {exc}")


@tool
def browser_close() -> ToolResult:
    """Close the active headless Playwright browser session."""
    _BROWSER.close()
    return ToolResult(tool_name="browser_close", success=True, output="Browser session closed.")
