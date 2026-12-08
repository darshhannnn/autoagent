"""Web search (DuckDuckGo via ddgs) and URL fetching (httpx + trafilatura) tools."""

from __future__ import annotations

import httpx
import trafilatura
from ddgs import DDGS

from autoagent.schemas import ToolResult
from autoagent.tools import tool


@tool
def web_search(query: str, max_results: int = 5) -> ToolResult:
    """Search the web using DuckDuckGo and return titles, URLs, and snippets.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return (default 5).
    """
    limit = max(1, min(int(max_results), 20))
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=limit))
    except Exception as exc:
        return ToolResult(tool_name="web_search", success=False, error=f"DuckDuckGo search failed: {exc}")

    if not results:
        return ToolResult(tool_name="web_search", success=True, output="No search results found.")

    lines: list[str] = []
    urls: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title") or "(no title)"
        href = (item.get("href") or item.get("url") or "").strip()
        body = item.get("body") or item.get("snippet") or ""
        if href:
            urls.append(href)
        lines.append(f"{idx}. {title}\n   URL: {href}\n   {body}")

    return ToolResult(
        tool_name="web_search",
        success=True,
        output="\n\n".join(lines),
        metadata={"count": len(results), "urls": urls},
    )


@tool
def fetch_url(url: str, max_chars: int = 4000) -> ToolResult:
    """Fetch a URL over HTTP(S) and extract readable text using trafilatura (or raw text for JSON/plain text).

    Args:
        url: The HTTP or HTTPS URL to fetch.
        max_chars: Maximum characters to return to the model (default 4000).
    """
    if not url.startswith(("http://", "https://")):
        return ToolResult(tool_name="fetch_url", success=False, error="URL must start with http:// or https://")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) autoagent/0.1",
        "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
    }
    try:
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=25.0)
        resp.raise_for_status()
    except Exception as exc:
        return ToolResult(tool_name="fetch_url", success=False, error=f"Failed to fetch {url}: {exc}")

    content_type = resp.headers.get("content-type", "").lower()
    raw_text = resp.text

    extracted: str | None = None
    if "html" in content_type or "<html" in raw_text[:500].lower():
        try:
            extracted = trafilatura.extract(raw_text, include_links=True, include_tables=True)
        except Exception:
            extracted = None

    full_text = (extracted or raw_text).strip()
    text = full_text
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"

    return ToolResult(
        tool_name="fetch_url",
        success=True,
        output=text,
        metadata={
            "status_code": resp.status_code,
            "requested_url": url,
            "final_url": str(resp.url),
            "content_type": content_type,
            "full_text": full_text[:30000],
        },
    )
