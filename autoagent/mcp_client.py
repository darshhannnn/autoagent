"""MCP (Model Context Protocol) client loading configured servers and exposing their tools to the executor."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from contextlib import AsyncExitStack
from typing import Any

from autoagent.config import AppConfig, MCPServerConfig
from autoagent.schemas import ToolResult
from autoagent.tools import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)


class MCPClientManager:
    """Connects to MCP servers defined in config.yaml and exposes their tools in ToolRegistry."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="autoagent-mcp-loop", daemon=True)
        self._thread.start()
        self._exit_stack: AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self._closed = False

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_coro(self, coro: Any, timeout: float = 30.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    async def _connect_server(self, name: str, cfg: MCPServerConfig) -> Any:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        if self._exit_stack is None:
            self._exit_stack = AsyncExitStack()

        if cfg.transport == "stdio":
            if not cfg.command:
                raise ValueError(f"MCP server '{name}' missing 'command' for stdio transport")
            merged_env = os.environ.copy()
            merged_env.update(cfg.env or {})
            params = StdioServerParameters(command=cfg.command, args=cfg.args, env=merged_env)
            read_stream, write_stream = await self._exit_stack.enter_async_context(stdio_client(params))
            session = await self._exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            return session
        elif cfg.transport == "sse":
            from mcp.client.sse import sse_client

            if not cfg.url:
                raise ValueError(f"MCP server '{name}' missing 'url' for sse transport")
            read_stream, write_stream = await self._exit_stack.enter_async_context(sse_client(cfg.url))
            session = await self._exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
            return session
        else:
            raise ValueError(f"Unsupported MCP transport '{cfg.transport}' for server '{name}'")

    async def _connect_all_and_list(self) -> list[tuple[str, Any]]:
        discovered: list[tuple[str, Any]] = []
        for server_name, srv_cfg in self.config.mcp_servers.items():
            if not srv_cfg.enabled:
                continue
            try:
                session = await self._connect_server(server_name, srv_cfg)
                self._sessions[server_name] = session
                tools_resp = await session.list_tools()
                for tool_info in tools_resp.tools:
                    discovered.append((server_name, tool_info))
            except Exception as exc:
                logger.warning("Failed to connect to MCP server '%s': %s", server_name, exc)
        return discovered

    async def _call_tool_async(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        session = self._sessions.get(server_name)
        if session is None:
            return ToolResult(
                tool_name=f"mcp_{server_name}_{tool_name}",
                success=False,
                error=f"MCP server '{server_name}' is not connected",
            )
        result = await session.call_tool(tool_name, arguments=arguments)
        texts: list[str] = []
        for item in getattr(result, "content", []) or []:
            if hasattr(item, "text") and item.text is not None:
                texts.append(str(item.text))
            else:
                texts.append(str(item))
        is_error = bool(getattr(result, "isError", False))
        output = "\n".join(texts)
        return ToolResult(
            tool_name=f"mcp_{server_name}_{tool_name}",
            success=not is_error,
            output="" if is_error else output,
            error=output if is_error else "",
            metadata={"mcp_server": server_name, "mcp_tool": tool_name},
        )

    def register_tools(self, registry: ToolRegistry) -> list[str]:
        """Connect to configured MCP servers and register all discovered tools into registry."""
        if not self.config.mcp_servers:
            return []
        discovered = self._run_coro(self._connect_all_and_list(), timeout=45.0)
        registered: list[str] = []

        for server_name, tool_info in discovered:
            remote_name = tool_info.name
            local_name = f"mcp_{server_name}_{remote_name}"
            description = tool_info.description or f"MCP tool '{remote_name}' from server '{server_name}'"
            input_schema = getattr(tool_info, "inputSchema", None) or {
                "type": "object",
                "properties": {},
                "required": [],
            }

            def _make_caller(srv: str, tname: str):
                def _call(**kwargs: Any) -> ToolResult:
                    return self._run_coro(self._call_tool_async(srv, tname, kwargs), timeout=60.0)

                return _call

            spec = ToolSpec(
                name=local_name,
                description=description,
                func=_make_caller(server_name, remote_name),
                parameters_schema=input_schema,
                accepts_context=False,
                requires_approval=False,
                source=f"mcp:{server_name}",
            )
            registry.register_spec(spec)
            registered.append(local_name)
        return registered

    async def _close_async(self) -> None:
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                logger.debug("Error closing MCP exit stack: %s", exc)
            self._exit_stack = None
        self._sessions.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._run_coro(self._close_async(), timeout=10.0)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        try:
            self._loop.close()
        except Exception:
            pass
