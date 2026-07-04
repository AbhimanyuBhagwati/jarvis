"""Mount external MCP servers as native tools.

Each configured server runs as a stdio subprocess managed by the MCP SDK on
a background asyncio thread. Its tools land in the same registry as native
@tool functions, prefixed with the server name (e.g. fetch_fetch), so the
agent loop doesn't know or care which kind it is calling.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import Config
from .tools import REGISTRY, Tool

# Servers sometimes leak non-protocol output onto stdout (installer noise,
# stray prints); the SDK already skips those lines, so don't spam the CLI
# with a traceback for each one.
logging.getLogger("mcp.client.stdio").setLevel(logging.CRITICAL)


class MCPManager:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.sessions: dict[str, ClientSession] = {}

    async def _run(self, name: str, params: StdioServerParameters, ready, tools_out, errors):
        """Long-lived task holding the server connection open."""
        log_dir = Path(Config.load().data_dir).expanduser() / "mcp"
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(log_dir / f"{name}.log", "a") as errlog:
                await self._connect(name, params, ready, tools_out, errlog)
        except Exception as e:
            errors.append(e)
            ready.set()

    async def _connect(self, name, params, ready, tools_out, errlog):
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                self.sessions[name] = session
                tools_out.extend(listed.tools)
                ready.set()
                await asyncio.Event().wait()  # hold open until process exit

    def mount(
        self,
        name: str,
        command: str,
        args: list[str],
        env: dict | None,
        confirm: bool,
        confirm_tools: list[str] = (),
    ) -> int:
        params = StdioServerParameters(command=command, args=args, env=env)
        ready = threading.Event()
        tools_out: list[Any] = []
        errors: list[Exception] = []
        asyncio.run_coroutine_threadsafe(
            self._run(name, params, ready, tools_out, errors), self.loop
        )
        if not ready.wait(timeout=60):
            raise RuntimeError(f"'{name}' timed out during startup")
        if errors:
            raise RuntimeError(f"'{name}' failed to start: {errors[0]}")
        for t in tools_out:
            self._register(name, t, confirm or t.name in confirm_tools)
        return len(tools_out)

    def _register(self, server: str, t: Any, confirm: bool) -> None:
        full_name = t.name if t.name.startswith(server) else f"{server}_{t.name}"

        def call(**kwargs: Any) -> str:
            future = asyncio.run_coroutine_threadsafe(
                self.sessions[server].call_tool(t.name, kwargs), self.loop
            )
            result = future.result(timeout=120)
            texts = [c.text for c in result.content if getattr(c, "text", None)]
            out = "\n".join(texts) or "(no text content)"
            if getattr(result, "isError", False):
                return f"Error from {t.name}: {out}"
            return out

        REGISTRY[full_name] = Tool(
            fn=call,
            name=full_name,
            description=t.description or full_name,
            parameters=t.inputSchema or {"type": "object", "properties": {}},
            arg_types={},
            requires_confirmation=confirm,
        )


_manager: MCPManager | None = None


def mount_configured_servers(config: Config) -> list[str]:
    """Start every server in [mcp_servers.*] config. Returns status lines;
    a failing server never blocks the assistant."""
    global _manager
    lines: list[str] = []
    if not config.mcp_servers:
        return lines
    if _manager is None:
        _manager = MCPManager()
    for name, spec in config.mcp_servers.items():
        try:
            count = _manager.mount(
                name,
                spec["command"],
                list(spec.get("args", [])),
                spec.get("env"),
                bool(spec.get("confirm", False)),
                list(spec.get("confirm_tools", [])),
            )
            lines.append(f"mcp: {name} mounted ({count} tools)")
        except Exception as e:
            lines.append(f"mcp: {name} unavailable — {e}")
    return lines
