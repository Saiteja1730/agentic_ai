"""MCP client backend.

Tools live in a separate MCP server process. This client discovers them, checks
that what the server advertises matches the local catalog, and dispatches calls
through the same validation, retry and timeout contract as the in-process
backend.
"""
from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel

from app.config.settings import get_settings
from app.tools.catalog import TOOL_SPECS
from app.tools.context import ToolContext
from app.tools.errors import ToolError, ToolErrorCode
from app.tools.spec import ToolRegistry, ToolSpec
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class MCPToolBackend(ToolRegistry):
    """A ToolRegistry whose handlers call tools on an MCP server."""

    def __init__(self, command: str | None = None, args: list[str] | None = None) -> None:
        specs: list[ToolSpec] = []
        for spec in TOOL_SPECS.values():
            specs.append(
                ToolSpec(
                    name=spec.name,
                    description=spec.description,
                    args_model=spec.args_model,
                    handler=self._bind(spec.name),
                    timeout_s=spec.timeout_s,
                    max_retries=spec.max_retries,
                    result_cap_bytes=spec.result_cap_bytes,
                    side_effects=spec.side_effects,
                    hidden_args=spec.hidden_args,
                    empty_is_error=spec.empty_is_error,
                )
            )
        super().__init__(specs)
        self._command = command or sys.executable
        self._args = args or ["-m", "app.mcp_server.server"]
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self.server_tools: dict[str, dict[str, Any]] = {}
        self.parity_ok: bool = False

    # ------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        if self._session is not None:
            return
        params = StdioServerParameters(
            command=self._command,
            args=self._args,
            env={**os.environ},
            cwd=os.getcwd(),
        )
        stack = AsyncExitStack()
        read, write = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._stack = stack
        self._session = session
        await self._load_and_verify_tools()

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._session = None

    # ----------------------------------------------------------------- parity
    async def _load_and_verify_tools(self) -> None:
        assert self._session is not None
        listing = await self._session.list_tools()
        self.server_tools = {
            tool.name: {
                "schema": getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {}) or {},
                "description": getattr(tool, "description", "") or "",
            }
            for tool in listing.tools
        }
        problems: list[str] = []
        missing = set(TOOL_SPECS) - set(self.server_tools)
        extra = set(self.server_tools) - set(TOOL_SPECS)
        if missing:
            problems.append(f"server is missing {sorted(missing)}")
        if extra:
            problems.append(f"server advertises unknown tools {sorted(extra)}")
        for name, spec in TOOL_SPECS.items():
            schema = self.server_tools.get(name, {}).get("schema") or {}
            server_props = set((schema.get("properties") or {}))
            local_props = set(spec.args_model.model_fields)
            if server_props != local_props | set(spec.hidden_args):
                problems.append(
                    f"{name}: server args {sorted(server_props)} != catalog {sorted(local_props | set(spec.hidden_args))}"
                )
        self.parity_ok = not problems
        if problems:
            raise RuntimeError("MCP tool parity check failed: " + "; ".join(problems))
        logger.info("MCP tool parity ok for %d tools", len(TOOL_SPECS))

    # --------------------------------------------------------------- dispatch
    def _bind(self, name: str):
        async def _handler(args: BaseModel, ctx: ToolContext) -> Any:
            return await self._call(name, args, ctx)

        return _handler

    async def _call(self, name: str, args: BaseModel, ctx: ToolContext) -> Any:
        if self._session is None:
            raise ToolError(ToolErrorCode.INTERNAL, "MCP session is not open.", retryable=False)
        payload = args.model_dump(mode="json")
        for hidden in TOOL_SPECS[name].hidden_args:
            payload[hidden] = getattr(ctx, hidden, "") or ""
        response = await self._session.call_tool(name, payload)
        text = ""
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", "") == "text":
                text = block.text
                break
        if not text:
            raise ToolError(
                ToolErrorCode.INTERNAL,
                f"MCP tool {name} returned no text payload.",
                retryable=False,
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolError(
                ToolErrorCode.INTERNAL,
                f"MCP tool {name} returned non-JSON output.",
                retryable=False,
            ) from exc
        if not isinstance(data, dict):
            raise ToolError(ToolErrorCode.INTERNAL, f"MCP tool {name} returned an unexpected payload.", retryable=False)
        if not data.get("ok", False):
            code = data.get("error_code") or ToolErrorCode.INTERNAL.value
            raise ToolError(
                ToolErrorCode(code) if code in ToolErrorCode.__members__ else ToolErrorCode.INTERNAL,
                data.get("message", "tool failed"),
                retryable=bool(data.get("retryable", False)),
            )
        return data.get("result")
