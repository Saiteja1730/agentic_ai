"""Tool layer: typed specs, an MCP-backed dispatcher and a local fallback."""
from __future__ import annotations

from typing import Any

from app.config.settings import get_settings
from app.tools.catalog import TOOL_SPECS, build_local_registry
from app.tools.context import ToolContext
from app.tools.spec import ToolRegistry, ToolResult, ToolSpec

settings = get_settings()

_backend: ToolRegistry | None = None


async def get_tool_registry() -> ToolRegistry:
    """Return the started tool registry for the configured backend."""
    global _backend
    if _backend is not None:
        return _backend
    if settings.TOOL_BACKEND == "mcp":
        from app.tools.mcp_client import MCPToolBackend

        backend = MCPToolBackend()
        await backend.start()
        _backend = backend
    else:
        _backend = build_local_registry()
    return _backend


async def close_tool_registry() -> None:
    global _backend
    if _backend is not None and hasattr(_backend, "close"):
        await _backend.close()  # type: ignore[attr-defined]
    _backend = None


__all__ = [
    "TOOL_SPECS",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "build_local_registry",
    "close_tool_registry",
    "get_tool_registry",
]
