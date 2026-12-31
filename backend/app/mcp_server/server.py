"""MCP server exposing the agent's tools over stdio.

Run as: python -m app.mcp_server.server

The server owns the tool implementations; the agent process discovers them with
`list_tools` and calls them with `call_tool`. `session_id` is a real argument at
this layer and is injected by the client from the request context, never by the
model.
"""
from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from app.tools import impl
from app.tools.catalog import CalculatorArgs, PdfSearchArgs, WebSearchArgs
from app.tools.errors import ToolError

server = MCPServer(
    name="agentic-ai-tools",
    instructions="Tools for the agentic research assistant: web search, document search, arithmetic, date.",
)


def _ok(data: Any) -> str:
    return json.dumps({"ok": True, "result": data}, default=str)


def _err(exc: ToolError) -> str:
    return json.dumps(
        {
            "ok": False,
            "error_code": exc.code.value,
            "message": exc.message,
            "hint": exc.hint,
            "retryable": exc.retryable,
        }
    )


@server.tool(name="calculator", description="Evaluate a basic arithmetic expression.")
async def calculator(expression: str) -> str:
    try:
        CalculatorArgs(expression=expression)
        return _ok(await impl.calculator(expression))
    except ToolError as exc:
        return _err(exc)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error_code": "INTERNAL", "message": str(exc)[:200]})


@server.tool(name="current_date", description="Get the current date and time.")
async def current_date() -> str:
    try:
        return _ok(await impl.current_date())
    except ToolError as exc:
        return _err(exc)


@server.tool(name="web_search", description="Search the public web for current information.")
async def web_search(query: str, max_results: int = 3) -> str:
    try:
        WebSearchArgs(query=query, max_results=max_results)
        return _ok(await impl.web_search(query, max_results=max_results))
    except ToolError as exc:
        return _err(exc)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error_code": "INTERNAL", "message": str(exc)[:200]})


@server.tool(
    name="pdf_search",
    description="Search the documents uploaded in this session. session_id is supplied by the client.",
)
async def pdf_search(query: str, session_id: str, top_k: int = 4) -> str:
    try:
        PdfSearchArgs(query=query, top_k=top_k)
        return _ok(await impl.pdf_search(query, session_id, top_k=top_k))
    except ToolError as exc:
        return _err(exc)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"ok": False, "error_code": "INTERNAL", "message": str(exc)[:200]})


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
