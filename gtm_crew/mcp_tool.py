"""Thin CrewAI ``BaseTool`` wrapper around a remote MCP ``search`` tool.

This is the fallback retrieval mechanism. It talks to the MCP server over
streamable HTTP with the official ``mcp`` client, opening a fresh session per call
inside a single coroutine (connect -> call -> close), which is what makes it work on
Python 3.10/3.11 where CrewAI's native ``mcps`` tool execution currently breaks
(see README, "MCP mechanism").

The wrapper inspects the server's tool schema once and only forwards the arguments
the tool actually declares, so optional parameters such as ``scope`` or
``from_date`` degrade gracefully on servers that do not accept them.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
from typing import Any, Coroutine, TypeVar

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

T = TypeVar("T")


class SearchArgs(BaseModel):
    """Arguments the agent can pass to the search tool."""

    query: str = Field(description="Short search query, e.g. 'Northwind Robotics CRO appointed'")
    scope: str = Field(
        default="news",
        description="Index to search: 'news' for trigger events, 'people' for career records, "
        "'companies' for company pages, 'wikipedia' for background.",
    )
    max_results: int = Field(default=10, ge=1, le=50, description="Maximum number of documents")
    from_date: str | None = Field(
        default=None,
        description="Only include documents published on/after this point: 'now-30d' or '2026-08-01'.",
    )


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion from synchronous code.

    Uses ``asyncio.run`` directly when no loop is running; otherwise runs it in a
    worker thread so it can be called from inside an existing event loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        loop_running = False
    else:
        loop_running = True

    if not loop_running:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def describe_error(exc: BaseException) -> str:
    """``TypeName: message`` for the innermost meaningful exception.

    anyio wraps failures raised inside its task groups in ``ExceptionGroup``; the
    leaf exception is what the agent needs to see.
    """
    leaves: list[BaseException] = []
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        nested = getattr(current, "exceptions", None)
        if nested:
            stack.extend(reversed(list(nested)))
        else:
            leaves.append(current)
    leaf = leaves[0] if leaves else exc
    return f"{type(leaf).__name__}: {leaf}"


class MCPSearchTool(BaseTool):
    """Call the remote MCP server's ``search`` tool and return its text content."""

    name: str = "search"
    description: str = (
        "Search a remote web-knowledge index. Use scope='news' to find recent company events "
        "and scope='people' to find a person's career history. Returns documents with url, "
        "published_date and content."
    )
    args_schema: type[BaseModel] = SearchArgs
    url: str
    headers: dict[str, str] = Field(default_factory=dict)
    tool_name: str = "search"
    timeout_seconds: float = 60.0
    max_chars: int = 12000

    _accepted_args: set[str] | None = PrivateAttr(default=None)

    def _run(
        self,
        query: str,
        scope: str = "news",
        max_results: int = 10,
        from_date: str | None = None,
        **_: Any,
    ) -> str:
        args = {"query": query, "scope": scope, "max_results": max_results, "from_date": from_date}
        try:
            return run_sync(asyncio.wait_for(self._call(args), timeout=self.timeout_seconds))
        except Exception as exc:  # the agent should see the failure, not a crash
            return f"MCP search failed: {describe_error(exc)}"

    async def _call(self, args: dict[str, Any]) -> str:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(self.url, headers=self.headers or None) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                accepted = await self._accepted_arguments(session)
                payload = {
                    key: value
                    for key, value in args.items()
                    if value is not None and (accepted is None or key in accepted)
                }
                dropped = [k for k, v in args.items() if v is not None and k not in payload]
                result = await session.call_tool(self.tool_name, payload)

        text = "\n".join(getattr(item, "text", "") for item in result.content if getattr(item, "text", ""))
        if getattr(result, "isError", False):
            return f"MCP tool error: {text}"
        if dropped:
            text = f"[note: server tool ignores {', '.join(dropped)}; results use its defaults]\n{text}"
        return text[: self.max_chars]

    async def _accepted_arguments(self, session: Any) -> set[str] | None:
        """Names of the arguments the remote tool declares (cached); None if unknown."""
        if self._accepted_args is not None:
            return self._accepted_args
        listing = await session.list_tools()
        for tool in listing.tools:
            if tool.name == self.tool_name:
                schema = tool.inputSchema or {}
                properties = schema.get("properties") or {}
                self._accepted_args = set(properties.keys()) if properties else None
                return self._accepted_args
        available = ", ".join(t.name for t in listing.tools) or "none"
        raise RuntimeError(f"MCP server has no tool named {self.tool_name!r} (available: {available})")
