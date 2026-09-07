"""Build the MCP connection used by the Signal Hunter and People Enricher agents.

Two mechanisms are supported, selected with ``GTM_MCP_MODE``:

* ``native`` - CrewAI's built-in ``Agent(mcps=[MCPServerHTTP(...)])``. CrewAI discovers
  the server's tools at kickoff and wraps each one as a tool. Default on Python 3.12+.
* ``tool``   - :class:`gtm_crew.mcp_tool.MCPSearchTool`, a thin ``BaseTool`` that calls
  the server's ``search`` tool with the ``mcp`` client. Default on Python 3.10/3.11,
  where CrewAI 1.15's native tool execution fails after the call (see README).

Environment:
    SELTZ_MCP_URL   MCP endpoint, default ``https://mcp.seltz.ai/mcp``
    SELTZ_API_KEY   sent as ``Authorization: Bearer <key>``
    SELTZ_MCP_TOOL  name of the search tool on the server, default ``search``
    GTM_MCP_MODE    ``native`` | ``tool`` (see above)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

from crewai.mcp import MCPServerHTTP
from crewai.tools import BaseTool

from gtm_crew.mcp_tool import MCPSearchTool

DEFAULT_MCP_URL = "https://mcp.seltz.ai/mcp"
MODES: tuple[str, ...] = ("native", "tool")


def mcp_url() -> str:
    """MCP endpoint from the environment (or the default)."""
    return os.getenv("SELTZ_MCP_URL", DEFAULT_MCP_URL).strip() or DEFAULT_MCP_URL


def build_headers(api_key: str | None) -> dict[str, str] | None:
    """Bearer auth header, or ``None`` when no key is configured."""
    if not api_key:
        return None
    return {"Authorization": f"Bearer {api_key}"}


def build_mcp_servers(url: str | None = None, api_key: str | None = None) -> list[MCPServerHTTP]:
    """Native CrewAI config for ``Agent(mcps=...)`` (streamable HTTP + bearer auth)."""
    return [
        MCPServerHTTP(
            url=url or mcp_url(),
            headers=build_headers(api_key if api_key is not None else os.getenv("SELTZ_API_KEY")),
            streamable=True,
            cache_tools_list=True,
        )
    ]


def build_mcp_tools(url: str | None = None, api_key: str | None = None) -> list[BaseTool]:
    """Fallback: a ``BaseTool`` wrapper that calls the server's search tool via the ``mcp`` client."""
    key = api_key if api_key is not None else os.getenv("SELTZ_API_KEY")
    return [
        MCPSearchTool(
            url=url or mcp_url(),
            headers=build_headers(key) or {},
            tool_name=os.getenv("SELTZ_MCP_TOOL", "search"),
        )
    ]


def default_mode() -> str:
    """``native`` on Python 3.12+, ``tool`` on older interpreters."""
    return "native" if sys.version_info >= (3, 12) else "tool"


@dataclass
class Retrieval:
    """What to hand to the two retrieval agents: exactly one of ``mcps`` / ``tools`` is populated."""

    mode: str
    mcps: list[MCPServerHTTP] = field(default_factory=list)
    tools: list[BaseTool] = field(default_factory=list)

    def describe(self) -> str:
        """Human-readable summary for logs and the UI sidebar."""
        target = self.mcps[0].url if self.mcps else (self.tools[0].url if self.tools else "?")  # type: ignore[attr-defined]
        return f"{self.mode} MCP client -> {target}"


def build_retrieval(mode: str | None = None, url: str | None = None, api_key: str | None = None) -> Retrieval:
    """Resolve the MCP mechanism from ``mode`` (or ``GTM_MCP_MODE``, or the interpreter default)."""
    chosen = (mode or os.getenv("GTM_MCP_MODE") or default_mode()).strip().lower()
    if chosen not in MODES:
        raise ValueError(f"GTM_MCP_MODE must be one of {MODES}, got {chosen!r}")
    if chosen == "native":
        return Retrieval(mode=chosen, mcps=build_mcp_servers(url, api_key))
    return Retrieval(mode=chosen, tools=build_mcp_tools(url, api_key))
