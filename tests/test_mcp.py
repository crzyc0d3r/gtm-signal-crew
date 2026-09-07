"""MCP configuration and an offline round-trip against a local streamable-HTTP MCP server.

The local server (``mcp.server.fastmcp.FastMCP``) exposes a ``search`` tool with the
same argument names as the remote retrieval server, so both mechanisms can be
exercised without network access or API keys.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Iterator

import pytest

from gtm_crew.mcp_config import (
    DEFAULT_MCP_URL,
    Retrieval,
    build_headers,
    build_mcp_servers,
    build_mcp_tools,
    build_retrieval,
    default_mode,
)
from gtm_crew.mcp_tool import MCPSearchTool, run_sync

# ----------------------------------------------------------------- configuration


def test_headers_only_when_key_present() -> None:
    assert build_headers(None) is None
    assert build_headers("") is None
    assert build_headers("abc") == {"Authorization": "Bearer abc"}


def test_native_config_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELTZ_API_KEY", "secret")
    monkeypatch.delenv("SELTZ_MCP_URL", raising=False)
    (server,) = build_mcp_servers()
    assert server.url == DEFAULT_MCP_URL
    assert server.headers == {"Authorization": "Bearer secret"}
    assert server.streamable is True

    monkeypatch.setenv("SELTZ_MCP_URL", "http://localhost:9999/mcp")
    monkeypatch.delenv("SELTZ_API_KEY")
    (server,) = build_mcp_servers()
    assert server.url == "http://localhost:9999/mcp"
    assert server.headers is None


def test_tool_config_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELTZ_API_KEY", "secret")
    monkeypatch.setenv("SELTZ_MCP_TOOL", "web_search")
    (tool,) = build_mcp_tools(url="http://localhost:1/mcp")
    assert isinstance(tool, MCPSearchTool)
    assert tool.url == "http://localhost:1/mcp"
    assert tool.headers == {"Authorization": "Bearer secret"}
    assert tool.tool_name == "web_search"


def test_build_retrieval_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GTM_MCP_MODE", raising=False)
    auto = build_retrieval()
    assert auto.mode == default_mode()
    assert bool(auto.mcps) != bool(auto.tools)

    native = build_retrieval("native")
    assert native.mcps and not native.tools
    tool = build_retrieval("tool")
    assert tool.tools and not tool.mcps
    assert "->" in tool.describe()

    monkeypatch.setenv("GTM_MCP_MODE", "bogus")
    with pytest.raises(ValueError):
        build_retrieval()


def test_default_mode_follows_interpreter() -> None:
    expected = "native" if sys.version_info >= (3, 12) else "tool"
    assert default_mode() == expected


# ----------------------------------------------------------------- local MCP server


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def local_mcp_url() -> Iterator[str]:
    """Start a FastMCP streamable-HTTP server in a background thread."""
    uvicorn = pytest.importorskip("uvicorn")
    from mcp.server.fastmcp import FastMCP

    port = _free_port()
    server_app = FastMCP("fake-retrieval", host="127.0.0.1", port=port, stateless_http=True, json_response=True)

    @server_app.tool()
    def search(query: str, max_results: int = 10, scope: str = "news", from_date: str | None = None) -> str:
        """Search a fake index."""
        docs = [
            {
                "url": f"https://example.com/{scope}/{i}",
                "published_date": "2026-09-01T00:00:00Z",
                "content": f"[{scope}] result {i} for '{query}' since {from_date}",
            }
            for i in range(min(max_results, 2))
        ]
        return json.dumps({"documents": docs})

    server = uvicorn.Server(uvicorn.Config(server_app.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        pytest.skip("local MCP server did not start")
    yield f"http://127.0.0.1:{port}/mcp"
    server.should_exit = True
    thread.join(timeout=5)


def test_wrapper_tool_round_trip(local_mcp_url: str) -> None:
    tool = MCPSearchTool(url=local_mcp_url, headers={"Authorization": "Bearer test"})
    text = tool.run(query="Northwind Robotics CRO", scope="people", max_results=1, from_date="now-30d")
    payload = json.loads(text)
    assert payload["documents"][0]["content"] == "[people] result 0 for 'Northwind Robotics CRO' since now-30d"
    # second call reuses the cached argument schema and a fresh session
    again = json.loads(tool.run(query="Lumen Analytics raises", scope="news"))
    assert len(again["documents"]) == 2


def test_wrapper_tool_reports_unknown_tool(local_mcp_url: str) -> None:
    tool = MCPSearchTool(url=local_mcp_url, tool_name="does_not_exist")
    text = tool.run(query="x")
    assert text.startswith("MCP search failed:")
    assert "does_not_exist" in text


def test_wrapper_tool_reports_unreachable_server() -> None:
    tool = MCPSearchTool(url=f"http://127.0.0.1:{_free_port()}/mcp", timeout_seconds=5)
    assert tool.run(query="x").startswith("MCP search failed:")


def test_run_sync_inside_running_loop() -> None:
    import asyncio

    async def inner() -> int:
        return 42

    async def outer() -> int:
        return run_sync(inner())

    assert asyncio.run(outer()) == 42


def test_native_discovery_against_local_server(local_mcp_url: str) -> None:
    """CrewAI's native ``mcps`` mechanism discovers the tool (no LLM involved)."""
    from crewai import LLM, Agent

    agent = Agent(
        role="probe",
        goal="probe",
        backstory="probe",
        llm=LLM(model="openai/gpt-4o-mini", api_key="dummy"),
        mcps=build_mcp_servers(url=local_mcp_url, api_key="test"),
    )
    tools = agent.get_mcp_tools(agent.mcps)
    assert [t.name for t in tools][0].endswith("search")


@pytest.mark.xfail(
    sys.version_info < (3, 12),
    reason="crewai 1.15 native MCP tool execution fails at disconnect on Python < 3.12 (asyncio.wait_for task split)",
    strict=False,
)
def test_native_tool_call_against_local_server(local_mcp_url: str) -> None:
    from crewai import LLM, Agent

    agent = Agent(
        role="probe",
        goal="probe",
        backstory="probe",
        llm=LLM(model="openai/gpt-4o-mini", api_key="dummy"),
        mcps=build_mcp_servers(url=local_mcp_url, api_key="test"),
    )
    tool = agent.get_mcp_tools(agent.mcps)[0]
    payload = json.loads(tool.run(query="probe", scope="people"))
    assert payload["documents"][0]["content"].startswith("[people]")


def test_retrieval_dataclass_describe() -> None:
    retrieval = Retrieval(mode="tool", tools=[MCPSearchTool(url="http://h/mcp")])
    assert retrieval.describe() == "tool MCP client -> http://h/mcp"
