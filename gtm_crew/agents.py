"""The three agents. Only the first two get the MCP retrieval tool."""

from __future__ import annotations

from crewai import LLM, Agent

from gtm_crew.mcp_config import Retrieval

# Scope names on the retrieval server; also shown in the UI sidebar.
NEWS_SCOPE = "news"
PEOPLE_SCOPE = "people"

AGENT_SUMMARY: list[dict[str, str]] = [
    {
        "name": "Signal Hunter",
        "scope": NEWS_SCOPE,
        "job": "finds trigger events (hires, funding, launches, expansions) at the target companies",
    },
    {
        "name": "People Enricher",
        "scope": PEOPLE_SCOPE,
        "job": "pulls the full career record of every person named in a signal",
    },
    {
        "name": "Outreach Strategist",
        "scope": "(no tools)",
        "job": "merges both outputs into a ranked contact list with a first outreach line",
    },
]


def _retrieval_kwargs(retrieval: Retrieval | None) -> dict:
    if retrieval is None:
        return {}
    return {"mcps": retrieval.mcps or None, "tools": list(retrieval.tools)}


def build_signal_hunter(llm: LLM, retrieval: Retrieval | None) -> Agent:
    """Agent 1: news-scope searches for trigger events."""
    return Agent(
        role="Signal Hunter",
        goal=(
            "Find concrete, dated trigger events at the target companies: leadership hires, "
            "funding rounds, product launches and geographic or team expansions."
        ),
        backstory=(
            "You are a go-to-market researcher. You query a news index with short, precise "
            "queries, one company at a time, and you never invent events: every signal you "
            "report must come from a document you retrieved, with its date and URL."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=15,
        **_retrieval_kwargs(retrieval),
    )


def build_people_enricher(llm: LLM, retrieval: Retrieval | None) -> Agent:
    """Agent 2: people-scope searches for career records."""
    return Agent(
        role="People Enricher",
        goal=(
            "Build an accurate career record (roles with dates, prior companies, education) "
            "for every person named in the signals."
        ),
        backstory=(
            "You are a diligent sourcing analyst. You look each person up in the people index, "
            "query by full name plus current company, and report only what the documents "
            "support. Unknown fields stay null rather than guessed."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=20,
        **_retrieval_kwargs(retrieval),
    )


def build_outreach_strategist(llm: LLM) -> Agent:
    """Agent 3: no tools; merges the two previous outputs."""
    return Agent(
        role="Outreach Strategist",
        goal=(
            "Turn signals and profiles into a ranked contact list where each entry has the "
            "trigger event, the person's background and a one-sentence first outreach line "
            "written around the signal."
        ),
        backstory=(
            "You are a senior sales strategist. You rank by how fresh the signal is and how "
            "senior the person is, and you write openers that reference the specific event "
            "and the person's past, never generic pitches."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
