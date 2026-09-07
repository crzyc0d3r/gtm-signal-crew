"""Task definitions. Each task returns a pydantic model (``output_pydantic``).

Descriptions deliberately avoid literal ``{`` / ``}`` so they stay safe if a caller
passes ``inputs`` to ``kickoff`` (CrewAI interpolates curly-brace placeholders).
"""

from __future__ import annotations

from crewai import Agent, Task

from gtm_crew.agents import NEWS_SCOPE, PEOPLE_SCOPE
from gtm_crew.models import EVENT_TYPES, OutreachDraftList, ProfileList, SignalList


def build_signal_task(agent: Agent, companies: list[str], window_days: int) -> Task:
    """Task 1: one news-scope search per company, classified into the four event types."""
    company_list = "\n".join(f"- {c}" for c in companies)
    return Task(
        name="find_signals",
        description=(
            f"Search for trigger events from the last {window_days} days at each of these companies:\n"
            f"{company_list}\n\n"
            f"Use the search tool with scope='{NEWS_SCOPE}' and from_date='now-{window_days}d' when the "
            "tool accepts those arguments; otherwise put the company name and the word 'news' in the "
            "query. Run at least one query per company (for example '<company> appoints', "
            "'<company> raises', '<company> launches', '<company> expands').\n\n"
            f"Classify each event as one of: {', '.join(EVENT_TYPES)}. Ignore events older than the "
            "window and anything you cannot date. For every signal record the company, event_type, "
            "headline, date (YYYY-MM-DD), a hook of five words or fewer (for example '$42M Series B'), "
            "a one-sentence summary, the full names of the people the event is about or who are quoted "
            "(people), and the source_url."
        ),
        expected_output=(
            "A JSON object with one key, signals: a list of objects with the fields company, "
            "event_type, headline, date, hook, summary, people (list of full names) and source_url. "
            "An empty list if nothing was found."
        ),
        agent=agent,
        output_pydantic=SignalList,
    )


def build_enrichment_task(agent: Agent, signal_task: Task) -> Task:
    """Task 2: one people-scope search per person named in task 1."""
    return Task(
        name="enrich_people",
        description=(
            "For every distinct person listed under 'people' in the signals from the previous task, "
            f"look them up with the search tool using scope='{PEOPLE_SCOPE}' and a query of the form "
            "'<full name> <company>'. Build their career record: current_title, current_company, "
            "location, roles (title, company, start, end as YYYY-MM or YYYY; end null when current, "
            "most recent first), and education. Include people even when the index returns little; "
            "in that case fill only what the signal itself states and leave other fields null or empty. "
            "Do not invent employers or dates."
        ),
        expected_output=(
            "A JSON object with one key, profiles: a list of objects with the fields name, "
            "current_title, current_company, location, roles (list of objects with title, company, "
            "start, end) and education (list of strings)."
        ),
        agent=agent,
        context=[signal_task],
        output_pydantic=ProfileList,
    )


def build_outreach_task(agent: Agent, signal_task: Task, enrichment_task: Task) -> Task:
    """Task 3: merge, rank, and write one opener per contact. No tools."""
    return Task(
        name="write_outreach",
        description=(
            "Merge the signals and the profiles from the previous tasks into a contact list. One entry "
            "per person. Rank by signal recency (newest first) multiplied by seniority (C-level > "
            "SVP/EVP > VP > director/head > manager > others). For each contact write a single-sentence "
            "outreach_line that (1) references the specific trigger event, (2) nods to the person's "
            "background (previous employer or trajectory) and (3) ends with a light question. No "
            "product pitches, no placeholders, no more than 40 words. Add a one-line rationale for the "
            "ranking position."
        ),
        expected_output=(
            "A JSON object with one key, contacts: a list of objects with the fields name, company, "
            "event_type, outreach_line and rationale, ordered best contact first."
        ),
        agent=agent,
        context=[signal_task, enrichment_task],
        output_pydantic=OutreachDraftList,
    )
