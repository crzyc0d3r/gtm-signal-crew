"""Assemble and run the sequential crew, then post-process its output deterministically."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from crewai import LLM, Crew, Process
from crewai.crews.crew_output import CrewOutput
from crewai.mcp import MCPServerHTTP
from crewai.tasks.task_output import TaskOutput
from crewai.tools import BaseTool

from gtm_crew.agents import build_outreach_strategist, build_people_enricher, build_signal_hunter
from gtm_crew.llm import build_llm
from gtm_crew.mcp_config import Retrieval, build_retrieval
from gtm_crew.models import ContactList, OutreachDraftList, ProfileList, SignalList
from gtm_crew.pipeline import apply_outreach_drafts, build_contact_list, parse_json_block
from gtm_crew.tasks import build_enrichment_task, build_outreach_task, build_signal_task

TaskCallback = Callable[[TaskOutput], Any]

STAGE_LABELS: tuple[str, ...] = ("trigger events found", "profiles enriched", "outreach list ready")


def build_crew(
    companies: list[str],
    window_days: int,
    mcps: list[MCPServerHTTP] | None = None,
    *,
    tools: list[BaseTool] | None = None,
    llm: LLM | None = None,
    task_callback: TaskCallback | None = None,
    verbose: bool = False,
) -> Crew:
    """Three agents, three tasks, ``Process.sequential``.

    ``mcps`` (native CrewAI MCP configs) and/or ``tools`` (the wrapper tool) are given
    to the Signal Hunter and People Enricher only; the Outreach Strategist has no tools.
    """
    if not companies:
        raise ValueError("companies must not be empty")
    llm = llm or build_llm()
    retrieval = Retrieval(mode="custom", mcps=list(mcps or []), tools=list(tools or []))

    hunter = build_signal_hunter(llm, retrieval)
    enricher = build_people_enricher(llm, retrieval)
    strategist = build_outreach_strategist(llm)

    signal_task = build_signal_task(hunter, companies, window_days)
    enrichment_task = build_enrichment_task(enricher, signal_task)
    outreach_task = build_outreach_task(strategist, signal_task, enrichment_task)

    return Crew(
        agents=[hunter, enricher, strategist],
        tasks=[signal_task, enrichment_task, outreach_task],
        process=Process.sequential,
        task_callback=task_callback,
        verbose=verbose,
    )


def _coerce(output: TaskOutput, model: type) -> Any:
    """Prefer the task's pydantic output; fall back to parsing JSON out of the raw text."""
    if output.pydantic is not None and isinstance(output.pydantic, model):
        return output.pydantic
    if output.json_dict:
        return model(**output.json_dict)
    return model(**parse_json_block(output.raw))


def stage_outputs(result: CrewOutput) -> tuple[SignalList, ProfileList, OutreachDraftList]:
    """Typed outputs of the three tasks."""
    outputs = list(result.tasks_output)
    if len(outputs) != 3:
        raise ValueError(f"Expected 3 task outputs, got {len(outputs)}")
    return (
        _coerce(outputs[0], SignalList),
        _coerce(outputs[1], ProfileList),
        _coerce(outputs[2], OutreachDraftList),
    )


def finalize(
    signals: SignalList,
    profiles: ProfileList,
    drafts: OutreachDraftList,
    window_days: int,
    today: date | None = None,
) -> ContactList:
    """Deterministic ranking of the crew's findings, with the strategist's openers overlaid."""
    ranked = build_contact_list(signals.signals, profiles.profiles, window_days, today)
    return ContactList(contacts=apply_outreach_drafts(ranked.contacts, drafts.contacts))


def run_pipeline(
    companies: list[str],
    window_days: int,
    *,
    retrieval: Retrieval | None = None,
    llm: LLM | None = None,
    task_callback: TaskCallback | None = None,
    verbose: bool = False,
    today: date | None = None,
) -> ContactList:
    """Kick off the crew against the MCP server and return the ranked contact list."""
    retrieval = retrieval or build_retrieval()
    crew = build_crew(
        companies,
        window_days,
        retrieval.mcps or None,
        tools=retrieval.tools,
        llm=llm,
        task_callback=task_callback,
        verbose=verbose,
    )
    result = crew.kickoff()
    signals, profiles, drafts = stage_outputs(result)
    return finalize(signals, profiles, drafts, window_days, today)
