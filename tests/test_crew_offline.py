"""Crew wiring and post-processing without any LLM call."""

from __future__ import annotations

from datetime import date

from crewai import LLM
from crewai.tasks.output_format import OutputFormat
from crewai.tasks.task_output import TaskOutput

from gtm_crew.crew import build_crew, finalize, stage_outputs
from gtm_crew.demo_data import DEMO_COMPANIES, demo_stage_outputs
from gtm_crew.mcp_config import build_mcp_servers, build_mcp_tools
from gtm_crew.models import OutreachDraft, OutreachDraftList, ProfileList, SignalList

TODAY = date(2026, 9, 6)


def _dummy_llm() -> LLM:
    return LLM(model="openai/gpt-4o-mini", api_key="dummy")


def test_build_crew_wires_agents_tasks_and_tools() -> None:
    crew = build_crew(
        DEMO_COMPANIES,
        30,
        build_mcp_servers(url="http://127.0.0.1:1/mcp", api_key="k"),
        tools=build_mcp_tools(url="http://127.0.0.1:1/mcp", api_key="k"),
        llm=_dummy_llm(),
    )
    assert [a.role for a in crew.agents] == ["Signal Hunter", "People Enricher", "Outreach Strategist"]
    assert [t.name for t in crew.tasks] == ["find_signals", "enrich_people", "write_outreach"]
    hunter, enricher, strategist = crew.agents
    assert hunter.mcps and enricher.mcps and not strategist.mcps
    assert hunter.tools and enricher.tools and not strategist.tools
    assert crew.tasks[1].context == [crew.tasks[0]]
    assert crew.tasks[2].context == [crew.tasks[0], crew.tasks[1]]
    assert "Northwind Robotics" in crew.tasks[0].description
    assert "30 days" in crew.tasks[0].description


def test_build_crew_requires_companies() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_crew([], 30, llm=_dummy_llm())


def _task_output(raw: str, pydantic=None, json_dict=None) -> TaskOutput:
    return TaskOutput(
        description="d",
        raw=raw,
        pydantic=pydantic,
        json_dict=json_dict,
        agent="a",
        output_format=OutputFormat.RAW,
    )


class _FakeCrewOutput:
    def __init__(self, tasks_output: list[TaskOutput]) -> None:
        self.tasks_output = tasks_output


def test_stage_outputs_prefers_pydantic_then_json_then_raw() -> None:
    signals, profiles = demo_stage_outputs(TODAY)
    drafts_raw = '```json\n{"contacts": [{"name": "Priya Raman", "company": "Northwind Robotics", "outreach_line": "Hi Priya."}]}\n```'
    fake = _FakeCrewOutput(
        [
            _task_output("ignored", pydantic=signals),
            _task_output("ignored", json_dict=profiles.model_dump()),
            _task_output(drafts_raw),
        ]
    )
    got_signals, got_profiles, got_drafts = stage_outputs(fake)  # type: ignore[arg-type]
    assert isinstance(got_signals, SignalList) and len(got_signals.signals) == len(signals.signals)
    assert isinstance(got_profiles, ProfileList) and got_profiles.profiles[0].name == "Priya Raman"
    assert isinstance(got_drafts, OutreachDraftList) and got_drafts.contacts[0].outreach_line == "Hi Priya."


def test_finalize_ranks_deterministically_and_overlays_lines() -> None:
    signals, profiles = demo_stage_outputs(TODAY)
    drafts = OutreachDraftList(
        contacts=[OutreachDraft(name="Mei Lin Chen", company="Lumen Analytics", outreach_line="Written by the LLM.")]
    )
    contacts = finalize(signals, profiles, drafts, window_days=30, today=TODAY).contacts
    assert contacts[0].name == "Priya Raman"
    mei = next(c for c in contacts if c.name == "Mei Lin Chen")
    assert mei.outreach_line == "Written by the LLM."
    assert all(c.score > 0 for c in contacts)
