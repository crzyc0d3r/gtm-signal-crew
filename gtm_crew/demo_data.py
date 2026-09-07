"""Fixture data for offline mode: fictional companies and people.

Signal dates are expressed as ``days_ago`` offsets so the demo always produces a
sensible recency ranking regardless of when it is run. Pass ``today`` explicitly
for deterministic tests.
"""

from __future__ import annotations

from datetime import date, timedelta

from gtm_crew.models import Profile, ProfileList, Role, Signal, SignalList

DEMO_COMPANIES: list[str] = [
    "Northwind Robotics",
    "Lumen Analytics",
    "Harborline Logistics",
    "Verdant Grid",
]

_SIGNAL_SPECS: list[dict] = [
    {
        "company": "Northwind Robotics",
        "event_type": "leadership_hire",
        "headline": "Northwind Robotics names Priya Raman Chief Revenue Officer",
        "days_ago": 3,
        "hook": "CRO appointment",
        "summary": "Raman joins from Atlas Dynamics to lead global sales and partnerships.",
        "people": ["Priya Raman"],
        "source_url": "https://news.example.com/northwind-cro",
    },
    {
        "company": "Lumen Analytics",
        "event_type": "funding",
        "headline": "Lumen Analytics raises $42M Series B to expand its observability platform",
        "days_ago": 9,
        "hook": "$42M Series B",
        "summary": "Round led by Meridian Ventures; funds earmarked for go-to-market and EU expansion.",
        "people": ["Daniel Okafor", "Mei Lin Chen"],
        "source_url": "https://news.example.com/lumen-series-b",
    },
    {
        "company": "Lumen Analytics",
        "event_type": "leadership_hire",
        "headline": "Lumen Analytics hires Aisha Karim as Head of Partnerships",
        "days_ago": 12,
        "hook": "Head of Partnerships hire",
        "summary": "Karim will build the channel programme announced alongside the Series B.",
        "people": ["Aisha Karim"],
        "source_url": "https://news.example.com/lumen-partnerships",
    },
    {
        "company": "Harborline Logistics",
        "event_type": "expansion",
        "headline": "Harborline Logistics opens Rotterdam hub, plans 120 hires",
        "days_ago": 16,
        "hook": "Rotterdam hub opening",
        "summary": "The new hub is Harborline's first continental European site.",
        "people": ["Sofia Almeida"],
        "source_url": "https://news.example.com/harborline-rotterdam",
    },
    {
        "company": "Verdant Grid",
        "event_type": "product_launch",
        "headline": "Verdant Grid launches Helix 2.0 battery orchestration platform",
        "days_ago": 25,
        "hook": "Helix 2.0 launch",
        "summary": "Helix 2.0 adds real-time bidding into day-ahead energy markets.",
        "people": ["Tomasz Nowak"],
        "source_url": "https://news.example.com/verdant-helix",
    },
    {
        "company": "Northwind Robotics",
        "event_type": "expansion",
        "headline": "Northwind Robotics to open Austin manufacturing site",
        "days_ago": 28,
        "hook": "Austin manufacturing site",
        "summary": "Second US plant, expected to double warehouse-robot output by next year.",
        "people": ["Jordan Blake"],
        "source_url": "https://news.example.com/northwind-austin",
    },
]

_PROFILES: list[Profile] = [
    Profile(
        name="Priya Raman",
        current_title="Chief Revenue Officer",
        current_company="Northwind Robotics",
        location="Boston, MA",
        roles=[
            Role(title="Chief Revenue Officer", company="Northwind Robotics", start="2026-08"),
            Role(title="SVP Sales", company="Atlas Dynamics", start="2022-01", end="2026-07"),
            Role(title="VP Enterprise Sales", company="Cobalt Systems", start="2018-03", end="2021-12"),
        ],
        education=["MBA, Wharton", "BS Mechanical Engineering, Georgia Tech"],
    ),
    Profile(
        name="Daniel Okafor",
        current_title="Co-founder and CEO",
        current_company="Lumen Analytics",
        location="London, UK",
        roles=[
            Role(title="Co-founder and CEO", company="Lumen Analytics", start="2021-05"),
            Role(title="Director of Engineering", company="Brightpath", start="2016-09", end="2021-04"),
        ],
        education=["MEng Computer Science, Imperial College London"],
    ),
    Profile(
        name="Mei Lin Chen",
        current_title="VP Sales",
        current_company="Lumen Analytics",
        location="London, UK",
        roles=[
            Role(title="VP Sales", company="Lumen Analytics", start="2024-02"),
            Role(title="Regional Sales Director, EMEA", company="Datawell", start="2019-06", end="2024-01"),
            Role(title="Account Executive", company="Datawell", start="2016-01", end="2019-05"),
        ],
        education=["BA Economics, University of Manchester"],
    ),
    Profile(
        name="Sofia Almeida",
        current_title="Director of Operations, EMEA",
        current_company="Harborline Logistics",
        location="Rotterdam, NL",
        roles=[
            Role(title="Director of Operations, EMEA", company="Harborline Logistics", start="2025-11"),
            Role(title="Operations Manager", company="Harborline Logistics", start="2022-04", end="2025-10"),
            Role(title="Supply Chain Analyst", company="Portside Freight", start="2018-08", end="2022-03"),
        ],
        education=["MSc Supply Chain Management, Erasmus University Rotterdam"],
    ),
    Profile(
        name="Tomasz Nowak",
        current_title="Head of Product",
        current_company="Verdant Grid",
        location="Berlin, DE",
        roles=[
            Role(title="Head of Product", company="Verdant Grid", start="2023-09"),
            Role(title="Senior Product Manager", company="GridSense", start="2019-02", end="2023-08"),
        ],
        education=["MSc Electrical Engineering, TU Berlin"],
    ),
    Profile(
        name="Jordan Blake",
        current_title="VP Manufacturing",
        current_company="Northwind Robotics",
        location="Austin, TX",
        roles=[
            Role(title="VP Manufacturing", company="Northwind Robotics", start="2024-06"),
            Role(title="Plant Director", company="Ironwood Automation", start="2017-01", end="2024-05"),
        ],
        education=["BS Industrial Engineering, Purdue"],
    ),
]


def demo_signals(today: date | None = None) -> list[Signal]:
    """Fixture signals with dates computed relative to ``today``."""
    today = today or date.today()
    signals: list[Signal] = []
    for spec in _SIGNAL_SPECS:
        payload = {k: v for k, v in spec.items() if k != "days_ago"}
        payload["date"] = (today - timedelta(days=spec["days_ago"])).isoformat()
        signals.append(Signal(**payload))
    return signals


def demo_profiles() -> list[Profile]:
    """Fixture career records (Aisha Karim is deliberately missing to exercise the fallback)."""
    return [profile.model_copy(deep=True) for profile in _PROFILES]


def demo_stage_outputs(today: date | None = None) -> tuple[SignalList, ProfileList]:
    """What the first two crew tasks would return, as their pydantic output models."""
    return SignalList(signals=demo_signals(today)), ProfileList(profiles=demo_profiles())
