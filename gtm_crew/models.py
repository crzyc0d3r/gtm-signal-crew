"""Pydantic models shared by the agents, the post-processing pipeline and the UI.

The three crew tasks emit ``SignalList``, ``ProfileList`` and ``OutreachDraftList``
(``output_pydantic`` on each task). ``pipeline.py`` turns them into a ranked
``ContactList``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

EVENT_TYPES: tuple[str, ...] = ("leadership_hire", "funding", "product_launch", "expansion")

# Loose synonyms an LLM tends to emit; mapped onto the four canonical event types.
_EVENT_SYNONYMS: dict[str, str] = {
    "hire": "leadership_hire",
    "hiring": "leadership_hire",
    "leadership": "leadership_hire",
    "leadership_change": "leadership_hire",
    "appointment": "leadership_hire",
    "executive_hire": "leadership_hire",
    "funding_round": "funding",
    "fundraise": "funding",
    "investment": "funding",
    "raise": "funding",
    "series": "funding",
    "launch": "product_launch",
    "product": "product_launch",
    "release": "product_launch",
    "expansion": "expansion",
    "expand": "expansion",
    "office": "expansion",
    "new_market": "expansion",
    "geographic_expansion": "expansion",
}


def normalize_event_type(value: Any) -> str:
    """Map free-form event labels onto one of ``EVENT_TYPES``.

    Raises ``ValueError`` when the label cannot be interpreted.
    """
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if text in EVENT_TYPES:
        return text
    if text in _EVENT_SYNONYMS:
        return _EVENT_SYNONYMS[text]
    for key, canonical in _EVENT_SYNONYMS.items():
        if key in text:
            return canonical
    raise ValueError(f"Unknown event type: {value!r} (expected one of {EVENT_TYPES})")


class Signal(BaseModel):
    """A trigger event at a target company, as found by the Signal Hunter."""

    company: str
    event_type: str = Field(description="One of: leadership_hire, funding, product_launch, expansion")
    headline: str
    date: str = Field(description="ISO date (YYYY-MM-DD) on which the event was reported")
    hook: str = Field(default="", description="Short phrase for outreach, e.g. '$42M Series B'")
    summary: str = ""
    people: list[str] = Field(default_factory=list, description="Full names of people tied to the event")
    source_url: str | None = None

    @field_validator("event_type", mode="before")
    @classmethod
    def _coerce_event_type(cls, value: Any) -> str:
        return normalize_event_type(value)


class Role(BaseModel):
    """One entry in a career record."""

    title: str
    company: str
    start: str | None = Field(default=None, description="YYYY or YYYY-MM")
    end: str | None = Field(default=None, description="YYYY or YYYY-MM; null when current")


class Profile(BaseModel):
    """Career record for one person, as found by the People Enricher."""

    name: str
    current_title: str
    current_company: str
    location: str | None = None
    roles: list[Role] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class SignalList(BaseModel):
    """Output schema of the Signal Hunter task."""

    signals: list[Signal] = Field(default_factory=list)


class ProfileList(BaseModel):
    """Output schema of the People Enricher task."""

    profiles: list[Profile] = Field(default_factory=list)


class OutreachDraft(BaseModel):
    """One contact as written by the Outreach Strategist (before deterministic ranking)."""

    name: str
    company: str
    event_type: str = ""
    outreach_line: str
    rationale: str = ""

    @field_validator("event_type", mode="before")
    @classmethod
    def _coerce_event_type(cls, value: Any) -> str:
        if value in (None, ""):
            return ""
        try:
            return normalize_event_type(value)
        except ValueError:
            return str(value)


class OutreachDraftList(BaseModel):
    """Output schema of the Outreach Strategist task."""

    contacts: list[OutreachDraft] = Field(default_factory=list)


class Contact(BaseModel):
    """A ranked contact: trigger event + background + first outreach line."""

    name: str
    title: str
    company: str
    event_type: str
    headline: str
    hook: str
    signal_date: str
    days_since_signal: int
    seniority_tier: str
    seniority_score: float
    recency_score: float
    score: float
    background: str
    outreach_line: str
    source_url: str | None = None
    profile_found: bool = True


class ContactList(BaseModel):
    """Final, ranked output of the pipeline."""

    contacts: list[Contact] = Field(default_factory=list)
