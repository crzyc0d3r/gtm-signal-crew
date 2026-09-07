"""Deterministic post-processing: merge signals with profiles, rank, write outreach lines.

Everything in this module is pure Python (no LLM, no network) so it can be unit tested.
It is used in two places:

* demo mode feeds the fixture signals/profiles straight through ``build_contact_list``;
* live mode takes the three crew task outputs, re-ranks them deterministically with
  ``build_contact_list`` and overlays the Outreach Strategist's hand-written lines
  with ``apply_outreach_drafts``.

Ranking: ``score = recency_score * seniority_score`` where recency decays linearly
over the search window and seniority is looked up from the person's current title.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Iterable

from gtm_crew.models import (
    Contact,
    ContactList,
    OutreachDraft,
    Profile,
    Role,
    Signal,
)

# (tier name, score, regex patterns). Order matters: "vice president" must win over
# the c-level "president" pattern, and "svp" must win over "vp".
SENIORITY_TIERS: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    ("executive_vp", 0.85, (r"\bevp\b", r"\bsvp\b", r"executive vice president", r"senior vice president")),
    ("vp", 0.7, (r"\bvp\b", r"vice president")),
    (
        "c_level",
        1.0,
        (
            r"\bchief\b",
            r"\bceo\b",
            r"\bcfo\b",
            r"\bcoo\b",
            r"\bcro\b",
            r"\bcmo\b",
            r"\bcto\b",
            r"\bcpo\b",
            r"\bciso\b",
            r"founder",
            r"\bpresident\b",
            r"managing director",
            r"general manager",
            r"\bowner\b",
        ),
    ),
    ("director", 0.55, (r"\bhead of\b", r"\bhead\b", r"director")),
    ("manager", 0.35, (r"\bmanager\b", r"\blead\b", r"\bprincipal\b")),
)
DEFAULT_TIER: tuple[str, float] = ("individual_contributor", 0.2)

OUTREACH_TEMPLATES: dict[str, str] = {
    "leadership_hire": (
        "{first_name}, congrats on stepping into the {title} role at {company}{prior}. "
        "Most leaders use the first 90 days to reset priorities - happy to share what "
        "peers in similar seats are changing first."
    ),
    "funding": (
        "{first_name}, congrats on {company_possessive} {hook}. Teams that just raised usually "
        "scale hiring and process at the same time - would it help to compare notes on "
        "what others did in the quarter after their round?"
    ),
    "product_launch": (
        "{first_name}, saw the {hook} at {company}. A launch like that usually changes "
        "what the team needs next - open to a quick exchange on how similar launches "
        "played out elsewhere?"
    ),
    "expansion": (
        "{first_name}, noticed {company_possessive} {hook}. New markets stretch every team "
        "involved - would a short comparison with others who made the same move be useful?"
    ),
}

_NAME_STRIP_RE = re.compile(r"[^a-z0-9 ]+")
_WS_RE = re.compile(r"\s+")
UNKNOWN_TITLE = "Title unknown"


# --------------------------------------------------------------------------- helpers


def normalize_name(name: str) -> str:
    """Lower-case, strip punctuation and collapse whitespace so names can be matched."""
    return _WS_RE.sub(" ", _NAME_STRIP_RE.sub("", name.lower())).strip()


def possessive(name: str) -> str:
    """``Acme's`` / ``Lumen Analytics'``."""
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def title_from_headline(text: str, name: str) -> str | None:
    """Best-effort job title for ``name`` from a hire headline such as
    ``"Acme hires Jane Doe as Head of Partnerships"`` or ``"Acme names Jane Doe CRO"``."""
    escaped = re.escape(name)
    patterns = (
        rf"{escaped}\s+(?:as|to be|to become)\s+(?:its\s+|the\s+)?(.+?)(?:[.,;]|$)",
        rf"(?:names|appoints|promotes|taps|hires|welcomes)\s+{escaped}\s+(?:as\s+)?(?:its\s+|the\s+)?(.+?)(?:[.,;]|$)",
        rf"{escaped},\s+(?:its\s+|the\s+)?(.+?)(?:[.,;]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            title = match.group(1).strip()
            title = re.sub(r"\s+at\s+[A-Z].*$", "", title)  # drop a trailing "at Acme"
            if 1 <= len(title.split()) <= 8:
                return title
    return None


def parse_date(value: str) -> date:
    """Parse ``YYYY-MM-DD`` or an ISO datetime (``2026-09-01T00:00:00Z``) into a date."""
    text = value.strip()
    if len(text) >= 10:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            pass
    return datetime.fromisoformat(text.replace("Z", "+00:00")).date()


def days_since(signal_date: str, today: date) -> int:
    """Whole days between the signal and ``today``; future-dated signals count as 0."""
    return max(0, (today - parse_date(signal_date)).days)


def recency_score(days: int, window_days: int) -> float:
    """Linear decay from 1.0 (today) to just above 0 at the edge of the window.

    ``1 - days / (window_days + 1)`` keeps a signal on the last day of the window
    strictly positive, so it still outranks anything older than the window (0.0).
    """
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    return round(max(0.0, 1.0 - days / (window_days + 1)), 4)


def seniority(title: str) -> tuple[str, float]:
    """Return ``(tier, score)`` for a job title, based on keyword tiers."""
    text = title.lower()
    for tier, score, patterns in SENIORITY_TIERS:
        if any(re.search(pattern, text) for pattern in patterns):
            return tier, score
    return DEFAULT_TIER


def _role_sort_key(role: Role) -> str:
    # Current roles (no end) first, then most recent start first.
    current = "1" if role.end is None else "0"
    return f"{current}{role.start or ''}"


def sort_roles(roles: Iterable[Role]) -> list[Role]:
    """Most recent role first."""
    return sorted(roles, key=_role_sort_key, reverse=True)


def previous_company(profile: Profile) -> str | None:
    """The most recent employer that differs from the current one, if any."""
    current = normalize_name(profile.current_company)
    for role in sort_roles(profile.roles):
        if normalize_name(role.company) != current:
            return role.company
    return None


def format_role(role: Role) -> str:
    """``Title, Company (2021-present)``."""
    if role.start or role.end:
        span = f" ({role.start or '?'}-{role.end or 'present'})"
    else:
        span = ""
    return f"{role.title}, {role.company}{span}"


def build_background(profile: Profile | None, max_roles: int = 3) -> str:
    """One-line career summary used on the contact card."""
    if profile is None:
        return "No profile found in the people scope."
    roles = [format_role(role) for role in sort_roles(profile.roles)[:max_roles]]
    text = "; ".join(roles) if roles else f"{profile.current_title}, {profile.current_company}"
    if profile.education:
        text += f". Education: {'; '.join(profile.education[:2])}"
    return text


def render_outreach_line(signal: Signal, profile: Profile | None, name: str, title: str) -> str:
    """Fill the template for the signal's event type."""
    template = OUTREACH_TEMPLATES[signal.event_type]
    prior = ""
    if profile is not None:
        prev = previous_company(profile)
        if prev:
            prior = f" after your time at {prev}"
    if title == UNKNOWN_TITLE:
        title = "new"
    return template.format(
        first_name=name.split()[0] if name.split() else name,
        title=title,
        company=signal.company,
        company_possessive=possessive(signal.company),
        hook=signal.hook or signal.headline,
        prior=prior,
    )


# --------------------------------------------------------------------------- merge + rank


def index_profiles(profiles: Iterable[Profile]) -> dict[str, Profile]:
    """Map normalized name -> profile (first one wins on duplicates)."""
    index: dict[str, Profile] = {}
    for profile in profiles:
        index.setdefault(normalize_name(profile.name), profile)
    return index


def build_contact(
    signal: Signal,
    name: str,
    profile: Profile | None,
    window_days: int,
    today: date,
) -> Contact:
    """Score one (signal, person) pair and render its card."""
    if profile is not None:
        title = profile.current_title
    else:
        title = (
            title_from_headline(signal.headline, name)
            or title_from_headline(signal.summary, name)
            or UNKNOWN_TITLE
        )
    tier, seniority_value = seniority(title)
    days = days_since(signal.date, today)
    recency_value = recency_score(days, window_days)
    return Contact(
        name=profile.name if profile else name,
        title=title,
        company=signal.company,
        event_type=signal.event_type,
        headline=signal.headline,
        hook=signal.hook or signal.headline,
        signal_date=parse_date(signal.date).isoformat(),
        days_since_signal=days,
        seniority_tier=tier,
        seniority_score=seniority_value,
        recency_score=recency_value,
        score=round(recency_value * seniority_value, 4),
        background=build_background(profile),
        outreach_line=render_outreach_line(signal, profile, name, title),
        source_url=signal.source_url,
        profile_found=profile is not None,
    )


def merge(
    signals: Iterable[Signal],
    profiles: Iterable[Profile],
    window_days: int,
    today: date,
) -> list[Contact]:
    """Join every person named in a signal with their profile; keep the best signal per person."""
    index = index_profiles(profiles)
    best: dict[str, Contact] = {}
    for signal in signals:
        for name in signal.people:
            key = normalize_name(name)
            contact = build_contact(signal, name, index.get(key), window_days, today)
            existing = best.get(key)
            if existing is None or contact.score > existing.score:
                best[key] = contact
    return list(best.values())


def rank(contacts: Iterable[Contact]) -> list[Contact]:
    """Highest score first; ties broken by most recent signal, then name."""
    return sorted(contacts, key=lambda c: (-c.score, -_date_ordinal(c.signal_date), c.name))


def _date_ordinal(value: str) -> int:
    return parse_date(value).toordinal()


def build_contact_list(
    signals: Iterable[Signal],
    profiles: Iterable[Profile],
    window_days: int,
    today: date | None = None,
    drop_stale: bool = True,
) -> ContactList:
    """Merge, rank and (optionally) drop contacts whose signal is older than the window."""
    today = today or date.today()
    contacts = rank(merge(signals, profiles, window_days, today))
    if drop_stale:
        contacts = [c for c in contacts if c.days_since_signal <= window_days]
    return ContactList(contacts=contacts)


def apply_outreach_drafts(contacts: Iterable[Contact], drafts: Iterable[OutreachDraft]) -> list[Contact]:
    """Overlay LLM-written outreach lines onto deterministically ranked contacts.

    Names are matched after normalization; drafts for unknown people are ignored and
    contacts without a draft keep the template line.
    """
    by_name = {normalize_name(d.name): d for d in drafts if d.outreach_line.strip()}
    result: list[Contact] = []
    for contact in contacts:
        draft = by_name.get(normalize_name(contact.name))
        if draft is None:
            result.append(contact)
        else:
            result.append(contact.model_copy(update={"outreach_line": draft.outreach_line.strip()}))
    return result


# --------------------------------------------------------------------------- LLM output parsing

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json_block(text: str) -> dict:
    """Extract the first JSON object from raw LLM text (handles code fences and prose)."""
    candidate = text.strip()
    fenced = _FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in text")
    return json.loads(candidate[start : end + 1])


def format_contact(contact: Contact, position: int) -> str:
    """Plain-text card for the terminal."""
    lines = [
        f"{position}. {contact.name} - {contact.title}, {contact.company}   score {contact.score:.2f}",
        f"   signal     : [{contact.event_type}] {contact.headline} ({contact.signal_date}, "
        f"{contact.days_since_signal}d ago)",
        f"   background : {contact.background}",
        f"   opener     : {contact.outreach_line}",
    ]
    if contact.source_url:
        lines.append(f"   source     : {contact.source_url}")
    return "\n".join(lines)
