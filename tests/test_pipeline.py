"""Unit tests for the deterministic merge / rank / template logic."""

from datetime import date

import pytest

from gtm_crew.demo_data import demo_profiles, demo_signals
from gtm_crew.models import OutreachDraft, Profile, Role, Signal, normalize_event_type
from gtm_crew.pipeline import (
    UNKNOWN_TITLE,
    apply_outreach_drafts,
    build_background,
    build_contact_list,
    days_since,
    merge,
    normalize_name,
    parse_date,
    parse_json_block,
    possessive,
    previous_company,
    rank,
    recency_score,
    render_outreach_line,
    seniority,
    title_from_headline,
)

TODAY = date(2026, 9, 6)


# ----------------------------------------------------------------- scoring primitives


@pytest.mark.parametrize(
    "title, tier",
    [
        ("Chief Revenue Officer", "c_level"),
        ("Co-founder and CEO", "c_level"),
        ("President", "c_level"),
        ("SVP Sales", "executive_vp"),
        ("Executive Vice President, Operations", "executive_vp"),
        ("VP Sales", "vp"),
        ("Vice President of Marketing", "vp"),
        ("Head of Product", "director"),
        ("Regional Sales Director, EMEA", "director"),
        ("Operations Manager", "manager"),
        ("Tech Lead", "manager"),
        ("Account Executive", "individual_contributor"),
        ("Title unknown", "individual_contributor"),
    ],
)
def test_seniority_tiers(title: str, tier: str) -> None:
    assert seniority(title)[0] == tier


def test_seniority_scores_are_ordered() -> None:
    scores = [seniority(t)[1] for t in ("CEO", "SVP Sales", "VP Sales", "Director", "Manager", "Analyst")]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)


def test_recency_decays_linearly_and_stays_positive_inside_window() -> None:
    assert recency_score(0, 30) == 1.0
    assert recency_score(30, 30) > 0.0
    assert recency_score(31, 30) < recency_score(30, 30)
    assert recency_score(10, 30) > recency_score(20, 30)
    assert recency_score(200, 30) == 0.0


def test_recency_rejects_bad_window() -> None:
    with pytest.raises(ValueError):
        recency_score(1, 0)


def test_days_since_handles_iso_datetime_and_future_dates() -> None:
    assert days_since("2026-09-01", TODAY) == 5
    assert days_since("2026-09-01T12:30:00Z", TODAY) == 5
    assert days_since("2026-09-10", TODAY) == 0
    assert parse_date("2026-08-31T23:00:00+00:00") == date(2026, 8, 31)


def test_normalize_name() -> None:
    assert normalize_name("  Priya  Raman ") == "priya raman"
    assert normalize_name("O'Brien, Mary-Jane") == normalize_name("obrien maryjane")


def test_possessive() -> None:
    assert possessive("Acme") == "Acme's"
    assert possessive("Lumen Analytics") == "Lumen Analytics'"


@pytest.mark.parametrize(
    "headline, name, expected",
    [
        ("Lumen Analytics hires Aisha Karim as Head of Partnerships", "Aisha Karim", "Head of Partnerships"),
        ("Northwind Robotics names Priya Raman Chief Revenue Officer", "Priya Raman", "Chief Revenue Officer"),
        ("Acme appoints Jo Bloggs as its new CFO, effective today", "Jo Bloggs", "new CFO"),
        ("Acme raises $10M; Jo Bloggs, CEO, said the round closed quickly", "Jo Bloggs", "CEO"),
        ("Acme raises $10M Series A", "Jo Bloggs", None),
    ],
)
def test_title_from_headline(headline: str, name: str, expected: str | None) -> None:
    assert title_from_headline(headline, name) == expected


def test_normalize_event_type_synonyms() -> None:
    assert normalize_event_type("Leadership Hire") == "leadership_hire"
    assert normalize_event_type("funding round") == "funding"
    assert normalize_event_type("Product-Launch") == "product_launch"
    assert normalize_event_type("new office") == "expansion"
    with pytest.raises(ValueError):
        normalize_event_type("acquisition")


# ----------------------------------------------------------------- background + templates


def _profile() -> Profile:
    return Profile(
        name="Priya Raman",
        current_title="Chief Revenue Officer",
        current_company="Northwind Robotics",
        roles=[
            Role(title="SVP Sales", company="Atlas Dynamics", start="2022-01", end="2026-07"),
            Role(title="Chief Revenue Officer", company="Northwind Robotics", start="2026-08"),
        ],
        education=["MBA, Wharton"],
    )


def _signal(**overrides) -> Signal:
    payload = dict(
        company="Northwind Robotics",
        event_type="leadership_hire",
        headline="Northwind Robotics names Priya Raman Chief Revenue Officer",
        date="2026-09-03",
        hook="CRO appointment",
        people=["Priya Raman"],
    )
    payload.update(overrides)
    return Signal(**payload)


def test_previous_company_skips_current_employer() -> None:
    assert previous_company(_profile()) == "Atlas Dynamics"


def test_background_lists_most_recent_role_first() -> None:
    text = build_background(_profile())
    assert text.startswith("Chief Revenue Officer, Northwind Robotics (2026-08-present)")
    assert "SVP Sales, Atlas Dynamics (2022-01-2026-07)" in text
    assert text.endswith("Education: MBA, Wharton")
    assert build_background(None) == "No profile found in the people scope."


def test_outreach_line_uses_signal_and_prior_company() -> None:
    line = render_outreach_line(_signal(), _profile(), "Priya Raman", "Chief Revenue Officer")
    assert line.startswith("Priya, congrats on stepping into the Chief Revenue Officer role at Northwind Robotics")
    assert "after your time at Atlas Dynamics" in line


@pytest.mark.parametrize("event_type", ["funding", "product_launch", "expansion"])
def test_outreach_templates_cover_every_event_type(event_type: str) -> None:
    line = render_outreach_line(_signal(event_type=event_type, hook="$42M Series B"), None, "Dan Okafor", "CEO")
    assert line.startswith("Dan,")
    assert "$42M Series B" in line
    assert "{" not in line


def test_outreach_line_possessive_for_company_ending_in_s() -> None:
    signal = _signal(event_type="funding", company="Lumen Analytics", hook="$42M Series B")
    line = render_outreach_line(signal, None, "Dan Okafor", "CEO")
    assert "Lumen Analytics' $42M Series B" in line


# ----------------------------------------------------------------- merge + rank


def test_merge_matches_profiles_and_falls_back_when_missing() -> None:
    signals = [_signal(people=["Priya Raman", "Unknown Person"])]
    contacts = merge(signals, [_profile()], window_days=30, today=TODAY)
    by_name = {c.name: c for c in contacts}
    assert by_name["Priya Raman"].profile_found is True
    assert by_name["Priya Raman"].title == "Chief Revenue Officer"
    assert by_name["Unknown Person"].profile_found is False
    assert by_name["Unknown Person"].title == UNKNOWN_TITLE
    assert by_name["Unknown Person"].seniority_tier == "individual_contributor"
    assert "the new role" in by_name["Unknown Person"].outreach_line


def test_merge_infers_title_from_headline_without_profile() -> None:
    signal = _signal(headline="Acme hires Aisha Karim as Head of Partnerships", people=["Aisha Karim"])
    (contact,) = merge([signal], [], window_days=30, today=TODAY)
    assert contact.title == "Head of Partnerships"
    assert contact.seniority_tier == "director"
    assert contact.profile_found is False


def test_merge_keeps_best_signal_per_person() -> None:
    fresh = _signal(date="2026-09-05")
    stale = _signal(date="2026-08-10", event_type="expansion", headline="Older event")
    contacts = merge([stale, fresh], [_profile()], window_days=30, today=TODAY)
    assert len(contacts) == 1
    assert contacts[0].headline == fresh.headline


def test_score_is_recency_times_seniority() -> None:
    contact = merge([_signal(date="2026-09-03")], [_profile()], 30, TODAY)[0]
    assert contact.days_since_signal == 3
    assert contact.recency_score == recency_score(3, 30)
    assert contact.seniority_score == 1.0
    assert contact.score == pytest.approx(contact.recency_score * contact.seniority_score, abs=1e-4)


def test_rank_orders_by_score_then_date_then_name() -> None:
    signals = [
        Signal(company="A", event_type="funding", headline="h", date="2026-09-01", people=["Zed Low"]),
        Signal(company="A", event_type="funding", headline="h", date="2026-09-01", people=["Amy Low"]),
        Signal(company="B", event_type="funding", headline="h", date="2026-09-05", people=["Boss High"]),
    ]
    profiles = [
        Profile(name="Zed Low", current_title="Analyst", current_company="A"),
        Profile(name="Amy Low", current_title="Analyst", current_company="A"),
        Profile(name="Boss High", current_title="CEO", current_company="B"),
    ]
    ranked = rank(merge(signals, profiles, 30, TODAY))
    assert [c.name for c in ranked] == ["Boss High", "Amy Low", "Zed Low"]


def test_build_contact_list_drops_signals_outside_window() -> None:
    signals = [_signal(date="2026-09-05"), _signal(date="2026-06-01", people=["Old Timer"])]
    result = build_contact_list(signals, [_profile()], window_days=30, today=TODAY)
    assert [c.name for c in result.contacts] == ["Priya Raman"]
    kept = build_contact_list(signals, [_profile()], window_days=30, today=TODAY, drop_stale=False)
    assert len(kept.contacts) == 2


def test_demo_fixture_ranking_is_sensible() -> None:
    result = build_contact_list(demo_signals(TODAY), demo_profiles(), window_days=30, today=TODAY)
    names = [c.name for c in result.contacts]
    assert names[0] == "Priya Raman"  # CRO, 3 days old
    assert names.index("Daniel Okafor") < names.index("Mei Lin Chen")  # same signal, CEO before VP
    assert "Aisha Karim" in names  # no profile, still listed
    missing = next(c for c in result.contacts if c.name == "Aisha Karim")
    assert missing.profile_found is False
    assert missing.title == "Head of Partnerships"  # inferred from the headline
    assert all(c.days_since_signal <= 30 for c in result.contacts)
    scores = [c.score for c in result.contacts]
    assert scores == sorted(scores, reverse=True)


def test_apply_outreach_drafts_overlays_matching_names_only() -> None:
    result = build_contact_list(demo_signals(TODAY), demo_profiles(), 30, TODAY)
    drafts = [
        OutreachDraft(name="priya raman", company="Northwind Robotics", outreach_line="Custom opener."),
        OutreachDraft(name="Nobody Here", company="X", outreach_line="Ignored."),
        OutreachDraft(name="Daniel Okafor", company="Lumen Analytics", outreach_line="   "),
    ]
    updated = apply_outreach_drafts(result.contacts, drafts)
    by_name = {c.name: c for c in updated}
    assert by_name["Priya Raman"].outreach_line == "Custom opener."
    assert by_name["Daniel Okafor"].outreach_line.startswith("Daniel, congrats on")
    assert len(updated) == len(result.contacts)


# ----------------------------------------------------------------- LLM output parsing


def test_parse_json_block_handles_fences_and_prose() -> None:
    assert parse_json_block('{"a": 1}') == {"a": 1}
    assert parse_json_block('Here you go:\n```json\n{"a": [1, 2]}\n```\nDone.') == {"a": [1, 2]}
    assert parse_json_block('Result: {"signals": []} thanks') == {"signals": []}
    with pytest.raises(ValueError):
        parse_json_block("no json here")
