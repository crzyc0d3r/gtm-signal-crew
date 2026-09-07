"""Streamlit UI for the go-to-market signal crew.

    DEMO_MODE=1 streamlit run app.py     # fixtures, no keys
    streamlit run app.py                 # live crew (needs LLM key + SELTZ_API_KEY)

The sidebar lists the three agents and the retrieval scope each one calls. The main
panel updates as each stage finishes and then shows the ranked contact cards.
"""

from __future__ import annotations

import os
import time
from datetime import date

import streamlit as st
from dotenv import load_dotenv

from gtm_crew.agents import AGENT_SUMMARY
from gtm_crew.demo_data import DEMO_COMPANIES, demo_stage_outputs
from gtm_crew.models import Contact, ContactList
from gtm_crew.pipeline import build_contact_list

load_dotenv()

STAGES: tuple[str, ...] = ("Trigger events found", "Profiles enriched", "Outreach list ready")
EVENT_ICONS: dict[str, str] = {
    "leadership_hire": "New leader",
    "funding": "Funding",
    "product_launch": "Launch",
    "expansion": "Expansion",
}


def render_sidebar() -> tuple[list[str], int, bool, str | None]:
    """Agent overview plus run settings. Returns (companies, window_days, demo, mcp_mode)."""
    st.sidebar.title("GTM Signal Crew")
    st.sidebar.caption("Three CrewAI agents, one shared MCP retrieval server.")
    st.sidebar.subheader("Agents")
    for position, agent in enumerate(AGENT_SUMMARY, start=1):
        st.sidebar.markdown(
            f"**{position}. {agent['name']}**  \n"
            f"scope: `{agent['scope']}`  \n"
            f"<small>{agent['job']}</small>",
            unsafe_allow_html=True,
        )
    st.sidebar.divider()
    st.sidebar.subheader("Run settings")
    demo_default = os.getenv("DEMO_MODE") == "1"
    demo = st.sidebar.checkbox("Demo mode (fixtures, no API keys)", value=demo_default)
    companies_text = st.sidebar.text_area("Target companies (one per line)", "\n".join(DEMO_COMPANIES), height=120)
    window_days = st.sidebar.slider("Look-back window (days)", min_value=7, max_value=90, value=30, step=1)
    mcp_mode = st.sidebar.selectbox("MCP mechanism (live runs)", ("auto", "native", "tool"), index=0)
    companies = [line.strip() for line in companies_text.splitlines() if line.strip()]
    return companies, window_days, demo, None if mcp_mode == "auto" else mcp_mode


def render_stage(placeholder: "st.delta_generator.DeltaGenerator", index: int, count: int | None) -> None:
    """Write one stage row: pending, or done with a count."""
    label = STAGES[index]
    if count is None:
        placeholder.markdown(f"{index + 1}. {label} ...")
    else:
        placeholder.markdown(f"{index + 1}. **{label}: {count}**")


def render_card(contact: Contact, position: int) -> None:
    """One ranked contact card."""
    with st.container(border=True):
        left, right = st.columns([5, 1])
        left.markdown(f"**#{position} {contact.name}** - {contact.title}, {contact.company}")
        right.metric("score", f"{contact.score:.2f}")
        st.markdown(
            f"{EVENT_ICONS.get(contact.event_type, contact.event_type)}: {contact.headline}  \n"
            f"<small>{contact.signal_date} ({contact.days_since_signal} days ago) | seniority "
            f"{contact.seniority_tier} {contact.seniority_score:.2f} | recency {contact.recency_score:.2f}</small>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Background:** {contact.background}")
        st.info(contact.outreach_line)
        if contact.source_url:
            st.caption(f"source: {contact.source_url}")


def run_demo_pipeline(window_days: int, placeholders: list) -> ContactList:
    """Fixtures through the deterministic pipeline, pausing briefly between stages."""
    today = date.today()
    signals, profiles = demo_stage_outputs(today)
    render_stage(placeholders[0], 0, len(signals.signals))
    time.sleep(0.3)
    render_stage(placeholders[1], 1, len(profiles.profiles))
    time.sleep(0.3)
    contacts = build_contact_list(signals.signals, profiles.profiles, window_days, today)
    render_stage(placeholders[2], 2, len(contacts.contacts))
    return contacts


def run_live_pipeline(companies: list[str], window_days: int, mcp_mode: str | None, placeholders: list) -> ContactList:
    """Kick off the crew; a task callback advances the stage rows as each task completes."""
    from gtm_crew.crew import run_pipeline
    from gtm_crew.llm import has_llm_credentials
    from gtm_crew.mcp_config import build_retrieval

    if not has_llm_credentials():
        st.error("Set OPENAI_API_KEY or OPENROUTER_API_KEY, or switch on demo mode.")
        st.stop()
    retrieval = build_retrieval(mcp_mode)
    st.caption(f"retrieval: {retrieval.describe()}")
    state = {"stage": 0}

    def on_task_done(output) -> None:  # noqa: ANN001 - crewai TaskOutput
        index = min(state["stage"], len(STAGES) - 1)
        count = _count_items(output)
        render_stage(placeholders[index], index, count)
        state["stage"] += 1

    return run_pipeline(companies, window_days, retrieval=retrieval, task_callback=on_task_done)


def _count_items(output) -> int | None:  # noqa: ANN001 - crewai TaskOutput
    model = getattr(output, "pydantic", None)
    if model is None:
        return None
    for field in ("signals", "profiles", "contacts"):
        items = getattr(model, field, None)
        if items is not None:
            return len(items)
    return None


def main() -> None:
    """Page layout."""
    st.set_page_config(page_title="GTM Signal Crew", layout="wide")
    companies, window_days, demo, mcp_mode = render_sidebar()

    st.title("Go-to-market signal pipeline")
    st.write(
        "Signal Hunter finds trigger events, People Enricher pulls career records, "
        "Outreach Strategist ranks contacts and drafts the first line."
    )
    if not companies:
        st.warning("Add at least one target company in the sidebar.")
        return

    run_clicked = st.button("Run pipeline", type="primary")
    if not run_clicked and "contacts" not in st.session_state:
        st.caption("Press Run pipeline to start.")
        return

    if run_clicked:
        st.subheader("Progress")
        placeholders = [st.empty() for _ in STAGES]
        for index, placeholder in enumerate(placeholders):
            render_stage(placeholder, index, None)
        if demo:
            contacts = run_demo_pipeline(window_days, placeholders)
        else:
            contacts = run_live_pipeline(companies, window_days, mcp_mode, placeholders)
        st.session_state["contacts"] = contacts

    contacts = st.session_state["contacts"]
    st.subheader(f"Ranked contacts ({len(contacts.contacts)})")
    if not contacts.contacts:
        st.info("No contacts within the window.")
    for position, contact in enumerate(contacts.contacts, start=1):
        render_card(contact, position)


main()
