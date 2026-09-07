"""Command-line entry point.

    python run.py --demo                       # fixtures only, no keys needed
    python run.py --companies "Acme, Globex"   # live: LLM + MCP retrieval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date

from dotenv import load_dotenv

from gtm_crew.demo_data import DEMO_COMPANIES, demo_stage_outputs
from gtm_crew.models import ContactList
from gtm_crew.pipeline import build_contact_list, format_contact


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI options."""
    parser = argparse.ArgumentParser(description="Go-to-market signal pipeline (CrewAI + MCP).")
    parser.add_argument("--demo", action="store_true", help="Use fixture data; no LLM or MCP calls.")
    parser.add_argument(
        "--companies",
        default="",
        help="Comma-separated target companies (default: the demo companies).",
    )
    parser.add_argument("--window-days", type=int, default=30, help="Look-back window in days.")
    parser.add_argument("--today", default=None, help="Override today's date (YYYY-MM-DD) for ranking.")
    parser.add_argument("--json", action="store_true", help="Print the ranked list as JSON.")
    parser.add_argument("--limit", type=int, default=0, help="Only print the top N contacts (0 = all).")
    parser.add_argument(
        "--mcp-mode",
        choices=("native", "tool"),
        default=None,
        help="MCP mechanism for live runs (default: GTM_MCP_MODE or interpreter default).",
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose crew logging (live mode).")
    return parser.parse_args(argv)


def split_companies(text: str) -> list[str]:
    """Split a comma-separated list, dropping blanks."""
    return [part.strip() for part in text.split(",") if part.strip()]


def print_contacts(contacts: ContactList, as_json: bool, limit: int) -> None:
    """Render the ranked list to stdout."""
    items = contacts.contacts[:limit] if limit > 0 else contacts.contacts
    if as_json:
        print(json.dumps([c.model_dump() for c in items], indent=2))
        return
    if not items:
        print("No contacts found.")
        return
    print(f"Ranked outreach list ({len(items)} contacts)\n")
    for position, contact in enumerate(items, start=1):
        print(format_contact(contact, position))
        print()


def run_demo(window_days: int, today: date | None) -> ContactList:
    """Offline path: fixtures through the deterministic pipeline."""
    signals, profiles = demo_stage_outputs(today)
    print(f"[1/3] trigger events found : {len(signals.signals)}")
    print(f"[2/3] profiles enriched    : {len(profiles.profiles)}")
    contacts = build_contact_list(signals.signals, profiles.profiles, window_days, today)
    print(f"[3/3] outreach list ready  : {len(contacts.contacts)}\n")
    return contacts


def run_live(companies: list[str], window_days: int, mcp_mode: str | None, verbose: bool, today: date | None) -> ContactList:
    """Live path: CrewAI crew with MCP retrieval."""
    from gtm_crew.crew import STAGE_LABELS, run_pipeline
    from gtm_crew.llm import has_llm_credentials
    from gtm_crew.mcp_config import build_retrieval

    if not has_llm_credentials():
        sys.exit("Set OPENAI_API_KEY or OPENROUTER_API_KEY, or run with --demo.")
    if not os.getenv("SELTZ_API_KEY"):
        print("warning: SELTZ_API_KEY is not set; the MCP server may reject unauthenticated calls.")

    retrieval = build_retrieval(mcp_mode)
    print(f"retrieval: {retrieval.describe()}")
    counter = {"n": 0}

    def on_task_done(output) -> None:  # noqa: ANN001 - crewai TaskOutput
        label = STAGE_LABELS[min(counter["n"], len(STAGE_LABELS) - 1)]
        counter["n"] += 1
        print(f"[{counter['n']}/3] {label}")

    return run_pipeline(
        companies,
        window_days,
        retrieval=retrieval,
        task_callback=on_task_done,
        verbose=verbose,
        today=today,
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    load_dotenv()
    args = parse_args(argv)
    today = date.fromisoformat(args.today) if args.today else None
    companies = split_companies(args.companies) or DEMO_COMPANIES

    if args.demo or os.getenv("DEMO_MODE") == "1":
        contacts = run_demo(args.window_days, today)
    else:
        contacts = run_live(companies, args.window_days, args.mcp_mode, args.verbose, today)

    print_contacts(contacts, args.json, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
