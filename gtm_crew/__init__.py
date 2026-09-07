"""Multi-agent go-to-market signal pipeline built on CrewAI and a remote MCP retrieval server.

Three agents run in sequence:

1. Signal Hunter   - finds trigger events at target companies (news scope).
2. People Enricher - pulls career records for the people named in those events (people scope).
3. Outreach Strategist - merges both into a ranked contact list with a first outreach line.

``gtm_crew.pipeline`` contains the deterministic merge/rank/template logic that the demo
mode uses directly and that post-processes the crew's output in live mode.
"""

from gtm_crew.models import (
    Contact,
    ContactList,
    OutreachDraft,
    OutreachDraftList,
    Profile,
    ProfileList,
    Role,
    Signal,
    SignalList,
)

__all__ = [
    "Contact",
    "ContactList",
    "OutreachDraft",
    "OutreachDraftList",
    "Profile",
    "ProfileList",
    "Role",
    "Signal",
    "SignalList",
]
