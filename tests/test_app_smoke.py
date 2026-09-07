"""Headless smoke test of the Streamlit app in demo mode (skipped when streamlit is absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"


def test_demo_run_renders_stages_and_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "1")
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.sidebar.checkbox[0].value is True

    app.button[0].click().run()
    assert not app.exception
    markdown = "\n".join(block.value for block in app.markdown)
    assert "Trigger events found: 6" in markdown
    assert "Profiles enriched: 6" in markdown
    assert "Outreach list ready" in markdown
    assert "#1 Priya Raman" in markdown
    assert any("congrats" in block.value.lower() for block in app.info)
