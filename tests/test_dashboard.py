"""Headless smoke test of the Streamlit dashboard (skipped if streamlit isn't installed)."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_dashboard_loads_with_prompt():
    at = _app()
    assert any("Run Simulation" in i.value for i in at.info)


def test_dashboard_runs_simulation():
    at = _app()
    at.button[0].click().run()
    assert not at.exception, at.exception
    labels = {m.label for m in at.metric}
    assert {"GPU Utilization", "Avg Slowdown", "Max Wait"} <= labels
    # default selection: FIFO, SJF, EASY Backfill -> 5 metric cards each
    assert len(at.metric) == 15


def test_results_survive_rerun_from_other_widgets():
    """Regression: changing the Gantt selector used to clear the results."""
    at = _app()
    at.button[0].click().run()
    at.selectbox[0].select("SJF").run()
    assert not at.exception, at.exception
    assert len(at.metric) == 15


def test_dashboard_runs_preemptive_scheduler():
    at = _app()
    labels = [c.label for c in at.checkbox]
    at.checkbox[labels.index("Priority (preemptive)")].check().run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert len(at.metric) == 20  # 4 schedulers x 5 cards
