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
    gantt = next(s for s in at.selectbox if s.label.startswith("Select scheduler"))
    gantt.select("SJF").run()
    assert not at.exception, at.exception
    assert len(at.metric) == 15


def test_dashboard_runs_preemptive_scheduler():
    at = _app()
    labels = [c.label for c in at.checkbox]
    at.checkbox[labels.index("Priority (preemptive)")].check().run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert len(at.metric) == 20  # 4 schedulers x 5 cards


def test_dashboard_cluster_controls():
    """Three 2-GPU nodes with worst-fit placement; Gantt rows by node."""
    at = _app()
    sliders = {s.label: s for s in at.slider}
    sliders["Nodes"].set_value(3).run()
    next(s for s in at.select_slider if s.label == "GPUs per node").set_value(2).run()
    next(s for s in at.selectbox if s.label == "Placement policy").select("worst_fit").run()
    next(s for s in at.selectbox if s.label == "Arrival pattern").select("bursty").run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    next(s for s in at.selectbox if s.label == "GPU type").select("H100").run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any("3 nodes × 2 H100 GPUs" in c.value for c in at.caption)
    assert any("bursty arrivals" in c.value for c in at.caption)
    at.radio[0].set_value("Node").run()
    assert not at.exception, at.exception


def test_dashboard_service_tiers_and_quota():
    at = _app()
    for i, tier in enumerate(["gold", "silver", "spot"]):
        next(s for s in at.selectbox if s.label == f"tenant_{i}").select(tier).run()
    next(c for c in at.checkbox if c.label == "Limit GPUs per tenant").check().run()
    labels = [c.label for c in at.checkbox]
    at.checkbox[labels.index("Priority (preemptive)")].check().run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert not any("Assign tenants to service tiers" in i.value for i in at.info)
    assert len(at.dataframe) >= 2  # tier table + summary


def test_dashboard_runs_mig_nodes_and_small_jobs():
    at = _app()
    next(c for c in at.checkbox if c.label == "Add jobs that need part of a GPU").check().run()
    next(s for s in at.slider if s.label == "Nodes split into MIG instances").set_value(1).run()
    assert any("= 24 instances on 8 GPUs." in c.value for c in at.caption)
    at.button[0].click().run()
    assert not at.exception, at.exception
    labels = [m.label for m in at.metric]
    assert labels.count("Avg Wait, part of a GPU") == 3
    assert labels.count("Avg Wait, whole GPUs") == 3
    assert any("1 node(s) as MIG 2g" in c.value for c in at.caption)
