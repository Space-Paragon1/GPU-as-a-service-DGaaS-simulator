"""Tests for the shared runner used by the CLI and the dashboard."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from gdaas_sim.runner import SCHEDULERS, make_scheduler, percentile, run_one
from gdaas_sim.workloads.synthetic import WorkloadConfig

REPO_ROOT = Path(__file__).resolve().parent.parent

SUMMARY_KEYS = {
    "scheduler", "scheduler_label", "seed", "load", "arrival_rate", "total_gpus", "n_jobs",
    "sim_end_time", "jobs_arrived", "jobs_finished", "jobs_unfinished", "warmup_jobs",
    "warmup_time", "utilization",
    "avg_wait", "p50_wait", "p95_wait", "p99_wait", "max_wait", "avg_turnaround",
    "avg_slowdown", "p95_slowdown", "sla_wait_violations", "sla_deadline_violations",
    "jain_slowdown", "jain_gpu_time", "fair_share_gap", "preemptions", "wasted_gpu_time",
    "useful_utilization", "billed_cost", "capacity_cost", "cost_per_work", "avg_job_cost",
}


def test_percentile_interpolates():
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([5.0], 95) == pytest.approx(5.0)
    assert percentile([], 95) is None


def test_unknown_scheduler_raises():
    with pytest.raises(ValueError, match="Unknown scheduler 'lottery'"):
        make_scheduler("lottery")


@pytest.mark.parametrize("name", list(SCHEDULERS))
def test_run_one_summary(name):
    wl = WorkloadConfig(n_jobs=100, seed=1).with_load(0.8, 8)
    r = run_one(name, 8, wl)
    assert set(r.summary) == SUMMARY_KEYS
    assert r.summary["scheduler"] == name
    assert r.summary["load"] == pytest.approx(0.8)
    assert r.summary["jobs_finished"] == 100
    assert r.summary["jobs_unfinished"] == 0
    assert 0.0 < r.summary["utilization"] <= 1.0
    assert r.summary["avg_slowdown"] >= 1.0
    assert r.summary["max_wait"] >= r.summary["p95_wait"] >= r.summary["p50_wait"]


def test_run_one_with_end_time_reports_unfinished():
    wl = WorkloadConfig(n_jobs=300, seed=1).with_load(1.2, 8)  # overloaded
    r = run_one("fifo", 8, wl, end_time=200.0)
    s = r.summary
    assert s["jobs_unfinished"] > 0
    assert s["jobs_finished"] + s["jobs_unfinished"] == s["jobs_arrived"]
    assert s["sim_end_time"] == 200.0


# -------------------------------------------------------------------------
# Phase 1 exit criteria: metrics must respond to the scheduler under contention
# -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def contended_results():
    wl = WorkloadConfig(n_jobs=600, seed=1).with_load(0.95, 16)
    return {name: run_one(name, 16, wl).summary for name in SCHEDULERS}


@pytest.mark.parametrize("metric", ["utilization", "avg_slowdown", "max_wait", "jain_slowdown"])
def test_metric_differs_between_schedulers(contended_results, metric):
    values = {round(s[metric], 6) for s in contended_results.values()}
    assert len(values) > 1, f"{metric} is identical for every scheduler"


def test_sjf_has_lower_slowdown_than_fifo(contended_results):
    assert contended_results["sjf"]["avg_slowdown"] < contended_results["fifo"]["avg_slowdown"]


# -------------------------------------------------------------------------
# CLI smoke test
# -------------------------------------------------------------------------

def test_cli_end_to_end(tmp_path):
    outdir = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "experiments" / "run_experiment.py"),
         "--n_jobs", "60", "--seeds", "1", "2", "--loads", "0.6", "0.9",
         "--schedulers", "fifo", "backfill", "--outdir", str(outdir), "--run_name", "smoke",
         "--workers", "2"],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    (run_dir,) = outdir.iterdir()  # each run gets its own directory
    assert run_dir.name.endswith("-smoke")
    df = pd.read_csv(run_dir / "results.csv")
    assert len(df) == 8
    assert set(df["scheduler"]) == {"fifo", "backfill"}
    assert sorted(df["load"].round(6).unique()) == [0.6, 0.9]
    summary = pd.read_csv(run_dir / "summary.csv")
    assert len(summary) == 4 and set(summary["seeds"]) == {2}
    assert {"avg_wait", "avg_wait_ci95"} <= set(summary.columns)
    for name in ("avg_slowdown.png", "cost_tradeoff.png", "config.yaml", "run.json"):
        assert (run_dir / name).exists(), name
    assert "95% CI" in proc.stdout


def test_cli_replays_a_trace(tmp_path):
    trace = tmp_path / "trace.csv"
    trace.write_text("arrival_time,duration,gpus_required\n"
                     + "".join(f"{i * 3},{5 + i % 7},{1 + i % 2}\n" for i in range(40)))
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "experiments" / "run_experiment.py"),
         "--trace", str(trace), "--n_jobs", "20", "--seeds", "0", "1", "--total_gpus", "4",
         "--schedulers", "fifo", "--workers", "1", "--outdir", str(tmp_path / "out")],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "trace.csv: 40 jobs, windows of 20" in proc.stdout
    (run_dir,) = (tmp_path / "out").iterdir()
    df = pd.read_csv(run_dir / "results.csv")
    assert list(df["n_jobs"]) == [20, 20] and list(df["seed"]) == [0, 1]


def test_cli_bad_config_exits_with_error(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("total_gpu: 16\n")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "experiments" / "run_experiment.py"),
         "--config", str(bad)],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode != 0
    assert "unknown key" in proc.stderr


def test_make_scheduler_passes_params():
    s = make_scheduler("sjf", starvation_threshold=25.0)
    assert s.starvation_threshold == 25.0


def test_make_scheduler_bad_param_raises():
    with pytest.raises(ValueError, match="Invalid parameters for scheduler 'fifo'"):
        make_scheduler("fifo", starvation_threshold=25.0)


def test_fair_share_has_lowest_gap_with_skewed_tenants():
    wl = WorkloadConfig(n_jobs=600, seed=1, tenant_mix=(0.7, 0.2, 0.1)).with_load(0.95, 16)
    gaps = {name: run_one(name, 16, wl).summary["fair_share_gap"] for name in ("fifo", "fair")}
    assert gaps["fair"] < gaps["fifo"]


def test_run_one_on_a_heterogeneous_cluster():
    spec = {"nodes": [{"type": "H100", "nodes": 2, "gpus_per_node": 4},
                      {"type": "L4", "nodes": 2, "gpus_per_node": 4}]}
    wl = WorkloadConfig(n_jobs=150, seed=3, gpu_type_choices=[[], ["H100"]]).with_load(
        0.8, total_gpus=2 * 4 * 2.0 + 2 * 4 * 0.35
    )
    r = run_one("backfill", workload=wl, cluster=spec)
    assert r.total_gpus == 16 and r.summary["total_gpus"] == 16
    assert r.summary["load"] == pytest.approx(0.8)
    assert r.summary["jobs_finished"] == 150
    assert {j.gpu_type for j in r.jobs} == {"H100", "L4"}
    assert all(j.gpu_type == "H100" for j in r.jobs if j.allowed_gpu_types == ("H100",))


def test_run_one_needs_a_workload_and_a_cluster():
    with pytest.raises(ValueError, match="workload"):
        run_one("fifo", 4)
    with pytest.raises(ValueError, match="total_gpus or cluster nodes"):
        run_one("fifo", workload=WorkloadConfig(n_jobs=5))


def test_register_scheduler(monkeypatch):
    from gdaas_sim import runner
    from gdaas_sim.runner import register_scheduler
    from gdaas_sim.scheduler.fifo import FIFOScheduler

    # Work on copies of the registry, so the test leaves it unchanged
    monkeypatch.setattr(runner, "SCHEDULERS", dict(runner.SCHEDULERS))
    monkeypatch.setattr(runner, "SCHEDULER_LABELS", dict(runner.SCHEDULER_LABELS))
    register_scheduler("_probe", FIFOScheduler, label="Probe")
    register_scheduler("_probe", FIFOScheduler, label="Probe")  # same factory: fine
    wl = WorkloadConfig(n_jobs=30, seed=1).with_load(0.5, 4)
    assert run_one("_probe", 4, wl).summary["scheduler_label"] == "Probe"
    with pytest.raises(ValueError, match="already registered"):
        register_scheduler("_probe", make_scheduler)
    with pytest.raises(ValueError, match="non-empty"):
        register_scheduler("", FIFOScheduler)
    with pytest.raises(ValueError, match="callable"):
        register_scheduler("_other", "fifo")
