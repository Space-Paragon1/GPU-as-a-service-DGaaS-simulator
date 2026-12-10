"""Warm-up cutoff: the first arrivals are left out of the results."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gdaas_sim import ExperimentConfig, TraceWorkload
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.runner import run_one
from gdaas_sim.sim.engine import Job
from gdaas_sim.sweep import run_sweep
from gdaas_sim.workloads.synthetic import WorkloadConfig

GPUS = 16
WORKLOAD = WorkloadConfig(n_jobs=400, seed=3).with_load(0.9, total_gpus=GPUS)


def _job(arrival, job_id="j"):
    return Job(job_id=job_id, tenant_id="t", arrival_time=arrival, duration=1.0,
               gpus_required=2)


def test_without_warmup_every_job_counts():
    s = run_one("fifo", GPUS, WORKLOAD).summary
    assert s["warmup_jobs"] == 0 and s["warmup_time"] == 0.0
    assert s == run_one("fifo", GPUS, WORKLOAD, warmup_jobs=0).summary


def test_warmup_leaves_early_jobs_out_of_job_statistics():
    r = run_one("fifo", GPUS, WORKLOAD, warmup_jobs=100)
    cutoff = sorted(j.arrival_time for j in r.jobs)[100]
    kept = [j for j in r.jobs if j.arrival_time >= cutoff]
    waits = [j.start_time - j.arrival_time for j in kept]
    s = r.summary
    assert s["warmup_time"] == cutoff
    assert s["warmup_jobs"] == 100
    assert s["avg_wait"] == pytest.approx(np.mean(waits))
    assert s["max_wait"] == pytest.approx(max(waits))
    assert s["p95_wait"] == pytest.approx(np.percentile(waits, 95))
    # Run counts still cover every job
    assert s["jobs_arrived"] == s["jobs_finished"] == 400


def test_warmup_utilization_covers_the_time_after_the_cutoff():
    r = run_one("sjf", GPUS, WORKLOAD, warmup_jobs=100)
    start, end = r.summary["warmup_time"], r.sim_end
    busy = sum(j.gpus_required * max(0.0, j.finish_time - max(j.start_time, start))
               for j in r.jobs)
    assert r.summary["utilization"] == pytest.approx(busy / (GPUS * (end - start)))


def test_warmup_removes_the_empty_start_bias():
    # The cluster starts empty, so early jobs wait less than in steady state.
    # Leaving them out raises the average wait at high load: not in every run,
    # but on average over seeds (22 of 30 seeds, +1.5 on average, when checked).
    diffs = []
    for seed in range(1, 21):
        wl = WorkloadConfig(n_jobs=400, seed=seed).with_load(0.9, total_gpus=GPUS)
        without = run_one("fifo", GPUS, wl).summary["avg_wait"]
        with_warmup = run_one("fifo", GPUS, wl, warmup_jobs=100).summary["avg_wait"]
        diffs.append(with_warmup - without)
    assert np.mean(diffs) > 0


def test_time_integrals_start_at_the_cutoff():
    m = MetricsCollector(warmup=5.0)
    m._current_busy_gpus = 4
    m._record_interval(3.0)    # entirely before the cutoff
    assert m.busy_gpu_time == 0.0
    m._record_interval(10.0)   # 5 of these 7 time units are after it
    assert m.busy_gpu_time == pytest.approx(20.0)


def test_preemptions_and_waste_count_from_the_cutoff():
    m = MetricsCollector(warmup=5.0)
    m.on_job_preempt(_job(0.0, "a"), now=3.0)
    m.on_wasted_gpu_time(_job(0.0, "a"), 2.0, now=3.0)
    assert m.preemptions == 0 and m.wasted_gpu_time == 0.0
    m.on_job_preempt(_job(0.0, "a"), now=6.0)
    m.on_wasted_gpu_time(_job(0.0, "a"), 2.0, now=6.0)
    assert m.preemptions == 1 and m.wasted_gpu_time == 2.0


def test_preemptive_run_with_warmup_conserves_counts():
    wl = WorkloadConfig(n_jobs=300, seed=2, tenant_tiers={"tenant_0": "gold",
                                                          "tenant_2": "spot"}
                        ).with_load(0.9, total_gpus=GPUS)
    full = run_one("priority-preempt", GPUS, wl).summary
    cut = run_one("priority-preempt", GPUS, wl, warmup_jobs=60).summary
    assert cut["warmup_jobs"] == 60
    assert cut["preemptions"] <= full["preemptions"]
    assert cut["wasted_gpu_time"] <= full["wasted_gpu_time"]
    assert 0 < cut["useful_utilization"] <= cut["utilization"] <= 1


def test_simultaneous_arrivals_at_the_cutoff_are_measured(tmp_path):
    path = tmp_path / "trace.csv"
    rows = [0, 1, 1, 1] + list(range(2, 20))
    path.write_text("arrival_time,duration,gpus_required\n"
                    + "".join(f"{t},3,1\n" for t in rows))
    s = run_one("fifo", 4, TraceWorkload(path)).summary
    cut = run_one("fifo", 4, TraceWorkload(path), warmup_jobs=2).summary
    # The third arrival is at t=1 along with two others, so only one job precedes it
    assert cut["warmup_time"] == 1.0
    assert cut["warmup_jobs"] == 1
    assert s["warmup_jobs"] == 0


@pytest.mark.parametrize("bad", [-1, 400, 500])
def test_run_one_rejects_bad_warmup(bad):
    with pytest.raises(ValueError, match="warmup_jobs"):
        run_one("fifo", GPUS, WORKLOAD, warmup_jobs=bad)


@pytest.mark.parametrize("bad", [-1, 800, 1.5, "10"])
def test_config_rejects_bad_warmup(bad):
    with pytest.raises(ValueError, match="warmup_jobs"):
        ExperimentConfig(n_jobs=800, warmup_jobs=bad)


def test_config_and_sweep_apply_warmup(tmp_path):
    cfg = ExperimentConfig(n_jobs=150, warmup_jobs=30, seeds=[1], loads=[0.8],
                           schedulers=["fifo", "backfill"], workers=1)
    rows = run_sweep(cfg)
    assert [r["warmup_jobs"] for r in rows] == [30, 30]
    cfg.save_yaml(tmp_path / "config.yaml")
    assert ExperimentConfig.from_yaml(tmp_path / "config.yaml").warmup_jobs == 30


def test_cli_flag_sets_warmup():
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "run_experiment_cli", root / "experiments" / "run_experiment.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.parse_config(["--warmup_jobs", "50"]).warmup_jobs == 50
    assert cli.parse_config([]).warmup_jobs == 0


def test_snapshot_utilization_uses_the_window():
    from gdaas_sim.cluster.cluster import GPUCluster

    m = MetricsCollector(warmup=5.0)
    m._current_busy_gpus = 4
    cluster = GPUCluster(total_gpus=8)
    assert m.snapshot_utilization(3.0, cluster) == 0.0
    assert m.snapshot_utilization(15.0, cluster) == pytest.approx(4 * 10 / (8 * 10))
