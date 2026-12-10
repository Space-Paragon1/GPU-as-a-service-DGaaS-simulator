"""Parallel sweeps, per-run output directories, config snapshots and confidence intervals."""
import json
import math
import subprocess
import time

import numpy as np
import pandas as pd
import pytest

from gdaas_sim import sweep
from gdaas_sim.config import DEFAULT_SEEDS, ExperimentConfig
from gdaas_sim.stats import aggregate, mean_ci, t_critical
from gdaas_sim.sweep import make_run_dir, run_sweep, sweep_tasks, write_run_info


def small_config(**kwargs):
    base = dict(total_gpus=8, n_jobs=60, schedulers=["fifo", "sjf"], seeds=[1, 2],
                loads=[0.6, 0.9], workers=1)
    base.update(kwargs)
    return ExperimentConfig(**base)


# --- Statistics ----------------------------------------------------------------


@pytest.mark.parametrize("dof, expected", [(1, 12.706), (4, 2.776), (30, 2.042),
                                           (40, 2.021), (60, 2.000), (120, 1.980)])
def test_t_critical(dof, expected):
    assert t_critical(dof) == pytest.approx(expected, abs=0.001)


def test_t_critical_rejects_zero_dof():
    with pytest.raises(ValueError):
        t_critical(0)


def test_mean_ci():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, half = mean_ci(xs)
    assert mean == 3.0
    assert half == pytest.approx(2.776 * np.std(xs, ddof=1) / math.sqrt(5))
    assert mean_ci([2.0, None, float("nan"), 4.0])[0] == 3.0  # missing values skipped
    assert mean_ci([7.0])[0] == 7.0 and math.isnan(mean_ci([7.0])[1])
    assert all(math.isnan(v) for v in mean_ci([]))


def test_ci_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        mean, half = mean_ci(rng.normal(10.0, 3.0, size=5))
        hits += abs(mean - 10.0) <= half
    assert 0.93 < hits / 2000 < 0.97


def test_aggregate():
    df = pd.DataFrame({
        "scheduler": ["a", "a", "a", "b"],
        "point": [0, 0, 1, 0],
        "load": [0.5, 0.5, 0.9, 0.5],
        "avg_wait": [1.0, 3.0, 5.0, 2.0],
    })
    agg = aggregate(df, ["avg_wait", "missing_metric"])
    assert list(agg["scheduler"]) == ["a", "a", "b"]
    first = agg.iloc[0]
    assert first["seeds"] == 2 and first["avg_wait"] == 2.0
    assert first["avg_wait_ci95"] == pytest.approx(12.706)  # t(1) * sqrt(2) / sqrt(2)
    assert math.isnan(agg.iloc[1]["avg_wait_ci95"])
    assert math.isnan(first["missing_metric"])


# --- Sweeps --------------------------------------------------------------------


def test_default_seeds_are_five():
    assert ExperimentConfig().seeds == DEFAULT_SEEDS == [1, 2, 3, 4, 5]


def test_sweep_tasks_order_and_points():
    tasks = sweep_tasks(small_config())
    assert [(s, p, w.seed) for s, p, w in tasks] == [
        ("fifo", 0, 1), ("fifo", 0, 2), ("fifo", 1, 1), ("fifo", 1, 2),
        ("sjf", 0, 1), ("sjf", 0, 2), ("sjf", 1, 1), ("sjf", 1, 2),
    ]


def test_parallel_sweep_matches_serial():
    cfg = small_config()
    seen = []
    serial = run_sweep(cfg, workers=1, on_result=lambda task, row: seen.append(task[0]))
    parallel = run_sweep(cfg, workers=3)
    assert len(seen) == len(serial) == 8
    assert pd.DataFrame(serial).equals(pd.DataFrame(parallel))
    assert [r["point"] for r in serial] == [0, 0, 1, 1, 0, 0, 1, 1]


def test_parallel_sweep_reports_each_result():
    seen = []
    rows = run_sweep(small_config(schedulers=["fifo"]), workers=2,
                     on_result=lambda task, row: seen.append((task[1], row["seed"])))
    assert sorted(seen) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert len(rows) == 4


def test_scheduler_params_reach_parallel_runs():
    cfg = small_config(schedulers=["sjf"], seeds=[1], loads=[0.95],
                       scheduler_params={"sjf": {"starvation_threshold": 1.0}})
    held = run_sweep(cfg, workers=2)[0]
    free = run_sweep(small_config(schedulers=["sjf"], seeds=[1], loads=[0.95]), workers=2)[0]
    assert held["avg_wait"] != free["avg_wait"]


def test_workers_must_be_positive():
    with pytest.raises(ValueError, match="workers"):
        small_config(workers=0)


# --- Run directories and snapshots ------------------------------------------------


def test_make_run_dir_names_and_never_overwrites(tmp_path):
    now = time.strptime("2026-12-09 10:11:12", "%Y-%m-%d %H:%M:%S")
    first = make_run_dir(str(tmp_path / "out"), "PAI replay!", now=now)
    second = make_run_dir(str(tmp_path / "out"), "PAI replay!", now=now)
    assert first.endswith("20261209-101112-PAI-replay")
    assert second.endswith("20261209-101112-PAI-replay-2")
    assert make_run_dir(str(tmp_path), "///", now=now).endswith("20261209-101112")


def test_snapshot_reruns_the_same_sweep(tmp_path):
    cfg = small_config(workload={"gpu_req_choices": (1, 2), "tenant_mix": [0.5, 0.3, 0.2]},
                       cluster={"nodes": [{"type": "H100", "nodes": 2, "gpus_per_node": 4}]},
                       total_gpus=None)
    write_run_info(str(tmp_path), cfg, runs=8)
    again = ExperimentConfig.from_yaml(str(tmp_path / "config.yaml"))
    assert again.to_dict() == cfg.to_dict()
    assert pd.DataFrame(run_sweep(again)).equals(pd.DataFrame(run_sweep(cfg)))

    info = json.loads((tmp_path / "run.json").read_text())
    assert info["runs"] == 8
    assert {"gdaas_sim_version", "git_commit", "python", "platform", "started"} <= set(info)


def test_snapshot_fills_in_defaults(tmp_path):
    cfg = ExperimentConfig(total_gpus=8, schedulers=["fifo"])
    cfg.save_yaml(str(tmp_path / "c.yaml"))
    text = (tmp_path / "c.yaml").read_text()
    assert "loads:\n- 0.5\n" in text and "seeds:\n- 1\n" in text


def test_git_commit_without_git(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", fail)
    assert sweep.git_commit() is None
