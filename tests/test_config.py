"""Tests for the YAML experiment config."""
from __future__ import annotations

from pathlib import Path

import pytest

from gdaas_sim.config import DEFAULT_LOADS, ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write(tmp_path: Path, text: str) -> str:
    p = tmp_path / "cfg.yaml"
    p.write_text(text)
    return str(p)


def test_defaults_use_default_loads():
    cfg = ExperimentConfig()
    assert cfg.loads == DEFAULT_LOADS
    assert cfg.arrival_rates is None


def test_shipped_default_config_loads():
    cfg = ExperimentConfig.from_yaml(str(REPO_ROOT / "experiments" / "config_default.yaml"))
    assert cfg.total_gpus == 16
    assert cfg.loads == [0.5, 0.7, 0.85, 0.95]
    assert cfg.base_workload().gpu_req_choices == (1, 1, 1, 2, 2, 4)


def test_empty_file_gives_defaults(tmp_path):
    cfg = ExperimentConfig.from_yaml(_write(tmp_path, ""))
    assert cfg == ExperimentConfig()


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        ExperimentConfig.from_yaml(_write(tmp_path, "total_gpu: 16\n"))  # typo


def test_non_mapping_raises(tmp_path):
    with pytest.raises(ValueError, match="expected a mapping"):
        ExperimentConfig.from_yaml(_write(tmp_path, "- 1\n- 2\n"))


def test_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        ExperimentConfig.from_yaml(str(tmp_path / "nope.yaml"))


def test_loads_and_arrival_rates_together_raise():
    with pytest.raises(ValueError, match="not both"):
        ExperimentConfig(loads=[0.5], arrival_rates=[0.5])


def test_unknown_scheduler_raises():
    with pytest.raises(ValueError, match="Unknown scheduler"):
        ExperimentConfig(schedulers=["fifo", "lottery"])


@pytest.mark.parametrize("kwargs", [
    {"total_gpus": 0},
    {"n_jobs": 0},
    {"seeds": []},
    {"schedulers": []},
    {"loads": []},
    {"loads": [0.5, -0.1]},
])
def test_invalid_values_raise(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)


def test_unknown_workload_key_raises():
    with pytest.raises(ValueError, match="Unknown workload setting"):
        ExperimentConfig(workload={"duration_avg": 5.0})


def test_sweep_fields_cannot_be_set_in_workload():
    with pytest.raises(ValueError, match="Unknown workload setting"):
        ExperimentConfig(workload={"seed": 3})


def test_gpu_request_larger_than_cluster_raises():
    with pytest.raises(ValueError, match="larger than total_gpus"):
        ExperimentConfig(total_gpus=4, workload={"gpu_req_choices": [1, 8]})


def test_build_workloads_from_loads():
    cfg = ExperimentConfig(total_gpus=16, n_jobs=50, seeds=[1, 2], loads=[0.5, 0.9],
                           workload={"n_tenants": 5})
    wls = cfg.build_workloads()
    assert [(round(w.offered_load(16), 6), w.seed) for w in wls] == [
        (0.5, 1), (0.5, 2), (0.9, 1), (0.9, 2),
    ]
    assert all(w.n_jobs == 50 and w.n_tenants == 5 for w in wls)


def test_build_workloads_from_arrival_rates():
    cfg = ExperimentConfig(seeds=[7], arrival_rates=[0.2, 0.4])
    assert [(w.arrival_rate, w.seed) for w in cfg.build_workloads()] == [(0.2, 7), (0.4, 7)]


def test_scheduler_params_accepted():
    cfg = ExperimentConfig(scheduler_params={"sjf": {"starvation_threshold": 50}})
    assert cfg.scheduler_params["sjf"]["starvation_threshold"] == 50


@pytest.mark.parametrize("params,match", [
    ({"lottery": {}}, "Unknown scheduler"),
    ({"sjf": {"threshold": 5}}, "Invalid parameters"),
    ({"sjf": 5}, "must be a mapping"),
])
def test_bad_scheduler_params_raise(params, match):
    with pytest.raises(ValueError, match=match):
        ExperimentConfig(scheduler_params=params)


def test_engine_settings_accepted():
    cfg = ExperimentConfig(engine={"restart_overhead": 1.0, "preemption_mode": "kill"})
    assert cfg.engine["preemption_mode"] == "kill"


@pytest.mark.parametrize("engine", [{"overhead": 1.0}, {"preemption_mode": "pause"}])
def test_bad_engine_settings_raise(engine):
    with pytest.raises(ValueError):
        ExperimentConfig(engine=engine)


def test_default_schedulers_are_all_registered():
    from gdaas_sim.runner import SCHEDULERS
    assert ExperimentConfig().schedulers == list(SCHEDULERS)
