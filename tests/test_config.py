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
    with pytest.raises(ValueError, match="no node has 8 GPUs"):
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


# -------------------------------------------------------------------------
# Cluster section
# -------------------------------------------------------------------------

_NODES = [{"type": "H100", "nodes": 1, "gpus_per_node": 4},
          {"type": "L4", "nodes": 2, "gpus_per_node": 2}]


def test_cluster_nodes_set_total_gpus():
    cfg = ExperimentConfig(cluster={"nodes": _NODES, "placement": "worst_fit"},
                           workload={"gpu_req_choices": [1, 2]})
    assert cfg.total_gpus == 8
    cluster = cfg.build_cluster()
    assert cluster.placement == "worst_fit" and len(cluster.nodes) == 3
    assert cfg.build_cluster() is not cluster  # fresh per run


def test_cluster_total_gpus_mismatch_raises():
    with pytest.raises(ValueError, match="doesn't match"):
        ExperimentConfig(total_gpus=16, cluster={"nodes": _NODES})


@pytest.mark.parametrize("cluster, match", [
    ({"node": []}, "Unknown cluster setting"),
    ({"placement": "random"}, "placement"),
    ({"nodes": [{"type": "TPU", "gpus_per_node": 4}]}, "Unknown GPU type"),
    ({"gpu_types": {"H100": {"speed": 2, "watts": 700}}}, "speed and/or price"),
    ({"gpu_types": {"H100": {"speed": 0}}}, "speed must be > 0"),
    ([], "cluster must be a mapping"),
])
def test_bad_cluster_section_raises(cluster, match):
    with pytest.raises(ValueError, match=match):
        ExperimentConfig(cluster=cluster)


def test_gpu_request_wider_than_any_node_raises():
    with pytest.raises(ValueError, match="no node has 4 GPUs"):
        ExperimentConfig(cluster={"nodes": [{"nodes": 4, "gpus_per_node": 2}]})


def test_gpu_type_choices_checked_against_cluster():
    with pytest.raises(ValueError, match="doesn't have"):
        ExperimentConfig(cluster={"nodes": _NODES},
                         workload={"gpu_req_choices": [1], "gpu_type_choices": [["A100"]]})
    with pytest.raises(ValueError, match="no node has 4 GPUs of type L4"):
        ExperimentConfig(cluster={"nodes": _NODES},
                         workload={"gpu_req_choices": [1, 4], "gpu_type_choices": [[], ["L4"]]})
    cfg = ExperimentConfig(cluster={"nodes": _NODES},
                           workload={"gpu_req_choices": [1, 2], "gpu_type_choices": [[], ["L4"]]})
    assert cfg.base_workload().gpu_type_choices == ((), ("L4",))


def test_loads_use_effective_capacity():
    """Faster GPUs serve more work, so the same load needs more arrivals."""
    slow = ExperimentConfig(total_gpus=8, loads=[0.8], seeds=[1])
    fast = ExperimentConfig(cluster={"nodes": [{"type": "H100", "gpus_per_node": 8}]},
                            loads=[0.8], seeds=[1])
    rate_slow = slow.build_workloads()[0].arrival_rate
    rate_fast = fast.build_workloads()[0].arrival_rate
    assert rate_fast == pytest.approx(2.0 * rate_slow)


def test_custom_gpu_type_in_yaml(tmp_path):
    path = _write(tmp_path, """
cluster:
  nodes:
    - {type: X9, nodes: 2, gpus_per_node: 4}
  gpu_types:
    X9: {speed: 3.0, price: 4.0}
workload:
  gpu_req_choices: [1, 2, 4]
""")
    cluster = ExperimentConfig.from_yaml(path).build_cluster()
    assert cluster.total_gpus == 8 and cluster.speed("x9-0") == 3.0
    assert cluster.describe() == "8 GPUs on 2 nodes (X9: 8)"
