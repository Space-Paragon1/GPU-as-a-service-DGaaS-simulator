"""Tests for the synthetic workload generator."""
from __future__ import annotations

import pytest

from gdaas_sim.workloads.synthetic import WorkloadConfig, generate_synthetic


def test_correct_number_of_jobs():
    cfg = WorkloadConfig(n_jobs=100, seed=1)
    jobs = generate_synthetic(cfg)
    assert len(jobs) == 100


def test_job_ids_unique():
    cfg = WorkloadConfig(n_jobs=200, seed=2)
    jobs = generate_synthetic(cfg)
    ids = [j.job_id for j in jobs]
    assert len(ids) == len(set(ids))


def test_arrivals_non_decreasing():
    cfg = WorkloadConfig(n_jobs=200, seed=3)
    jobs = generate_synthetic(cfg)
    for i in range(1, len(jobs)):
        assert jobs[i].arrival_time >= jobs[i - 1].arrival_time


def test_durations_positive():
    cfg = WorkloadConfig(n_jobs=100, seed=4)
    jobs = generate_synthetic(cfg)
    assert all(j.duration > 0 for j in jobs)


def test_gpu_requirements_valid():
    cfg = WorkloadConfig(n_jobs=200, seed=5, gpu_req_choices=(1, 2, 4))
    jobs = generate_synthetic(cfg)
    valid = set(cfg.gpu_req_choices)
    assert all(j.gpus_required in valid for j in jobs)


def test_tenant_ids_within_range():
    cfg = WorkloadConfig(n_jobs=300, seed=6, n_tenants=5)
    jobs = generate_synthetic(cfg)
    expected = {f"tenant_{i}" for i in range(5)}
    actual = {j.tenant_id for j in jobs}
    assert actual.issubset(expected)


def test_reproducible_with_same_seed():
    cfg = WorkloadConfig(n_jobs=50, seed=99)
    jobs_a = generate_synthetic(cfg)
    jobs_b = generate_synthetic(cfg)
    for a, b in zip(jobs_a, jobs_b):
        assert a.arrival_time == pytest.approx(b.arrival_time)
        assert a.duration == pytest.approx(b.duration)
        assert a.gpus_required == b.gpus_required
        assert a.tenant_id == b.tenant_id


def test_different_seeds_produce_different_jobs():
    cfg_a = WorkloadConfig(n_jobs=50, seed=1)
    cfg_b = WorkloadConfig(n_jobs=50, seed=2)
    jobs_a = generate_synthetic(cfg_a)
    jobs_b = generate_synthetic(cfg_b)
    # Very unlikely to be identical
    arrivals_a = [j.arrival_time for j in jobs_a]
    arrivals_b = [j.arrival_time for j in jobs_b]
    assert arrivals_a != arrivals_b


def test_interactive_jobs_have_sla_fields():
    cfg = WorkloadConfig(n_jobs=500, seed=7, interactive_frac=0.5)
    jobs = generate_synthetic(cfg)
    interactive = [j for j in jobs if j.max_wait is not None]
    assert len(interactive) > 0
    for j in interactive:
        assert j.deadline is not None
        assert j.max_wait > 0


def test_priority_field_within_range():
    cfg = WorkloadConfig(n_jobs=200, seed=8, priority_levels=4)
    jobs = generate_synthetic(cfg)
    assert all(0 <= j.priority < 4 for j in jobs)


def test_duration_mean_is_the_actual_mean():
    """Regression: duration_mean used to set the lognormal median, not the mean."""
    cfg = WorkloadConfig(n_jobs=50_000, seed=11, duration_mean=10.0, duration_sigma=0.8)
    durations = [j.duration for j in generate_synthetic(cfg)]
    assert sum(durations) / len(durations) == pytest.approx(10.0, rel=0.03)


def test_offered_load_formula():
    cfg = WorkloadConfig(arrival_rate=0.5, duration_mean=10.0, gpu_req_choices=(1, 3))
    # demand per job = 10 x 2 = 20 GPU-time; 0.5 jobs/unit -> 10 GPUs busy on average
    assert cfg.mean_gpu_demand == pytest.approx(20.0)
    assert cfg.offered_load(total_gpus=20) == pytest.approx(0.5)


def test_with_load_round_trips():
    cfg = WorkloadConfig().with_load(0.85, total_gpus=16)
    assert cfg.offered_load(16) == pytest.approx(0.85)


def test_with_load_rejects_non_positive():
    with pytest.raises(ValueError):
        WorkloadConfig().with_load(0.0, total_gpus=16)


def test_measured_utilization_matches_offered_load():
    """Below saturation, a long run should keep the cluster busy at about rho."""
    from gdaas_sim.cluster.cluster import GPUCluster
    from gdaas_sim.metrics.collector import MetricsCollector
    from gdaas_sim.scheduler.fifo import FIFOScheduler
    from gdaas_sim.sim.engine import SimEngine

    cfg = WorkloadConfig(n_jobs=5000, seed=3).with_load(0.6, total_gpus=16)
    metrics, engine = MetricsCollector(), SimEngine()
    engine.run(generate_synthetic(cfg), GPUCluster(16), FIFOScheduler(), metrics)
    assert metrics.busy_gpu_time / (16 * engine.time) == pytest.approx(0.6, abs=0.04)


def test_estimates_exact_by_default():
    jobs = generate_synthetic(WorkloadConfig(n_jobs=100, seed=1))
    assert all(j.runtime_estimate == j.duration for j in jobs)


def test_estimates_within_factor():
    jobs = generate_synthetic(WorkloadConfig(n_jobs=500, seed=1, estimate_factor=3.0))
    ratios = [j.estimated_duration / j.duration for j in jobs]
    assert all(1.0 <= r <= 3.0 for r in ratios)
    assert max(ratios) > 2.0  # actually overestimates


def test_estimate_factor_does_not_change_other_fields():
    a = generate_synthetic(WorkloadConfig(n_jobs=50, seed=4))
    b = generate_synthetic(WorkloadConfig(n_jobs=50, seed=4, estimate_factor=5.0))
    assert [(j.arrival_time, j.duration, j.gpus_required, j.tenant_id) for j in a] == \
           [(j.arrival_time, j.duration, j.gpus_required, j.tenant_id) for j in b]


def test_estimate_factor_below_one_raises():
    with pytest.raises(ValueError, match="estimate_factor"):
        WorkloadConfig(estimate_factor=0.5)


def test_tenant_mix_skews_submissions():
    jobs = generate_synthetic(WorkloadConfig(n_jobs=4000, seed=2, tenant_mix=(0.7, 0.2, 0.1)))
    share = sum(j.tenant_id == "tenant_0" for j in jobs) / len(jobs)
    assert share == pytest.approx(0.7, abs=0.03)


@pytest.mark.parametrize("mix", [(0.5, 0.5), (1.0, -1.0, 1.0), (0.0, 0.0, 0.0)])
def test_invalid_tenant_mix_raises(mix):
    with pytest.raises(ValueError, match="tenant_mix"):
        WorkloadConfig(n_tenants=3, tenant_mix=mix)


def test_gpu_type_choices_are_sampled_and_leave_other_draws_unchanged():
    base = WorkloadConfig(n_jobs=300, seed=4)
    typed = WorkloadConfig(n_jobs=300, seed=4, gpu_type_choices=[[], ["H100"], ["H100", "A100"]])
    plain_jobs, typed_jobs = generate_synthetic(base), generate_synthetic(typed)
    assert all(j.allowed_gpu_types is None for j in plain_jobs)
    seen = {j.allowed_gpu_types for j in typed_jobs}
    assert seen == {None, ("H100",), ("H100", "A100")}
    for a, b in zip(plain_jobs, typed_jobs):
        assert (a.arrival_time, a.duration, a.gpus_required, a.tenant_id) == \
               (b.arrival_time, b.duration, b.gpus_required, b.tenant_id)


def test_empty_gpu_type_choices_raise():
    with pytest.raises(ValueError, match="gpu_type_choices"):
        WorkloadConfig(gpu_type_choices=[])


# -------------------------------------------------------------------------
# Arrival patterns
# -------------------------------------------------------------------------

def _arrivals(pattern, n=4000, seed=11, **kw):
    import numpy as np

    jobs = generate_synthetic(
        WorkloadConfig(n_jobs=n, arrival_rate=0.5, seed=seed, arrival_pattern=pattern, **kw)
    )
    return np.array([j.arrival_time for j in jobs]), jobs


def _dispersion(t, window=20.0):
    import numpy as np

    counts = np.histogram(t, bins=np.arange(0.0, t[-1], window))[0]
    return counts.var() / counts.mean()


@pytest.mark.parametrize("pattern", ["diurnal", "bursty"])
def test_patterns_keep_the_mean_rate_and_order(pattern):
    import numpy as np

    rates = [len(t) / t[-1] for t, _ in (_arrivals(pattern, seed=s) for s in range(8))]
    assert np.mean(rates) == pytest.approx(0.5, rel=0.05)
    t, jobs = _arrivals(pattern)
    assert len(jobs) == 4000 and np.all(np.diff(t) >= 0) and t[0] > 0


def test_patterns_are_burstier_than_poisson():
    poisson = _dispersion(_arrivals("poisson")[0])
    assert poisson == pytest.approx(1.0, abs=0.25)
    assert _dispersion(_arrivals("diurnal")[0]) > 1.8
    assert _dispersion(_arrivals("bursty")[0]) > 3.0


def test_diurnal_arrivals_follow_the_cycle():
    import numpy as np

    t, _ = _arrivals("diurnal", n=6000, diurnal_period=100.0, diurnal_amplitude=0.8)
    phase = (t % 100.0) / 100.0
    busy = np.sum(phase < 0.5)  # sin > 0 in the first half of each period
    assert busy / len(t) == pytest.approx(0.5 + 0.8 / np.pi, abs=0.03)


def test_zero_amplitude_diurnal_is_poisson_like():
    assert _dispersion(_arrivals("diurnal", diurnal_amplitude=0.0)[0]) == pytest.approx(
        1.0, abs=0.25
    )


def test_patterns_leave_other_job_attributes_unchanged():
    _, plain = _arrivals("poisson", n=300)
    for pattern in ("diurnal", "bursty"):
        _, other = _arrivals(pattern, n=300)
        for a, b in zip(plain, other):
            assert (a.duration, a.gpus_required, a.tenant_id, a.priority) == \
                   (b.duration, b.gpus_required, b.tenant_id, b.priority)


@pytest.mark.parametrize("kwargs", [
    {"arrival_pattern": "weekly"},
    {"diurnal_period": 0.0},
    {"diurnal_amplitude": 1.5},
    {"burst_factor": 0.5},
    {"burst_fraction": 1.0},
    {"burst_mean_length": 0.0},
])
def test_bad_arrival_settings_raise(kwargs):
    with pytest.raises(ValueError):
        WorkloadConfig(**kwargs)


def test_workload_interface_shared_with_traces():
    cfg = WorkloadConfig(n_jobs=1200, arrival_pattern="bursty", gpu_req_choices=(1, 2),
                         gpu_type_choices=((), ("H100",)))
    assert cfg.describe() == "synthetic, 1,200 per run, bursty arrivals"
    assert cfg.mean_rate == cfg.arrival_rate
    assert cfg.requirements() == {(1, ()), (2, ()), (1, ("H100",)), (2, ("H100",))}
    assert len(cfg.generate()) == 1200
