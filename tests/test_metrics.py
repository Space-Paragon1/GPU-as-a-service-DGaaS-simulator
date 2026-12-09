"""Tests for MetricsCollector — including regression tests for the duplicate-append bug."""
from __future__ import annotations

import pytest

from gdaas_sim.cluster.cluster import GPUCluster
from gdaas_sim.metrics.collector import MetricsCollector, max_min_entitlements
from gdaas_sim.sim.engine import Job


def _finished_job(
    job_id: str,
    arrival: float,
    start: float,
    finish: float,
    gpus: int = 1,
    tenant: str = "t0",
    deadline: float | None = None,
    max_wait: float | None = None,
) -> Job:
    j = Job(
        job_id,
        arrival_time=arrival,
        duration=finish - start,
        gpus_required=gpus,
        tenant_id=tenant,
        deadline=deadline,
        max_wait=max_wait,
    )
    j.start_time = start
    j.finish_time = finish
    return j


# -------------------------------------------------------------------------
# BUG-FIX REGRESSION: each job must appear exactly ONCE in the lists
# -------------------------------------------------------------------------

def test_wait_times_no_duplicate():
    """REGRESSION: on_job_finish must append wait_time exactly once per job."""
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=3.0, finish=8.0)
    mc.on_job_finish(job, now=8.0)
    assert len(mc.wait_times) == 1, (
        f"Expected 1 entry in wait_times, got {len(mc.wait_times)} — "
        "duplicate-append bug may not be fixed"
    )
    assert mc.wait_times[0] == pytest.approx(3.0)


def test_turnaround_no_duplicate():
    """REGRESSION: on_job_finish must append turnaround exactly once per job."""
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=3.0, finish=8.0)
    mc.on_job_finish(job, now=8.0)
    assert len(mc.turnaround_times) == 1, (
        f"Expected 1 entry in turnaround_times, got {len(mc.turnaround_times)} — "
        "duplicate-append bug may not be fixed"
    )
    assert mc.turnaround_times[0] == pytest.approx(8.0)


def test_multiple_jobs_correct_count():
    """n jobs → exactly n entries in wait_times and turnaround_times."""
    mc = MetricsCollector()
    for i in range(5):
        job = _finished_job(f"j{i}", arrival=float(i), start=float(i) + 1.0, finish=float(i) + 4.0)
        mc.on_job_finish(job, now=float(i) + 4.0)
    assert len(mc.wait_times) == 5
    assert len(mc.turnaround_times) == 5


# -------------------------------------------------------------------------
# SLA violation tracking
# -------------------------------------------------------------------------

def test_sla_wait_violation_counted():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=6.0, finish=8.0, max_wait=5.0)
    mc.on_job_finish(job, now=8.0)
    assert mc.sla_wait_violations == 1


def test_sla_wait_no_violation_when_within_limit():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=3.0, finish=8.0, max_wait=5.0)
    mc.on_job_finish(job, now=8.0)
    assert mc.sla_wait_violations == 0


def test_sla_deadline_violation_counted():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=1.0, finish=9.0, deadline=8.0)
    mc.on_job_finish(job, now=9.0)
    assert mc.sla_deadline_violations == 1


def test_sla_deadline_no_violation_when_on_time():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=1.0, finish=7.0, deadline=8.0)
    mc.on_job_finish(job, now=7.0)
    assert mc.sla_deadline_violations == 0


# -------------------------------------------------------------------------
# Jain's Fairness Index
# -------------------------------------------------------------------------

def test_jain_fairness_equal_tenants():
    mc = MetricsCollector()
    mc.tenant_gpu_time = {"t0": 100.0, "t1": 100.0, "t2": 100.0}
    assert mc.jain_fairness() == pytest.approx(1.0)


def test_jain_fairness_single_tenant():
    mc = MetricsCollector()
    mc.tenant_gpu_time = {"t0": 50.0}
    assert mc.jain_fairness() == pytest.approx(1.0)


def test_jain_fairness_returns_none_when_empty():
    mc = MetricsCollector()
    assert mc.jain_fairness() is None


def test_jain_fairness_unequal_tenants_less_than_one():
    mc = MetricsCollector()
    mc.tenant_gpu_time = {"t0": 90.0, "t1": 10.0}
    jain = mc.jain_fairness()
    assert jain is not None
    assert 0.0 < jain < 1.0


# -------------------------------------------------------------------------
# Utilization
# -------------------------------------------------------------------------

def test_utilization_correct_integration():
    """
    Simulate a job using 2 of 4 GPUs for 10 time units.
    Expected utilization = (2 * 10) / (4 * 10) = 0.5
    """
    from gdaas_sim.sim.engine import Job as _Job
    mc = MetricsCollector()
    cluster = GPUCluster(total_gpus=4)

    j = _Job("j0", arrival_time=0.0, duration=10.0, gpus_required=2)
    j.start_time = 0.0
    j.finish_time = 10.0

    cluster.allocate(j)
    mc.on_job_start(j, now=0.0)

    cluster.release(j)
    mc.on_job_finish(j, now=10.0)

    mc.finalize(now=10.0, cluster=cluster)
    util = mc.busy_gpu_time / (4 * 10)
    assert util == pytest.approx(0.5)


def test_utilization_zero_at_start():
    mc = MetricsCollector()
    cluster = GPUCluster(total_gpus=4)
    assert mc.snapshot_utilization(now=0.0, cluster=cluster) == pytest.approx(0.0)


# -------------------------------------------------------------------------
# Per-tenant GPU time
# -------------------------------------------------------------------------

def test_tenant_gpu_time_accumulated():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=0.0, finish=5.0, gpus=2, tenant="t0")
    mc.on_job_finish(job, now=5.0)
    # runtime=5, gpus=2 → gpu_time=10
    assert mc.tenant_gpu_time.get("t0", 0.0) == pytest.approx(10.0)


def test_arrivals_starts_finishes_counted():
    mc = MetricsCollector()
    job = _finished_job("j0", arrival=0.0, start=1.0, finish=6.0)
    mc.on_job_arrival(job, now=0.0)
    mc.on_job_start(job, now=1.0)
    mc.on_job_finish(job, now=6.0)
    assert mc.arrivals == 1
    assert mc.starts == 1
    assert mc.finishes == 1


# -------------------------------------------------------------------------
# Slowdown and slowdown-based fairness
# -------------------------------------------------------------------------

def test_slowdown_recorded():
    mc = MetricsCollector()
    # waited 6, ran 2 -> turnaround 8 -> slowdown 8 / 2 = 4
    mc.on_job_finish(_finished_job("j0", arrival=0.0, start=6.0, finish=8.0), now=8.0)
    assert mc.slowdowns == [pytest.approx(4.0)]


def test_slowdown_is_one_without_wait():
    mc = MetricsCollector()
    mc.on_job_finish(_finished_job("j0", arrival=0.0, start=0.0, finish=5.0), now=5.0)
    assert mc.slowdowns == [pytest.approx(1.0)]


def test_slowdown_bounded_for_short_jobs():
    """A 0.01-long job that waited 2 has slowdown 2.01 (tau=1), not 201."""
    mc = MetricsCollector(slowdown_tau=1.0)
    mc.on_job_finish(_finished_job("j0", arrival=0.0, start=2.0, finish=2.01), now=2.01)
    assert mc.slowdowns == [pytest.approx(2.01)]


def test_per_tenant_stats_recorded():
    mc = MetricsCollector()
    mc.on_job_finish(_finished_job("a", 0.0, 0.0, 5.0, tenant="t0"), now=5.0)
    mc.on_job_finish(_finished_job("b", 0.0, 5.0, 10.0, tenant="t1"), now=10.0)
    assert mc.tenant_wait_times == {"t0": [0.0], "t1": [5.0]}
    assert mc.tenant_slowdowns == {"t0": [pytest.approx(1.0)], "t1": [pytest.approx(2.0)]}


def test_jain_slowdown_equal_tenants_is_one():
    mc = MetricsCollector()
    mc.tenant_slowdowns = {"t0": [2.0, 2.0], "t1": [1.0, 3.0]}  # both mean 2.0
    assert mc.jain_slowdown() == pytest.approx(1.0)


def test_jain_slowdown_unequal_tenants_less_than_one():
    mc = MetricsCollector()
    mc.tenant_slowdowns = {"t0": [1.0], "t1": [5.0]}
    assert mc.jain_slowdown() == pytest.approx(36 / (2 * 26))


def test_jain_slowdown_none_when_empty():
    assert MetricsCollector().jain_slowdown() is None


def test_finalize_records_unfinished_jobs():
    mc = MetricsCollector()
    running = Job("r", arrival_time=1.0, duration=50.0)
    running.start_time = 3.0
    queued = Job("q", arrival_time=4.0, duration=5.0)
    mc.finalize(now=10.0, cluster=GPUCluster(total_gpus=4), unfinished=[running, queued])
    assert mc.jobs_unfinished == 2
    assert mc.unfinished_waits == [pytest.approx(2.0), pytest.approx(6.0)]


# -------------------------------------------------------------------------
# Fair-share gap
# -------------------------------------------------------------------------

def test_entitlements_equal_split():
    assert max_min_entitlements({"a": 10, "b": 10}, 8) == {"a": 4.0, "b": 4.0}


def test_entitlements_small_demand_capped_and_rest_redistributed():
    ent = max_min_entitlements({"a": 1, "b": 10, "c": 10}, 9)
    assert ent == {"a": pytest.approx(1.0), "b": pytest.approx(4.0), "c": pytest.approx(4.0)}


def test_entitlements_weighted():
    ent = max_min_entitlements({"a": 10, "b": 10}, 8, weights={"a": 3.0})
    assert ent == {"a": pytest.approx(6.0), "b": pytest.approx(2.0)}


def test_entitlements_no_contention_give_demand():
    assert max_min_entitlements({"a": 2, "b": 3}, 8) == {"a": 2.0, "b": 3.0}


def test_fair_share_gap_none_without_queueing():
    mc = MetricsCollector()
    mc.on_run_start(GPUCluster(total_gpus=4))
    job = Job("j0", 0.0, 5.0)
    mc.on_job_arrival(job, now=0.0)
    mc.on_job_start(job, now=0.0)
    job.start_time, job.finish_time = 0.0, 5.0
    mc.on_job_finish(job, now=5.0)
    assert mc.fair_share_gap() is None


def test_fair_share_gap_when_one_tenant_hogs():
    """t0 holds all 4 GPUs for 10 units while t1 waits: t1 is owed 2 GPUs (half the cluster)."""
    mc = MetricsCollector()
    mc.on_run_start(GPUCluster(total_gpus=4))
    hog = Job("hog", 0.0, 10.0, gpus_required=4, tenant_id="t0")
    waiter = Job("waiter", 0.0, 10.0, gpus_required=2, tenant_id="t1")
    mc.on_job_arrival(hog, now=0.0)
    mc.on_job_arrival(waiter, now=0.0)
    mc.on_job_start(hog, now=0.0)
    hog.start_time, hog.finish_time = 0.0, 10.0
    mc.on_job_finish(hog, now=10.0)
    mc.on_job_start(waiter, now=10.0)
    assert mc.contended_time == pytest.approx(10.0)
    assert mc.fair_share_gap() == pytest.approx(0.5)
