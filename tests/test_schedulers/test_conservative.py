"""Tests for ConservativeBackfillScheduler: a reservation for every waiting job."""
from __future__ import annotations

import itertools
from functools import partial

import pytest

from gdaas_sim.cluster.cluster import GPUCluster, build_cluster
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.runner import make_scheduler, run_one
from gdaas_sim.scheduler.backfill import EASYBackfillScheduler
from gdaas_sim.scheduler.conservative import ConservativeBackfillScheduler, _Profile
from gdaas_sim.sim.engine import Job, SimEngine
from gdaas_sim.workloads.synthetic import WorkloadConfig


def j(job_id, duration=5.0, gpus=1, arrival=0.0, **kw):
    return Job(job_id, arrival_time=arrival, duration=duration, gpus_required=gpus, **kw)


def simulate(scheduler, jobs, cluster):
    SimEngine().run(jobs=jobs, cluster=cluster, scheduler=scheduler, metrics=MetricsCollector())
    return {job.job_id: job.start_time for job in jobs}


# -----------------------------------------------------------------------
# The free-GPU profile
# -----------------------------------------------------------------------

def test_profile_steps_up_as_running_jobs_end():
    p = _Profile(now=2.0, free_now=1, releases=[(5.0, 2), (3.0, 1), (5.0, 1), (1.0, 1)])
    # A job past its estimate (ending at 1.0) is treated as ending now
    assert p.times == [2.0, 3.0, 5.0]
    assert p.free == [2, 3, 6]


def test_profile_earliest_slot_and_reservation():
    p = _Profile(now=0.0, free_now=2, releases=[(4.0, 2)])  # 2 free now, 4 from t=4
    assert p.fits_now(2, 10.0)
    assert not p.fits_now(3, 1.0)
    assert p.earliest(3, 2.0) == 4.0
    p.reserve(4.0, 6.0, 3)  # 1 free on [4, 6)
    assert p.times == [0.0, 4.0, 6.0] and p.free == [2, 1, 4]
    assert p.earliest(2, 5.0) == 6.0   # [0, 5) would cross the reservation
    assert p.earliest(2, 4.0) == 0.0   # [0, 4) ends as it starts
    assert p.earliest(1, 100.0) == 0.0
    assert p.earliest(5, 1.0) == float("inf")
    p.reserve(1.0, 2.0, 2)
    assert p.times == [0.0, 1.0, 2.0, 4.0, 6.0] and p.free == [2, 0, 2, 1, 4]


# -----------------------------------------------------------------------
# What makes it conservative
# -----------------------------------------------------------------------

def _scenario():
    """
    4 GPUs. X (2 GPUs to t=10), Y (1 GPU to t=1) and Z (1 GPU to t=3) start at
    once. Then P needs all 4, Q needs 2 for 5, and R needs 1 for 8.
    """
    return [
        j("X", 10.0, 2), j("Y", 1.0, 1), j("Z", 3.0, 1),
        j("P", 1.0, 4, arrival=0.1), j("Q", 5.0, 2, arrival=0.2), j("R", 8.0, 1, arrival=0.3),
    ]


def test_easy_lets_a_later_job_delay_a_waiting_one():
    starts = simulate(EASYBackfillScheduler(), _scenario(), GPUCluster(total_gpus=4))
    # Only P is protected: R backfills at t=1 and takes the GPU Q needed at t=3
    assert starts["R"] == 1.0
    assert starts["P"] == 10.0
    assert starts["Q"] == 11.0


def test_conservative_keeps_every_waiting_jobs_slot():
    s = ConservativeBackfillScheduler()
    starts = simulate(s, _scenario(), GPUCluster(total_gpus=4))
    # Q is reserved [3, 8) behind P's [10, 11), so R can't take its GPU
    assert starts["Q"] == 3.0
    assert starts["P"] == 10.0
    assert starts["R"] == 11.0
    assert s.first_reservation["Q"] == 3.0
    assert s.first_reservation["R"] == 11.0


def test_depth_one_is_easy_backfill_on_the_scenario():
    starts = simulate(ConservativeBackfillScheduler(depth=1), _scenario(),
                      GPUCluster(total_gpus=4))
    assert starts == simulate(EASYBackfillScheduler(), _scenario(), GPUCluster(total_gpus=4))


CLUSTERS = {
    "one node": {"total_gpus": 16},
    "4x4 worst fit": {"cluster": {"nodes": [{"nodes": 4, "gpus_per_node": 4}],
                                  "placement": "worst_fit"}},
    "GPU types": {"cluster": {"nodes": [{"type": "H100", "nodes": 2, "gpus_per_node": 8},
                                        {"type": "L4", "nodes": 4, "gpus_per_node": 4}]}},
    "quotas": {"cluster": {"nodes": [{"nodes": 2, "gpus_per_node": 8}],
                           "quotas": {"tenant_0": 6, "tenant_1": 4}}},
}


def _workload(cluster_kw, estimate_factor, seed, n_jobs=400):
    spec = build_cluster(cluster_kw.get("total_gpus"), cluster_kw.get("cluster"))
    extra = ({"gpu_type_choices": [(), ("H100",), ("H100", "L4")]}
             if "GPU types" in str(cluster_kw) or "H100" in str(cluster_kw) else {})
    return WorkloadConfig(n_jobs=n_jobs, seed=seed, estimate_factor=estimate_factor,
                          **extra).with_load(0.95, spec.effective_gpus)


@pytest.mark.parametrize("name,estimate_factor", list(itertools.product(CLUSTERS, [1.0, 3.0])))
def test_depth_one_matches_easy_backfill_exactly(name, estimate_factor, monkeypatch):
    from gdaas_sim import runner

    monkeypatch.setitem(runner.SCHEDULERS, "cons1",
                        partial(ConservativeBackfillScheduler, depth=1))
    monkeypatch.setitem(runner.SCHEDULER_LABELS, "cons1", "Conservative, depth 1")
    kw = CLUSTERS[name]
    wl = _workload(kw, estimate_factor, seed=1)
    easy = run_one("backfill", workload=wl, **kw)
    cons = run_one("cons1", workload=wl, **kw)
    assert ([(x.start_time, x.node_id) for x in cons.jobs]
            == [(x.start_time, x.node_id) for x in easy.jobs])


@pytest.mark.parametrize("name,estimate_factor,seed",
                         list(itertools.product(CLUSTERS, [1.0, 3.0], [1, 2])))
def test_no_job_starts_after_its_first_reservation(name, estimate_factor, seed):
    kw = CLUSTERS[name]
    cluster = build_cluster(kw.get("total_gpus"), kw.get("cluster"))
    jobs = _workload(kw, estimate_factor, seed).generate()
    s = ConservativeBackfillScheduler()
    simulate(s, jobs, cluster)
    assert len(s.first_reservation) > 50
    quotas = cluster.quotas
    late = [x.job_id for x in jobs if x.job_id in s.first_reservation
            and x.tenant_id not in quotas
            and x.start_time > s.first_reservation[x.job_id] + 1e-9]
    # Quotas aren't planned ahead, so only tenants without one are guaranteed
    assert late == []


def test_underestimated_runtimes_still_complete():
    # Estimates below the true runtime: the plan treats overrunning jobs as
    # ending now, but only GPUs that are really free are used
    jobs = [j(f"j{i}", duration=3.0 + i % 5, gpus=1 + i % 3, arrival=i * 0.7,
              estimated_duration=1.0) for i in range(120)]
    cluster = build_cluster(None, {"nodes": [{"nodes": 2, "gpus_per_node": 4}]})
    starts = simulate(ConservativeBackfillScheduler(), jobs, cluster)
    assert all(t is not None for t in starts.values())


# -----------------------------------------------------------------------
# Scheduler mechanics
# -----------------------------------------------------------------------

def test_without_a_cluster_it_plans_over_one_pool():
    s = ConservativeBackfillScheduler()
    a, b, c = j("a", gpus=2), j("b", gpus=2), j("c", gpus=4)
    for job in (a, b, c):
        s.on_job_arrival(job, now=0.0)
    assert s.pick_next(now=0.0, available_gpus=0) is None
    # One plan serves every start at this time
    assert s.pick_next(now=0.0, available_gpus=4) is a
    s.on_job_start(a, now=0.0)
    assert s.pick_next(now=0.0, available_gpus=2) is b
    s.on_job_start(b, now=0.0)
    assert s.pick_next(now=0.0, available_gpus=0) is None
    s.on_job_finish(a, now=5.0)
    s.on_job_finish(b, now=5.0)
    assert s.pick_next(now=5.0, available_gpus=4) is c


def test_without_a_cluster_waiting_jobs_reserve_on_the_pool():
    s = ConservativeBackfillScheduler()
    a = j("a", duration=10.0, gpus=2)
    s.on_job_arrival(a, now=0.0)
    assert s.pick_next(now=0.0, available_gpus=4) is a
    s.on_job_start(a, now=0.0)
    b, c, d = j("b", gpus=4), j("c", duration=20.0, gpus=2), j("d", gpus=2)
    for job in (b, c, d):
        s.on_job_arrival(job, now=0.0)
    # b waits for a's GPUs at 10. c would overlap b's slot, so it goes after it.
    # d fits in the gap before 10
    assert s.pick_next(now=0.0, available_gpus=2) is d
    assert s.first_reservation == {"b": 10.0, "c": 15.0}


def test_a_blocked_start_forces_a_new_plan():
    s = ConservativeBackfillScheduler()
    s.on_job_arrival(j("a"), now=0.0)
    assert s._plan_time is None
    s.pick_next(now=0.0, available_gpus=0)
    s._plan_time = 0.0
    s.on_job_blocked(j("a"), now=0.0)
    assert s._plan_time is None


def test_quota_held_jobs_get_no_slot():
    cluster = build_cluster(None, {"nodes": [{"nodes": 1, "gpus_per_node": 8}],
                                   "quotas": {"tenant_0": 2}})
    jobs = [j("a", 10.0, 2), j("b", 1.0, 2, arrival=0.1),
            j("c", 1.0, 2, arrival=0.2, tenant_id="tenant_1")]
    s = ConservativeBackfillScheduler()
    starts = simulate(s, jobs, cluster)
    # b waits for its tenant's quota, not for GPUs, so c goes ahead of it
    assert starts == {"a": 0.0, "b": 10.0, "c": 0.2}
    assert "b" not in s.first_reservation


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2"])
def test_depth_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError, match="depth"):
        ConservativeBackfillScheduler(depth=bad)


def test_registered_with_parameters():
    assert make_scheduler("conservative").depth is None
    assert make_scheduler("conservative", depth=4).depth == 4
    wl = WorkloadConfig(n_jobs=200, seed=5).with_load(0.9, total_gpus=16)
    s = run_one("conservative", 16, wl, scheduler_params={"depth": 2}).summary
    assert s["jobs_finished"] == 200
