"""Tests for the service layer: tenant GPU quotas and service tiers."""
from __future__ import annotations

from dataclasses import replace

import pytest

from gdaas_sim.cluster.cluster import GPUCluster, Node, build_cluster
from gdaas_sim.config import ExperimentConfig
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.runner import run_one
from gdaas_sim.scheduler.backfill import EASYBackfillScheduler
from gdaas_sim.scheduler.fair_share import TenantFairScheduler
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.scheduler.round_robin import RoundRobinScheduler
from gdaas_sim.scheduler.sjf import SJFScheduler
from gdaas_sim.service import SERVICE_TIERS, ServiceTier, apply_tier
from gdaas_sim.sim.engine import Job, SimEngine
from gdaas_sim.workloads.synthetic import WorkloadConfig, generate_synthetic


def _run(jobs, scheduler, cluster, **engine_kwargs):
    metrics = MetricsCollector()
    finished = SimEngine(**engine_kwargs).run(
        jobs=jobs, cluster=cluster, scheduler=scheduler, metrics=metrics
    )
    return finished, metrics


# -------------------------------------------------------------------------
# Quotas: cluster
# -------------------------------------------------------------------------

def _job(jid, gpus, tenant, arrival=0.0, duration=10.0, **kw):
    return Job(jid, arrival, duration, gpus_required=gpus, tenant_id=tenant, **kw)


def test_quota_limits_a_tenants_concurrent_gpus():
    c = GPUCluster(total_gpus=8, quotas={"a": 3})
    c.allocate(_job("a1", 2, "a"))
    assert c.tenant_gpus("a") == 2 and c.quota_of("a") == 3 and c.quota_of("b") is None
    assert not c.within_quota(_job("a2", 2, "a"))
    assert not c.can_place(_job("a2", 2, "a"))
    assert c.candidate_nodes(_job("a2", 2, "a")) == []
    assert c.can_place(_job("b1", 6, "b"))
    with pytest.raises(RuntimeError, match="over its quota"):
        c.allocate(_job("a2", 2, "a"))
    c.release(_job("a1", 2, "a"))
    assert c.tenant_gpus("a") == 0 and c.can_place(_job("a2", 2, "a"))


def test_job_wider_than_its_quota_can_never_run():
    c = GPUCluster(total_gpus=8, quotas={"a": 2})
    assert not c.could_ever_place(_job("a1", 4, "a"))
    with pytest.raises(ValueError, match="tenant a's quota is 2"):
        _run([_job("a1", 4, "a")], FIFOScheduler(), c)


@pytest.mark.parametrize("quotas", [{"a": 0}, {"a": 1.5}])
def test_bad_quotas_raise(quotas):
    with pytest.raises(ValueError, match="quotas"):
        GPUCluster(total_gpus=8, quotas=quotas)


def test_quotas_in_cluster_spec_and_config():
    assert build_cluster(8, {"quotas": {"tenant_0": 4}}).quotas == {"tenant_0": 4}
    cfg = ExperimentConfig(cluster={"quotas": {"tenant_0": 6}})
    assert cfg.build_cluster().quota_of("tenant_0") == 6
    with pytest.raises(ValueError, match="smaller than the largest job"):
        ExperimentConfig(cluster={"quotas": {"tenant_0": 2}})


# -------------------------------------------------------------------------
# Quotas: schedulers
# -------------------------------------------------------------------------

def _quota_jobs():
    """Tenant a fills its quota of 4; a's next job is held, b's job is not."""
    return [
        _job("a1", 4, "a", 0.0, 10.0),
        _job("a2", 2, "a", 1.0, 1.0),
        _job("b1", 2, "b", 2.0, 1.0),
    ]


@pytest.mark.parametrize("sched", [
    FIFOScheduler, SJFScheduler, PriorityScheduler, RoundRobinScheduler,
    TenantFairScheduler, EASYBackfillScheduler,
])
def test_quota_held_job_does_not_block_other_tenants(sched):
    f, _ = _run(_quota_jobs(), sched(), GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert f["b1"].start_time == pytest.approx(2.0)
    assert f["a2"].start_time == pytest.approx(10.0)  # waits for a1 despite free GPUs


def test_fifo_still_blocks_on_a_job_waiting_for_gpus():
    jobs = [_job("big", 6, "b", 0.0, 10.0), _job("wide", 4, "b", 1.0, 1.0),
            _job("small", 1, "c", 2.0, 1.0)]
    f, _ = _run(jobs, FIFOScheduler(), GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert f["small"].start_time == pytest.approx(10.0)


def test_backfill_pivot_skips_quota_held_jobs():
    """The pivot is b's wide job, so a short job may only backfill before it."""
    jobs = [_job("a1", 4, "a", 0.0, 10.0), _job("b-run", 2, "b", 0.0, 5.0),
            _job("a2", 1, "a", 1.0, 1.0),          # held by quota
            _job("b-wide", 4, "b", 1.1, 1.0),      # pivot: reserved at t=5
            _job("c-long", 2, "c", 1.2, 20.0)]     # would delay the pivot
    f, _ = _run(jobs, EASYBackfillScheduler(), GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert f["b-wide"].start_time == pytest.approx(5.0)
    assert f["c-long"].start_time == pytest.approx(6.0)


def test_starving_job_held_by_quota_does_not_hold_gpus():
    jobs = [_job("a1", 4, "a", 0.0, 30.0), _job("a2", 2, "a", 1.0, 1.0),
            _job("b1", 2, "b", 10.0, 1.0)]
    sched = SJFScheduler(starvation_threshold=5.0)
    f, _ = _run(jobs, sched, GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert f["b1"].start_time == pytest.approx(10.0)


def test_preemption_not_used_for_a_quota_held_job():
    jobs = [_job("a1", 4, "a", 0.0, 10.0, priority=0),
            _job("b-low", 4, "b", 0.0, 10.0, priority=0),
            _job("a-high", 2, "a", 1.0, 1.0, priority=9)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True),
                GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert m.preemptions == 0
    assert f["a-high"].start_time == pytest.approx(10.0)


def test_fair_share_gap_caps_entitlement_at_quota():
    """A tenant at its quota isn't owed more, so a lone capped tenant has no gap."""
    jobs = [_job("a1", 4, "a", 0.0, 10.0), _job("a2", 4, "a", 0.0, 10.0)]
    _, capped = _run(jobs, FIFOScheduler(), GPUCluster(total_gpus=8, quotas={"a": 4}))
    assert capped.fair_share_gap() == pytest.approx(0.0)


# -------------------------------------------------------------------------
# Service tiers
# -------------------------------------------------------------------------

def test_apply_tier_sets_the_service_terms():
    job = Job("j", 0.0, 1.0, priority=7, max_wait=99.0)
    apply_tier(job, SERVICE_TIERS["spot"])
    assert (job.tier, job.priority, job.max_wait, job.price_multiplier, job.preemptible) == \
           ("spot", 0, None, 0.3, True)
    apply_tier(job, SERVICE_TIERS["gold"])
    assert job.preemptible is False and job.max_wait == 2.0


@pytest.mark.parametrize("kwargs", [{"max_wait": -1.0}, {"price_multiplier": -0.1}])
def test_bad_tier_raises(kwargs):
    base = dict(name="x", priority=0, max_wait=None, price_multiplier=1.0, preemptible=False)
    with pytest.raises(ValueError):
        ServiceTier(**{**base, **kwargs})


def test_workload_tenant_tiers():
    tiers = {"tenant_0": "gold", "tenant_2": "spot"}
    plain = generate_synthetic(WorkloadConfig(n_jobs=200, seed=5))
    tiered = generate_synthetic(WorkloadConfig(n_jobs=200, seed=5, tenant_tiers=tiers))
    for a, b in zip(plain, tiered):
        assert (a.arrival_time, a.duration, a.gpus_required, a.tenant_id) == \
               (b.arrival_time, b.duration, b.gpus_required, b.tenant_id)
        if b.tenant_id == "tenant_1":
            assert b.tier is None and (b.priority, b.max_wait) == (a.priority, a.max_wait)
        else:
            assert b.tier == tiers[b.tenant_id]
            assert b.priority == SERVICE_TIERS[b.tier].priority


@pytest.mark.parametrize("tiers, match", [
    ({"tenant_9": "gold"}, "unknown tenant"),
    ({"tenant_0": "platinum"}, "Unknown service tier"),
])
def test_bad_tenant_tiers_raise(tiers, match):
    with pytest.raises(ValueError, match=match):
        WorkloadConfig(tenant_tiers=tiers)


def test_on_demand_jobs_are_never_preempted():
    jobs = [Job("silver", 0.0, 10.0, gpus_required=4), Job("spot", 0.0, 10.0, gpus_required=4),
            Job("gold", 1.0, 1.0, gpus_required=4)]
    for job, tier in zip(jobs, ("silver", "spot", "gold")):
        apply_tier(job, SERVICE_TIERS[tier])
    f, m = _run(jobs, PriorityScheduler(preemptive=True), GPUCluster(total_gpus=8))
    assert f["spot"].preemptions == 1 and f["silver"].preemptions == 0
    assert f["gold"].start_time == pytest.approx(1.0)
    assert m.tier_preemptions == {"spot": 1}


def test_tier_price_multiplier_applies_to_bills():
    jobs = [Job("g", 0.0, 10.0, tenant_id="t0"), Job("s", 0.0, 10.0, tenant_id="t1")]
    apply_tier(jobs[0], SERVICE_TIERS["gold"])
    apply_tier(jobs[1], SERVICE_TIERS["spot"])
    _, m = _run(jobs, FIFOScheduler(), GPUCluster(total_gpus=2))
    assert m.job_cost == pytest.approx({"g": 20.0, "s": 3.0})
    assert m.tier_cost == pytest.approx({"gold": 20.0, "spot": 3.0})
    assert m.capacity_cost == pytest.approx(20.0)  # the fleet's cost is unaffected


def test_tier_summary_keys():
    wl = WorkloadConfig(n_jobs=200, seed=2, tenant_tiers={"tenant_0": "gold",
                                                          "tenant_1": "spot"})
    s = run_one("priority-preempt", 8, wl.with_load(0.9, 8)).summary
    for tier in ("gold", "spot"):
        for key in ("jobs", "avg_wait", "p95_wait", "sla_wait_violations", "preemptions",
                    "billed_cost"):
            assert f"tier_{tier}_{key}" in s
    assert "tier_silver_jobs" not in s
    assert s["tier_gold_preemptions"] == 0
    assert s["tier_gold_jobs"] + s["tier_spot_jobs"] < 200  # tenant_2 has no tier
    plain = run_one("fifo", 8, replace(wl, tenant_tiers=None).with_load(0.9, 8)).summary
    assert not any(k.startswith("tier_") for k in plain)


def test_tiers_and_quotas_from_config(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("""
schedulers: [priority-preempt]
seeds: [1]
loads: [0.8]
n_jobs: 100
workload:
  tenant_tiers: {tenant_0: gold, tenant_1: silver, tenant_2: spot}
cluster:
  nodes: [{nodes: 2, gpus_per_node: 8}]
  quotas: {tenant_2: 8}
""")
    cfg = ExperimentConfig.from_yaml(str(path))
    wl = cfg.build_workloads()[0]
    r = run_one("priority-preempt", cfg.total_gpus, wl, cluster=cfg.cluster)
    assert r.summary["jobs_finished"] == 100
    assert r.summary["tier_gold_preemptions"] == 0


def test_tiers_respect_nodes():
    cluster = GPUCluster(nodes=[Node("n0", 4), Node("n1", 4)])
    jobs = [Job("spot", 0.0, 10.0, gpus_required=2), Job("bronze", 0.0, 10.0, gpus_required=4),
            Job("gold", 1.0, 1.0, gpus_required=4)]
    for job in jobs:
        apply_tier(job, SERVICE_TIERS[job.job_id])
    f, _ = _run(jobs, PriorityScheduler(preemptive=True), cluster)
    # gold can only fit on the spot job's node once it's evicted (2 free + 2)
    assert f["spot"].preemptions == 1
    assert f["gold"].node_id == f["spot"].node_id != f["bronze"].node_id
