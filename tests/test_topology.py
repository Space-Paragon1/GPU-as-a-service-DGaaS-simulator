"""End-to-end tests on multi-node and heterogeneous clusters."""
from __future__ import annotations

import pytest

from gdaas_sim.cluster.cluster import GPUCluster, Node
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.scheduler.backfill import EASYBackfillScheduler
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.scheduler.sjf import SJFScheduler
from gdaas_sim.sim.engine import Job, SimEngine


def _run(jobs, scheduler, cluster, **engine_kwargs):
    metrics = MetricsCollector()
    finished = SimEngine(**engine_kwargs).run(
        jobs=jobs, cluster=cluster, scheduler=scheduler, metrics=metrics
    )
    return finished, metrics


def _two_nodes(gpus=4, placement="best_fit"):
    return GPUCluster(nodes=[Node("n0", gpus), Node("n1", gpus)], placement=placement)


# -------------------------------------------------------------------------
# Gang placement and fragmentation
# -------------------------------------------------------------------------

def _fragmenting_jobs():
    return [
        Job("a", 0.0, 10.0, gpus_required=3),
        Job("b", 0.0, 10.0, gpus_required=3),
        Job("wide", 1.0, 1.0, gpus_required=2),
    ]


def test_free_gpus_split_across_nodes_dont_fit_a_wide_job():
    """Two GPUs are free at t=1, but one per node, so the 2-GPU job waits."""
    f, _ = _run(_fragmenting_jobs(), FIFOScheduler(), _two_nodes())
    assert {f["a"].node_id, f["b"].node_id} == {"n0", "n1"}
    assert f["wide"].start_time == pytest.approx(10.0)


def test_single_pool_has_no_fragmentation():
    f, _ = _run(_fragmenting_jobs(), FIFOScheduler(), GPUCluster(total_gpus=8))
    assert f["wide"].start_time == pytest.approx(1.0)
    assert f["wide"].node_id == "node0"


@pytest.mark.parametrize(
    "placement, node", [("best_fit", "n0"), ("first_fit", "n0"), ("worst_fit", "n1")]
)
def test_placement_policy_chooses_the_node(placement, node):
    jobs = [Job("big", 0.0, 10.0, gpus_required=3), Job("one", 1.0, 1.0, gpus_required=1)]
    f, _ = _run(jobs, FIFOScheduler(), _two_nodes(placement=placement))
    # big -> n0. best_fit packs "one" next to it; worst_fit spreads it to n1.
    assert f["big"].node_id == "n0"
    assert f["one"].node_id == node


# -------------------------------------------------------------------------
# GPU types
# -------------------------------------------------------------------------

def _mixed_cluster():
    return GPUCluster.from_spec([
        {"type": "H100", "nodes": 1, "gpus_per_node": 2},
        {"type": "L4", "nodes": 1, "gpus_per_node": 2},
    ])


def test_job_runtime_scales_with_gpu_speed():
    jobs = [Job("fast", 0.0, 10.0, gpus_required=2, allowed_gpu_types=("H100",)),
            Job("slow", 0.0, 7.0, gpus_required=2, allowed_gpu_types=("L4",))]
    f, m = _run(jobs, FIFOScheduler(), _mixed_cluster())
    assert f["fast"].gpu_type == "H100"
    assert f["fast"].finish_time == pytest.approx(10.0 / 2.0)
    assert f["slow"].gpu_type == "L4"
    assert f["slow"].finish_time == pytest.approx(7.0 / 0.35)


def test_type_restricted_job_waits_for_its_type():
    jobs = [Job("l4-hog", 0.0, 3.5, gpus_required=2, allowed_gpu_types=("L4",)),
            Job("l4-only", 1.0, 0.35, gpus_required=1, allowed_gpu_types=("L4",))]
    f, _ = _run(jobs, FIFOScheduler(), _mixed_cluster())
    # The H100 node sits idle; l4-only waits for l4-hog (3.5 / 0.35 = 10)
    assert f["l4-only"].start_time == pytest.approx(10.0)
    assert f["l4-only"].finish_time == pytest.approx(11.0)


def test_job_that_fits_no_node_of_its_type_is_rejected():
    jobs = [Job("x", 0.0, 1.0, gpus_required=3, allowed_gpu_types=("H100",))]
    with pytest.raises(ValueError, match="needs 3 GPUs of type H100 on one node"):
        _run(jobs, FIFOScheduler(), _mixed_cluster())


def test_checkpointed_progress_is_measured_in_reference_work():
    """2 time units on an H100 (speed 2) complete 4 units of a 10-unit job."""
    cluster = GPUCluster.from_spec([{"type": "H100", "gpus_per_node": 1}])
    jobs = [Job("low", 0.0, 10.0, priority=0), Job("high", 2.0, 1.0, priority=5)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True), cluster)
    assert f["high"].finish_time == pytest.approx(2.5)
    assert f["low"].finish_time == pytest.approx(2.5 + 6.0 / 2.0)
    assert m.wasted_gpu_time == pytest.approx(0.0)


# -------------------------------------------------------------------------
# Preemption on nodes
# -------------------------------------------------------------------------

def test_preemption_evicts_from_one_node_choosing_fewest_gpus():
    jobs = [Job("low4", 0.0, 10.0, gpus_required=4, priority=0),
            Job("low2", 0.0, 10.0, gpus_required=2, priority=0),
            Job("high", 1.0, 1.0, gpus_required=4, priority=5)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True), _two_nodes())
    # n1 has 2 free + low2's 2: evicting low2 is enough and frees fewer GPUs
    assert f["low2"].preemptions == 1 and f["low4"].preemptions == 0
    assert f["high"].start_time == pytest.approx(1.0)
    assert f["high"].node_id == f["low2"].node_id
    assert m.preemptions == 1


def test_preemption_when_total_free_gpus_would_suffice():
    """2 GPUs are free in total but not on one node, so a victim is still needed."""
    jobs = [Job("a", 0.0, 10.0, gpus_required=3, priority=0),
            Job("b", 0.0, 10.0, gpus_required=3, priority=1),
            Job("high", 1.0, 1.0, gpus_required=2, priority=5)]
    f, _ = _run(jobs, PriorityScheduler(preemptive=True), _two_nodes())
    assert f["a"].preemptions == 1 and f["b"].preemptions == 0
    assert f["high"].start_time == pytest.approx(1.0)


def test_preemption_skips_nodes_of_the_wrong_type():
    cluster = GPUCluster.from_spec([
        {"type": "L4", "gpus_per_node": 2},
        {"type": "H100", "gpus_per_node": 2},
    ])
    jobs = [Job("l4-low", 0.0, 10.0, gpus_required=2, priority=0, allowed_gpu_types=("L4",)),
            Job("h-low", 0.0, 10.0, gpus_required=2, priority=1, allowed_gpu_types=("H100",)),
            Job("high", 1.0, 1.0, gpus_required=2, priority=5, allowed_gpu_types=("H100",))]
    f, _ = _run(jobs, PriorityScheduler(preemptive=True), cluster)
    # l4-low has the lower priority, but evicting it can't help an H100-only job
    assert f["h-low"].preemptions == 1 and f["l4-low"].preemptions == 0


def test_unbound_scheduler_plans_preemption_on_the_gpu_count():
    sched = PriorityScheduler(preemptive=True)
    low = Job("low", 0.0, 10.0, gpus_required=2, priority=0)
    low.start_time = 0.0
    sched.on_job_arrival(Job("high", 1.0, 1.0, gpus_required=4, priority=5), now=1.0)
    assert sched.plan_preemption(1.0, 2, [low]) == [low]
    assert sched.plan_preemption(1.0, 1, [low]) == []


# -------------------------------------------------------------------------
# Backfill on nodes
# -------------------------------------------------------------------------

def _backfill_jobs():
    return [
        Job("r1", 0.0, 10.0, gpus_required=3),   # -> n0, 1 GPU left there
        Job("r2", 0.0, 5.0, gpus_required=2),    # -> n1, 2 GPUs left there
        Job("pivot", 1.0, 1.0, gpus_required=4),  # reserves n1 at t=5
        Job("c", 1.1, 20.0, gpus_required=2),    # only fits n1 now: would delay pivot
        Job("d", 1.2, 20.0, gpus_required=1),    # fits n0, which the pivot doesn't need
    ]


def test_backfill_reserves_the_earliest_node_and_fills_others():
    f, _ = _run(_backfill_jobs(), EASYBackfillScheduler(), _two_nodes())
    assert f["r1"].node_id == "n0" and f["r2"].node_id == "n1"
    assert f["pivot"].start_time == pytest.approx(5.0)
    assert f["pivot"].node_id == "n1"
    assert f["d"].start_time == pytest.approx(1.2) and f["d"].node_id == "n0"
    assert f["c"].start_time == pytest.approx(6.0)


def test_backfill_on_reserved_node_if_done_before_shadow():
    jobs = _backfill_jobs()[:3] + [Job("short", 1.1, 2.0, gpus_required=2)]
    f, _ = _run(jobs, EASYBackfillScheduler(), _two_nodes())
    assert f["short"].start_time == pytest.approx(1.1)
    assert f["short"].node_id == "n1"
    assert f["pivot"].start_time == pytest.approx(5.0)


def test_backfill_reservation_respects_gpu_types_and_speed():
    cluster = GPUCluster.from_spec([
        {"type": "L4", "gpus_per_node": 4},
        {"type": "H100", "gpus_per_node": 4},
    ])
    jobs = [
        Job("h-run", 0.0, 20.0, gpus_required=3, allowed_gpu_types=("H100",)),  # ends t=10
        Job("pivot", 1.0, 2.0, gpus_required=4, allowed_gpu_types=("H100",)),
        # 1 GPU free on the H100 node; 7.0 / 2.0 = 3.5 runtime ends by t=10
        Job("fits-before", 1.1, 7.0, gpus_required=1, allowed_gpu_types=("H100",)),
    ]
    f, _ = _run(jobs, EASYBackfillScheduler(), cluster)
    assert f["fits-before"].start_time == pytest.approx(1.1)
    assert f["pivot"].start_time == pytest.approx(10.0)


@pytest.mark.parametrize("sched", [FIFOScheduler, SJFScheduler, EASYBackfillScheduler])
def test_gpu_time_conserved_on_heterogeneous_cluster(sched):
    cluster = GPUCluster.from_spec([
        {"type": "H100", "nodes": 1, "gpus_per_node": 4},
        {"type": "A100", "nodes": 2, "gpus_per_node": 4},
        {"type": "L4", "nodes": 1, "gpus_per_node": 2},
    ])
    jobs = [Job(f"j{i}", i * 0.7, 1.0 + (i * 37 % 11), gpus_required=1 + i % 4) for i in range(60)]
    f, m = _run(jobs, sched(), cluster)
    expected = sum(
        j.duration / cluster.gpu_types[j.gpu_type].speed * j.gpus_required for j in f.values()
    )
    assert m.busy_gpu_time == pytest.approx(expected)
    assert all(j.finish_time is not None for j in f.values())


# -------------------------------------------------------------------------
# Engine guard
# -------------------------------------------------------------------------

class _PinsToFullNode(FIFOScheduler):
    """Asks for a node that is full once, then lets the cluster place the job."""

    def __init__(self):
        super().__init__()
        self.blocked = []

    def pick_next(self, now, available_gpus):
        job = super().pick_next(now, available_gpus)
        if job is not None and not self.blocked and job.job_id == "second":
            self.q.appendleft(job)
            return (job, "n0")
        return job

    def on_job_blocked(self, job, now):
        self.blocked.append(job.job_id)
        self.q.popleft()
        self.q.appendleft(job)


def test_engine_refuses_placement_on_a_node_without_room():
    sched = _PinsToFullNode()
    jobs = [Job("first", 0.0, 5.0, gpus_required=4), Job("second", 1.0, 1.0, gpus_required=4)]
    f, _ = _run(jobs, sched, _two_nodes())
    assert sched.blocked == ["second"]
    # Blocked at t=1, the job is retried at the next event (t=5)
    assert f["second"].start_time == pytest.approx(5.0)


# -------------------------------------------------------------------------
# Cost
# -------------------------------------------------------------------------

def test_jobs_are_billed_at_their_gpu_type_price():
    cluster = _mixed_cluster()  # H100 x2 (price 1.8, speed 2), L4 x2 (price 0.25)
    jobs = [Job("h", 0.0, 10.0, gpus_required=2, tenant_id="t0", allowed_gpu_types=("H100",)),
            Job("l", 0.0, 3.5, gpus_required=1, tenant_id="t1", allowed_gpu_types=("L4",))]
    f, m = _run(jobs, FIFOScheduler(), cluster)
    assert m.job_cost["h"] == pytest.approx(5.0 * 2 * 1.8)
    assert m.job_cost["l"] == pytest.approx(10.0 * 1 * 0.25)
    assert m.tenant_cost == pytest.approx({"t0": 18.0, "t1": 2.5})
    assert m.billed_cost == pytest.approx(20.5)
    # The fleet costs 2*1.8 + 2*0.25 per time unit for the 10 units the run lasts
    assert m.capacity_cost == pytest.approx(10.0 * (3.6 + 0.5))
    assert m.work_done == pytest.approx(10.0 * 2 + 3.5)
    assert m.cost_per_work() == pytest.approx(41.0 / 23.5)


def test_preempted_job_is_billed_for_every_segment():
    cluster = GPUCluster.from_spec([{"type": "H100", "gpus_per_node": 1}])
    jobs = [Job("low", 0.0, 10.0, priority=0), Job("high", 2.0, 1.0, priority=5)]
    _, m = _run(jobs, PriorityScheduler(preemptive=True), cluster,
                preemption_mode="kill", restart_overhead=1.0)
    # low: 2 units run then killed, 1 unit overhead + 5 units to redo 10 of work
    assert m.job_cost["low"] == pytest.approx((2.0 + 1.0 + 5.0) * 1.8)
    assert m.finished_job_costs and len(m.finished_job_costs) == 2


def test_running_jobs_are_billed_up_to_a_cutoff():
    jobs = [Job("long", 0.0, 100.0, gpus_required=2)]
    metrics = MetricsCollector()
    SimEngine().run(jobs=jobs, cluster=GPUCluster(total_gpus=4), scheduler=FIFOScheduler(),
                    metrics=metrics, end_time=30.0)
    assert metrics.job_cost["long"] == pytest.approx(60.0)
    assert metrics.capacity_cost == pytest.approx(4 * 30.0)
    assert metrics.cost_per_work() is None  # nothing finished
    assert metrics.finished_job_costs == []
