"""MIG partitioning: fractional-GPU jobs on MIG instances, placement, and accounting."""
from __future__ import annotations

import pytest

from gdaas_sim.cluster.cluster import GPUCluster, Node, build_cluster
from gdaas_sim.config import ExperimentConfig
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.runner import SCHEDULERS, run_one
from gdaas_sim.scheduler.fair_share import TenantFairScheduler
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.scheduler.sjf import SJFScheduler
from gdaas_sim.sim.engine import Job, SimEngine
from gdaas_sim.workloads.synthetic import WorkloadConfig
from gdaas_sim.workloads.trace import TraceWorkload

WHOLE_AND_MIG = {"nodes": [{"type": "A100", "gpus_per_node": 4},
                           {"type": "A100", "gpus_per_node": 2, "mig": "1g"},
                           {"type": "A100", "gpus_per_node": 2, "mig": "3g"}]}


def j(job_id, fraction=None, duration=10.0, gpus=1, arrival=0.0, **kw):
    return Job(job_id, arrival_time=arrival, duration=duration, gpus_required=gpus,
               gpu_fraction=fraction, **kw)


def simulate(jobs, cluster, scheduler=None, **engine):
    metrics = MetricsCollector()
    SimEngine(**engine).run(jobs=jobs, cluster=cluster, scheduler=scheduler or FIFOScheduler(),
                            metrics=metrics)
    return metrics


# -----------------------------------------------------------------------
# The cluster model
# -----------------------------------------------------------------------

def test_a_mig_node_group_splits_each_gpu_into_instances():
    c = build_cluster(None, WHOLE_AND_MIG)
    whole, one_g, three_g = c.nodes
    assert [n.node_id for n in c.nodes] == ["a100-0", "a100-1g-0", "a100-3g-0"]
    assert (whole.gpus, whole.size, whole.physical_gpus) == (4, 1.0, 4)
    assert (one_g.gpus, one_g.size, one_g.physical_gpus) == (14, 1 / 7, 2)
    assert (three_g.gpus, three_g.size, three_g.physical_gpus) == (4, 3 / 7, 2)
    # Physical GPUs everywhere except the free-device count
    assert c.total_gpus == 8
    assert c.effective_gpus == 8.0
    assert c.gpus_by_type() == {"A100": 8}
    assert c.available_gpus == 4 + 14 + 4
    assert c.mig_sizes == (1 / 7, 3 / 7)
    assert c.describe() == "8 GPUs on 3 nodes (A100: 8), 2 as MIG 1g, 2 as MIG 3g"


def test_mig_validation():
    with pytest.raises(ValueError, match="unknown MIG profile '5g'"):
        Node("n", 7, mig="5g")
    with pytest.raises(ValueError, match="multiple of 7"):
        Node("n", 8, mig="1g")
    with pytest.raises(ValueError, match="unknown MIG profile"):
        build_cluster(None, {"nodes": [{"gpus_per_node": 8, "mig": "8g"}]})
    with pytest.raises(ValueError, match="Unknown node group key"):
        build_cluster(None, {"nodes": [{"gpus_per_node": 8, "mig_profile": "1g"}]})


def test_only_jobs_needing_part_of_a_gpu_run_on_mig_instances():
    c = build_cluster(None, WHOLE_AND_MIG)
    whole, one_g, three_g = c.nodes
    assert c.allows(j("w"), whole) and not c.allows(j("w"), one_g)
    assert not c.allows(j("w"), three_g)
    small, medium, large = j("s", 0.1), j("m", 0.4), j("l", 0.5)
    assert all(c.allows(small, n) for n in c.nodes)
    assert not c.allows(medium, one_g) and c.allows(medium, three_g)
    assert not c.allows(large, three_g) and c.allows(large, whole)  # takes a whole GPU
    # An exact fit counts, despite float rounding
    assert c.allows(j("x", 3 / 7), three_g)
    # GPU types still apply
    assert not c.allows(j("t", 0.1, allowed_gpu_types=("H100",)), one_g)


def test_device_class_is_the_smallest_instance_a_job_can_use():
    c = build_cluster(None, WHOLE_AND_MIG)
    assert c.device_class(j("w")) is None
    assert c.device_class(j("a", 0.1)) == c.device_class(j("b", 0.14)) == 1 / 7
    assert c.device_class(j("c", 0.2)) == 3 / 7
    assert c.device_class(j("d", 0.9)) is None  # only whole GPUs, like a whole job
    assert GPUCluster(total_gpus=4).device_class(j("e", 0.1)) is None


def test_a_small_job_takes_the_smallest_instance_before_a_whole_gpu():
    for placement in ("best_fit", "first_fit", "worst_fit"):
        c = build_cluster(None, {**WHOLE_AND_MIG, "placement": placement})
        c.allocate(j("busy", gpus=3))  # best fit would otherwise pick the fullest node
        assert [n.node_id for n in c.candidate_nodes(j("s", 0.1))] == \
            ["a100-1g-0", "a100-3g-0", "a100-0"]
        assert [n.node_id for n in c.candidate_nodes(j("m", 0.3))] == ["a100-3g-0", "a100-0"]
        assert [n.node_id for n in c.candidate_nodes(j("w"))] == ["a100-0"]


def test_held_gpus_is_the_share_of_a_gpu_its_devices_hold():
    c = build_cluster(None, WHOLE_AND_MIG)
    small, whole = j("s", 0.1), j("w", gpus=2)
    assert c.held_gpus(small) == 1.0  # not placed yet: counted as whole devices
    c.allocate(small)
    small.node_id = c.node_of("s")
    assert c.held_gpus(small) == pytest.approx(1 / 7)
    c.allocate(whole)
    whole.node_id = c.node_of("w")
    assert c.held_gpus(whole) == 2.0


def test_could_ever_place_checks_instance_sizes():
    mig_only = build_cluster(None, {"nodes": [{"gpus_per_node": 1, "mig": "2g"}]})
    assert mig_only.could_ever_place(j("s", 0.25))
    assert not mig_only.could_ever_place(j("l", 0.5))
    assert not mig_only.could_ever_place(j("w"))


# -----------------------------------------------------------------------
# The engine and metrics
# -----------------------------------------------------------------------

@pytest.mark.parametrize("fraction,gpus", [(0.0, 1), (1.0, 1), (1.5, 1), (0.5, 2)])
def test_gpu_fraction_validation(fraction, gpus):
    with pytest.raises(ValueError, match="gpu_fraction must be in"):
        simulate([j("x", fraction, gpus=gpus)], GPUCluster(total_gpus=4))


def test_a_job_too_big_for_every_instance_is_rejected_up_front():
    cluster = build_cluster(None, {"nodes": [{"gpus_per_node": 1, "mig": "1g"}]})
    with pytest.raises(ValueError, match="needs 0.5 of a GPU, but no node has a GPU or MIG"):
        simulate([j("x", 0.5)], cluster)


def test_seven_small_jobs_share_one_gpu_and_count_as_one_busy_gpu():
    cluster = build_cluster(None, {"nodes": [{"type": "A100", "gpus_per_node": 1,
                                              "mig": "1g"}]})
    jobs = [j(f"j{i}", 0.1) for i in range(7)]
    metrics = simulate(jobs, cluster)
    assert all(job.start_time == 0.0 for job in jobs)
    assert metrics.busy_gpu_time == pytest.approx(10.0)  # 7 x 1/7 of a GPU for 10
    assert metrics.snapshot_utilization(10.0, cluster) == pytest.approx(1.0)
    assert metrics.billed_cost == pytest.approx(10.0)
    assert metrics.capacity_cost == pytest.approx(10.0)
    assert metrics.work_done == pytest.approx(7.0)  # each needed 0.1 of a GPU


def test_a_small_job_on_a_whole_gpu_holds_all_of_it():
    cluster = GPUCluster(total_gpus=1)
    metrics = simulate([j("s", 0.25)], cluster)
    assert metrics.busy_gpu_time == pytest.approx(10.0)
    assert metrics.work_done == pytest.approx(2.5)
    assert metrics.cost_per_work() == pytest.approx(4.0)


def test_wasted_gpu_time_counts_the_instance_share():
    cluster = build_cluster(None, {"nodes": [{"gpus_per_node": 1, "mig": "4g"}]})
    low = j("low", 0.5, duration=10.0, priority=0)
    high = j("high", 0.5, duration=5.0, arrival=1.0, priority=5)
    metrics = simulate([low, high], cluster, PriorityScheduler(preemptive=True),
                       restart_overhead=0.5)
    assert low.preemptions == 1
    assert low.finish_time == pytest.approx(15.5)
    assert metrics.wasted_gpu_time == pytest.approx(0.5 * 4 / 7)


def test_rounding_in_fractional_demand_does_not_count_as_contention():
    cluster = build_cluster(None, {"nodes": [{"gpus_per_node": 2, "mig": "2g"}]})
    # 0.1 + 0.2 - 0.1 - 0.2 leaves a residue of about 3e-17
    metrics = simulate([j("a", 0.1), j("b", 0.2, arrival=1.0), j("c", 0.1, arrival=20.0)],
                       cluster)
    assert metrics.contended_time == 0.0
    assert metrics.fair_share_gap() is None


def test_fair_share_counts_usage_in_physical_gpus():
    cluster = build_cluster(None, {"nodes": [{"gpus_per_node": 1, "mig": "1g"}]})
    s = TenantFairScheduler()
    s.bind_cluster(cluster)
    jobs = [j(f"j{i}", 0.1, tenant_id="t") for i in range(7)]
    for job in jobs:
        cluster.allocate(job)
        job.node_id = cluster.node_of(job.job_id)
        s.on_job_start(job, now=0.0)
    assert s.normalized_usage("t") == pytest.approx(1.0)
    for job in jobs:
        s.on_job_finish(job, now=1.0)
    assert "t" not in s._running_gpu  # back to zero despite rounding


def test_jobs_needing_different_instances_are_queued_apart():
    # The 0.3 job can't use the free 1g instance; the 0.1 job behind it can
    cluster = build_cluster(None, {"nodes": [{"gpus_per_node": 1, "mig": "1g"},
                                             {"gpus_per_node": 1}]})
    jobs = [j("whole", duration=20.0), j("medium", 0.3, arrival=1.0),
            j("small", 0.1, arrival=2.0)]
    simulate(jobs, cluster, SJFScheduler())
    assert [job.start_time for job in jobs] == [0.0, 20.0, 2.0]


# -----------------------------------------------------------------------
# Every scheduler, end to end
# -----------------------------------------------------------------------

@pytest.mark.parametrize("name", list(SCHEDULERS))
def test_every_scheduler_runs_small_jobs_on_instances_large_enough(name):
    workload = WorkloadConfig(n_jobs=400, seed=3, gpu_req_choices=(0.1, 0.25, 0.4, 1, 2, 4))
    cluster = build_cluster(None, WHOLE_AND_MIG)
    result = run_one(name, None, workload.with_load(0.9, cluster.effective_gpus),
                     cluster=WHOLE_AND_MIG, engine_params={"restart_overhead": 0.5})
    assert result.summary["jobs_finished"] == 400
    sizes = {n.node_id: n.size for n in cluster.nodes}
    for job in result.jobs:
        if job.gpu_fraction is None:
            assert sizes[job.node_id] == 1.0
        else:
            assert job.gpu_fraction <= sizes[job.node_id] + 1e-9
    assert 0 < result.summary["utilization"] <= 1.0


# -----------------------------------------------------------------------
# Workloads and configs
# -----------------------------------------------------------------------

def test_fractional_gpu_choices_make_fractional_jobs():
    cfg = WorkloadConfig(n_jobs=300, seed=1, gpu_req_choices=(0.25, 1, 2))
    jobs = cfg.generate()
    small = [x for x in jobs if x.gpu_fraction is not None]
    assert small and all(x.gpu_fraction == 0.25 and x.gpus_required == 1 for x in small)
    assert {x.gpus_required for x in jobs if x.gpu_fraction is None} == {1, 2}
    assert cfg.mean_gpus == pytest.approx(3.25 / 3)
    assert cfg.requirements() == {(0.25, ()), (1, ()), (2, ())}


def test_whole_gpu_choices_draw_the_same_jobs_as_before():
    # Same draws whether choices are ints or a mix: only the values differ
    ints = WorkloadConfig(n_jobs=50, seed=2, gpu_req_choices=(1, 2, 4)).generate()
    mixed = WorkloadConfig(n_jobs=50, seed=2, gpu_req_choices=(0.5, 2, 4)).generate()
    assert [x.duration for x in ints] == [x.duration for x in mixed]
    assert [x.gpus_required > 1 for x in ints] == [x.gpus_required > 1 for x in mixed]


@pytest.mark.parametrize("choices", [(1.5,), (0,), (-1, 1), ()])
def test_bad_gpu_choices_are_rejected(choices):
    with pytest.raises(ValueError, match="gpu_req_choices"):
        WorkloadConfig(gpu_req_choices=choices)


def test_config_with_mig_validates_fractions_against_instances(tmp_path):
    ok = ExperimentConfig(cluster=WHOLE_AND_MIG, n_jobs=100, seeds=[1], loads=[0.5],
                          schedulers=["fifo"], workload={"gpu_req_choices": [0.1, 0.5, 2]})
    assert ok.base_workload().gpu_req_choices == (0.1, 0.5, 2)
    mig_only = {"nodes": [{"gpus_per_node": 2, "mig": "1g"}]}
    with pytest.raises(ValueError, match="includes 0.5, but no node has a GPU or MIG"):
        ExperimentConfig(cluster=mig_only, n_jobs=100, seeds=[1], loads=[0.5],
                         schedulers=["fifo"], workload={"gpu_req_choices": [0.1, 0.5]})
    path = tmp_path / "mig.yaml"
    ok.save_yaml(str(path))
    assert ExperimentConfig.from_yaml(str(path)) == ok


def test_trace_keeps_fractions_only_when_asked(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("arrival_time,duration,gpus_required\n0,10,0.5\n1,10,0.25\n2,10,2\n")
    rounded = TraceWorkload(path=str(path))
    assert [(x.gpus_required, x.gpu_fraction) for x in rounded.generate()] == \
        [(1, None), (1, None), (2, None)]
    assert rounded.mean_gpu_demand == pytest.approx(40 / 3)
    assert rounded.requirements() == {(1, ()), (2, ())}
    kept = TraceWorkload(path=str(path), fractional=True)
    assert [(x.gpus_required, x.gpu_fraction) for x in kept.generate()] == \
        [(1, 0.5), (1, 0.25), (2, None)]
    assert kept.mean_gpu_demand == pytest.approx(27.5 / 3)
    assert kept.requirements() == {(0.5, ()), (0.25, ()), (2, ())}


def test_summaries_split_waits_by_job_size_only_with_partial_gpu_jobs():
    plain = run_one("fifo", 8, WorkloadConfig(n_jobs=50, seed=1).with_load(0.8, 8)).summary
    assert not any(k.startswith(("partial_gpu_", "whole_gpu_")) for k in plain)
    workload = WorkloadConfig(n_jobs=200, seed=1, gpu_req_choices=(0.1, 1, 2))
    result = run_one("fifo", None, workload.with_load(0.9, 8.0), cluster=WHOLE_AND_MIG)
    s = result.summary
    partial = [x.start_time - x.arrival_time for x in result.jobs if x.gpu_fraction]
    whole = [x.start_time - x.arrival_time for x in result.jobs if not x.gpu_fraction]
    assert s["partial_gpu_jobs"] == len(partial) and s["whole_gpu_jobs"] == len(whole)
    assert s["partial_gpu_avg_wait"] == pytest.approx(sum(partial) / len(partial))
    assert s["whole_gpu_avg_wait"] == pytest.approx(sum(whole) / len(whole))
    assert s["partial_gpu_p95_wait"] is not None
