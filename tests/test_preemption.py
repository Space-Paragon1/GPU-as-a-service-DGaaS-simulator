"""Tests for preemption: engine mechanics, preemptive schedulers, and accounting."""
from __future__ import annotations

import pytest

from gdaas_sim.cluster.cluster import GPUCluster
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.runner import run_one
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.sim.engine import Job, SimEngine
from gdaas_sim.workloads.synthetic import WorkloadConfig


def _run(jobs, scheduler, total_gpus=4, **engine_kwargs):
    engine = SimEngine(**engine_kwargs)
    metrics = MetricsCollector()
    finished = engine.run(jobs=jobs, cluster=GPUCluster(total_gpus=total_gpus),
                          scheduler=scheduler, metrics=metrics)
    return finished, metrics


def _low_then_high():
    """Low-priority job fills the cluster at t=0; high-priority job arrives at t=1."""
    return [
        Job("low", 0.0, 10.0, gpus_required=4, priority=0),
        Job("high", 1.0, 2.0, gpus_required=4, priority=5),
    ]


# -------------------------------------------------------------------------
# Engine mechanics
# -------------------------------------------------------------------------

def test_non_preemptive_priority_waits():
    f, m = _run(_low_then_high(), PriorityScheduler())
    assert f["high"].start_time == pytest.approx(10.0)
    assert m.preemptions == 0


def test_checkpoint_preemption_keeps_progress():
    f, m = _run(_low_then_high(), PriorityScheduler(preemptive=True))
    assert f["high"].start_time == pytest.approx(1.0)
    assert f["high"].finish_time == pytest.approx(3.0)
    # low ran 1 unit, then resumes at 3 with 9 left; its stale t=10 finish is ignored
    assert f["low"].finish_time == pytest.approx(12.0)
    assert f["low"].start_time == pytest.approx(0.0)  # first start is kept
    assert f["low"].preemptions == 1
    assert m.preemptions == 1
    assert m.wasted_gpu_time == pytest.approx(0.0)


def test_restart_overhead_delays_and_is_wasted():
    f, m = _run(_low_then_high(), PriorityScheduler(preemptive=True), restart_overhead=0.5)
    assert f["low"].finish_time == pytest.approx(12.5)
    assert m.wasted_gpu_time == pytest.approx(0.5 * 4)


def test_kill_mode_loses_progress():
    f, m = _run(_low_then_high(), PriorityScheduler(preemptive=True), preemption_mode="kill")
    assert f["low"].finish_time == pytest.approx(13.0)  # restarts from scratch at t=3
    assert m.wasted_gpu_time == pytest.approx(1.0 * 4)


def test_preempted_during_restart_overhead():
    """Only the overhead actually spent is wasted; no progress was made yet."""
    jobs = _low_then_high() + [Job("high2", 4.0, 1.0, gpus_required=4, priority=5)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True), restart_overhead=2.0)
    # low: runs [0,1) (1 done, 9 left); resumes at 3 with overhead until 5;
    # preempted at 4 by high2 (1 of 2 overhead spent); resumes at 5: 2 + 9 -> 16
    assert f["low"].preemptions == 2
    assert f["low"].finish_time == pytest.approx(16.0)
    assert m.wasted_gpu_time == pytest.approx((1.0 + 2.0) * 4)


def test_equal_priority_is_not_preempted():
    jobs = [Job("a", 0.0, 10.0, gpus_required=4, priority=3),
            Job("b", 1.0, 2.0, gpus_required=4, priority=3)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True))
    assert m.preemptions == 0
    assert f["b"].start_time == pytest.approx(10.0)


def test_no_preemption_when_it_would_not_free_enough():
    """Evicting the only lower-priority job (2 GPUs) can't fit a 4-GPU job."""
    jobs = [Job("low", 0.0, 10.0, gpus_required=2, priority=0),
            Job("mid", 0.0, 10.0, gpus_required=2, priority=9),
            Job("high", 1.0, 2.0, gpus_required=4, priority=5)]
    f, m = _run(jobs, PriorityScheduler(preemptive=True))
    assert m.preemptions == 0
    assert f["high"].start_time == pytest.approx(10.0)


def test_lowest_priority_evicted_first():
    jobs = [Job("p1", 0.0, 10.0, gpus_required=2, priority=1),
            Job("p0", 0.0, 10.0, gpus_required=2, priority=0),
            Job("high", 1.0, 2.0, gpus_required=2, priority=5)]
    f, _ = _run(jobs, PriorityScheduler(preemptive=True))
    assert f["p0"].preemptions == 1
    assert f["p1"].preemptions == 0


@pytest.mark.parametrize("kwargs", [{"restart_overhead": -1.0}, {"preemption_mode": "pause"}])
def test_invalid_engine_settings_raise(kwargs):
    with pytest.raises(ValueError):
        SimEngine(**kwargs)


# -------------------------------------------------------------------------
# Engine guards against broken schedulers
# -------------------------------------------------------------------------

class _PreemptsGhost(FIFOScheduler):
    def plan_preemption(self, now, available_gpus, running):
        return [Job("ghost", 0.0, 1.0)] if running else []


class _PreemptsThenIdles(FIFOScheduler):
    """Evicts a running job but never dispatches anything afterwards."""

    def __init__(self):
        super().__init__()
        self.idle = False

    def pick_next(self, now, available_gpus):
        return None if self.idle else super().pick_next(now, available_gpus)

    def plan_preemption(self, now, available_gpus, running):
        if running and not self.idle:
            self.idle = True
            return list(running)
        return []


def test_preempting_a_job_that_is_not_running_raises():
    with pytest.raises(RuntimeError, match="not running"):
        _run([Job("a", 0.0, 5.0)], _PreemptsGhost())


def test_preemption_that_starts_nothing_raises():
    with pytest.raises(RuntimeError, match="started none"):
        _run([Job("a", 0.0, 5.0)], _PreemptsThenIdles())


# -------------------------------------------------------------------------
# Accounting invariants on full workloads
# -------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["checkpoint", "kill"])
@pytest.mark.parametrize("overhead", [0.0, 1.0])
@pytest.mark.parametrize("name", ["priority-preempt", "edf-preempt"])
def test_gpu_time_is_conserved(name, mode, overhead):
    """Busy GPU-time = useful work + waste, and the tenant breakdown adds up."""
    wl = WorkloadConfig(n_jobs=300, seed=2).with_load(0.9, 16)
    r = run_one(name, 16, wl, engine_params={"restart_overhead": overhead,
                                             "preemption_mode": mode})
    m = r.metrics
    work = sum(j.duration * j.gpus_required for j in r.jobs)
    assert r.summary["jobs_finished"] == 300
    assert r.summary["preemptions"] > 0
    assert m.busy_gpu_time == pytest.approx(work + m.wasted_gpu_time, rel=1e-9)
    assert sum(m.tenant_gpu_time.values()) == pytest.approx(m.busy_gpu_time, rel=1e-9)
    assert r.summary["useful_utilization"] <= r.summary["utilization"]


def test_preemptive_priority_serves_top_priority_faster():
    wl = WorkloadConfig(n_jobs=600, seed=1).with_load(0.9, 16)

    def top_wait(name):
        jobs = run_one(name, 16, wl).jobs
        top = [j.start_time - j.arrival_time for j in jobs if j.priority == 3]
        return sum(top) / len(top)

    assert top_wait("priority-preempt") < top_wait("priority")


def test_engine_params_reach_the_engine():
    wl = WorkloadConfig(n_jobs=200, seed=1).with_load(0.9, 16)
    base = run_one("priority-preempt", 16, wl).summary
    costly = run_one("priority-preempt", 16, wl,
                     engine_params={"restart_overhead": 2.0}).summary
    assert base["wasted_gpu_time"] == 0.0
    assert costly["wasted_gpu_time"] > 0.0
