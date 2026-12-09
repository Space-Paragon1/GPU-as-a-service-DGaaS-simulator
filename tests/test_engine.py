"""Tests for SimEngine discrete-event loop."""
from __future__ import annotations

import pytest

from gdaas_sim.cluster.cluster import GPUCluster
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.sim.engine import Job, SimEngine, SimulationStallError


def _run(jobs, total_gpus=8):
    engine = SimEngine()
    cluster = GPUCluster(total_gpus=total_gpus)
    scheduler = FIFOScheduler()
    metrics = MetricsCollector()
    finished = engine.run(jobs=jobs, cluster=cluster, scheduler=scheduler, metrics=metrics)
    return engine, cluster, metrics, finished


def test_all_jobs_finish():
    jobs = [
        Job("j0", 0.0, 5.0, gpus_required=1),
        Job("j1", 1.0, 3.0, gpus_required=2),
        Job("j2", 2.0, 7.0, gpus_required=1),
    ]
    _, _, metrics, _ = _run(jobs)
    assert metrics.finishes == 3
    assert metrics.arrivals == 3


def test_finish_time_after_start_time():
    jobs = [Job("j0", 0.0, 5.0)]
    _, _, _, finished = _run(jobs)
    j = finished["j0"]
    assert j.finish_time is not None
    assert j.start_time is not None
    assert j.finish_time >= j.start_time


def test_start_time_at_or_after_arrival():
    jobs = [Job("j0", 3.5, 2.0)]
    _, _, _, finished = _run(jobs)
    j = finished["j0"]
    assert j.start_time >= j.arrival_time


def test_gpu_constraint_respected():
    """A job requiring more GPUs than available must wait for a running job to finish."""
    jobs = [
        Job("j_big", 0.0, 10.0, gpus_required=6),   # uses 6/8 GPUs
        Job("j_also_big", 0.0, 3.0, gpus_required=4),  # needs 4, only 2 left → waits
    ]
    _, _, _, finished = _run(jobs, total_gpus=8)
    # j_also_big must start after j_big finishes (at t=10)
    assert finished["j_also_big"].start_time >= 10.0


def test_duplicate_job_id_raises():
    jobs = [Job("j0", 0.0, 1.0), Job("j0", 1.0, 1.0)]
    with pytest.raises(ValueError, match="Duplicate job_id"):
        _run(jobs)


def test_engine_time_advances():
    jobs = [Job("j0", 0.0, 5.0), Job("j1", 0.0, 3.0)]
    engine, _, _, _ = _run(jobs)
    assert engine.time > 0.0


def test_end_time_stops_simulation():
    """With end_time set, jobs arriving after it should not be processed."""
    jobs = [
        Job("j_early", 0.0, 1.0),
        Job("j_late", 100.0, 1.0),
    ]
    engine = SimEngine()
    cluster = GPUCluster(total_gpus=4)
    scheduler = FIFOScheduler()
    metrics = MetricsCollector()
    engine.run(jobs=jobs, cluster=cluster, scheduler=scheduler,
               metrics=metrics, end_time=10.0)
    assert metrics.finishes == 1  # only j_early should complete


# -------------------------------------------------------------------------
# Validation and stall detection
# -------------------------------------------------------------------------

def test_job_larger_than_cluster_raises():
    """A job that can never fit must fail loudly instead of deadlocking the queue."""
    jobs = [Job("big", 0.0, 5.0, gpus_required=8), Job("small", 1.0, 2.0)]
    with pytest.raises(ValueError, match="needs 8 GPUs but the cluster only has 4"):
        _run(jobs, total_gpus=4)


def test_zero_gpu_job_raises():
    with pytest.raises(ValueError, match="gpus_required must be >= 1"):
        _run([Job("j0", 0.0, 5.0, gpus_required=0)])


def test_negative_duration_raises():
    with pytest.raises(ValueError, match="duration must be >= 0"):
        _run([Job("j0", 0.0, -1.0)])


class _DropsJobsScheduler(FIFOScheduler):
    """Broken scheduler: never dispatches anything."""

    def pick_next(self, now, available_gpus):
        return None


def test_stalled_scheduler_raises():
    engine = SimEngine()
    with pytest.raises(SimulationStallError, match="2 unfinished job"):
        engine.run(
            jobs=[Job("j0", 0.0, 1.0), Job("j1", 1.0, 1.0)],
            cluster=GPUCluster(total_gpus=4),
            scheduler=_DropsJobsScheduler(),
            metrics=MetricsCollector(),
        )


# -------------------------------------------------------------------------
# end_time cutoffs
# -------------------------------------------------------------------------

def test_end_time_reports_unfinished_jobs():
    """Jobs that arrived before the cutoff but didn't finish are reported, not dropped."""
    jobs = [
        Job("running", 0.0, 50.0, gpus_required=4),  # still running at t=10
        Job("queued", 1.0, 5.0, gpus_required=4),    # waiting behind it
        Job("future", 20.0, 1.0),                    # arrives after the cutoff
    ]
    engine = SimEngine()
    metrics = MetricsCollector()
    engine.run(jobs=jobs, cluster=GPUCluster(total_gpus=4), scheduler=FIFOScheduler(),
               metrics=metrics, end_time=10.0)

    assert engine.time == 10.0
    assert sorted(j.job_id for j in engine.unfinished) == ["queued", "running"]
    assert metrics.jobs_unfinished == 2
    # running job waited 0; queued job has waited 9 so far
    assert sorted(metrics.unfinished_waits) == pytest.approx([0.0, 9.0])


def test_end_time_utilization_covers_whole_window():
    """Utilization after a cutoff integrates up to end_time, not the last event."""
    engine = SimEngine()
    metrics = MetricsCollector()
    engine.run(jobs=[Job("j0", 0.0, 100.0, gpus_required=2)], cluster=GPUCluster(total_gpus=4),
               scheduler=FIFOScheduler(), metrics=metrics, end_time=10.0)
    assert metrics.busy_gpu_time == pytest.approx(20.0)  # 2 GPUs x 10 time units


# -------------------------------------------------------------------------
# Reuse
# -------------------------------------------------------------------------

def test_engine_can_be_reused():
    engine = SimEngine()
    for _ in range(2):
        metrics = MetricsCollector()
        engine.run(jobs=[Job("j0", 0.0, 5.0)], cluster=GPUCluster(total_gpus=4),
                   scheduler=FIFOScheduler(), metrics=metrics)
        assert metrics.finishes == 1
        assert engine.time == pytest.approx(5.0)


def test_same_jobs_replayed_give_same_results():
    """run() resets start/finish times, so a job list can be replayed."""
    jobs = [Job("j0", 0.0, 5.0, gpus_required=4), Job("j1", 1.0, 2.0, gpus_required=4)]
    first = {j.job_id: j.start_time for j in _run(jobs, total_gpus=4)[3].values()}
    second = {j.job_id: j.start_time for j in _run(jobs, total_gpus=4)[3].values()}
    assert first == second == {"j0": 0.0, "j1": 5.0}


def test_negative_estimate_raises():
    with pytest.raises(ValueError, match="estimated_duration must be >= 0"):
        _run([Job("j0", 0.0, 5.0, estimated_duration=-1.0)])


def test_engine_runs_true_duration_not_estimate():
    _, _, _, finished = _run([Job("j0", 0.0, 5.0, estimated_duration=20.0)])
    assert finished["j0"].finish_time == pytest.approx(5.0)
