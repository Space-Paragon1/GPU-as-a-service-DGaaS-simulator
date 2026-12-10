"""
Run one simulation and summarize it.

This is the single place that turns (scheduler, cluster size, workload) into a row
of results. The experiment CLI, the dashboard and the tests all go through it, so
they always compute metrics the same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from gdaas_sim.cluster.cluster import build_cluster
from gdaas_sim.metrics.collector import MetricsCollector
from gdaas_sim.scheduler.backfill import EASYBackfillScheduler
from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.scheduler.conservative import ConservativeBackfillScheduler
from gdaas_sim.scheduler.edf import EDFScheduler
from gdaas_sim.scheduler.fair_share import TenantFairScheduler
from gdaas_sim.scheduler.fifo import FIFOScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.scheduler.round_robin import RoundRobinScheduler
from gdaas_sim.scheduler.sjf import SJFScheduler
from gdaas_sim.sim.engine import Job, SimEngine
from gdaas_sim.workloads.synthetic import WorkloadConfig
from gdaas_sim.workloads.trace import TraceWorkload

# Anything with generate(), offered_load(), mean_rate and seed
Workload = Union[WorkloadConfig, TraceWorkload]

# name -> callable that builds the scheduler (a class, or a class with preset arguments)
SCHEDULERS: Dict[str, Callable[..., SchedulerBase]] = {
    "fifo":             FIFOScheduler,
    "sjf":              SJFScheduler,
    "fair":             TenantFairScheduler,
    "edf":              EDFScheduler,
    "priority":         PriorityScheduler,
    "rr":               RoundRobinScheduler,
    "backfill":         EASYBackfillScheduler,
    "conservative":     ConservativeBackfillScheduler,
    "priority-preempt": partial(PriorityScheduler, preemptive=True),
    "edf-preempt":      partial(EDFScheduler, preemptive=True),
}

SCHEDULER_LABELS: Dict[str, str] = {
    "fifo":             "FIFO",
    "sjf":              "SJF",
    "fair":             "Fair Share",
    "edf":              "EDF",
    "priority":         "Priority",
    "rr":               "Round Robin",
    "backfill":         "EASY Backfill",
    "conservative":     "Conservative Backfill",
    "priority-preempt": "Priority (preemptive)",
    "edf-preempt":      "EDF (preemptive)",
}


def register_scheduler(name: str, factory: Callable[..., SchedulerBase],
                       label: Optional[str] = None) -> None:
    """
    Add a scheduler under ``name`` so run_one, sweeps and ExperimentConfig can
    use it like the built-in ones. ``factory`` is a SchedulerBase subclass (or
    any callable returning one) and receives ``scheduler_params`` as keyword
    arguments; ``label`` is its display name (default: ``name``).

    Call it at module level, not under ``if __name__ == "__main__":``, so the
    worker processes of a parallel sweep register it too when they import
    your module.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"Scheduler name must be a non-empty string, got {name!r}")
    if not callable(factory):
        raise ValueError(f"Scheduler factory for '{name}' must be callable")
    existing = SCHEDULERS.get(name)
    if existing is not None and existing is not factory:
        raise ValueError(f"A different scheduler is already registered as '{name}'")
    SCHEDULERS[name] = factory
    SCHEDULER_LABELS[name] = label or name


@dataclass
class RunResult:
    """Everything produced by one simulation run."""

    scheduler: str
    total_gpus: int
    workload: Workload
    jobs: List[Job]
    metrics: MetricsCollector
    sim_end: float
    summary: Dict[str, Any]


def make_scheduler(name: str, **params: Any) -> SchedulerBase:
    """
    Instantiate a scheduler by its registry key (e.g. ``"backfill"``), passing
    ``params`` to its constructor (e.g. ``starvation_threshold=50``).
    """
    try:
        cls = SCHEDULERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown scheduler '{name}'. Valid options: {list(SCHEDULERS)}"
        ) from None
    try:
        return cls(**params)
    except TypeError as e:
        raise ValueError(f"Invalid parameters for scheduler '{name}': {e}") from None


def percentile(xs: Sequence[float], p: float) -> Optional[float]:
    """p-th percentile with linear interpolation; None for an empty input."""
    if len(xs) == 0:
        return None
    return float(np.percentile(xs, p))


def _mean(xs: Sequence[float]) -> Optional[float]:
    return float(np.mean(xs)) if len(xs) else None


def summarize(metrics: MetricsCollector, total_gpus: int, sim_end: float) -> Dict[str, Any]:
    """Turn a finished MetricsCollector into a flat dict of headline metrics."""
    all_waits = list(metrics.wait_times) + list(metrics.unfinished_waits)
    span = sim_end - metrics.warmup  # utilization covers [warmup, end]
    return {
        "sim_end_time":            sim_end,
        "jobs_arrived":            metrics.arrivals,
        "jobs_finished":           metrics.finishes,
        "jobs_unfinished":         metrics.jobs_unfinished,
        # Jobs that arrived before warmup_time are left out of the job statistics
        "warmup_jobs":             metrics.warmup_arrivals,
        "warmup_time":             metrics.warmup,
        "utilization":             (metrics.busy_gpu_time / (total_gpus * span))
                                   if span > 0 else 0.0,
        # Excludes GPU-time wasted on restart overhead and work lost to preemption
        "useful_utilization":      ((metrics.busy_gpu_time - metrics.wasted_gpu_time)
                                    / (total_gpus * span)) if span > 0 else 0.0,
        "avg_wait":                _mean(metrics.wait_times),
        "p50_wait":                percentile(metrics.wait_times, 50),
        "p95_wait":                percentile(metrics.wait_times, 95),
        "p99_wait":                percentile(metrics.wait_times, 99),
        # Includes jobs still waiting at a cutoff, so starvation can't hide
        "max_wait":                max(all_waits) if all_waits else None,
        "avg_turnaround":          _mean(metrics.turnaround_times),
        "avg_slowdown":            _mean(metrics.slowdowns),
        "p95_slowdown":            percentile(metrics.slowdowns, 95),
        "sla_wait_violations":     metrics.sla_wait_violations,
        "sla_deadline_violations": metrics.sla_deadline_violations,
        "jain_slowdown":           metrics.jain_slowdown(),
        "fair_share_gap":          metrics.fair_share_gap(),
        "preemptions":             metrics.preemptions,
        "wasted_gpu_time":         metrics.wasted_gpu_time,
        "jain_gpu_time":           metrics.jain_fairness(),
        "billed_cost":             metrics.billed_cost,
        "capacity_cost":           metrics.capacity_cost,
        "cost_per_work":           metrics.cost_per_work(),
        "avg_job_cost":            _mean(metrics.finished_job_costs),
        **tier_summary(metrics),
        **size_summary(metrics),
    }


def size_summary(metrics: MetricsCollector) -> Dict[str, Any]:
    """
    Waits of jobs needing part of a GPU (``partial_gpu_*``) and whole GPUs
    (``whole_gpu_*``); empty unless some measured job needed part of a GPU.
    """
    if "partial" not in metrics.size_wait_times:
        return {}
    out: Dict[str, Any] = {}
    for size in ("partial", "whole"):
        waits = metrics.size_wait_times.get(size, [])
        out[f"{size}_gpu_jobs"] = len(waits)
        out[f"{size}_gpu_avg_wait"] = _mean(waits)
        out[f"{size}_gpu_p95_wait"] = percentile(waits, 95)
    return out


def tier_summary(metrics: MetricsCollector) -> Dict[str, Any]:
    """Per-service-tier metrics, as ``tier_<name>_<metric>`` keys; empty without tiers."""
    out: Dict[str, Any] = {}
    for tier, waits in sorted(metrics.tier_wait_times.items()):
        prefix = f"tier_{tier}_"
        out[prefix + "jobs"] = len(waits)
        out[prefix + "avg_wait"] = _mean(waits)
        out[prefix + "p95_wait"] = percentile(waits, 95)
        out[prefix + "sla_wait_violations"] = metrics.tier_sla_wait_violations.get(tier, 0)
        out[prefix + "preemptions"] = metrics.tier_preemptions.get(tier, 0)
        out[prefix + "billed_cost"] = metrics.tier_cost.get(tier, 0.0)
    return out


def run_one(
    scheduler: str,
    total_gpus: Optional[int] = None,
    workload: Optional[Workload] = None,
    end_time: Optional[float] = None,
    scheduler_params: Optional[Dict[str, Any]] = None,
    engine_params: Optional[Dict[str, Any]] = None,
    cluster: Optional[Dict[str, Any]] = None,
    warmup_jobs: int = 0,
) -> RunResult:
    """
    Generate the workload, simulate it under ``scheduler`` and summarize the run.

    ``workload`` is a synthetic ``WorkloadConfig`` or a ``TraceWorkload``.

    The cluster is ``total_gpus`` GPUs on one node, or described by ``cluster``
    (node groups, GPU types, placement; see ``gdaas_sim.cluster.build_cluster``).
    ``scheduler_params`` are passed to the scheduler's constructor and
    ``engine_params`` to SimEngine's (``restart_overhead``, ``preemption_mode``).

    ``warmup_jobs`` leaves the first arrivals out of the results, so they
    describe the steady state rather than the empty cluster at the start.
    Measurement starts when job number ``warmup_jobs + 1`` arrives (counting
    from 1): earlier jobs are excluded from the job statistics, and utilization
    and the fair-share gap cover only the time from then on. The summary's
    ``warmup_jobs`` is how many were excluded, which is fewer than asked if
    several jobs arrive at that same instant.
    """
    if workload is None:
        raise ValueError("run_one needs a workload")
    if warmup_jobs < 0:
        raise ValueError(f"warmup_jobs must be >= 0, got {warmup_jobs}")
    gpu_cluster = build_cluster(total_gpus, cluster)
    total_gpus = gpu_cluster.total_gpus
    sched = make_scheduler(scheduler, **(scheduler_params or {}))
    jobs = workload.generate()
    warmup = 0.0
    if warmup_jobs:
        if warmup_jobs >= len(jobs):
            raise ValueError(
                f"warmup_jobs ({warmup_jobs}) must be less than the number of jobs ({len(jobs)})"
            )
        warmup = sorted(j.arrival_time for j in jobs)[warmup_jobs]
    # Fair-share entitlements use the scheduler's tenant weights, if it has any
    metrics = MetricsCollector(tenant_weights=getattr(sched, "weights", None) or None,
                               warmup=warmup)
    engine = SimEngine(**(engine_params or {}))
    engine.run(jobs=jobs, cluster=gpu_cluster, scheduler=sched, metrics=metrics,
               end_time=end_time)

    summary: Dict[str, Any] = {
        "scheduler":       scheduler,
        "scheduler_label": SCHEDULER_LABELS[scheduler],
        "seed":            workload.seed,
        "load":            workload.offered_load(gpu_cluster.effective_gpus),
        "arrival_rate":    workload.mean_rate,
        "total_gpus":      total_gpus,
        "n_jobs":          len(jobs),
    }
    summary.update(summarize(metrics, total_gpus, engine.time))

    return RunResult(
        scheduler=scheduler,
        total_gpus=total_gpus,
        workload=workload,
        jobs=jobs,
        metrics=metrics,
        sim_end=engine.time,
        summary=summary,
    )
