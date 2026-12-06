from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(order=True)
class Event:
    time: float
    seq: int
    kind: str = field(compare=False)
    job_id: str = field(compare=False)


@dataclass
class Job:
    job_id: str
    arrival_time: float
    duration: float
    gpus_required: int = 1
    tenant_id: str = "tenant_0"  # NEW: multi-tenant support

    # SLA fields
    deadline: Optional[float] = None      # absolute simulation time deadline
    max_wait: Optional[float] = None      # max allowed queue wait

    # Scheduling priority: higher integer = higher priority (used by PriorityScheduler)
    priority: int = 0

    # The runtime the user asked for. Schedulers that plan ahead (SJF, Backfill)
    # only see this, never the true duration. None = a perfect estimate.
    estimated_duration: Optional[float] = None

    # Filled by simulator
    start_time: Optional[float] = None
    finish_time: Optional[float] = None

    @property
    def runtime_estimate(self) -> float:
        """The runtime a scheduler may plan with: estimated_duration if set, else duration."""
        return self.duration if self.estimated_duration is None else self.estimated_duration


class SimulationStallError(RuntimeError):
    """The event queue ran out while some jobs had still not finished.

    This happens when a scheduler stops dispatching jobs that could run, or drops
    a job it was given. Without this check the run would end quietly and those
    jobs would be missing from every metric.
    """


class SimEngine:
    """
    Discrete-event simulation engine for scheduling jobs on a GPU cluster.

    Event types:
      - "ARRIVE": job enters queue
      - "FINISH": job completes and frees GPUs

    ``run()`` writes ``start_time`` and ``finish_time`` onto the Job objects it is
    given, and clears them first, so the same job list can be replayed through
    several schedulers. One engine can also be reused for several runs.
    """

    def __init__(self):
        self.time: float = 0.0
        self._seq: int = 0
        self._pq: List[Event] = []  # priority queue of events
        self.jobs: Dict[str, Job] = {}
        self.unfinished: List[Job] = []

    def schedule_event(self, time: float, kind: str, job_id: str) -> None:
        self._seq += 1
        heapq.heappush(self._pq, Event(time=time, seq=self._seq, kind=kind, job_id=job_id))

    def run(
        self,
        jobs: List[Job],
        cluster,
        scheduler,
        metrics,
        end_time: Optional[float] = None,
    ) -> Dict[str, Job]:
        """
        Run the simulation until every job has finished, or until ``end_time``.

        Raises ``ValueError`` for a job that can never run on ``cluster``, and
        ``SimulationStallError`` if the run ends (without ``end_time``) while
        jobs are still unfinished. After a run cut short by ``end_time``,
        ``self.unfinished`` lists the jobs that had arrived but not finished.
        """
        # Fresh state, so the engine can be reused
        self.time = 0.0
        self._seq = 0
        self._pq = []
        self.jobs = {}
        self.unfinished = []

        # Validate + register jobs, then schedule arrivals
        for j in jobs:
            if j.job_id in self.jobs:
                raise ValueError(f"Duplicate job_id: {j.job_id}")
            if j.gpus_required < 1:
                raise ValueError(
                    f"Job {j.job_id}: gpus_required must be >= 1, got {j.gpus_required}"
                )
            if j.gpus_required > cluster.total_gpus:
                raise ValueError(
                    f"Job {j.job_id} needs {j.gpus_required} GPUs but the cluster only "
                    f"has {cluster.total_gpus}; it could never run"
                )
            if j.duration < 0:
                raise ValueError(f"Job {j.job_id}: duration must be >= 0, got {j.duration}")
            if j.estimated_duration is not None and j.estimated_duration < 0:
                raise ValueError(
                    f"Job {j.job_id}: estimated_duration must be >= 0, got {j.estimated_duration}"
                )
            j.start_time = None
            j.finish_time = None
            self.jobs[j.job_id] = j
            self.schedule_event(j.arrival_time, "ARRIVE", j.job_id)

        if hasattr(metrics, "on_run_start"):
            metrics.on_run_start(cluster)

        # Main loop
        cut_off = False
        while self._pq:
            ev = heapq.heappop(self._pq)

            if end_time is not None and ev.time > end_time:
                cut_off = True
                break

            self.time = ev.time

            if ev.kind == "ARRIVE":
                job = self.jobs[ev.job_id]
                scheduler.on_job_arrival(job, now=self.time)
                metrics.on_job_arrival(job, now=self.time)

            elif ev.kind == "FINISH":
                job = self.jobs[ev.job_id]
                cluster.release(job.gpus_required)
                job.finish_time = self.time
                scheduler.on_job_finish(job, now=self.time)
                metrics.on_job_finish(job, now=self.time)

            else:
                raise ValueError(f"Unknown event kind: {ev.kind}")

            # After each event, attempt to schedule as many jobs as possible
            self._try_dispatch(cluster, scheduler, metrics)

        if cut_off:
            # The run was observed up to end_time, not just to the last event
            self.time = end_time

        # Jobs that had arrived by the end of the run but never finished
        self.unfinished = [
            j for j in self.jobs.values()
            if j.finish_time is None and j.arrival_time <= self.time
        ]
        if not cut_off and self.unfinished:
            ids = ", ".join(j.job_id for j in self.unfinished[:5])
            more = "" if len(self.unfinished) <= 5 else f" (+{len(self.unfinished) - 5} more)"
            raise SimulationStallError(
                f"Simulation ended at t={self.time:g} with {len(self.unfinished)} "
                f"unfinished job(s): {ids}{more}. The scheduler stopped dispatching "
                f"jobs that could run."
            )

        metrics.finalize(now=self.time, cluster=cluster, unfinished=self.unfinished)
        return self.jobs

    def _try_dispatch(self, cluster, scheduler, metrics) -> None:
        """
        Keep starting jobs while the scheduler has runnable jobs and GPUs are available.
        """
        while True:
            job = scheduler.pick_next(now=self.time, available_gpus=cluster.available_gpus)
            if job is None:
                return

            if job.gpus_required > cluster.available_gpus:
                # Scheduler gave a non-runnable job; stop to avoid infinite loops.
                scheduler.on_job_blocked(job, now=self.time)
                return

            # Start the job
            cluster.allocate(job.gpus_required)
            job.start_time = self.time
            job.finish_time = None
            scheduler.on_job_start(job, now=self.time)   # NEW: notify scheduler
            metrics.on_job_start(job, now=self.time)

            # Schedule finish
            self.schedule_event(self.time + job.duration, "FINISH", job.job_id)
