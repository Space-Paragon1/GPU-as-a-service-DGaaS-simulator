from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(order=True)
class Event:
    time: float
    seq: int
    kind: str = field(compare=False)
    job_id: str = field(compare=False)
    # FINISH events carry the job's run generation; preempting a job bumps its
    # generation, so its pending FINISH event is recognised as stale and ignored.
    gen: int = field(default=0, compare=False)


@dataclass
class Job:
    job_id: str
    arrival_time: float
    duration: float
    gpus_required: int = 1
    tenant_id: str = "tenant_0"  # NEW: multi-tenant support

    # The share of one GPU the job needs, for jobs smaller than a GPU (with
    # gpus_required = 1). It runs on a MIG instance at least this large, or
    # takes a whole GPU. None = whole GPUs.
    gpu_fraction: Optional[float] = None

    # SLA fields
    deadline: Optional[float] = None      # absolute simulation time deadline
    max_wait: Optional[float] = None      # max allowed queue wait

    # Scheduling priority: higher integer = higher priority (used by PriorityScheduler)
    priority: int = 0

    # The runtime the user asked for. Schedulers that plan ahead (SJF, Backfill)
    # only see this, never the true duration. None = a perfect estimate.
    estimated_duration: Optional[float] = None

    # GPU types the job can run on (e.g. ("H100", "A100")). None = any type.
    # duration is measured on a reference GPU (speed 1.0); on a GPU type with
    # speed s the job runs for duration / s.
    allowed_gpu_types: Optional[Tuple[str, ...]] = None

    # Service terms, usually set from the tenant's service tier
    tier: Optional[str] = None
    preemptible: bool = True        # preemptive schedulers may evict it
    price_multiplier: float = 1.0   # applied to the GPU price when billing

    # Filled by simulator
    start_time: Optional[float] = None   # first time the job started running
    finish_time: Optional[float] = None
    preemptions: int = 0                 # times the job was evicted and requeued
    node_id: Optional[str] = None        # node of the latest (or current) run
    gpu_type: Optional[str] = None       # GPU type of that node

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


PREEMPTION_MODES = ("checkpoint", "kill")


class SimEngine:
    """
    Discrete-event simulation engine for scheduling jobs on a GPU cluster.

    Event types:
      - "ARRIVE": job enters queue
      - "FINISH": job completes and frees GPUs

    ``run()`` writes ``start_time``, ``finish_time`` and ``preemptions`` onto the
    Job objects it is given, and clears them first, so the same job list can be
    replayed through several schedulers. One engine can also be reused.

    Preemption
    ----------
    After dispatching, the engine asks the scheduler's ``plan_preemption()``
    for running jobs to evict (non-preemptive schedulers return none). Evicted
    jobs release their GPUs and are handed back via ``on_job_preempted()``.

    - ``preemption_mode="checkpoint"``: an evicted job keeps its progress.
    - ``preemption_mode="kill"``: it loses its progress and starts over.
    - ``restart_overhead``: time added each time an evicted job resumes
      (e.g. reloading a checkpoint). It occupies the job's GPUs and counts as
      wasted GPU-time, as does progress lost in kill mode.
    """

    def __init__(self, restart_overhead: float = 0.0, preemption_mode: str = "checkpoint"):
        if restart_overhead < 0:
            raise ValueError(f"restart_overhead must be >= 0, got {restart_overhead}")
        if preemption_mode not in PREEMPTION_MODES:
            raise ValueError(
                f"preemption_mode must be one of {PREEMPTION_MODES}, got {preemption_mode!r}"
            )
        self.restart_overhead = restart_overhead
        self.preemption_mode = preemption_mode

        self.time: float = 0.0
        self._seq: int = 0
        self._pq: List[Event] = []  # priority queue of events
        self.jobs: Dict[str, Job] = {}
        self.unfinished: List[Job] = []
        self._reset_run_state()

    def _reset_run_state(self) -> None:
        self._running: Dict[str, Job] = {}
        self._gen: Dict[str, int] = {}          # job_id -> current run generation
        self._remaining: Dict[str, float] = {}  # job_id -> work left (reference-GPU time)
        self._seg_start: Dict[str, float] = {}  # job_id -> start of current run segment
        self._seg_overhead: Dict[str, float] = {}  # job_id -> restart overhead in segment
        self._seg_speed: Dict[str, float] = {}  # job_id -> GPU speed in segment

    def schedule_event(self, time: float, kind: str, job_id: str, gen: int = 0) -> None:
        self._seq += 1
        heapq.heappush(
            self._pq, Event(time=time, seq=self._seq, kind=kind, job_id=job_id, gen=gen)
        )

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
        self._reset_run_state()

        # Validate + register jobs, then schedule arrivals
        for j in jobs:
            if j.job_id in self.jobs:
                raise ValueError(f"Duplicate job_id: {j.job_id}")
            if j.gpus_required < 1:
                raise ValueError(
                    f"Job {j.job_id}: gpus_required must be >= 1, got {j.gpus_required}"
                )
            if j.gpu_fraction is not None and not (
                0 < j.gpu_fraction < 1 and j.gpus_required == 1
            ):
                raise ValueError(
                    f"Job {j.job_id}: gpu_fraction must be in (0, 1) with gpus_required 1, "
                    f"got {j.gpu_fraction} with {j.gpus_required}"
                )
            if not cluster.could_ever_place(j):
                quota = cluster.quota_of(j.tenant_id)
                if quota is not None and j.gpus_required > quota:
                    raise ValueError(
                        f"Job {j.job_id} needs {j.gpus_required} GPUs but tenant "
                        f"{j.tenant_id}'s quota is {quota}; it could never run"
                    )
                types = (
                    f" of type {'/'.join(j.allowed_gpu_types)}" if j.allowed_gpu_types else ""
                )
                if j.gpu_fraction is not None:
                    raise ValueError(
                        f"Job {j.job_id} needs {j.gpu_fraction:g} of a GPU{types}, but no "
                        f"node has a GPU or MIG instance it can use; it could never run"
                    )
                raise ValueError(
                    f"Job {j.job_id} needs {j.gpus_required} GPUs{types} on one node, but "
                    f"no node in the cluster has that many; it could never run"
                )
            if j.duration < 0:
                raise ValueError(f"Job {j.job_id}: duration must be >= 0, got {j.duration}")
            if j.estimated_duration is not None and j.estimated_duration < 0:
                raise ValueError(
                    f"Job {j.job_id}: estimated_duration must be >= 0, got {j.estimated_duration}"
                )
            j.start_time = None
            j.finish_time = None
            j.preemptions = 0
            j.node_id = None
            j.gpu_type = None
            self.jobs[j.job_id] = j
            self._gen[j.job_id] = 0
            self._remaining[j.job_id] = j.duration
            self.schedule_event(j.arrival_time, "ARRIVE", j.job_id)

        if hasattr(scheduler, "bind_cluster"):
            scheduler.bind_cluster(cluster)
        if hasattr(metrics, "on_run_start"):
            metrics.on_run_start(cluster)

        # Main loop
        cut_off = False
        while self._pq:
            ev = heapq.heappop(self._pq)

            if ev.kind == "FINISH" and ev.gen != self._gen[ev.job_id]:
                continue  # the job was preempted after this event was scheduled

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
                cluster.release(job)
                del self._running[job.job_id]
                self._seg_start.pop(job.job_id)
                self._seg_speed.pop(job.job_id)
                overhead = self._seg_overhead.pop(job.job_id)
                job.finish_time = self.time
                scheduler.on_job_finish(job, now=self.time)
                metrics.on_job_finish(job, now=self.time)
                if overhead > 0:
                    metrics.on_wasted_gpu_time(job, overhead * cluster.held_gpus(job),
                                               now=self.time)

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
        Start every job the scheduler hands out, then let it preempt running jobs
        to make room for a waiting one, and repeat until neither happens.
        """
        rounds = 0
        while True:
            self._dispatch_runnable(cluster, scheduler, metrics)

            plan = getattr(scheduler, "plan_preemption", None)
            victims = plan(self.time, cluster.available_gpus, list(self._running.values())) \
                if plan is not None else []
            if not victims:
                return

            rounds += 1
            if rounds > len(self.jobs) + 1:
                raise RuntimeError("Scheduler keeps preempting jobs without making progress")
            for victim in victims:
                if victim.job_id not in self._running:
                    raise RuntimeError(
                        f"Scheduler asked to preempt {victim.job_id}, which is not running"
                    )
                self._preempt(victim, cluster, scheduler, metrics)

            if self._dispatch_runnable(cluster, scheduler, metrics) == 0:
                raise RuntimeError(
                    "Scheduler preempted jobs but then started none; preemption must "
                    "make room for a waiting job"
                )

    def _dispatch_runnable(self, cluster, scheduler, metrics) -> int:
        """
        Start jobs while the scheduler has runnable ones. Returns how many started.

        ``pick_next`` returns a Job (placed by the cluster's placement policy)
        or a ``(job, node_id)`` pair to place it on a specific node.
        """
        started = 0
        while True:
            choice = scheduler.pick_next(now=self.time, available_gpus=cluster.available_gpus)
            if choice is None:
                return started
            job, node_id = choice if isinstance(choice, tuple) else (choice, None)

            if not cluster.can_place(job, node_id):
                # Scheduler gave a non-runnable job; stop to avoid infinite loops.
                scheduler.on_job_blocked(job, now=self.time)
                return started

            self._start(job, node_id, cluster, scheduler, metrics)
            started += 1

    def _start(self, job: Job, node_id: Optional[str], cluster, scheduler, metrics) -> None:
        node = cluster.allocate(job, node_id)
        job.node_id = node.node_id
        job.gpu_type = node.gpu_type
        if job.start_time is None:
            job.start_time = self.time
        job.finish_time = None

        overhead = self.restart_overhead if job.preemptions > 0 else 0.0
        speed = cluster.speed(node.node_id)
        self._running[job.job_id] = job
        self._seg_start[job.job_id] = self.time
        self._seg_overhead[job.job_id] = overhead
        self._seg_speed[job.job_id] = speed

        scheduler.on_job_start(job, now=self.time)
        metrics.on_job_start(job, now=self.time)

        self.schedule_event(
            self.time + overhead + self._remaining[job.job_id] / speed, "FINISH", job.job_id,
            gen=self._gen[job.job_id],
        )

    def _preempt(self, job: Job, cluster, scheduler, metrics) -> None:
        elapsed = self.time - self._seg_start.pop(job.job_id)
        overhead = self._seg_overhead.pop(job.job_id)
        speed = self._seg_speed.pop(job.job_id)
        overhead_spent = min(elapsed, overhead)
        run_time = elapsed - overhead_spent  # time spent doing work

        if self.preemption_mode == "checkpoint":
            self._remaining[job.job_id] = max(0.0, self._remaining[job.job_id] - run_time * speed)
            wasted = overhead_spent
        else:  # kill: all progress is lost
            self._remaining[job.job_id] = job.duration
            wasted = overhead_spent + run_time

        cluster.release(job)
        del self._running[job.job_id]
        self._gen[job.job_id] += 1  # invalidates the pending FINISH event
        job.preemptions += 1

        metrics.on_job_preempt(job, now=self.time)
        if wasted > 0:
            metrics.on_wasted_gpu_time(job, wasted * cluster.held_gpus(job), now=self.time)
        scheduler.on_job_preempted(job, now=self.time)
