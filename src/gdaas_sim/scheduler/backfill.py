from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job


class EASYBackfillScheduler(SchedulerBase):
    """
    EASY (Extensible Argonne Scheduling sYstem) Backfill Scheduler.

    This is the algorithm used by SLURM, the dominant scheduler in HPC clusters
    (runs >60% of the Top500 supercomputers).

    Core idea
    ---------
    Standard FIFO starves the cluster when the head-of-queue job is too large
    to run with currently available GPUs.  EASY Backfill fixes this by:

    1. Giving the head-of-queue job (the "pivot") a **reservation**: computing
       the earliest future time at which enough GPUs will be free for it.
    2. Allowing smaller jobs to **backfill** around the pivot — i.e., run now —
       provided they will finish *before* the pivot's reservation time.  This
       guarantees the pivot starts no later than its reserved time.

    Algorithm (per pick_next call)
    --------------------------------
    a) If the pivot fits current available GPUs → dispatch it immediately.
    b) Otherwise compute the pivot's reservation by walking running jobs in
       order of their *estimated* end time, accumulating the GPUs they free:
         shadow_time = when enough GPUs will be free for the pivot
         extra_gpus  = GPUs free at shadow_time beyond what the pivot needs
    c) Scan queue[1:] in arrival order for the first job that fits the GPUs
       available now and either
         - is estimated to finish by shadow_time, or
         - needs no more than extra_gpus (it may run past shadow_time, since
           the pivot won't need those GPUs).
    d) If no candidate qualifies → return None (stall).

    Only runtime *estimates* (``Job.runtime_estimate``) are used for planning,
    as a real scheduler only knows the time users requested. With exact
    estimates the pivot is never delayed past its reservation; with
    overestimates jobs end early and the reservation is recomputed.

    Complexity
    ----------
    pick_next: O(r log r) to sort the r running jobs + O(n) queue scan.
    on_job_start / on_job_finish: O(1).
    """

    def __init__(self):
        self._queue: Deque[Job] = deque()
        # job_id -> (estimated_finish_time, gpus_required) for running jobs
        self._running: Dict[str, Tuple[float, int]] = {}

    # ------------------------------------------------------------------
    # SchedulerBase hooks
    # ------------------------------------------------------------------

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._queue.append(job)

    def on_job_start(self, job: Job, now: float) -> None:
        """Record a newly started job so we can plan future GPU availability."""
        self._running[job.job_id] = (now + job.runtime_estimate, job.gpus_required)

    def on_job_finish(self, job: Job, now: float) -> None:
        """Remove a completed job from the running set."""
        self._running.pop(job.job_id, None)

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        if not self._queue:
            return None

        pivot = self._queue[0]

        # Case A: pivot fits right now → dispatch it
        if pivot.gpus_required <= available_gpus:
            self._queue.popleft()
            return pivot

        # Case B: pivot cannot run → reserve GPUs for it and backfill around it
        shadow_time, extra_gpus = self._compute_reservation(
            now=now,
            available_gpus=available_gpus,
            pivot_gpus=pivot.gpus_required,
        )

        for i in range(1, len(self._queue)):
            candidate = self._queue[i]
            if candidate.gpus_required > available_gpus:
                continue
            finishes_before_shadow = now + candidate.runtime_estimate <= shadow_time
            uses_only_extra_gpus = candidate.gpus_required <= extra_gpus
            if finishes_before_shadow or uses_only_extra_gpus:
                del self._queue[i]  # O(n) deque deletion — acceptable at this scale
                return candidate

        return None  # nothing can run without delaying the pivot

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_reservation(
        self, now: float, available_gpus: int, pivot_gpus: int
    ) -> Tuple[float, int]:
        """
        Return ``(shadow_time, extra_gpus)`` for a pivot needing ``pivot_gpus``.

        Walk running jobs in estimated-finish order, accumulating the GPUs they
        release, until at least ``pivot_gpus`` are free. Jobs ending at that same
        moment also count towards the GPUs free at shadow_time.
        """
        free = available_gpus
        ends = sorted(self._running.values())
        for i, (finish_time, gpus) in enumerate(ends):
            free += gpus
            if free >= pivot_gpus:
                for later_finish, later_gpus in ends[i + 1:]:
                    if later_finish > finish_time:
                        break
                    free += later_gpus
                # A job running past its estimate is treated as ending now
                return max(finish_time, now), free - pivot_gpus
        # Not enough GPUs even after every running job ends. The engine rejects
        # jobs larger than the cluster, so this only happens if the scheduler
        # is used on its own.
        return float("inf"), 0
