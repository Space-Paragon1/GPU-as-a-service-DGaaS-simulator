from __future__ import annotations

import heapq
from abc import abstractmethod
from typing import Any, List, Optional, Set, Tuple

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job


class RankedScheduler(SchedulerBase):
    """
    Base for non-preemptive schedulers that serve waiting jobs in a fixed rank
    order (lowest ``rank_key`` first, arrival order breaking ties), skipping
    jobs that don't fit the GPUs free right now.

    Skipping keeps the cluster busy, but it lets narrow or highly ranked jobs
    jump ahead of a wide or low-ranked job indefinitely, so that job can starve.
    ``starvation_threshold`` bounds this: once a job has been queued that long,
    it is served before everything else, and if it doesn't fit yet, nothing
    else is dispatched until it does (its GPUs are held for it). Jobs past the
    threshold are served oldest first. ``None`` (the default) disables it.

    Subclasses only define ``rank_key``.
    """

    def __init__(self, starvation_threshold: Optional[float] = None):
        if starvation_threshold is not None and starvation_threshold < 0:
            raise ValueError(f"starvation_threshold must be >= 0, got {starvation_threshold}")
        self.starvation_threshold = starvation_threshold

        # (rank_key, seq, job): rank order, seq breaks ties by arrival
        self._heap: List[Tuple[Any, int, Job]] = []
        self._seq: int = 0
        # (enqueue_time, seq, job): queue order, only kept for the starvation check
        self._by_age: List[Tuple[float, int, Job]] = []
        # seqs of entries still waiting; entries removed via one heap are
        # dropped lazily from the other
        self._live: Set[int] = set()

    @abstractmethod
    def rank_key(self, job: Job) -> Any:
        """Sort key for ``job``; lower keys are served first."""

    # ------------------------------------------------------------------
    # SchedulerBase hooks
    # ------------------------------------------------------------------

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (self.rank_key(job), self._seq, job))
        self._live.add(self._seq)
        if self.starvation_threshold is not None:
            heapq.heappush(self._by_age, (now, self._seq, job))

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        starving = self._oldest_starving(now)
        if starving is not None:
            _, seq, job = starving
            if job.gpus_required > available_gpus:
                return None  # hold the free GPUs for it
            heapq.heappop(self._by_age)
            self._live.discard(seq)
            return job

        # Pop in rank order until a job fits; put the skipped ones back with
        # their original keys so ordering is preserved.
        skipped: List[Tuple[Any, int, Job]] = []
        chosen: Optional[Job] = None
        while self._heap:
            entry = heapq.heappop(self._heap)
            _, seq, job = entry
            if seq not in self._live:
                continue  # already dispatched via the starvation path
            if job.gpus_required <= available_gpus:
                self._live.discard(seq)
                chosen = job
                break
            skipped.append(entry)

        for entry in skipped:
            heapq.heappush(self._heap, entry)

        return chosen

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _oldest_starving(self, now: float) -> Optional[Tuple[float, int, Job]]:
        """The longest-queued job if it has waited at least starvation_threshold."""
        if self.starvation_threshold is None:
            return None
        while self._by_age and self._by_age[0][1] not in self._live:
            heapq.heappop(self._by_age)  # dispatched via the rank path
        if self._by_age and now - self._by_age[0][0] >= self.starvation_threshold:
            return self._by_age[0]
        return None
