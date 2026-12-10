from __future__ import annotations

import heapq
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job

# (rank_key, seq, job): rank order, seq breaks ties by arrival
_Entry = Tuple[Any, int, Job]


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
    A starving job held back by its tenant's quota gets no GPUs held for it,
    since freeing GPUs wouldn't let it start.

    With ``preemptive=True``, when the next job to serve doesn't fit, running
    preemptible jobs (``Job.preemptible``) ranked strictly lower are evicted
    (lowest-ranked first) if that frees enough GPUs for it to start now. On a
    multi-node cluster the victims all come from one node the job can use,
    chosen to free the fewest GPUs. Evicted jobs rejoin the queue.

    Subclasses only define ``rank_key``.
    """

    def __init__(
        self,
        starvation_threshold: Optional[float] = None,
        preemptive: bool = False,
    ):
        if starvation_threshold is not None and starvation_threshold < 0:
            raise ValueError(f"starvation_threshold must be >= 0, got {starvation_threshold}")
        self.starvation_threshold = starvation_threshold
        self.preemptive = preemptive

        # Waiting jobs in rank order, one heap per placement class (see
        # placement_class): a class's jobs all fit or all don't, so pick_next
        # only looks at the head of each heap instead of the whole queue
        self._buckets: Dict[Any, List[_Entry]] = {}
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
        bucket = self._buckets.setdefault(self.placement_class(job), [])
        heapq.heappush(bucket, (self.rank_key(job), self._seq, job))
        self._live.add(self._seq)
        if self.starvation_threshold is not None:
            heapq.heappush(self._by_age, (now, self._seq, job))

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        starving = self._oldest_starving(now)
        if starving is not None and self.within_quota(starving[2]):
            _, seq, job = starving
            if not self.fits(job, available_gpus):
                return None  # hold the free GPUs for it
            heapq.heappop(self._by_age)
            self._live.discard(seq)
            return job

        # The best-ranked job that fits: the best head among classes that fit
        best: Optional[_Entry] = None
        best_bucket: Optional[List[_Entry]] = None
        for bucket in self._live_buckets():
            head = bucket[0]
            if best is not None and head[:2] >= best[:2]:
                continue
            if self.fits(head[2], available_gpus):
                best, best_bucket = head, bucket
        if best is None:
            return None
        heapq.heappop(best_bucket)
        self._live.discard(best[1])
        return best[2]

    def plan_preemption(
        self, now: float, available_gpus: int, running: Sequence[Job]
    ) -> List[Job]:
        if not self.preemptive:
            return []
        target = self._next_to_serve(now)
        if target is None or self.fits(target, available_gpus) or not self.within_quota(target):
            return []

        target_key = self.rank_key(target)
        candidates = [
            r for r in running if r.preemptible and self.rank_key(r) > target_key
        ]
        # Lowest-ranked first; among equals, the most recently started loses least work
        candidates.sort(
            key=lambda r: (self.rank_key(r), r.start_time if r.start_time is not None else 0.0),
            reverse=True,
        )

        if self.cluster is None:
            return self._victims_for(target, available_gpus, candidates)

        # Free GPUs on a single node the target can use, picking the node where
        # that evicts the fewest GPUs
        on_node: Dict[str, List[Job]] = {}
        for r in candidates:
            on_node.setdefault(self.cluster.node_of(r.job_id), []).append(r)
        best: List[Job] = []
        best_cost: Optional[int] = None
        for node in self.cluster.nodes:
            if not self.cluster.allows(target, node) or node.gpus < target.gpus_required:
                continue
            victims = self._victims_for(target, node.free, on_node.get(node.node_id, []))
            if not victims:
                continue
            cost = sum(v.gpus_required for v in victims)
            if best_cost is None or cost < best_cost:
                best, best_cost = victims, cost
        return best

    @staticmethod
    def _victims_for(target: Job, free: int, candidates: Sequence[Job]) -> List[Job]:
        """Take candidates in order until ``target`` fits; [] if it never does."""
        victims: List[Job] = []
        for r in candidates:
            if free >= target.gpus_required:
                break
            victims.append(r)
            free += r.gpus_required
        return victims if free >= target.gpus_required else []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _next_to_serve(self, now: float) -> Optional[Job]:
        """The job pick_next would serve first if enough GPUs were free."""
        starving = self._oldest_starving(now)
        if starving is not None:
            return starving[2]
        heads = [bucket[0] for bucket in self._live_buckets()]
        return min(heads, key=lambda e: e[:2])[2] if heads else None

    def _live_buckets(self) -> List[List[_Entry]]:
        """Non-empty class heaps, after dropping heads already dispatched as starving."""
        out = []
        for key in list(self._buckets):
            bucket = self._buckets[key]
            while bucket and bucket[0][1] not in self._live:
                heapq.heappop(bucket)
            if bucket:
                out.append(bucket)
            else:
                del self._buckets[key]
        return out

    def _oldest_starving(self, now: float) -> Optional[Tuple[float, int, Job]]:
        """The longest-queued job if it has waited at least starvation_threshold."""
        if self.starvation_threshold is None:
            return None
        while self._by_age and self._by_age[0][1] not in self._live:
            heapq.heappop(self._by_age)  # dispatched via the rank path
        if self._by_age and now - self._by_age[0][0] >= self.starvation_threshold:
            return self._by_age[0]
        return None
