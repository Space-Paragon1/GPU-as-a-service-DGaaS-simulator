from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job

_NO_NODE = object()  # sentinel: no node can take the job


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

    On a multi-node cluster the reservation is on the single node where the
    pivot can start soonest. A backfilled job may use any other node freely;
    on the reserved node the two rules above apply. Jobs held back by their
    tenant's quota are passed over as pivots (they aren't waiting for GPUs).

    Only runtime *estimates* (``Job.runtime_estimate``) are used for planning,
    as a real scheduler only knows the time users requested. With exact
    estimates the pivot is never delayed past its reservation; with
    overestimates jobs end early and the reservation is recomputed.

    Complexity
    ----------
    pick_next: O(r log r) to sort the r running jobs + O(n) queue scan, with
    the nodes a job could use looked up once per placement class, not per job.
    on_job_start / on_job_finish: O(1).
    """

    def __init__(self):
        self._queue: Deque[Job] = deque()
        # job_id -> (estimated_finish_time, gpus_required, node_id) for running jobs
        self._running: Dict[str, Tuple[float, int, Optional[str]]] = {}

    # ------------------------------------------------------------------
    # SchedulerBase hooks
    # ------------------------------------------------------------------

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._queue.append(job)

    def on_job_start(self, job: Job, now: float) -> None:
        """Record a newly started job so we can plan future GPU availability."""
        node_id = job.node_id if self.cluster is not None else None
        self._running[job.job_id] = (
            now + job.runtime_estimate / self._speed(node_id), job.gpus_required, node_id,
        )

    def on_job_finish(self, job: Job, now: float) -> None:
        """Remove a completed job from the running set."""
        self._running.pop(job.job_id, None)

    def pick_next(self, now: float, available_gpus: int) -> Union[Job, Tuple[Job, str], None]:
        if not self._queue:
            return None

        # The pivot is the oldest job that is only waiting for GPUs. A job held
        # back by its tenant's quota can't use a reservation, so it is passed over.
        pivot_idx = next(
            (i for i, j in enumerate(self._queue) if self.within_quota(j)), None
        )
        if pivot_idx is None:
            return None
        pivot = self._queue[pivot_idx]

        # Case A: pivot fits right now → dispatch it
        if self.fits(pivot, available_gpus):
            del self._queue[pivot_idx]
            return pivot

        if available_gpus <= 0:
            return None  # nothing can start, so skip planning

        # Case B: pivot cannot run → reserve GPUs for it and backfill around it
        res_node, shadow_time, extra_gpus = self._reserve(now, available_gpus, pivot)

        nodes_for: Dict[Any, List[Optional[str]]] = {}  # placement class -> usable nodes
        for i in range(pivot_idx + 1, len(self._queue)):
            candidate = self._queue[i]
            node_id = self._backfill_node(
                now, available_gpus, candidate, res_node, shadow_time, extra_gpus, nodes_for
            )
            if node_id is not _NO_NODE:
                del self._queue[i]  # O(n) deque deletion — acceptable at this scale
                return candidate if node_id is None else (candidate, node_id)

        return None  # nothing can run without delaying the pivot

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _speed(self, node_id: Optional[str]) -> float:
        return 1.0 if node_id is None else self.cluster.speed(node_id)

    def _backfill_node(
        self,
        now: float,
        available_gpus: int,
        job: Job,
        res_node: Optional[str],
        shadow_time: float,
        extra_gpus: int,
        nodes_for: Optional[Dict[Any, List[Optional[str]]]] = None,
    ):
        """
        The node ``job`` can backfill onto without delaying the pivot, or
        ``_NO_NODE``. Without a bound cluster the single pool is node ``None``.
        ``nodes_for`` caches the nodes each placement class can use right now.
        """
        key = self.placement_class(job)
        nodes = None if nodes_for is None else nodes_for.get(key)
        if nodes is None:
            if self.cluster is None:
                nodes = [None] if job.gpus_required <= available_gpus else []
            else:
                nodes = [n.node_id for n in self.cluster.candidate_nodes(job)]
            if nodes_for is not None:
                nodes_for[key] = nodes
        for node_id in nodes:
            if node_id != res_node:
                return node_id  # the pivot isn't waiting for this node
            if now + job.runtime_estimate / self._speed(node_id) <= shadow_time:
                return node_id  # done before the pivot needs the GPUs
            if job.gpus_required <= extra_gpus:
                return node_id  # only uses GPUs the pivot won't need
        return _NO_NODE

    def _reserve(
        self, now: float, available_gpus: int, pivot: Job
    ) -> Tuple[Optional[str], float, int]:
        """
        Return ``(node_id, shadow_time, extra_gpus)``: the node where the pivot
        can start soonest, when, and the GPUs left over there once it starts.
        """
        if self.cluster is None:
            shadow, extra = self._compute_reservation(now, available_gpus, pivot.gpus_required)
            return None, shadow, extra
        ends_on: Dict[Optional[str], List[Tuple[float, int]]] = {}
        for f, g, n in self._running.values():
            ends_on.setdefault(n, []).append((f, g))
        best: Tuple[Optional[str], float, int] = (None, float("inf"), 0)
        for node in self.cluster.nodes:
            if not self.cluster.allows(pivot, node) or node.gpus < pivot.gpus_required:
                continue
            shadow, extra = self._compute_reservation(
                now, node.free, pivot.gpus_required, node_id=node.node_id,
                ends=ends_on.get(node.node_id, []),
            )
            if shadow < best[1]:
                best = (node.node_id, shadow, extra)
        return best

    def _compute_reservation(
        self, now: float, available_gpus: int, pivot_gpus: int, node_id: Optional[str] = None,
        ends: Optional[List[Tuple[float, int]]] = None,
    ) -> Tuple[float, int]:
        """
        Return ``(shadow_time, extra_gpus)`` for a pivot needing ``pivot_gpus``
        on ``node_id`` (the whole pool when None), which has ``available_gpus``
        free now. ``ends`` lists (estimated finish, GPUs) of the jobs running
        there, if the caller already has it.

        Walk the jobs running there in estimated-finish order, accumulating the
        GPUs they release, until at least ``pivot_gpus`` are free. Jobs ending
        at that same moment also count towards the GPUs free at shadow_time.
        """
        free = available_gpus
        if ends is None:
            ends = [(f, g) for f, g, n in self._running.values() if n == node_id]
        ends = sorted(ends)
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
        # jobs that could never be placed, so this only happens if the
        # scheduler is used on its own.
        return float("inf"), 0
