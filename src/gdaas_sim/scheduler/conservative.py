from __future__ import annotations

from bisect import bisect_left
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple, Union

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job

INF = float("inf")


class _Profile:
    """
    Free GPUs on one node from now on, as a step function: ``free[i]`` GPUs are
    free from ``times[i]`` until ``times[i + 1]`` (the last step lasts forever).
    """

    __slots__ = ("times", "free")

    def __init__(self, now: float, free_now: int, releases: List[Tuple[float, int]]):
        times, free = [now], [free_now]
        for t, gpus in sorted(releases):
            t = max(t, now)  # a job past its estimate is treated as ending now
            if t == times[-1]:
                free[-1] += gpus
            else:
                times.append(t)
                free.append(free[-1] + gpus)
        self.times, self.free = times, free

    def fits_now(self, gpus: int, duration: float) -> bool:
        """Whether ``gpus`` are free from now for ``duration``."""
        end = self.times[0] + duration
        k = 0
        while k < len(self.times) and self.times[k] < end:
            if self.free[k] < gpus:
                return False
            k += 1
        return True

    def earliest(self, gpus: int, duration: float, latest: float = INF) -> float:
        """
        The earliest time ``gpus`` are free for ``duration``; inf if never, or
        if not by ``latest``.
        """
        times, free, n = self.times, self.free, len(self.times)
        i = 0
        while i < n and times[i] <= latest:
            if free[i] < gpus:
                i += 1
                continue
            end = times[i] + duration
            k = i + 1
            while k < n and times[k] < end and free[k] >= gpus:
                k += 1
            if k == n or times[k] >= end:
                return times[i]
            i = k + 1  # step k is too full, so no start before it ends
        return INF

    def reserve(self, start: float, end: float, gpus: int) -> None:
        """Take ``gpus`` from ``start`` until ``end``."""
        i, j = self._split(start), self._split(end)
        for k in range(i, j):
            self.free[k] -= gpus

    def _split(self, t: float) -> int:
        """The index of the step starting at ``t``, adding a breakpoint there if needed."""
        idx = bisect_left(self.times, t)
        if idx < len(self.times) and self.times[idx] == t:
            return idx
        self.times.insert(idx, t)
        self.free.insert(idx, self.free[idx - 1])
        return idx


class ConservativeBackfillScheduler(SchedulerBase):
    """
    Conservative Backfill: every waiting job gets a reservation.

    EASY Backfill reserves GPUs only for the job at the head of the queue, so a
    backfilled job may delay any other waiting job. Conservative Backfill
    (Mu'alem & Feitelson, 2001) gives every waiting job, in arrival order, the
    earliest slot that doesn't overlap anyone else's, and keeps it until the
    job starts. A job starts now only if its slot starts now, so no job is
    ever delayed by one that arrived after it: with estimates that don't
    undershoot, each job starts no later than its first reservation. The
    price is less backfilling, since every reservation constrains the jobs
    behind it.

    Algorithm (at each scheduling decision)
    ---------------------------------------
    1. For every node, build a profile of free GPUs over time from the running
       jobs' *estimated* end times, minus every reservation.
    2. Walk the queue in arrival order. Each job gives up its own slot and
       takes the earliest one that fits around all the others, which is never
       later than the one it had. If that is now, it starts on the first node,
       in the cluster's placement order, where its whole estimated runtime
       fits. Otherwise it reserves the slot (ties go to the first node).
       Slots can only move earlier when capacity was freed since the last
       pass (a job ended before its estimate, or a slot moved or was
       dropped). Until then a pass looks only at jobs whose slot has come and
       jobs without one; it gives the same plan as a full pass.
    3. Once nothing else can start now, the rest of the queue keeps its slots
       until the next decision.

    ``depth`` limits reservations to the first ``depth`` waiting jobs that
    can't start now, like SLURM's ``bf_max_job_test``. Jobs after them still
    start now if they fit without delaying any reservation, but get no
    reservation of their own, and the reservations are re-planned at each
    decision, as EASY Backfill does for its one. ``depth=1`` is EASY
    Backfill. The no-delay guarantee needs the default, None, which reserves
    for every job and keeps each slot until the job starts.

    Jobs held back by their tenant's quota are passed over: they get no
    reservation and don't block anything. When a start puts a tenant's
    reserved job over its quota, that slot is dropped and the plan made again.
    So the guarantee above covers only tenants without a quota: a job with a
    quota can lose its slot and start later. Only runtime *estimates*
    (``Job.runtime_estimate``) are used for planning.

    Complexity
    ----------
    A plan walks the queue until no GPU is left to start a job on, at
    O(steps in the profile) per job and node, and is skipped when no GPU is
    free. It is made once per event and reused for every job the engine
    starts at that time. Every job that ends before its estimate makes the
    next pass a full one, so with overestimated runtimes and long queues
    this scheduler is far slower than EASY Backfill (about 50 s against 1 s
    for 20,000 bursty jobs on 64 GPUs with ``estimate_factor=3``). A
    ``depth`` limit bounds the work (about 8 s there with ``depth=50``).
    """

    def __init__(self, depth: Optional[int] = None):
        if depth is not None and (not isinstance(depth, int) or depth < 1):
            raise ValueError(f"depth must be None or an integer >= 1, got {depth!r}")
        self.depth = depth
        self._queue: Dict[str, Job] = {}  # job_id -> job, in arrival order
        # job_id -> (estimated finish time, GPUs, node id) for running jobs
        self._running: Dict[str, Tuple[float, int, Optional[str]]] = {}
        self._plan: Deque[Tuple[Job, Optional[str]]] = deque()
        self._plan_time: Optional[float] = None  # None = no valid plan
        self._replan = False  # plan again once this plan's starts are done
        # Whether capacity was freed (an early finish, a dropped or moved slot)
        # since the last full pass, so slots may be able to move earlier
        self._freed = False
        # job_id -> (start, end, node id, GPUs) of each waiting job's slot
        self._reserved: Dict[str, Tuple[float, float, Optional[str], int]] = {}
        # First reservation each job got; with estimates that don't undershoot,
        # it never starts later than this
        self.first_reservation: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # SchedulerBase hooks
    # ------------------------------------------------------------------

    def bind_cluster(self, cluster) -> None:
        super().bind_cluster(cluster)
        self._plan_time = None

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._queue[job.job_id] = job
        self._plan_time = None

    def on_job_start(self, job: Job, now: float) -> None:
        node_id = job.node_id if self.cluster is not None else None
        self._running[job.job_id] = (
            now + job.runtime_estimate / self._speed(node_id), job.gpus_required, node_id,
        )

    def on_job_finish(self, job: Job, now: float) -> None:
        entry = self._running.pop(job.job_id, None)
        if entry is not None and now < entry[0] - 1e-9:
            self._freed = True  # ended before its estimate
        self._plan_time = None

    def on_job_blocked(self, job: Job, now: float) -> None:
        self._plan_time = None
        self._freed = True

    def pick_next(self, now: float, available_gpus: int) -> Union[Job, Tuple[Job, str], None]:
        if self._plan_time == now and not self._plan and self._replan:
            self._plan_time = None
        if self._plan_time != now:
            if not self._queue or available_gpus <= 0:
                return None
            self._plan = self._make_plan(now, available_gpus)
            self._plan_time = now
        if not self._plan:
            return None  # the plan had nothing else to start now
        job, node_id = self._plan.popleft()
        del self._queue[job.job_id]
        return job if node_id is None else (job, node_id)

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def _speed(self, node_id: Optional[str]) -> float:
        return 1.0 if node_id is None else self.cluster.speed(node_id)

    def _profiles(self, now: float, available_gpus: int) -> Dict[Optional[str], _Profile]:
        """Free GPUs over time on each node: running jobs end, reserved slots taken out."""
        releases: Dict[Optional[str], List[Tuple[float, int]]] = {}
        for finish, gpus, node_id in self._running.values():
            releases.setdefault(node_id, []).append((finish, gpus))
        for start, end, node_id, gpus in self._reserved.values():
            if end > now:
                changes = releases.setdefault(node_id, [])
                changes.append((start, -gpus))
                changes.append((end, gpus))
        if self.cluster is None:
            return {None: _Profile(now, available_gpus, releases.get(None, []))}
        return {n.node_id: _Profile(now, n.free, releases.get(n.node_id, []))
                for n in self.cluster.nodes}

    def _make_plan(self, now: float, available_gpus: int) -> Deque[Tuple[Job, Optional[str]]]:
        """Every job that starts now, with its node, in the order to start them."""
        keep = self.depth is None  # slots persist only when every job gets one
        if keep:
            self._drop_over_quota()
        else:
            self._reserved.clear()  # re-planned from scratch, like EASY's pivot
        profiles = self._profiles(now, available_gpus)
        # Compress (look again for every job's slot) only if capacity was freed.
        # Otherwise every slot is already as early as it can be, and only jobs
        # whose slot has come, or that have none, need looking at.
        full = not keep or self._freed
        if full:
            self._freed = False  # this pass compresses every slot it reaches
        complete = True
        # GPUs actually free now, less those given to jobs planned to start now.
        # (A profile can show more: it treats jobs past their estimate as done.)
        taken: Dict[Optional[str], int] = {}
        free_now = available_gpus
        tenant_taken: Dict[str, int] = {}
        starts: Deque[Tuple[Job, Optional[str]]] = deque()
        reservations = 0
        self._replan = False

        for job in self._queue.values():
            if not full and self._freed:
                # Capacity just came free, which slots skipped above may use:
                # start what is planned, then make a full pass at once
                self._replan = True
                break
            if free_now <= 0:
                complete = False
                break  # nothing else can start now; the rest keep their slots
            old = self._reserved.get(job.job_id)
            if not full and old is not None and old[0] > now:
                continue  # its slot can't move, and hasn't come yet
            gpus = job.gpus_required
            if old is not None:  # give up its slot to look again
                del self._reserved[job.job_id]
                if old[1] > now:
                    profiles[old[2]].reserve(max(old[0], now), old[1], -old[3])
            if not self._within_quota(job, tenant_taken.get(job.tenant_id, 0)):
                if old is not None:
                    self._freed = True  # its slot is free for others
                continue  # held back by its quota: no slot
            if gpus <= free_now:
                node_id = self._start_node(job, profiles, taken)
                if node_id is not _NONE:
                    end = now + job.runtime_estimate / self._speed(node_id)
                    profiles[node_id].reserve(now, end, gpus)
                    taken[node_id] = taken.get(node_id, 0) + gpus
                    tenant_taken[job.tenant_id] = tenant_taken.get(job.tenant_id, 0) + gpus
                    free_now -= gpus
                    starts.append((job, node_id))
                    if old is not None and (old[0] != now or old[2] != node_id):
                        self._freed = True  # moved, so its old slot is free for others
                    if self._quota_hit(job.tenant_id, tenant_taken):
                        # A reserved job of this tenant is now over its quota, so its
                        # slot goes. Plan again once these jobs have started.
                        self._replan = True
                        complete = False
                        break
                    continue
            if self.depth is not None and reservations >= self.depth:
                continue
            # Its old slot is still free (just given back), unless it was due
            # already: then the part before now is gone
            self._reserve(job, profiles, old[0] if old is not None and old[0] >= now else INF)
            reservations += 1
            new = self._reserved.get(job.job_id)
            if old is not None and (new is None or new[0] != old[0] or new[2] != old[2]):
                # It moved, so its old slot is free for others, including jobs this
                # pass has already looked at: compress again next time
                self._freed = True
        if not full and self._freed:
            self._replan = True
        if full and not complete:
            self._freed = True  # the rest of the queue still needs compressing
        return starts

    def _drop_over_quota(self) -> None:
        """Drop the slots of waiting jobs that their tenant's quota now holds back."""
        if self.cluster is None or not self.cluster.quotas:
            return
        for job_id in list(self._reserved):
            if not self._within_quota(self._queue[job_id], 0):
                del self._reserved[job_id]
                self._freed = True

    def _quota_hit(self, tenant: str, tenant_taken: Dict[str, int]) -> bool:
        """Whether a reserved job of ``tenant`` is over its quota after the planned starts."""
        if self.cluster is None or self.cluster.quota_of(tenant) is None:
            return False
        return any(
            not self._within_quota(self._queue[job_id], tenant_taken.get(tenant, 0))
            for job_id in self._reserved if self._queue[job_id].tenant_id == tenant
        )

    def _within_quota(self, job: Job, planned: int) -> bool:
        if self.cluster is None:
            return True
        quota = self.cluster.quota_of(job.tenant_id)
        return quota is None or (
            self.cluster.tenant_gpus(job.tenant_id) + planned + job.gpus_required <= quota
        )

    def _start_node(self, job: Job, profiles: Dict[Optional[str], _Profile],
                    taken: Dict[Optional[str], int]):
        """The node ``job`` can start on now without delaying any reservation, or _NONE."""
        if self.cluster is None:
            nodes: List[Optional[str]] = [None]
        else:
            released = {n: -g for n, g in taken.items()}
            nodes = [n.node_id for n in self.cluster.candidate_nodes(job, released=released)]
        # Without a cluster the caller has checked the pool's free GPUs already
        for node_id in nodes:
            duration = job.runtime_estimate / self._speed(node_id)
            if profiles[node_id].fits_now(job.gpus_required, duration):
                return node_id
        return _NONE

    def _reserve(self, job: Job, profiles: Dict[Optional[str], _Profile],
                 latest: float = INF) -> None:
        """
        Reserve the earliest slot for ``job`` on any node it can use; ties go to
        the first node. ``latest`` is a time it is known to fit by, which ends
        each node's search early.
        """
        best: Tuple[float, Optional[str], float] = (INF, None, 0.0)
        if self.cluster is None:
            options = [(None, job.runtime_estimate)]
        else:
            options = [(n.node_id, job.runtime_estimate / self._speed(n.node_id))
                       for n in self.cluster.nodes
                       if self.cluster.allows(job, n) and n.gpus >= job.gpus_required]
        for node_id, duration in options:
            start = profiles[node_id].earliest(job.gpus_required, duration,
                                               min(latest, best[0]))
            if start < best[0]:
                best = (start, node_id, duration)
        start, node_id, duration = best
        if start == INF:
            return  # can never fit; the engine rejects such jobs up front
        profiles[node_id].reserve(start, start + duration, job.gpus_required)
        self._reserved[job.job_id] = (start, start + duration, node_id, job.gpus_required)
        self.first_reservation.setdefault(job.job_id, start)


_NONE = object()  # sentinel: no node can take the job now
