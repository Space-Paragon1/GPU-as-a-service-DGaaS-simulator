from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional, Tuple

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job


class TenantFairScheduler(SchedulerBase):
    """
    Weighted fair-share scheduler.

    At each decision the scheduler serves the runnable job whose tenant has the
    lowest *usage* relative to its share weight; ties, and jobs within a
    tenant, go in arrival order.

    By default usage is the number of GPUs a tenant has running right now.
    With ``half_life > 0`` it is instead the GPU-time the tenant has consumed,
    with older usage decaying exponentially (halving every ``half_life`` time
    units), as in SLURM's fair-share, so recent heavy users wait behind
    tenants that have used less.

    The default is instantaneous because, on the synthetic workloads here,
    it gives the lowest fair-share gap and slowdown; decayed usage targets
    fairness over long histories (SLURM's default half-life is 7 days).

    Parameters
    ----------
    half_life:
        ``0`` (default) = only GPUs running right now count. ``> 0`` = decay
        half-life in simulator time units. ``None`` = no decay: all past usage
        counts forever.
    weights:
        tenant_id -> share weight (default 1.0 for every tenant). A tenant with
        weight 2 is entitled to twice the GPUs of a tenant with weight 1.
    """

    def __init__(
        self,
        half_life: Optional[float] = 0.0,
        weights: Optional[Dict[str, float]] = None,
    ):
        if half_life is not None and half_life < 0:
            raise ValueError(f"half_life must be >= 0 or None, got {half_life}")
        weights = dict(weights or {})
        bad = {t: w for t, w in weights.items() if w <= 0}
        if bad:
            raise ValueError(f"weights must be > 0, got {bad}")

        self.half_life = half_life
        self.weights = weights
        # (tenant, placement class) -> waiting jobs in arrival order, as (seq, job).
        # Within one queue the jobs share a tenant (so a fair-share rank) and
        # all fit or all don't, so pick_next only looks at each queue's head.
        self._waiting: Dict[Tuple[str, Any], Deque[Tuple[int, Job]]] = {}
        self._seq: int = 0
        self._n_waiting: int = 0
        self._running_gpu: Dict[str, float] = defaultdict(float)  # tenant_id -> GPUs in use
        self._usage: Dict[str, float] = defaultdict(float)  # tenant_id -> decayed GPU-time
        self._last_update: float = 0.0

    @property
    def n_waiting(self) -> int:
        """Jobs waiting to be scheduled."""
        return self._n_waiting

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._seq += 1
        key = (job.tenant_id, self.placement_class(job))
        self._waiting.setdefault(key, deque()).append((self._seq, job))
        self._n_waiting += 1

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        if not self._waiting:
            return None
        self._advance(now)

        # The fitting job with the lowest (tenant usage, arrival order)
        best: Optional[Tuple[float, int]] = None
        best_key = None
        for key, queue in self._waiting.items():
            seq, job = queue[0]
            rank = (self.normalized_usage(job.tenant_id), seq)
            if best is not None and rank >= best:
                continue
            if self.fits(job, available_gpus):
                best, best_key = rank, key

        if best_key is None:
            return None
        queue = self._waiting[best_key]
        _, chosen = queue.popleft()
        if not queue:
            del self._waiting[best_key]
        self._n_waiting -= 1
        return chosen

    def on_job_start(self, job: Job, now: float) -> None:
        self._advance(now)
        self._running_gpu[job.tenant_id] += self.held_gpus(job)

    def on_job_finish(self, job: Job, now: float) -> None:
        self._advance(now)
        self._running_gpu[job.tenant_id] -= self.held_gpus(job)
        if self._running_gpu[job.tenant_id] <= 1e-9:  # allow for rounding of MIG shares
            del self._running_gpu[job.tenant_id]

    # ------------------------------------------------------------------
    # Usage accounting
    # ------------------------------------------------------------------

    def normalized_usage(self, tenant_id: str) -> float:
        """Tenant usage divided by its share weight; lower = served sooner."""
        if self.half_life == 0:
            usage = float(self._running_gpu.get(tenant_id, 0))
        else:
            usage = self._usage.get(tenant_id, 0.0)
        return usage / self.weights.get(tenant_id, 1.0)

    def _advance(self, now: float) -> None:
        """Bring every tenant's decayed usage forward to ``now``."""
        dt = now - self._last_update
        if dt <= 0 or self.half_life == 0:
            self._last_update = max(self._last_update, now)
            return

        tenants = set(self._usage) | set(self._running_gpu)
        if self.half_life is None:
            for t in tenants:
                self._usage[t] += self._running_gpu.get(t, 0) * dt
        else:
            # Usage decays by d over dt; g running GPUs add the integral of
            # g * 2^(-(dt - s) / H) ds over [0, dt] = g * H / ln2 * (1 - d).
            d = 2.0 ** (-dt / self.half_life)
            accrual = self.half_life / math.log(2) * (1.0 - d)
            for t in tenants:
                self._usage[t] = self._usage[t] * d + self._running_gpu.get(t, 0) * accrual

        self._last_update = now
