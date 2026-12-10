from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence


def jain_index(values: Iterable[float]) -> Optional[float]:
    """
    Jain's fairness index ``(sum x)^2 / (n * sum x^2)``.

    1.0 means every value is equal; 1/n means one value takes everything.
    Returns None for an empty input.
    """
    vals = list(values)
    if not vals:
        return None
    s = sum(vals)
    sq = sum(v * v for v in vals)
    if sq == 0:
        return 1.0
    return (s * s) / (len(vals) * sq)


def max_min_entitlements(
    demand: Dict[str, float],
    capacity: float,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Weighted max-min fair split of ``capacity`` (water-filling).

    Every tenant with demand gets a weight-proportional slice; tenants that need
    less than their slice keep only what they need, and the remainder is shared
    out again among the rest. The result never exceeds a tenant's demand.
    """
    weights = weights or {}
    ent = {t: 0.0 for t, d in demand.items() if d > 0}
    active = set(ent)
    remaining = float(capacity)
    while active and remaining > 1e-12:
        wsum = sum(weights.get(t, 1.0) for t in active)
        slice_ = {t: remaining * weights.get(t, 1.0) / wsum for t in active}
        satisfied = {t for t in active if demand[t] - ent[t] <= slice_[t]}
        if not satisfied:
            for t in active:
                ent[t] += slice_[t]
            break
        for t in satisfied:
            remaining -= demand[t] - ent[t]
            ent[t] = demand[t]
        active -= satisfied
    return ent


@dataclass
class MetricsCollector:
    arrivals: int = 0
    starts: int = 0        # dispatches, including restarts after preemption
    finishes: int = 0
    preemptions: int = 0
    wasted_gpu_time: float = 0.0  # restart overhead + progress lost to preemption
    sla_wait_violations: int = 0
    sla_deadline_violations: int = 0

    # Warm-up cutoff: measurement starts at this time. Jobs that arrive earlier
    # are left out of every job statistic (waits, slowdowns, SLAs, fairness,
    # tiers), and utilization and the fair-share gap cover [warmup, end] only.
    # Preemptions and wasted GPU-time count from the cutoff. Run counts
    # (arrivals, finishes, unfinished) and cost totals cover the whole run.
    warmup: float = 0.0
    warmup_arrivals: int = 0  # jobs that arrived before the cutoff

    # Bounded slowdown uses max(runtime, slowdown_tau) as the denominator so that
    # very short jobs don't produce huge, meaningless slowdowns. In simulator
    # time units; the default workload has a mean job duration of 10.
    slowdown_tau: float = 1.0

    # time accounting for utilization. GPU counts here and below are physical
    # GPUs: a job on a MIG instance holds part of one (see held_gpus).
    last_time: float = 0.0
    busy_gpu_time: float = 0.0   # integral of (busy GPUs) over time
    _current_busy_gpus: float = 0.0  # self-tracked; updated on start/finish

    # job-level stats (finished jobs only)
    wait_times: List[float] = field(default_factory=list)
    turnaround_times: List[float] = field(default_factory=list)
    slowdowns: List[float] = field(default_factory=list)

    # Jobs that had arrived but not finished when a run was cut short by end_time.
    # For a job still queued, its entry in unfinished_waits is the wait so far
    # (a lower bound); for a job that was running, it is its actual wait.
    jobs_unfinished: int = 0
    unfinished_waits: List[float] = field(default_factory=list)

    # per-tenant stats (for fairness)
    tenant_gpu_time: Dict[str, float] = field(default_factory=dict)
    tenant_wait_times: Dict[str, List[float]] = field(default_factory=dict)
    tenant_slowdowns: Dict[str, List[float]] = field(default_factory=dict)

    # Fair-share compliance. While jobs are queued, each tenant is entitled to a
    # weighted max-min fair share of the cluster (capped at its demand). The gap
    # integrates the GPUs tenants were owed but didn't get.
    tenant_weights: Optional[Dict[str, float]] = None
    total_gpus: Optional[int] = None  # set by on_run_start()
    share_gap_gpu_time: float = 0.0   # integral of (GPUs owed but not received)
    contended_time: float = 0.0       # time with at least one job queued
    _tenant_running: Dict[str, float] = field(default_factory=dict)
    _tenant_waiting: Dict[str, float] = field(default_factory=dict)
    _segment_start: Dict[str, float] = field(default_factory=dict)  # job_id -> run start

    # Cost. A job is billed for the GPU-time it holds (restart overhead and
    # progress lost to preemption included) at its GPU type's price per GPU per
    # time unit. capacity_cost is what the whole fleet costs over the run,
    # busy or idle; work_done is the reference GPU-time finished jobs needed
    # (a job needing part of a GPU counts only that part).
    billed_cost: float = 0.0
    capacity_cost: float = 0.0
    work_done: float = 0.0
    job_cost: Dict[str, float] = field(default_factory=dict)
    finished_job_costs: List[float] = field(default_factory=list)
    tenant_cost: Dict[str, float] = field(default_factory=dict)
    _prices: Dict[str, float] = field(default_factory=dict)  # gpu type -> price
    _sizes: Dict[str, float] = field(default_factory=dict)  # node id -> share of a GPU per device

    # Per service tier (jobs with Job.tier set)
    tier_wait_times: Dict[str, List[float]] = field(default_factory=dict)
    tier_sla_wait_violations: Dict[str, int] = field(default_factory=dict)
    tier_preemptions: Dict[str, int] = field(default_factory=dict)
    tier_cost: Dict[str, float] = field(default_factory=dict)

    # Waits of jobs needing part of a GPU ("partial") and whole GPUs ("whole")
    size_wait_times: Dict[str, List[float]] = field(default_factory=dict)

    # Per-tenant GPU quotas from the cluster; a tenant is never owed more
    tenant_quotas: Dict[str, int] = field(default_factory=dict)

    def on_run_start(self, cluster) -> None:
        """Called by the engine before the first event."""
        self.total_gpus = cluster.total_gpus
        gpu_types = getattr(cluster, "gpu_types", {})
        self._prices = {name: t.price for name, t in gpu_types.items()}
        self._sizes = {n.node_id: n.size for n in getattr(cluster, "nodes", ())}
        self.tenant_quotas = dict(getattr(cluster, "quotas", None) or {})

    def _record_interval(self, now: float) -> None:
        """Integrate GPU usage (and the fair-share gap) over [last_time, now]."""
        if now < self.last_time:
            raise ValueError("Time went backwards")
        dt = max(0.0, now - max(self.last_time, self.warmup))  # the part after warm-up
        self.busy_gpu_time += self._current_busy_gpus * dt
        # (a tolerance, as fractional GPUs leave rounding residue in the sums)
        if dt > 0 and self.total_gpus and any(v > 1e-9 for v in self._tenant_waiting.values()):
            self.contended_time += dt
            self.share_gap_gpu_time += self._share_gap() * dt
        self.last_time = now

    def _share_gap(self) -> float:
        """GPUs currently owed to tenants beyond what they hold."""
        tenants = set(self._tenant_running) | set(self._tenant_waiting)
        demand = {
            t: self._tenant_running.get(t, 0) + self._tenant_waiting.get(t, 0) for t in tenants
        }
        for t, quota in self.tenant_quotas.items():
            if t in demand:
                demand[t] = min(demand[t], quota)
        ent = max_min_entitlements(demand, self.total_gpus, self.tenant_weights)
        return sum(max(0.0, e - self._tenant_running.get(t, 0)) for t, e in ent.items())

    def fair_share_gap(self) -> Optional[float]:
        """
        Average fraction of the cluster that tenants were owed but didn't get,
        over the time jobs were queued. 0.0 = every tenant always had its
        max-min fair share; higher = some tenants were squeezed out by others.
        None if nothing ever queued.
        """
        if not self.contended_time or not self.total_gpus:
            return None
        return self.share_gap_gpu_time / (self.total_gpus * self.contended_time)

    def held_gpus(self, job) -> float:
        """Physical GPUs ``job`` holds on its node: part of one on a MIG instance."""
        return job.gpus_required * self._sizes.get(job.node_id, 1.0)

    @staticmethod
    def needed_gpus(job) -> float:
        """GPUs ``job`` needs: its fraction of one, if it needs less than a GPU."""
        fraction = getattr(job, "gpu_fraction", None)
        return job.gpus_required if fraction is None else fraction

    # Keep _update_util as a compatibility alias (used by snapshot_utilization)
    def _update_util(self, now: float, cluster) -> None:
        self._record_interval(now)

    def on_job_arrival(self, job, now: float) -> None:
        self.arrivals += 1
        if not self.measured(job):
            self.warmup_arrivals += 1
        self._record_interval(now)
        t = job.tenant_id
        self._tenant_waiting[t] = self._tenant_waiting.get(t, 0) + self.needed_gpus(job)

    def on_job_start(self, job, now: float) -> None:
        self.starts += 1
        # Record the interval with the PREVIOUS busy count, then add this job
        self._record_interval(now)
        held = self.held_gpus(job)
        self._current_busy_gpus += held
        t = job.tenant_id
        self._tenant_waiting[t] = self._tenant_waiting.get(t, 0) - self.needed_gpus(job)
        self._tenant_running[t] = self._tenant_running.get(t, 0) + held
        self._segment_start[job.job_id] = now

    def _close_segment(self, job, now: float) -> None:
        """Add the GPU-time and cost of the run segment ending now to the job's tenant."""
        start = self._segment_start.pop(job.job_id, job.start_time)
        if start is not None:
            gpu_time = (now - start) * self.held_gpus(job)
            tenant = job.tenant_id
            self.tenant_gpu_time[tenant] = self.tenant_gpu_time.get(tenant, 0.0) + gpu_time
            cost = gpu_time * self.price_of(job)
            self.billed_cost += cost
            self.job_cost[job.job_id] = self.job_cost.get(job.job_id, 0.0) + cost
            self.tenant_cost[tenant] = self.tenant_cost.get(tenant, 0.0) + cost
            if getattr(job, "tier", None) is not None:
                self.tier_cost[job.tier] = self.tier_cost.get(job.tier, 0.0) + cost

    def measured(self, job) -> bool:
        """Whether ``job`` counts toward job statistics (it arrived after warm-up)."""
        return self.warmup <= 0 or job.arrival_time >= self.warmup

    def price_of(self, job) -> float:
        """
        Price per GPU per time unit billed for ``job``: its GPU type's price
        times its service tier's multiplier.
        """
        base = self._prices.get(getattr(job, "gpu_type", None), 1.0)
        return base * getattr(job, "price_multiplier", 1.0)

    def on_job_preempt(self, job, now: float) -> None:
        """A running job was evicted and goes back to waiting."""
        if now >= self.warmup:
            self.preemptions += 1
            if getattr(job, "tier", None) is not None:
                self.tier_preemptions[job.tier] = self.tier_preemptions.get(job.tier, 0) + 1
        self._record_interval(now)
        held = self.held_gpus(job)
        self._current_busy_gpus -= held
        t = job.tenant_id
        self._tenant_running[t] = self._tenant_running.get(t, 0) - held
        self._tenant_waiting[t] = self._tenant_waiting.get(t, 0) + self.needed_gpus(job)
        self._close_segment(job, now)

    def on_wasted_gpu_time(self, job, gpu_time: float, now: Optional[float] = None) -> None:
        """Restart overhead or lost progress, reported at the event that caused it."""
        if (self.last_time if now is None else now) >= self.warmup:
            self.wasted_gpu_time += gpu_time

    def on_job_finish(self, job, now: float) -> None:
        self.finishes += 1
        # Record the interval while this job is still counted as busy, then remove it
        self._record_interval(now)
        held = self.held_gpus(job)
        self._current_busy_gpus -= held

        tenant = job.tenant_id
        self._tenant_running[tenant] = self._tenant_running.get(tenant, 0) - held
        self.work_done += job.duration * self.needed_gpus(job)
        self._close_segment(job, now)
        if not self.measured(job):
            return

        if job.start_time is not None:
            wait = job.start_time - job.arrival_time
            self.wait_times.append(wait)
            self.tenant_wait_times.setdefault(tenant, []).append(wait)
            violated = job.max_wait is not None and wait > job.max_wait
            if violated:
                self.sla_wait_violations += 1
            size = "whole" if getattr(job, "gpu_fraction", None) is None else "partial"
            self.size_wait_times.setdefault(size, []).append(wait)
            tier = getattr(job, "tier", None)
            if tier is not None:
                self.tier_wait_times.setdefault(tier, []).append(wait)
                self.tier_sla_wait_violations[tier] = (
                    self.tier_sla_wait_violations.get(tier, 0) + int(violated)
                )

        if job.finish_time is not None:
            tat = job.finish_time - job.arrival_time
            self.turnaround_times.append(tat)
            if job.deadline is not None and job.finish_time > job.deadline:
                self.sla_deadline_violations += 1

        if job.start_time is not None and job.finish_time is not None:
            # Bounded slowdown: how many times longer than its own runtime the job
            # took end to end. 1.0 = it never waited (or was never preempted).
            tat = job.finish_time - job.arrival_time
            slowdown = max(1.0, tat / max(job.duration, self.slowdown_tau))
            self.slowdowns.append(slowdown)
            self.tenant_slowdowns.setdefault(tenant, []).append(slowdown)

        self.finished_job_costs.append(self.job_cost.get(job.job_id, 0.0))

    def finalize(self, now: float, cluster, unfinished: Sequence = ()) -> None:
        """
        Close the utilization integral at ``now``, bill jobs still running,
        and record unfinished jobs.
        """
        self._record_interval(now)
        for job in unfinished:
            self.jobs_unfinished += 1
            if self.measured(job):
                started = job.start_time if job.start_time is not None else now
                self.unfinished_waits.append(started - job.arrival_time)
            if job.job_id in self._segment_start:
                self._close_segment(job, now)
        nodes = getattr(cluster, "nodes", None)
        if nodes is not None:  # every physical GPU, however it is split
            rate = sum(n.physical_gpus * cluster.gpu_types[n.gpu_type].price for n in nodes)
        else:
            rate = float(cluster.total_gpus)
        self.capacity_cost = rate * now

    def cost_per_work(self) -> Optional[float]:
        """
        Fleet cost per unit of work delivered: capacity_cost / work_done.

        With every GPU at price 1.0 and speed 1.0 this is 1 / utilization of
        finished work; idle GPUs and wasted GPU-time push it up. Lower is better.
        """
        return self.capacity_cost / self.work_done if self.work_done > 0 else None

    def snapshot_utilization(self, now: float, cluster) -> float:
        """Return GPU utilization over [warmup, now] as a fraction in [0, 1]."""
        if now <= self.warmup:
            return 0.0
        self._record_interval(now)
        return self.busy_gpu_time / (cluster.total_gpus * (now - self.warmup))

    def jain_slowdown(self) -> Optional[float]:
        """
        Jain's fairness index over each tenant's mean bounded slowdown.

        1.0 means every tenant's jobs were slowed down by the same factor on
        average. This responds to the scheduler: a policy that favours one
        tenant's jobs lowers it.
        """
        means = [sum(v) / len(v) for v in self.tenant_slowdowns.values() if v]
        return jain_index(means)

    def jain_fairness(self) -> Optional[float]:
        """
        Jain's fairness index over per-tenant GPU time consumed.

        Note: when every job finishes, each tenant's total GPU time is fixed by
        the workload, so this value does not depend on the scheduler. Use
        ``jain_slowdown()`` to compare schedulers.
        """
        return jain_index(self.tenant_gpu_time.values())
