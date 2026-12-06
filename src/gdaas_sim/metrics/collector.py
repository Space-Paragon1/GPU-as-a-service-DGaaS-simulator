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


@dataclass
class MetricsCollector:
    arrivals: int = 0
    starts: int = 0
    finishes: int = 0
    sla_wait_violations: int = 0
    sla_deadline_violations: int = 0

    # Bounded slowdown uses max(runtime, slowdown_tau) as the denominator so that
    # very short jobs don't produce huge, meaningless slowdowns. In simulator
    # time units; the default workload has a mean job duration of 10.
    slowdown_tau: float = 1.0

    # time accounting for utilization
    last_time: float = 0.0
    busy_gpu_time: float = 0.0   # integral of (busy GPUs) over time
    _current_busy_gpus: int = 0  # self-tracked; updated on start/finish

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

    def _record_interval(self, now: float) -> None:
        """Integrate GPU usage over [last_time, now] using the current busy count."""
        dt = now - self.last_time
        if dt < 0:
            raise ValueError("Time went backwards")
        self.busy_gpu_time += self._current_busy_gpus * dt
        self.last_time = now

    # Keep _update_util as a compatibility alias (used by snapshot_utilization)
    def _update_util(self, now: float, cluster) -> None:
        self._record_interval(now)

    def on_job_arrival(self, job, now: float) -> None:
        self.arrivals += 1

    def on_job_start(self, job, now: float) -> None:
        self.starts += 1
        # Record the interval with the PREVIOUS busy count, then add this job
        self._record_interval(now)
        self._current_busy_gpus += job.gpus_required

    def on_job_finish(self, job, now: float) -> None:
        self.finishes += 1
        # Record the interval while this job is still counted as busy, then remove it
        self._record_interval(now)
        self._current_busy_gpus -= job.gpus_required

        tenant = job.tenant_id

        if job.start_time is not None:
            wait = job.start_time - job.arrival_time
            self.wait_times.append(wait)
            self.tenant_wait_times.setdefault(tenant, []).append(wait)
            if job.max_wait is not None and wait > job.max_wait:
                self.sla_wait_violations += 1

        if job.finish_time is not None:
            tat = job.finish_time - job.arrival_time
            self.turnaround_times.append(tat)
            if job.deadline is not None and job.finish_time > job.deadline:
                self.sla_deadline_violations += 1

        if job.start_time is not None and job.finish_time is not None:
            runtime = job.finish_time - job.start_time

            # Bounded slowdown: how many times longer than its own runtime the job
            # took end to end. 1.0 = it never waited.
            tat = job.finish_time - job.arrival_time
            slowdown = max(1.0, tat / max(runtime, self.slowdown_tau))
            self.slowdowns.append(slowdown)
            self.tenant_slowdowns.setdefault(tenant, []).append(slowdown)

            # per-tenant GPU time
            self.tenant_gpu_time[tenant] = (
                self.tenant_gpu_time.get(tenant, 0.0) + runtime * job.gpus_required
            )

    def finalize(self, now: float, cluster, unfinished: Sequence = ()) -> None:
        """Close the utilization integral at ``now`` and record unfinished jobs."""
        self._record_interval(now)
        for job in unfinished:
            self.jobs_unfinished += 1
            started = job.start_time if job.start_time is not None else now
            self.unfinished_waits.append(started - job.arrival_time)

    def snapshot_utilization(self, now: float, cluster) -> float:
        """Return GPU utilization over [0, now] as a fraction in [0, 1]."""
        if now <= 0:
            return 0.0
        self._record_interval(now)
        return self.busy_gpu_time / (cluster.total_gpus * now)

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
