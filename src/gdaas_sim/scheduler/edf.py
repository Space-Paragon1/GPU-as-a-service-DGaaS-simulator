from __future__ import annotations

from gdaas_sim.scheduler.ranked import RankedScheduler
from gdaas_sim.sim.engine import Job


class EDFScheduler(RankedScheduler):
    """
    Earliest-Deadline-First (non-preemptive).
    Jobs without deadlines are treated as lowest priority (deadline = +inf).
    """

    def rank_key(self, job: Job) -> float:
        return float(job.deadline) if job.deadline is not None else float("inf")
