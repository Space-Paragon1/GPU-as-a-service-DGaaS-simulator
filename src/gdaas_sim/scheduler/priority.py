from __future__ import annotations

from gdaas_sim.scheduler.ranked import RankedScheduler
from gdaas_sim.sim.engine import Job


class PriorityScheduler(RankedScheduler):
    """
    Non-preemptive priority scheduler.

    Higher ``job.priority`` integer → scheduled before lower-priority jobs.
    Within the same priority level, jobs are dispatched in arrival order (FIFO).

    Rank key: ``-priority`` — negating priority turns the min-heap into an
    effective max-heap on the priority dimension.
    """

    def rank_key(self, job: Job) -> int:
        return -job.priority
