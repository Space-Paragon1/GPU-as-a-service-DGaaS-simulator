from __future__ import annotations

from gdaas_sim.scheduler.ranked import RankedScheduler
from gdaas_sim.sim.engine import Job


class SJFScheduler(RankedScheduler):
    """
    Non-preemptive shortest-job-first, ranked by each job's runtime estimate.

    Long and wide jobs can starve under sustained load; pass
    ``starvation_threshold`` to bound their wait (see RankedScheduler).
    """

    def rank_key(self, job: Job) -> float:
        return job.runtime_estimate
