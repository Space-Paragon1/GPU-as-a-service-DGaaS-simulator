from __future__ import annotations

from collections import deque
from typing import Optional

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job


class FIFOScheduler(SchedulerBase):
    """
    Strict arrival order: if the oldest job can't start, nothing does.

    Jobs held back only by their tenant's GPU quota are passed over, since
    they aren't waiting for GPUs (as in SLURM, where jobs pending on a QOS
    limit don't block the queue). Without quotas this is plain FIFO.
    """

    def __init__(self):
        self.q = deque()

    def on_job_arrival(self, job: Job, now: float) -> None:
        self.q.append(job)

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        if not self.q:
            return None

        if self.cluster is None or not self.cluster.quotas:
            return self.q.popleft() if self.fits(self.q[0], available_gpus) else None

        for i, job in enumerate(self.q):
            if not self.within_quota(job):
                continue
            if self.fits(job, available_gpus):
                del self.q[i]
                return job
            return None  # the oldest job waiting for GPUs blocks the rest
        return None
