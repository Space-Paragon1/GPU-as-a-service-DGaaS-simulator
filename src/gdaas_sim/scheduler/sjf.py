from __future__ import annotations

import heapq
from typing import List, Optional, Tuple

from gdaas_sim.scheduler.base import SchedulerBase
from gdaas_sim.sim.engine import Job


class SJFScheduler(SchedulerBase):
    """
    Non-preemptive shortest-job-first, ranked by each job's runtime estimate.
    """

    def __init__(self):
        self._heap: List[Tuple[float, int, Job]] = []
        self._seq = 0

    def on_job_arrival(self, job: Job, now: float) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (job.runtime_estimate, self._seq, job))

    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        if not self._heap:
            return None

        # We must find the shortest job that fits available GPUs.
        # We'll temporarily pop until we find a runnable job.
        tmp: List[Tuple[float, int, Job]] = []
        chosen = None

        while self._heap:
            dur, seq, job = heapq.heappop(self._heap)  # preserve original seq
            if job.gpus_required <= available_gpus:
                chosen = job
                break
            tmp.append((dur, seq, job))  # store full tuple, not just job

        # Push back skipped entries with their ORIGINAL keys — seq is never mutated
        for item in tmp:
            heapq.heappush(self._heap, item)

        return chosen
