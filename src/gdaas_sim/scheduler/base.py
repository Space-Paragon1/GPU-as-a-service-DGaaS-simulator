from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from gdaas_sim.sim.engine import Job


class SchedulerBase(ABC):
    @abstractmethod
    def on_job_arrival(self, job: Job, now: float) -> None:
        ...

    @abstractmethod
    def pick_next(self, now: float, available_gpus: int) -> Optional[Job]:
        ...

    # Optional hooks
    def on_job_start(self, job: Job, now: float) -> None:
        return

    def on_job_finish(self, job: Job, now: float) -> None:
        return

    def on_job_blocked(self, job: Job, now: float) -> None:
        return

    # Preemption hooks (non-preemptive schedulers keep the defaults)
    def plan_preemption(
        self, now: float, available_gpus: int, running: Sequence[Job]
    ) -> List[Job]:
        """
        Called after dispatching stops. Return running jobs to evict so that a
        waiting job can start right away; the engine then evicts them and calls
        ``pick_next`` again, which must start a job. Default: never preempt.
        """
        return []

    def on_job_preempted(self, job: Job, now: float) -> None:
        """A running job was evicted. By default it is queued again like a new arrival."""
        self.on_job_arrival(job, now)
