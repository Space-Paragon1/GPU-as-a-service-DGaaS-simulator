from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

from gdaas_sim.sim.engine import Job


class SchedulerBase(ABC):
    # Set by the engine before a run (bind_cluster). Unit tests that drive a
    # scheduler by hand leave it None and pass plain GPU counts.
    cluster = None

    def bind_cluster(self, cluster) -> None:
        """Give the scheduler read access to the cluster it is scheduling."""
        self.cluster = cluster

    def fits(self, job: Job, available_gpus: int) -> bool:
        """
        Whether ``job`` can start now. With a bound cluster this checks for a
        node with enough free GPUs of a type the job accepts, within its
        tenant's quota; otherwise it compares against the plain
        ``available_gpus`` count.
        """
        if self.cluster is not None:
            return self.cluster.can_place(job)
        return job.gpus_required <= available_gpus

    def placement_class(
        self, job: Job
    ) -> Tuple[int, Optional[Tuple[str, ...]], Optional[str], Optional[float]]:
        """
        Jobs of the same class either all fit right now or all don't: GPUs
        needed, accepted GPU types, the tenant if it has a quota, and the
        smallest MIG instance the job can use. Schedulers group their queue
        by it so they check one job per class instead of every queued job.
        """
        if self.cluster is None:
            return (job.gpus_required, job.allowed_gpu_types, None, None)
        return (job.gpus_required, job.allowed_gpu_types,
                job.tenant_id if job.tenant_id in self.cluster.quotas else None,
                self.cluster.device_class(job))

    def held_gpus(self, job: Job) -> float:
        """Physical GPUs ``job`` holds: part of one on a MIG instance."""
        return job.gpus_required if self.cluster is None else self.cluster.held_gpus(job)

    def within_quota(self, job: Job) -> bool:
        """Whether the job's tenant has quota left for it (always, without a cluster)."""
        return self.cluster is None or self.cluster.within_quota(job)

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
