from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from gdaas_sim.service import SERVICE_TIERS, apply_tier
from gdaas_sim.sim.engine import Job


@dataclass
class WorkloadConfig:
    n_jobs: int = 800
    arrival_rate: float = 0.5  # jobs per time unit (Poisson arrivals)
    duration_mean: float = 10.0  # mean of the lognormal job duration
    duration_sigma: float = 0.8  # sigma of the underlying normal (controls spread)
    gpu_req_choices: tuple = (1, 1, 1, 2, 2, 4)

    n_tenants: int = 3
    # Relative share of jobs each tenant submits, e.g. (0.7, 0.2, 0.1) for one
    # heavy tenant and two light ones. None = every tenant equally likely.
    tenant_mix: Optional[Tuple[float, ...]] = None
    interactive_frac: float = 0.25  # 25% interactive, 75% batch

    # SLA knobs (in "time units" of the simulator)
    interactive_max_wait: float = 5.0
    interactive_deadline_slack: float = 20.0  # deadline = arrival + slack
    batch_deadline_slack: Optional[float] = None  # None -> no deadline

    # Priority levels drawn uniformly from [0, priority_levels)
    priority_levels: int = 4

    # Runtime estimates: estimated_duration = duration x U(1, estimate_factor).
    # 1.0 = schedulers know exact runtimes. Real users overestimate, often by
    # several times, because jobs that exceed their requested time are killed.
    estimate_factor: float = 1.0

    # GPU types a job accepts, sampled uniformly per job, e.g.
    # ((), ("H100",), ("H100", "A100")). An empty tuple means any type.
    # None = every job runs on any type.
    gpu_type_choices: Optional[Tuple[Tuple[str, ...], ...]] = None

    # Service tier per tenant, e.g. {"tenant_0": "gold", "tenant_2": "spot"}.
    # A tenant's jobs take the tier's priority, wait SLA, price multiplier and
    # preemptibility (see gdaas_sim.service). Tenants not listed keep the
    # generated priority and SLA.
    tenant_tiers: Optional[Dict[str, str]] = None

    seed: int = 7

    def __post_init__(self) -> None:
        if self.tenant_mix is not None:
            self.tenant_mix = tuple(self.tenant_mix)
            if len(self.tenant_mix) != self.n_tenants:
                raise ValueError(
                    f"tenant_mix has {len(self.tenant_mix)} entries but n_tenants is "
                    f"{self.n_tenants}"
                )
            if any(w < 0 for w in self.tenant_mix) or sum(self.tenant_mix) <= 0:
                raise ValueError("tenant_mix must be non-negative with a positive sum")
        if self.gpu_type_choices is not None:
            self.gpu_type_choices = tuple(tuple(c or ()) for c in self.gpu_type_choices)
            if not self.gpu_type_choices:
                raise ValueError("gpu_type_choices must not be empty (use None for any type)")
        if self.tenant_tiers:
            tenants = {f"tenant_{i}" for i in range(self.n_tenants)}
            bad_tenants = sorted(set(self.tenant_tiers) - tenants)
            if bad_tenants:
                raise ValueError(
                    f"tenant_tiers names unknown tenant(s) {bad_tenants}; with "
                    f"n_tenants={self.n_tenants} they are tenant_0..tenant_{self.n_tenants - 1}"
                )
            bad_tiers = sorted(set(self.tenant_tiers.values()) - set(SERVICE_TIERS))
            if bad_tiers:
                raise ValueError(
                    f"Unknown service tier(s) {bad_tiers}. Valid tiers: {list(SERVICE_TIERS)}"
                )
        if self.estimate_factor < 1.0:
            raise ValueError(
                f"estimate_factor must be >= 1.0 (estimates never undershoot), "
                f"got {self.estimate_factor}"
            )

    @property
    def mean_gpus(self) -> float:
        """Expected GPUs per job (gpu_req_choices is sampled uniformly)."""
        return sum(self.gpu_req_choices) / len(self.gpu_req_choices)

    @property
    def mean_gpu_demand(self) -> float:
        """Expected GPU-time per job: E[duration] x E[gpus]."""
        return self.duration_mean * self.mean_gpus

    def offered_load(self, total_gpus: float) -> float:
        """
        Offered load (rho): GPU demand arriving per time unit / GPUs available.

        Below 1.0 the cluster can keep up on average. Above 1.0 the queue grows
        without bound and results depend on n_jobs rather than on the scheduler.

        Durations are measured on a reference GPU (speed 1.0), so on a cluster
        with faster or slower GPU types pass its capacity in reference GPUs,
        ``GPUCluster.effective_gpus``.
        """
        return self.arrival_rate * self.mean_gpu_demand / total_gpus

    def with_load(self, load: float, total_gpus: float) -> "WorkloadConfig":
        """Return a copy whose arrival_rate gives offered load ``load`` on ``total_gpus``."""
        if load <= 0:
            raise ValueError(f"load must be > 0, got {load}")
        rate = load * total_gpus / self.mean_gpu_demand
        return replace(self, arrival_rate=rate)


def generate_synthetic(cfg: WorkloadConfig) -> List[Job]:
    rng = np.random.default_rng(cfg.seed)

    inter_arrivals = rng.exponential(1.0 / cfg.arrival_rate, size=cfg.n_jobs)
    arrivals = np.cumsum(inter_arrivals)

    # A lognormal with underlying N(mu, sigma) has mean exp(mu + sigma^2 / 2),
    # so solve for mu to make duration_mean the actual mean.
    mu = np.log(max(cfg.duration_mean, 1e-6)) - cfg.duration_sigma ** 2 / 2
    durations = rng.lognormal(mean=mu, sigma=cfg.duration_sigma, size=cfg.n_jobs)

    gpu_reqs = rng.choice(cfg.gpu_req_choices, size=cfg.n_jobs)

    tenant_ids = [f"tenant_{i}" for i in range(cfg.n_tenants)]
    if cfg.tenant_mix is None:
        tenants = rng.choice(tenant_ids, size=cfg.n_jobs)
    else:
        p = np.asarray(cfg.tenant_mix, dtype=float)
        tenants = rng.choice(tenant_ids, size=cfg.n_jobs, p=p / p.sum())

    is_interactive = rng.random(cfg.n_jobs) < cfg.interactive_frac
    priorities = rng.integers(0, max(cfg.priority_levels, 1), size=cfg.n_jobs)
    # Drawn last so the other values don't depend on estimate_factor
    estimate_factors = rng.uniform(1.0, cfg.estimate_factor, size=cfg.n_jobs)
    # Only drawn when set, so existing workloads are unchanged
    type_picks = (
        rng.integers(0, len(cfg.gpu_type_choices), size=cfg.n_jobs)
        if cfg.gpu_type_choices is not None else None
    )

    jobs: List[Job] = []
    for i in range(cfg.n_jobs):
        arr = float(arrivals[i])
        dur = float(durations[i])

        if bool(is_interactive[i]):
            max_wait = cfg.interactive_max_wait
            deadline = arr + cfg.interactive_deadline_slack
        else:
            max_wait = None
            deadline = (arr + cfg.batch_deadline_slack) if cfg.batch_deadline_slack else None

        allowed = None
        if type_picks is not None:
            allowed = cfg.gpu_type_choices[int(type_picks[i])] or None

        job = Job(
            job_id=f"job_{i:05d}",
            arrival_time=arr,
            duration=dur,
            gpus_required=int(gpu_reqs[i]),
            tenant_id=str(tenants[i]),
            max_wait=max_wait,
            deadline=deadline,
            priority=int(priorities[i]),
            estimated_duration=dur * float(estimate_factors[i]),
            allowed_gpu_types=allowed,
        )
        tier = (cfg.tenant_tiers or {}).get(job.tenant_id)
        if tier is not None:
            apply_tier(job, SERVICE_TIERS[tier])
        jobs.append(job)

    return jobs
