from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from gdaas_sim.service import SERVICE_TIERS, apply_tier
from gdaas_sim.sim.engine import Job

ARRIVAL_PATTERNS = ("poisson", "diurnal", "bursty")


@dataclass
class WorkloadConfig:
    n_jobs: int = 800
    arrival_rate: float = 0.5  # mean jobs per time unit

    # How arrivals are spread over time. Every pattern has the same long-run
    # mean rate (arrival_rate), so the offered load is the same.
    #   poisson: constant rate.
    #   diurnal: rate x (1 + diurnal_amplitude * sin(2 pi t / diurnal_period)),
    #            a daily cycle of busy and quiet hours.
    #   bursty:  alternates between bursts at burst_factor times the quiet rate
    #            (burst_fraction of the time, bursts burst_mean_length long on
    #            average) and quiet periods, as when a team submits a sweep.
    arrival_pattern: str = "poisson"
    diurnal_period: float = 240.0
    diurnal_amplitude: float = 0.6
    burst_factor: float = 5.0
    burst_fraction: float = 0.2
    burst_mean_length: float = 30.0

    duration_mean: float = 10.0  # mean of the lognormal job duration
    duration_sigma: float = 0.8  # sigma of the underlying normal (controls spread)
    # GPUs per job, sampled uniformly. A value below 1 is a job that needs that
    # share of one GPU (Job.gpu_fraction), e.g. (0.25, 0.5, 1, 2) for a mix of
    # inference jobs and training jobs. It runs on a MIG instance or takes a
    # whole GPU.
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
        if self.arrival_pattern not in ARRIVAL_PATTERNS:
            raise ValueError(
                f"arrival_pattern must be one of {ARRIVAL_PATTERNS}, got {self.arrival_pattern!r}"
            )
        if self.diurnal_period <= 0:
            raise ValueError(f"diurnal_period must be > 0, got {self.diurnal_period}")
        if not 0 <= self.diurnal_amplitude <= 1:
            raise ValueError(f"diurnal_amplitude must be in [0, 1], got {self.diurnal_amplitude}")
        if self.burst_factor < 1:
            raise ValueError(f"burst_factor must be >= 1, got {self.burst_factor}")
        if not 0 < self.burst_fraction < 1:
            raise ValueError(f"burst_fraction must be in (0, 1), got {self.burst_fraction}")
        if self.burst_mean_length <= 0:
            raise ValueError(f"burst_mean_length must be > 0, got {self.burst_mean_length}")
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
        if not self.gpu_req_choices:
            raise ValueError("gpu_req_choices must not be empty")
        bad = [g for g in self.gpu_req_choices
               if not (0 < g < 1 or (g >= 1 and float(g).is_integer()))]
        if bad:
            raise ValueError(
                f"gpu_req_choices must be whole numbers of GPUs >= 1 or fractions of one "
                f"GPU in (0, 1), got {bad}"
            )
        if self.estimate_factor < 1.0:
            raise ValueError(
                f"estimate_factor must be >= 1.0 (estimates never undershoot), "
                f"got {self.estimate_factor}"
            )

    @property
    def mean_gpus(self) -> float:
        """
        Expected GPUs per job (gpu_req_choices is sampled uniformly). A job
        needing part of a GPU counts as that part, so on whole GPUs, which
        such a job takes all of, the cluster is busier than the offered load.
        """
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

    @property
    def mean_rate(self) -> float:
        """Mean jobs per time unit (the same interface as TraceWorkload)."""
        return self.arrival_rate

    def requirements(self) -> Set[Tuple[float, Tuple[str, ...]]]:
        """
        Every (GPUs, accepted GPU types) pair a job can have; () means any type.
        GPUs below 1 are a fraction of one GPU.
        """
        return {(g if g < 1 else int(g), types) for g in self.gpu_req_choices
                for types in (self.gpu_type_choices or ((),))}

    def describe(self) -> str:
        return f"synthetic, {self.n_jobs:,} per run, {self.arrival_pattern} arrivals"

    def generate(self) -> List[Job]:
        """The jobs for one run (see generate_synthetic)."""
        return generate_synthetic(self)


def generate_synthetic(cfg: WorkloadConfig) -> List[Job]:
    rng = np.random.default_rng(cfg.seed)

    inter_arrivals = rng.exponential(1.0 / cfg.arrival_rate, size=cfg.n_jobs)
    arrivals = np.cumsum(inter_arrivals)
    if cfg.arrival_pattern != "poisson":
        # Drawn from a separate stream, so every other job attribute matches the
        # Poisson workload with the same seed
        arrivals = _pattern_arrivals(cfg, np.random.default_rng([cfg.seed, 1]))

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
        gpus = float(gpu_reqs[i])

        job = Job(
            job_id=f"job_{i:05d}",
            arrival_time=arr,
            duration=dur,
            gpus_required=1 if gpus < 1 else int(gpus),
            gpu_fraction=gpus if gpus < 1 else None,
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


def _pattern_arrivals(cfg: WorkloadConfig, rng: np.random.Generator) -> np.ndarray:
    """Arrival times for the diurnal and bursty patterns (n_jobs of them, sorted)."""
    n, rate = cfg.n_jobs, cfg.arrival_rate
    out: List[float] = []

    if cfg.arrival_pattern == "diurnal":
        # Thinning: candidates at the peak rate, each kept with probability
        # rate(t) / peak_rate
        peak = rate * (1 + cfg.diurnal_amplitude)
        t = 0.0
        while len(out) < n:
            gaps = rng.exponential(1.0 / peak, size=2 * (n - len(out)) + 16)
            times = t + np.cumsum(gaps)
            a = cfg.diurnal_amplitude
            keep_p = (1 + a * np.sin(2 * np.pi * times / cfg.diurnal_period)) / (1 + a)
            out.extend(times[rng.random(times.size) < keep_p].tolist())
            t = float(times[-1])
        return np.asarray(out[:n])

    # bursty: a two-state Markov-modulated Poisson process. With quiet rate q,
    # burst rate b*q and a fraction f of time in bursts, the mean rate is
    # q * (f*b + 1 - f); solve for q so it equals arrival_rate.
    f, b = cfg.burst_fraction, cfg.burst_factor
    quiet_rate = rate / (f * b + 1 - f)
    mean_len = {True: cfg.burst_mean_length, False: cfg.burst_mean_length * (1 - f) / f}
    # Start in the stationary distribution, so the first period isn't biased
    in_burst = bool(rng.random() < f)
    t = 0.0
    while len(out) < n:
        end = t + rng.exponential(mean_len[in_burst])
        r = quiet_rate * (b if in_burst else 1.0)
        while len(out) < n:
            t += rng.exponential(1.0 / r)
            if t >= end:
                break
            out.append(t)
        t = end
        in_burst = not in_burst
    return np.asarray(out)
