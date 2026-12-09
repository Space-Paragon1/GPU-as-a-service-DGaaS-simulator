"""
YAML-based experiment configuration loader.

Example config_default.yaml
----------------------------
total_gpus: 16
n_jobs: 800
schedulers: [fifo, sjf, fair, edf, priority, rr, backfill]   # default: all
seeds: [1, 2, 3]
loads: [0.5, 0.7, 0.85, 0.95]   # offered load (rho); or give arrival_rates instead
workload:                       # optional WorkloadConfig overrides
  n_tenants: 3
  duration_mean: 10.0
scheduler_params:               # optional constructor arguments per scheduler
  sjf: {starvation_threshold: 50}
engine:                         # optional SimEngine settings (used by preemptive schedulers)
  restart_overhead: 1.0
  preemption_mode: checkpoint   # or kill
outdir: experiments/out
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Dict, List, Optional

from gdaas_sim.workloads.synthetic import WorkloadConfig

DEFAULT_LOADS = [0.5, 0.7, 0.85, 0.95]

# Set per run from the sweep, so they can't be overridden in the workload section
_SWEEP_FIELDS = {"n_jobs", "arrival_rate", "seed"}


def _all_schedulers() -> List[str]:
    from gdaas_sim.runner import SCHEDULERS

    return list(SCHEDULERS)


@dataclass
class ExperimentConfig:
    """
    Configuration for a full experiment sweep: schedulers x load points x seeds.

    Load points are either ``loads`` (offered load rho, recommended) or
    ``arrival_rates`` (jobs per time unit), not both. With neither set,
    ``DEFAULT_LOADS`` is used.
    """

    total_gpus: int = 16
    n_jobs: int = 800
    schedulers: List[str] = field(default_factory=_all_schedulers)
    seeds: List[int] = field(default_factory=lambda: [1, 2, 3])
    loads: Optional[List[float]] = None
    arrival_rates: Optional[List[float]] = None
    workload: Dict[str, Any] = field(default_factory=dict)
    scheduler_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    engine: Dict[str, Any] = field(default_factory=dict)
    outdir: str = "experiments/out"

    def __post_init__(self) -> None:
        # Imported here: the runner imports this module's package
        from gdaas_sim.runner import SCHEDULERS, make_scheduler

        if self.loads is not None and self.arrival_rates is not None:
            raise ValueError("Set either 'loads' or 'arrival_rates', not both")
        if self.loads is None and self.arrival_rates is None:
            self.loads = list(DEFAULT_LOADS)

        if self.total_gpus < 1:
            raise ValueError(f"total_gpus must be >= 1, got {self.total_gpus}")
        if self.n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {self.n_jobs}")
        if not self.seeds:
            raise ValueError("seeds must not be empty")
        if not self.schedulers:
            raise ValueError("schedulers must not be empty")
        unknown = [s for s in self.schedulers if s not in SCHEDULERS]
        if unknown:
            raise ValueError(
                f"Unknown scheduler(s) {unknown}. Valid options: {list(SCHEDULERS)}"
            )
        points = self.loads if self.loads is not None else self.arrival_rates
        if not points or any(p <= 0 for p in points):
            raise ValueError("loads / arrival_rates must be a non-empty list of values > 0")

        for name, params in self.scheduler_params.items():
            if not isinstance(params, dict):
                raise ValueError(f"scheduler_params.{name} must be a mapping, got {params!r}")
            make_scheduler(name, **params)  # raises ValueError for a bad name or argument

        from gdaas_sim.sim.engine import SimEngine

        try:
            SimEngine(**self.engine)
        except TypeError as e:
            raise ValueError(f"Invalid engine setting: {e}") from None

        valid = {f.name for f in fields(WorkloadConfig)} - _SWEEP_FIELDS
        bad = sorted(set(self.workload) - valid)
        if bad:
            raise ValueError(
                f"Unknown workload setting(s) {bad}. Valid options: {sorted(valid)}"
            )

        # Checks values like gpu_req_choices against the cluster size up front,
        # instead of failing partway through a sweep
        too_big = [g for g in self.base_workload().gpu_req_choices if g > self.total_gpus]
        if too_big:
            raise ValueError(
                f"gpu_req_choices includes {too_big}, larger than total_gpus={self.total_gpus}"
            )

    def base_workload(self) -> WorkloadConfig:
        """WorkloadConfig with this experiment's overrides, before load and seed are set."""
        overrides = dict(self.workload)
        for key in ("gpu_req_choices", "tenant_mix"):
            if overrides.get(key) is not None:
                overrides[key] = tuple(overrides[key])
        return WorkloadConfig(n_jobs=self.n_jobs, **overrides)

    def build_workloads(self) -> List[WorkloadConfig]:
        """One WorkloadConfig per load point x seed, in sweep order."""
        base = self.base_workload()
        out: List[WorkloadConfig] = []
        if self.loads is not None:
            for load in self.loads:
                for seed in self.seeds:
                    out.append(replace(base.with_load(load, self.total_gpus), seed=seed))
        else:
            for rate in self.arrival_rates:
                for seed in self.seeds:
                    out.append(replace(base, arrival_rate=rate, seed=seed))
        return out

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load an ExperimentConfig from a YAML file. Unknown keys are an error."""
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at the top level")

        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {unknown}. Valid keys: {sorted(known)}")
        return cls(**data)
