"""
YAML-based experiment configuration loader.

Example config_default.yaml
----------------------------
total_gpus: 16                  # or describe the nodes under cluster:
n_jobs: 800
schedulers: [fifo, sjf, fair, edf, priority, rr, backfill]   # default: all
seeds: [1, 2, 3, 4, 5]          # default; results are reported with 95% CIs over seeds
loads: [0.5, 0.7, 0.85, 0.95]   # offered load (rho); or give arrival_rates instead
workload:                       # optional WorkloadConfig overrides
  n_tenants: 3
  duration_mean: 10.0
# trace:                        # or replay a recorded trace instead of workload:
#   path: traces/pai.csv        # (see gdaas_sim.workloads.trace)
#   columns: {tenant_id: user}
#   time_scale: 0.0166667
scheduler_params:               # optional constructor arguments per scheduler
  sjf: {starvation_threshold: 50}
cluster:                        # optional: nodes, GPU types and placement
  nodes:
    - {type: H100, nodes: 1, gpus_per_node: 8}
    - {type: A100, nodes: 1, gpus_per_node: 8}
  placement: best_fit
engine:                         # optional SimEngine settings (used by preemptive schedulers)
  restart_overhead: 1.0
  preemption_mode: checkpoint   # or kill
outdir: experiments/out          # each run writes to its own subdirectory
workers: 4                      # parallel processes; default: one per CPU
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Dict, List, Optional, Union

from gdaas_sim.workloads.synthetic import WorkloadConfig
from gdaas_sim.workloads.trace import TraceWorkload

DEFAULT_LOADS = [0.5, 0.7, 0.85, 0.95]
DEFAULT_SEEDS = [1, 2, 3, 4, 5]

# Set per run from the sweep, so they can't be overridden in the workload or
# trace section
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
    ``DEFAULT_LOADS`` is used, except for a trace, which is then replayed at
    its recorded rate.

    The jobs come from ``workload`` (WorkloadConfig overrides for a synthetic
    workload) or ``trace`` (TraceWorkload settings, at least ``path``), not
    both. For a trace, ``n_jobs`` is the window size (None = the whole trace)
    and each seed replays a different window.
    """

    total_gpus: Optional[int] = None  # 16 unless cluster nodes are given
    n_jobs: Optional[int] = 800
    warmup_jobs: int = 0  # first arrivals left out of the results (see run_one)
    schedulers: List[str] = field(default_factory=_all_schedulers)
    seeds: List[int] = field(default_factory=lambda: list(DEFAULT_SEEDS))
    loads: Optional[List[float]] = None
    arrival_rates: Optional[List[float]] = None
    workload: Dict[str, Any] = field(default_factory=dict)
    trace: Optional[Dict[str, Any]] = None
    scheduler_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    engine: Dict[str, Any] = field(default_factory=dict)
    cluster: Dict[str, Any] = field(default_factory=dict)
    outdir: str = "experiments/out"
    run_name: Optional[str] = None  # appended to the run's directory name
    workers: Optional[int] = None   # parallel processes; None = one per CPU

    def __post_init__(self) -> None:
        # Imported here: the runner imports this module's package
        from gdaas_sim.runner import SCHEDULERS, make_scheduler

        if self.loads is not None and self.arrival_rates is not None:
            raise ValueError("Set either 'loads' or 'arrival_rates', not both")
        if self.trace is not None:
            if not isinstance(self.trace, dict) or "path" not in self.trace:
                raise ValueError("trace must be a mapping with at least a 'path'")
            if self.workload:
                raise ValueError("Set either 'workload' (synthetic jobs) or 'trace', not both")
        if self.loads is None and self.arrival_rates is None and self.trace is None:
            self.loads = list(DEFAULT_LOADS)

        if self.total_gpus is not None and self.total_gpus < 1:
            raise ValueError(f"total_gpus must be >= 1, got {self.total_gpus}")
        if not isinstance(self.cluster, dict):
            raise ValueError(f"cluster must be a mapping, got {self.cluster!r}")
        if self.total_gpus is None and not self.cluster.get("nodes"):
            self.total_gpus = 16
        cluster = self.build_cluster()  # raises ValueError for a bad cluster section
        self.total_gpus = cluster.total_gpus
        if self.n_jobs is None and self.trace is None:
            raise ValueError("n_jobs must be set for a synthetic workload")
        if self.n_jobs is not None and self.n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {self.n_jobs}")
        if not isinstance(self.warmup_jobs, int) or self.warmup_jobs < 0:
            raise ValueError(f"warmup_jobs must be an integer >= 0, got {self.warmup_jobs!r}")
        if self.n_jobs is not None and self.warmup_jobs >= self.n_jobs:
            raise ValueError(
                f"warmup_jobs ({self.warmup_jobs}) must be less than n_jobs ({self.n_jobs})"
            )
        if self.workers is not None and self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")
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
        if points is not None and (not points or any(p <= 0 for p in points)):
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

        section, cls = ("trace", TraceWorkload) if self.trace is not None else (
            "workload", WorkloadConfig)
        valid = {f.name for f in fields(cls)} - _SWEEP_FIELDS
        bad = sorted(set(self.trace if self.trace is not None else self.workload) - valid)
        if bad:
            raise ValueError(
                f"Unknown {section} setting(s) {bad}. Valid options: {sorted(valid)}"
            )

        # Check that every job the workload can generate fits some node, up
        # front, instead of failing partway through a sweep
        from gdaas_sim.sim.engine import Job

        base = self.base_workload()
        source = "the trace has jobs needing" if self.trace is not None else \
            "gpu_req_choices includes"
        requirements = base.requirements()
        for g, types in sorted(requirements):
            unknown_types = sorted(set(types) - set(cluster.gpus_by_type()))
            if unknown_types:
                what = "the trace" if self.trace is not None else "gpu_type_choices"
                raise ValueError(
                    f"{what} names {unknown_types}, which the cluster doesn't "
                    f"have. Its GPU types: {sorted(cluster.gpus_by_type())}"
                )
            fraction = g if g < 1 else None
            probe = Job("probe", 0.0, 1.0, gpus_required=1 if fraction else int(g),
                        gpu_fraction=fraction, allowed_gpu_types=types or None, tenant_id="")
            if not cluster.could_ever_place(probe):
                on = f" of type {'/'.join(types)}" if types else ""
                if fraction is not None:
                    raise ValueError(f"{source} {g:g}, but no node has a GPU{on} or MIG "
                                     f"instance that large")
                hint = " (set trace.max_gpus to skip them)" if self.trace is not None else ""
                raise ValueError(f"{source} {g}, but no node has {g} GPUs{on}{hint}")

        largest = max(max(1, g) for g, _ in requirements)
        too_small = {t: q for t, q in cluster.quotas.items() if q < largest}
        if too_small:
            raise ValueError(
                f"quotas {too_small} are smaller than the largest job "
                f"({largest} GPUs), which could then never run"
            )

    def build_cluster(self):
        """A fresh GPUCluster for one run."""
        from gdaas_sim.cluster.cluster import build_cluster

        return build_cluster(self.total_gpus, self.cluster)

    def base_workload(self) -> Union[WorkloadConfig, TraceWorkload]:
        """The workload with this experiment's settings, before load and seed are set."""
        if self.trace is not None:
            return TraceWorkload(n_jobs=self.n_jobs, **self.trace)
        overrides = dict(self.workload)
        for key in ("gpu_req_choices", "tenant_mix", "gpu_type_choices"):
            if overrides.get(key) is not None:
                overrides[key] = tuple(overrides[key])
        return WorkloadConfig(n_jobs=self.n_jobs, **overrides)

    @property
    def n_points(self) -> int:
        """Load points in the sweep (1 for a trace replayed at its recorded rate)."""
        points = self.loads if self.loads is not None else self.arrival_rates
        return len(points) if points is not None else 1

    def build_workloads(self) -> List[Union[WorkloadConfig, TraceWorkload]]:
        """
        One workload per load point x seed, in sweep order (seeds vary fastest,
        so workload ``i`` is at load point ``i // len(seeds)``).
        """
        base = self.base_workload()
        capacity = self.build_cluster().effective_gpus
        out: List[Union[WorkloadConfig, TraceWorkload]] = []
        if self.loads is not None:
            for load in self.loads:
                for seed in self.seeds:
                    # Seed first: a trace's load depends on its window
                    out.append(replace(base, seed=seed).with_load(load, capacity))
        elif self.arrival_rates is not None:
            for rate in self.arrival_rates:
                for seed in self.seeds:
                    out.append(replace(base, arrival_rate=rate, seed=seed))
        else:  # a trace at its recorded rate
            out.extend(replace(base, seed=seed) for seed in self.seeds)
        return out

    def to_dict(self) -> Dict[str, Any]:
        """Every setting, defaults filled in, as plain YAML-safe values."""
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}

    def save_yaml(self, path: str) -> None:
        """Write the full config, so ``from_yaml(path)`` rebuilds this exact sweep."""
        import yaml

        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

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


def _plain(value: Any) -> Any:
    """Tuples to lists, recursively, so yaml.safe_dump accepts the value."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
