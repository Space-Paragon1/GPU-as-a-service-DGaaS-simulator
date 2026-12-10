"""
Trace replay: a workload read from a CSV of recorded jobs.

The CSV has a header row and one row per job. Columns are matched by name.
Pass ``columns`` to map this package's field names to the CSV's names, e.g.
``{"arrival_time": "submit_time", "duration": "run_time", "gpus_required": "num_gpus"}``.

Required fields:
  arrival_time   submit time, on any clock (each window is shifted to start at 0)
  duration       runtime on a reference GPU (speed 1.0)
  gpus_required  GPUs the job needs. Fractional values (shared GPUs) are rounded
                 up to whole GPUs, unless ``fractional`` is set: then a job
                 needing less than one GPU keeps its fraction
                 (``Job.gpu_fraction``), to run on a MIG instance

Optional fields:
  job_id, tenant_id, priority, max_wait,
  deadline            absolute, on the same clock as arrival_time
  estimated_duration  the runtime the user requested; default: the true duration
  gpu_types           accepted GPU types separated by "|", e.g. "H100|A100"
  tier                a service tier name (see gdaas_sim.service)

Rows with a missing or non-numeric arrival time, duration or GPU count, a
duration <= 0 or no GPUs are skipped and counted in ``TraceTable.skipped``.

A trace usually holds far more jobs than one run needs. ``TraceWorkload``
replays a window of ``n_jobs`` consecutive jobs, and its ``seed`` picks the
window, so a sweep over seeds runs on different stretches of the trace.
Times are multiplied by ``time_scale`` (e.g. 1/60 for a trace in seconds, to
simulate in minutes). Arrivals are replayed as recorded unless
``arrival_rate`` is set (``with_load`` sets it): then the gaps between them
are scaled by one factor, which keeps the recorded burstiness and daily
cycles while changing the offered load.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd

from gdaas_sim.service import SERVICE_TIERS, apply_tier
from gdaas_sim.sim.engine import Job

TRACE_FIELDS = (
    "job_id", "arrival_time", "duration", "gpus_required", "tenant_id", "priority",
    "max_wait", "deadline", "estimated_duration", "gpu_types", "tier",
)
REQUIRED_FIELDS = ("arrival_time", "duration", "gpus_required")
_NUMERIC_FIELDS = ("arrival_time", "duration", "gpus_required", "priority", "max_wait",
                   "deadline", "estimated_duration")
_TEXT_FIELDS = ("job_id", "tenant_id", "gpu_types", "tier")
GPU_TYPE_SEPARATOR = "|"


@dataclass(frozen=True)
class TraceTable:
    """
    A trace's usable jobs sorted by arrival time, in the trace's own time units.

    ``data`` has one column per field present (canonical names), with
    ``gpus_required`` already rounded up to whole GPUs, and ``gpu_fraction``,
    the request where it was below one GPU (NaN elsewhere). ``skipped`` counts
    the rows left out, by reason; ``rows`` is the number of rows read.
    """

    path: str
    data: pd.DataFrame
    skipped: Dict[str, int]
    rows: int

    def __len__(self) -> int:
        return len(self.data)


def load_trace(path: str, columns: Optional[Mapping[str, str]] = None,
               max_gpus: Optional[int] = None) -> TraceTable:
    """
    Read and clean a trace CSV (see the module docstring for the format).

    ``max_gpus`` skips jobs that need more GPUs, e.g. jobs wider than any node
    of the simulated cluster. Results are cached, so a sweep reads each file
    once per process; editing the file invalidates the cache.
    """
    try:
        st = os.stat(path)
    except OSError as e:
        raise ValueError(f"Can't read trace {path!r}: {e.strerror}") from None
    key = tuple(sorted((columns or {}).items()))
    return _load_cached(os.path.abspath(path), st.st_mtime_ns, st.st_size, key, max_gpus)


@lru_cache(maxsize=8)
def _load_cached(path: str, _mtime: int, _size: int, columns: Tuple[Tuple[str, str], ...],
                 max_gpus: Optional[int]) -> TraceTable:
    mapping = dict(columns)
    unknown = sorted(set(mapping) - set(TRACE_FIELDS))
    if unknown:
        raise ValueError(f"Unknown trace field(s) {unknown}. Valid fields: {list(TRACE_FIELDS)}")

    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except (pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise ValueError(f"Trace {path!r} isn't a CSV with a header row: {e}") from None
    present: Dict[str, str] = {}
    for f in TRACE_FIELDS:
        col = mapping.get(f, f)
        if col in header:
            present[f] = col
        elif f in REQUIRED_FIELDS or f in mapping:
            raise ValueError(
                f"Trace {path!r} has no column {col!r} for {f}. Its columns: {header}. "
                "Map fields to columns with 'columns', e.g. {'arrival_time': 'submit_time'}"
            )

    raw = pd.read_csv(path, usecols=list(set(present.values())),
                      dtype={present[f]: str for f in _TEXT_FIELDS if f in present})
    df = pd.DataFrame({f: raw[col] for f, col in present.items()})
    rows = len(df)
    df["_row"] = np.arange(rows)
    for f in _NUMERIC_FIELDS:
        if f in df:
            df[f] = pd.to_numeric(df[f], errors="coerce")

    skipped: Dict[str, int] = {}

    def skip(mask: pd.Series, reason: str) -> pd.DataFrame:
        n = int(mask.sum())
        if n:
            skipped[reason] = skipped.get(reason, 0) + n
        return df[~mask]

    df = skip(df[list(REQUIRED_FIELDS)].isna().any(axis=1), "missing or non-numeric value")
    df = skip(df["duration"] <= 0, "duration <= 0")
    df = skip(df["gpus_required"] <= 0, "no GPUs")
    # Round first, so float noise like 2.0000000001 GPUs doesn't round up to 3
    gpus = df["gpus_required"].round(6)
    df = df.assign(gpus_required=np.ceil(gpus).astype(int),
                   gpu_fraction=gpus.where(gpus < 1))
    if max_gpus is not None:
        df = skip(df["gpus_required"] > max_gpus, f"more than {max_gpus} GPUs")
    df = df.sort_values("arrival_time", kind="stable").reset_index(drop=True)

    if "job_id" in df:
        df["job_id"] = df["job_id"].fillna("").astype(str)
        dupes = df["job_id"][df["job_id"].duplicated()].unique()
        if len(dupes):
            raise ValueError(f"Trace {path!r} repeats job id(s) {sorted(dupes)[:5]}")
    else:
        df["job_id"] = [f"job_{r:07d}" for r in df["_row"]]
    if "tier" in df:
        tiers = set(df["tier"].dropna())
        bad = sorted(tiers - set(SERVICE_TIERS))
        if bad:
            raise ValueError(f"Trace {path!r} has unknown tier(s) {bad}. "
                             f"Valid tiers: {list(SERVICE_TIERS)}")
    if "priority" in df:
        df["priority"] = df["priority"].fillna(0).round().astype(int)
    if "gpu_types" in df:
        df["gpu_types"] = [_parse_types(v) for v in df["gpu_types"]]
    if "deadline" in df:
        # Kept relative to arrival, so it moves with the job when arrivals are rescaled
        df["deadline"] = df["deadline"] - df["arrival_time"]
    return TraceTable(path=path, data=df.drop(columns="_row"), skipped=skipped, rows=rows)


def _parse_types(value) -> Optional[Tuple[str, ...]]:
    if not isinstance(value, str):
        return None
    types = tuple(t.strip() for t in value.split(GPU_TYPE_SEPARATOR) if t.strip())
    return types or None


def _opt(x) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


@dataclass
class TraceWorkload:
    """
    Replays a window of a recorded trace (see the module docstring).

    path:         CSV file.
    columns:      field -> CSV column name, for columns not named like the fields.
    time_scale:   multiplies every time in the trace (arrivals, durations, waits).
    n_jobs:       jobs per window; None = the whole trace.
    arrival_rate: mean jobs per time unit to replay at; None = as recorded.
    max_gpus:     skip jobs needing more GPUs than this.
    fractional:   keep requests below one GPU as fractions, for MIG, instead of
                  rounding them up. Their demand then counts as the fraction.
    seed:         picks the window: window ``seed % n_windows``.
    """

    path: str
    columns: Optional[Dict[str, str]] = None
    time_scale: float = 1.0
    n_jobs: Optional[int] = None
    arrival_rate: Optional[float] = None
    max_gpus: Optional[int] = None
    fractional: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.columns is not None:
            self.columns = dict(self.columns)
        if not self.time_scale > 0:
            raise ValueError(f"time_scale must be > 0, got {self.time_scale}")
        if self.n_jobs is not None and self.n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {self.n_jobs}")
        if self.arrival_rate is not None and not self.arrival_rate > 0:
            raise ValueError(f"arrival_rate must be > 0, got {self.arrival_rate}")
        if self.max_gpus is not None and self.max_gpus < 1:
            raise ValueError(f"max_gpus must be >= 1, got {self.max_gpus}")

    @property
    def table(self) -> TraceTable:
        """The whole cleaned trace (cached)."""
        table = load_trace(self.path, self.columns, self.max_gpus)
        if len(table) == 0:
            raise ValueError(f"Trace {self.path!r} has no usable jobs (skipped: {table.skipped})")
        return table

    @property
    def n_windows(self) -> int:
        n = len(self.table)
        return 1 if self.n_jobs is None else max(1, n // self.n_jobs)

    def window(self) -> pd.DataFrame:
        """This workload's jobs: window ``seed % n_windows`` of the trace."""
        data = self.table.data
        if self.n_jobs is None or self.n_jobs >= len(data):
            return data
        start = (self.seed % self.n_windows) * self.n_jobs
        return data.iloc[start:start + self.n_jobs]

    @property
    def recorded_rate(self) -> float:
        """Mean jobs per time unit in the window as recorded; inf if they all arrive at once."""
        arrivals = self.window()["arrival_time"]
        span = (arrivals.iloc[-1] - arrivals.iloc[0]) * self.time_scale
        return len(arrivals) / span if span > 0 else math.inf

    @property
    def mean_rate(self) -> float:
        """Mean jobs per time unit this workload is replayed at."""
        return self.recorded_rate if self.arrival_rate is None else self.arrival_rate

    @property
    def mean_gpu_demand(self) -> float:
        """Mean GPU-time per job in the window: E[duration x gpus]."""
        w = self.window()
        return float((w["duration"] * self._gpus(w)).mean()) * self.time_scale

    def _gpus(self, data: pd.DataFrame) -> pd.Series:
        """GPUs each job needs: a fraction below one if ``fractional``."""
        if not self.fractional:
            return data["gpus_required"]
        return data["gpu_fraction"].fillna(data["gpus_required"])

    def offered_load(self, total_gpus: float) -> float:
        """GPU demand arriving per time unit / GPUs available, as in WorkloadConfig."""
        return self.mean_rate * self.mean_gpu_demand / total_gpus

    def with_load(self, load: float, total_gpus: float) -> "TraceWorkload":
        """A copy replayed at the arrival rate that gives offered load ``load``."""
        if load <= 0:
            raise ValueError(f"load must be > 0, got {load}")
        return replace(self, arrival_rate=load * total_gpus / self.mean_gpu_demand)

    def requirements(self) -> Set[Tuple[float, Tuple[str, ...]]]:
        """
        Every (GPUs, accepted GPU types) pair in the whole trace; () means any
        type. GPUs below 1 are a fraction of one GPU.
        """
        data = self.table.data
        types = data["gpu_types"] if "gpu_types" in data else [None] * len(data)
        return {(g if g < 1 else int(g), t or ()) for g, t in zip(self._gpus(data), types)}

    def describe(self) -> str:
        table = self.table
        skipped = sum(table.skipped.values())
        return (f"trace {os.path.basename(self.path)}: {len(table):,} jobs"
                + (f" ({skipped:,} rows skipped)" if skipped else "")
                + (f", windows of {self.n_jobs:,}" if self.n_jobs else ""))

    def generate(self) -> List[Job]:
        """Jobs for one run: the window shifted to start at 0, then scaled."""
        w = self.window()
        arrivals = (w["arrival_time"].to_numpy(dtype=float) - w["arrival_time"].iloc[0])
        arrivals = arrivals * self.time_scale
        if self.arrival_rate is not None:
            recorded = self.recorded_rate
            if math.isinf(recorded):
                raise ValueError("Can't rescale arrivals: every job in the window arrives "
                                 "at the same time")
            arrivals = arrivals * (recorded / self.arrival_rate)
        scale = self.time_scale
        durations = w["duration"].to_numpy(dtype=float) * scale
        n = len(w)

        def col(name: str) -> list:
            return w[name].tolist() if name in w else [None] * n

        fractions = (w["gpu_fraction"].tolist() if self.fractional else [None] * n)
        jobs: List[Job] = []
        for (job_id, arr, dur, gpus, fraction, tenant, prio, max_wait, slack, est, types,
             tier) in zip(w["job_id"].tolist(), arrivals.tolist(), durations.tolist(),
                          w["gpus_required"].tolist(), fractions, col("tenant_id"),
                          col("priority"), col("max_wait"), col("deadline"),
                          col("estimated_duration"), col("gpu_types"), col("tier")):
            max_wait, slack, est = _opt(max_wait), _opt(slack), _opt(est)
            job = Job(
                job_id=job_id,
                arrival_time=arr,
                duration=dur,
                gpus_required=int(gpus),
                gpu_fraction=_opt(fraction),
                tenant_id=tenant if isinstance(tenant, str) and tenant else "unknown",
                priority=int(prio or 0),
                max_wait=None if max_wait is None else max_wait * scale,
                deadline=None if slack is None else arr + slack * scale,
                estimated_duration=None if est is None else est * scale,
                allowed_gpu_types=types,
            )
            if isinstance(tier, str):
                apply_tier(job, SERVICE_TIERS[tier])
            jobs.append(job)
        return jobs
