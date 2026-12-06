# GDaaS Simulator

> **GPU-as-a-Service Discrete-Event Simulator** — a research-grade framework for studying GPU cluster scheduling, multi-tenant fairness, SLA enforcement, and utilization tradeoffs.

Built in Python 3.10+ with **no simulation framework dependencies** — just a heap-based event loop, pluggable schedulers, and clean metrics collection.

---

## Architecture

```
                          +------------------+
         Job arrivals --> |   SimEngine      |  <-- discrete-event heap
                          |  (engine.py)     |
                          +--------+---------+
                                   |
               +-------------------+-------------------+
               |                   |                   |
       +-------v------+   +--------v-----+   +---------v------+
       |  Scheduler   |   |  GPUCluster  |   | MetricsCollect |
       |  (pluggable) |   | (allocate /  |   | (wait, util,   |
       |  7 algorithms|   |  release)    |   |  fairness, SLA)|
       +--------------+   +--------------+   +----------------+
               |
    +----------+----------+----------+-----------+-----------+----------+
    |          |          |          |           |           |          |
  FIFO       SJF      FairShare    EDF       Priority  RoundRobin  EASYBackfill
```

**Event loop:** arrivals and completions are pushed onto a `heapq`. At each tick the engine pops the earliest event, calls the scheduler's `pick_next()`, allocates GPUs, and schedules the finish event. No external framework (SimPy, etc.) is used.

**No silent failures:** the engine rejects jobs that could never fit on the cluster, and raises `SimulationStallError` if a run ends with jobs still unfinished. Runs cut short with `end_time` report their unfinished jobs instead of dropping them.

`gdaas_sim.runner` is the one place that turns a scheduler, a cluster size and a workload into a row of results. The CLI, the dashboard and the tests all use it.

---

## Scheduling Algorithms

| Algorithm | Key Property | Complexity |
|-----------|-------------|------------|
| **FIFO** | Arrival order; blocks on head-of-queue | O(1) |
| **SJF** | Shortest expected duration first, non-preemptive | O(log n) heap |
| **Fair Share** | Tenant with the fewest GPUs currently running served first | O(n) scan, O(1) remove |
| **EDF** | Earliest absolute deadline first | O(log n) heap |
| **Priority** | User-assigned integer priority, FIFO tiebreak | O(log n) heap |
| **Round Robin** | Per-tenant turn-taking, FIFO within tenant | O(n) worst case |
| **EASY Backfill** | SLURM-style pivot reservation + backfill window | O(n log n) |

### EASY Backfill

The algorithm used by **SLURM** — the dominant scheduler on Top500 supercomputers. It works in two phases:

1. **Pivot reservation** — the head-of-queue job (`queue[0]`) gets a guaranteed start time called the *shadow time*, computed by summing freed GPUs from running jobs until the pivot's requirement is met.
2. **Backfill** — remaining queued jobs can run *now* if they (a) fit the currently available GPUs and (b) finish before the shadow time, so they never delay the pivot.

This allows small jobs to fill GPU gaps without starving large jobs, improving utilization significantly under mixed workloads.

**Current limitations** (see [ROADMAP.md](ROADMAP.md), Phase 2): only the rule above is implemented. Full EASY also lets a job run past the shadow time if it only uses GPUs the pivot won't need. Jobs are also scheduled on their exact runtimes, while real schedulers only have user estimates.

---

## Quick Start

### Install

Requires Python 3.10+.

```bash
git clone <repo-url>
cd GPU-as-a-service-DGaaS-simulator

# Core + CLI
pip install -e ".[dev]"

# Core + CLI + dashboard
pip install -e ".[dev,dashboard]"
```

### Run the experiment CLI

```bash
# Default sweep: 7 schedulers x 4 load points x 3 seeds = 84 runs
python experiments/run_experiment.py

# Custom sweep by offered load
python experiments/run_experiment.py --total_gpus 32 --seeds 1 2 3 4 5 --loads 0.6 0.8 0.95

# Or by raw arrival rate (jobs per time unit)
python experiments/run_experiment.py --arrival_rates 0.2 0.5

# Using a YAML config file (also sets workload parameters)
python experiments/run_experiment.py --config experiments/config_default.yaml
```

Load is given as **offered load ρ**: the GPU demand arriving per time unit divided by the GPUs in the cluster (`arrival_rate × mean duration × mean GPUs per job / total_gpus`). Keep it below 1.0. Above that the queue grows without bound and results depend on `n_jobs` more than on the scheduler. Below about 0.7 the cluster is rarely full, so every scheduler looks alike.

Outputs a `results.csv` and eight PNG plots (one per metric, against load) to `experiments/out/`. Config files are checked strictly: an unknown key or invalid value stops the run.

### Launch the interactive dashboard

```bash
streamlit run dashboard/app.py
```

Adjust cluster size, offered load, tenants and schedulers in the sidebar — the dashboard re-runs the simulation live and shows:
- Metric cards + bar charts (slowdown, wait time, max wait, utilization, SLA violations)
- Plotly Gantt chart of up to 200 jobs, colored by tenant
- Jain fairness index over per-tenant slowdown, per-tenant slowdown and GPU time
- Per-job records with CSV download

### Run the test suite

```bash
pytest
```

The suite includes a golden-results test (`tests/test_golden.py`) that pins every scheduler's headline metrics for one fixed configuration. If you change scheduling or metric behaviour on purpose, regenerate it with `python tests/test_golden.py --update` and review the diff. CI runs lint and tests on Python 3.10–3.12.

### Use the Python API

```python
from gdaas_sim import WorkloadConfig, run_one

# 500 jobs at 85% offered load on a 16-GPU cluster
workload = WorkloadConfig(n_jobs=500, seed=42).with_load(0.85, total_gpus=16)

result = run_one("backfill", total_gpus=16, workload=workload)
s = result.summary

print(f"Utilization  : {s['utilization']:.1%}")
print(f"Avg wait     : {s['avg_wait']:.1f} time units")
print(f"Avg slowdown : {s['avg_slowdown']:.2f}")
print(f"Jain index   : {s['jain_slowdown']:.4f}")
```

Scheduler names are the keys of `gdaas_sim.SCHEDULERS`: `fifo`, `sjf`, `fair`, `edf`, `priority`, `rr`, `backfill`. For lower-level control, build the pieces yourself:

```python
from gdaas_sim import (
    EASYBackfillScheduler, GPUCluster, MetricsCollector, SimEngine, generate_synthetic,
)

jobs = generate_synthetic(workload)
metrics = MetricsCollector()
engine = SimEngine()
engine.run(jobs=jobs, cluster=GPUCluster(total_gpus=16),
           scheduler=EASYBackfillScheduler(), metrics=metrics)
print(metrics.busy_gpu_time / (16 * engine.time))
```

---

## Metrics

| Metric | Formula / Description |
|--------|-----------------------|
| **GPU Utilization** | `busy_gpu_time / (total_gpus * sim_duration)` |
| **Avg / P50 / P95 / P99 Wait** | Queue wait time distribution across finished jobs |
| **Max Wait** | Longest wait, including jobs still queued at an `end_time` cutoff. Surfaces starvation |
| **Avg Turnaround** | `finish_time - arrival_time` averaged over all jobs |
| **Bounded Slowdown** | `max(1, turnaround / max(runtime, tau))`, tau = 1 time unit. 1.0 = the job never waited |
| **SLA Wait Violations** | Count of jobs where `wait_time > job.max_wait` |
| **SLA Deadline Violations** | Count of jobs where `finish_time > job.deadline` |
| **Jain's Fairness Index (`jain_slowdown`)** | `(sum xi)^2 / (n * sum xi^2)` over each tenant's mean slowdown; 1.0 = every tenant slowed down equally |
| **Jobs Unfinished** | Jobs that arrived but hadn't finished when an `end_time` cutoff was reached |

Utilization is computed as a continuous-time integral: `MetricsCollector` tracks the currently-busy GPU count and integrates it incrementally at every job start/finish event, giving an exact result regardless of job overlap patterns.

**Reading the metrics:**
- Below saturation, utilization equals the offered load for any scheduler that never leaves GPUs idle while work is queued. It only separates schedulers near or above ρ ≈ 0.9. Slowdown and wait show the differences much earlier.
- The older `jain_gpu_time` index (Jain over each tenant's total GPU time) is still in the CSV, but it isn't a fairness measure: once every job finishes, each tenant's GPU time is fixed by the workload, so it is identical for every scheduler.

---

## Project Structure

```
GPU-as-a-service-DGaaS-simulator/
├── src/gdaas_sim/
│   ├── __init__.py              # Public API + __version__
│   ├── runner.py                # SCHEDULERS registry, run_one(), summarize()
│   ├── config.py                # ExperimentConfig (strict YAML loader, sweep builder)
│   ├── sim/
│   │   └── engine.py            # SimEngine, Job, Event, SimulationStallError
│   ├── cluster/
│   │   └── cluster.py           # GPUCluster (allocate / release)
│   ├── scheduler/
│   │   ├── base.py              # SchedulerBase ABC
│   │   ├── fifo.py              # FIFOScheduler
│   │   ├── sjf.py               # SJFScheduler
│   │   ├── fair_share.py        # TenantFairScheduler
│   │   ├── edf.py               # EDFScheduler
│   │   ├── priority.py          # PriorityScheduler
│   │   ├── round_robin.py       # RoundRobinScheduler
│   │   └── backfill.py          # EASYBackfillScheduler (SLURM-style)
│   ├── metrics/
│   │   └── collector.py         # MetricsCollector (utilization, wait, slowdown, fairness)
│   └── workloads/
│       └── synthetic.py         # WorkloadConfig (incl. offered load), generate_synthetic()
│
├── tests/
│   ├── conftest.py              # Shared fixtures
│   ├── test_engine.py           # Incl. validation, stall detection, end_time cutoffs
│   ├── test_cluster.py
│   ├── test_metrics.py          # Incl. regression tests for duplicate-append bug
│   ├── test_workloads.py
│   ├── test_config.py
│   ├── test_runner.py           # Shared runner + CLI end-to-end
│   ├── test_dashboard.py        # Headless Streamlit smoke tests
│   ├── test_integration.py      # End-to-end: all 7 schedulers
│   ├── test_golden.py           # Pinned headline metrics (golden/summary.json)
│   └── test_schedulers/         # One file per scheduler
│
├── experiments/
│   ├── run_experiment.py        # Rich CLI sweep runner
│   ├── config_default.yaml      # Default experiment config
│   └── out/                     # Generated CSVs + PNGs (git-ignored)
│
├── dashboard/
│   └── app.py                   # Streamlit + Plotly interactive dashboard
│
├── .github/workflows/ci.yml     # Lint + tests on Python 3.10-3.12
├── ROADMAP.md                   # Plan to v1.0
└── pyproject.toml               # Optional [dev] and [dashboard] extras
```

---

## Bug Fixes

### v0.2.0

Four correctness bugs were found and fixed in the original codebase:

| # | File | Bug | Fix |
|---|------|-----|-----|
| 1 | `metrics/collector.py` | `wait_times` and `turnaround_times` appended **twice** per job, doubling all statistics | Removed duplicate unconditional appends; values recorded once inside SLA-check block |
| 2 | `scheduler/sjf.py` | `pick_next()` discarded the original `seq` key on re-insert, inflating `_seq` and corrupting priority order | Preserve full `(dur, seq, job)` tuple; never call `self._seq += 1` during restore |
| 3 | `scheduler/fair_share.py` | `self._waiting.remove(chosen)` performed O(n) linear scan on every dispatch | Changed `_waiting` from `List[Job]` to `Dict[str, Job]`; deletion is now O(1) |
| 4 | `metrics/collector.py` | GPU utilization always reported **0.0** — integration only ran at `finalize()` when all GPUs already idle | Added `_current_busy_gpus` counter; `_record_interval()` integrates incrementally at every start/finish event |

### Since v0.2.0

These change the reported numbers, so results from earlier versions are not comparable.

| # | Where | Bug | Fix |
|---|-------|-----|-----|
| 5 | `workloads/synthetic.py` | `duration_mean` set the lognormal **median**; the actual mean was ~36% higher | Solve for `mu` so `duration_mean` is the mean |
| 6 | `metrics/collector.py` | Jain index over per-tenant GPU time is fixed by the workload, so it was identical for every scheduler | Primary fairness metric is now Jain over per-tenant mean slowdown |
| 7 | `sim/engine.py` | A job needing more GPUs than the cluster has silently deadlocked the queue | Rejected up front; stalls raise `SimulationStallError` |
| 8 | `sim/engine.py` | `end_time` cutoffs dropped still-waiting jobs from the stats | Reported as `jobs_unfinished`, and their waits count toward `max_wait` |
| 9 | experiments | Default sweep mixed ~31% load with ~140% overload | Sweep by offered load: 0.5, 0.7, 0.85, 0.95 |
| 10 | CLI / dashboard | Each computed metrics separately (P95 differed) and a bad config was silently ignored | Shared `runner.py`; strict config validation |

---

## Roadmap

See [ROADMAP.md](ROADMAP.md) for the full plan to v1.0. Highlights still to come: preemption, a complete EASY Backfill with runtime estimates, node topology and heterogeneous GPU types, a cost model, and trace replay.
