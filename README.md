# GDaaS Simulator

> **GPU-as-a-Service Discrete-Event Simulator** — a research-grade framework for studying GPU cluster scheduling, multi-tenant fairness, SLA enforcement, cost, and utilization tradeoffs on clusters of typed GPU nodes.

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
       |  (pluggable) |   | (nodes, GPU  |   | (wait, util,   |
       |  9 variants  |   |  types,      |   |  fairness, SLA,|
       |              |   |  placement,  |   |  cost, tiers)  |
       |              |   |  quotas)     |   |                |
       +--------------+   +--------------+   +----------------+
               |
    +----------+----------+----------+-----------+-----------+----------+
    |          |          |          |           |           |          |
  FIFO       SJF      FairShare    EDF       Priority  RoundRobin  EASYBackfill
                                  (+ preemptive)  (+ preemptive)
```

**Event loop:** arrivals and completions are pushed onto a `heapq`. At each tick the engine pops the earliest event, calls the scheduler's `pick_next()`, allocates GPUs, and schedules the finish event. No external framework (SimPy, etc.) is used.

**Preemption:** after dispatching, the engine asks the scheduler's `plan_preemption()` for running jobs to evict. Evicted jobs release their GPUs and rejoin the queue; their pending finish events are invalidated with a per-job generation counter. In `checkpoint` mode (default) a job keeps its progress; in `kill` mode it starts over. An optional `restart_overhead` is charged each time a job resumes. Overhead and lost progress are reported as wasted GPU-time.

**Cluster:** a set of nodes, each with GPUs of one type. A job's GPUs must all be on one node (gang placement), so free GPUs spread across nodes don't help a wide job. `GPUCluster(total_gpus=16)` is a single node and behaves like a plain pool of GPUs. See [The service layer](#the-service-layer).

**No silent failures:** the engine rejects jobs that could never fit on the cluster, and raises `SimulationStallError` if a run ends with jobs still unfinished. Runs cut short with `end_time` report their unfinished jobs instead of dropping them.

`gdaas_sim.runner` is the one place that turns a scheduler, a cluster size and a workload into a row of results. The CLI, the dashboard and the tests all use it.

---

## Scheduling Algorithms

| Name (`SCHEDULERS` key) | Key Property | Options |
|-----------|-------------|------------|
| **FIFO** (`fifo`) | Arrival order; blocks on head-of-queue | |
| **SJF** (`sjf`) | Shortest runtime *estimate* first, non-preemptive | `starvation_threshold` |
| **Fair Share** (`fair`) | Tenant with the lowest usage relative to its share weight served first | `half_life`, `weights` |
| **EDF** (`edf`) | Earliest absolute deadline first | `starvation_threshold`, `preemptive` |
| **Priority** (`priority`) | User-assigned integer priority, FIFO tiebreak | `starvation_threshold`, `preemptive` |
| **Round Robin** (`rr`) | Per-tenant turn-taking, FIFO within tenant | |
| **EASY Backfill** (`backfill`) | SLURM-style pivot reservation + backfill on runtime estimates | |
| **Priority (preemptive)** (`priority-preempt`) | Evicts lower-priority running jobs to start a higher-priority one now | |
| **EDF (preemptive)** (`edf-preempt`) | Evicts later-deadline running jobs to start an earlier-deadline one now | |

Options are passed as `scheduler_params` (see [Configuration](#configuration)):

- **`starvation_threshold`** (SJF, EDF, Priority): skipping jobs that don't fit keeps GPUs busy but lets narrow or highly ranked jobs jump ahead of a wide one forever. Once a job has been queued this long, it is served first, and GPUs are held for it until it fits. At load 0.95, a threshold of 50 cuts SJF's max wait from 252 to 57 time units, while average slowdown rises from 1.45 to 1.58.
- **`preemptive`** (EDF, Priority): evict strictly lower-ranked running jobs, lowest first, only when that frees enough GPUs for the next job to start immediately.
- **`half_life`**, **`weights`** (Fair Share): by default usage is the GPUs a tenant has running right now. With `half_life > 0`, usage is decayed GPU-time, as in SLURM, so recent heavy users wait. `weights` maps tenant id to share weight (default 1). On these synthetic workloads the instantaneous default gives the lowest fair-share gap; decay targets fairness over long histories.

### EASY Backfill

The algorithm used by **SLURM** — the dominant scheduler on Top500 supercomputers. It works in two phases:

1. **Pivot reservation** — the head-of-queue job (`queue[0]`) gets a guaranteed start time called the *shadow time*, computed by summing freed GPUs from running jobs until the pivot's requirement is met.
2. **Backfill** — remaining queued jobs can run *now* if they fit the currently available GPUs and either (a) finish before the shadow time, or (b) need no more than the *extra* GPUs, the ones still free at the shadow time after the pivot starts. Either way they never delay the pivot.

This allows small jobs to fill GPU gaps without starving large jobs, improving utilization significantly under mixed workloads.

Planning uses each job's **runtime estimate** (`Job.estimated_duration`), never its true duration, because a real scheduler only knows the time users requested. Set `WorkloadConfig.estimate_factor` (e.g. 3.0) to generate overestimates, as real users make; the default of 1.0 gives exact estimates.

On a multi-node cluster the reservation is on the node where the pivot can start soonest. Jobs backfill freely onto the other nodes, and onto the reserved node under the two rules above.

---

## The service layer

These features make the simulator about GPU-as-a-*Service*: what a provider runs, how tenants share it, and what it costs.

### Nodes, GPU types and placement

```yaml
cluster:
  nodes:
    - {type: H100, nodes: 2, gpus_per_node: 8}
    - {type: L4, nodes: 4, gpus_per_node: 4}
  placement: best_fit        # or first_fit, worst_fit
```

| GPU type | Speed | Price per GPU per time unit |
|----------|-------|-----------------------------|
| `gpu` (default) | 1.0 | 1.0 |
| `A100` | 1.0 | 1.0 |
| `H100` | 2.0 | 1.8 |
| `L4` | 0.35 | 0.25 |

The figures are illustrative relative values, not benchmarks or list prices; override or add types with `cluster.gpu_types`. Job durations are measured on a speed-1.0 GPU, and a job on an H100 finishes in half the time. Jobs can be limited to certain types with `workload.gpu_type_choices`, e.g. `[[], [H100], [H100, A100]]` (an empty list means any type). Offered load is measured against the cluster's capacity in speed-1.0 GPUs.

**Fragmentation matters.** At load 0.85, splitting 16 GPUs into 4 nodes of 4 raises FIFO's average wait from 3.2 to 17.6 time units: free GPUs end up scattered across nodes, and the head job blocks the queue. EASY Backfill barely notices (2.6 → 2.8), because it fills those scattered GPUs with small jobs. Best-fit placement, which packs nodes and keeps whole nodes free for wide jobs, gave a lower average wait than worst-fit for every scheduler and node layout tested.

### Service tiers

Each tenant can subscribe to a tier with `workload.tenant_tiers`, e.g. `{tenant_0: gold, tenant_1: silver, tenant_2: spot}`. Its jobs take the tier's terms:

| Tier | Priority | Wait SLA | Price | Preemptible |
|------|----------|----------|-------|-------------|
| `gold` | 3 | 2 time units | 2.0× | no |
| `silver` | 2 | 10 time units | 1.0× | no |
| `bronze` | 1 | best effort | 0.7× | no |
| `spot` | 0 | best effort | 0.3× | **yes** |

Preemptive schedulers only ever evict preemptible jobs, so gold, silver and bronze jobs are never preempted. With **Priority (preemptive)** the tiers behave like an on-demand/spot cloud offering. At load 0.9 with one gold, one silver and one spot tenant, it cuts gold's average wait from 5.1 (FIFO) to 0.34 and its SLA misses from 169 to 14 per run. The spot jobs absorb about 385 preemptions per run, and their average wait (4.7) stays close to FIFO's (5.0). Summaries report `tier_<name>_jobs`, `_avg_wait`, `_p95_wait`, `_sla_wait_violations`, `_preemptions` and `_billed_cost` for each tier in use.

### Quotas

`cluster.quotas` caps the GPUs a tenant may hold at once, e.g. `{tenant_0: 8}`. A job over its tenant's quota waits even if GPUs are free. It doesn't block other tenants: as in SLURM, FIFO and EASY Backfill pass over a quota-held job, and no GPUs are held or preempted for it. With one tenant submitting 70% of the work at load 0.95, a quota of 8 GPUs on it keeps the light tenants' average wait near 2 time units under FIFO, against about 12 without the quota. The heavy tenant now waits about 97 time units and utilization falls to 0.70, because its quota is below its demand.

### Cost

Jobs are billed for the GPU-time they hold, at their GPU type's price times their tier's multiplier. Restart overhead and work redone after preemption are billed too. The summary reports `billed_cost` (what tenants pay) and `capacity_cost` (what the whole fleet costs over the run, busy or idle). It also reports `cost_per_work`, the fleet cost per unit of work delivered: on a uniform cluster that is 1 / utilization, so idle GPUs make work more expensive. `avg_job_cost` and per-tenant bills (`MetricsCollector.tenant_cost`) are also kept.

The experiment CLI plots `cost_tradeoff.png`: cost per unit of work against average wait, one line per scheduler through the load points. For a fixed demand, running at a higher load means a smaller, cheaper cluster but longer waits. A scheduler whose line sits lower gets shorter waits for the same cost.

---

## Workloads

### Synthetic

`WorkloadConfig` generates jobs with lognormal durations, GPU counts drawn from `gpu_req_choices`, tenants (optionally skewed with `tenant_mix`), interactive jobs with wait and deadline SLAs, user runtime estimates (`estimate_factor`), and accepted GPU types and service tiers (see above).

`arrival_pattern` sets how arrivals spread over time. Every pattern keeps the same mean rate, so offered load is comparable:

| Pattern | Arrivals | FIFO avg wait at load 0.8 |
|---------|----------|---------------------------|
| `poisson` (default) | Constant rate | 5.1 |
| `diurnal` | Rate × (1 + `diurnal_amplitude` · sin(2πt / `diurnal_period`)): busy and quiet hours | 13.8 |
| `bursty` | Bursts at `burst_factor` × the quiet rate for `burst_fraction` of the time, as when a team submits a sweep | 32.2 |

### Trace replay

`TraceWorkload` replays recorded jobs from a CSV with a header row. It needs `arrival_time`, `duration` and `gpus_required` columns. Optional columns are `job_id`, `tenant_id`, `priority`, `max_wait`, `deadline`, `estimated_duration`, `gpu_types` (e.g. `H100|A100`) and `tier`. Map differently named columns with `columns`:

```yaml
trace:
  path: my_trace.csv
  columns: {arrival_time: submit_time, duration: run_time, gpus_required: num_gpus, tenant_id: user}
  time_scale: 0.0166667     # trace in seconds, simulate in minutes
  max_gpus: 8               # skip jobs wider than any node
n_jobs: 20000               # jobs per window (null = the whole trace)
seeds: [1, 2, 3, 4, 5]      # each seed replays a different window
loads: [0.7, 0.85, 0.95]    # omit to replay at the recorded rate
```

- **Cleaning:** rows with a missing or non-numeric arrival, duration or GPU count, a duration ≤ 0, or no GPUs are skipped and counted by reason. Fractional GPU counts (shared GPUs) round up, since the simulator allocates whole GPUs.
- **Windows:** a trace usually holds far more jobs than one run needs. `n_jobs` sets the window size, and seed *k* replays window *k* mod the number of windows. Each window is shifted to start at time 0.
- **Load:** without `loads` or `arrival_rates`, jobs arrive as recorded. With them, the gaps between arrivals are all scaled by one factor to reach the target offered load. That keeps the trace's own bursts and daily cycle; durations aren't changed.

The CLI's `--trace my_trace.csv` replays a CSV whose columns already have these names. From Python:

```python
from gdaas_sim import TraceWorkload, run_one

trace = TraceWorkload("my_trace.csv", columns={"tenant_id": "user"}, n_jobs=5000, seed=2)
result = run_one("backfill", total_gpus=64, workload=trace.with_load(0.9, 64))
```

### Validation against the Alibaba PAI trace

The loader was validated on the [Alibaba PAI GPU trace](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020) (`cluster-trace-gpu-v2020`): two months of a production cluster with over 6,500 GPUs on about 1,800 machines. The trace may be used for research and study, so it isn't bundled. `python -m gdaas_sim.workloads.pai` converts its job and task tables to the format above. [`experiments/config_pai.yaml`](experiments/config_pai.yaml) gives the download commands and the sweep below.

- **The job mix is reproduced exactly.** The converter keeps 714,903 completed GPU jobs from 1,219 users over 68.4 days. That count and the loaded duration percentiles match an independent pass over the raw tables. Durations are very heavy-tailed: median 650 s, mean 5,411 s, p99 69,440 s (19 hours). 77.5% of jobs need at most one GPU, often a fraction of one; 7% need more than 8.
- **The recorded load is reproduced.** The jobs offer 3,056 GPUs of demand on average, 0.47 of a 6,500-GPU cluster. Replaying all 714,903 jobs at the recorded rate on a 6,500-GPU pool takes about 27 s per scheduler. Measured utilization is 0.470, equal to the offered load, and no job waits. That is consistent with the trace, whose tables record no gap between submission and first task launch for any of these jobs. It also means the trace can check job mix and load, but not predicted waits.
- **Real jobs separate schedulers far more than synthetic ones.** For this test, jobs wider than 8 GPUs are skipped and arrivals rescaled onto 32 nodes of 8 GPUs, using five windows of 20,000 jobs. Results at load 0.95, mean ± 95% CI over the windows:

  | Scheduler | Avg wait (min) | Avg slowdown | Max wait (min) |
  |-----------|----------------|--------------|----------------|
  | FIFO | 873 ± 308 | 254 ± 86 | 2,036 |
  | SJF | 34 ± 10 | 2.3 ± 0.7 | 6,560 |
  | Fair Share | 65 ± 13 | 7.5 ± 3.7 | 6,518 |
  | EASY Backfill | 117 ± 32 | 26 ± 10 | 1,610 |

  SJF waits 25× less than FIFO here, against 3× on the default synthetic workload (13.4 ± 6.7 vs 4.0 ± 1.2 at the same load). PAI's p99 duration is 107× its median, against 6× for the synthetic lognormal, so a long job at the head of a FIFO queue blocks far more work. SJF's price is starvation: its longest wait is 4× EASY Backfill's, which keeps the lowest maximum wait. Measured utilization (0.66–0.71) is below the offered load because each window ends with its multi-day jobs draining. Compare schedulers on the same windows rather than reading utilization as absolute.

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
# Default sweep: 9 schedulers x 4 load points x 5 seeds = 180 runs (about 5 s on 8 cores)
python experiments/run_experiment.py

# Custom sweep by offered load
python experiments/run_experiment.py --total_gpus 32 --seeds 1 2 3 4 5 6 7 8 --loads 0.6 0.8 0.95

# Or by raw arrival rate (jobs per time unit)
python experiments/run_experiment.py --arrival_rates 0.2 0.5

# Using a YAML config file (also sets workload parameters)
python experiments/run_experiment.py --config experiments/config_default.yaml

# Replay a trace CSV
python experiments/run_experiment.py --trace my_trace.csv --total_gpus 64 --loads 0.7 0.9
```

Load is given as **offered load ρ**: the GPU demand arriving per time unit divided by the GPUs in the cluster (`arrival_rate × mean duration × mean GPUs per job / total_gpus`). Keep it below 1.0. Above that the queue grows without bound and results depend on `n_jobs` more than on the scheduler. Below about 0.7 the cluster is rarely full, so every scheduler looks alike.

Runs execute in parallel, one worker process per CPU by default (`--workers N`; `1` runs them one at a time). Results are identical whatever the number of workers. Each sweep writes to its own directory, `experiments/out/<YYYYmmdd-HHMMSS>[-<run_name>]/`, so no run overwrites another:

| File | Contents |
|------|----------|
| `config.yaml` | The full config with every default filled in. `--config <run dir>/config.yaml` reruns the identical sweep |
| `run.json` | Package version, git commit, Python and platform, start time, wall time, workers |
| `results.csv` | One row per simulation (scheduler × load point × seed) |
| `summary.csv` | Per scheduler and load point: the mean of each metric over seeds and its 95% CI half-width (`<metric>_ci95`) |
| `*.png` | One plot per metric against load, with 95% CI bands, plus `cost_tradeoff.png` |

Confidence intervals use Student's t over seeds, so they widen when there are few seeds. With the default five seeds of 800 jobs at load 0.95, FIFO's average wait is 13.4 ± 6.7 time units. That's wide enough that only large gaps between schedulers are meaningful; add seeds or jobs to narrow it.

### Configuration

A YAML config sets the sweep, the workload, per-scheduler options and engine settings. Every section is optional:

```yaml
total_gpus: 16
n_jobs: 800
schedulers: [fifo, sjf, fair, backfill, priority-preempt]   # default: all
seeds: [1, 2, 3, 4, 5]              # the default; results get 95% CIs over seeds
loads: [0.5, 0.7, 0.85, 0.95]       # or arrival_rates: [...]

workload:                           # any WorkloadConfig field
  n_tenants: 3
  tenant_mix: [0.7, 0.2, 0.1]       # one heavy tenant, two light ones
  estimate_factor: 3.0              # users overestimate runtimes by up to 3x
  gpu_req_choices: [1, 1, 1, 2, 2, 4]
  arrival_pattern: diurnal          # or poisson (default), bursty

scheduler_params:                   # constructor arguments per scheduler
  sjf: {starvation_threshold: 50}
  fair: {half_life: 100, weights: {tenant_0: 2.0}}

engine:                             # used when a scheduler preempts
  restart_overhead: 0.5
  preemption_mode: checkpoint       # or kill

outdir: experiments/out             # each run gets a new subdirectory
run_name: baseline                  # optional, appended to its name
workers: 4                          # optional, default one per CPU
```

Add a `cluster` section to describe nodes, GPU types, placement and quotas (it replaces `total_gpus`), and `tenant_tiers` or `gpu_type_choices` under `workload`; see [The service layer](#the-service-layer). Replace `workload` with a `trace` section to replay recorded jobs; see [Trace replay](#trace-replay).

Configs are checked strictly before anything runs: an unknown key, scheduler, scheduler option or invalid value stops the run with an error. So does a workload or trace with a job no node can hold, or a quota smaller than the largest job.

### Performance

`python benchmarks/bench.py` times every scheduler on 100,000 synthetic jobs (options: `--nodes`, `--gpus_per_node`, `--load`, `--pattern`). On an 8-core Apple Silicon laptop, every scheduler simulates 100k jobs on a 16-GPU node at load 0.9 in 3–7 s. On 64 nodes of 8 GPUs at load 0.95 they take 5–30 s, and the preemptive schedulers and EASY Backfill are slowest because they plan over nodes and running jobs. The whole 714,903-job PAI trace replays in about 27 s.

Long queues used to be the slow case, because some schedulers re-checked every queued job at each decision. Bursty arrivals on 8 × 8 GPUs at load 0.95 (100k jobs) took 80–227 s for SJF, EDF, Fair Share and EASY Backfill. Queued jobs are now grouped by placement class (GPUs, accepted types, quota tenant): a class's jobs either all fit or all don't, so only one job per class is checked. The same runs now take 3–10 s, with identical results.

### Launch the interactive dashboard

```bash
streamlit run dashboard/app.py
```

Adjust nodes, GPUs per node, GPU type, placement, offered load, tenants, service tiers, quotas and schedulers in the sidebar. The dashboard re-runs the simulation live and shows:
- Metric cards + bar charts (slowdown, wait time, max wait, utilization, SLA violations)
- Plotly Gantt chart of up to 200 jobs, by tenant or by node
- Fair-share gap and Jain index over per-tenant slowdown, per-tenant slowdown and bills
- Per-tier wait and SLA violations
- Per-job records (including node and preemptions) with CSV download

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

Scheduler names are the keys of `gdaas_sim.SCHEDULERS`: `fifo`, `sjf`, `fair`, `edf`, `priority`, `rr`, `backfill`, `priority-preempt`, `edf-preempt`. Options go in `scheduler_params` and `engine_params`:

```python
result = run_one(
    "priority-preempt", total_gpus=16, workload=workload,
    scheduler_params={"starvation_threshold": 50},
    engine_params={"restart_overhead": 0.5, "preemption_mode": "checkpoint"},
)
print(result.summary["preemptions"], result.summary["wasted_gpu_time"])
```

Describe a multi-node or mixed-GPU cluster with `cluster` (the same mapping as the YAML section):

```python
from gdaas_sim import build_cluster

spec = {"nodes": [{"type": "H100", "nodes": 2, "gpus_per_node": 8},
                  {"type": "L4", "nodes": 4, "gpus_per_node": 4}],
        "quotas": {"tenant_0": 12}}
capacity = build_cluster(spec=spec).effective_gpus   # 37.6 speed-1.0 GPUs
tiered = WorkloadConfig(n_jobs=500, seed=42,
                        tenant_tiers={"tenant_0": "gold", "tenant_2": "spot"}
                        ).with_load(0.85, capacity)
result = run_one("priority-preempt", workload=tiered, cluster=spec)
print(result.summary["tier_gold_avg_wait"], result.summary["cost_per_work"])
```

Run a whole sweep from Python, in parallel, and summarize it with confidence intervals:

```python
import pandas as pd
from gdaas_sim import ExperimentConfig
from gdaas_sim.stats import aggregate
from gdaas_sim.sweep import run_sweep

if __name__ == "__main__":  # needed in scripts: worker processes re-import them on macOS/Windows
    cfg = ExperimentConfig(total_gpus=16, schedulers=["fifo", "backfill"], loads=[0.85, 0.95])
    df = pd.DataFrame(run_sweep(cfg, workers=4))
    print(aggregate(df, ["avg_wait", "avg_slowdown"]))  # mean and *_ci95 per scheduler x load
```

For lower-level control, build the pieces yourself:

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
| **Fair-Share Gap** | While jobs are queued, the average fraction of the cluster tenants were owed under a weighted max-min fair split (capped at each tenant's demand) but didn't get. 0 = always fair |
| **Jain's Fairness Index (`jain_slowdown`)** | `(sum xi)^2 / (n * sum xi^2)` over each tenant's mean slowdown; 1.0 = every tenant slowed down equally |
| **Preemptions** | Number of times a running job was evicted |
| **Wasted GPU-Time** | GPU-time spent on restart overhead, plus progress lost in `kill` mode |
| **Useful Utilization** | Utilization excluding wasted GPU-time |
| **Jobs Unfinished** | Jobs that arrived but hadn't finished when an `end_time` cutoff was reached |
| **Billed Cost** | GPU-time held × GPU-type price × tier multiplier, summed over jobs |
| **Capacity Cost** | Σ node GPUs × price × run length: the fleet's cost, busy or idle |
| **Cost per Work** | `capacity_cost / work delivered` (speed-1.0 GPU-time of finished jobs). Lower is cheaper |
| **Avg Job Cost** | Mean bill of finished jobs |
| **Per-tier metrics** | `tier_<name>_{jobs, avg_wait, p95_wait, sla_wait_violations, preemptions, billed_cost}` when tenants have tiers |

Wait times are measured to a job's **first** start; time a preempted job spends suspended shows up in turnaround and slowdown instead. Slowdown is relative to a job's runtime on a speed-1.0 GPU, so a job on a slow GPU type has slowdown above 1 even if it never waited.

Utilization is computed as a continuous-time integral: `MetricsCollector` tracks the currently-busy GPU count and integrates it incrementally at every job start/finish event, giving an exact result regardless of job overlap patterns.

**Reading the metrics:**
- Below saturation, utilization equals the offered load for any scheduler that never leaves GPUs idle while work is queued. It only separates schedulers near or above ρ ≈ 0.9. Slowdown and wait show the differences much earlier.
- The two fairness metrics answer different questions. **Fair-share gap** asks whether each tenant got its share of the cluster while there was contention; Fair Share and Round Robin keep it low. **Jain over slowdown** asks whether every tenant's jobs were slowed down equally. FIFO scores well on that because it ignores tenants entirely, even when one tenant floods the queue. Try `tenant_mix: [0.7, 0.2, 0.1]` to see them diverge.
- The older `jain_gpu_time` index (Jain over each tenant's total GPU time) is still in the CSV, but it isn't a fairness measure: once every job finishes, each tenant's GPU time is fixed by the workload, so it is identical for every scheduler.

---

## Project Structure

```
GPU-as-a-service-DGaaS-simulator/
├── src/gdaas_sim/
│   ├── __init__.py              # Public API + __version__
│   ├── runner.py                # SCHEDULERS registry, run_one(), summarize()
│   ├── config.py                # ExperimentConfig (strict YAML loader, sweep builder, snapshots)
│   ├── sweep.py                 # Parallel sweeps, per-run output directories
│   ├── stats.py                 # Means with 95% confidence intervals over seeds
│   ├── service.py               # Service tiers (gold / silver / bronze / spot)
│   ├── sim/
│   │   └── engine.py            # SimEngine, Job, Event, SimulationStallError
│   ├── cluster/
│   │   └── cluster.py           # GPUCluster: nodes, GPU types, placement, quotas
│   ├── scheduler/
│   │   ├── base.py              # SchedulerBase ABC (incl. preemption hooks)
│   │   ├── ranked.py            # RankedScheduler: shared SJF/EDF/Priority logic
│   │   ├── fifo.py              # FIFOScheduler
│   │   ├── sjf.py               # SJFScheduler
│   │   ├── fair_share.py        # TenantFairScheduler
│   │   ├── edf.py               # EDFScheduler
│   │   ├── priority.py          # PriorityScheduler
│   │   ├── round_robin.py       # RoundRobinScheduler
│   │   └── backfill.py          # EASYBackfillScheduler (SLURM-style)
│   ├── metrics/
│   │   └── collector.py         # MetricsCollector (utilization, wait, slowdown, fairness, cost)
│   └── workloads/
│       ├── synthetic.py         # WorkloadConfig (offered load, arrival patterns), generate_synthetic()
│       ├── trace.py             # TraceWorkload, load_trace(): CSV trace replay
│       └── pai.py               # Alibaba PAI 2020 trace converter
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
│   ├── test_integration.py      # End-to-end: every scheduler
│   ├── test_golden.py           # Pinned headline metrics (golden/summary.json)
│   ├── test_preemption.py       # Engine mechanics, preemptive schedulers, GPU-time conservation
│   ├── test_topology.py         # Nodes, placement, GPU types, per-node preemption/backfill, cost
│   ├── test_service.py          # Quotas and service tiers
│   ├── test_trace.py            # Trace loader, windows, rescaling, PAI converter
│   ├── test_sweep.py            # Parallel sweeps, run directories, snapshots, CIs
│   └── test_schedulers/         # One file per scheduler
│
├── experiments/
│   ├── run_experiment.py        # Rich CLI sweep runner
│   ├── config_default.yaml      # Default experiment config
│   ├── config_pai.yaml          # Alibaba PAI trace replay
│   └── out/                     # One directory per run (git-ignored)
│
├── benchmarks/
│   └── bench.py                 # Wall time per scheduler at 100k jobs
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

See [ROADMAP.md](ROADMAP.md) for the full plan to v1.0. Done: Phases 0–4 (foundation, trustworthy metrics, scheduler fidelity including preemption, the service layer, and workloads and experiments: arrival patterns, trace replay validated on the Alibaba PAI trace, parallel sweeps with confidence intervals, and 100k-job performance). Still to come: the v1.0 release.

---

## License

[MIT](LICENSE)
