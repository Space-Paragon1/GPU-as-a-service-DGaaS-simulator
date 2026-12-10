# Methodology

This page states what the simulator models, what it leaves out, and exactly how every reported metric is computed. Read it before relying on any number the simulator produces.

## What is simulated

A GPU-as-a-Service provider runs a cluster of GPU nodes shared by several tenants. Tenants submit jobs over time; each job needs some GPUs for some time. A scheduler decides which waiting job starts next and where, and may evict running jobs. The simulator replays this as a discrete-event simulation and measures waiting, slowdown, utilization, fairness, SLA compliance and cost.

It doesn't model anything below the job level: no network, storage, data locality, GPU interconnect or interference between jobs sharing a node. A job's runtime depends only on its own work and the speed of the GPU type it runs on.

## Time and units

Time is continuous and has no fixed unit. Synthetic workloads use a mean job duration of 10 time units by default, so a unit can be read as "a tenth of a typical job". Traces keep their own unit, optionally scaled with `time_scale` (e.g. seconds to minutes). Every time-valued metric (waits, turnaround, deadlines, SLAs, costs per time) is in the same unit as the workload.

## The engine

- **Events.** There are two event kinds: a job *arrives*, and a job *finishes*. They sit in a binary heap ordered by time, then by the order in which they were scheduled. All arrivals are scheduled before the run starts, so at equal times arrivals are processed before finishes.
- **Dispatch.** After every event the engine asks the scheduler for jobs to start (`pick_next`), starting each one, until the scheduler returns none. It then asks the scheduler which running jobs to preempt (`plan_preemption`). If any are named, it evicts them and dispatches again, and repeats until nothing changes. A scheduler that preempts without then starting a job is an error.
- **Starting a job** allocates its GPUs on one node and schedules its finish at `now + overhead + remaining work / speed`. `overhead` is `restart_overhead` if the job was preempted before, else 0.
- **Preemption.** An evicted job releases its GPUs, rejoins the queue, and its pending finish event is invalidated by a per-job generation counter. In `checkpoint` mode it keeps its progress (work done = time run × GPU speed). In `kill` mode it starts over. Restart overhead, and progress lost in kill mode, count as wasted GPU-time.
- **Validation.** A job that could never run (more GPUs than any node it accepts, or than its tenant's quota) is rejected before the run starts. If the event heap empties while jobs are unfinished, the run raises `SimulationStallError` instead of reporting partial results.
- **Cutoffs.** With `end_time`, the run stops at that time. Jobs that arrived but didn't finish are counted as `jobs_unfinished`, and their waits so far count toward `max_wait`.
- **Determinism.** A run is a pure function of its inputs: the same workload, cluster, scheduler and settings give identical results, whatever the number of worker processes in a sweep.

## The cluster

- **Nodes.** The cluster is a list of nodes, each with a number of GPUs of one type. `total_gpus=16` means one 16-GPU node.
- **Gang placement.** All of a job's GPUs must be on one node. A job can't span nodes, so free GPUs scattered across nodes don't help a wide job (fragmentation). Real multi-node jobs aren't modelled.
- **Placement policy.** When the scheduler doesn't choose a node, the cluster picks one where the job fits. `best_fit` (the default) picks the node with the fewest GPUs left over, `first_fit` the first in order, and `worst_fit` the one with the most left over. With MIG nodes, nodes with smaller devices come first, and the policy orders nodes with the same device size.
- **GPU types.** Each type has a speed and a price. Durations are measured on a speed-1.0 GPU; a job runs for `duration / speed`. The same speed applies to every job, so there's no per-model speedup. The default speeds and prices are illustrative relative values, not benchmarks or list prices. A job may restrict which types it accepts.
- **Quotas.** A tenant's quota caps the GPUs its running jobs may hold at once. A job that would exceed it waits even if GPUs are free. Schedulers pass over it rather than blocking other tenants.
- **MIG.** A node group's GPUs can be split into MIG instances of one profile (`1g` to `7g`, out of 7 compute slices). The split is static, as when it is set per node pool; real MIG can be repartitioned, but only on an idle GPU. A job that needs part of a GPU (`gpu_fraction`) runs on an instance with at least that share of the GPU's compute, at full speed, or takes a whole GPU. GPU memory isn't modelled, and jobs needing whole GPUs never use instances. Otherwise a GPU runs at most one job: time-slicing and MPS sharing aren't modelled. A trace's fractional requests are rounded up unless `fractional: true` keeps those below one GPU.
- **Counting GPUs.** `total_gpus`, utilization, cost and the fair-share gap count physical GPUs, so a job on an instance holds the instance's share of a GPU, and a small job on a whole GPU holds all of it. Offered load and work done count the share each job needs. Quotas, and the free-GPU count schedulers see, count each instance as one GPU.

## Workloads

### Synthetic (`WorkloadConfig`)

Every random draw comes from NumPy's `default_rng(seed)`, so a seed fully determines the jobs.

| Attribute | Distribution |
|-----------|--------------|
| Arrivals | Poisson at `arrival_rate` by default. `diurnal`: a sinusoidal rate, generated by thinning. `bursty`: a two-state Markov-modulated Poisson process. Every pattern has the same long-run mean rate, and patterns draw from a separate random stream, so the other attributes match the Poisson workload with the same seed |
| Duration | Lognormal with mean `duration_mean` (default 10) and log-space σ `duration_sigma` (default 0.8): μ = ln(mean) − σ²/2 |
| GPUs | Uniform over `gpu_req_choices` (default 1, 1, 1, 2, 2, 4: mean 1.83). A value below 1 is a job needing that share of one GPU |
| Tenant | Uniform over `n_tenants`, or weighted by `tenant_mix` |
| Interactive | With probability `interactive_frac` (0.25): wait SLA `interactive_max_wait` (5) and deadline arrival + `interactive_deadline_slack` (20). Batch jobs have neither by default |
| Priority | Uniform integer in [0, `priority_levels`) |
| Runtime estimate | duration × U(1, `estimate_factor`); exact by default |
| Accepted GPU types | Uniform over `gpu_type_choices`; any type by default |
| Service tier | Per tenant, from `tenant_tiers`. It overrides the job's priority and wait SLA and sets its price multiplier and preemptibility |

### Traces (`TraceWorkload`)

A trace is a CSV with one row per job. Rows with a missing arrival, duration or GPU count, a duration ≤ 0, or no GPUs are dropped and counted. Each seed replays a window of `n_jobs` consecutive jobs, shifted to start at 0. Without a load target, jobs arrive as recorded. With one, every gap between arrivals is scaled by the same factor; durations aren't changed. A trace's GPU counts and durations are taken as measured on speed-1.0 GPUs.

### Offered load

Load points are given as offered load ρ: the GPU demand arriving per time unit divided by the cluster's capacity,

ρ = arrival rate × E[duration × GPUs] / capacity,

with capacity in speed-1.0 GPUs (Σ physical GPUs × speed). For synthetic jobs, E[duration × GPUs] = `duration_mean` × mean of `gpu_req_choices`, since the two are drawn independently. A job needing part of a GPU counts as that part, so on whole GPUs, where it holds a whole one, the cluster is busier than ρ. For a trace window it is the window's sample mean. ρ < 1 is needed for a stable queue; above it, waits grow with the length of the run rather than with the scheduler.

## Metrics

"Finished jobs" means jobs that completed within the run. Wait is measured to a job's **first** start. Time a preempted job then spends waiting again shows up in turnaround and slowdown, not in wait.

**Warm-up.** With `warmup_jobs: N` (or `--warmup_jobs N`), measurement starts when job N + 1 arrives, at `warmup_time`. Jobs that arrived earlier are left out of every job statistic: waits, turnaround, slowdown, SLA violations, per-tenant fairness and per-tier metrics. Utilization, useful utilization and the fair-share gap cover only [`warmup_time`, end], and preemptions and wasted GPU-time count only events after it. The run counts (`jobs_arrived`, `jobs_finished`, `jobs_unfinished`) and the cost totals (`billed_cost`, `capacity_cost`, `cost_per_work`) still cover the whole run: a job's cost and work can't be split cleanly at the cutoff. `warmup_jobs` in the summary is how many jobs were left out. It can be fewer than N if other jobs arrive at the same instant as job N + 1, since those are all measured.

| Metric | Definition |
|--------|------------|
| `utilization` | Busy GPU-time / (total GPUs × run length). Busy GPU-time integrates the number of GPUs held by running jobs, including restart overhead. Run length is the time of the last event (or `end_time`) |
| `useful_utilization` | (Busy GPU-time − wasted GPU-time) / (total GPUs × run length) |
| `avg_wait`, `p50/p95/p99_wait` | Mean and percentiles (linear interpolation, `numpy.percentile`) of first start − arrival over finished jobs |
| `max_wait` | Largest wait, including jobs unfinished at a cutoff (their wait so far, a lower bound) |
| `avg_turnaround` | Mean of finish − arrival over finished jobs |
| `avg_slowdown`, `p95_slowdown` | Bounded slowdown per finished job, max(1, turnaround / max(duration, τ)) with τ = 1 time unit, then the mean or 95th percentile. The duration is on a speed-1.0 GPU, so a job on a slower type has slowdown above 1 even without waiting |
| `sla_wait_violations` | Finished jobs whose wait exceeded their `max_wait` |
| `sla_deadline_violations` | Finished jobs that finished after their `deadline` |
| `jain_slowdown` | Jain's index (Σx)² / (n Σx²) over each tenant's mean bounded slowdown. 1 = every tenant slowed down equally |
| `fair_share_gap` | Measured only while at least one job is waiting. At each moment, each tenant's demand is the GPUs of its running and waiting jobs, capped at its quota. A weighted max-min fair split of the cluster's GPUs over those demands gives each tenant's entitlement. The gap is Σ max(0, entitlement − GPUs held). The metric is the time integral of the gap divided by (total GPUs × time with jobs waiting): the average fraction of the cluster tenants were owed but didn't get. 0 = always fair |
| `jain_gpu_time` | Jain's index over each tenant's total GPU-time. Kept for comparison only: once every job finishes it is fixed by the workload, so it doesn't depend on the scheduler |
| `preemptions` | Number of evictions |
| `wasted_gpu_time` | GPU-time spent on restart overhead, plus progress lost in kill mode |
| `billed_cost` | Σ over each run segment of GPU-time held × the GPU type's price × the job's tier multiplier. Overhead and redone work are billed. Segments still running at a cutoff are billed up to the cutoff |
| `capacity_cost` | Σ over nodes of GPUs × price × run length: the fleet's cost, busy or idle |
| `cost_per_work` | `capacity_cost` / work delivered, where work is Σ duration × GPUs of finished jobs (speed-1.0 GPU-time). On a uniform cluster at price 1 this is 1 / utilization of finished work |
| `avg_job_cost` | Mean bill of finished jobs |
| `tier_<name>_*` | Count, mean and p95 wait, wait-SLA violations, preemptions and billed cost of each service tier's jobs |
| `jobs_unfinished` | Jobs that had arrived but not finished at an `end_time` cutoff |
| `load` | The run's offered load ρ, as defined above |

Utilization and fairness metrics need care:

- Below saturation, every work-conserving scheduler reaches utilization ≈ ρ, so utilization only separates schedulers near or above ρ ≈ 0.9. Wait and slowdown show differences much earlier.
- `jain_slowdown` rewards treating tenants alike, not giving them their share: FIFO scores well because it ignores tenants entirely. `fair_share_gap` measures shares. The two can disagree, and both are reported for that reason.

## Statistics

Each seed is an independent replication. Sweeps report, per scheduler and load point, the mean over seeds and a 95% confidence interval from Student's t with n − 1 degrees of freedom: mean ± t · s / √n. The default is five seeds.

Two caveats apply to every result:

- **Runs are finite and start empty.** By default nothing is removed from the start, when the empty cluster makes waits shorter than in steady state; set `warmup_jobs` to leave the first arrivals out (see [Metrics](#metrics)). At load 0.9 on 16 GPUs, leaving out the first 100 of 400 jobs raised FIFO's average wait in 22 of 30 seeds. Each run also ends when the last job finishes, including a drain period after the last arrival, which no setting removes. With heavy-tailed durations (the PAI trace), the drain can be long, so measured utilization falls below ρ. Compare schedulers on the same workloads rather than reading such values as steady-state.
- **Waits near saturation are highly variable.** At ρ = 0.95 with 800 jobs per run, FIFO's mean wait is 13.4 ± 6.7. Only differences larger than the intervals should be read as real; add seeds or jobs to narrow them.

## Schedulers see estimates, not durations

Policies that plan ahead (SJF, EASY Backfill and Conservative Backfill) rank and reserve using `Job.runtime_estimate`, the runtime the user asked for. The engine always runs the true duration. With `estimate_factor` = 1 (the default) the two are equal, which flatters those schedulers; real users overestimate, often by several times.

## How the simulator is checked

- **Golden results** (`tests/test_golden.py`) pin every scheduler's headline metrics for one configuration, so any change in behaviour shows up as a reviewed diff.
- **Conservation tests** check that busy GPU-time equals the work done plus wasted GPU-time for every preemptive scheduler and preemption mode. On mixed-GPU clusters they check that it equals Σ duration / speed × GPUs.
- **Equivalence checks.** The speed-ups in v0.6.0 were checked to give identical summaries to the previous code across 45 runs covering nodes, GPU types, tiers, quotas, starvation thresholds and preemption.
- **The Alibaba PAI trace.** The trace loader reproduces the trace's job count, duration distribution and recorded load exactly. Replayed at the recorded load on a cluster of the trace's size, no job waits, which matches the trace. The trace records no queueing delay, so it can't check predicted waits. See the README.

## Known limitations

- Jobs can't span nodes. MIG splits are fixed for a run and one profile per node; GPU sharing by time-slicing isn't modelled.
- No job failures, node failures, maintenance or elastic resizing.
- Checkpoints cost only `restart_overhead`; checkpointing doesn't slow the job down while it runs.
- GPU speed is the same factor for every job, with no memory limits or per-model speedups.
- Prices, tiers and their terms are illustrative.
- Trace jobs keep their recorded durations, measured on whatever GPUs the original cluster used.
