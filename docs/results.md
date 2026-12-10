# Results

What the simulator shows about scheduling a shared GPU cluster, from seven experiments. Every figure and number on this page comes from one command:

```bash
python experiments/reproduce.py
```

It runs the configs in [`experiments/results/`](../experiments/results/) and writes the figures and the summary tables (`docs/results/<experiment>.csv`, mean and 95% CI half-width for every metric) next to this page. Runs are deterministic, so rerunning gives the same numbers. The PAI experiment also needs the Alibaba trace; see [`experiments/config_pai.yaml`](../experiments/config_pai.yaml). The whole reproduction takes about 90 s on an 8-core laptop.

Each number below is a mean over seeds ± its 95% confidence interval. Waits are in simulator time units (a mean job lasts 10) except for the PAI trace, which is in minutes. Definitions of every metric are in the [methodology](methodology.md).

## 1. Below 70% load, the scheduler hardly matters; near saturation it dominates

Every scheduler on one 16-GPU node, 10 seeds of 2,000 jobs per load point ([`baseline.yaml`](../experiments/results/baseline.yaml)):

![Average wait, max wait and utilization against load for six schedulers](results/baseline.png)

| Scheduler | Avg wait, ρ = 0.5 | ρ = 0.7 | ρ = 0.85 | ρ = 0.95 | Max wait, ρ = 0.95 |
|-----------|------:|------:|------:|------:|------:|
| FIFO | 0.39 | 2.28 | 9.3 ± 2.2 | 41 ± 20 | 102 ± 36 |
| SJF | 0.23 | 1.02 | 2.9 ± 0.5 | 7.4 ± 2.2 | 815 ± 460 |
| Fair Share | 0.26 | 1.31 | 4.7 ± 1.0 | 14 ± 6 | 212 ± 65 |
| EDF | 0.25 | 1.31 | 4.6 ± 0.9 | 15 ± 6 | 226 ± 65 |
| Priority | 0.25 | 1.29 | 4.4 ± 0.9 | 16 ± 7 | 499 ± 186 |
| Round Robin | 0.32 | 1.86 | 7.3 ± 1.6 | 30 ± 15 | 137 ± 26 |
| EASY Backfill | 0.32 | 1.73 | 6.6 ± 1.5 | 23 ± 10 | **72 ± 17** |
| Conservative Backfill | 0.33 | 1.81 | 6.9 ± 1.5 | 24 ± 11 | 72 ± 18 |
| Priority (preemptive) | 0.11 | 0.64 | 2.5 ± 0.5 | 9.6 ± 4.5 | 304 ± 139 |
| EDF (preemptive) | 0.19 | 1.07 | 4.0 ± 0.8 | 13 ± 5 | 158 ± 40 |

- At half load every scheduler keeps the average wait under half a time unit. The differences only open up above about 0.85.
- **Cutting the average wait raises the worst case.** SJF has among the lowest average waits (7.4 at ρ = 0.95, a fifth of FIFO's 41), but its longest wait is 8× FIFO's. Long jobs keep getting passed over. Pass `starvation_threshold` to bound this; the [tutorial](custom-scheduler.md) shows the trade-off.
- **Only the two backfilling schedulers are better than FIFO on both counts:** about half FIFO's average wait at ρ = 0.95, and the lowest maximum waits of all ten at every load. EASY Backfill's reservation guarantees the oldest job a start time; Conservative Backfill gives every waiting job one. That costs it a little backfilling (average wait 24 vs 23 at ρ = 0.95) and gains nothing measurable on the worst case: the two maximum waits are within 2% of each other at every load, well inside the CIs.
- **Utilization barely separates them.** At ρ ≤ 0.85 every scheduler's utilization is within 0.02 of the offered load (the preemptive ones slightly above, from restart overhead). At 0.95 they span 0.92 (FIFO, SJF) to 0.96 (Priority (preemptive)), with CIs of ±0.01–0.02. Judging schedulers by utilization alone would miss nearly everything above.
- Even with 10 seeds of 2,000 jobs, FIFO's average wait at 0.95 is ±50%. Near saturation, single runs aren't evidence.

## 2. Splitting a cluster into nodes hurts FIFO, not backfilling

The same 16 GPUs as one node, or as 4 nodes of 4 where a job's GPUs must share a node, at ρ = 0.85 ([`fragmentation.yaml`](../experiments/results/fragmentation.yaml)):

![Average wait by scheduler for one node versus four nodes with best-fit and worst-fit placement](results/fragmentation.png)

| Scheduler | 1 node × 16 | 4 × 4, best fit | 4 × 4, worst fit |
|-----------|------:|------:|------:|
| FIFO | 9.3 ± 2.2 | 44 ± 22 | 47 ± 24 |
| SJF | 2.9 ± 0.5 | 5.6 ± 1.6 | 6.7 ± 1.9 |
| Fair Share | 4.7 ± 1.0 | 7.0 ± 1.4 | 8.0 ± 1.3 |
| EASY Backfill | 6.6 ± 1.5 | 6.5 ± 1.3 | 6.9 ± 1.3 |

FIFO's average wait rises about 5× on four nodes. Free GPUs end up scattered, a 4-GPU job at the head of the queue can't use them, and everything behind it waits. EASY Backfill doesn't notice the split, because it fills scattered GPUs with jobs from further back. Best-fit placement (pack nodes, keep whole nodes free) gave a lower wait than worst-fit for every scheduler, though each gap is within the CIs.

## 3. Preemptible spot capacity buys on-demand SLAs

Two 8-GPU nodes at ρ = 0.9, shared by a gold tenant (wait SLA 2), a silver one (SLA 10) and a spot one ([`tiers.yaml`](../experiments/results/tiers.yaml)):

![Average wait per service tier under FIFO, Priority and preemptive Priority](results/tiers.png)

| Scheduler | Gold wait | Gold SLA misses | Silver wait | Spot wait | Spot evictions |
|-----------|------:|------:|------:|------:|------:|
| FIFO | 38 | 576 | 38 | 38 | 0 |
| Priority | 2.3 | 178 | 5.6 | 25 | 0 |
| Priority (preemptive) | **0.58** | **57** | 1.1 | 13 | 948 |

Counts are per run of 2,000 jobs, about 670 per tenant. FIFO treats the tiers alike, so gold misses its 2-unit SLA on most jobs. Priority ordering alone cuts gold's wait 17×. Preempting spot jobs cuts it 65× and gold's SLA misses 10×, at the cost of about 950 evictions of spot jobs per run. Spot's wait falls too: FIFO holds every job behind a head job that doesn't fit, while Priority starts the best job that does. Spot pays in evictions instead. Wait is measured to a job's first start, so the time an evicted spot job spends queued again isn't in these numbers (see the [methodology](methodology.md#metrics)).

## 4. Burstiness costs as much as load

The same offered load (ρ = 0.8) arriving steadily, with a daily cycle, or in bursts ([`arrivals.yaml`](../experiments/results/arrivals.yaml)):

![Average wait by scheduler for steady, daily-cycle and bursty arrivals](results/arrivals.png)

| Scheduler | Steady | Daily cycle | Bursty |
|-----------|------:|------:|------:|
| FIFO | 5.8 ± 1.2 | 14 ± 4 | 64 ± 41 |
| SJF | 2.1 ± 0.3 | 4.6 ± 1.1 | 18 ± 8 |
| EASY Backfill | 4.2 ± 0.8 | 11 ± 3 | 52 ± 32 |

Bursts multiply FIFO's average wait 11× at the same average load. Capacity planned from average demand is badly undersized for bursty tenants. SJF stays the fastest under every pattern, but its longest wait under bursts (713) is 3× FIFO's. The bursty CIs are wide: a run's result depends heavily on how its bursts happen to line up.

## 5. Overestimated runtimes barely hurt SJF or backfilling

SJF and the two backfilling schedulers plan with each job's runtime estimate. Here estimates are either exact or the true runtime times a random factor from 1 to 3, on 4 nodes × 4 GPUs at ρ = 0.9 ([`estimates.yaml`](../experiments/results/estimates.yaml)):

![Average wait with exact and overestimated runtimes](results/estimates.png)

| Scheduler | Exact | Up to 3× over |
|-----------|------:|------:|
| FIFO (ignores estimates) | 88 ± 32 | 88 ± 32 |
| SJF | 10.1 ± 3.1 | 10.7 ± 3.9 |
| EASY Backfill | 10.5 ± 2.5 | 10.4 ± 2.5 |
| Conservative Backfill | 11.8 ± 3.0 | 11.2 ± 2.9 |

None changes beyond its CI. (The figure leaves out Conservative Backfill, which is in `estimates.csv`.) A random overestimate mostly preserves the order of jobs, and backfilling with longer estimates is merely more cautious. The backfilling schedulers' longest waits did rise: EASY's from 58 to 69, Conservative's from 55 to 72. This matches what Mu'alem and Feitelson found for EASY backfilling on real HPC workloads (IEEE TPDS, 2001). Real estimate errors aren't uniform, though: users round up to round numbers and to queue limits, which this experiment doesn't model.

## 6. On a real trace, the differences grow by an order of magnitude

Five windows of 20,000 consecutive jobs from the Alibaba PAI trace, rescaled to each load on 32 nodes × 8 GPUs; jobs wider than 8 GPUs (7%) skipped ([`pai.yaml`](../experiments/results/pai.yaml)). Waits are in minutes, on a log scale:

![Average and max wait against load on the Alibaba PAI trace](results/pai.png)

| Scheduler | Avg wait, ρ = 0.7 | ρ = 0.95 | Avg slowdown, ρ = 0.95 | Max wait, ρ = 0.95 |
|-----------|------:|------:|------:|------:|
| FIFO | 105 ± 72 | 873 ± 308 | 254 ± 86 | 2,036 |
| SJF | 7.5 ± 2.3 | 34 ± 10 | 2.3 ± 0.7 | 6,560 |
| Fair Share | 10 ± 3 | 65 ± 13 | 7.5 ± 3.7 | 6,518 |
| Priority | 15 ± 5 | 91 ± 12 | 20 ± 7 | 2,796 |
| Round Robin | 17 ± 5 | 149 ± 58 | 34 ± 19 | 5,681 |
| EASY Backfill | 15 ± 5 | 117 ± 32 | 26 ± 10 | **1,610** |

On the synthetic workload SJF waits about 5× less than FIFO at ρ = 0.95; on the real trace, 25× less. PAI's job durations are far more skewed: the 99th percentile is 107× the median, against 6× for the synthetic lognormal. Under FIFO, every short job queued behind a multi-hour one waits for it. The trade-off from §1 grows with it: SJF's longest wait is 4.5 days, against 27 hours for EASY Backfill, which again has the lowest maximum.

Utilization here is 0.57–0.71, below the offered load. Each window ends with its multi-day jobs draining, so compare schedulers within this experiment rather than reading those values as steady-state.

## 7. MIG helps small jobs only when the split fits them

Half the jobs need part of a GPU (0.1, 0.25 or 0.5 of one), the rest 1 to 4 whole GPUs, on 16 A100 GPUs as 4 nodes of 4. One or two nodes have their GPUs split into MIG instances: 2g gives 3 instances per GPU, each 2/7 of it, and 1g gives 7, each 1/7. A job runs on an instance only if it needs no more than the instance holds. Otherwise it takes a whole GPU, as jobs needing whole GPUs always do. The load, ρ = 0.7, counts the share of a GPU each job needs. On whole GPUs alone, where every small job holds a whole GPU, the cluster is 92% busy ([`mig.yaml`](../experiments/results/mig.yaml)). Waits are on a log scale:

![Average wait of jobs needing part of a GPU and jobs needing whole GPUs, by MIG layout, under FIFO, SJF and EASY Backfill](results/mig.png)

| Layout | FIFO | SJF, part of a GPU | SJF, whole GPUs | EASY, part of a GPU | EASY, whole GPUs |
|--------|------:|------:|------:|------:|------:|
| No MIG | 125 ± 35 | 0.60 ± 0.07 | 24 ± 8 | 10.9 ± 5.1 | 15 ± 6 |
| 1 node as 2g | 133 ± 44 | **0.20 ± 0.02** | 21 ± 7 | **3.8 ± 1.8** | 21 ± 9 |
| 1 node as 1g | 377 ± 51 | 0.74 ± 0.14 | 110 ± 20 | 111 ± 29 | 156 ± 38 |
| 2 nodes as 2g | 721 ± 70 | 0.43 ± 0.07 | 197 ± 24 | 92 ± 16 | 393 ± 58 |

(FIFO serves jobs in arrival order, so both kinds of job wait the same.)

- **The right split helps the small jobs and leaves the rest alone.** With one node of four split into 2g instances, EASY Backfill's small jobs wait 3.8 instead of 10.9, and SJF's 0.20 instead of 0.60. Jobs needing whole GPUs now share 12 whole GPUs instead of 16, yet wait about as long: 21 against 15 under EASY and 21 against 24 under SJF, differences inside the CIs.
- **The wrong split hurts everyone.** A 1g instance holds 1/7 of a GPU, too little for the 0.25 and 0.5 jobs, so most small jobs still need whole GPUs, now with 4 fewer of them: EASY Backfill's average wait rises from 13 to 134. Splitting two nodes leaves 8 whole GPUs for the jobs that need them, and under EASY Backfill they wait 393.
- **FIFO can't use the instances.** A job needing whole GPUs at the head of the queue holds up the small jobs behind it while instances sit idle, so FIFO gains nothing from the split (125 → 133, inside the CIs). The gain needs a scheduler that looks past the head of the queue.
- **Utilization misleads here too.** It counts the GPUs jobs hold, so under EASY Backfill it falls from 0.92 to 0.75 when small jobs move from whole GPUs to instances, while the average wait doesn't rise (13.1 → 12.4). Cost per unit of work counts only the share of a GPU each job needs, and stays at 1.45.

The model treats an instance as a share of the GPU's compute: a job that needs no more than that runs at full speed, and GPU memory isn't modelled. The split stays fixed for the run. Real MIG can be repartitioned, but only on an idle GPU.

## What this means for running a GPU service

- **Default to EASY Backfill** when you can't predict the workload. It's never the fastest on average: its average wait is 1–3.5× the best scheduler's in each experiment here. But it holds up when the cluster is split into nodes or estimates are wrong, and it had the lowest worst-case wait everywhere it ran, except on PAI below ρ = 0.95, where FIFO's was lower, and in four comparisons where Conservative Backfill's was lower by under 6%, inside the CIs.
- **SJF-style ordering is fastest on average, and the gap widens with skewed real workloads.** Use it only with a starvation bound; its worst case grows with the skew.
- **Sell a preemptible tier** if on-demand tenants need tight wait SLAs. At 90% load, preemptive priority cut gold's SLA misses 10× from FIFO's, and 3× below what priority ordering achieves without preemption.
- **Size MIG splits to the small jobs you have,** and pair them with a scheduler that looks past the head of the queue. Instances too small for the jobs, or too many of them, take whole GPUs from the jobs that need them.
- **Plan capacity for bursts, not averages.** At the same average load, bursty arrivals cost FIFO 11× in wait.
- **Look beyond utilization, and report intervals.** Utilization hid nearly every difference above, and near saturation one seed's average wait can be off by 2× from the mean over many.
