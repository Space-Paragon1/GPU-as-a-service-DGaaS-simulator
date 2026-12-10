# GDaaS Simulator Roadmap

Plan for taking the simulator from v0.2.0 to a finished v1.0. Last updated 2026-12-10. All five phases are done, v1.0.0 is released, and v1.1.0 adds the optional items.

## Where things stand

The core is in good shape: a heap-based event engine, seven schedulers, SLA tracking,
a CLI sweep runner, a Streamlit dashboard and YAML config. All 132 tests pass with 93%
line coverage (Python 3.12).

The weak spot is the numbers. A review run turned up several cases where the
dashboard and plots report values that look meaningful but aren't, plus a few silent
failure modes. Those have to be fixed before new features are worth building on top.

### Findings from the review

Measured on 16 GPUs, 800 jobs, seed 1, unless noted.

**Status (2026-12-09):** Phases 0 and 1 (merged in PR #1) fixed #1–#6, #11, #12 and #14. Phase 2
(PR #2) fixed #7, #8, #9 and #10. Phase 3, the service layer, is done, including the MIG stretch
goal (added after v1.0). Phase 4, workloads and experiments, is done and fixed #13 with per-run output directories.
Phase 5 added the docs, the results write-up, the changelog and the deployed dashboard, and was released as v1.0.0. The test suite has 435 tests at 99% coverage. The definition of done below is met. The one metric that doesn't respond to the scheduler, `jain_gpu_time`, is kept only for comparison, and the methodology page says so. Every item is now checked. The warm-up cutoff, Conservative Backfill and MIG partitioning were added after v1.0 and released in v1.1.0, and the package is on PyPI as `gdaas-sim`.

| # | Problem | Evidence | Where |
|---|---------|----------|-------|
| 1 | **Jain fairness doesn't depend on the scheduler.** It's computed over total GPU-time each tenant consumed. Once every job finishes, that total is fixed by the workload. | FIFO, SJF, Fair Share and EASY Backfill all score 0.989, at both arrival rates 0.5 and 0.9 | `metrics/collector.py:85` |
| 2 | **Utilization doesn't depend on the scheduler below saturation.** Under light load it just equals the offered load. | All four schedulers: 0.753 at rate 0.5. The dashboard screenshot shows 78.2% for all three | `run_experiment.py:134` |
| 3 | **The default sweep mixes underload with overload.** Offered load is rate × mean duration × mean GPUs. At rate 0.9 that's about 22.5 GPUs of demand on 16 GPUs (~140%), so the queue grows without bound and results depend on `n_jobs`. Rate 0.2 is ~31% load, where every scheduler looks the same | 0.9 × 13.6 × 1.83 ≈ 22.5 | `config_default.yaml` |
| 4 | **`duration_mean` is actually the median.** The lognormal mean is `exp(mu + sigma²/2)` | `duration_mean=10` gives mean 13.6, median 9.9 | `workloads/synthetic.py:38` |
| 5 | **Oversized jobs silently deadlock.** A job with `gpus_required > total_gpus` never runs, and nothing reports it | FIFO with one 8-GPU job on 4 GPUs finished 0 of 3 jobs, no error | `sim/engine.py:66` |
| 6 | **`end_time` runs leave out the worst waits.** Jobs still queued at the cutoff are dropped from the wait stats | 370 arrived, only 245 counted | `metrics/collector.py:49` |
| 7 | **The EASY Backfill implementation is incomplete.** It's missing the second backfill rule: a job may run past the shadow time if it uses only GPUs the pivot won't need. It also uses exact runtimes, while real EASY works from user estimates | | `scheduler/backfill.py:88` |
| 8 | **Large jobs can starve.** SJF, Priority, EDF and Round Robin skip jobs that don't fit and have no aging. No metric surfaces this | | `scheduler/sjf.py`, etc. |
| 9 | **Fair Share docs don't match the code.** The README says "lowest cumulative GPU-time". The code uses GPUs *currently running* | | `scheduler/fair_share.py:37` |
| 10 | **There is no preemption.** Commit `05d1ae6`, "Add preemption support", added 4 lines that call `on_job_start`. Nothing preempts | | `sim/engine.py` |
| 11 | **The CLI and dashboard run the simulation separately.** Each has its own scheduler map and run logic, and they compute P95 differently (`round` vs `int` floor) | | `run_experiment.py:91`, `dashboard/app.py:100` |
| 12 | **A `SimEngine` can't be reused, and it mutates jobs.** A second `run()` raises `Duplicate job_id`. `Job.start_time`/`finish_time` are written in place | | `sim/engine.py:68` |
| 13 | **A bad YAML config is ignored quietly.** The runner prints a warning and falls back to the defaults. The config also has no workload or cluster parameters | | `run_experiment.py:302` |
| 14 | **Tooling gaps.** 31 ruff errors, `config.py` at 0% coverage, no CI, no LICENSE, no `[build-system]` in `pyproject.toml`, version hardcoded in 3 places, README says "three bugs" but lists four | | |

---

## Phases

Sizes: **S** = an hour or two, **M** = about a day, **L** = several days.

### Phase 0: Foundation (v0.2.1)

Cleanup so every later change gets tested and linted automatically.

- [x] **S** Add `[build-system]` to `pyproject.toml`, add `__init__.py` to each subpackage, and keep the version in one place (`__init__.__version__`, read by the CLI and banner)
- [x] **S** Fix the 31 ruff errors (`ruff check --fix` handles 19 of them)
- [x] **S** GitHub Actions: `pytest` + `ruff` on Python 3.10, 3.11, 3.12
- [x] **S** Tests for `config.py`, including that an unknown key or bad file raises an error
- [x] **S** Add a LICENSE (MIT)
- [x] **S** README fixes: Fair Share description (#9), bug count, drop the "132 passed" literal, link to this roadmap

### Phase 1: Trustworthy numbers (v0.3.0) ← most important

All of the Phase 1 work changes the numbers the project reports. Finish it before
publishing any results.

**Engine & workload**
- [x] **S** Validate jobs at `run()`: reject `gpus_required < 1` or `> total_gpus` with a clear error (#5)
- [x] **S** Stall detection: if the event heap empties while jobs are still queued, raise or report `jobs_unfinished` (#5)
- [x] **S** Fix the lognormal: `mu = log(mean) - sigma²/2` so `duration_mean` really is the mean (#4)
- [x] **M** Parameterize load as target utilization `rho`: derive `arrival_rate = rho × total_gpus / (E[duration] × E[gpus])`. Default sweep `rho ∈ {0.5, 0.7, 0.85, 0.95}` (#2, #3)
- [x] **S** Make `SimEngine` reusable (reset state per `run()`), and either copy jobs or document the mutation (#12)

**Metrics**
- [x] **M** Replace the fairness metric. Report Jain over per-tenant **mean slowdown** (or mean wait), plus a per-tenant wait breakdown. Keep GPU-time share as a secondary metric (#1)
- [x] **S** Add bounded slowdown (`(wait + run) / max(run, tau)`, tau = 1 time unit), max wait (to surface starvation, #8), makespan (`sim_end_time`)
- [x] **S** Count censored jobs: report `jobs_unfinished` and their waits-so-far when `end_time` cuts a run short (#6)
- [x] **S** Optional warm-up cutoff so steady-state metrics exclude the empty-cluster start *(deferred: not needed for the exit criteria. Added after v1.0 as `warmup_jobs`: measurement starts when job N + 1 arrives. Job statistics leave out earlier jobs; utilization and the fair-share gap cover the time from then on. Cost totals stay whole-run)*

**One runner for everything**
- [x] **M** New `gdaas_sim/runner.py` with a `SCHEDULERS` registry, `run_one(config) -> RunResult` and `summarize()`. The CLI, the dashboard and the runner/golden tests all use it, with one percentile implementation (`numpy.percentile`) (#11)
- [x] **S** Golden-results test: pin the summary metrics for one fixed seed/config so any behavior change shows up as a diff in review

**Exit criteria:** utilization and fairness differ between schedulers under contention, the
default sweep never exceeds 100% offered load, and the CLI and dashboard agree on identical
inputs. *Met: checked by `tests/test_runner.py`. At load 0.95, average slowdown runs from 1.45 (SJF)
to 3.38 (FIFO), and slowdown fairness from 0.976 (Round Robin) to 0.999 (Backfill).*

### Phase 2: Scheduler fidelity (v0.4.0)

- [x] **M** Complete EASY Backfill: add the "extra GPUs" rule (#7). *Golden run: avg wait 5.47 → 4.78.*
- [x] **M** *Optional:* Conservative Backfill to compare against. *Added after v1.0 as `conservative`: every waiting job holds a reservation, compressed in queue order when a job ends early, and `depth: 1` reproduces EASY Backfill exactly. At load 0.95 on 16 GPUs it waits 24.3 on average against EASY's 23.0, with the same longest wait (72 vs 72).*
- [x] **M** Runtime estimates: add `Job.estimated_duration` and generate it as the true duration × an overestimate factor (`WorkloadConfig.estimate_factor`). SJF and Backfill schedule on the estimate, and the engine runs the true duration (#7)
- [x] **S** Anti-starvation for SJF, EDF and Priority (#8). *Done as a `starvation_threshold` rather than linear aging: with every job aging at the same rate, aging doesn't change the relative order. Also, a wide job that doesn't fit would still be skipped, so the threshold also holds GPUs for it. Threshold 50 cuts SJF's max wait from 252 to 57 at load 0.95.*
- [x] **M** Fair Share: choose the semantics and document them (#9). *Added SLURM-style decayed usage (`half_life`) and per-tenant `weights` as options. The default is still instantaneous: it measured as good or better on every metric, including the new fair-share gap, so the earlier recommendation to default to decay was dropped.*
- [x] **M** *(added)* Fair-share gap metric: Jain over per-tenant slowdown rewards FIFO for ignoring tenants, so it can't judge Fair Share. The new `fair_share_gap` measures how far each tenant falls short of a weighted max-min fair share while jobs are queued. At load 0.95 with a 70/20/10 tenant mix: Fair Share 0.11, FIFO 0.25.
- [x] **L** Preemption (#10):
  - [x] engine support via `plan_preemption()`, with stale `FINISH` events invalidated by a per-job generation counter
  - [x] checkpoint (keep progress) and kill (lose progress) modes, plus `restart_overhead`
  - [x] preemptive Priority and EDF (`priority-preempt`, `edf-preempt`). *Preemptive EDF: 0 SLA wait violations at load 0.95, vs 17.3*
  - [x] metrics: preemptions, wasted GPU-time, useful utilization. GPU-time conservation is tested in every mode

### Phase 3: The "as-a-Service" layer (v0.5.0)

These features make it a GPU-as-a-Service simulator rather than a generic batch scheduler.

- [x] **L** Node topology: the cluster becomes nodes × GPUs-per-node, and multi-GPU jobs must fit on one node (gang placement). This creates fragmentation, which is what makes backfill and placement policies matter. *Added best/first/worst-fit placement. Preemption evicts from a single node, and EASY Backfill reserves the node where the pivot starts soonest. At load 0.85, 4 nodes of 4 GPUs raise FIFO's average wait from 3.2 to 17.6 versus one 16-GPU node, while EASY Backfill goes from 2.6 to 2.8.*
- [x] **L** Heterogeneous GPU types (e.g. A100/H100/L4 pools) with speed factors. Jobs list acceptable types (`WorkloadConfig.gpu_type_choices`). *Durations are on a speed-1.0 GPU, and offered load is measured against capacity in speed-1.0 GPUs*
- [x] **M** Cost model: per-type price per GPU per time unit, per-tenant bill, cost per job, and a utilization-vs-cost tradeoff plot. *Plotted as cost per unit of work vs average wait across load points (`cost_tradeoff.png`). Prices in the defaults are illustrative relative figures*
- [x] **M** Service tiers: per-tenant quotas and gold/silver/bronze SLA classes, plus a preemptible spot tier. *Tiers are assigned per tenant and set the jobs' priority, wait SLA, price multiplier and preemptibility. At load 0.9, Priority (preemptive) cuts gold's average wait from 5.1 under FIFO to 0.34. Quota-held jobs don't block other tenants (FIFO and Backfill pass over them, as SLURM does)*
- [x] **L** *Stretch:* fractional GPUs / MIG partitioning. *Added after v1.0: static MIG profiles per node group, jobs needing part of a GPU, and GPU-time counted in physical GPUs. Results §7: one node of four split into 2g instances cuts small jobs' wait under EASY Backfill from 10.9 to 3.8; a 1g split, too small for most of them, makes EASY's average wait 10× longer.*

### Phase 4: Workloads & experiments (v0.6.0)

- [x] **M** Trace replay: a CSV loader with column mapping. Validate it against a public GPU trace such as Microsoft Philly or Alibaba PAI (`cluster-trace-gpu-v2020`). *`TraceWorkload` replays windows of a trace (one per seed), as recorded or rescaled to a target load. `gdaas_sim.workloads.pai` converts the PAI trace. It reproduces the trace's 714,903 completed GPU jobs and its recorded load (0.47 of 6,500 GPUs, at which no job waits, as in the trace). On PAI windows at load 0.95, SJF waits 25× less than FIFO (3× on synthetic jobs), because real durations are far more heavy-tailed. The trace isn't bundled: its terms only cover research and study.*
- [x] **M** Realistic synthetic patterns: bursty/diurnal arrivals (`WorkloadConfig.arrival_pattern`). *The skewed tenant mix, `WorkloadConfig.tenant_mix`, was done in Phase 2. Every pattern keeps the mean rate, so load is comparable: at load 0.8, FIFO's average wait goes from 5.1 (Poisson) to 13.8 (diurnal) and 32.2 (bursty).*
- [x] **M** Full YAML config covering workload, cluster and scheduler params. Write each run to its own output directory with a snapshot of its config, for reproducibility (#13). *Each run writes `config.yaml` (every setting, defaults filled in; `--config` on it reruns the sweep), `run.json` (version, git commit, environment, wall time), `results.csv`, `summary.csv` and plots to `<outdir>/<timestamp>[-<run_name>]/`*
- [x] **S** Run sweeps in parallel (`concurrent.futures`). *`--workers`, default one per CPU; the default 180-run sweep takes about 5 s on 8 cores, and results don't depend on the worker count*
- [x] **S** Plot means with 95% confidence intervals across seeds, and default to ≥5 seeds. *Student's t over seeds, in `summary.csv`, the CLI table and as bands on the plots. At load 0.95 with 800 jobs per run, FIFO's average wait is 13.4 ± 6.7, so only large gaps between schedulers are meaningful*
- [x] **S** Performance: benchmark 100k jobs. *(Backfill's O(n) running-list rebuild was replaced with a dict in Phase 2.) `benchmarks/bench.py`. Long queues were slow because SJF, EDF, Fair Share and EASY Backfill re-checked every queued job at each decision. Bursty arrivals on 8 × 8 GPUs took 80–227 s. Queues are now grouped by placement class, and those runs take 3–10 s with identical results. Every scheduler does 100k jobs in 3–30 s, and the full PAI trace replays in about 27 s*

### Phase 5: Ship v1.0

- [x] **M** Dashboard on the shared runner: `rho` slider, workload knobs, the new fairness tab, a CSV download. Deploy to Streamlit Community Cloud. *The dashboard part was done in Phases 1–3. It's deployed at [gpu-as-a-service-dgaas-simulator-8phtppzdt9e8u4ajzs4rhb.streamlit.app](https://gpu-as-a-service-dgaas-simulator-8phtppzdt9e8u4ajzs4rhb.streamlit.app/), installed from `requirements.txt`, and the README links to it*
- [x] **M** Docs: a methodology page (model assumptions, metric definitions), "write your own scheduler" tutorial. *[`docs/methodology.md`](docs/methodology.md) and [`docs/custom-scheduler.md`](docs/custom-scheduler.md). The tutorial's code runs in the test suite, which checks its printed output, and `register_scheduler()` was added for it*
- [x] **M** Results write-up: the headline findings from the final sweep, with plots. *[`docs/results.md`](docs/results.md): six experiments, each a committed config in `experiments/results/`. `python experiments/reproduce.py` regenerates every figure and table in about 80 s*
- [x] **S** `CHANGELOG.md`, tag `v1.0.0`. *Stretch:* publish to PyPI. *[`CHANGELOG.md`](CHANGELOG.md) covers 0.2.0 to 1.0.0, and `v1.0.0` is tagged. For PyPI, 1.0.1 adds the package metadata and a workflow (`.github/workflows/publish.yml`) that publishes each GitHub release through PyPI trusted publishing. 1.0.1 was the first upload to PyPI, as [`gdaas-sim`](https://pypi.org/project/gdaas-sim/)*

---

## Definition of done (v1.0)

- Every metric changes in response to the scheduler under contention, and is documented in the methodology page
- No silent failures: invalid jobs and stalls raise or show up in the results
- CI is green (tests + lint), with coverage ≥ 90%
- One command reproduces every published plot from a committed config
- GaaS features are in: node topology, heterogeneous GPUs, cost model, preemption
- The dashboard is deployed, and the README links to it and to the results write-up

## Suggested order

1. **Phase 0 + Phase 1 together**, as small PRs. Phase 1 changes every reported number, so nothing else should
   be benchmarked or written up until it's in.
2. **Phase 2**: preemption is the biggest single item and Phase 3's spot tier depends on it.
3. **Phase 3 and Phase 4** can run in parallel: they touch different modules (cluster/cost vs workloads/runner).
4. **Phase 5** last, once the numbers are final.

If time is short, the minimum credible v1.0 is Phases 0, 1 and 5, plus preemption and
node topology. MIG, trace replay and PyPI are the first things to drop.
