# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.1.0] - 2026-12-10

The optional roadmap items: a warm-up cutoff, Conservative Backfill and MIG partitioning. Results without them are unchanged from 1.0.

### Added
- A warm-up cutoff, `warmup_jobs` (in a config, as `--warmup_jobs` or in `run_one`). It leaves each run's first N arrivals out of the job statistics and measures utilization and the fair-share gap from the next arrival on, so results describe the steady state rather than the empty cluster at the start. Each run's summary has new `warmup_jobs` and `warmup_time` columns. With the default of 0, results are unchanged.
- Conservative Backfill, as the `conservative` scheduler (`ConservativeBackfillScheduler`). Every waiting job holds a reservation, so unlike EASY Backfill no job is delayed by one that arrived after it, except for tenants with a quota. The `depth` option limits reservations to the first N waiting jobs, as SLURM's `bf_max_job_test` does; `depth: 1` gives the same schedules as EASY Backfill. It is in the default sweep (now 200 runs), the dashboard and the runtime-estimates results.
- MIG: a node group's GPUs can be split into MIG instances of one profile (`mig: 1g` to `7g` in the cluster config). Jobs can need part of a GPU (`Job.gpu_fraction`, or values below 1 in `gpu_req_choices`); they run on an instance at least that large, smallest first, or take a whole GPU. Jobs needing whole GPUs never use instances. Every scheduler supports it.
- Trace replay keeps fractional GPU requests with `fractional: true` instead of rounding them up.
- With jobs needing part of a GPU, summaries add `partial_gpu_*` and `whole_gpu_*` job counts and waits.
- A seventh results experiment, on splitting GPUs with MIG, and MIG controls in the dashboard.

### Changed
- GPU-time is counted in physical GPUs: a job on a MIG instance holds the instance's share of a GPU in utilization, cost, fair share and wasted GPU-time, and work done counts the share of a GPU a job needs. Without MIG or jobs needing part of a GPU, every result is unchanged.
- `GPUCluster.total_gpus`, `effective_gpus` and `gpus_by_type()` count physical GPUs; `Node.gpus` and `available_gpus` count devices, where a MIG instance is one.
- `SchedulerBase.placement_class()` returns a fourth element, the smallest MIG instance a job can use (None without MIG).

## [1.0.1] - 2026-12-10

Packaging only, for publishing to PyPI. The simulator is unchanged from 1.0.0.

### Added
- A workflow that publishes the package to PyPI when a GitHub release is published, using PyPI trusted publishing instead of a stored token.
- Package metadata: project links (repository, docs, results, dashboard, changelog, issues), keywords and classifiers.

### Changed
- README links are absolute URLs, so they work on PyPI as well as on GitHub.

## [1.0.0] - 2026-12-10

The first stable release. It completes Phase 5 of the [roadmap](ROADMAP.md): documentation, results and a deployed dashboard.

### Added
- The dashboard runs on [Streamlit Community Cloud](https://gpu-as-a-service-dgaas-simulator-8phtppzdt9e8u4ajzs4rhb.streamlit.app/). `requirements.txt` installs it there, or on a deployment of your own.
- [`docs/methodology.md`](docs/methodology.md): what the simulator models and leaves out, the exact definition of every metric, how confidence intervals are computed, and known limitations.
- [`docs/custom-scheduler.md`](docs/custom-scheduler.md): a tutorial for writing schedulers, whose code runs as part of the test suite.
- [`docs/results.md`](docs/results.md): findings from six experiments. `python experiments/reproduce.py` regenerates every figure and table from the configs in `experiments/results/`.
- `register_scheduler()` adds a custom scheduler to the registry, so `run_one`, sweeps and configs accept it by name. `SchedulerBase` and `RankedScheduler` are exported from the package.

## [0.6.0] - 2026-12-09

Phase 4: workloads and experiments.

### Added
- Trace replay: `TraceWorkload` replays windows of a CSV trace, with column mapping, cleaning, `time_scale` and `max_gpus`. Arrivals play as recorded or are rescaled to a target load. An experiment config takes a `trace` section, and the CLI a `--trace` flag.
- `python -m gdaas_sim.workloads.pai` converts the Alibaba PAI 2020 GPU trace. The replay reproduces the trace's 714,903 completed GPU jobs and its recorded load.
- Diurnal and bursty arrival patterns (`WorkloadConfig.arrival_pattern`), at the same mean rate as Poisson.
- Parallel sweeps (`gdaas_sim.sweep.run_sweep`, CLI `--workers`). Results don't depend on the number of workers.
- Each experiment writes to its own directory: `config.yaml` (reruns the sweep), `run.json`, `results.csv`, `summary.csv` and plots.
- 95% confidence intervals over seeds (`gdaas_sim.stats`) in the summary table, `summary.csv` and as bands on plots.
- `benchmarks/bench.py`: wall time per scheduler on 100k jobs.

### Changed
- The default number of seeds is 5 (was 3).
- CLI output goes to `<outdir>/<timestamp>[-<run_name>]/` instead of directly into `<outdir>`.
- The summary's `n_jobs` is the number of jobs simulated, and `arrival_rate` the mean rate of the workload as replayed.

### Fixed
- SJF, EDF, Priority, Fair Share and EASY Backfill no longer re-check every queued job at each decision. With long queues (bursty arrivals, 100k jobs) they took 80–227 s; they now take 3–10 s, with identical results.

## [0.5.0] - 2026-12-09

Phases 0–3 of the roadmap: foundation, trustworthy metrics, scheduler fidelity and the service layer. Phases 0–2 were planned as 0.2.1, 0.3.0 and 0.4.0 but merged without a version bump, so they are part of this release. **Results aren't comparable with 0.2.0:** several fixes change the reported numbers.

### Added
- Node topology: a cluster is a set of nodes, and a job's GPUs must be on one node. Best-, first- and worst-fit placement.
- Heterogeneous GPU types with speeds and prices (`gpu`, `A100`, `H100`, `L4`, or custom).
- A cost model: billed cost per job, tenant and tier; fleet capacity cost; cost per unit of work; a cost-vs-wait plot.
- Service tiers (gold, silver, bronze, spot) per tenant, and per-tenant GPU quotas.
- Preemption: `priority-preempt` and `edf-preempt`, checkpoint and kill modes, restart overhead, and wasted-GPU-time and useful-utilization metrics.
- Runtime estimates (`Job.estimated_duration`, `WorkloadConfig.estimate_factor`). SJF and EASY Backfill plan with estimates only.
- Anti-starvation `starvation_threshold` for SJF, EDF and Priority; decayed usage (`half_life`) and `weights` for Fair Share.
- Metrics: bounded slowdown, max wait, Jain's index over per-tenant slowdown, fair-share gap, per-tier metrics, unfinished jobs at a cutoff.
- A shared runner (`run_one`, `SCHEDULERS`) used by the CLI, the dashboard and the tests; a strict YAML config; a sweep by offered load ρ.
- A golden-results test, GitHub Actions CI (ruff and pytest on Python 3.10–3.12), and an MIT license.

### Changed
- `duration_mean` is now the mean of the lognormal. It was the median, so with the default spread jobs ran about 38% longer on average than configured.
- The default sweep uses offered loads 0.5–0.95, instead of arrival rates that mixed 31% load with 140% overload.
- The primary fairness metric is Jain's index over per-tenant slowdown. The old index over GPU-time (`jain_gpu_time`) is fixed by the workload once every job finishes, so it doesn't depend on the scheduler.
- EASY Backfill implements both backfill rules, including the "extra GPUs" rule.
- `GPUCluster.allocate` and `release` take the job instead of a GPU count.

### Fixed
- Jobs that could never fit deadlocked silently. They are now rejected before the run, and stalls raise `SimulationStallError`.
- `end_time` cutoffs dropped still-waiting jobs from the statistics.
- The CLI and dashboard computed metrics separately and disagreed on P95.
- A bad YAML config was silently replaced by the defaults.
- `SimEngine` couldn't be reused for a second run.

## [0.2.0] - 2026-02-18

The original simulator: a heap-based event engine, seven schedulers (FIFO, SJF, Fair Share, EDF, Priority, Round Robin, EASY Backfill), SLA tracking, a CLI sweep runner, a Streamlit dashboard and a YAML config.

### Fixed
- Wait and turnaround times were recorded twice per job.
- SJF corrupted its queue order when re-inserting skipped jobs.
- Fair Share removed jobs from its queue with a linear scan.
- GPU utilization was always reported as 0.

[Unreleased]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/6a1c2e1...v1.0.0
[0.6.0]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/201d40a...6a1c2e1
[0.5.0]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/compare/8396cc5...201d40a
[0.2.0]: https://github.com/Space-Paragon1/GPU-as-a-service-DGaaS-simulator/tree/8396cc5
