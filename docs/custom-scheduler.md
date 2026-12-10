# Write your own scheduler

This tutorial adds two schedulers to the simulator and compares them with the built-in ones. The first takes three lines; the second is written from scratch. Every code block here runs as part of the test suite (`tests/test_docs.py`), and the outputs shown are checked against what the code prints.

## 1. A ranking scheduler in three lines

Many policies just serve waiting jobs in some order. Subclass `RankedScheduler` and define `rank_key`: lower keys are served first, ties go in arrival order, and jobs that don't fit the free GPUs are skipped. This one serves the job with the least estimated GPU-time first ("smallest area first", a classic HPC policy):

```python
from gdaas_sim import RankedScheduler, register_scheduler


class SmallestAreaFirst(RankedScheduler):
    """Serve the job with the least estimated GPU-time (runtime x GPUs) first."""

    def rank_key(self, job):
        return job.runtime_estimate * job.gpus_required


register_scheduler("saf", SmallestAreaFirst, label="Smallest Area First")
```

`register_scheduler` makes the name usable everywhere the built-in names are: `run_one`, sweeps, YAML configs. Compare it with FIFO and SJF on the same jobs:

```python
from gdaas_sim import WorkloadConfig, run_one

workload = WorkloadConfig(n_jobs=2000, seed=1).with_load(0.9, 16)
for name in ["fifo", "sjf", "saf"]:
    s = run_one(name, total_gpus=16, workload=workload).summary
    print(f"{s['scheduler_label']:20s} avg wait {s['avg_wait']:5.2f}   "
          f"avg slowdown {s['avg_slowdown']:4.2f}   max wait {s['max_wait']:5.1f}")
```

```text
FIFO                 avg wait 13.44   avg slowdown 3.67   max wait  64.2
SJF                  avg wait  3.41   avg slowdown 1.39   max wait 333.7
Smallest Area First  avg wait  3.44   avg slowdown 1.40   max wait 315.5
```

Like SJF, it cuts the average wait by about 4×, but its longest wait is five times FIFO's: big jobs keep getting passed over. Subclasses of `RankedScheduler` inherit two options that address this. `starvation_threshold` serves any job that has waited that long first, holding GPUs for it until it fits. `preemptive=True` evicts lower-ranked running jobs to start the next job now. Options are passed as `scheduler_params`:

```python
s = run_one("saf", total_gpus=16, workload=workload,
            scheduler_params={"starvation_threshold": 40}).summary
print(f"{'SAF, threshold 40':20s} avg wait {s['avg_wait']:5.2f}   max wait {s['max_wait']:5.1f}")
```

```text
SAF, threshold 40    avg wait  8.91   max wait  62.6
```

The threshold brings the longest wait back to FIFO's level, and the average wait stays below FIFO's.

## 2. A scheduler from scratch

A scheduler subclasses `SchedulerBase` and implements two methods:

- **`on_job_arrival(job, now)`**: a job joins the queue. It is also how a preempted job comes back.
- **`pick_next(now, available_gpus)`**: return a waiting job to start now, or `None`. The engine calls it repeatedly, starting each job returned, until it returns `None`.

This one is FIFO with a little lookahead. When the oldest job doesn't fit, it may start one of the next few that does:

```python
from collections import deque

from gdaas_sim import SchedulerBase


class LookaheadFIFO(SchedulerBase):
    """FIFO, but when the oldest job doesn't fit, start one of the next few that does."""

    def __init__(self, window: int = 4):
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window
        self.queue = deque()

    def on_job_arrival(self, job, now):
        self.queue.append(job)  # also how preempted jobs come back

    def pick_next(self, now, available_gpus):
        for i, job in enumerate(self.queue):
            if i == self.window:
                break
            if self.fits(job, available_gpus):
                del self.queue[i]
                return job
        return None


register_scheduler("lookahead", LookaheadFIFO, label="FIFO + lookahead")
```

Use `self.fits(job, available_gpus)` rather than comparing GPU counts yourself. On a multi-node cluster it checks for a node with enough free GPUs of a type the job accepts, within its tenant's quota. `available_gpus` alone can't tell you that, because free GPUs spread over several nodes don't help a job that needs them all on one, and free MIG instances only help jobs that need part of a GPU.

You can drive a scheduler by hand to test it. Without a cluster bound to it, `fits` just compares GPU counts:

```python
from gdaas_sim import Job

s = LookaheadFIFO(window=2)
for job_id, gpus in [("a", 4), ("b", 4), ("c", 1)]:
    s.on_job_arrival(Job(job_id, arrival_time=0.0, duration=5.0, gpus_required=gpus), now=0.0)

print(s.pick_next(now=0.0, available_gpus=2))  # "c" fits, but is outside the window
print(s.pick_next(now=0.0, available_gpus=4).job_id)
```

```text
None
a
```

## 3. Compare it properly

One run proves little: near saturation, waits swing a lot from one random workload to the next. Run a sweep over several seeds and look at the 95% confidence intervals. Here the cluster has 4 nodes of 4 GPUs, where FIFO's head-of-line blocking is at its worst:

```python
import pandas as pd

from gdaas_sim import ExperimentConfig
from gdaas_sim.stats import aggregate
from gdaas_sim.sweep import run_sweep

cfg = ExperimentConfig(
    cluster={"nodes": [{"nodes": 4, "gpus_per_node": 4}]},  # 16 GPUs on 4 nodes
    n_jobs=2000,
    loads=[0.85],
    schedulers=["fifo", "lookahead", "backfill"],
    scheduler_params={"lookahead": {"window": 8}},
    seeds=[1, 2, 3, 4, 5],
)
df = pd.DataFrame(run_sweep(cfg, workers=1))
summary = aggregate(df, ["avg_wait", "max_wait"])
print(summary[["scheduler", "avg_wait", "avg_wait_ci95", "max_wait"]].round(2).to_string(index=False))
```

```text
scheduler  avg_wait  avg_wait_ci95  max_wait
     fifo     47.64          46.95    112.62
lookahead      7.37           3.69     80.24
 backfill      6.02           1.87     46.75
```

A lookahead of 8 jobs recovers most of what EASY Backfill gains over FIFO. EASY Backfill still keeps the longest wait lower, because its reservation guarantees the oldest job a start time. FIFO's interval is as wide as its mean, so a single run could have shown almost anything.

`workers=1` runs the simulations in this process. With more workers, each worker process imports your code again, and the scheduler has to be registered when it does. Define and register it at the top level of a module or script, not inside a function or under `if __name__ == "__main__":`, and start the sweep under that guard.

## The rest of the contract

- **Don't lose jobs.** Every job handed to `on_job_arrival` must eventually be returned by `pick_next`. If a run ends with jobs that never started, the engine raises `SimulationStallError`.
- **Only return jobs that fit.** If `pick_next` returns a job that can't be placed, the engine stops dispatching for now and passes it to `on_job_blocked(job, now)`. The default does nothing, so the job is lost unless you queue it again there.
- **Choosing the node.** Return a job and the cluster places it by its placement policy (best fit by default). Return `(job, node_id)` to choose the node yourself; `self.cluster.candidate_nodes(job)` lists the nodes where it fits, best first.
- **Bookkeeping.** `on_job_start(job, now)` and `on_job_finish(job, now)` are called as jobs start and finish; `job.node_id` and `job.gpu_type` say where a job runs. `self.cluster` is bound before the run and is for reading only.
- **Plan with estimates.** `job.runtime_estimate` is what a real scheduler would know: the user's requested time. `job.duration` is the true runtime, which a fair comparison shouldn't use.
- **Preemption.** Return running jobs from `plan_preemption(now, available_gpus, running)` to evict them. The engine evicts them, hands each back through `on_job_preempted` (which calls `on_job_arrival` by default), then calls `pick_next`, which must start a job. Only evict jobs with `job.preemptible` set; jobs of the gold, silver and bronze tiers have it cleared.
- **Speed.** `pick_next` runs at every event, so a scan of the whole queue gets slow when queues are long. Jobs with the same `self.placement_class(job)` either all fit or all don't, so you can keep one queue per class and check only its head, as the built-in schedulers do.

When a scheduler is ready, add it to `SCHEDULERS` in `gdaas_sim/runner.py` to make it built-in, and add a file under `tests/test_schedulers/`. Also regenerate the golden results with `python tests/test_golden.py --update`, so its numbers are pinned too.
