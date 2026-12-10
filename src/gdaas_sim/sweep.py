"""
Run an experiment sweep (schedulers x load points x seeds), in parallel, and
give each run of the experiment its own output directory.

Each simulation is independent and deterministic, so the rows are identical
whatever the number of worker processes; only the wall time changes.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

from gdaas_sim import __version__
from gdaas_sim.config import ExperimentConfig
from gdaas_sim.runner import run_one

# (scheduler, load point index, workload)
Task = Tuple[str, int, Any]


def sweep_tasks(cfg: ExperimentConfig) -> List[Task]:
    """Every run of the sweep, in result order: scheduler, then load point, then seed."""
    workloads = cfg.build_workloads()
    n_seeds = len(cfg.seeds)
    return [(sch, i // n_seeds, wl) for sch in cfg.schedulers for i, wl in enumerate(workloads)]


def _run_task(task: Task, total_gpus: int, scheduler_params: Dict[str, Dict[str, Any]],
              engine: Dict[str, Any], cluster: Dict[str, Any],
              warmup_jobs: int = 0) -> Dict[str, Any]:
    sch, point, wl = task
    summary = run_one(sch, total_gpus, wl, scheduler_params=scheduler_params.get(sch),
                      engine_params=engine, cluster=cluster,
                      warmup_jobs=warmup_jobs).summary
    return {**summary, "point": point}


def default_workers() -> int:
    return os.cpu_count() or 1


def run_sweep(cfg: ExperimentConfig, workers: Optional[int] = None,
              on_result: Optional[Callable[[Task, Dict[str, Any]], None]] = None,
              ) -> List[Dict[str, Any]]:
    """
    Run every simulation in the sweep and return their summary rows, in
    ``sweep_tasks`` order, each with a ``point`` column (the load point's
    index). ``workers`` processes run them (default ``cfg.workers``, else one
    per CPU); 1 runs them here, one at a time. ``on_result`` is called in this
    process as each run finishes, e.g. to advance a progress bar.
    """
    tasks = sweep_tasks(cfg)
    workers = workers or cfg.workers or default_workers()
    args = (cfg.total_gpus, cfg.scheduler_params, cfg.engine, cfg.cluster, cfg.warmup_jobs)
    rows: List[Optional[Dict[str, Any]]] = [None] * len(tasks)

    if workers == 1 or len(tasks) <= 1:
        for i, task in enumerate(tasks):
            rows[i] = _run_task(task, *args)
            if on_result:
                on_result(task, rows[i])
        return rows  # type: ignore[return-value]

    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = {pool.submit(_run_task, task, *args): i for i, task in enumerate(tasks)}
        for fut in as_completed(futures):
            i = futures[fut]
            rows[i] = fut.result()
            if on_result:
                on_result(tasks[i], rows[i])
    return rows  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Per-run output directories
# ---------------------------------------------------------------------------

def make_run_dir(outdir: str, name: Optional[str] = None,
                 now: Optional[time.struct_time] = None) -> str:
    """
    Create and return ``<outdir>/<YYYYmmdd-HHMMSS>[-<name>]``, adding ``-2``,
    ``-3``... if that exists, so no run overwrites another.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S", now or time.localtime())
    if name:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.")
        if slug:
            stamp += f"-{slug}"
    os.makedirs(outdir, exist_ok=True)
    path, n = os.path.join(outdir, stamp), 1
    while True:
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            path = os.path.join(outdir, f"{stamp}-{n}")


def git_commit() -> Optional[str]:
    """The checked-out commit of this package's repository, if it is in one."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def write_run_info(run_dir: str, cfg: ExperimentConfig, **extra: Any) -> None:
    """
    Save what's needed to reproduce the run: ``config.yaml``, the full config
    with defaults filled in (``--config <run_dir>/config.yaml`` reruns it), and
    ``run.json`` with the package version, git commit and environment.
    """
    cfg.save_yaml(os.path.join(run_dir, "config.yaml"))
    info = {
        "gdaas_sim_version": __version__,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **extra,
    }
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
