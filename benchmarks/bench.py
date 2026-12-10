"""
Benchmark: wall time per scheduler on a large synthetic workload.

    python benchmarks/bench.py                      # 100k jobs, load 0.9, 16 GPUs
    python benchmarks/bench.py --n_jobs 20000 --schedulers fifo backfill
    python benchmarks/bench.py --nodes 8 --gpus_per_node 8 --pattern bursty

Prints jobs simulated per second for each scheduler.
"""
from __future__ import annotations

import argparse
import time

from gdaas_sim.runner import SCHEDULERS, run_one
from gdaas_sim.workloads.synthetic import ARRIVAL_PATTERNS, WorkloadConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n_jobs", type=int, default=100_000)
    ap.add_argument("--load", type=float, default=0.9)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--gpus_per_node", type=int, default=16)
    ap.add_argument("--pattern", choices=ARRIVAL_PATTERNS, default="poisson")
    ap.add_argument("--schedulers", nargs="+", choices=list(SCHEDULERS), default=list(SCHEDULERS))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cluster = {"nodes": [{"nodes": args.nodes, "gpus_per_node": args.gpus_per_node}]}
    capacity = args.nodes * args.gpus_per_node
    wl = WorkloadConfig(n_jobs=args.n_jobs, seed=args.seed, arrival_pattern=args.pattern,
                        gpu_req_choices=tuple(g for g in (1, 1, 1, 2, 2, 4)
                                              if g <= args.gpus_per_node))
    wl = wl.with_load(args.load, capacity)
    print(f"{args.n_jobs:,} jobs, load {args.load}, {args.nodes} x {args.gpus_per_node} GPUs, "
          f"{args.pattern} arrivals\n")
    print(f"{'scheduler':18s} {'seconds':>8s} {'jobs/s':>9s} {'avg wait':>9s}")
    for name in args.schedulers:
        t0 = time.perf_counter()
        s = run_one(name, workload=wl, cluster=cluster).summary
        dt = time.perf_counter() - t0
        print(f"{name:18s} {dt:8.2f} {args.n_jobs / dt:9,.0f} {s['avg_wait']:9.2f}", flush=True)


if __name__ == "__main__":
    main()
