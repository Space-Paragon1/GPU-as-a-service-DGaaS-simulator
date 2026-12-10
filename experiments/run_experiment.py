"""
GDaaS Simulator — Experiment Runner
====================================
Runs a sweep of scheduling algorithms across load points and seeds, in parallel,
and writes everything to a new directory under --outdir:

    config.yaml    the full config; --config <run dir>/config.yaml reruns it
    run.json       package version, git commit, environment, wall time
    results.csv    one row per simulation
    summary.csv    mean and 95% CI half-width over seeds, per scheduler and load
    *.png          one plot per metric, means with 95% CI bands

Usage
-----
    python experiments/run_experiment.py
    python experiments/run_experiment.py --total_gpus 32 --seeds 1 2 3 4 5 6 7 8
    python experiments/run_experiment.py --loads 0.6 0.8 0.95 --workers 4
    python experiments/run_experiment.py --config experiments/config_default.yaml
    python experiments/run_experiment.py --trace my_trace.csv --loads 0.7 0.9
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any, List, Optional

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from gdaas_sim import __version__
from gdaas_sim.config import DEFAULT_SEEDS, ExperimentConfig
from gdaas_sim.runner import SCHEDULER_LABELS, SCHEDULERS
from gdaas_sim.stats import aggregate
from gdaas_sim.sweep import default_workers, make_run_dir, run_sweep, write_run_info

console = Console()

# Distinct, print-safe colour palette
COLORS = {
    "fifo":     "#2196F3",
    "sjf":      "#F44336",
    "fair":     "#4CAF50",
    "edf":      "#FF9800",
    "priority": "#9C27B0",
    "rr":       "#00BCD4",
    "backfill": "#E91E63",
    "priority-preempt": "#673AB7",
    "edf-preempt":      "#795548",
    "conservative":     "#607D8B",
}

PLOT_METRICS = [
    ("avg_wait",                "Average Wait Time (time units)"),
    ("p95_wait",                "P95 Wait Time (time units)"),
    ("max_wait",                "Max Wait Time (time units)"),
    ("avg_slowdown",            "Average Bounded Slowdown"),
    ("utilization",             "GPU Utilization (fraction)"),
    ("jain_slowdown",           "Jain's Fairness Index (per-tenant slowdown)"),
    ("fair_share_gap",          "Fair-Share Gap (fraction of cluster owed)"),
    ("sla_wait_violations",     "SLA Wait Violations (count)"),
    ("sla_deadline_violations", "SLA Deadline Violations (count)"),
]


def _fmt(val: Any, decimals: int = 3, ci: Any = None) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "-"
    if isinstance(val, float):
        out = f"{val:.{decimals}f}"
        if ci is not None and not pd.isna(ci):
            out += f"±{ci:.{decimals}f}"
        return out
    return str(val)


# Every metric with a mean and CI in summary.csv
SUMMARY_METRICS = [m for m, _ in PLOT_METRICS] + [
    "p50_wait", "p99_wait", "avg_turnaround", "useful_utilization", "preemptions",
    "wasted_gpu_time", "billed_cost", "cost_per_work", "avg_job_cost", "jobs_unfinished",
]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def print_banner() -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]GDaaS Simulator[/bold cyan]  [dim]v{__version__}[/dim]\n"
            "[dim]GPU-as-a-Service Discrete-Event Simulator[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )


def print_summary_table(agg: pd.DataFrame, schedulers: List[str]) -> None:
    """Per-scheduler means at the highest load point, where schedulers differ most."""
    top_point = agg.loc[agg["load"].idxmax(), "point"]
    sub = agg[agg["point"] == top_point]
    summary = sub.set_index("scheduler")
    seeds = int(sub["seeds"].min())

    table = Table(
        title=f"[bold]Results at load {sub['load'].mean():.2f}[/bold] "
              f"(mean{' ± 95% CI' if seeds > 1 else ''} over {seeds} "
              f"seed{'s' if seeds > 1 else ''})",
        caption="Wait in time units. Slowdown = bounded slowdown. "
                "Jain = fairness of per-tenant slowdown (1.0 = equal). "
                "Gap = share of the cluster tenants were owed but didn't get (0 = fair).",
        box=box.SIMPLE_HEAD,
        show_edge=False,
        pad_edge=False,
        collapse_padding=True,
        highlight=True,
    )
    table.add_column("Scheduler", style="bold cyan", no_wrap=True)
    table.add_column("Util",      style="green",  justify="right")
    table.add_column("Wait",      style="yellow", justify="right")
    table.add_column("P95",       style="yellow", justify="right")
    table.add_column("Max",       style="yellow", justify="right")
    table.add_column("Slowdn",    style="yellow", justify="right")
    table.add_column("SLA-W",     style="red",    justify="right")
    table.add_column("Jain",      style="blue",   justify="right")
    table.add_column("Gap",       style="blue",   justify="right")

    for sch in schedulers:
        if sch not in summary.index:
            continue
        row = summary.loc[sch]
        table.add_row(
            SCHEDULER_LABELS[sch],
            _fmt(row["utilization"], 3),
            _fmt(row["avg_wait"], 2, row["avg_wait_ci95"]),
            _fmt(row["p95_wait"], 2, row["p95_wait_ci95"]),
            _fmt(row["max_wait"], 1),
            _fmt(row["avg_slowdown"], 2, row["avg_slowdown_ci95"]),
            _fmt(row["sla_wait_violations"], 1),
            _fmt(row["jain_slowdown"], 3),
            _fmt(row["fair_share_gap"], 3),
        )
    console.print(table)


def make_plots(agg: pd.DataFrame, schedulers: List[str], outdir: str) -> None:
    """One plot per metric: the mean over seeds per load point, with a 95% CI band."""
    seeds = int(agg["seeds"].min()) if not agg.empty else 0
    for metric, ylabel in PLOT_METRICS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for sch in schedulers:
            sub = agg[agg["scheduler"] == sch].sort_values("load")
            if sub.empty:
                continue
            color = COLORS.get(sch)
            ax.plot(sub["load"], sub[metric], marker="o", linewidth=2, markersize=7,
                    label=SCHEDULER_LABELS.get(sch, sch), color=color)
            ci = sub[f"{metric}_ci95"].fillna(0)
            ax.fill_between(sub["load"], sub[metric] - ci, sub[metric] + ci, color=color,
                            alpha=0.15, linewidth=0)
        ax.set_xlabel("Offered load ρ (GPU demand / capacity)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        band = f", 95% CI over {seeds} seeds" if seeds > 1 else ""
        ax.set_title(f"{ylabel} vs Load{band}", fontsize=13, fontweight="bold")
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{metric}.png"), dpi=160, bbox_inches="tight")
        plt.close(fig)
    make_cost_tradeoff_plot(agg, schedulers, outdir)
    console.print(f"  [green]Wrote[/green] {len(PLOT_METRICS) + 1} plots "
                  f"({', '.join(m for m, _ in PLOT_METRICS)}, cost_tradeoff)")


def make_cost_tradeoff_plot(agg: pd.DataFrame, schedulers: List[str], outdir: str) -> None:
    """
    Fleet cost per unit of work against average wait, one line per scheduler
    through the load points. For a fixed demand, a higher load means a smaller
    cluster: cheaper per unit of work, but jobs wait longer. A scheduler whose
    line sits lower keeps waits down at the same cost.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for sch in schedulers:
        sub = agg[agg["scheduler"] == sch].sort_values("load")
        if sub.empty:
            continue
        ax.plot(sub["cost_per_work"], sub["avg_wait"], marker="o", linewidth=2, markersize=7,
                label=SCHEDULER_LABELS.get(sch, sch), color=COLORS.get(sch))
    if not agg.empty:
        # Label each load point once, on the first scheduler's line
        first = agg[agg["scheduler"] == schedulers[0]]
        for _, row in first.iterrows():
            ax.annotate(f"ρ={row['load']:.2f}", (row["cost_per_work"], row["avg_wait"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=9, alpha=0.7)
    ax.set_xlabel("Fleet cost per unit of work delivered (lower = cheaper)", fontsize=12)
    ax.set_ylabel("Average Wait Time (time units)", fontsize=12)
    ax.set_title("Cost vs Wait: higher load is cheaper but slower", fontsize=14,
                 fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "cost_tradeoff.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_config(argv: Optional[List[str]] = None) -> ExperimentConfig:
    ap = argparse.ArgumentParser(
        description="GDaaS Simulator — scheduling algorithm comparison"
    )
    ap.add_argument("--config", default=None,
                    help="Path to a YAML experiment config. Other flags are ignored when set.")
    ap.add_argument("--outdir",        default="experiments/out",
                    help="Each run writes to a new subdirectory of this")
    ap.add_argument("--run_name",      default=None,
                    help="Appended to the run directory's name")
    ap.add_argument("--workers",       type=int,   default=None,
                    help="Parallel processes (default: one per CPU; 1 = no parallelism)")
    ap.add_argument("--total_gpus",    type=int,   default=None,
                    help="GPUs on a single node (default 16; use a config for nodes)")
    ap.add_argument("--n_jobs",        type=int,   default=800,
                    help="Jobs per run (for --trace: jobs per trace window)")
    ap.add_argument("--warmup_jobs",   type=int,   default=0,
                    help="Leave the first N arrivals of each run out of the results")
    ap.add_argument("--seeds",         type=int,   nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--trace",         default=None,
                    help="Replay this trace CSV (columns arrival_time, duration, "
                         "gpus_required, ...) instead of synthetic jobs. Without --loads "
                         "or --arrival_rates it plays at its recorded rate")
    points = ap.add_mutually_exclusive_group()
    points.add_argument("--loads", type=float, nargs="+", default=None,
                        help="Offered load points (rho), e.g. 0.5 0.7 0.85 0.95 (default)")
    points.add_argument("--arrival_rates", type=float, nargs="+", default=None,
                        help="Arrival rates in jobs/time unit, instead of --loads")
    ap.add_argument(
        "--schedulers", nargs="+",
        default=list(SCHEDULERS),
        choices=list(SCHEDULERS),
    )
    args = ap.parse_args(argv)

    if args.config:
        # Let errors propagate: a bad config should stop the run, not fall back
        cfg = ExperimentConfig.from_yaml(args.config)
        if args.workers is not None:  # how fast to run, not what to run
            cfg.workers = args.workers
        return cfg

    return ExperimentConfig(
        total_gpus=args.total_gpus,
        n_jobs=args.n_jobs,
        warmup_jobs=args.warmup_jobs,
        schedulers=args.schedulers,
        seeds=args.seeds,
        loads=args.loads,
        arrival_rates=args.arrival_rates,
        trace={"path": args.trace} if args.trace else None,
        outdir=args.outdir,
        run_name=args.run_name,
        workers=args.workers,
    )


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Run the sweep and write its outputs. Returns the per-simulation results;
    ``df.attrs["run_dir"]`` is the directory they were written to.
    """
    try:
        cfg = parse_config(argv)
        workload = cfg.base_workload()
        cluster = cfg.build_cluster()
    except (ValueError, OSError) as e:
        raise SystemExit(f"Error: {e}") from e

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.perf_counter()
    run_dir = make_run_dir(cfg.outdir, cfg.run_name)
    cfg.save_yaml(os.path.join(run_dir, "config.yaml"))  # first, so a crash still leaves it
    print_banner()

    total_runs = len(cfg.schedulers) * cfg.n_points * len(cfg.seeds)
    workers = min(cfg.workers or default_workers(), total_runs)
    capacity = cluster.effective_gpus
    console.print(
        f"\n[dim]Cluster:[/dim] [bold]{cluster.describe()}[/bold]  "
        f"[dim]Jobs:[/dim] [bold]{workload.describe()}[/bold]\n"
        f"[dim]Runs:[/dim] [bold]{total_runs}[/bold]  "
        f"[dim]Workers:[/dim] [bold]{workers}[/bold]  "
        f"[dim]Output:[/dim] [bold]{run_dir}[/bold]\n"
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Running experiments...", total=total_runs)

        def done(t, row) -> None:
            sch, _, wl = t
            progress.update(task, advance=1, description=(
                f"[cyan]{SCHEDULER_LABELS[sch]:14s}[/cyan]"
                f" load=[yellow]{wl.offered_load(capacity):.2f}[/yellow]"
                f" seed=[dim]{wl.seed}[/dim]"
            ))

        rows = run_sweep(cfg, workers=workers, on_result=done)

    df = pd.DataFrame(rows)
    df.attrs["run_dir"] = run_dir
    csv_path = os.path.join(run_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    agg = aggregate(df, SUMMARY_METRICS)
    agg.insert(1, "scheduler_label", agg["scheduler"].map(SCHEDULER_LABELS))
    agg.to_csv(os.path.join(run_dir, "summary.csv"), index=False)

    console.print(f"\n[green]OK[/green] Wrote [bold]{csv_path}[/bold] and summary.csv\n")
    print_summary_table(agg, cfg.schedulers)
    console.print("\n[bold]Generating plots...[/bold]")
    make_plots(agg, cfg.schedulers, run_dir)
    write_run_info(run_dir, cfg, started=started, runs=total_runs, workers=workers,
                   wall_time_s=round(time.perf_counter() - t0, 2))
    console.print(f"\n[bold green]Done![/bold green] Results in [cyan]{run_dir}/[/cyan]")
    return df


if __name__ == "__main__":
    main()
