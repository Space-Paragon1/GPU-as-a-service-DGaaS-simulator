"""
GDaaS Simulator — Experiment Runner
====================================
Runs a sweep of scheduling algorithms across load points and seeds, writes a CSV
of results, and generates one plot per metric.

Usage
-----
    python experiments/run_experiment.py
    python experiments/run_experiment.py --total_gpus 32 --seeds 1 2 3 4 5
    python experiments/run_experiment.py --loads 0.6 0.8 0.95
    python experiments/run_experiment.py --config experiments/config_default.yaml
"""
from __future__ import annotations

import argparse
import os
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
from gdaas_sim.config import ExperimentConfig
from gdaas_sim.runner import SCHEDULER_LABELS, SCHEDULERS, run_one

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


def _fmt(val: Any, decimals: int = 3) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "-"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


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


def print_summary_table(df: pd.DataFrame, schedulers: List[str]) -> None:
    """Per-scheduler means at the highest load point, where schedulers differ most."""
    top_load = df["load"].max()
    sub = df[df["load"] == top_load]
    summary = sub.groupby("scheduler").mean(numeric_only=True)

    table = Table(
        title=f"[bold]Results at load {top_load:.2f}[/bold] (mean over seeds)",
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
            _fmt(row["avg_wait"], 2),
            _fmt(row["p95_wait"], 2),
            _fmt(row["max_wait"], 1),
            _fmt(row["avg_slowdown"], 2),
            _fmt(row["sla_wait_violations"], 1),
            _fmt(row["jain_slowdown"], 3),
            _fmt(row["fair_share_gap"], 3),
        )
    console.print(table)


def make_plots(df: pd.DataFrame, schedulers: List[str], outdir: str) -> None:
    for metric, ylabel in PLOT_METRICS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for sch in schedulers:
            sub = (
                df[df["scheduler"] == sch]
                .groupby("load")[metric]
                .mean()
                .reset_index()
            )
            if sub.empty:
                continue
            ax.plot(
                sub["load"],
                sub[metric],
                marker="o",
                linewidth=2,
                markersize=7,
                label=SCHEDULER_LABELS.get(sch, sch),
                color=COLORS.get(sch),
            )
        ax.set_xlabel("Offered load ρ (GPU demand / capacity)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel} vs Load", fontsize=14, fontweight="bold")
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig_path = os.path.join(outdir, f"{metric}.png")
        fig.savefig(fig_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        console.print(f"  [green]Wrote[/green] {fig_path}")
    make_cost_tradeoff_plot(df, schedulers, outdir)


def make_cost_tradeoff_plot(df: pd.DataFrame, schedulers: List[str], outdir: str) -> None:
    """
    Fleet cost per unit of work against average wait, one line per scheduler
    through the load points. For a fixed demand, a higher load means a smaller
    cluster: cheaper per unit of work, but jobs wait longer. A scheduler whose
    line sits lower keeps waits down at the same cost.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for sch in schedulers:
        sub = (
            df[df["scheduler"] == sch]
            .groupby("load")[["cost_per_work", "avg_wait"]]
            .mean()
            .reset_index()
            .sort_values("load")
        )
        if sub.empty:
            continue
        ax.plot(sub["cost_per_work"], sub["avg_wait"], marker="o", linewidth=2, markersize=7,
                label=SCHEDULER_LABELS.get(sch, sch), color=COLORS.get(sch))
    if not df.empty:
        # Label each load point once, on the first scheduler's line
        first = df[df["scheduler"] == schedulers[0]].groupby("load")[
            ["cost_per_work", "avg_wait"]].mean()
        for load, row in first.iterrows():
            ax.annotate(f"ρ={load:.2f}", (row["cost_per_work"], row["avg_wait"]),
                        textcoords="offset points", xytext=(6, 6), fontsize=9, alpha=0.7)
    ax.set_xlabel("Fleet cost per unit of work delivered (lower = cheaper)", fontsize=12)
    ax.set_ylabel("Average Wait Time (time units)", fontsize=12)
    ax.set_title("Cost vs Wait: higher load is cheaper but slower", fontsize=14,
                 fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(outdir, "cost_tradeoff.png")
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    console.print(f"  [green]Wrote[/green] {fig_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_config(argv: Optional[List[str]] = None) -> ExperimentConfig:
    ap = argparse.ArgumentParser(
        description="GDaaS Simulator — scheduling algorithm comparison"
    )
    ap.add_argument("--config", default=None,
                    help="Path to a YAML experiment config. Other flags are ignored when set.")
    ap.add_argument("--outdir",        default="experiments/out")
    ap.add_argument("--total_gpus",    type=int,   default=None,
                    help="GPUs on a single node (default 16; use a config for nodes)")
    ap.add_argument("--n_jobs",        type=int,   default=800)
    ap.add_argument("--seeds",         type=int,   nargs="+", default=[1, 2, 3])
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
        return ExperimentConfig.from_yaml(args.config)

    return ExperimentConfig(
        total_gpus=args.total_gpus,
        n_jobs=args.n_jobs,
        schedulers=args.schedulers,
        seeds=args.seeds,
        loads=args.loads,
        arrival_rates=args.arrival_rates,
        outdir=args.outdir,
    )


def main(argv: Optional[List[str]] = None) -> pd.DataFrame:
    try:
        cfg = parse_config(argv)
    except (ValueError, OSError) as e:
        raise SystemExit(f"Error: {e}") from e

    os.makedirs(cfg.outdir, exist_ok=True)
    print_banner()

    workloads = cfg.build_workloads()
    cluster = cfg.build_cluster()
    capacity = cluster.effective_gpus
    total_runs = len(cfg.schedulers) * len(workloads)
    rows: List[dict] = []

    console.print(
        f"\n[dim]Cluster:[/dim] [bold]{cluster.describe()}[/bold]  "
        f"[dim]Jobs/run:[/dim] [bold]{cfg.n_jobs}[/bold]  "
        f"[dim]Total runs:[/dim] [bold]{total_runs}[/bold]\n"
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
        for sch in cfg.schedulers:
            for wl in workloads:
                progress.update(
                    task,
                    description=(
                        f"[cyan]{SCHEDULER_LABELS[sch]:14s}[/cyan]"
                        f" load=[yellow]{wl.offered_load(capacity):.2f}[/yellow]"
                        f" seed=[dim]{wl.seed}[/dim]"
                    ),
                )
                params = cfg.scheduler_params.get(sch)
                rows.append(run_one(
                    sch, cfg.total_gpus, wl, scheduler_params=params, engine_params=cfg.engine,
                    cluster=cfg.cluster,
                ).summary)
                progress.advance(task)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(cfg.outdir, "results.csv")
    df.to_csv(csv_path, index=False)

    console.print(f"\n[green]OK[/green] Wrote [bold]{csv_path}[/bold]\n")
    print_summary_table(df, cfg.schedulers)
    console.print("\n[bold]Generating plots...[/bold]")
    make_plots(df, cfg.schedulers, cfg.outdir)
    console.print(f"\n[bold green]Done![/bold green] Results in [cyan]{cfg.outdir}/[/cyan]")
    return df


if __name__ == "__main__":
    main()
