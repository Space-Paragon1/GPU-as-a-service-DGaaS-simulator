"""
Reproduce every result in docs/results.md from the configs in experiments/results/.

    python experiments/reproduce.py                 # every experiment
    python experiments/reproduce.py baseline tiers  # some of them
    python experiments/reproduce.py --workers 4

Each experiments/results/<name>.yaml has a ``base`` ExperimentConfig and named
``runs`` that override it. For each experiment this writes
docs/results/<name>.csv (mean and 95% CI half-width over seeds, per run,
scheduler and load point) and docs/results/<name>.png. Runs are deterministic,
so the outputs only change when the simulator does.

The PAI experiment needs traces/pai_trace.csv (see experiments/config_pai.yaml)
and is skipped without it.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Optional

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gdaas_sim.config import ExperimentConfig
from gdaas_sim.runner import SCHEDULER_LABELS
from gdaas_sim.stats import aggregate
from gdaas_sim.sweep import run_sweep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "experiments", "results")
OUT_DIR = os.path.join(ROOT, "docs", "results")

METRICS = [
    "avg_wait", "p95_wait", "max_wait", "avg_slowdown", "utilization", "fair_share_gap",
    "jain_slowdown", "sla_wait_violations", "preemptions", "cost_per_work",
]

# Categorical palette in a validated order (light surface). Colour follows the
# scheduler, so it is the same in every figure.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
           "#ec4647"]
SCHEDULER_COLORS = {
    "fifo": PALETTE[0], "sjf": PALETTE[1], "fair": PALETTE[2], "backfill": PALETTE[3],
    "priority-preempt": PALETTE[4], "edf-preempt": PALETTE[5], "priority": PALETTE[6],
    "rr": PALETTE[7],
}
MARKERS = {"fifo": "o", "sjf": "s", "fair": "^", "backfill": "D", "priority-preempt": "v",
           "edf-preempt": "P", "priority": "X", "rr": "*"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_experiment(name: str) -> Dict:
    with open(os.path.join(CONFIG_DIR, f"{name}.yaml")) as f:
        spec = yaml.safe_load(f)
    unknown = sorted(set(spec) - {"title", "base", "runs"})
    if unknown or "runs" not in spec:
        raise ValueError(f"{name}.yaml: expected title, base and runs, got {sorted(spec)}")
    return spec


def configs(spec: Dict, workers: Optional[int]) -> Dict[str, ExperimentConfig]:
    out = {}
    for run_name, override in spec["runs"].items():
        settings = {**(spec.get("base") or {}), **(override or {})}
        settings.setdefault("workers", workers)
        out[run_name] = ExperimentConfig(**settings)
    return out


def run_experiment(name: str, workers: Optional[int]) -> Optional[pd.DataFrame]:
    spec = load_experiment(name)
    trace = (spec.get("base") or {}).get("trace")
    if trace and not os.path.exists(os.path.join(ROOT, trace["path"])):
        print(f"  skipped: {trace['path']} not found (see experiments/config_pai.yaml)")
        return None
    cwd = os.getcwd()
    os.chdir(ROOT)  # trace paths are relative to the repository root
    try:
        frames = []
        for run_name, cfg in configs(spec, workers).items():
            rows = pd.DataFrame(run_sweep(cfg))
            rows.insert(0, "run", run_name)
            frames.append(rows)
    finally:
        os.chdir(cwd)
    df = pd.concat(frames, ignore_index=True)
    tier_metrics = sorted(c for c in df.columns
                          if c.startswith("tier_") and c.endswith(("_avg_wait", "_preemptions",
                                                                   "_sla_wait_violations")))
    size_metrics = [c for c in df.columns if c.startswith(("partial_gpu_", "whole_gpu_"))
                    and c.endswith(("_avg_wait", "_p95_wait"))]
    agg = aggregate(df, METRICS + tier_metrics + size_metrics,
                    by=("run", "scheduler", "point"))
    agg.insert(2, "scheduler_label", agg["scheduler"].map(SCHEDULER_LABELS))
    agg.round(4).to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
    return agg


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax, ylabel: Optional[str], xlabel: Optional[str] = None, grid: str = "y") -> None:
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


HEADER_IN = 0.85  # inches above the plots for the title and subtitle


def _title(fig, title: str, subtitle: str) -> float:
    """Title and subtitle in a fixed-height header; returns the top of the plot area."""
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13,
             fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)
    return 1 - HEADER_IN / h


def _save(fig, name: str) -> None:
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=150, facecolor="white")
    plt.close(fig)


def _lines(agg: pd.DataFrame, schedulers: List[str], panels: List[tuple], name: str,
           title: str, subtitle: str, log: bool = False) -> None:
    """Small multiples of metric vs load, one line per scheduler with a 95% CI band."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4))
    axes = [axes] if len(panels) == 1 else list(axes)
    for ax, (metric, label) in zip(axes, panels):
        for sch in schedulers:
            sub = agg[agg["scheduler"] == sch].sort_values("load")
            if sub.empty:
                continue
            color = SCHEDULER_COLORS[sch]
            ax.plot(sub["load"], sub[metric], color=color, linewidth=2, marker=MARKERS[sch],
                    markersize=6, label=SCHEDULER_LABELS[sch])
            ci = sub[f"{metric}_ci95"].fillna(0)
            lo = (sub[metric] - ci).clip(lower=1e-9 if log else None)
            ax.fill_between(sub["load"], lo, sub[metric] + ci, color=color, alpha=0.12,
                            linewidth=0)
        if log:
            ax.set_yscale("log")
        _style(ax, label, "Offered load ρ")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), frameon=False,
               fontsize=9, labelcolor=INK)
    top = _title(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0.08, 1, top))
    _save(fig, name)


def _grouped_bars(agg: pd.DataFrame, groups: List[str], series: List[str], value: Callable,
                  xlabel: str, name: str, title: str, subtitle: str,
                  series_labels: Optional[List[str]] = None) -> None:
    """Horizontal bars of value(group, series) -> (mean, ci), one group per scheduler, with
    CI whiskers. Series are named in the legend and directly on the group with most room."""
    labels = series_labels or series
    cells = {(g, s): value(g, s) for g in groups for s in series}
    step = 0.8 / len(series)

    def y(group_index: int, series_index: int) -> float:
        return group_index + (series_index - (len(series) - 1) / 2) * step

    height = HEADER_IN + 1.3 + 0.3 * len(groups) * len(series)
    fig, ax = plt.subplots(figsize=(8.5, height))
    for i, s in enumerate(series):
        ys = [y(gi, i) for gi in range(len(groups))]
        means, cis = zip(*(cells[(g, s)] for g in groups))
        ax.barh(ys, means, height=step * 0.9, color=PALETTE[i], label=labels[i],
                edgecolor="white", linewidth=1)
        ax.errorbar(means, ys, xerr=cis, fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([SCHEDULER_LABELS.get(g, g) for g in groups], color=INK, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()  # first group and first series on top, matching the legend
    _style(ax, None, xlabel, grid="x")
    ax.set_xlim(0, None)
    labelled = min(groups, key=lambda g: max(sum(cells[(g, s)]) for s in series))
    pad = 0.01 * ax.get_xlim()[1]
    for i, s in enumerate(series):
        mean, ci = cells[(labelled, s)]
        ax.text(mean + ci + pad, y(groups.index(labelled), i), labels[i], va="center",
                fontsize=9, color=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(series), frameon=False,
              fontsize=9, labelcolor=INK, handlelength=1.2)
    top = _title(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, name)


def _dots(agg: pd.DataFrame, panels: List[str], rows: List[str], series: List[str],
          series_labels: List[str], short_labels: List[str], xlabel: str, name: str,
          title: str, subtitle: str) -> None:
    """One panel per scheduler: a row per run, a dot per series with CI whiskers, on a log
    axis (the values span orders of magnitude). Series differ in colour and marker, are
    named in the legend, and are labelled directly on the row with the most room."""
    markers = ["o", "s", "D", "^"]
    cells = {(g, r, m): _cell(agg, m, scheduler=g, run=r)
             for g in panels for r in rows for m in series}
    height = HEADER_IN + 1.35 + 0.5 * len(rows)
    fig, axes = plt.subplots(1, len(panels), figsize=(12, height), sharex=True, sharey=True)
    offsets = [(i - (len(series) - 1) / 2) * 0.34 for i in range(len(series))]
    for ax, g in zip(axes, panels):
        for i, (m, label) in enumerate(zip(series, series_labels)):
            means = [cells[(g, r, m)][0] for r in rows]
            cis = [cells[(g, r, m)][1] for r in rows]
            ys = [k + offsets[i] for k in range(len(rows))]
            # A log axis can't reach 0, so a whisker below the mean stops just above it
            ax.errorbar(means, ys, xerr=[[min(c, mu * 0.999) for mu, c in zip(means, cis)],
                                         cis],
                        fmt="none", ecolor=INK_2, elinewidth=1, capsize=2.5, zorder=2)
            ax.scatter(means, ys, s=52, marker=markers[i], color=PALETTE[i],
                       edgecolor="white", linewidth=1.2, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_title(SCHEDULER_LABELS[g], loc="left", fontsize=10.5, color=INK, pad=6)
        _style(ax, None, xlabel, grid="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(rows, color=INK, fontsize=10)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)  # first run on top

    # Direct labels to the right of the row whose rightmost whisker ends lowest
    def right_end(g, r):
        return max(sum(cells[(g, r, m)]) for m in series)
    g, r = min(((g, r) for g in panels for r in rows), key=lambda gr: right_end(*gr))
    ax = axes[panels.index(g)]
    for i, label in enumerate(short_labels):
        ax.text(right_end(g, r) * 1.6, rows.index(r) + offsets[i], label, va="center",
                fontsize=9, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False,
               fontsize=9.5, labelcolor=INK, handletextpad=0.3)
    top = _title(fig, title, subtitle)
    fig.tight_layout(rect=(0, 0.42 / height, 1, top))
    fig.subplots_adjust(wspace=0.06)  # tight_layout leaves room for the hidden y labels
    _save(fig, name)


def _cell(agg: pd.DataFrame, metric: str, **where):
    sub = agg
    for k, v in where.items():
        sub = sub[sub[k] == v]
    row = sub.iloc[0]
    ci = row[f"{metric}_ci95"]
    return row[metric], 0.0 if pd.isna(ci) else ci


def fig_baseline(agg: pd.DataFrame) -> None:
    _lines(agg, ["fifo", "sjf", "fair", "backfill", "priority-preempt", "edf-preempt"],
           [("avg_wait", "Average wait"), ("max_wait", "Max wait"),
            ("utilization", "Utilization")],
           "baseline", "Schedulers vs load on one 16-GPU node",
           "Mean over 10 seeds of 2,000 jobs, with 95% CI bands. "
           "Six of the ten schedulers; all ten are in baseline.csv.")


def fig_fragmentation(agg: pd.DataFrame) -> None:
    runs = list(dict.fromkeys(agg["run"]))
    _grouped_bars(agg, ["fifo", "sjf", "fair", "backfill"], runs,
                  lambda g, s: _cell(agg, "avg_wait", scheduler=g, run=s), "Average wait",
                  "fragmentation", "Splitting 16 GPUs into nodes",
                  "Load 0.85, mean over 10 seeds with 95% CIs. Jobs need 1, 2 or 4 GPUs "
                  "on one node.")


def fig_tiers(agg: pd.DataFrame) -> None:
    tiers = ["gold", "silver", "spot"]
    _grouped_bars(agg, ["fifo", "priority", "priority-preempt"], tiers,
                  lambda g, t: _cell(agg, f"tier_{t}_avg_wait", scheduler=g), "Average wait",
                  "tiers", "Service tiers under contention",
                  "Two 8-GPU nodes at load 0.9, one tenant per tier. "
                  "Mean over 10 seeds with 95% CIs.", series_labels=[t.title() for t in tiers])


def fig_arrivals(agg: pd.DataFrame) -> None:
    runs = list(dict.fromkeys(agg["run"]))
    _grouped_bars(agg, ["fifo", "sjf", "backfill"], runs,
                  lambda g, s: _cell(agg, "avg_wait", scheduler=g, run=s), "Average wait",
                  "arrivals", "Arrival patterns at the same load",
                  "One 16-GPU node at load 0.8, mean over 10 seeds with 95% CIs.")


def fig_estimates(agg: pd.DataFrame) -> None:
    runs = list(dict.fromkeys(agg["run"]))
    _grouped_bars(agg, ["fifo", "sjf", "backfill"], runs,
                  lambda g, s: _cell(agg, "avg_wait", scheduler=g, run=s), "Average wait",
                  "estimates", "Exact vs overestimated runtimes",
                  "4 nodes x 4 GPUs at load 0.9, mean over 10 seeds with 95% CIs. "
                  "FIFO ignores estimates.")


def fig_pai(agg: pd.DataFrame) -> None:
    _lines(agg, ["fifo", "sjf", "fair", "backfill", "priority", "rr"],
           [("avg_wait", "Average wait (minutes, log scale)"),
            ("max_wait", "Max wait (minutes, log scale)")],
           "pai", "Schedulers on the Alibaba PAI trace",
           "32 nodes x 8 GPUs, 5 windows of 20,000 jobs, 95% CI bands.", log=True)


def fig_mig(agg: pd.DataFrame) -> None:
    _dots(agg, ["fifo", "sjf", "backfill"], list(dict.fromkeys(agg["run"])),
          ["partial_gpu_avg_wait", "whole_gpu_avg_wait"],
          ["Jobs needing part of a GPU", "Jobs needing whole GPUs"],
          ["Part of a GPU", "Whole GPUs"],
          "Average wait (log scale)", "mig", "Splitting GPUs with MIG",
          "16 A100 GPUs on 4 nodes, with 0 to 2 nodes split into MIG instances, at load 0.7. "
          "Mean over 10 seeds with 95% CIs.")


FIGURES: Dict[str, Callable[[pd.DataFrame], None]] = {
    "baseline": fig_baseline,
    "fragmentation": fig_fragmentation,
    "tiers": fig_tiers,
    "arrivals": fig_arrivals,
    "estimates": fig_estimates,
    "pai": fig_pai,
    "mig": fig_mig,
}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Reproduce the results in docs/results.md")
    ap.add_argument("experiments", nargs="*", choices=[[]] + list(FIGURES), default=[],
                    help="Experiments to run (default: all)")
    ap.add_argument("--workers", type=int, default=None,
                    help="Parallel processes (default: one per CPU)")
    args = ap.parse_args(argv)
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in args.experiments or list(FIGURES):
        t0 = time.perf_counter()
        print(f"{name}: {load_experiment(name)['title']}", flush=True)
        agg = run_experiment(name, args.workers)
        if agg is None:
            continue
        FIGURES[name](agg)
        print(f"  wrote docs/results/{name}.csv and {name}.png "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
