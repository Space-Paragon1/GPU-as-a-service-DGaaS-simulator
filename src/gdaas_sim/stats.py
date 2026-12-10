"""
Means with 95% confidence intervals across seeds.

Each seed is an independent replication, so the interval for a metric's mean
uses Student's t with n - 1 degrees of freedom: mean +- t * s / sqrt(n).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

# Two-sided 95% critical values of Student's t, for 1..30 degrees of freedom
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
_Z95 = 1.959964


def t_critical(dof: int) -> float:
    """Two-sided 95% critical value of Student's t with ``dof`` degrees of freedom."""
    if dof < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {dof}")
    if dof <= len(_T95):
        return _T95[dof - 1]
    # Cornish-Fisher expansion around the normal quantile; within 0.001 above 30
    z = _Z95
    return z + (z ** 3 + z) / (4 * dof) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * dof ** 2)


def mean_ci(values: Iterable[float]) -> Tuple[float, float]:
    """
    (mean, half-width of its 95% CI), ignoring missing values. The half-width
    is NaN with fewer than two values, and the mean NaN with none.
    """
    xs = np.asarray([v for v in values if v is not None and not _isnan(v)], dtype=float)
    if xs.size == 0:
        return math.nan, math.nan
    if xs.size == 1:
        return float(xs[0]), math.nan
    half = t_critical(xs.size - 1) * float(xs.std(ddof=1)) / math.sqrt(xs.size)
    return float(xs.mean()), half


def _isnan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


def aggregate(df: pd.DataFrame, metrics: Sequence[str],
              by: Sequence[str] = ("scheduler", "point")) -> pd.DataFrame:
    """
    One row per group (by default scheduler x load point) with the mean
    offered load, the number of seeds, and ``<metric>`` and ``<metric>_ci95``
    (the CI half-width) for each metric.
    """
    rows = []
    for key, group in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["load"] = float(group["load"].mean())
        row["seeds"] = len(group)
        for m in metrics:
            row[m], row[f"{m}_ci95"] = mean_ci(group[m]) if m in group else (math.nan,
                                                                              math.nan)
        rows.append(row)
    return pd.DataFrame(rows)
