"""
Golden-results test: pins the headline metrics of every scheduler for one fixed
configuration. Any change to scheduling or metric behaviour shows up here as a
diff, so it has to be deliberate.

After an intended change, regenerate the file and review the diff:

    python tests/test_golden.py --update
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from gdaas_sim.runner import SCHEDULERS, run_one
from gdaas_sim.workloads.synthetic import WorkloadConfig

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "summary.json"

TOTAL_GPUS = 16
WORKLOAD = WorkloadConfig(n_jobs=400, seed=7).with_load(0.9, TOTAL_GPUS)

PINNED_KEYS = [
    "jobs_finished", "sim_end_time", "utilization", "avg_wait", "p95_wait", "max_wait",
    "avg_slowdown", "sla_wait_violations", "sla_deadline_violations", "jain_slowdown",
    "fair_share_gap", "preemptions", "wasted_gpu_time", "billed_cost", "cost_per_work",
]


def current_results() -> dict:
    out = {}
    for name in SCHEDULERS:
        s = run_one(name, TOTAL_GPUS, WORKLOAD).summary
        out[name] = {k: s[k] for k in PINNED_KEYS}
    return out


@pytest.fixture(scope="module")
def results() -> dict:
    return current_results()


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text())


@pytest.mark.parametrize("scheduler", list(SCHEDULERS))
def test_matches_golden(scheduler, results, golden):
    assert scheduler in golden, f"No golden entry for '{scheduler}'; run with --update"
    actual = results[scheduler]
    for key in PINNED_KEYS:
        expected = golden[scheduler][key]
        if isinstance(expected, int):
            assert actual[key] == expected, f"{scheduler}.{key}"
        else:
            assert actual[key] == pytest.approx(expected, rel=1e-6), f"{scheduler}.{key}"


if __name__ == "__main__":
    if "--update" not in sys.argv:
        sys.exit("Usage: python tests/test_golden.py --update")
    GOLDEN_PATH.parent.mkdir(exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(current_results(), indent=2, sort_keys=True) + "\n")
    print(f"Wrote {GOLDEN_PATH}")
