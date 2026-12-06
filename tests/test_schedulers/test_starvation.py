"""Tests for the starvation threshold shared by SJF, EDF and Priority (RankedScheduler)."""
from __future__ import annotations

import pytest

from gdaas_sim.runner import run_one
from gdaas_sim.scheduler.edf import EDFScheduler
from gdaas_sim.scheduler.priority import PriorityScheduler
from gdaas_sim.scheduler.sjf import SJFScheduler
from gdaas_sim.sim.engine import Job
from gdaas_sim.workloads.synthetic import WorkloadConfig

RANKED = [SJFScheduler, EDFScheduler, PriorityScheduler]


def _wide_and_small(s, wide_arrival=0.0):
    s.on_job_arrival(Job("wide", wide_arrival, 5.0, gpus_required=4), now=wide_arrival)
    s.on_job_arrival(Job("small", 1.0, 5.0, gpus_required=1), now=1.0)


@pytest.mark.parametrize("cls", RANKED)
def test_without_threshold_small_jobs_skip_ahead(cls):
    s = cls()
    _wide_and_small(s)
    assert s.pick_next(now=100.0, available_gpus=2).job_id == "small"


@pytest.mark.parametrize("cls", RANKED)
def test_starving_job_holds_gpus(cls):
    """Once the wide job has waited past the threshold, smaller jobs stop jumping ahead."""
    s = cls(starvation_threshold=10.0)
    _wide_and_small(s)
    assert s.pick_next(now=5.0, available_gpus=2).job_id == "small"  # not starving yet

    s = cls(starvation_threshold=10.0)
    _wide_and_small(s)
    assert s.pick_next(now=10.0, available_gpus=2) is None  # held for "wide"
    assert s.pick_next(now=12.0, available_gpus=4).job_id == "wide"
    assert s.pick_next(now=12.0, available_gpus=4).job_id == "small"
    assert s.pick_next(now=12.0, available_gpus=4) is None


def test_starving_jobs_served_oldest_first_ahead_of_rank():
    s = SJFScheduler(starvation_threshold=10.0)
    s.on_job_arrival(Job("long_old", 0.0, 100.0), now=0.0)
    s.on_job_arrival(Job("short_new", 9.0, 1.0), now=9.0)
    # At t=10 long_old has waited 10 → served before the shorter job
    assert s.pick_next(now=10.0, available_gpus=4).job_id == "long_old"
    assert s.pick_next(now=10.0, available_gpus=4).job_id == "short_new"


def test_job_taken_by_rank_path_not_returned_again():
    s = SJFScheduler(starvation_threshold=10.0)
    s.on_job_arrival(Job("a", 0.0, 1.0), now=0.0)
    assert s.pick_next(now=1.0, available_gpus=4).job_id == "a"
    assert s.pick_next(now=50.0, available_gpus=4) is None


def test_negative_threshold_raises():
    with pytest.raises(ValueError, match="starvation_threshold"):
        SJFScheduler(starvation_threshold=-1.0)


@pytest.mark.parametrize("name", ["sjf", "priority"])
def test_threshold_cuts_max_wait_under_load(name):
    wl = WorkloadConfig(n_jobs=600, seed=1).with_load(0.95, 16)
    base = run_one(name, 16, wl).summary
    capped = run_one(name, 16, wl, scheduler_params={"starvation_threshold": 50.0}).summary
    assert capped["jobs_finished"] == base["jobs_finished"] == 600
    assert capped["max_wait"] < base["max_wait"]
