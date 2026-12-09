"""Tests for TenantFairScheduler."""
from __future__ import annotations

import math

import pytest

from gdaas_sim.scheduler.fair_share import TenantFairScheduler
from gdaas_sim.sim.engine import Job


def j(job_id, tenant="t0", gpus=1, arrival=0.0):
    return Job(job_id, arrival_time=arrival, duration=5.0,
               gpus_required=gpus, tenant_id=tenant)


def test_fair_share_returns_none_when_empty():
    s = TenantFairScheduler()
    assert s.pick_next(now=0.0, available_gpus=4) is None


def test_fair_share_picks_lowest_usage_tenant():
    """half_life=0: only GPUs running right now count."""
    s = TenantFairScheduler(half_life=0)
    s.on_job_arrival(j("t0j0", "t0"), now=0.0)
    s.on_job_arrival(j("t1j0", "t1"), now=0.0)
    # Simulate t0 already running a job
    s._running_gpu["t0"] = 4
    result = s.pick_next(now=0.0, available_gpus=8)
    assert result.tenant_id == "t1"  # t1 has lower GPU usage


def test_fair_share_dispatched_job_removed():
    s = TenantFairScheduler()
    s.on_job_arrival(j("j0"), now=0.0)
    s.pick_next(now=0.0, available_gpus=4)
    assert s.pick_next(now=0.0, available_gpus=4) is None


def test_fair_share_respects_gpu_constraint():
    s = TenantFairScheduler()
    s.on_job_arrival(j("j_big", gpus=8), now=0.0)
    assert s.pick_next(now=0.0, available_gpus=4) is None


def test_fair_share_running_gpu_tracked():
    s = TenantFairScheduler()
    job = j("j0", "t0", gpus=2)
    s.on_job_arrival(job, now=0.0)
    s.on_job_start(job, now=0.0)
    assert s._running_gpu["t0"] == 2


def test_fair_share_running_gpu_released():
    s = TenantFairScheduler()
    job = j("j0", "t0", gpus=2)
    job.start_time = 0.0
    job.finish_time = 5.0
    s.on_job_start(job, now=0.0)
    s.on_job_finish(job, now=5.0)
    assert "t0" not in s._running_gpu


def test_fair_share_o1_removal():
    """Verify removal is via dict (O(1)) not list.remove (O(n))."""
    s = TenantFairScheduler()
    for i in range(100):
        s.on_job_arrival(j(f"j{i}", "t0"), now=float(i))
    # Pick one job; the remaining 99 should still be in the dict
    s.pick_next(now=100.0, available_gpus=4)
    assert len(s._waiting) == 99


# -------------------------------------------------------------------------
# Decayed usage and weights
# -------------------------------------------------------------------------

def _run_job(s, job, start, finish):
    s.on_job_arrival(job, now=start)
    assert s.pick_next(now=start, available_gpus=8) is job
    s.on_job_start(job, now=start)
    s.on_job_finish(job, now=finish)


def test_default_is_instantaneous():
    assert TenantFairScheduler().half_life == 0


def test_usage_without_decay_is_gpu_time():
    s = TenantFairScheduler(half_life=None)
    _run_job(s, j("a", "t0", gpus=2), 0.0, 10.0)
    assert s.normalized_usage("t0") == pytest.approx(20.0)


def test_usage_decays_with_half_life():
    s = TenantFairScheduler(half_life=10.0)
    _run_job(s, j("a", "t0", gpus=2), 0.0, 10.0)
    accrued = 2 * 10.0 / math.log(2) * 0.5  # integral of 2 * 2^(-(10-s)/10) over [0, 10]
    assert s.normalized_usage("t0") == pytest.approx(accrued)
    s._advance(20.0)  # one more half-life with nothing running
    assert s.normalized_usage("t0") == pytest.approx(accrued / 2)


def test_history_matters_with_decay():
    """t0 used the cluster earlier; with nothing running now, t1 goes first."""
    s = TenantFairScheduler(half_life=100.0)
    _run_job(s, j("old", "t0", gpus=4), 0.0, 10.0)
    s.on_job_arrival(j("t0_next", "t0", arrival=20.0), now=20.0)
    s.on_job_arrival(j("t1_next", "t1", arrival=20.0), now=20.0)
    assert s.pick_next(now=20.0, available_gpus=8).tenant_id == "t1"


def test_instantaneous_forgets_history():
    s = TenantFairScheduler(half_life=0)
    _run_job(s, j("old", "t0", gpus=4), 0.0, 10.0)
    s.on_job_arrival(j("t0_next", "t0", arrival=20.0), now=20.0)
    s.on_job_arrival(j("t1_next", "t1", arrival=20.0), now=20.0)
    assert s.pick_next(now=20.0, available_gpus=8).job_id == "t0_next"  # arrival order


def test_weights_scale_entitlement():
    """t0 (weight 3) running 2 GPUs is below t1 (weight 1) running 1 GPU."""
    s = TenantFairScheduler(weights={"t0": 3.0})
    s._running_gpu.update({"t0": 2, "t1": 1})
    s.on_job_arrival(j("t1_job", "t1"), now=0.0)
    s.on_job_arrival(j("t0_job", "t0"), now=0.0)
    assert s.pick_next(now=0.0, available_gpus=8).tenant_id == "t0"


@pytest.mark.parametrize("kwargs", [{"half_life": -1.0}, {"weights": {"t0": 0.0}}])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        TenantFairScheduler(**kwargs)
