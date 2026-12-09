"""
Service tiers: the terms a GPU-as-a-Service provider sells to tenants.

A tenant subscribes to a tier, and each of its jobs inherits the tier's
priority, wait-time SLA, price multiplier and whether it may be preempted.
Gold, silver and bronze are on-demand tiers: their jobs are never preempted.
Spot is the cheapest tier: its jobs run on spare capacity and preemptive
schedulers (``priority-preempt``, ``edf-preempt``) evict them to make room
for on-demand work.

The tiers only set job fields. A scheduler that ranks by priority (Priority,
Priority (preemptive)) serves them in tier order; others ignore the priority
but still respect ``preemptible`` and are measured against the SLA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ServiceTier:
    """
    name: tier id, e.g. "gold".
    priority: scheduling priority given to the tier's jobs (higher = sooner).
    max_wait: SLA on queue wait in time units; None = best effort.
    price_multiplier: applied to the GPU price when billing the tier's jobs.
    preemptible: whether preemptive schedulers may evict the tier's jobs.
    """

    name: str
    priority: int
    max_wait: Optional[float]
    price_multiplier: float
    preemptible: bool

    def __post_init__(self) -> None:
        if self.max_wait is not None and self.max_wait < 0:
            raise ValueError(f"Tier {self.name}: max_wait must be >= 0")
        if self.price_multiplier < 0:
            raise ValueError(f"Tier {self.name}: price_multiplier must be >= 0")


# Illustrative terms; real providers' prices and SLAs vary.
SERVICE_TIERS: Dict[str, ServiceTier] = {
    "gold":   ServiceTier("gold",   priority=3, max_wait=2.0,  price_multiplier=2.0,
                          preemptible=False),
    "silver": ServiceTier("silver", priority=2, max_wait=10.0, price_multiplier=1.0,
                          preemptible=False),
    "bronze": ServiceTier("bronze", priority=1, max_wait=None, price_multiplier=0.7,
                          preemptible=False),
    "spot":   ServiceTier("spot",   priority=0, max_wait=None, price_multiplier=0.3,
                          preemptible=True),
}


def apply_tier(job, tier: ServiceTier) -> None:
    """Give ``job`` the tier's service terms."""
    job.tier = tier.name
    job.priority = tier.priority
    job.max_wait = tier.max_wait
    job.price_multiplier = tier.price_multiplier
    job.preemptible = tier.preemptible
