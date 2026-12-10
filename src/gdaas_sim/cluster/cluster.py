"""
GPU cluster model: nodes of typed GPUs, placement, and admission checks.

A job runs on a single node (gang placement): it needs ``gpus_required`` free
GPUs on one node whose GPU type it accepts. Free GPUs spread across nodes
don't help a job that needs more than any one node has free, which is what
makes placement and backfilling matter.

``GPUCluster(total_gpus=16)`` is one node with 16 GPUs of the default type,
which behaves exactly like the original single-pool model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

PLACEMENT_POLICIES = ("best_fit", "first_fit", "worst_fit")
DEFAULT_GPU_TYPE = "gpu"


@dataclass(frozen=True)
class GPUType:
    """
    A GPU model.

    speed: work done per time unit relative to the reference type (1.0). A job
        of duration d runs for d / speed on this type.
    price: cost per GPU per time unit, used by the cost metrics.
    """

    name: str
    speed: float = 1.0
    price: float = 1.0

    def __post_init__(self) -> None:
        if self.speed <= 0:
            raise ValueError(f"GPU type {self.name}: speed must be > 0, got {self.speed}")
        if self.price < 0:
            raise ValueError(f"GPU type {self.name}: price must be >= 0, got {self.price}")


# Illustrative relative figures (A100 = 1.0), not benchmarks or list prices.
GPU_TYPES: Dict[str, GPUType] = {
    DEFAULT_GPU_TYPE: GPUType(DEFAULT_GPU_TYPE, speed=1.0, price=1.0),
    "L4": GPUType("L4", speed=0.35, price=0.25),
    "A100": GPUType("A100", speed=1.0, price=1.0),
    "H100": GPUType("H100", speed=2.0, price=1.8),
}


@dataclass
class Node:
    node_id: str
    gpus: int
    gpu_type: str = DEFAULT_GPU_TYPE
    free: int = field(init=False)

    def __post_init__(self) -> None:
        if self.gpus <= 0:
            raise ValueError(f"Node {self.node_id}: gpus must be > 0, got {self.gpus}")
        self.free = self.gpus


class GPUCluster:
    """
    A set of nodes, each holding GPUs of one type.

    Build it with ``GPUCluster(total_gpus=16)`` (one node), ``GPUCluster(nodes=[...])``
    or ``GPUCluster.from_spec([{"type": "A100", "nodes": 4, "gpus_per_node": 8}])``.

    placement: which node a job goes to when several fit.
        best_fit (default): the node left with the fewest free GPUs, which keeps
            large holes open for wide jobs.
        first_fit: the first node in order.
        worst_fit: the node with the most free GPUs, spreading load.
    gpu_types: extra or overriding GPUType definitions, by name.
    quotas: maximum GPUs each listed tenant may hold at once, e.g.
        {"tenant_0": 8}. Tenants not listed are unlimited. A job over its
        tenant's quota waits even if GPUs are free.
    """

    def __init__(
        self,
        total_gpus: Optional[int] = None,
        nodes: Optional[Sequence[Node]] = None,
        placement: str = "best_fit",
        gpu_types: Optional[Dict[str, GPUType]] = None,
        quotas: Optional[Dict[str, int]] = None,
    ):
        if (total_gpus is None) == (nodes is None):
            raise ValueError("Give either total_gpus or nodes")
        if total_gpus is not None:
            if total_gpus <= 0:
                raise ValueError("total_gpus must be > 0")
            nodes = [Node("node0", total_gpus)]
        nodes = list(nodes)
        if not nodes:
            raise ValueError("A cluster needs at least one node")
        ids = [n.node_id for n in nodes]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate node ids in {ids}")
        if placement not in PLACEMENT_POLICIES:
            raise ValueError(f"placement must be one of {PLACEMENT_POLICIES}, got {placement!r}")

        self.gpu_types: Dict[str, GPUType] = {**GPU_TYPES, **(gpu_types or {})}
        unknown = sorted({n.gpu_type for n in nodes} - set(self.gpu_types))
        if unknown:
            raise ValueError(f"Unknown GPU type(s) {unknown}. Known: {sorted(self.gpu_types)}")

        quotas = dict(quotas or {})
        bad = {t: q for t, q in quotas.items() if not isinstance(q, int) or q < 1}
        if bad:
            raise ValueError(f"quotas must be whole numbers of GPUs >= 1, got {bad}")
        self.quotas: Dict[str, int] = quotas
        self._tenant_used: Dict[str, int] = {}

        self.nodes: List[Node] = nodes
        self.placement = placement
        self.total_gpus: int = sum(n.gpus for n in nodes)
        # Kept in step by allocate/release, which are the only writers of Node.free
        self._free_total: int = sum(n.free for n in nodes)
        self._by_id: Dict[str, Node] = {n.node_id: n for n in nodes}
        self._order: Dict[str, int] = {n.node_id: i for i, n in enumerate(nodes)}
        self._placed: Dict[str, str] = {}  # job_id -> node_id

    @classmethod
    def from_spec(cls, spec: Sequence[Dict[str, Any]], **kwargs: Any) -> "GPUCluster":
        """
        Build from node groups, e.g.
        ``[{"type": "H100", "nodes": 2, "gpus_per_node": 8}, {"type": "L4", "nodes": 4,
        "gpus_per_node": 4}]``. ``type`` defaults to the generic GPU and ``nodes`` to 1.
        """
        nodes: List[Node] = []
        for group in spec:
            unknown = sorted(set(group) - {"type", "nodes", "gpus_per_node"})
            if unknown:
                raise ValueError(
                    f"Unknown node group key(s) {unknown}; use type, nodes, gpus_per_node"
                )
            if "gpus_per_node" not in group:
                raise ValueError(f"Node group {group} is missing gpus_per_node")
            gpu_type = group.get("type", DEFAULT_GPU_TYPE)
            start = sum(1 for n in nodes if n.gpu_type == gpu_type)
            for i in range(int(group.get("nodes", 1))):
                nodes.append(
                    Node(f"{gpu_type.lower()}-{start + i}", int(group["gpus_per_node"]), gpu_type)
                )
        return cls(nodes=nodes, **kwargs)

    # ------------------------------------------------------------------
    # Capacity
    # ------------------------------------------------------------------

    @property
    def available_gpus(self) -> int:
        """Free GPUs across all nodes. A job may still not fit if they are spread out."""
        return self._free_total

    @property
    def effective_gpus(self) -> float:
        """Capacity in reference-GPU units: sum of GPUs x speed."""
        return sum(n.gpus * self.gpu_types[n.gpu_type].speed for n in self.nodes)

    @property
    def max_node_gpus(self) -> int:
        return max(n.gpus for n in self.nodes)

    def gpus_by_type(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for n in self.nodes:
            out[n.gpu_type] = out.get(n.gpu_type, 0) + n.gpus
        return out

    def describe(self) -> str:
        """Short summary, e.g. '16 GPUs on 2 nodes (H100: 8, A100: 8)'."""
        text = f"{self.total_gpus} GPUs"
        if len(self.nodes) > 1:
            text += f" on {len(self.nodes)} nodes"
        by_type = self.gpus_by_type()
        if list(by_type) != [DEFAULT_GPU_TYPE]:
            text += " (" + ", ".join(f"{t}: {n}" for t, n in by_type.items()) + ")"
        return text

    def node(self, node_id: str) -> Node:
        return self._by_id[node_id]

    def speed(self, node_id: str) -> float:
        return self.gpu_types[self._by_id[node_id].gpu_type].speed

    def price(self, node_id: str) -> float:
        return self.gpu_types[self._by_id[node_id].gpu_type].price

    # ------------------------------------------------------------------
    # Fit checks
    # ------------------------------------------------------------------

    @staticmethod
    def allows(job, node: Node) -> bool:
        """Whether ``job`` accepts ``node``'s GPU type."""
        allowed = getattr(job, "allowed_gpu_types", None)
        return allowed is None or node.gpu_type in allowed

    def could_ever_place(self, job) -> bool:
        """Whether ``job`` could ever start: within its quota, on some empty node."""
        quota = self.quotas.get(job.tenant_id)
        if quota is not None and job.gpus_required > quota:
            return False
        return any(self.allows(job, n) and n.gpus >= job.gpus_required for n in self.nodes)

    def quota_of(self, tenant_id: str) -> Optional[int]:
        return self.quotas.get(tenant_id)

    def tenant_gpus(self, tenant_id: str) -> int:
        """GPUs the tenant's jobs hold right now."""
        return self._tenant_used.get(tenant_id, 0)

    def within_quota(self, job) -> bool:
        """Whether starting ``job`` keeps its tenant within its GPU quota."""
        quota = self.quotas.get(job.tenant_id)
        return quota is None or self.tenant_gpus(job.tenant_id) + job.gpus_required <= quota

    def candidate_nodes(
        self, job, released: Optional[Dict[str, int]] = None
    ) -> List[Node]:
        """
        Nodes where ``job`` fits right now, best first under the placement policy.
        ``released`` adds hypothetically freed GPUs per node id. Empty if the
        job's tenant is at its quota.
        """
        if not self.within_quota(job):
            return []
        extra = released or {}

        def free(n: Node) -> int:
            return n.free + extra.get(n.node_id, 0)

        fits = [n for n in self.nodes if self.allows(job, n) and free(n) >= job.gpus_required]
        if self.placement == "best_fit":
            fits.sort(key=lambda n: (free(n) - job.gpus_required, self._order[n.node_id]))
        elif self.placement == "worst_fit":
            fits.sort(key=lambda n: (-free(n), self._order[n.node_id]))
        return fits

    def can_place(
        self,
        job,
        node_id: Optional[str] = None,
        released: Optional[Dict[str, int]] = None,
    ) -> bool:
        """Whether ``job`` can start now (on ``node_id``, if given)."""
        if not self.within_quota(job):
            return False
        extra = released or {}
        if node_id is not None:
            n = self._by_id[node_id]
            return self.allows(job, n) and n.free + extra.get(node_id, 0) >= job.gpus_required
        # Any node will do, so skip candidate_nodes' sort
        g = job.gpus_required
        return any(n.free + extra.get(n.node_id, 0) >= g and self.allows(job, n)
                   for n in self.nodes)

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(self, job, node_id: Optional[str] = None) -> Node:
        """Place ``job`` on ``node_id`` or, if None, on the policy's choice."""
        if job.gpus_required <= 0:
            raise ValueError("gpus_required must be > 0")
        if job.job_id in self._placed:
            raise RuntimeError(f"Job {job.job_id} is already placed on {self._placed[job.job_id]}")
        if not self.within_quota(job):
            raise RuntimeError(
                f"Job {job.job_id} would put tenant {job.tenant_id} over its quota "
                f"of {self.quotas[job.tenant_id]} GPUs"
            )
        if node_id is None:
            candidates = self.candidate_nodes(job)
            if not candidates:
                raise RuntimeError(f"Not enough GPUs available for job {job.job_id}")
            node = candidates[0]
        else:
            node = self._by_id[node_id]
            if not self.allows(job, node) or node.free < job.gpus_required:
                raise RuntimeError(f"Job {job.job_id} does not fit on node {node_id}")
        node.free -= job.gpus_required
        self._free_total -= job.gpus_required
        self._placed[job.job_id] = node.node_id
        self._tenant_used[job.tenant_id] = self.tenant_gpus(job.tenant_id) + job.gpus_required
        return node

    def release(self, job) -> None:
        """Free the GPUs ``job`` holds."""
        try:
            node = self._by_id[self._placed.pop(job.job_id)]
        except KeyError:
            raise RuntimeError(f"Job {job.job_id} is not running on this cluster") from None
        node.free += job.gpus_required
        self._free_total += job.gpus_required
        self._tenant_used[job.tenant_id] -= job.gpus_required

    def node_of(self, job_id: str) -> Optional[str]:
        return self._placed.get(job_id)

    def running_job_ids(self) -> Iterable[str]:
        return self._placed.keys()


CLUSTER_SPEC_KEYS = ("nodes", "placement", "gpu_types", "quotas")


def build_cluster(
    total_gpus: Optional[int] = None, spec: Optional[Dict[str, Any]] = None
) -> GPUCluster:
    """
    Build a GPUCluster from a config mapping, as used in YAML configs and run_one:

    .. code-block:: yaml

        nodes:                       # node groups; omit for one node of total_gpus
          - {type: H100, nodes: 2, gpus_per_node: 8}
          - {type: L4, nodes: 4, gpus_per_node: 4}
        placement: best_fit          # or first_fit, worst_fit
        gpu_types:                   # add GPU types or override speed/price
          H100: {speed: 2.0, price: 1.8}
        quotas:                      # max GPUs a tenant may hold at once
          tenant_0: 8

    ``total_gpus`` is required when ``nodes`` is absent, and must match the
    node total when both are given.
    """
    spec = dict(spec or {})
    unknown = sorted(set(spec) - set(CLUSTER_SPEC_KEYS))
    if unknown:
        raise ValueError(
            f"Unknown cluster setting(s) {unknown}. Valid options: {list(CLUSTER_SPEC_KEYS)}"
        )
    types: Dict[str, GPUType] = {}
    for name, attrs in (spec.get("gpu_types") or {}).items():
        if not isinstance(attrs, dict) or set(attrs) - {"speed", "price"}:
            raise ValueError(f"gpu_types.{name} must be a mapping of speed and/or price")
        base = GPU_TYPES.get(name, GPUType(name))
        types[name] = GPUType(name, float(attrs.get("speed", base.speed)),
                              float(attrs.get("price", base.price)))
    kwargs: Dict[str, Any] = {
        "placement": spec.get("placement", "best_fit"),
        "gpu_types": types,
        "quotas": spec.get("quotas"),
    }

    if spec.get("nodes"):
        cluster = GPUCluster.from_spec(spec["nodes"], **kwargs)
        if total_gpus is not None and total_gpus != cluster.total_gpus:
            raise ValueError(
                f"total_gpus={total_gpus} doesn't match the {cluster.total_gpus} GPUs "
                f"in the cluster's nodes; set one or the other"
            )
        return cluster
    if total_gpus is None:
        raise ValueError("Give total_gpus or cluster nodes")
    return GPUCluster(total_gpus=total_gpus, **kwargs)
