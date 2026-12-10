"""Tests for GPUCluster: nodes, GPU types, placement and allocation."""
from __future__ import annotations

import random

import pytest

from gdaas_sim.cluster.cluster import GPUCluster, GPUType, Node
from gdaas_sim.sim.engine import Job


def _job(jid="j", gpus=1, types=None):
    return Job(jid, 0.0, 1.0, gpus_required=gpus, allowed_gpu_types=types)


def test_single_pool_matches_old_model():
    c = GPUCluster(total_gpus=8)
    assert c.total_gpus == 8 and c.available_gpus == 8 and len(c.nodes) == 1
    a, b = _job("a", 3), _job("b", 4)
    c.allocate(a)
    c.allocate(b)
    assert c.available_gpus == 1
    c.release(a)
    assert c.available_gpus == 4
    c.release(b)
    assert c.available_gpus == 8


def test_over_allocation_and_bad_release_raise():
    c = GPUCluster(total_gpus=4)
    with pytest.raises(RuntimeError):
        c.allocate(_job("big", 5))
    with pytest.raises(RuntimeError):
        c.release(_job("never-started"))
    j = _job("j", 2)
    c.allocate(j)
    with pytest.raises(RuntimeError, match="already placed"):
        c.allocate(j)


def test_constructor_validation():
    with pytest.raises(ValueError):
        GPUCluster(total_gpus=0)
    with pytest.raises(ValueError, match="either total_gpus or nodes"):
        GPUCluster()
    with pytest.raises(ValueError, match="either total_gpus or nodes"):
        GPUCluster(total_gpus=4, nodes=[Node("n", 4)])
    with pytest.raises(ValueError, match="at least one node"):
        GPUCluster(nodes=[])
    with pytest.raises(ValueError, match="Duplicate"):
        GPUCluster(nodes=[Node("n", 4), Node("n", 4)])
    with pytest.raises(ValueError, match="placement"):
        GPUCluster(total_gpus=4, placement="random")
    with pytest.raises(ValueError, match="Unknown GPU type"):
        GPUCluster(nodes=[Node("n", 4, "TPU")])
    with pytest.raises(ValueError):
        Node("n", 0)
    with pytest.raises(ValueError):
        GPUType("x", speed=0)
    with pytest.raises(ValueError):
        GPUType("x", price=-1)


def test_allocate_zero_gpus_raises():
    with pytest.raises(ValueError):
        GPUCluster(total_gpus=4).allocate(_job("z", 0))


def test_gang_placement_needs_one_node():
    c = GPUCluster(nodes=[Node("a", 4), Node("b", 4)])
    c.allocate(_job("x", 3), "a")
    c.allocate(_job("y", 3), "b")
    assert c.available_gpus == 2
    wide = _job("w", 2)
    assert not c.can_place(wide)  # 2 GPUs free in total, but 1 per node
    assert c.could_ever_place(wide)
    assert not c.could_ever_place(_job("huge", 5))


def test_placement_policies():
    def cluster(policy):
        c = GPUCluster(nodes=[Node("a", 8), Node("b", 8), Node("c", 8)], placement=policy)
        c.allocate(_job("fill-b", 6), "b")  # b has 2 free
        c.allocate(_job("fill-c", 3), "c")  # c has 5 free
        return c

    assert cluster("first_fit").allocate(_job("j", 2)).node_id == "a"
    assert cluster("best_fit").allocate(_job("j", 2)).node_id == "b"
    assert cluster("worst_fit").allocate(_job("j", 2)).node_id == "a"
    # released GPUs are counted hypothetically
    c = cluster("best_fit")
    assert [n.node_id for n in c.candidate_nodes(_job("j", 7), released={"c": 2})] == ["c", "a"]
    assert c.can_place(_job("j", 4), "c") and not c.can_place(_job("j", 6), "c")


def test_allocate_on_named_node_checks_fit_and_type():
    c = GPUCluster.from_spec(
        [{"type": "H100", "gpus_per_node": 4}, {"type": "L4", "gpus_per_node": 4}]
    )
    assert [n.node_id for n in c.nodes] == ["h100-0", "l4-0"]
    with pytest.raises(RuntimeError, match="does not fit"):
        c.allocate(_job("j", 1, ("H100",)), "l4-0")
    with pytest.raises(RuntimeError, match="does not fit"):
        c.allocate(_job("j", 5), "h100-0")
    node = c.allocate(_job("j", 1, ("H100",)))
    assert node.node_id == "h100-0" and c.node_of("j") == "h100-0"
    assert list(c.running_job_ids()) == ["j"]


def test_gpu_types_speed_price_and_capacity():
    c = GPUCluster.from_spec(
        [
            {"type": "H100", "nodes": 2, "gpus_per_node": 8},
            {"type": "L4", "nodes": 1, "gpus_per_node": 4},
        ]
    )
    assert c.total_gpus == 20 and c.max_node_gpus == 8
    assert c.gpus_by_type() == {"H100": 16, "L4": 4}
    assert c.effective_gpus == pytest.approx(16 * 2.0 + 4 * 0.35)
    assert c.speed("l4-0") == 0.35 and c.price("h100-1") == 1.8
    assert c.node("l4-0").gpu_type == "L4"
    assert not c.could_ever_place(_job("j", 8, ("L4",)))
    assert c.could_ever_place(_job("j", 4, ("L4",)))


def test_custom_gpu_types_and_from_spec_validation():
    c = GPUCluster.from_spec([{"type": "X1", "gpus_per_node": 2}],
                             gpu_types={"X1": GPUType("X1", speed=3.0, price=5.0)})
    assert c.speed("x1-0") == 3.0
    with pytest.raises(ValueError, match="Unknown node group key"):
        GPUCluster.from_spec([{"gpus_per_node": 2, "count": 3}])
    with pytest.raises(ValueError, match="missing gpus_per_node"):
        GPUCluster.from_spec([{"nodes": 2}])
    assert GPUCluster.from_spec([{"gpus_per_node": 2, "nodes": 3}]).total_gpus == 6


def test_available_gpus_tracks_node_free_counts():
    cluster = GPUCluster(nodes=[Node("a", 4), Node("b", 8), Node("c", 2)])
    rng = random.Random(0)
    running = []
    for i in range(500):
        if running and (rng.random() < 0.5 or cluster.available_gpus == 0):
            cluster.release(running.pop(rng.randrange(len(running))))
        else:
            job = Job(f"j{i}", 0.0, 1.0, gpus_required=rng.choice([1, 2, 4]))
            if cluster.can_place(job):
                cluster.allocate(job)
                running.append(job)
        assert cluster.available_gpus == sum(n.free for n in cluster.nodes)
