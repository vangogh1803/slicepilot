import math

import numpy as np
import pytest

from src.models.infrastructure import ResourceError


def test_cloud_capacities_and_ids(infra):
    assert infra.M == 3
    assert infra.cloud_ids == ["edge", "distributed", "central"]

    assert infra[0].cpu_cores == 16
    assert infra[1].cpu_cores == 32
    assert infra[2].cpu_cores == 64

    assert infra[0].memory_gib == 16
    assert infra[1].memory_gib == 32
    assert infra[2].memory_gib == 64

    assert sum(c.cpu_cores for c in infra.clouds) == 112
    assert sum(c.memory_gib for c in infra.clouds) == 112


def test_capacity_vector_and_available_vector(infra):
    assert np.allclose(infra.capacity_vector(), [16, 16, 32, 32, 64, 64])
    assert np.allclose(infra.available_vector(), [16, 16, 32, 32, 64, 64])

    infra.allocate(0, 3.0, 2.0)
    assert np.allclose(infra.available_vector(), [13, 14, 32, 32, 64, 64])


def test_allocate_release_roundtrip(infra):
    infra.allocate(0, 10.0, 8.0)

    assert infra[0].used_cpu == 10.0
    assert infra[0].used_memory == 8.0
    assert infra[0].available_cpu == 6.0
    assert infra[0].available_memory == 8.0

    infra.release(0, 10.0, 8.0)

    assert infra[0].used_cpu == 0.0
    assert infra[0].used_memory == 0.0


def test_capacity_constraint_cpu_and_ram(infra):
    infra.allocate(0, 15.0, 15.0)

    assert infra.can_host(0, 1.0, 1.0)
    assert not infra.can_host(0, 1.1, 1.0)
    assert not infra.can_host(0, 1.0, 1.1)

    with pytest.raises(ResourceError):
        infra.allocate(0, 1.1, 1.0)

    with pytest.raises(ResourceError):
        infra.allocate(0, 1.0, 1.1)


def test_release_more_than_allocated_raises(infra):
    infra.allocate(1, 2.0, 2.0)

    with pytest.raises(ResourceError):
        infra.release(1, 3.0, 1.0)

    with pytest.raises(ResourceError):
        infra.release(1, 1.0, 3.0)


def test_snapshot_restore(infra):
    snap = infra.snapshot()

    infra.allocate(0, 1.0, 1.0)
    infra.allocate(1, 2.0, 2.0)

    assert infra[0].used_cpu == 1.0
    assert infra[1].used_cpu == 2.0

    infra.restore(snap)

    assert infra[0].used_cpu == 0.0
    assert infra[1].used_cpu == 0.0


def test_latency_expected_values(infra):
    assert infra.link_latency(0, 0, mode="expected") == 0.0
    assert infra.link_latency(1, 1, mode="expected") == 0.0
    assert infra.link_latency(2, 2, mode="expected") == 0.0

    assert infra.link_latency(0, 1, mode="expected") == 0.5
    assert infra.link_latency(1, 0, mode="expected") == 0.5

    assert infra.link_latency(1, 2, mode="expected") == 20.0
    assert infra.link_latency(2, 1, mode="expected") == 20.0

    assert infra.link_latency(0, 2, mode="expected") == 20.5
    assert infra.link_latency(2, 0, mode="expected") == 20.5


def test_latency_sampling_reasonable(infra):
    samples = np.array([infra.link_latency(0, 1, mode="sampled") for _ in range(3000)])

    assert abs(samples.mean() - 0.5) < 0.02
    assert abs(samples.std() - 0.1) < 0.02
    assert (samples >= 0).all()


def test_dn_latency(infra):
    assert [infra.dn_latency(i) for i in range(3)] == [5.0, 7.5, 10.0]


def test_eq6_cost_product(infra):
    # DU on central: lambda=0.001, cpu=3, mem=2
    assert math.isclose(infra.vnf_cost(2, 3.0, 2.0), 0.006)

    # DU on edge: lambda=0.010, cpu=3, mem=2
    assert math.isclose(infra.vnf_cost(0, 3.0, 2.0), 0.06)


def test_cost_order_edge_distributed_central(infra):
    cpu, mem = 3.0, 2.0

    edge = infra.vnf_cost(0, cpu, mem)
    dist = infra.vnf_cost(1, cpu, mem)
    central = infra.vnf_cost(2, cpu, mem)

    assert edge > dist > central
    assert math.isclose(edge, 10 * central)