import itertools
import math

from src.models import SliceRequest


def _place_request(req, infra, placements):
    """placements = {vnf_id: cloud_index}."""
    for v in req.vnf_sequence:
        m = placements[v]
        cpu, mem = req.demand(v)
        infra.allocate(m, cpu, mem)
        req.place(m, v)
    return req


def _expected_user_latency(infra, du_m, cu_m, upf_m):
    return (
        infra.link_latency(du_m, cu_m, mode="expected")
        + infra.link_latency(cu_m, upf_m, mode="expected")
        + infra.dn_latency(upf_m)
    )


def test_request_initial_state(slices):
    req = SliceRequest(1, slices.get("URLLC"))

    assert req.status.value == "pending"
    assert req.current_vnf() == "DU"
    assert req.num_placed == 0
    assert not req.is_complete


def test_request_placement_progression(infra, slices):
    req = SliceRequest(1, slices.get("URLLC"))

    for i, v in enumerate(req.vnf_sequence):
        assert req.current_vnf() == v
        cpu, mem = req.demand(v)
        infra.allocate(0, cpu, mem)
        req.place(0)
        assert req.num_placed == i + 1

    assert req.is_complete
    assert req.status.value == "placed"
    assert req.current_vnf() is None


def test_constraint1_structural_one_cloud_per_vnf(infra, slices):
    req = SliceRequest(1, slices.get("eMBB"))

    for v in req.vnf_sequence:
        cpu, mem = req.demand(v)
        infra.allocate(2, cpu, mem)
        req.place(2, v)

    matrix = req.placement_vector(num_clouds=3)

    assert len(matrix) == 7
    assert all(sum(row) == 1 for row in matrix)


def test_user_plane_latency_all_27_cloud_combinations(infra, slices):
    """Eq.(4) check over all DU/CU/UPF cloud placements."""
    for du_m, cu_m, upf_m in itertools.product([0, 1, 2], repeat=3):
        infra.reset()
        req = SliceRequest(100, slices.get("URLLC"))

        placements = {
            "DU": du_m,
            "CU": cu_m,
            "UPF": upf_m,
            "AMF": 2,
            "SMF": 2,
            "NRF": 2,
            "UUA": 2,
        }

        _place_request(req, infra, placements)

        expected = _expected_user_latency(infra, du_m, cu_m, upf_m)
        actual = req.user_plane_latency(infra, mode="expected")

        assert math.isclose(actual, expected), (du_m, cu_m, upf_m, actual, expected)


def test_urllc_all_edge_sla_satisfied(infra, slices):
    req = SliceRequest(1, slices.get("URLLC"))

    placements = {v: 0 for v in req.vnf_sequence}
    _place_request(req, infra, placements)

    sla = req.evaluate_sla(infra, mode="expected")

    assert sla.satisfied
    assert sla.latency_ok is True
    assert math.isclose(sla.latency_ms, 5.0)


def test_urllc_split_edge_central_sla_violated(infra, slices):
    req = SliceRequest(1, slices.get("URLLC"))

    placements = {v: 2 for v in req.vnf_sequence}
    placements["DU"] = 0

    _place_request(req, infra, placements)

    sla = req.evaluate_sla(infra, mode="expected")

    assert not sla.satisfied
    assert sla.latency_ok is False
    assert math.isclose(sla.latency_ms, 30.5)


def test_mmtc_consolidation_satisfied(infra, slices):
    req = SliceRequest(1, slices.get("mMTC"))

    placements = {v: 2 for v in req.vnf_sequence}
    _place_request(req, infra, placements)

    sla = req.evaluate_sla(infra, mode="expected")

    assert sla.satisfied
    assert sla.consolidated is True
    assert sla.latency_ms is None


def test_mmtc_consolidation_violated(infra, slices):
    req = SliceRequest(1, slices.get("mMTC"))

    placements = {v: 2 for v in req.vnf_sequence}
    placements["DU"] = 0

    _place_request(req, infra, placements)

    sla = req.evaluate_sla(infra, mode="expected")

    assert not sla.satisfied
    assert sla.consolidated is False
    assert sla.latency_ms is None


def test_request_cost_edge_and_central(infra, slices):
    req_edge = SliceRequest(1, slices.get("eMBB"))
    _place_request(req_edge, infra, {v: 0 for v in req_edge.vnf_sequence})
    assert math.isclose(req_edge.cost(infra), 0.072416)

    infra.reset()

    req_central = SliceRequest(2, slices.get("eMBB"))
    _place_request(req_central, infra, {v: 2 for v in req_central.vnf_sequence})
    assert math.isclose(req_central.cost(infra), 0.0072416)


def test_demand_override_only_changes_specified_vnfs(slices):
    req = SliceRequest(
        1,
        slices.get("eMBB"),
        demand_override={
            "DU": {"cpu_cores": 0.123, "memory_gib": 9.876},
            "UPF": {"cpu_cores": 0.222, "memory_gib": 8.888},
        },
    )

    assert req.demand("DU") == (0.123, 9.876)
    assert req.demand("UPF") == (0.222, 8.888)

    # CU not overridden, so it should remain the OAI default
    assert req.demand("CU") == (0.5, 0.512)