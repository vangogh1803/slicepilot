import math


def test_vnf_catalog_has_exact_paper_vnfs(vnfs):
    assert len(vnfs) == 7
    assert set(vnfs.ids) == {"NRF", "UUA", "AMF", "SMF", "UPF", "CU", "DU"}


def test_user_and_control_plane_sets(vnfs):
    assert [v.id for v in vnfs.user_plane] == ["DU", "CU", "UPF"]
    assert {v.id for v in vnfs.control_plane} == {"NRF", "UUA", "AMF", "SMF"}


def test_vnf_resource_totals(vnfs):
    assert math.isclose(vnfs.total_cpu(), 5.30)
    assert math.isclose(vnfs.total_memory(), 4.56)
    assert math.isclose(vnfs.total_cost_weight(), 7.2416)


def test_vnf_placement_order(vnfs):
    assert vnfs.placement_order == ["DU", "CU", "UPF", "AMF", "SMF", "NRF", "UUA"]


def test_slice_catalog_has_three_types(slices):
    assert set(slices.ids) == {"eMBB", "URLLC", "mMTC"}


def test_slice_probabilities(slices):
    probs = slices.probabilities()

    assert probs["eMBB"] == 0.3
    assert probs["URLLC"] == 0.2
    assert probs["mMTC"] == 0.5
    assert abs(sum(probs.values()) - 1.0) < 1e-12


def test_slice_latency_budgets(slices):
    assert slices.get("eMBB").latency_budget_ms == 20.0
    assert slices.get("URLLC").latency_budget_ms == 10.0
    assert slices.get("mMTC").latency_budget_ms == 50.0


def test_slice_constraint_activation(slices):
    embb = slices.get("eMBB")
    urllc = slices.get("URLLC")
    mmtc = slices.get("mMTC")

    assert embb.latency_constraint_active
    assert not embb.consolidation_constraint_active

    assert urllc.latency_constraint_active
    assert not urllc.consolidation_constraint_active

    assert not mmtc.latency_constraint_active
    assert mmtc.consolidation_constraint_active


def test_slice_reward_delta3(slices):
    assert slices.get("eMBB").delta3 == 15.0
    assert slices.get("URLLC").delta3 == 20.0
    assert slices.get("mMTC").delta3 == 10.0


def test_slice_demand_totals(slices):
    for sid in ["eMBB", "URLLC", "mMTC"]:
        st = slices.get(sid)
        assert math.isclose(st.total_cpu(), 5.30)
        assert math.isclose(st.total_memory(), 4.56)
        assert math.isclose(st.total_cost_weight(), 7.2416)


def test_slice_user_plane_sequence(slices):
    for sid in ["eMBB", "URLLC", "mMTC"]:
        assert slices.get(sid).user_plane_sequence() == ["DU", "CU", "UPF"]


def test_slice_placement_sequence(slices):
    expected = ["DU", "CU", "UPF", "AMF", "SMF", "NRF", "UUA"]

    for sid in ["eMBB", "URLLC", "mMTC"]:
        assert slices.get(sid).placement_sequence() == expected