from src.models import SliceRequest
from src.environment.reward import RewardCalculator


def test_r1_constraint_reward(cfg, infra):
    rc = RewardCalculator(cfg, infra)

    assert rc.calculate_constraint_reward(action_valid=True) == 0.0
    assert rc.calculate_constraint_reward(action_valid=False) == -100.0


def test_r2_cost_reward(cfg, infra):
    rc = RewardCalculator(cfg, infra)

    assert rc.calculate_cost_reward(0, action_valid=True) == 1.0
    assert rc.calculate_cost_reward(1, action_valid=True) == 2.0
    assert rc.calculate_cost_reward(2, action_valid=True) == 4.0


def test_r2_awarded_on_violation_by_default(cfg, infra):
    rc = RewardCalculator(cfg, infra)

    assert rc.calculate_cost_reward(0, action_valid=False) == 1.0
    assert rc.calculate_cost_reward(2, action_valid=False) == 4.0


def test_r2_can_be_suppressed_on_violation(cfg_copy, infra):
    cfg_copy["reward"]["r2_cost_efficiency"]["award_on_violation"] = False

    rc = RewardCalculator(cfg_copy, infra)

    assert rc.calculate_cost_reward(2, action_valid=False) == 0.0
    assert rc.calculate_cost_reward(2, action_valid=True) == 4.0


def test_r3_zero_if_slice_incomplete(cfg, infra, slices):
    rc = RewardCalculator(cfg, infra)
    req = SliceRequest(1, slices.get("URLLC"))

    r3, sla = rc.calculate_sla_reward(req, slice_completed=False)

    assert r3 == 0.0
    assert sla is None


def test_r3_positive_when_urllc_sla_met(cfg, infra, slices):
    rc = RewardCalculator(cfg, infra)
    rc.sla_mode = "expected"

    req = SliceRequest(1, slices.get("URLLC"))

    for v in req.vnf_sequence:
        cpu, mem = req.demand(v)
        infra.allocate(0, cpu, mem)
        req.place(0, v)

    r3, sla = rc.calculate_sla_reward(req, slice_completed=True)

    assert r3 == 20.0
    assert sla.satisfied


def test_r3_zero_when_urllc_sla_violated(cfg, infra, slices):
    rc = RewardCalculator(cfg, infra)
    rc.sla_mode = "expected"

    req = SliceRequest(1, slices.get("URLLC"))

    for v in req.vnf_sequence:
        m = 0 if v == "DU" else 2
        cpu, mem = req.demand(v)
        infra.allocate(m, cpu, mem)
        req.place(m, v)

    r3, sla = rc.calculate_sla_reward(req, slice_completed=True)

    assert r3 == 0.0
    assert not sla.satisfied


def test_total_reward_valid_middle_step(cfg, infra, slices):
    rc = RewardCalculator(cfg, infra)

    req = SliceRequest(1, slices.get("URLLC"))

    rb, sla = rc.total_reward(
        action=2,
        action_valid=True,
        request=req,
        slice_completed=False,
    )

    assert rb.r1 == 0.0
    assert rb.r2 == 4.0
    assert rb.r3 == 0.0
    assert rb.total == 4.0
    assert sla is None


def test_total_reward_invalid_action(cfg, infra, slices):
    rc = RewardCalculator(cfg, infra)

    req = SliceRequest(1, slices.get("URLLC"))

    rb, sla = rc.total_reward(
        action=0,
        action_valid=False,
        request=req,
        slice_completed=False,
    )

    assert rb.r1 == -100.0
    assert rb.r2 == 1.0
    assert rb.r3 == 0.0
    assert rb.total == -99.0
    assert sla is None