import numpy as np

from src.models import SliceRequest
from src.environment.state import StateBuilder


def test_state_dimension(cfg, infra):
    sb = StateBuilder(cfg, infra)

    assert sb.state_dim == 24


def test_state_raw_blocks_empty_queue(cfg, infra):
    sb = StateBuilder(cfg, infra)

    raw = sb.build_raw([], "eMBB")

    assert raw["c_hat"].shape == (6,)
    assert raw["q_z"] == 0.0
    assert raw["t_z"].shape == (2,)
    assert raw["l_z"].shape == (15,)

    assert np.allclose(raw["c_hat"], [16, 16, 32, 32, 64, 64])
    assert np.allclose(raw["t_z"], [0, 0])
    assert np.allclose(raw["l_z"], np.zeros(15))


def test_state_normalized_empty_infra(cfg, infra):
    sb = StateBuilder(cfg, infra)

    obs = sb.build([], "eMBB")

    assert obs.shape == (24,)
    assert np.allclose(obs[:6], np.ones(6))
    assert obs[6] == 0.0
    assert np.allclose(obs[7:9], [0.0, 0.0])


def test_state_queue_statistics_full_mode(cfg, infra, slices):
    sb = StateBuilder(cfg, infra)

    q = [
        SliceRequest(1, slices.get("eMBB")),
        SliceRequest(2, slices.get("eMBB")),
        SliceRequest(3, slices.get("eMBB")),
    ]

    raw = sb.build_raw(q, "eMBB")

    assert raw["q_z"] == 3.0
    assert np.allclose(raw["t_z"], [3 * 5.3, 3 * 4.56])


def test_state_lz_padding(cfg, infra, slices):
    sb = StateBuilder(cfg, infra)

    q = [
        SliceRequest(1, slices.get("URLLC")),
        SliceRequest(2, slices.get("URLLC")),
    ]

    raw = sb.build_raw(q, "URLLC")

    assert raw["l_z"][0] == 10.0
    assert raw["l_z"][1] == 10.0
    assert np.allclose(raw["l_z"][2:], np.zeros(13))


def test_state_remaining_latency_after_partial_user_plane_placement(cfg, infra, slices):
    sb = StateBuilder(cfg, infra)

    req = SliceRequest(1, slices.get("URLLC"))

    # DU on edge, CU on central => consumes edge->central = 20.5 ms.
    # URLLC budget is 10 ms, so remaining should clip to zero.
    req.place(0, "DU")
    req.place(2, "CU")

    raw = sb.build_raw([req], "URLLC")

    assert raw["l_z"][0] == 0.0


def test_state_remaining_mode(cfg_copy, infra, slices):
    cfg_copy["simulation"]["state"]["t_z_mode"] = "remaining"
    sb = StateBuilder(cfg_copy, infra)

    req = SliceRequest(1, slices.get("eMBB"))

    # Place DU, so remaining demand should subtract DU = 3 CPU, 2 RAM.
    req.place(0, "DU")

    raw = sb.build_raw([req], "eMBB")

    assert np.allclose(raw["t_z"], [5.3 - 3.0, 4.56 - 2.0])