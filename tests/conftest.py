import copy
from pathlib import Path

import numpy as np
import pytest

from src.utils.config import load_all_configs
from src.utils.seeding import make_rng
from src.models import build_models, SliceRequest
from src.environment import SlicePlacementEnv
from src.data.generator import ScenarioGenerator
from src.data.loader import Module2Lookup


@pytest.fixture(scope="session")
def project_root():
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_all_configs()


@pytest.fixture()
def cfg_copy(cfg):
    """Mutable copy for tests that change config values."""
    return copy.deepcopy(cfg)


@pytest.fixture()
def rng(cfg):
    return make_rng(cfg["simulation"]["seeds"]["base_seed"])


@pytest.fixture()
def models(cfg, rng):
    """Returns (vnf_catalog, slice_catalog, infrastructure)."""
    return build_models(cfg, rng=rng)


@pytest.fixture()
def vnfs(models):
    return models[0]


@pytest.fixture()
def slices(models):
    return models[1]


@pytest.fixture()
def infra(models):
    return models[2]


@pytest.fixture()
def env(cfg, models):
    vnfs, slices, infra = models
    return SlicePlacementEnv(cfg, vnfs, slices, infra, agent_scope=None)


@pytest.fixture()
def generator(cfg, slices):
    return ScenarioGenerator(
        cfg,
        slices,
        module2=None,
        rng=make_rng(cfg["simulation"]["seeds"]["train_seed"]),
    )


@pytest.fixture()
def one_urllc(slices):
    return [SliceRequest(request_id=1, slice_type=slices.get("URLLC"))]


@pytest.fixture()
def one_embb(slices):
    return [SliceRequest(request_id=2, slice_type=slices.get("eMBB"))]


@pytest.fixture()
def one_mmtc(slices):
    return [SliceRequest(request_id=3, slice_type=slices.get("mMTC"))]


@pytest.fixture()
def module2_lookup_or_none(cfg, project_root):
    path = project_root / "data" / "generated" / "module2_vnf_resources.csv"
    if not path.exists():
        return None
    return Module2Lookup.from_csv(cfg, path, rng=make_rng(123))