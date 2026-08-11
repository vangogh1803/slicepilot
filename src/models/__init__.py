"""Domain models for the SlicePilot reproduction (Phase 2)."""
from .vnf import VNF, VNFCatalog, USER_PLANE, CONTROL_PLANE
from .infrastructure import (Cloud, Infrastructure, LatencyLink, ResourceError)
from .slice import SliceType, SliceCatalog, TrafficProfile
from .request import SliceRequest, RequestStatus, SLAResult

__all__ = [
    "VNF", "VNFCatalog", "USER_PLANE", "CONTROL_PLANE",
    "Cloud", "Infrastructure", "LatencyLink", "ResourceError",
    "SliceType", "SliceCatalog", "TrafficProfile",
    "SliceRequest", "RequestStatus", "SLAResult",
    "build_models",
]


def build_models(cfg: dict, rng=None):
    """One-call factory: cfg -> (VNFCatalog, SliceCatalog, Infrastructure)."""
    vnf_catalog = VNFCatalog.from_config(cfg)
    slice_catalog = SliceCatalog.from_config(cfg, vnf_catalog)
    infra = Infrastructure.from_config(cfg, rng=rng)
    return vnf_catalog, slice_catalog, infra

