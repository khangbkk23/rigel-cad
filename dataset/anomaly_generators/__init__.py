"""Registry of synthetic anomaly generators (each returns image, mask, has_anomaly)."""

from .base import AnomalyGeneratorBase
from .destseg import DeSTSegAnomalyGenerator
from .mixed import MixedAnomalyGenerator
from .perlin import PerlinAnomalyGenerator
from .realnet import RealnetAnomalyGenerator
from .superpixel import SuperpixelAnomalyGenerator

_REGISTRY = {
    "superpixel": SuperpixelAnomalyGenerator,
    "perlin": PerlinAnomalyGenerator,
    "destseg": DeSTSegAnomalyGenerator,
    "realnet": RealnetAnomalyGenerator,
    "mixed": MixedAnomalyGenerator,
}


def build_anomaly_generator(cfg: dict) -> AnomalyGeneratorBase:
    name = cfg.get("anomaly_generator", "superpixel").lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown anomaly_generator '{name}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[name](cfg)


__all__ = [
    "AnomalyGeneratorBase",
    "SuperpixelAnomalyGenerator",
    "PerlinAnomalyGenerator",
    "DeSTSegAnomalyGenerator",
    "RealnetAnomalyGenerator",
    "MixedAnomalyGenerator",
    "build_anomaly_generator",
]
