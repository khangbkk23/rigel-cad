# dataset/anomaly_generators/base.py
"""Base class of the synthetic anomaly generators."""

from abc import ABC, abstractmethod

import numpy as np


class AnomalyGeneratorBase(ABC):
    def __init__(self, cfg: dict):
        self.cfg = cfg

    @abstractmethod
    def generate(
        self,
        img_np: np.ndarray,  # (H, W, 3), float32, [0-255]
        category: str,
    ):
        """
        Returns
        -------
        result_img_np : np.ndarray  (H, W, 3), float32
        mask_np       : np.ndarray  (H, W),    float32 ∈ {0.0, 1.0}
        has_anomaly   : bool
        """
        ...
