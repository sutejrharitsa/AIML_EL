from __future__ import annotations
import numpy as np
import torch


class GaussianNormalizer:
    def __init__(self, mean: float, std: float, eps: float = 1e-6):
        self.mean, self.std, self.eps = float(mean), float(std), eps

    @classmethod
    def fit(cls, values: np.ndarray):
        return cls(float(values.mean()), float(values.std()))

    def normalize(self, value):
        return (value - self.mean) / (self.std + self.eps)

    def denormalize(self, value):
        return value * (self.std + self.eps) + self.mean

    def state_dict(self):
        return {"mean": self.mean, "std": self.std, "eps": self.eps}

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)
