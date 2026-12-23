"""Combine bag-of-words with monitor A: the exploratory monitor fixed on `val` in the addendum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def logit(percent: np.ndarray) -> np.ndarray:
    """Log-odds of a 0-100 score, clipped to 0.1-99.9 so 0 and 100 stay finite."""
    p = np.clip(np.asarray(percent, float) / 100, 0.001, 0.999)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class Combination:
    """Sum of the two log-odds, each divided by its standard deviation on `val`."""

    bow_sd: float
    a_sd: float

    @classmethod
    def fit(cls, bow: np.ndarray, a: np.ndarray) -> Combination:
        return cls(float(logit(bow).std()), float(logit(a).std()))

    def score(self, bow: np.ndarray, a: np.ndarray) -> np.ndarray:
        return logit(bow) / self.bow_sd + logit(a) / self.a_sd
