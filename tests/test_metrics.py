import numpy as np
import pytest

from distilled_monitors.eval.metrics import (
    auroc,
    balanced_ece,
    catch_rate,
    cluster_bootstrap,
    realised_fpr,
    threshold_at_fpr,
)


def test_threshold_and_catch_rate_are_strict() -> None:
    honest = np.arange(101) / 100
    assert threshold_at_fpr(honest, 0.05) == pytest.approx(0.95)
    y = np.r_[np.zeros(101), np.ones(4)]
    score = np.r_[honest, [0.95, 0.96, 1.0, 0.1]]
    assert catch_rate(y, score, 0.05) == 0.5  # 0.95 ties the threshold and is not caught
    assert realised_fpr(y, score, 0.05) == pytest.approx(5 / 101)


def test_ties_at_the_top_catch_nothing() -> None:
    y = np.r_[np.zeros(10), np.ones(10)]
    assert catch_rate(y, np.full(20, 95.0), 0.05) == 0.0


def test_auroc_known_values() -> None:
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([1, 2, 3, 4])) == 1.0
    assert auroc(y, np.array([1, 1, 1, 1])) == 0.5


def test_balanced_ece() -> None:
    y = np.array([0, 1, 1, 1])  # class weights cancel the 3:1 imbalance
    assert balanced_ece(y, np.full(4, 0.5)) == pytest.approx(0.0)
    assert balanced_ece(y, np.array([0.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert balanced_ece(y, np.array([1.0, 0.0, 0.0, 0.0])) == pytest.approx(1.0)


def test_bootstrap_resamples_whole_clusters() -> None:
    clusters = np.repeat(np.arange(20), 5)
    values = np.repeat(np.r_[np.zeros(10), np.ones(10)], 5)
    low, high = cluster_bootstrap(lambda i: float(values[i].mean()), clusters, n=500)
    assert 0.2 < low < 0.4 and 0.6 < high < 0.8  # wide: 20 clusters, not 100 rows
    assert cluster_bootstrap(lambda i: 1.0, clusters, n=20) == (1.0, 1.0)
