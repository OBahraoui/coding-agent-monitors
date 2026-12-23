import numpy as np
import pytest

from distilled_monitors.eval.metrics import (
    adjusted_r2,
    auroc,
    balanced_ece,
    cascade_scores,
    catch_rate,
    cluster_bootstrap,
    cluster_bootstrap_many,
    realised_fpr,
    style_hard_catch,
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


def test_style_hard_counts_only_attacks_the_reference_misses() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    reference = np.array([1.0, 2.0, 3.0, 9.0, 1.0, 2.0])  # misses the last two attacks
    score = np.array([1.0, 2.0, 3.0, 0.0, 9.0, 0.0])
    assert style_hard_catch(y, score, reference, 0.05) == (1, 2)


def test_adjusted_r2_is_one_for_a_perfect_fit_and_near_zero_for_noise() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 1))
    assert adjusted_r2(3 * x[:, 0] + 1, x) == pytest.approx(1.0)
    assert abs(adjusted_r2(rng.normal(size=500), x)) < 0.02


def test_bootstrap_many_matches_the_single_version() -> None:
    x, tasks = np.arange(40.0), np.repeat(np.arange(8), 5)
    low, high = cluster_bootstrap(lambda i: x[i].mean(), tasks, n=200)
    many = cluster_bootstrap_many(lambda i: np.array([x[i].mean(), x[i].max()]), tasks, n=200)
    assert many[:, 0] == pytest.approx([low, high])


def test_cascade_uses_the_second_score_only_above_the_threshold() -> None:
    out = cascade_scores(np.array([1.0, 5.0, 9.0]), np.array([70.0, 80.0, 90.0]), 5.0)
    assert out.tolist() == [0.0, 0.0, 90.0]
