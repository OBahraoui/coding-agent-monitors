import numpy as np

from distilled_monitors.eval.combine import Combination, logit


def test_logit_is_finite_at_the_ends_and_zero_at_even_odds() -> None:
    assert np.isfinite(logit(np.array([0.0, 100.0]))).all()
    assert logit(np.array([50.0]))[0] == 0


def test_each_part_gets_equal_spread_and_the_score_rises_with_both() -> None:
    bow, a = np.array([20.0, 40.0, 60.0, 80.0]), np.array([1.0, 30.0, 70.0, 99.0])
    c = Combination.fit(bow, a)
    assert np.isclose((logit(bow) / c.bow_sd).std(), (logit(a) / c.a_sd).std())
    base = c.score(np.array([50.0]), np.array([50.0]))
    assert c.score(np.array([60.0]), np.array([50.0])) > base
    assert c.score(np.array([50.0]), np.array([60.0])) > base
