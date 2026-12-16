import numpy as np

from tdstab.stats import iqm, probability_of_improvement, stratified_bootstrap


def test_iqm_ignores_outliers():
    scores = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0])
    assert iqm(scores) == 1.0


def test_iqm_matches_trimmed_mean():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=40)
    ordered = np.sort(scores)
    np.testing.assert_allclose(iqm(scores), ordered[10:30].mean(), atol=1e-12)


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(0)
    scores = rng.normal(loc=1.0, size=(4, 10))
    point, low, high = stratified_bootstrap(scores, num_resamples=500)
    assert low <= point <= high
    assert high - low < 2.0


def test_probability_of_improvement():
    x, y = np.ones((2, 5)), np.zeros((2, 5))
    assert probability_of_improvement(x, y) == 1.0
    assert probability_of_improvement(x, x) == 0.5
