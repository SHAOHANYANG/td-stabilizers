import jax.numpy as jnp
import numpy as np
import pytest

from tdstab.losses import (
    bin_centers,
    bin_edges,
    categorical_mean,
    hl_gauss_probs,
    make_value_head,
    two_hot_probs,
)

V_MIN, V_MAX, BINS = -2.0, 30.0, 51


def test_two_hot_is_a_distribution_with_exact_mean():
    centers = bin_centers(V_MIN, V_MAX, BINS)
    targets = jnp.linspace(centers[0], centers[-1], 257)
    probs = two_hot_probs(targets, centers)
    np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-6)
    assert int((probs > 0).sum(-1).max()) <= 2
    np.testing.assert_allclose((probs * centers).sum(-1), targets, atol=1e-4)


def test_hl_gauss_is_a_distribution_with_accurate_interior_mean():
    edges = bin_edges(V_MIN, V_MAX, BINS)
    centers = bin_centers(V_MIN, V_MAX, BINS)
    sigma = 0.75 * (V_MAX - V_MIN) / BINS
    targets = jnp.linspace(V_MIN + 4 * sigma, V_MAX - 4 * sigma, 257)
    probs = hl_gauss_probs(targets, edges, sigma)
    np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-5)
    assert bool((probs >= 0).all())
    np.testing.assert_allclose((probs * centers).sum(-1), targets, atol=1e-2)


def test_targets_outside_the_support_are_clipped():
    edges = bin_edges(V_MIN, V_MAX, BINS)
    centers = bin_centers(V_MIN, V_MAX, BINS)
    sigma = 0.75 * (V_MAX - V_MIN) / BINS
    far = jnp.array([-1e3, 1e3])
    for probs in (hl_gauss_probs(far, edges, sigma), two_hot_probs(far, centers)):
        assert bool(jnp.isfinite(probs).all())
        np.testing.assert_allclose(probs.sum(-1), 1.0, atol=1e-5)
        mean = (probs * centers).sum(-1)
        assert mean[0] < centers[1] and mean[1] > centers[-2]


@pytest.mark.parametrize("loss", ["mse", "two_hot", "hl_gauss"])
def test_loss_is_minimised_at_the_target(loss):
    head = make_value_head(loss, BINS, V_MIN, V_MAX)
    target = jnp.array([3.7])
    if loss == "mse":
        good, bad = jnp.array([[3.7]]), jnp.array([[9.0]])
    else:
        centers = bin_centers(V_MIN, V_MAX, BINS)
        good = (-0.5 * jnp.square(centers - 3.7))[None]
        bad = (-0.5 * jnp.square(centers - 9.0))[None]
    assert float(head.loss(good, target)[0]) < float(head.loss(bad, target)[0])
    assert abs(float(head.to_value(good)[0]) - 3.7) < 0.5


def test_categorical_mean_of_uniform_logits_is_support_midpoint():
    centers = bin_centers(V_MIN, V_MAX, BINS)
    value = categorical_mean(jnp.zeros((1, BINS)), centers)
    np.testing.assert_allclose(value, 0.5 * (V_MIN + V_MAX), atol=1e-4)
