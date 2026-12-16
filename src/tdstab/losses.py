"""Value-function parameterisations and their losses.

Each head maps the raw network output for one action to a scalar value and
defines the loss against a scalar TD target:

* ``mse``      one output per action, squared error.
* ``two_hot``  categorical over fixed atoms; the target mass is split between
               the two neighbouring atoms so that its mean equals the target.
* ``hl_gauss`` categorical over the same atoms; the target is a Gaussian
               centred on the scalar, integrated over each bin
               (Imani & White, 2018; Farebrother et al., 2024).

The two categorical heads share the same atoms and decoding rule, so they
differ only in how the target distribution is built.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jax.scipy.special import erf


def bin_edges(v_min: float, v_max: float, num_bins: int) -> jnp.ndarray:
    return jnp.linspace(v_min, v_max, num_bins + 1)


def bin_centers(v_min: float, v_max: float, num_bins: int) -> jnp.ndarray:
    edges = bin_edges(v_min, v_max, num_bins)
    return 0.5 * (edges[:-1] + edges[1:])


def hl_gauss_probs(target: jnp.ndarray, edges: jnp.ndarray, sigma: float) -> jnp.ndarray:
    """Probability mass of N(target, sigma^2) in each bin, renormalised to the support."""
    target = jnp.clip(target, edges[0], edges[-1])
    cdf = erf((edges - target[..., None]) / (jnp.sqrt(2.0) * sigma))
    mass = cdf[..., 1:] - cdf[..., :-1]
    total = cdf[..., -1:] - cdf[..., :1]
    return mass / total


def two_hot_probs(target: jnp.ndarray, centers: jnp.ndarray) -> jnp.ndarray:
    """Split unit mass between the two atoms adjacent to ``target``."""
    num_atoms = centers.shape[0]
    step = centers[1] - centers[0]
    position = (jnp.clip(target, centers[0], centers[-1]) - centers[0]) / step
    lower = jnp.clip(jnp.floor(position), 0, num_atoms - 2).astype(jnp.int32)
    upper_weight = position - lower
    lower_hot = jax.nn.one_hot(lower, num_atoms)
    upper_hot = jax.nn.one_hot(lower + 1, num_atoms)
    return lower_hot * (1.0 - upper_weight[..., None]) + upper_hot * upper_weight[..., None]


def categorical_mean(logits: jnp.ndarray, centers: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(jax.nn.softmax(logits, axis=-1) * centers, axis=-1)


def cross_entropy(logits: jnp.ndarray, probs: jnp.ndarray) -> jnp.ndarray:
    return -jnp.sum(probs * jax.nn.log_softmax(logits, axis=-1), axis=-1)


@dataclass(frozen=True)
class ValueHead:
    """Bundles the output size, decoding rule and loss of a value parameterisation."""

    name: str
    num_outputs: int
    to_value: Callable[[jnp.ndarray], jnp.ndarray]  # [..., num_outputs] -> [...]
    loss: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]  # (outputs, target) -> [...]
    v_min: float = -jnp.inf
    v_max: float = jnp.inf


def make_value_head(
    loss: str,
    num_bins: int = 51,
    v_min: float = -2.0,
    v_max: float = 30.0,
    sigma_ratio: float = 0.75,
) -> ValueHead:
    if loss == "mse":
        return ValueHead(
            name="mse",
            num_outputs=1,
            to_value=lambda out: out[..., 0],
            loss=lambda out, target: 0.5 * jnp.square(out[..., 0] - target),
        )

    edges = bin_edges(v_min, v_max, num_bins)
    centers = bin_centers(v_min, v_max, num_bins)
    to_value = lambda out: categorical_mean(out, centers)

    if loss == "two_hot":
        target_probs = lambda target: two_hot_probs(target, centers)
    elif loss == "hl_gauss":
        sigma = sigma_ratio * (v_max - v_min) / num_bins
        target_probs = lambda target: hl_gauss_probs(target, edges, sigma)
    else:
        raise ValueError(f"unknown loss: {loss}")

    return ValueHead(
        name=loss,
        num_outputs=num_bins,
        to_value=to_value,
        loss=lambda out, target: cross_entropy(out, target_probs(target)),
        v_min=v_min,
        v_max=v_max,
    )
