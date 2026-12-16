"""Representation diagnostics computed on a batch of hidden features."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def effective_rank(features: jnp.ndarray, delta: float = 0.01) -> jnp.ndarray:
    """srank of Kumar et al. (2021): the number of singular values needed to
    capture a (1 - delta) fraction of their sum."""
    singular_values = jnp.linalg.svd(features, compute_uv=False)
    cumulative = jnp.cumsum(singular_values) / (jnp.sum(singular_values) + 1e-8)
    return jnp.sum(cumulative < 1.0 - delta) + 1


def dormant_fraction(features: jnp.ndarray, tau: float = 0.025) -> jnp.ndarray:
    """Fraction of tau-dormant units (Sokar et al., 2023): units whose mean
    absolute activation, normalised by the layer average, is at most tau."""
    score = jnp.mean(jnp.abs(features), axis=0)
    score = score / (jnp.mean(score) + 1e-8)
    return jnp.mean(score <= tau)


def global_norm(tree) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))
