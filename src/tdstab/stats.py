"""Aggregate statistics for multi-seed, multi-task comparisons.

Follows the recommendations of Agarwal et al. (2021): interquartile mean (IQM)
of normalised scores with stratified bootstrap confidence intervals, where
seeds are resampled independently within each task.
"""

from __future__ import annotations

import numpy as np


def iqm(scores: np.ndarray) -> float:
    """Mean of the middle 50% of the flattened scores."""
    flat = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    n = flat.size
    if n == 0:
        return float("nan")
    low, high = 0.25 * n, 0.75 * n
    # Fractional weights at the boundaries make the estimator exact for any n.
    index = np.arange(n)
    weights = np.clip(np.minimum(index + 1, high) - np.maximum(index, low), 0.0, 1.0)
    return float(np.sum(weights * flat) / np.sum(weights))


def stratified_bootstrap(
    scores: np.ndarray,
    statistic=iqm,
    num_resamples: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile interval for ``statistic``.

    ``scores`` has shape [num_tasks, num_seeds]; seeds are resampled with
    replacement independently for every task.
    """
    scores = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    rng = np.random.default_rng(seed)
    num_tasks, num_seeds = scores.shape
    estimates = np.empty(num_resamples)
    rows = np.arange(num_tasks)[:, None]
    for i in range(num_resamples):
        columns = rng.integers(0, num_seeds, size=(num_tasks, num_seeds))
        estimates[i] = statistic(scores[rows, columns])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(statistic(scores)), float(low), float(high)


def probability_of_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) averaged over tasks, with ties counted as one half.

    ``x`` and ``y`` have shape [num_tasks, num_seeds].
    """
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    greater = (x[:, :, None] > y[:, None, :]).mean(axis=(1, 2))
    ties = (x[:, :, None] == y[:, None, :]).mean(axis=(1, 2))
    return float(np.mean(greater + 0.5 * ties))


def normalize(scores: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Per-task affine normalisation; ``low``/``high`` have shape [num_tasks]."""
    low, high = np.asarray(low)[:, None], np.asarray(high)[:, None]
    return (scores - low) / (high - low)
