"""Loading saved runs and reducing them to the quantities reported in the paper."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from tdstab.stats import stratified_bootstrap

GAMES = ("Asterix-MinAtar", "Breakout-MinAtar", "Freeway-MinAtar", "SpaceInvaders-MinAtar")
BASELINE = {"loss": "mse", "norm": "layer_norm", "target_update_interval": 0}
FINAL_EVALS = 2  # final performance is averaged over the last 10% of training


@dataclass(frozen=True)
class RunResult:
    name: str
    meta: dict[str, Any]
    metrics: dict[str, np.ndarray]  # each [num_lrs, num_seeds, time]

    @property
    def config(self) -> dict[str, Any]:
        return self.meta["config"]

    @property
    def env_steps(self) -> np.ndarray:
        """Environment steps at each training-log point."""
        points = self.metrics["episode_return"].shape[-1]
        return np.arange(1, points + 1) * self.meta["env_steps"] / points

    @property
    def eval_steps(self) -> np.ndarray:
        points = self.metrics["eval_return"].shape[-1]
        return np.arange(1, points + 1) * self.meta["env_steps"] / points

    def final(self, key: str = "eval_return") -> np.ndarray:
        """Final value of an evaluation metric, shape [num_lrs, num_seeds]."""
        return self.metrics[key][..., -FINAL_EVALS:].mean(axis=-1)


def load_experiment_results(directory: str | Path) -> list[RunResult]:
    results = []
    for meta_path in sorted(Path(directory).glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(meta_path.with_suffix(".npz")) as data:
            metrics = {key: data[key] for key in data.files}
        results.append(RunResult(meta_path.stem, meta, metrics))
    return results


def select(results: Iterable[RunResult], **conditions: Any) -> list[RunResult]:
    return [r for r in results if all(r.config[k] == v for k, v in conditions.items())]


def one(results: Iterable[RunResult], **conditions: Any) -> RunResult:
    matches = select(results, **conditions)
    if len(matches) != 1:
        raise LookupError(f"expected one run for {conditions}, found {len(matches)}")
    return matches[0]


def baseline_scores(results: list[RunResult], games: Iterable[str] = GAMES) -> np.ndarray:
    """Mean final return of the reference configuration on each game."""
    return np.array([one(results, env_name=g, **BASELINE).final()[0].mean() for g in games])


def normalized_scores(
    results: list[RunResult],
    reference: np.ndarray,
    games: Iterable[str] = GAMES,
    lr_index: int = 0,
    **conditions: Any,
) -> np.ndarray:
    """Final returns divided by the reference score of each game, shape [games, seeds].

    Runs that produced non-finite values are assigned a score of zero.
    """
    rows = []
    for game, ref in zip(games, reference):
        scores = one(results, env_name=game, **conditions).final()[lr_index] / ref
        rows.append(np.where(np.isfinite(scores), scores, 0.0))
    return np.stack(rows)


def aggregate(scores: np.ndarray, num_resamples: int = 5000) -> dict[str, float]:
    point, low, high = stratified_bootstrap(scores, num_resamples=num_resamples)
    return {"iqm": point, "low": low, "high": high}


def mean_ci(values: np.ndarray, num_resamples: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over seeds with a 95% percentile bootstrap interval."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(num_resamples, values.size), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def curve(run: RunResult, key: str, lr_index: int = 0, transform: Callable | None = None):
    """Mean and standard error across seeds of a metric over training."""
    values = run.metrics[key][lr_index]
    if transform is not None:
        values = transform(values)
    mean = np.nanmean(values, axis=0)
    sem = np.nanstd(values, axis=0) / np.sqrt(values.shape[0])
    steps = run.eval_steps if values.shape[-1] == run.eval_steps.size else run.env_steps
    return steps, mean, sem
