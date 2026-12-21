"""Experiment specifications and a resumable runner.

An experiment is a YAML file::

    name: factorial
    seeds: {start: 100, count: 10}
    lrs: [5.0e-4]
    base: {total_timesteps: 10000000}
    env_overrides:
      SpaceInvaders-MinAtar: {v_max: 40.0}
    grid:
      env_name: [Breakout-MinAtar, Asterix-MinAtar]
      loss: [mse, hl_gauss]
    variants:
      - {norm: layer_norm}
      - {norm: none}

Runs are the Cartesian product of ``grid`` and ``variants``. Seeds and learning
rates are vmapped inside a single compiled program, so every saved array has
shape [num_lrs, num_seeds, time].
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tdstab.config import Config
from tdstab.result_integrity import (
    ResultIntegrityError, check_metrics, check_pair, minatar_shapes, write_pair,
)


@dataclass(frozen=True)
class Run:
    name: str
    config: Config
    overrides: dict[str, Any]


@dataclass(frozen=True)
class Experiment:
    name: str
    seeds: list[int]
    lrs: list[float]
    runs: list[Run]


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def run_name(overrides: dict[str, Any]) -> str:
    parts = [str(overrides["env_name"])] if "env_name" in overrides else []
    parts += [f"{k}={_format_value(v)}" for k, v in sorted(overrides.items()) if k != "env_name"]
    return "__".join(parts)


def load_experiment(path: str | Path) -> Experiment:
    with open(path, "r", encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)

    base = dict(spec.get("base", {}))
    env_overrides = spec.get("env_overrides", {})
    grid = spec.get("grid", {})
    variants = spec.get("variants", [{}])
    seeds_spec = spec.get("seeds", {"start": 0, "count": 1})
    seeds = list(range(seeds_spec["start"], seeds_spec["start"] + seeds_spec["count"]))
    lrs = [float(lr) for lr in spec.get("lrs", [Config().lr])]

    keys = list(grid)
    runs = []
    for values in itertools.product(*(grid[k] for k in keys)):
        for variant in variants:
            overrides = {**dict(zip(keys, values)), **variant}
            settings = {**base, **overrides}
            env_specific = env_overrides.get(settings.get("env_name", Config().env_name), {})
            settings = {**base, **env_specific, **overrides}
            runs.append(Run(run_name(overrides), Config.from_dict(settings), overrides))

    names = [run.name for run in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"experiment {spec['name']} has duplicate runs")
    return Experiment(spec["name"], seeds, lrs, runs)


def execute(config: Config, seeds: list[int], lrs: list[float]) -> tuple[dict[str, np.ndarray], float]:
    """Train ``len(lrs) * len(seeds)`` agents in one compiled call."""
    import jax
    import jax.numpy as jnp

    from tdstab.pqn import make_train

    train = jax.jit(jax.vmap(jax.vmap(make_train(config), in_axes=(0, None)), in_axes=(None, 0)))
    keys = jnp.stack([jax.random.PRNGKey(seed) for seed in seeds])
    start = time.time()
    metrics = jax.block_until_ready(train(keys, jnp.asarray(lrs, jnp.float32)))
    elapsed = time.time() - start
    return {k: np.asarray(v, np.float32) for k, v in metrics.items()}, elapsed


def parameter_count(config: Config) -> int:
    from tdstab.pqn import num_parameters

    return num_parameters(config)


def run_metadata(experiment: Experiment, run: Run) -> dict:
    """Metadata fields that uniquely describe the requested training run."""
    return {
        "experiment": experiment.name,
        "run": run.name,
        "overrides": run.overrides,
        "config": run.config.to_dict(),
        "seeds": experiment.seeds,
        "lrs": experiment.lrs,
        "env_steps": run.config.num_updates * run.config.batch_size,
    }


def run_experiment(
    experiment: Experiment,
    output_dir: str | Path,
    shard: tuple[int, int] = (0, 1),
    overwrite: bool = False,
) -> None:
    """Resume only complete, configuration-matching results."""
    out = Path(output_dir) / experiment.name
    out.mkdir(parents=True, exist_ok=True)
    index, count = shard
    pending = [run for i, run in enumerate(experiment.runs) if i % count == index]

    for position, run in enumerate(pending, start=1):
        target = out / f"{run.name}.npz"
        expected = run_metadata(experiment, run)
        shapes = minatar_shapes(run.config, experiment.seeds, experiment.lrs)
        if not overwrite and (target.exists() or target.with_suffix(".json").exists()):
            try:
                check_pair(target, expected, shapes)
            except ResultIntegrityError as exc:
                raise ResultIntegrityError(
                    f"{target}: {exc}. Use a separate --output-dir or explicitly --overwrite."
                ) from exc
            print(f"[{experiment.name} {position}/{len(pending)}] {run.name}: verified cache, skipping",
                  flush=True)
            continue
        metrics, elapsed = execute(run.config, experiment.seeds, experiment.lrs)
        check_metrics(metrics, shapes, "eval_return", final_window=2)
        meta = {
            **expected,
            "num_parameters": parameter_count(run.config),
            "wall_clock_seconds": round(elapsed, 1),
        }
        write_pair(target, metrics, meta)
        final = np.nanmean(metrics["eval_return"][..., -1])
        print(
            f"[{experiment.name} {position}/{len(pending)}] {run.name}: "
            f"final eval return {final:.2f}, {elapsed:.0f}s",
            flush=True,
        )
