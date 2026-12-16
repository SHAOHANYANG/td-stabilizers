"""Baird's counterexample: which function approximators and losses diverge?

Example:
    python scripts/run_baird.py --output-dir results/raw/baird
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import jax
import numpy as np

from tdstab.baird import BairdConfig, make_run

MODELS = ("linear", "mlp", "mlp_ln")
LOSSES = ("mse", "mse_tanh", "two_hot", "hl_gauss")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--output-dir", default="results/raw/baird")
    parser.add_argument("--lrs", type=float, nargs="+", default=[0.001, 0.01, 0.03, 0.1])
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--num-steps", type=int, default=200_000)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = jax.random.split(jax.random.PRNGKey(0), args.num_seeds)

    for model, loss, lr in itertools.product(MODELS, LOSSES, args.lrs):
        config = BairdConfig(model=model, loss=loss, lr=lr, num_steps=args.num_steps)
        metrics = jax.jit(jax.vmap(make_run(config)))(keys)
        name = f"model={model}__loss={loss}__lr={lr:g}"
        np.savez_compressed(out / f"{name}.npz", **{k: np.asarray(v) for k, v in metrics.items()})
        (out / f"{name}.json").write_text(json.dumps(config.__dict__, indent=2), encoding="utf-8")
        final = np.asarray(metrics["value_rmse"])[:, -1]
        diverged = ~np.isfinite(final)
        median = np.median(np.where(diverged, np.inf, final))
        print(f"{name}: median final RMSE {median:.3g}, diverged {int(diverged.sum())}/{args.num_seeds}", flush=True)


if __name__ == "__main__":
    main()
