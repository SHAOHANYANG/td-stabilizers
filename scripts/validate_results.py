"""Validate all saved experiment pairs against the published specifications.

Exit 0 for structurally complete results, 1 for missing/malformed/mismatched
artifacts. Non-finite values are counted, not treated as corruption: Baird's
counterexample intentionally includes divergent runs. No training is performed.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from tdstab.experiment import load_experiment, run_metadata
from tdstab.result_integrity import ResultIntegrityError, check_pair, minatar_shapes


def audit_directory(directory, expected, final_metric, final_window):
    errors = []
    expected_names = set(expected)
    observed = {p.stem for suffix in ("*.npz", "*.json") for p in directory.glob(suffix)}
    for name in sorted(observed - expected_names):
        errors.append(f"{directory.name}/{name}: unexpected result")
    valid = bad_metrics = final_nonfinite = runs_checked = 0
    for name, (metadata, shapes, runs) in expected.items():
        try:
            result = check_pair(directory / f"{name}.npz", metadata, shapes, final_metric, final_window)
        except ResultIntegrityError as exc:
            errors.append(f"{directory.name}/{name}: {exc}")
        else:
            valid += 1
            runs_checked += runs
            bad_metrics += sum(result.nonfinite.values())
            final_nonfinite += result.nonfinite_final_runs
    print(
        f"{directory.name}: {valid}/{len(expected)} pairs, {runs_checked} runs, "
        f"{final_nonfinite} non-finite final runs, {bad_metrics} non-finite metric entries"
    )
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/raw"))
    parser.add_argument("--configs", type=Path, default=Path("configs/experiments"))
    args = parser.parse_args(argv)
    errors = []
    for name in ("pilot", "factorial", "lr_sweep", "hl_gauss_design"):
        experiment = load_experiment(args.configs / f"{name}.yaml")
        expected = {
            run.name: (
                run_metadata(experiment, run),
                minatar_shapes(run.config, experiment.seeds, experiment.lrs),
                len(experiment.seeds) * len(experiment.lrs),
            )
            for run in experiment.runs
        }
        errors.extend(audit_directory(args.results / name, expected, "eval_return", 2))

    # Full reference Baird experiment: default settings of scripts/run_baird.py.
    models = ("linear", "mlp", "mlp_ln")
    losses = ("mse", "mse_tanh", "two_hot", "hl_gauss")
    lrs = (0.001, 0.01, 0.03, 0.1)
    expected = {}
    for model, loss, lr in itertools.product(models, losses, lrs):
        name = f"model={model}__loss={loss}__lr={lr:g}"
        metadata = {
            "model": model, "loss": loss, "lr": lr, "num_steps": 200_000, "log_every": 100,
            "hidden_dim": 16, "num_bins": 51, "v_min": -10.0, "v_max": 40.0,
            "sigma_ratio": 0.75, "initial_value": 15.0, "gamma": 0.99,
        }
        expected[name] = (metadata, {"value_rmse": (20, 2001), "value_max_abs": (20, 2001)}, 20)
    errors.extend(audit_directory(args.results / "baird", expected, "value_rmse", 1))
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(f"Validation failed: {len(errors)} issue(s).", file=sys.stderr)
        return 1
    print("All expected pairs passed structural validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
