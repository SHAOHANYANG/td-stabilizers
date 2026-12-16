"""Run an experiment specification.

Example:
    python scripts/run_experiment.py configs/experiments/factorial.yaml
    python scripts/run_experiment.py configs/experiments/factorial.yaml --shard 0/3
"""

from __future__ import annotations

import argparse

from tdstab.experiment import load_experiment, run_experiment


def parse_shard(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("shard must be INDEX/COUNT with 0 <= INDEX < COUNT")
    return index, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("spec", help="path to an experiment YAML file")
    parser.add_argument("--output-dir", default="results/raw")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), help="INDEX/COUNT, to split runs across processes")
    parser.add_argument("--total-timesteps", type=float, default=None, help="override the training budget (for smoke tests)")
    parser.add_argument("--num-seeds", type=int, default=None, help="override the number of seeds")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    experiment = load_experiment(args.spec)
    if args.total_timesteps is not None:
        runs = [
            type(run)(run.name, run.config.replace(total_timesteps=int(args.total_timesteps)), run.overrides)
            for run in experiment.runs
        ]
        experiment = type(experiment)(experiment.name, experiment.seeds, experiment.lrs, runs)
    if args.num_seeds is not None:
        experiment = type(experiment)(
            experiment.name, experiment.seeds[: args.num_seeds], experiment.lrs, experiment.runs
        )
    run_experiment(experiment, args.output_dir, shard=args.shard, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
