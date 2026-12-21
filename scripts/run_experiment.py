"""Run an experiment specification.

Example:
    python scripts/run_experiment.py configs/experiments/factorial.yaml
    python scripts/run_experiment.py configs/experiments/factorial.yaml --shard 0/3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tdstab.experiment import load_experiment, run_experiment


def parse_shard(text: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shard must be INDEX/COUNT") from exc
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("shard must be INDEX/COUNT with 0 <= INDEX < COUNT")
    return index, count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("spec", help="path to an experiment YAML file")
    parser.add_argument("--output-dir", default=None, help="default: results/raw, or results/smoke for overrides")
    parser.add_argument("--shard", type=parse_shard, default=(0, 1), help="INDEX/COUNT, to split runs across processes")
    parser.add_argument("--total-timesteps", type=float, default=None, help="override the training budget (for smoke tests)")
    parser.add_argument("--num-seeds", type=int, default=None, help="override the number of seeds")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    smoke = args.total_timesteps is not None or args.num_seeds is not None
    if args.num_seeds is not None and args.num_seeds < 1:
        parser.error("--num-seeds must be positive")
    if args.total_timesteps is not None and (
        not args.total_timesteps.is_integer() or args.total_timesteps <= 0
    ):
        parser.error("--total-timesteps must be a positive integer")
    if args.output_dir is None:
        args.output_dir = "results/smoke" if smoke else "results/raw"
    if smoke and Path(args.output_dir).resolve() == Path("results/raw").resolve():
        parser.error("smoke overrides cannot write to results/raw; choose a separate --output-dir")
    return args


def main() -> None:
    args = parse_args()
    experiment = load_experiment(args.spec)
    if args.total_timesteps is not None:
        runs = [
            type(run)(run.name, run.config.replace(total_timesteps=int(args.total_timesteps)), run.overrides)
            for run in experiment.runs
        ]
        experiment = type(experiment)(experiment.name, experiment.seeds, experiment.lrs, runs)
    if args.num_seeds is not None:
        if args.num_seeds > len(experiment.seeds):
            raise SystemExit(f"--num-seeds exceeds the {len(experiment.seeds)} configured seeds")
        experiment = type(experiment)(
            experiment.name, experiment.seeds[: args.num_seeds], experiment.lrs, experiment.runs
        )
    run_experiment(experiment, args.output_dir, shard=args.shard, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
