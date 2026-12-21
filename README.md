# td-stabilizers

Are LayerNorm, target networks and classification value losses redundant stabilisers of
temporal-difference learning?

This repository contains a compact JAX re-implementation of
[PQN](https://arxiv.org/abs/2407.04811) (Gallici et al., ICLR 2025), extended with Two-Hot and
[HL-Gauss](https://arxiv.org/abs/2403.03950) value heads and an optional target network, together
with every experiment, result file and figure of the accompanying report
([report/main.pdf](report/main.pdf)).

![Aggregate results](figures/factorial_iqm.png)

## Summary of findings

- **Baird's counterexample.** MSE diverges for linear and MLP value functions; LayerNorm makes it
  converge exactly. Two-Hot and HL-Gauss never diverge (480 runs), with or without LayerNorm, but
  converge slowly and, for the linear model, to a biased solution. A tanh-bounded regression
  control saturates instead, so bounded outputs alone do not explain the stability.
- **MinAtar, tuned learning rate.** The three stabilisers are almost fully redundant: the agent
  with none of them matches PQN in aggregate. Target networks do not combine with classification
  losses.
- **MinAtar, 16x learning rate.** LayerNorm is the strongest stabiliser (0.99 of baseline);
  HL-Gauss is a partial substitute (0.91 without normalisation vs. 0.72 for MSE).
- **Two-Hot is worse than MSE**, and HL-Gauss degrades towards it as its smoothing width shrinks:
  the benefit of "classification" comes from target smoothing.

Final greedy return (mean over 10 seeds) without target network:

| Loss | Norm | Asterix | Breakout | Freeway | SpaceInvaders |
|---|---|---|---|---|---|
| MSE (PQN baseline) | LayerNorm | 71.6 | 74.8 | 66.2 | 154.4 |
| Two-Hot | LayerNorm | 64.1 | 79.9 | 66.8 | 140.5 |
| HL-Gauss | LayerNorm | 70.0 | 87.2 | 66.8 | 158.5 |
| MSE | none | 71.1 | 64.0 | 65.9 | 152.2 |
| Two-Hot | none | 63.9 | 68.3 | 66.9 | 113.3 |
| HL-Gauss | none | 69.1 | 83.4 | 66.6 | 153.8 |

All tables, with confidence intervals, are in [results/tables](results/tables).

## Installation

Python 3.10+ is required (tested with 3.11 on Linux/CUDA 12 and 3.13 on Windows/CPU).

```bash
git clone https://github.com/SHAOHANYANG/td-stabilizers.git && cd td-stabilizers
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# GPU (Linux, CUDA 12): replace the CPU build of JAX
pip install "jax[cuda12]==0.4.38"
pytest
```

## Reproducing the results

Raw results of every run are committed under `results/raw`, so the figures and tables can be
rebuilt without any training:

```bash
python scripts/validate_results.py   # read-only integrity audit of the full reference results
python scripts/make_figures.py
```

To run the experiments (only complete, configuration-matching MinAtar results are skipped;
use a new output directory or explicitly pass `--overwrite` to recompute):

```bash
python scripts/run_baird.py --output-dir results/reproduced/baird  # CPU, about 10 minutes
python scripts/run_experiment.py configs/experiments/pilot.yaml --output-dir results/reproduced
python scripts/run_experiment.py configs/experiments/factorial.yaml --output-dir results/reproduced
python scripts/run_experiment.py configs/experiments/lr_sweep.yaml --output-dir results/reproduced
python scripts/run_experiment.py configs/experiments/hl_gauss_design.yaml --output-dir results/reproduced
# or all MinAtar experiments, split over three parallel workers on one GPU
OUTPUT_DIR=results/reproduced bash scripts/run_all.sh
```

`--shard I/N` splits an experiment over several processes and `--total-timesteps` /
`--num-seeds` give a quick smoke run, e.g.

```bash
python scripts/run_experiment.py configs/experiments/pilot.yaml --total-timesteps 1000000 --num-seeds 2
```

For a much smaller CPU end-to-end check (two losses, two seeds, 4096 configured steps each):

```bash
python scripts/run_experiment.py configs/smoke.yaml --output-dir results/smoke
```

Smoke overrides use `results/smoke` by default and cannot write to `results/raw`. Existing
result pairs are checked against the requested configuration, seeds, learning rates and expected
metric shapes. Missing, malformed or mismatched files stop with an error rather than silently
skipping training. New MinAtar results include a SHA-256 checksum; legacy results are checked
without requiring a checksum. The offline validator also checks all Baird result pairs and
reports non-finite runs separately because divergence is part of the experiment.

Use separate output directories for different experiment overrides. To check and rebuild a complete
reproduced set without overwriting the reference artifacts:

```bash
python scripts/validate_results.py --results results/reproduced
python scripts/make_figures.py --results results/reproduced --figures results/reproduced/figures --tables results/reproduced/tables
```

See [the validation notes](docs/validation.md) for the audit results and limitations.

## Experiments

| Spec | Purpose | Runs |
|---|---|---|
| `pilot.yaml` | Reproduce the PQN baseline, measure the range of TD targets | 4 games x 3 seeds |
| `factorial.yaml` | 3 losses x 2 norms x 2 target-network settings | 48 configs x 10 seeds |
| `lr_sweep.yaml` | Learning rates {1.25e-4, 5e-4, 2e-3, 8e-3}, MSE vs. HL-Gauss, with and without LayerNorm | 16 configs x 4 lrs x 5 seeds |
| `hl_gauss_design.yaml` | Number of bins, smoothing width and support of HL-Gauss | 14 configs x 5 seeds |
| `scripts/run_baird.py` | Baird's counterexample: 3 models x 4 losses x 4 learning rates | 48 configs x 20 seeds |

**Environments.** [gymnax](https://github.com/RobertTLange/gymnax) implementations of MinAtar:
`Asterix-MinAtar`, `Breakout-MinAtar`, `Freeway-MinAtar`, `SpaceInvaders-MinAtar`. No dataset is
downloaded.

**Model.** Conv(16, 3x3) - Dense(128) - Dense(actions x outputs), ReLU, optional LayerNorm before
each activation; 132k parameters with a scalar head and 152k-165k with a 51-bin categorical head.

**Hyperparameters** (defaults in [src/tdstab/config.py](src/tdstab/config.py), taken from the
official PQN MinAtar configuration): 1e7 environment steps, 128 environments, 32-step rollouts,
2 epochs x 32 minibatches, RAdam, learning rate 5e-4 with linear decay, gradient-norm clip 10,
discount 0.99, Q(lambda) with lambda 0.65, epsilon 1.0 -> 0.05 over 10% of training. Categorical
heads: 51 bins on [-2, 30], HL-Gauss sigma of 0.75 bin widths. Target network: hard update every
10 updates.

**Evaluation.** Every 5% of training the greedy policy plays 128 fresh episodes; the score of a
run is the mean of its last two evaluations. Aggregates are interquartile means of
baseline-normalised scores with 95% stratified-bootstrap intervals. Seeds used for choosing the
support (0-2) and for the learning-rate sweep (0-4) are disjoint from the seeds of the main
comparison (100-109).

**Compute.** All MinAtar experiments (882 training runs) took about 3 hours on a single RTX 4090
with three worker processes; Baird's counterexample runs on a laptop CPU.

## Extending

- **New experiment.** Add a YAML file to `configs/experiments/`: `base` sets shared overrides of
  `Config`, `grid` is expanded as a Cartesian product, `variants` lists one-off overrides, and
  `seeds` / `lrs` are vectorised inside a single compiled run. Results go to
  `results/raw/<name>/`, one `.npz` + `.json` per configuration, and are loaded with
  `tdstab.analysis.load_experiment_results`.
- **New loss.** Add a branch to `make_value_head` in `src/tdstab/losses.py` returning a `ValueHead`
  (number of outputs per action, a decoder to scalar values, and a loss), and add its name to
  `Config`'s validation and to `tests/test_training.py`.
- **New figure or table.** Add a function to `scripts/make_figures.py`; colours and labels live in
  `src/tdstab/plotting.py`.
- **Report.** `cd report && latexmk -pdf main.tex`; figures are read from `figures/`.

Runs are deterministic for a given seed on a given device; numbers can differ in the last digits
between CPU and GPU or across JAX versions.

## Repository layout

```
configs/experiments/   experiment specifications (YAML)
src/tdstab/            library: PQN, value heads, networks, Baird, statistics, plotting
scripts/               entry points: run_experiment.py, run_baird.py, make_figures.py, run_all.sh
tests/                 unit tests
results/raw/           per-run metrics (.npz) and metadata (.json)
results/tables/        generated tables
figures/               generated figures
report/                LaTeX source and PDF of the report
```

Each result file stores arrays of shape `[learning rates, seeds, time]` for training metrics,
evaluation returns and diagnostics (value estimates, feature rank, dormant units, gradient norm).

## Acknowledgements

The algorithm and hyperparameters follow the official PQN implementation,
[purejaxql](https://github.com/mttga/purejaxql) (Apache-2.0). HL-Gauss follows Farebrother et al.
(2024). LLM coding assistants were used during development; ChatGPT assisted with the result-integrity checks,
reproducibility audit and reliability regression tests.

## License

MIT
