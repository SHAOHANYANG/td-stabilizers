# Reproducibility and reliability validation

Reference snapshot: main commit `db52d6fed23f90e713ffb88c5ea47aa83a1f01a5`.
The audit was performed on 2026-12-21 on CPU using the existing repository's
Python dependencies (Python 3.12; JAX 0.4.38, Flax 0.10.2, Optax 0.2.4,
Gymnax 0.0.6). No existing raw data, figures, report, training algorithm,
or reference hyperparameters were changed.

## Saved result audit

All expected raw result pairs were read, including all metric arrays, and
checked against the experiment configurations and expected array dimensions.

| Experiment | NPZ/JSON pairs | Runs | Non-finite final runs |
|---|---:|---:|---:|
| Pilot | 4/4 | 12 | 0 |
| Factorial | 48/48 | 480 | 0 |
| Learning rate sweep | 16/16 | 320 | 0 |
| HL-Gauss design | 14/14 | 70 | 0 |
| Baird | 48/48 | 960 | 157 |
| Total | 130/130 | 1,842 | 157 |

The 157 non-finite final Baird runs are all MSE runs. None of the 240
Two-Hot, 240 HL-Gauss, or 240 tanh-bounded MSE runs has a non-finite final
value. This is a measured outcome rather than a failed artifact validation.

All six files in `results/tables/` were independently regenerated with the
original analysis/plotting pipeline and compared byte for byte with the
committed versions: **six of six identical**. This verifies the saved data
and the numerical reporting pipeline, not that every saved run was generated
from scratch in this audit.

## Reliability fixes

- A result file no longer qualifies as a resumable cache by its filename
  alone. Both files must be present, the identity (including configuration,
  seeds, learning rates, and actual environment steps) must match, and
  the metrics must have the expected real numeric arrays and dimensions.
- A missing, truncated, corrupt, stale or shape-invalid result fails closed.
  The user can use a different output folder or request an explicit overwrite.
- New result pairs are staged and have an NPZ SHA-256 checksum written
  in metadata. Metadata is published last, so an interruption between the
  two file replacements leaves a detectable incomplete pair rather than a
  falsely reusable cached run. Existing artifacts without hashes remain valid.
- Smoke-run overrides use a separate default output directory; explicit
  attempts to target the reference result directory are rejected.
- The multi-worker launcher reports failed workers and exits non-zero.
- Non-finite metrics are counted rather than silently changed or discarded,
  because divergence is part of the experimental question.

## Regression checks

All 19 new reliability tests passed. The small CPU smoke experiment ran
Breakout with MSE and HL-Gauss (two seeds and 4096 configured steps per
loss/seed), producing two finite NPZ/JSON pairs with matching checksums.
An unchanged rerun verified and skipped both results; changing the seed
count was rejected with a non-zero exit. A simulated worker failure also
propagated a non-zero exit.

## Reproduce the audit

```bash
pip install -e ".[dev]"
python scripts/validate_results.py
pytest -q tests/test_result_integrity.py
python scripts/run_experiment.py configs/smoke.yaml --output-dir results/smoke
python scripts/make_figures.py --figures /tmp/tdstab-audit/figures --tables /tmp/tdstab-audit/tables
diff -r results/tables /tmp/tdstab-audit/tables
```

The validator only checks the published, full experiment design (not smoke
runs). Existing NPZ pairs predate checksums; the structural audit cannot
establish cryptographic provenance for those files. Full GPU training was
not rerun. New checks are aid to reproducibility, not evidence of a new
algorithm or new experimental performance.

The reliability implementation and audit were assisted by ChatGPT; team
members should review the changes and verify the stated results before
submission.
