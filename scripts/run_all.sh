#!/usr/bin/env bash
# Runs every MinAtar experiment. Runs are split across NUM_WORKERS processes
# that share one GPU; finished runs are skipped, so the script can be resumed.
#
# Usage: NUM_WORKERS=3 bash scripts/run_all.sh
set -euo pipefail

NUM_WORKERS="${NUM_WORKERS:-3}"
OUTPUT_DIR="${OUTPUT_DIR:-results/raw}"
EXPERIMENTS=(pilot factorial lr_sweep hl_gauss_design)

export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p logs

for ((worker = 0; worker < NUM_WORKERS; worker++)); do
  (
    for experiment in "${EXPERIMENTS[@]}"; do
      python scripts/run_experiment.py "configs/experiments/${experiment}.yaml" \
        --output-dir "${OUTPUT_DIR}" --shard "${worker}/${NUM_WORKERS}"
    done
  ) > "logs/worker_${worker}.log" 2>&1 &
done
wait
