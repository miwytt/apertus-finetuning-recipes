#!/bin/bash
# Learning-rate sweep before the full runs: 1,000 steps (128,000 rows, ~0.34B tokens) of the edu-random mix per rate,
# validation every 250 steps, the final model saved for a BOUQuET quick check. Usage, from the repository root:
#   ./mt_lr_sweep.sh
set -euo pipefail
for lr in 1e-5 2e-5 5e-5; do
    env -u LD_LIBRARY_PATH sbatch --time=03:00:00 --job-name="mt-sft-lr$lr" mt_train.sh edu-random \
        --learning_rate "$lr" --max_steps 1000 --eval_steps 250 --save_strategy no
done
